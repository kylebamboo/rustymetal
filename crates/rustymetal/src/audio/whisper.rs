//! `qwen2.5o` Whisper audio encoder tower (0 new MSL shaders, 0 new `Prim` ops).
//!
//! Architecture:
//! 1. Conv1 (`128 -> n_embd`, `k=3, s=1, p=1`): host im2col `[T_in, 384]` -> 1 `Linear::forward_with` + GELU.
//! 2. Conv2 (`n_embd -> n_embd`, `k=3, s=2, p=1`): `Prim::Concat` zero-pad (`1` left, `1 + (T_in & 1)` right),
//!    3 zero-copy stride-2 `Prim::View` taps, and `Prim::Concat` (`[T_out, 3 * n_embd]`) -> 1 `Linear::forward_with` + GELU
//!    (single FMA chain, load-time transpose `[C_out, C_in, 3] -> [C_out, 3 * C_in]`; per-tap partial sums forbidden).
//! 3. Positional embeddings (`a.position_embd.weight` or T0 sinusoidal fallback) added once after Conv2 + GELU.
//! 4. Pre-LN bidirectional transformer layers with `n_window` chunking (`W = n_window / 2`, full chunks batched
//!    `[num_chunks, H, W, D]` + tail chunk `[1, H, T_rem, D]` concatenated along time) via `nn::activations::bidirectional_attention_unbiased`.
//! 5. Final LayerNorm (`a.post_ln`), optional `AvgPool1d(k=2, s=2)` via zero-copy `(x_even + x_odd) * 0.5` in `F32`,
//!    and `fc_audio` (`mm.a.mlp.{0,2}`, `mm.a.{0,2}`, `mm.a.0`, or `a.proj`) via `Linear::forward_with`.

use super::mel::{self, N_MELS};
use super::wav::MAX_AUDIO_TOKENS_PER_CLIP;
use crate::gguf::{Gguf, Header};
use crate::nn::Linear;
use crate::nn::activations::{GeluVariant, apply_gelu_variant, bidirectional_attention_unbiased};
use crate::vision::weights::{HeaderWeights, LinearShape, ProjectorWeights, TensorShape};
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

/// Hyper-parameters read from `clip.audio.*` metadata keys.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub eps: f32,
    pub projection_dim: usize,
    pub num_mel_bins: usize,
    pub n_window: usize,
    /// `2` = `AvgPool1d(k=2, s=2)` (`qwen2.5o` default), `1` = no pooling.
    pub stack_factor: usize,
}

impl AudioConfig {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}

struct WhisperLayer<T = Array, L = Linear> {
    ln1: (T, T),
    q: L,
    k: L,
    v: L,
    o: L,
    ln2: (T, T),
    up: L,
    down: L,
}

enum AudioProjector<L = Linear> {
    Mlp(L, L),
    Single(L),
}

pub(super) struct WhisperAudio<T = Array, L = Linear> {
    conv1: L,
    conv2: L,
    pos_embd: T,
    gelu: GeluVariant,
    layers: Vec<WhisperLayer<T, L>>,
    post_ln: (T, T),
    proj: AudioProjector<L>,
}

fn md_usize(g: &Header, key: &str) -> Result<usize> {
    g.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::Format(format!("mmproj: missing or non-integer {key}")))
}

fn md_opt_usize(g: &Header, key: &str) -> Result<Option<usize>> {
    match g.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| Error::Format(format!("mmproj: non-integer {key}"))),
    }
}

/// Read and validate `clip.audio.*` hyper-parameters from an opened `mmproj` GGUF.
pub fn read_audio_config(g: &Gguf) -> Result<AudioConfig> {
    read_audio_header(g.header())
}

pub(super) fn read_audio_header(g: &Header) -> Result<AudioConfig> {
    if g.get("prism.hadamard.version").is_some() {
        return Err(Error::Unsupported(
            "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented".into(),
        ));
    }
    let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    if arch != "clip" {
        return Err(Error::Format(format!(
            "mmproj: general.architecture is {arch:?}, expected \"clip\""
        )));
    }
    if !g.get("clip.has_audio_encoder").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Err(Error::Unsupported("mmproj has no audio encoder".into()));
    }
    let has_vision = g.get("clip.has_vision_encoder").and_then(|v| v.as_bool()).unwrap_or(false);
    let ptype = g
        .get("clip.audio.projector_type")
        .or_else(|| if !has_vision { g.get("clip.projector_type") } else { None })
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::Format("mmproj: missing clip.audio.projector_type".into()))?;
    if ptype != "qwen2.5o" {
        return Err(Error::Unsupported(format!(
            "mmproj audio projector type {ptype:?} is not supported (supported: qwen2.5o)"
        )));
    }
    let num_mel_bins = md_opt_usize(g, "clip.audio.num_mel_bins")?.unwrap_or(N_MELS);
    if num_mel_bins != N_MELS {
        return Err(Error::Format(format!(
            "mmproj: clip.audio.num_mel_bins {num_mel_bins} != {N_MELS}"
        )));
    }
    let n_window = md_opt_usize(g, "clip.audio.n_window")?.unwrap_or(100);
    if n_window == 0 || !n_window.is_multiple_of(2) {
        return Err(Error::Format(format!(
            "mmproj: clip.audio.n_window {n_window} must be positive and even"
        )));
    }
    let stack_factor = md_opt_usize(g, "clip.audio.stack_factor")?.unwrap_or(2);
    if stack_factor != 1 && stack_factor != 2 {
        return Err(Error::Format(format!(
            "mmproj: unsupported clip.audio.stack_factor {stack_factor} (expected 1 or 2)"
        )));
    }
    let n_embd = md_usize(g, "clip.audio.embedding_length")?;
    let n_head = md_usize(g, "clip.audio.attention.head_count")?;
    let n_ff = md_usize(g, "clip.audio.feed_forward_length")?;
    let n_layer = md_usize(g, "clip.audio.block_count")?;
    let projection_dim = md_usize(g, "clip.audio.projection_dim")?;
    let eps = g
        .get("clip.audio.attention.layer_norm_epsilon")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-5) as f32;
    if n_embd == 0
        || n_embd > 16384
        || n_head == 0
        || !n_embd.is_multiple_of(n_head)
        || n_ff == 0
        || n_ff > 65536
        || n_layer == 0
        || n_layer > 256
        || projection_dim == 0
        || projection_dim > 16384
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(Error::Format("mmproj: inconsistent audio hyper-parameters".into()));
    }
    Ok(AudioConfig {
        n_embd,
        n_head,
        n_ff,
        n_layer,
        eps,
        projection_dim,
        num_mel_bins,
        n_window,
        stack_factor,
    })
}

/// Load a dense 3-D `Conv1d` weight `{name}.weight` (`F32`/`F16`/`BF16`, shape `[c_out, c_in, 3]`)
/// and transpose once at load time into tap-major `[c_out, 3 * c_in]` (`[tap0, tap1, tap2]`).
fn load_conv1d_linear<W: ProjectorWeights>(g: &W, name: &str, c_out: usize, c_in: usize) -> Result<W::Linear> {
    let wname = format!("{name}.weight");
    let info = g
        .info(&wname)
        .ok_or_else(|| Error::Format(format!("mmproj: missing tensor {wname}")))?;
    if !matches!(info.ty.dtype(), Some(Dtype::F32 | Dtype::F16 | Dtype::BF16)) {
        return Err(Error::Format(format!(
            "mmproj: {wname} must be F32/F16/BF16 (got {})",
            info.ty.name()
        )));
    }
    let shape = info.shape();
    if shape != [c_out, c_in, 3] {
        return Err(Error::Format(format!(
            "mmproj: {wname} has shape {shape:?}, expected [{c_out}, {c_in}, 3]"
        )));
    }
    let w_flat = g.transform(g.tensor(&wname)?, &[c_out, 3 * c_in], |w_raw| {
        let w_flat = w_raw.try_transpose(&[0, 2, 1])?.try_contiguous()?.try_reshape(&[c_out, 3 * c_in])?;
        w_flat.eval()?;
        Ok(w_flat)
    })?;
    let bias = Some(g.tensor_f32(&format!("{name}.bias"))?);
    Ok(g.dense(w_flat, bias))
}

/// Host T0 Whisper sinusoidal positional embedding table `[max_pos, n_embd]` (zero libm / FMA).
pub fn sinusoidal_pos_table(max_pos: usize, n_embd: usize, dev: Device) -> Result<Array> {
    let half = n_embd / 2;
    let mut vals = vec![0.0f32; max_pos * n_embd];
    let denom = if half > 1 { (half - 1) as f64 } else { 1.0 };
    let log_inc = reference::rope::ln_f64(10_000.0) / denom;
    let mut inv_scales = Vec::with_capacity(half);
    for i in 0..half {
        inv_scales.push(reference::rope::exp_f64(-log_inc * (i as f64)));
    }
    for p in 0..max_pos {
        let row = &mut vals[p * n_embd..(p + 1) * n_embd];
        for i in 0..half {
            let (s, c) = reference::rope::sin_cos_f64((p as f64) * inv_scales[i]);
            row[i] = reference::fp::flush(s as f32);
            row[half + i] = reference::fp::flush(c as f32);
        }
    }
    Array::from_slice(&vals, &[max_pos, n_embd], dev)
}

/// Checked GPU/CPU 1-D convolution (`k = 3`, `pad = 1`, `stride in {1, 2}`) via single im2col GEMM.
///
/// Validates non-empty input, `k == 3`, and `stride in {1, 2}` with the pinned error string.
/// `w` must hold tap-major `[C_out, 3 * C_in]` weights.
pub fn conv1d_checked(x: &Array, w: &Linear, k: usize, stride: usize, mm: MatmulImpl) -> Result<Array> {
    let t_in = x.shape().first().copied().unwrap_or(0);
    if t_in == 0 || x.ndim() != 2 || k != 3 || (stride != 1 && stride != 2) {
        return Err(Error::InvalidArgument(format!(
            "audio conv1d: expected non-empty input, kernel_size=3, stride in {{1, 2}}, got T={t_in}, k={k}, stride={stride}"
        )));
    }
    let c_in = x.shape()[1];
    let dev = x.device();
    let dt = x.dtype();
    let z0 = Array::scalar(0.0, dev)?;
    let z0 = if dt == Dtype::F32 { z0 } else { z0.try_astype(dt)? };
    let x_col = if stride == 1 {
        let z = z0.try_broadcast_to(&[1, c_in])?;
        let x_pad = Array::try_concatenate(&[&z, x, &z], 0)?;
        let x0 = x_pad.try_slice(0, 0, t_in)?;
        let x1 = x_pad.try_slice(0, 1, t_in + 1)?;
        let x2 = x_pad.try_slice(0, 2, t_in + 2)?;
        Array::try_concatenate(&[&x0, &x1, &x2], -1)?
    } else {
        let t_out = t_in.div_ceil(2);
        let pad_right = 1 + (t_in & 1);
        let z_left = z0.try_broadcast_to(&[1, c_in])?;
        let z_right = z0.try_broadcast_to(&[pad_right, c_in])?;
        let x_pad = Array::try_concatenate(&[&z_left, x, &z_right], 0)?;
        // 3 zero-copy stride-2 views: offsets 0, 1, 2 in [2 * t_out + 2, c_in].
        let even_odd = x_pad.try_slice(0, 0, 2 * t_out)?.try_reshape(&[t_out, 2, c_in])?;
        let x0 = even_odd.try_slice(1, 0, 1)?.try_reshape(&[t_out, c_in])?;
        let x1 = even_odd.try_slice(1, 1, 2)?.try_reshape(&[t_out, c_in])?;
        let x2 = x_pad
            .try_slice(0, 2, 2 + 2 * t_out)?
            .try_reshape(&[t_out, 2, c_in])?
            .try_slice(1, 0, 1)?
            .try_reshape(&[t_out, c_in])?;
        Array::try_concatenate(&[&x0, &x1, &x2], -1)?
    };
    w.forward_with(&x_col, mm)
}

/// Zero-copy `AvgPool1d(k=2, s=2)` in `F32`: `(x_even + x_odd) * 0.5` (`Role::Elementwise`, `0-ULP` GPU == CPU).
pub fn avg_pool1d_k2_s2(x: &Array) -> Result<Array> {
    if x.ndim() != 2 {
        return Err(Error::InvalidArgument(format!(
            "audio avg_pool1d: expected 2-D [T, C], got {:?}",
            x.shape()
        )));
    }
    let (t, c) = (x.shape()[0], x.shape()[1]);
    if t < 2 {
        return Err(Error::InvalidArgument(format!(
            "audio avg_pool1d: input length {t} < 2"
        )));
    }
    let n_out = t / 2;
    let x32 = if x.dtype() == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let pairs = x32.try_slice(0, 0, n_out * 2)?.try_reshape(&[n_out, 2, c])?;
    let even = pairs.try_slice(1, 0, 1)?.try_reshape(&[n_out, c])?;
    let odd = pairs.try_slice(1, 1, 2)?.try_reshape(&[n_out, c])?;
    let sum = even.try_binary(&odd, BinaryOp::Add)?;
    sum.try_binary(&Array::scalar(0.5, x.device())?, BinaryOp::Mul)
}

impl<T: TensorShape, L: LinearShape> WhisperAudio<T, L> {
    pub(super) fn load(g: &impl ProjectorWeights<Tensor = T, Linear = L>, c: &AudioConfig, dev: Device) -> Result<Self> {
        let use_silu = g.header().get("clip.use_silu").and_then(|v| v.as_bool()) == Some(true);
        if use_silu {
            return Err(Error::Unsupported(
                "mmproj: clip.use_silu=true is not supported for qwen2.5o".into(),
            ));
        }
        let use_gelu = g.header().get("clip.use_gelu").and_then(|v| v.as_bool());
        let use_gelu_erf = g.header().get("clip.use_gelu_erf").and_then(|v| v.as_bool()) == Some(true);
        let gelu = if use_gelu_erf {
            GeluVariant::Erf
        } else if use_gelu == Some(false) {
            return Err(Error::Unsupported(
                "mmproj: QuickGELU (clip.use_gelu=false) is not supported".into(),
            ));
        } else {
            GeluVariant::Tanh
        };

        let conv1 = load_conv1d_linear(g, "a.conv1d.0", c.n_embd, c.num_mel_bins)?;
        let conv2 = load_conv1d_linear(g, "a.conv1d.1", c.n_embd, c.n_embd)?;

        let pos_embd = if g.has("a.position_embd.weight") {
            let p = g.tensor_f32("a.position_embd.weight")?;
            if p.ndim() != 2 || p.shape()[0] == 0 || p.shape()[1] != c.n_embd {
                return Err(Error::Format(format!(
                    "mmproj: a.position_embd.weight has shape {:?}, expected [>=1, {}]",
                    p.shape(),
                    c.n_embd
                )));
            }
            p
        } else {
            g.generated(&[MAX_AUDIO_TOKENS_PER_CLIP, c.n_embd], || sinusoidal_pos_table(MAX_AUDIO_TOKENS_PER_CLIP, c.n_embd, dev))?
        };

        let ln = |n: &str| -> Result<(T, T)> {
            Ok((g.tensor_f32(&format!("{n}.weight"))?, g.tensor_f32(&format!("{n}.bias"))?))
        };
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("a.blk.{i}");
            let layer = WhisperLayer {
                ln1: ln(&format!("{b}.ln1"))?,
                q: g.linear(&format!("{b}.attn_q"), true)?,
                k: g.linear_opt_bias(&format!("{b}.attn_k"))?,
                v: g.linear(&format!("{b}.attn_v"), true)?,
                o: g.linear(&format!("{b}.attn_out"), true)?,
                ln2: ln(&format!("{b}.ln2"))?,
                up: g.linear(&format!("{b}.ffn_up"), true)?,
                down: g.linear(&format!("{b}.ffn_down"), true)?,
            };
            if layer.q.in_features() != c.n_embd
                || layer.q.out_features() != c.n_embd
                || layer.k.out_features() != c.n_embd
                || layer.v.out_features() != c.n_embd
                || layer.o.out_features() != c.n_embd
                || layer.up.out_features() != c.n_ff
                || layer.down.in_features() != c.n_ff
                || layer.down.out_features() != c.n_embd
            {
                return Err(Error::Format(format!(
                    "mmproj: audio layer {i} projections do not match n_embd / n_ff"
                )));
            }
            layers.push(layer);
        }
        let post_ln = ln("a.post_ln")?;
        let proj = if g.has("mm.a.mlp.0.weight") && g.has("mm.a.mlp.2.weight") {
            let p0 = g.linear_opt_bias("mm.a.mlp.0")?;
            let p2 = g.linear_opt_bias("mm.a.mlp.2")?;
            check_mlp_proj(&p0, &p2, c)?;
            AudioProjector::Mlp(p0, p2)
        } else if g.has("mm.a.0.weight") && g.has("mm.a.2.weight") {
            let p0 = g.linear_opt_bias("mm.a.0")?;
            let p2 = g.linear_opt_bias("mm.a.2")?;
            check_mlp_proj(&p0, &p2, c)?;
            AudioProjector::Mlp(p0, p2)
        } else if g.has("mm.a.0.weight") {
            let p0 = g.linear_opt_bias("mm.a.0")?;
            check_single_proj(&p0, c)?;
            AudioProjector::Single(p0)
        } else if g.has("a.proj.weight") {
            let p0 = g.linear_opt_bias("a.proj")?;
            check_single_proj(&p0, c)?;
            AudioProjector::Single(p0)
        } else {
            return Err(Error::Format(
                "mmproj: missing audio projector weights (expected mm.a.mlp.{0,2}, mm.a.{0,2}, mm.a.0, or a.proj)".into(),
            ));
        };
        Ok(WhisperAudio { conv1, conv2, pos_embd, gelu, layers, post_ln, proj })
    }

}

pub(super) fn read_position_rows(header: &Header, config: &AudioConfig) -> Result<(usize, u64)> {
    let weights = HeaderWeights::new(header);
    let encoder = WhisperAudio::load(&weights, config, Device::Cpu)?;
    Ok((encoder.pos_embd.shape()[0], weights.bytes()))
}

pub(super) fn plan_mel_frames(stack_factor: usize, max_pos: usize, t_in: usize) -> Result<usize> {
    let n_tokens = super::wav::audio_tokens_for_mel_frames(t_in, stack_factor)?;
    let t_out = t_in.div_ceil(2);
    if t_out > max_pos {
        return Err(Error::InvalidArgument(format!(
            "audio sequence length {t_out} exceeds position table length {max_pos}"
        )));
    }
    Ok(n_tokens)
}

impl WhisperAudio {
    pub(super) fn position_rows(&self) -> usize { self.pos_embd.shape()[0] }

    /// Validate mel frame count against the `<= 1500` output-token cap, `AvgPool1d` minimum length,
    /// and positional embedding table rows BEFORE allocating any Conv1 buffers.
    pub(super) fn plan_mel_frames(&self, c: &AudioConfig, t_in: usize) -> Result<usize> {
        plan_mel_frames(c.stack_factor, self.pos_embd.shape()[0], t_in)
    }

    /// Execute the validated Conv1 (host im2col) + Conv2 (device stride-2 im2col) stem, returning
    /// `(conv1_pre_gelu, conv2_pre_gelu, conv2_post_gelu)`.
    pub(super) fn forward_stem(
        &self,
        c: &AudioConfig,
        mel_data: &[f32],
        t_in: usize,
        dev: Device,
        mm: MatmulImpl,
    ) -> Result<(Array, Array, Array)> {
        let _ = self.plan_mel_frames(c, t_in)?;
        // 1. Conv1 (128 -> n_embd, k=3, s=1, p=1): host im2col [T_in, 384] -> 1 Linear::forward_with + GELU.
        let col1 = mel::im2col_conv1_k3_s1_p1(mel_data, t_in, c.num_mel_bins)?;
        let x_col1 = Array::from_slice(&col1, &[t_in, 3 * c.num_mel_bins], dev)?;
        let c1 = self.conv1.forward_with(&x_col1, mm)?;
        let c1_act = apply_gelu_variant(&c1, self.gelu)?;

        // 2. Conv2 (n_embd -> n_embd, k=3, s=2, p=1): GPU Concat + stride-2 Views + Linear::forward_with + GELU.
        let c2 = conv1d_checked(&c1_act, &self.conv2, 3, 2, mm)?;
        let c2_act = apply_gelu_variant(&c2, self.gelu)?;
        Ok((c1, c2, c2_act))
    }

    /// Encode row-major `F32 [t_in, 128]` log-mel spectrogram into `F32 [n_tokens, projection_dim]`.
    pub(super) fn forward(
        &self,
        c: &AudioConfig,
        mel_data: &[f32],
        t_in: usize,
        dev: Device,
        exec: ExecMode,
    ) -> Result<Array> {
        let mm = match exec {
            ExecMode::Fast => MatmulImpl::Fast,
            _ => MatmulImpl::Exact,
        };
        let (_, _, mut x) = self.forward_stem(c, mel_data, t_in, dev, mm)?;
        let t_out = x.shape()[0];

        // 3. Add positional embeddings once after Conv2 + GELU (bounds checked in `plan_mel_frames`).
        let pos = self.pos_embd.try_slice(0, 0, t_out)?;
        let pos = if pos.dtype() == x.dtype() { pos } else { pos.try_astype(x.dtype())? };
        x = x.try_binary(&pos, BinaryOp::Add)?;

        // 4. Chunked Pre-LN bidirectional transformer (`W = n_window / 2`).
        let win = c.n_window / 2;
        let n_full = t_out / win;
        let t_rem = t_out % win;
        let d = c.head_dim();
        let scale = 1.0 / (d as f32).sqrt();

        for l in &self.layers {
            let hn = x.try_layer_norm(&l.ln1.0, &l.ln1.1, c.eps)?;
            let q_all = l.q.forward_with(&hn, mm)?;
            let k_all = l.k.forward_with(&hn, mm)?;
            let v_all = l.v.forward_with(&hn, mm)?;
            let attn = run_chunked_attn(&q_all, &k_all, &v_all, c, n_full, win, t_rem, scale, exec)?;
            x = x.try_binary(&l.o.forward_with(&attn, mm)?, BinaryOp::Add)?;

            let hn = x.try_layer_norm(&l.ln2.0, &l.ln2.1, c.eps)?;
            let act = apply_gelu_variant(&l.up.forward_with(&hn, mm)?, self.gelu)?;
            x = x.try_binary(&l.down.forward_with(&act, mm)?, BinaryOp::Add)?;
        }

        // 5. Final LayerNorm -> optional AvgPool1d(k=2, s=2) -> fc_audio -> F32.
        let x = x.try_layer_norm(&self.post_ln.0, &self.post_ln.1, c.eps)?;
        let x = if c.stack_factor == 2 { avg_pool1d_k2_s2(&x)? } else { x };
        let y = match &self.proj {
            AudioProjector::Mlp(p0, p2) => {
                let h = apply_gelu_variant(&p0.forward_with(&x, mm)?, self.gelu)?;
                p2.forward_with(&h, mm)?
            }
            AudioProjector::Single(p0) => p0.forward_with(&x, mm)?,
        };
        if y.dtype() != Dtype::F32 { y.try_astype(Dtype::F32) } else { Ok(y) }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chunked_attn(
    q_all: &Array,
    k_all: &Array,
    v_all: &Array,
    c: &AudioConfig,
    n_full: usize,
    win: usize,
    t_rem: usize,
    scale: f32,
    exec: ExecMode,
) -> Result<Array> {
    let d = c.head_dim();
    let full_len = n_full * win;
    let full_out = if n_full > 0 {
        let prep = |a: &Array| -> Result<Array> {
            a.try_slice(0, 0, full_len)?
                .try_reshape(&[n_full, win, c.n_head, d])?
                .try_transpose(&[0, 2, 1, 3])
        };
        let a = bidirectional_attention_unbiased(&prep(q_all)?, &prep(k_all)?, &prep(v_all)?, scale, AttnMask::None, exec)?;
        Some(a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[full_len, c.n_embd])?)
    } else {
        None
    };
    let tail_out = if t_rem > 0 {
        let prep = |a: &Array| -> Result<Array> {
            a.try_slice(0, full_len, full_len + t_rem)?
                .try_reshape(&[1, t_rem, c.n_head, d])?
                .try_transpose(&[0, 2, 1, 3])
        };
        let a = bidirectional_attention_unbiased(&prep(q_all)?, &prep(k_all)?, &prep(v_all)?, scale, AttnMask::None, exec)?;
        Some(a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[t_rem, c.n_embd])?)
    } else {
        None
    };
    match (full_out, tail_out) {
        (Some(f), Some(t)) => Array::try_concatenate(&[&f, &t], 0),
        (Some(f), None) => Ok(f),
        (None, Some(t)) => Ok(t),
        (None, None) => Err(Error::InvalidArgument("audio attention: empty sequence".into())),
    }
}

fn check_mlp_proj(p0: &impl LinearShape, p2: &impl LinearShape, c: &AudioConfig) -> Result<()> {
    if p0.in_features() != c.n_embd
        || p0.out_features() != p2.in_features()
        || p2.out_features() != c.projection_dim
    {
        return Err(Error::Format(
            "mmproj: audio projector shapes do not match n_embd / projection_dim".into(),
        ));
    }
    Ok(())
}

fn check_single_proj(p0: &impl LinearShape, c: &AudioConfig) -> Result<()> {
    if p0.in_features() != c.n_embd || p0.out_features() != c.projection_dim {
        return Err(Error::Format(
            "mmproj: audio projector shapes do not match n_embd / projection_dim".into(),
        ));
    }
    Ok(())
}
