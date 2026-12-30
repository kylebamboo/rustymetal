//! `pixtral` encoder (Mistral Small 4, docs/VISION.md): a bias-free RMSNorm ViT (patch
//! convolution, `pre_ln`, SwiGLU blocks) with 2-D RoPE, then the Mistral 3 projector: RMSNorm,
//! a 2x2 patch merger (`unfold` -> linear), `mm.1` -> GELU -> `mm.2`, and the `[IMG_BREAK]`
//! embedding appended after every row of merged tokens except the last.
//!
//! The RoPE pairs adjacent features (the GGUF's `attn_q` / `attn_k` rows are stored permuted for
//! it): the first half of each head rotates by the patch row, the second half by the column,
//! the second half's frequencies shifted by `theta^(-2 / head_dim)`.

use super::weights::{LinearShape, ProjectorWeights, TensorShape};
use super::VisionConfig;
use crate::gguf::Value;
use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

const NEMOCHONK_ROTARY_MISMATCH_ERR: &str = "mmproj: pixtral rotary pair layout mismatch for nemochonk";

/// Validate that a Pixtral mmproj GGUF uses adjacent-pair (`traditional = true`) 2-D rotary
/// layout matching `PixtralVit` (never NeoX half-split pairs) and carries `v.token_embd.img_break`
/// and complete projector biases if biased.
pub(super) fn validate_nemochonk_mmproj(g: &impl ProjectorWeights, c: &VisionConfig) -> Result<()> {
    let d = c.head_dim();
    if d == 0 || !d.is_multiple_of(4) {
        return Err(Error::Format(NEMOCHONK_ROTARY_MISMATCH_ERR.into()));
    }
    if let Some(rd) = g.header().get("clip.vision.rope.dimension_count").and_then(Value::as_u64)
        && usize::try_from(rd).ok() != Some(d)
    {
        return Err(Error::Format(NEMOCHONK_ROTARY_MISMATCH_ERR.into()));
    }
    for key in ["clip.vision.rope_type", "clip.vision.attention.rope_type"] {
        if let Some(v) = g.header().get(key) {
            let ok = if let Some(s) = v.as_str() {
                matches!(
                    s.to_ascii_lowercase().as_str(),
                    "normal" | "norm" | "interleaved" | "traditional" | "pixtral"
                )
            } else {
                v.as_u64() == Some(0)
            };
            if !ok {
                return Err(Error::Format(NEMOCHONK_ROTARY_MISMATCH_ERR.into()));
            }
        }
    }
    for key in ["clip.vision.rope_neox", "clip.vision.attention.rope_neox", "clip.vision.use_neox_rope"] {
        if g.header().get(key).and_then(Value::as_bool) == Some(true) {
            return Err(Error::Format(NEMOCHONK_ROTARY_MISMATCH_ERR.into()));
        }
    }
    for key in ["clip.vision.rope_interleaved", "clip.vision.attention.rope_interleaved"] {
        if g.header().get(key).and_then(Value::as_bool) == Some(false) {
            return Err(Error::Format(NEMOCHONK_ROTARY_MISMATCH_ERR.into()));
        }
    }
    let Some(brk) = g.info("v.token_embd.img_break") else {
        return Err(Error::Format("mmproj: missing tensor v.token_embd.img_break".into()));
    };
    if brk.shape() != [c.projection_dim] {
        return Err(Error::Format(format!(
            "mmproj: v.token_embd.img_break has shape {:?}, expected [{}]",
            brk.shape(),
            c.projection_dim
        )));
    }
    if g.has("mm.1.bias") != g.has("mm.2.bias") {
        let missing = if g.has("mm.1.bias") { "mm.2.bias" } else { "mm.1.bias" };
        return Err(Error::Format(format!("mmproj: missing tensor {missing}")));
    }
    Ok(())
}

struct Layer<T = Array, L = Linear> {
    ln1: T,
    q: L,
    k: L,
    v: L,
    o: L,
    ln2: T,
    gate: L,
    up: L,
    down: L,
}

pub(super) struct PixtralVit<T = Array, L = Linear> {
    /// `[n_embd, 3 * p * p]` F32, features ordered (channel, row, column)
    patch: T,
    pre_ln: T,
    layers: Vec<Layer<T, L>>,
    input_norm: T,
    merger: L,
    mm1: L,
    mm2: L,
    /// `[1, projection_dim]` F32
    img_break: T,
}

impl<T: TensorShape, L: LinearShape> PixtralVit<T, L> {
    pub(super) fn load(g: &impl ProjectorWeights<Tensor = T, Linear = L>, c: &VisionConfig) -> Result<Self> {
        let p = c.patch_size;
        if c.head_dim() == 0 || !c.head_dim().is_multiple_of(4) {
            return Err(Error::Format("mmproj: pixtral head_dim must be a positive multiple of 4".into()));
        }
        let patch = g.tensor_f32("v.patch_embd.weight")?;
        if patch.shape() != [c.n_embd, 3, p, p] {
            return Err(Error::Format(format!("mmproj: v.patch_embd.weight has shape {:?}, expected [{}, 3, {p}, {p}]", patch.shape(), c.n_embd)));
        }
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("v.blk.{i}");
            let layer = Layer {
                ln1: g.tensor_f32(&format!("{b}.ln1.weight"))?,
                q: g.linear(&format!("{b}.attn_q"), false)?,
                k: g.linear(&format!("{b}.attn_k"), false)?,
                v: g.linear(&format!("{b}.attn_v"), false)?,
                o: g.linear(&format!("{b}.attn_out"), false)?,
                ln2: g.tensor_f32(&format!("{b}.ln2.weight"))?,
                gate: g.linear(&format!("{b}.ffn_gate"), false)?,
                up: g.linear(&format!("{b}.ffn_up"), false)?,
                down: g.linear(&format!("{b}.ffn_down"), false)?,
            };
            if layer.q.out_features() != c.n_embd || layer.up.out_features() != c.n_ff {
                return Err(Error::Format(format!("mmproj: layer {i} projections do not match n_embd / n_ff")));
            }
            layers.push(layer);
        }
        let merger = g.linear("mm.patch_merger", false)?;
        if g.has("mm.1.bias") != g.has("mm.2.bias") {
            let missing = if g.has("mm.1.bias") { "mm.2.bias" } else { "mm.1.bias" };
            return Err(Error::Format(format!("mmproj: missing tensor {missing}")));
        }
        let (mm1, mm2) = (g.linear_opt_bias("mm.1")?, g.linear_opt_bias("mm.2")?);
        if merger.in_features() != c.n_merge * c.n_merge * c.n_embd
            || merger.out_features() != c.n_embd
            || mm1.in_features() != c.n_embd
            || mm1.out_features() != mm2.in_features()
            || mm2.out_features() != c.projection_dim
        {
            return Err(Error::Format("mmproj: pixtral projector shapes do not match n_embd / spatial_merge_size / projection_dim".into()));
        }
        let img_break = g.tensor_f32("v.token_embd.img_break")?;
        if img_break.shape() != [c.projection_dim] {
            return Err(Error::Format(format!("mmproj: v.token_embd.img_break has shape {:?}, expected [{}]", img_break.shape(), c.projection_dim)));
        }
        Ok(PixtralVit {
            patch: patch.reshape(&[c.n_embd, 3 * p * p])?,
            pre_ln: g.tensor_f32("v.pre_ln.weight")?,
            layers,
            input_norm: g.tensor_f32("mm.input_norm.weight")?,
            merger,
            mm1,
            mm2,
            img_break: img_break.reshape(&[1, c.projection_dim])?,
        })
    }

}

impl PixtralVit {
    /// `planar`: normalised `[3, h, w]` f32. Returns F32 `[tokens, projection_dim]` with
    /// `tokens = rows * cols + rows - 1` (see the module docs).
    pub(super) fn forward(&self, c: &VisionConfig, planar: &[f32], w: usize, h: usize, dev: Device, exec: ExecMode) -> Result<Array> {
        let (p, m) = (c.patch_size, c.n_merge);
        let (gw, gh) = (w / p, h / p);
        if gw % m != 0 || gh % m != 0 || planar.len() != 3 * w * h {
            return Err(Error::InvalidArgument(format!("pixtral encoder needs a {}-aligned image, got {w}x{h}", m * p)));
        }
        let n = gw * gh;
        let mm = match exec {
            ExecMode::Fast => MatmulImpl::Fast,
            _ => MatmulImpl::Exact,
        };
        // patch rows in raster order: features (channel, ky, kx)
        let k = 3 * p * p;
        let mut rows = vec![0f32; n * k];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut rows[(py * gw + px) * k..(py * gw + px + 1) * k];
                for ch in 0..3 {
                    for ky in 0..p {
                        let src = ch * w * h + (py * p + ky) * w + px * p;
                        dst[ch * p * p + ky * p..ch * p * p + ky * p + p].copy_from_slice(&planar[src..src + p]);
                    }
                }
            }
        }
        let xp = Array::from_slice(&rows, &[n, k], dev)?;
        let mut x = mm.matmul(&xp, &self.patch.try_t()?)?.try_rms_norm(&self.pre_ln, c.eps)?;

        // 2-D RoPE over adjacent pairs: first 16 pairs by row, the rest by column
        let d = c.head_dim();
        let half = d / 2;
        let quarter = half / 2;
        let inv_h = reference::rope::default_inv_freq(half, c.rope_theta);
        let odd = c.rope_theta.powf(-2.0 / d as f64);
        let inv2: Vec<f64> = inv_h.iter().chain(inv_h.iter().map(|f| f * odd).collect::<Vec<_>>().iter()).copied().collect();
        if inv_h.len() != quarter {
            return Err(Error::Internal("pixtral rope frequency count".into()));
        }
        let mut posv = Vec::with_capacity(n * half);
        for py in 0..gh {
            for px in 0..gw {
                posv.extend(std::iter::repeat_n(py as u32, quarter));
                posv.extend(std::iter::repeat_n(px as u32, half - quarter));
            }
        }
        let (cos, sin) = crate::rope::position_tables(&posv, &inv2, dev)?;
        let scale = 1.0 / (d as f32).sqrt();

        for l in &self.layers {
            let hn = x.try_rms_norm(&l.ln1, c.eps)?;
            let head = |a: &Array| -> Result<Array> { a.try_reshape(&[1, n, c.n_head, d])?.try_transpose(&[0, 2, 1, 3]) };
            let q = head(&l.q.forward_with(&hn, mm)?)?.try_rope(&cos, &sin, true)?;
            let kk = head(&l.k.forward_with(&hn, mm)?)?.try_rope(&cos, &sin, true)?;
            let v = head(&l.v.forward_with(&hn, mm)?)?;
            let a = Array::try_attention(&q, &kk, &v, scale, AttnMask::None)?;
            let a = a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[n, c.n_embd])?;
            x = x.try_binary(&l.o.forward_with(&a, mm)?, BinaryOp::Add)?;
            let hn = x.try_rms_norm(&l.ln2, c.eps)?;
            let g = l.gate.forward_with(&hn, mm)?;
            let act = Array::try_swiglu(&g, &l.up.forward_with(&hn, mm)?)?;
            x = x.try_binary(&l.down.forward_with(&act, mm)?, BinaryOp::Add)?;
        }

        // projector: RMSNorm, unfold m x m patches (channel-major (c, ky, kx)), merge, MLP
        let x = x.try_rms_norm(&self.input_norm, c.eps)?.try_astype(Dtype::F32)?.to_vec()?;
        let (e, mw, mh) = (c.n_embd, gw / m, gh / m);
        let mut unfolded = vec![0f32; mw * mh * m * m * e];
        for oy in 0..mh {
            for ox in 0..mw {
                let dst = (oy * mw + ox) * m * m * e;
                for ch in 0..e {
                    for ky in 0..m {
                        for kx in 0..m {
                            unfolded[dst + ch * m * m + ky * m + kx] = x[((oy * m + ky) * gw + ox * m + kx) * e + ch];
                        }
                    }
                }
            }
        }
        let merged = self.merger.forward_with(&Array::from_slice(&unfolded, &[mw * mh, m * m * e], dev)?, mm)?;
        let y = self.mm1.forward_with(&merged, mm)?;
        let y = crate::gemma4::gelu_tanh_f32(&y)?;
        let y = self.mm2.forward_with(&y, mm)?.try_astype(Dtype::F32)?.to_vec()?;
        // [IMG_BREAK] after each row except the last
        let (pd, brk) = (c.projection_dim, self.img_break.to_vec()?);
        let mut out = Vec::with_capacity((mw * mh + mh - 1) * pd);
        for r in 0..mh {
            out.extend_from_slice(&y[r * mw * pd..(r + 1) * mw * pd]);
            if r + 1 < mh {
                out.extend_from_slice(&brk);
            }
        }
        Array::from_slice(&out, &[mw * mh + mh - 1, pd], dev)
    }
}
