//! Element-wise maths (owned `erf` / GELU, L2 normalisation, ALiBi), pooling + projection heads,
//! and the shared bidirectional attention used by every encoder family.

use crate::nn::activations::bidirectional_attention_unbiased;
use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};
use super::{GeluKind, Pooling};

/// Owned 2-region `F32` `erf(z)` graph (`|err| <= 1.8e-7`, `<= 3` ULP everywhere).
pub fn erf_f32(z: &Array) -> Result<Array> {
    crate::nn::activations::erf_f32(z)
}

/// Owned `F32` exact-`erf` GELU: `(0.5 * x) * (1 + erf(x * (1 / sqrt(2))))`, returning `+0.0`
/// for `x <= -10.0`.
pub fn gelu_erf_f32(x: &Array) -> Result<Array> {
    crate::nn::activations::gelu_erf_f32(x)
}

/// The shared embedding L2 normalisation (`x / max(||x||_2, 1e-12)`), defined in [`crate::embed`].
pub use crate::embed::l2_normalize_f32;

/// Compute bidirectional ALiBi attention slopes for `num_heads` heads (Press et al. 2022 / Jina-v2).
pub(crate) fn alibi_slopes(num_heads: usize) -> Vec<f32> {
    let closest_pow2 = 1usize << (usize::BITS - 1 - num_heads.leading_zeros());
    let base = 2.0_f64.powf(-8.0 / (closest_pow2 as f64));
    let mut slopes = Vec::with_capacity(num_heads);
    for i in 1..=closest_pow2 {
        slopes.push(base.powi(i as i32) as f32);
    }
    if closest_pow2 < num_heads {
        let extra_base = 2.0_f64.powf(-4.0 / (closest_pow2 as f64));
        let rem = num_heads - closest_pow2;
        for i in 0..rem {
            slopes.push(extra_base.powi((2 * i + 1) as i32) as f32);
        }
    }
    slopes
}

/// Symmetric bidirectional ALiBi bias `[1, H, T, T]` in `F32`:
/// `bias[0, h, i, j] = (-slope[h]) * |i - j|`, built on `device` from a `[T, T]` host distance
/// table and the `H` slopes (the host never holds the `H * T * T` tensor).
pub(crate) fn alibi_bias_f32(num_heads: usize, seq_len: usize, device: Device) -> Result<Array> {
    let neg: Vec<f32> = alibi_slopes(num_heads).iter().map(|m| -m).collect();
    let mut dist = Vec::with_capacity(seq_len * seq_len);
    for i in 0..seq_len {
        dist.extend((0..seq_len).map(|j| i.abs_diff(j) as f32));
    }
    let slopes = Array::from_slice(&neg, &[1, num_heads, 1, 1], device)?;
    let dist = Array::from_slice(&dist, &[1, 1, seq_len, seq_len], device)?;
    slopes.try_binary(&dist, BinaryOp::Mul)
}

pub(crate) fn apply_gelu(x: &Array, kind: GeluKind) -> Result<Array> {
    let h32 = if x.dtype() == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let act32 = match kind {
        GeluKind::Erf => gelu_erf_f32(&h32)?,
        GeluKind::Tanh => crate::gemma4::gelu_tanh_f32(&h32)?,
    };
    if x.dtype() == Dtype::F32 { Ok(act32) } else { act32.try_astype(x.dtype()) }
}

pub(crate) fn slice_matryoshka(x: &Array, dim: Option<usize>, full_dim: usize) -> Result<Array> {
    let Some(d) = dim else { return Ok(x.clone()) };
    if d == 0 || d > full_dim {
        return Err(Error::InvalidArgument(format!(
            "Matryoshka truncation dim {d} must be in 1..={full_dim}"
        )));
    }
    if d == full_dim { Ok(x.clone()) } else { x.try_slice(-1, 0, d) }
}

/// Shared single-sequence pooling, optional SentenceTransformers Dense projection chain,
/// Matryoshka truncation, and optional `F32` L2 normalisation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_and_project(
    h: &Array,
    t: usize,
    hidden_size: usize,
    mode: Pooling,
    dense_head: &[Linear],
    mm: MatmulImpl,
    dim: Option<usize>,
    normalize: bool,
) -> Result<Array> {
    let mut out = match mode {
        Pooling::None => h.clone(),
        Pooling::Cls => h.try_slice(0, 0, 1)?.try_reshape(&[hidden_size])?,
        Pooling::Last => h.try_slice(0, t - 1, t)?.try_reshape(&[hidden_size])?,
        Pooling::Mean => h.try_mean_axes(&[0], false)?,
    };
    for proj in dense_head {
        let target_dt = match proj {
            Linear::Dense { w, .. } => Some(w.dtype()),
            _ => None,
        };
        if let Some(dt) = target_dt
            && out.dtype() != dt
        {
            out = out.try_astype(dt)?;
        }
        if out.ndim() == 1 {
            let in_d = out.shape()[0];
            let y = proj.forward_with(&out.try_reshape(&[1, in_d])?, mm)?;
            out = y.try_reshape(&[proj.out_features()])?;
        } else {
            out = proj.forward_with(&out, mm)?;
        }
    }
    let full_dim = dense_head.last().map_or(hidden_size, Linear::out_features);
    out = slice_matryoshka(&out, dim, full_dim)?;
    if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
}

/// Shared ragged-batch pooling, optional SentenceTransformers Dense projection chain,
/// Matryoshka truncation, and optional `F32` L2 normalisation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_and_project_batch(
    h: &Array,
    lengths: &[usize],
    hidden_size: usize,
    mode: Pooling,
    dense_head: &[Linear],
    mm: MatmulImpl,
    dim: Option<usize>,
    normalize: bool,
) -> Result<Array> {
    let b = lengths.len();
    let t_max = h.shape()[1];
    let dev = h.device();
    let mut out = match mode {
        Pooling::Cls => h.try_slice(1, 0, 1)?.try_reshape(&[b, hidden_size])?,
        Pooling::Last => {
            let mut rows = Vec::with_capacity(b);
            for (bi, &len) in lengths.iter().enumerate() {
                rows.push(
                    h.try_slice(0, bi, bi + 1)?
                        .try_slice(1, len - 1, len)?
                        .try_reshape(&[1, hidden_size])?,
                );
            }
            let refs: Vec<&Array> = rows.iter().collect();
            Array::try_concatenate(&refs, 0)?
        }
        Pooling::Mean => {
            let h32 = h.try_astype(Dtype::F32)?;
            let mut valid = Vec::with_capacity(b * t_max);
            let mut inv_lens = Vec::with_capacity(b);
            for &len in lengths {
                valid.extend(std::iter::repeat_n(1.0_f32, len));
                valid.extend(std::iter::repeat_n(0.0_f32, t_max - len));
                inv_lens.push(1.0 / (len as f32));
            }
            let m = Array::from_slice(&valid, &[b, t_max, 1], dev)?;
            let sum = h32.try_binary(&m, BinaryOp::Mul)?.try_sum_axes(&[1], false)?;
            let inv = Array::from_slice(&inv_lens, &[b, 1], dev)?;
            sum.try_binary(&inv, BinaryOp::Mul)?.try_astype(h.dtype())?
        }
        Pooling::None => {
            return Err(Error::InvalidArgument("batched pooling requires Cls, Mean, or Last".into()));
        }
    };
    for proj in dense_head {
        let target_dt = match proj {
            Linear::Dense { w, .. } => Some(w.dtype()),
            _ => None,
        };
        if let Some(dt) = target_dt
            && out.dtype() != dt
        {
            out = out.try_astype(dt)?;
        }
        out = proj.forward_with(&out, mm)?;
    }
    let full_dim = dense_head.last().map_or(hidden_size, Linear::out_features);
    out = slice_matryoshka(&out, dim, full_dim)?;
    if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
}

/// Shared bidirectional attention defaulting to Tier-2 exact (`ExecMode::Exact`).
pub(crate) fn bidirectional_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask,
    bias_f32: Option<&Array>,
    key_mask_f32: Option<&Array>,
) -> Result<Array> {
    bidirectional_attention_with(q, k, v, scale, mask, bias_f32, key_mask_f32, ExecMode::Exact)
}

/// Shared bidirectional attention supporting:
/// - Tier-1 `Array::try_fast_flash_attention` (`AttnMask::None` or `AttnMask::BidirectionalWindow`)
///   when `exec_mode == ExecMode::Fast` and no additive bias or ragged key-padding mask is present.
/// - Tier-2 (`0-ULP GPU == CPU`) fused `Array::try_attention` under `ExecMode::Exact` when no
///   additive bias or ragged key-padding mask is present.
/// - Exact `F32`-accumulated biased attention when `bias` (ALiBi / T5 relative position bias)
///   and/or `key_mask_f32` (`[B, 1, 1, T]` with `0.0` / `-inf`) is provided.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bidirectional_attention_with(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask,
    bias_f32: Option<&Array>,
    key_mask_f32: Option<&Array>,
    exec_mode: ExecMode,
) -> Result<Array> {
    if bias_f32.is_none() && key_mask_f32.is_none() {
        return bidirectional_attention_unbiased(q, k, v, scale, mask, exec_mode);
    }
    let dt = q.dtype();
    let dev = q.device();
    let (b, h, tq, hd) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let expand_kv = |x: &Array| -> Result<Array> {
        if hkv == h {
            return Ok(x.clone());
        }
        let rep = h / hkv;
        x.try_reshape(&[b, hkv, 1, tk, hd])?
            .try_broadcast_to(&[b, hkv, rep, tk, hd])?
            .try_reshape(&[b, h, tk, hd])
    };
    let q32 = q.try_astype(Dtype::F32)?;
    let k32 = expand_kv(k)?.try_astype(Dtype::F32)?;
    let v32 = expand_kv(v)?.try_astype(Dtype::F32)?;
    let mut scores = q32.try_matmul(&k32.try_transpose(&[0, 1, 3, 2])?)?;
    if scale != 1.0 {
        scores = scores.try_binary(&Array::scalar(scale, dev)?, BinaryOp::Mul)?;
    }
    if let AttnMask::BidirectionalWindow { half_window } = mask {
        let hw = half_window as usize;
        let mut wmask = Vec::with_capacity(tq * tk);
        for i in 0..tq {
            for j in 0..tk {
                wmask.push(if i.abs_diff(j) <= hw { 0.0_f32 } else { f32::NEG_INFINITY });
            }
        }
        let wm = Array::from_slice(&wmask, &[1, 1, tq, tk], dev)?;
        scores = scores.try_binary(&wm, BinaryOp::Add)?;
    }
    if let Some(bias) = bias_f32 {
        scores = scores.try_binary(bias, BinaryOp::Add)?;
    }
    if let Some(km) = key_mask_f32 {
        scores = scores.try_binary(km, BinaryOp::Add)?;
    }
    let probs = scores.try_softmax(-1)?;
    let out32 = probs.try_matmul(&v32)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}
