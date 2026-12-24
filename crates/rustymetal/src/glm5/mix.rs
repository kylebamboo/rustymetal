//! Shared KDA and DSA-indexer arithmetic for the single-slot forward and the ragged batch forward.
//!
//! Row-local projections (`qkv`, decay, beta, gate, indexer linears) are one function. Recurrent
//! conv / `kda_recurrence_mode` and per-slot RoPE, KPool, and top-k stay in the other. Both
//! callers run this sequence, so a batched `[1, M_tot, …]` projection is the same ops as `B`
//! single-slot projections.

use super::model::{Glm5DsaIndexer, Glm5IdxNorm, Glm5KdaBlock};
use crate::glm5::kpool::dsa_select_topk_kpool_scaled;
use crate::glm5::{index_kpool_compress, kda_recurrence_mode};
use crate::linear::LinearState;
use crate::{Array, BinaryOp, Dtype, Error, Result};

pub(crate) struct KdaFeatures {
    pub qkv_raw: Array,
    pub alpha: Array,
    pub beta: Array,
    /// Gate already shaped `[B, T, Hv, Dv]` in the activation dtype.
    pub g: Array,
}

pub(crate) struct IndexerProjected {
    /// `[B, H_idx, T, D]` f32, before RoPE.
    pub q_pre: Array,
    /// `[B, T, D]` f32.
    pub k_new: Array,
    /// `[B, H_idx, T, 1]` f32.
    pub hw: Array,
    /// Activation dtype of `h_in` for post-Hadamard round-trip (`glm_loop`).
    pub act_dt: Dtype,
}

pub(crate) fn sigmoid_f32(x: &Array, dev: crate::Device) -> Result<Array> {
    let one = Array::scalar(1.0f32, dev)?;
    let denom = x.try_neg()?.try_exp()?.try_binary(&one, BinaryOp::Add)?;
    one.try_binary(&denom, BinaryOp::Div)
}

fn softplus_f32(x: &Array, dev: crate::Device) -> Result<Array> {
    let one = Array::scalar(1.0f32, dev)?;
    let pos = x.try_relu()?;
    let neg_abs = x.try_abs()?.try_neg()?;
    let log1p = neg_abs.try_exp()?.try_binary(&one, BinaryOp::Add)?.try_log()?;
    pos.try_binary(&log1p, BinaryOp::Add)
}

fn l2_norm_last_f32(x: &Array, eps: f32, dev: crate::Device) -> Result<Array> {
    let x32 = x.try_astype(Dtype::F32)?;
    let sq = x32.try_binary(&x32, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?;
    let inv = sq.try_binary(&Array::scalar(eps, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    x32.try_binary(&inv, BinaryOp::Mul)
}

fn zeros_f32(shape: &[usize], dev: crate::Device) -> Result<Array> {
    let n: usize = shape.iter().product();
    Array::from_slice(&vec![0.0f32; n], shape, dev)
}

fn causal_depthwise_conv1d_with_padded(
    x: &Array,
    w: &Array,
    prev_conv: Option<&Array>,
    kk: usize,
) -> Result<(Array, Array, Array)> {
    let &[b, t, c_tot] = x.shape() else {
        return Err(Error::Internal("KDA conv1d: input not 3-D".into()));
    };
    let dev = x.device();
    let x32 = x.try_astype(Dtype::F32)?;
    let hist_len = kk.saturating_sub(1);
    let hist = match prev_conv {
        Some(h) => h.try_astype(Dtype::F32)?,
        None => zeros_f32(&[b, hist_len, c_tot], dev)?,
    };
    let padded = if hist_len > 0 { Array::try_concatenate(&[&hist, &x32], 1)? } else { x32.clone() };
    let new_conv = if hist_len > 0 {
        let total = hist_len + t;
        padded.try_slice(1, total - hist_len, total)?.try_contiguous()?
    } else {
        zeros_f32(&[b, 0, c_tot], dev)?
    };
    let w32 = w.try_astype(Dtype::F32)?;
    let mut acc: Option<Array> = None;
    for tap in 0..kk {
        let x_tap = padded.try_slice(1, tap, tap + t)?;
        let w_tap = w32.try_slice(1, tap, tap + 1)?.try_reshape(&[1, 1, c_tot])?;
        let term = x_tap.try_binary(&w_tap, BinaryOp::Mul)?;
        acc = Some(match acc {
            None => term,
            Some(a) => a.try_binary(&term, BinaryOp::Add)?,
        });
    }
    let y = acc.ok_or_else(|| Error::InvalidArgument("KDA conv_kernel must be >= 1".into()))?;
    let y_silu = y.try_binary(&sigmoid_f32(&y, dev)?, BinaryOp::Mul)?;
    Ok((y_silu, new_conv, padded))
}

/// Stateless KDA projections. Safe to run on a ragged `[1, M_tot, D]` hidden and slice per slot.
pub(crate) fn kda_features(block: &Glm5KdaBlock, h_in: &Array, mm: crate::MatmulImpl) -> Result<KdaFeatures> {
    let &[b, t, _c] = h_in.shape() else {
        return Err(Error::Internal("Glm5KdaBlock: h_in not 3-D".into()));
    };
    let dt = h_in.dtype();
    let dev = h_in.device();
    let qkv_raw = block.qkv.forward_with(h_in, mm)?;

    let f_mid = block.f_a.forward_with(h_in, mm)?;
    let mut f_raw = block.f_b.forward_with(&f_mid, mm)?.try_astype(Dtype::F32)?;
    if let Some(dtb) = &block.dt_bias {
        let db = dtb.try_reshape(&[1, 1, block.hv * block.dk])?.try_astype(Dtype::F32)?;
        f_raw = f_raw.try_binary(&db, BinaryOp::Add)?;
    }
    let f_sp = softplus_f32(&f_raw, dev)?.try_reshape(&[b, t, block.hv, block.dk])?;
    let a_f32 = block.a_log.try_astype(Dtype::F32)?;
    let a_rate = if block.a_negated { a_f32 } else { a_f32.try_exp()? };
    let a_bcast = if a_rate.size() == block.hv {
        a_rate.try_reshape(&[1, 1, block.hv, 1])?
    } else {
        a_rate.try_reshape(&[1, 1, block.hv, block.dk])?
    };
    let decay = f_sp.try_binary(&a_bcast, BinaryOp::Mul)?;
    let alpha = if block.a_negated { decay } else { decay.try_neg()? }.try_exp()?;
    let beta = sigmoid_f32(&block.beta_proj.forward_with(h_in, mm)?.try_astype(Dtype::F32)?, dev)?;

    let g_mid = block.g_a.forward_with(h_in, mm)?;
    let g_raw = match &block.g_b {
        Some(gb) => gb.forward_with(&g_mid, mm)?,
        None => g_mid,
    };
    let g = sigmoid_f32(&g_raw.try_astype(Dtype::F32)?, dev)?
        .try_reshape(&[b, t, block.hv, block.dv])?
        .try_astype(dt)?;
    Ok(KdaFeatures { qkv_raw, alpha, beta, g })
}

/// Conv, L2, and `kda_recurrence_mode` on one slot's features. Returns the gated pre-`o_proj`
/// rows `[B, T, Hv * Dv]`, the committed state, and per-step snapshots when `capture_spec`.
pub(crate) fn kda_recur(
    block: &Glm5KdaBlock,
    feats: &KdaFeatures,
    prev_state: Option<&LinearState>,
    fast: bool,
    capture_spec: bool,
) -> Result<(Array, LinearState, Option<Vec<LinearState>>)> {
    let &[b, t, _c] = feats.qkv_raw.shape() else {
        return Err(Error::Internal("Glm5KdaBlock: qkv_raw not 3-D".into()));
    };
    let dt = feats.g.dtype();
    let dev = feats.qkv_raw.device();
    let (qkv, new_conv, padded) = causal_depthwise_conv1d_with_padded(
        &feats.qkv_raw,
        &block.conv_weight,
        prev_state.map(|s| &s.conv),
        block.conv_kernel,
    )?;
    let qk_dim = block.hk * block.dk;
    let v_dim = block.hv * block.dv;
    let q_raw = qkv.try_slice(2, 0, qk_dim)?.try_reshape(&[b, t, block.hk, block.dk])?;
    let k_raw = qkv.try_slice(2, qk_dim, 2 * qk_dim)?.try_reshape(&[b, t, block.hk, block.dk])?;
    let v = qkv.try_slice(2, 2 * qk_dim, 2 * qk_dim + v_dim)?.try_reshape(&[b, t, block.hv, block.dv])?;
    let q_scale = Array::scalar(reference::ops::rsqrt(block.dk as f32), dev)?;
    let q = l2_norm_last_f32(&q_raw, 1e-6, dev)?.try_binary(&q_scale, BinaryOp::Mul)?;
    let k = l2_norm_last_f32(&k_raw, 1e-6, dev)?;
    let (alpha, beta) = (&feats.alpha, &feats.beta);

    let s_prev = match prev_state {
        Some(st) => st.s.clone(),
        None => zeros_f32(&[b, block.hv, block.dv, block.dk], dev)?,
    };
    let (s_new, y, spec_states) = if capture_spec && t > 1 {
        let hist_len = block.conv_kernel.saturating_sub(1);
        let c_tot = feats.qkv_raw.shape()[2];
        let mut s_cur = s_prev;
        let mut y_steps = Vec::with_capacity(t);
        let mut states = Vec::with_capacity(t);
        for step in 0..t {
            let q_s = q.try_slice(1, step, step + 1)?;
            let k_s = k.try_slice(1, step, step + 1)?;
            let v_s = v.try_slice(1, step, step + 1)?;
            let a_s = alpha.try_slice(1, step, step + 1)?;
            let b_s = beta.try_slice(1, step, step + 1)?;
            let (s_next, y_s) = kda_recurrence_mode(&q_s, &k_s, &v_s, &a_s, &b_s, &s_cur, fast)?;
            let conv_s = if hist_len > 0 {
                padded.try_slice(1, step + 1, step + 1 + hist_len)?.try_contiguous()?
            } else {
                zeros_f32(&[b, 0, c_tot], dev)?
            };
            states.push(LinearState { conv: conv_s, s: s_next.clone() });
            s_cur = s_next;
            y_steps.push(y_s);
        }
        let y_refs: Vec<&Array> = y_steps.iter().collect();
        (s_cur, Array::try_concatenate(&y_refs, 1)?, Some(states))
    } else {
        let (s_new, y) = kda_recurrence_mode(&q, &k, &v, alpha, beta, &s_prev, fast)?;
        (s_new, y, None)
    };

    let y_norm = block.out_norm.forward(&y.try_astype(dt)?)?;
    let gated = y_norm.try_binary(&feats.g, BinaryOp::Mul)?.try_reshape(&[b, t, v_dim])?;
    Ok((gated, LinearState { conv: new_conv, s: s_new }, spec_states))
}

pub(crate) fn kda_forward_with_spec(
    block: &Glm5KdaBlock,
    h_in: &Array,
    prev_state: Option<&LinearState>,
    mm: crate::MatmulImpl,
    fast: bool,
    capture_spec: bool,
) -> Result<(Array, LinearState, Option<Vec<LinearState>>)> {
    let feats = kda_features(block, h_in, mm)?;
    let (gated, st, spec) = kda_recur(block, &feats, prev_state, fast, capture_spec)?;
    let out = block.o_proj.forward_with(&gated, mm)?;
    Ok((out, st, spec))
}

/// Apply full or partial RoPE to a 4-D indexer tensor `[B, H, T, D]` (`0-ULP` GPU == CPU).
///
/// - `rope_dim == D`: `x.try_rope(cos, sin, traditional)` directly (`0-ULP` identical to full RoPE).
/// - `rope_dim < D && !rope_at_tail`: rotate leading `[0..rope_dim]`, leave `[rope_dim..D]` unrotated.
/// - `rope_dim < D && rope_at_tail`: leave `[0..D - rope_dim]` unrotated, rotate `[D - rope_dim..D]`.
pub fn apply_indexer_rope_4d(
    x: &Array,
    cos: &Array,
    sin: &Array,
    rope_dim: usize,
    traditional: bool,
    rope_at_tail: bool,
) -> Result<Array> {
    let &[_b, _h, _t, d] = x.shape() else {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_rope_4d: expected 4-D [B, H, T, D], got {:?}",
            x.shape()
        )));
    };
    if rope_dim == 0 || rope_dim > d || !rope_dim.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_rope_4d: invalid rope_dim={rope_dim} for head_dim={d} (must be even and in 1..={d})"
        )));
    }
    let want_half = rope_dim / 2;
    if cos.ndim() != 2 || sin.ndim() != 2 || cos.shape()[1] != want_half || sin.shape()[1] != want_half {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_rope_4d: cos {:?} and sin {:?} must be 2-D with width rope_dim/2={want_half} (for rope_dim={rope_dim})",
            cos.shape(),
            sin.shape()
        )));
    }
    if rope_dim == d {
        return x.try_rope(cos, sin, traditional);
    }
    if rope_at_tail {
        let split = d - rope_dim;
        let nope = x.try_slice(3, 0, split)?;
        let pe = x.try_slice(3, split, d)?.try_rope(cos, sin, traditional)?;
        Array::try_concatenate(&[&nope, &pe], 3)
    } else {
        let pe = x.try_slice(3, 0, rope_dim)?.try_rope(cos, sin, traditional)?;
        let nope = x.try_slice(3, rope_dim, d)?;
        Array::try_concatenate(&[&pe, &nope], 3)
    }
}

/// Append `[B, T_q, D]` keys at axis-1 `offset` into a capacity-doubled `[B, cap, D]` buffer
/// (`cap = (offset + T_q).next_power_of_two().max(64)`). Matches `append_kv_4d` semantics so
/// `KvCache` rollback/truncate/persist and `Glm5MtpState::rewind_kv` work on axis 1 directly.
fn append_idx_3d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let &[b_sz, t, d] = new_rows.shape() else {
        return Err(Error::Internal("append_idx_3d: new_rows not 3-D".into()));
    };
    if offset > 0 {
        let Some(b) = buf else {
            return Err(Error::InvalidArgument(format!(
                "append_idx_3d: offset {offset} > 0 requires previous indexer key cache"
            )));
        };
        if b.shape().len() != 3 || b.shape()[0] != b_sz || b.shape()[2] != d || b.shape()[1] < offset {
            return Err(Error::InvalidArgument(format!(
                "append_idx_3d: previous indexer key cache {:?} incompatible with offset {offset} and new_rows {:?}",
                b.shape(),
                new_rows.shape()
            )));
        }
    }
    let dt = new_rows.dtype();
    let dev = new_rows.device();
    let need = offset + t;
    match buf {
        Some(b)
            if b.shape().len() == 3
                && b.shape()[0] == b_sz
                && b.shape()[2] == d
                && b.shape()[1] >= target
                && (b.shape()[1] == target || !b.is_shared_storage()) =>
        {
            Array::try_write_slice(b, new_rows, 1, offset)
        }
        _ => {
            let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
            let old = buf.map_or(0, |b| offset.min(b.shape()[1]));
            let mut parts = Vec::with_capacity(3);
            if let Some(b) = buf.filter(|_| old > 0) {
                parts.push(b.try_slice(1, 0, old)?);
            }
            parts.push(new_rows.clone());
            if target > need {
                parts.push(zero.try_broadcast_to(&[b_sz, target - need, d])?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 1)
        }
    }
}

pub(crate) fn indexer_project(
    idx: &Glm5DsaIndexer,
    h_in: &Array,
    q_resid: Option<&Array>,
    mm: crate::MatmulImpl,
) -> Result<IndexerProjected> {
    let &[b, tq, _c] = h_in.shape() else {
        return Err(Error::Internal("Glm5DsaIndexer: h_in not 3-D".into()));
    };
    let q_in = if idx.q_from_q_lora {
        q_resid.ok_or_else(|| {
            Error::InvalidArgument(
                "Glm5DsaIndexer: q_from_q_lora=true requires LowRank MlaQueryProj q_resid".into(),
            )
        })?
    } else {
        h_in
    };
    let q_pre = idx
        .q_proj
        .forward_with(q_in, mm)?
        .try_reshape(&[b, tq, idx.num_heads, idx.head_dim])?
        .try_transpose(&[0, 2, 1, 3])?
        .try_astype(Dtype::F32)?;
    let k_new = idx.k_proj.forward_with(h_in, mm)?.try_astype(Dtype::F32)?;
    let mut hw = idx
        .head_weights
        .forward_with(h_in, mm)?
        .try_astype(Dtype::F32)?
        .try_reshape(&[b, tq, idx.num_heads, 1])?
        .try_transpose(&[0, 2, 1, 3])?;
    if idx.weights_scale != 1.0 {
        let sc = Array::scalar(idx.weights_scale, h_in.device())?;
        hw = hw.try_binary(&sc, BinaryOp::Mul)?;
    }
    Ok(IndexerProjected { q_pre, k_new, hw, act_dt: h_in.dtype() })
}

pub(crate) fn indexer_select_projected(
    idx: &Glm5DsaIndexer,
    proj: &IndexerProjected,
    prev_k: Option<&Array>,
    offset: usize,
    rope_theta: f64,
    rope_scaling: &crate::rope::Scaling,
    rope_end: u64,
) -> Result<(Array, Array, Option<Array>)> {
    let &[b, _h, tq, d] = proj.q_pre.shape() else {
        return Err(Error::Internal("Glm5DsaIndexer: q_pre not 4-D".into()));
    };
    if idx.kpool == 0 {
        return Err(Error::InvalidArgument("Glm5DsaIndexer: kpool must be >= 1".into()));
    }
    if idx.rope_dim == 0 || idx.rope_dim > d || !idx.rope_dim.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!(
            "Glm5DsaIndexer: invalid rope_dim={} for head_dim={d} (must be even and in 1..={d})",
            idx.rope_dim
        )));
    }
    let dev = proj.q_pre.device();
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("DSA offset beyond 2^32".into()))?;
    let (cos_q, sin_q) = crate::rope::scaled_tables(off32, tq, idx.rope_dim, rope_theta, rope_scaling, rope_end, dev)?;
    let mut q_idx = apply_indexer_rope_4d(
        &proj.q_pre,
        &cos_q,
        &sin_q,
        idx.rope_dim,
        idx.rope_traditional,
        idx.rope_at_tail,
    )?;
    if idx.hadamard {
        q_idx = super::loop_core::apply_indexer_hadamard_4d(
            &q_idx,
            idx.rope_dim,
            idx.rope_traditional,
            idx.rope_at_tail,
            proj.act_dt,
        )?;
    }
    let t_kv = offset + tq;

    if idx.kpool == 1 {
        if matches!(rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
            return Err(Error::Unsupported(
                "Glm5DsaIndexer: kpool=1 pre-rotated key cache does not support length-dependent Scaling::Dynamic"
                    .into(),
            ));
        }
        // O(T_q) incremental cache: normalize, rotate, and optionally Hadamard-transform only
        // `proj.k_new` (even when `t_kv <= topk` so full history is populated before crossing
        // `topk`), append to 3-D capacity-doubled `[B, cap, D]` buffer in `qwen4_idx_k` /
        // `st.idx_k`, leave `idx_pool = None`.
        let k_normed = match &idx.k_norm {
            Some(norm) => norm.forward_f32(&proj.k_new)?,
            None => proj.k_new.clone(),
        };
        let mut k_rot_4d = apply_indexer_rope_4d(
            &k_normed.try_reshape(&[b, 1, tq, d])?,
            &cos_q,
            &sin_q,
            idx.rope_dim,
            idx.rope_traditional,
            idx.rope_at_tail,
        )?;
        if idx.hadamard {
            k_rot_4d = super::loop_core::apply_indexer_hadamard_4d(
                &k_rot_4d,
                idx.rope_dim,
                idx.rope_traditional,
                idx.rope_at_tail,
                proj.act_dt,
            )?;
        }
        let k_rot_3d = k_rot_4d.try_reshape(&[b, tq, d])?;
        let cap = t_kv.next_power_of_two().max(64);
        let k_store = append_idx_3d(prev_k, &k_rot_3d, offset, cap)?;
        let k_view = k_store.try_slice(1, 0, t_kv)?.try_reshape(&[b, 1, t_kv, d])?;
        let topk_idx = dsa_select_topk_kpool_scaled(
            &q_idx,
            Some(&k_view),
            &proj.hw,
            t_kv,
            1,
            idx.topk,
            idx.always_select_tail,
            offset,
            true,
            idx.score_scale,
        )?;
        return Ok((topk_idx, k_store, None));
    }

    let k_all = match prev_k {
        Some(prev) => Array::try_concatenate(&[&prev.try_slice(1, 0, offset)?, &proj.k_new], 1)?,
        None => proj.k_new.clone(),
    };
    let n_pool = t_kv / idx.kpool;
    let pool_rope = if n_pool > 0 {
        let (cp, sp) = crate::rope::scaled_strided_tables(
            0,
            n_pool,
            idx.kpool,
            idx.rope_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            dev,
        )?;
        Some((cp, sp))
    } else {
        None
    };
    let k_pool = match (&idx.k_norm, idx.rope_dim == d && !idx.rope_at_tail) {
        (None, true) => {
            let rope_ref = pool_rope.as_ref().map(|(c, s)| (c, s, idx.rope_traditional));
            index_kpool_compress(&k_all, idx.kpool, None, rope_ref)?
        }
        (Some(Glm5IdxNorm::Rms(rn)), true) => {
            let w = if rn.weight.dtype() != Dtype::F32 {
                rn.weight.try_astype(Dtype::F32)?
            } else {
                rn.weight.clone()
            };
            let rope_ref = pool_rope.as_ref().map(|(c, s)| (c, s, idx.rope_traditional));
            index_kpool_compress(&k_all, idx.kpool, Some((&w, rn.eps)), rope_ref)?
        }
        _ => match index_kpool_compress(&k_all, idx.kpool, None, None)? {
            Some(pooled) => {
                let normed = match &idx.k_norm {
                    Some(norm) => norm.forward_f32(&pooled.try_reshape(&[b, n_pool, d])?)?.try_reshape(&[b, 1, n_pool, d])?,
                    None => pooled,
                };
                match &pool_rope {
                    Some((cp, sp)) => Some(apply_indexer_rope_4d(
                        &normed,
                        cp,
                        sp,
                        idx.rope_dim,
                        idx.rope_traditional,
                        idx.rope_at_tail,
                    )?),
                    None => Some(normed),
                }
            }
            None => None,
        },
    };
    let k_pool = if idx.hadamard {
        match k_pool {
            Some(kp) => Some(super::loop_core::apply_indexer_hadamard_4d(
                &kp,
                idx.rope_dim,
                idx.rope_traditional,
                idx.rope_at_tail,
                proj.act_dt,
            )?),
            None => None,
        }
    } else {
        k_pool
    };
    let topk_idx = dsa_select_topk_kpool_scaled(
        &q_idx,
        k_pool.as_ref(),
        &proj.hw,
        t_kv,
        idx.kpool,
        idx.topk,
        idx.always_select_tail,
        offset,
        true,
        idx.score_scale,
    )?;
    Ok((topk_idx, k_all, k_pool))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn indexer_select(
    idx: &Glm5DsaIndexer,
    h_in: &Array,
    q_resid: Option<&Array>,
    prev_k: Option<&Array>,
    offset: usize,
    rope_theta: f64,
    rope_scaling: &crate::rope::Scaling,
    rope_end: u64,
    mm: crate::MatmulImpl,
) -> Result<(Array, Array, Option<Array>)> {
    let proj = indexer_project(idx, h_in, q_resid, mm)?;
    indexer_select_projected(idx, &proj, prev_k, offset, rope_theta, rope_scaling, rope_end)
}
