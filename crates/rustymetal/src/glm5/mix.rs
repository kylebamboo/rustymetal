//! Shared KDA and DSA-indexer arithmetic for the single-slot forward and the ragged batch forward.
//!
//! Row-local projections (`qkv`, decay, beta, gate, indexer linears) are one function. Recurrent
//! conv / `kda_recurrence_mode` and per-slot RoPE, KPool, and top-k stay in the other. Both
//! callers run this sequence, so a batched `[1, M_tot, …]` projection is the same ops as `B`
//! single-slot projections.

use super::model::{Glm5DsaIndexer, Glm5KdaBlock};
use crate::glm5::{dsa_select_topk_kpool, index_kpool_compress, kda_recurrence_mode};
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

pub(crate) fn indexer_project(
    idx: &Glm5DsaIndexer,
    h_in: &Array,
    mm: crate::MatmulImpl,
) -> Result<IndexerProjected> {
    let &[b, tq, _c] = h_in.shape() else {
        return Err(Error::Internal("Glm5DsaIndexer: h_in not 3-D".into()));
    };
    let q_pre = idx
        .q_proj
        .forward_with(h_in, mm)?
        .try_reshape(&[b, tq, idx.num_heads, idx.head_dim])?
        .try_transpose(&[0, 2, 1, 3])?
        .try_astype(Dtype::F32)?;
    let k_new = idx.k_proj.forward_with(h_in, mm)?.try_astype(Dtype::F32)?;
    let hw = idx
        .head_weights
        .forward_with(h_in, mm)?
        .try_astype(Dtype::F32)?
        .try_reshape(&[b, tq, idx.num_heads, 1])?
        .try_transpose(&[0, 2, 1, 3])?;
    Ok(IndexerProjected { q_pre, k_new, hw })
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
    let &[_b, _h, tq, _d] = proj.q_pre.shape() else {
        return Err(Error::Internal("Glm5DsaIndexer: q_pre not 4-D".into()));
    };
    let dev = proj.q_pre.device();
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("DSA offset beyond 2^32".into()))?;
    let (cos_q, sin_q) = crate::rope::scaled_tables(off32, tq, idx.head_dim, rope_theta, rope_scaling, rope_end, dev)?;
    let q_idx = proj.q_pre.try_rope(&cos_q, &sin_q, false)?;
    let k_all = match prev_k {
        Some(prev) => Array::try_concatenate(&[&prev.try_slice(1, 0, offset)?, &proj.k_new], 1)?,
        None => proj.k_new.clone(),
    };
    let t_kv = offset + tq;
    let n_pool = t_kv / idx.kpool;
    let pool_rope = if n_pool > 0 {
        let (cp, sp) = crate::rope::scaled_strided_tables(
            0,
            n_pool,
            idx.kpool,
            idx.head_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            dev,
        )?;
        Some((cp, sp))
    } else {
        None
    };
    let k_norm_ref = idx.k_norm.as_ref().map(|rn| (&rn.weight, rn.eps));
    let rope_ref = pool_rope.as_ref().map(|(c, s)| (c, s, false));
    let k_pool = index_kpool_compress(&k_all, idx.kpool, k_norm_ref, rope_ref)?;
    let topk_idx = dsa_select_topk_kpool(
        &q_idx,
        k_pool.as_ref(),
        &proj.hw,
        t_kv,
        idx.kpool,
        idx.topk,
        idx.always_select_tail,
        offset,
        true,
    )?;
    Ok((topk_idx, k_all, k_pool))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn indexer_select(
    idx: &Glm5DsaIndexer,
    h_in: &Array,
    prev_k: Option<&Array>,
    offset: usize,
    rope_theta: f64,
    rope_scaling: &crate::rope::Scaling,
    rope_end: u64,
    mm: crate::MatmulImpl,
) -> Result<(Array, Array, Option<Array>)> {
    let proj = indexer_project(idx, h_in, mm)?;
    indexer_select_projected(idx, &proj, prev_k, offset, rope_theta, rope_scaling, rope_end)
}
