//! Two-Bank Sparse Multi-head Latent Attention (`dsa_two_bank_sparse_mla`) for GLM-5.4 (`GlmLoop`)
//! Pass 2 (`0-ULP` GPU == CPU, zero `C0`/`C1` edits, bounded `<= 32 MiB` chunk scratch).
//!
//! Layout per query `q_pos = offset + i`:
//! - **Bank 2 (Pass-2 strict causal SWA, fixed `W = swa_window` lanes `0..W-1`):**
//!   Positions `start..=q_pos` where `start = q_pos.saturating_sub(W - 1)` in ascending absolute
//!   position order, followed by trailing masked sentinels (`score = -inf`, `V = +0.0`) when
//!   `q_pos < W - 1`.
//! - **Bank 1 (Pass-1 prefix selection, `K1` lanes starting at fixed lane `W % 256`):**
//!   Gathered from `kv_p1` at Pass-1's causal `topk_idx` (sorted ascending absolute position,
//!   trailing masked sentinels).
//! - **Intentional overlap (zero cross-bank deduplication):** Bank 2 and Bank 1 are concatenated
//!   as `[Bank 2 (W) || Bank 1 (K1)]` under one joint `F32` softmax. Masked `V` rows are zeroed
//!   via `try_where(valid, V_cat, +0.0)` before `probs @ V_cat`, and `W_UV` up-projection stays in
//!   `F32` before the single cast to query dtype ([`up_project_f32_to_dt`]).

use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Maximum exact consecutive integer representable in IEEE-754 `f32`.
const MAX_EXACT_F32_POS: usize = 1 << 24;

/// Compute bounded query chunk size `q_c = (32 MiB / bytes_per_q).clamp(1, tq)` for `[q_c, H, D_k]`
/// sparse MLA from all simultaneous live F32 chunk buffers:
/// - gathered KV (`2 * K_tot * D_k` for Two-Bank `kv2_c + kv1_c + Concat`, `1 * K_tot * D_k` for single-bank),
/// - masked `V` (`K_tot * D_v`),
/// - score/prob buffers (`4 * H * K_tot`: raw matmul, scaled scores, masked scores, probs),
/// - chunk query & output (`H * (D_k + 2 * D_v)` for Two-Bank incl. `+0.0` canonicalization output,
///   `H * (D_k + D_v)` for single-bank).
///
/// `32 MiB` is a per-chunk sizing target with a `q_c >= 1` single-query floor (so valid extreme
/// shapes such as `W = 8192` still execute at `q_c = 1`). Multi-chunk calls (`tq > q_c`) realize
/// each chunk output (`o_c.eval()?`) at the chunk boundary so chunk scratch is freed between chunks.
/// Full-prefix Pass-1 `F32` staging (`kv1_pad`: `[T_kv + 1, D_k]`) is allocated once per sequence
/// outside the chunk loop and documented separately in `docs/fp-contract/kvcache.md`.
pub(crate) fn sparse_mla_q_chunk(
    tq: usize,
    h: usize,
    k_tot: usize,
    dk: usize,
    dv: usize,
    two_bank_concat: bool,
) -> Result<usize> {
    let kv_copies: usize = if two_bank_concat { 2 } else { 1 };
    let out_copies: usize = if two_bank_concat { 2 } else { 1 };
    let kv_elems = k_tot
        .checked_mul(dk)
        .and_then(|v| v.checked_mul(kv_copies))
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let v_elems = k_tot
        .checked_mul(dv)
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let score_elems = h
        .checked_mul(k_tot)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let out_dv = dv
        .checked_mul(out_copies)
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let io_elems = h
        .checked_mul(dk.checked_add(out_dv).ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?)
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let elems_per_q = kv_elems
        .checked_add(v_elems)
        .and_then(|v| v.checked_add(score_elems))
        .and_then(|v| v.checked_add(io_elems))
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    let bytes_per_q = elems_per_q
        .checked_mul(4)
        .ok_or_else(|| Error::Unsupported("sparse MLA scratch size overflow".into()))?;
    Ok((super::MLA_SCRATCH_CAP_BYTES / bytes_per_q.max(1)).clamp(1, tq))
}

/// Two-Bank Sparse MLA over Pass-2 SWA (`kv_p2_active`, starting at `bank2_base_pos`) and
/// Pass-1 prefix (`kv_p1` gathered at `topk_idx`), returning `[B, H, T_q, dv]` in **`Dtype::F32`**
/// so callers run the single `F32` `W_UV` up-projection before casting once to query dtype
/// ([`up_project_f32_to_dt`]).
#[allow(clippy::too_many_arguments)]
pub fn dsa_two_bank_sparse_mla(
    q_lat: &Array,
    kv_p1: &Array,
    topk_idx: &Array,
    kv_p2_active: &Array,
    bank2_base_pos: usize,
    swa_window: usize,
    dv: usize,
    scale: f32,
    offset: usize,
) -> Result<Array> {
    let &[b, h, tq, dk] = q_lat.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: Q {:?} not 4-D",
            q_lat.shape()
        )));
    };
    let &[bk1, hk1, tk1, dk1] = kv_p1.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: kv_p1 {:?} not 4-D",
            kv_p1.shape()
        )));
    };
    let &[bi, tqi, k1] = topk_idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: topk_idx {:?} not 3-D",
            topk_idx.shape()
        )));
    };
    let &[bk2, hk2, tk2, dk2] = kv_p2_active.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: kv_p2_active {:?} not 4-D",
            kv_p2_active.shape()
        )));
    };
    if bk1 != b
        || hk1 != 1
        || dk1 != dk
        || bi != b
        || tqi != tq
        || bk2 != b
        || hk2 != 1
        || dk2 != dk
        || b == 0
        || h == 0
        || tq == 0
        || tk1 == 0
        || k1 == 0
        || dv == 0
        || dv > dk
    {
        return Err(Error::InvalidArgument(
            "dsa_two_bank_sparse_mla: incompatible shapes".into(),
        ));
    }
    if topk_idx.dtype() != Dtype::U32 {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: topk_idx dtype {:?}, expected U32",
            topk_idx.dtype()
        )));
    }
    let dev = q_lat.device();
    if kv_p1.device() != dev || topk_idx.device() != dev || kv_p2_active.device() != dev {
        return Err(Error::InvalidArgument(
            "dsa_two_bank_sparse_mla: device mismatch across inputs".into(),
        ));
    }

    // Validate Pass-2 SWA slice bounds: must cover `[offset.saturating_sub(W - 1), offset + tq)`.
    let need_lo = offset.saturating_sub(swa_window.saturating_sub(1));
    let need_hi = offset.checked_add(tq);
    let end_pos = bank2_base_pos.checked_add(tk2);
    if swa_window == 0
        || tk2 == 0
        || bank2_base_pos > need_lo
        || need_hi.is_none()
        || end_pos.is_none_or(|e| e < need_hi.unwrap_or(usize::MAX))
    {
        return Err(Error::InvalidArgument(format!(
            "dsa_two_bank_sparse_mla: invalid bank2_base_pos ({bank2_base_pos}) or rows ({tk2}) for window {swa_window}"
        )));
    }
    if tk1 > MAX_EXACT_F32_POS || offset.saturating_add(tq) > MAX_EXACT_F32_POS {
        return Err(Error::Unsupported(
            "dsa_two_bank_sparse_mla: sequence length exceeds 2^24 exact f32 position range".into(),
        ));
    }

    let k_tot = swa_window
        .checked_add(k1)
        .ok_or_else(|| Error::Unsupported("dsa_two_bank_sparse_mla: key count overflow".into()))?;
    let q_chunk = sparse_mla_q_chunk(tq, h, k_tot, dk, dv, true)?;

    let scale_a = Array::from_slice(&[scale], &[1], dev)?.try_astype(Dtype::F32)?;
    let tk1_f32 = Array::from_slice(&[tk1 as f32], &[1], dev)?;
    let zero_u32 = Array::from_indices(&[0u32], &[1, 1, 1], dev)?;
    let pad_row = Array::from_slice(&vec![0.0f32; dk], &[1, dk], dev)?;
    let neg_inf_s = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?;
    let zero_f32_s = Array::from_slice(&[0.0f32], &[1], dev)?;

    // Bank 1 position lookup table `[0..tk1, +inf]` so sentinel `tk1` gives `+inf` and `> tk1`
    // (e.g. `DSA_INVALID_IDX`) gives `NaN`; `pos < tk1` is false for both.
    let mut k1_pos_vec: Vec<f32> = (0..tk1).map(|j| j as f32).collect();
    k1_pos_vec.push(f32::INFINITY);
    let k1_pos_tbl = Array::from_slice(&k1_pos_vec, &[tk1 + 1, 1], dev)?;

    let mut batch_outs = Vec::with_capacity(b);
    for bi_i in 0..b {
        let kv1_b = kv_p1
            .try_slice(0, bi_i, bi_i + 1)?
            .try_reshape(&[tk1, dk])?
            .try_astype(Dtype::F32)?;
        let kv1_pad = Array::try_concatenate(&[&kv1_b, &pad_row], 0)?; // [tk1 + 1, dk]
        let kv2_b = kv_p2_active
            .try_slice(0, bi_i, bi_i + 1)?
            .try_reshape(&[tk2, dk])?
            .try_astype(Dtype::F32)?;
        let kv2_pad = Array::try_concatenate(&[&kv2_b, &pad_row], 0)?; // [tk2 + 1, dk]

        let mut q_outs = Vec::with_capacity(tq.div_ceil(q_chunk));
        let mut i0 = 0usize;
        while i0 < tq {
            let i1 = (i0 + q_chunk).min(tq);
            let qc = i1 - i0;

            // Transpose Q chunk to `[qc, h, dk]` F32 so `h` is matmul M and `[qc]` collapses
            // with zero copy (eliminates the 64x H-broadcast blowup).
            let q_c = q_lat
                .try_slice(0, bi_i, bi_i + 1)?
                .try_slice(2, i0, i1)?
                .try_reshape(&[h, qc, dk])?
                .try_transpose(&[1, 0, 2])?
                .try_astype(Dtype::F32)?;

            // Bank 2 (Pass-2 SWA): fixed `swa_window` lanes `0..W-1` in ascending position order,
            // trailing masked sentinels for early prompt tokens (`q_pos < W - 1`).
            let mut b2_idx = Vec::with_capacity(qc * swa_window);
            let mut b2_valid = Vec::with_capacity(qc * swa_window);
            let mut q_pos_vec = Vec::with_capacity(qc);
            for i in i0..i1 {
                let q_pos = offset + i;
                q_pos_vec.push(q_pos as f32);
                let start = q_pos.saturating_sub(swa_window - 1);
                for r in 0..swa_window {
                    let k_pos = start + r;
                    if k_pos <= q_pos {
                        b2_idx.push((k_pos - bank2_base_pos) as u32);
                        b2_valid.push(1u32);
                    } else {
                        b2_idx.push(tk2 as u32);
                        b2_valid.push(0u32);
                    }
                }
            }
            let b2_idx_a = Array::from_indices(&b2_idx, &[qc * swa_window], dev)?;
            let b2_valid_a = Array::from_indices(&b2_valid, &[qc, 1, swa_window], dev)?;
            let kv2_c = kv2_pad.try_take_rows(&b2_idx_a)?.try_reshape(&[qc, swa_window, dk])?;

            // Bank 1 (Pass-1 prefix): gathered at Pass-1's causal sorted `topk_idx`.
            let b1_idx_flat = topk_idx
                .try_slice(0, bi_i, bi_i + 1)?
                .try_slice(1, i0, i1)?
                .try_reshape(&[qc * k1])?;
            let kv1_c = kv1_pad.try_take_rows(&b1_idx_flat)?.try_reshape(&[qc, k1, dk])?;
            let b1_pos = k1_pos_tbl.try_take_rows(&b1_idx_flat)?.try_reshape(&[qc, 1, k1])?;
            let b1_in_range = b1_pos.try_compare(&tk1_f32, CompareOp::Lt)?;
            let q_pos_c = Array::from_slice(&q_pos_vec, &[qc, 1, 1], dev)?;
            let b1_causal = b1_pos.try_compare(&q_pos_c, CompareOp::Le)?;
            let b1_valid_a = Array::try_where(&b1_in_range, &b1_causal, &zero_u32)?;

            // Intentional overlap, zero cross-bank deduplication: `[Bank 2 (W) || Bank 1 (K1)]`.
            let kv_cat = Array::try_concatenate(&[&kv2_c, &kv1_c], 1)?; // [qc, k_tot, dk]
            let valid_cat = Array::try_concatenate(&[&b2_valid_a, &b1_valid_a], 2)?; // [qc, 1, k_tot]

            // Joint F32 scores & softmax.
            let raw_scores = q_c
                .try_matmul(&kv_cat.try_transpose(&[0, 2, 1])?)? // [qc, h, k_tot]
                .try_binary(&scale_a, BinaryOp::Mul)?;
            let valid_s = valid_cat.try_broadcast_to(&[qc, h, k_tot])?;
            let neg_inf_c = neg_inf_s.try_broadcast_to(&[qc, h, k_tot])?;
            let scores = Array::try_where(&valid_s, &raw_scores, &neg_inf_c)?;
            let probs = scores.try_softmax(-1)?; // [qc, h, k_tot] F32

            // Explicitly zero masked V rows before `probs @ V_cat` so masked NaN/Inf never poisons.
            let valid_v = valid_cat.try_reshape(&[qc, k_tot, 1])?.try_broadcast_to(&[qc, k_tot, dv])?;
            let zero_v_c = zero_f32_s.try_broadcast_to(&[qc, k_tot, dv])?;
            let v_cat = Array::try_where(&valid_v, &kv_cat.try_slice(2, 0, dv)?, &zero_v_c)?;
            // Canonicalize `-0.0f32` -> `+0.0f32` via `+ 0.0f32` so signed zero is invariant to
            // trailing masked Bank-1 sentinel FMA count across prefix schedules while preserving
            // every finite nonzero, `±Inf`, and `NaN` bit.
            let o_c = probs
                .try_matmul(&v_cat)? // [qc, h, dv] F32
                .try_binary(&zero_f32_s, BinaryOp::Add)?
                .try_transpose(&[1, 0, 2])? // [h, qc, dv]
                .try_reshape(&[1, h, qc, dv])?;
            // Realize each chunk in multi-chunk loops so per-chunk scratch is freed before
            // the next chunk allocates (0-ULP identical to lazy execution).
            if tq > q_chunk {
                o_c.eval()?;
            }
            q_outs.push(o_c);
            i0 = i1;
        }
        if q_outs.len() == 1 {
            batch_outs.push(q_outs.remove(0));
        } else {
            let refs: Vec<&Array> = q_outs.iter().collect();
            batch_outs.push(Array::try_concatenate(&refs, 2)?);
        }
    }
    if batch_outs.len() == 1 {
        Ok(batch_outs.remove(0))
    } else {
        let refs: Vec<&Array> = batch_outs.iter().collect();
        Array::try_concatenate(&refs, 0)
    }
}

/// Up-project `F32` Two-Bank latent output `[B, H, T_q, d_c]` through `w_uv` (`[H, d_c, d_v]`)
/// in `F32` before the single cast to query dtype `out_dt`.
pub fn up_project_f32_to_dt(o_lat_f32: &Array, w_uv: &Array, out_dt: Dtype) -> Result<Array> {
    let &[_b, h, _tq, d_c] = o_lat_f32.shape() else {
        return Err(Error::InvalidArgument(format!(
            "up_project_f32_to_dt: o_lat_f32 {:?} not 4-D",
            o_lat_f32.shape()
        )));
    };
    let &[wh, w_dc, d_v] = w_uv.shape() else {
        return Err(Error::InvalidArgument(format!(
            "up_project_f32_to_dt: w_uv {:?} not 3-D",
            w_uv.shape()
        )));
    };
    if wh != h || w_dc != d_c {
        return Err(Error::InvalidArgument(format!(
            "up_project_f32_to_dt: w_uv {:?} incompatible with o_lat {:?}",
            w_uv.shape(),
            o_lat_f32.shape()
        )));
    }
    let o32 = if o_lat_f32.dtype() == Dtype::F32 {
        o_lat_f32.clone()
    } else {
        o_lat_f32.try_astype(Dtype::F32)?
    };
    let uv32 = w_uv.try_astype(Dtype::F32)?.try_reshape(&[1, h, d_c, d_v])?;
    let o_h_f32 = o32.try_matmul(&uv32)?;
    if out_dt != Dtype::F32 {
        o_h_f32.try_astype(out_dt)
    } else {
        Ok(o_h_f32)
    }
}

#[cfg(test)]
mod tests {
    use super::sparse_mla_q_chunk;
    use crate::mla::MLA_SCRATCH_CAP_BYTES;

    #[test]
    fn sparse_mla_q_chunk_bounds_simultaneous_live_buffers_under_32_mib() {
        // Full-width GLM-5.4 Two-Bank shape: H=64, Dk=576, Dv=512, W=128, K1=2048 -> K_tot=2176.
        let (h, dk, dv, k_tot) = (64usize, 576, 512, 128 + 2048);
        let qc = sparse_mla_q_chunk(64, h, k_tot, dk, dv, true).unwrap();
        assert_eq!(qc, 1);
        let live_bytes = qc * (2 * k_tot * dk + k_tot * dv + 4 * h * k_tot + h * (dk + 2 * dv)) * 4;
        assert!(live_bytes <= MLA_SCRATCH_CAP_BYTES, "Two-Bank live chunk bytes {live_bytes} > 32 MiB");

        // Extreme valid shape (W=8192): single-query floor `q_c = 1` still executes rather than refusing.
        assert_eq!(sparse_mla_q_chunk(8, h, 8192 + 2048, dk, dv, true).unwrap(), 1);

        // Full-width single-bank DSA shape: H=64, Dk=576, Dv=512, K_sel=2048.
        let qc1 = sparse_mla_q_chunk(64, h, 2048, dk, dv, false).unwrap();
        assert_eq!(qc1, 2);
        let live1 = qc1 * (2048 * dk + 2048 * dv + 4 * h * 2048 + h * (dk + dv)) * 4;
        assert!(live1 <= MLA_SCRATCH_CAP_BYTES, "Single-bank live chunk bytes {live1} > 32 MiB");
    }
}
