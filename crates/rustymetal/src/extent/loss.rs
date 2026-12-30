//! Sparse MoE Auto-Extent training and exam losses (`approved-spec.md` §1;
//! `docs/FP_CONTRACT_EXTENT.md` §§2–4):
//! - 65-way sparse context-distillation KL (`K = 64` + explicit tail), chunked at
//!   `LOSS_CHUNK_ROWS = 128` (`0-ULP` GPU == CPU, custom VJP) + host T0 `f64` exam KL.
//! - Pre-`top-k` LEGO target routing margin loss (`m = 0.5`, `λ_margin = 0.0625`).
//! - LEGO anchor losses (`L_LM` chunked NLL, `L_match` MSE, `L_router` F32 JS).
//! - Exact `F32` left-to-right total objective summation.

use super::rmtc::{RMTC_K_TOP, RmtcRecord};
use crate::grad::{register_custom_vjp, vjp};
use crate::nn::{Linear, LlamaModel};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};
use reference::fp::f16_to_f32;
use reference::rope::{exp_f64, ln_f64};
use std::cell::Cell;

/// Target rows per checkpointed vocabulary loss chunk (`docs/FP_CONTRACT_EXTENT.md` §1).
pub const LOSS_CHUNK_ROWS: usize = 128;

thread_local! {
    static EXTENT_CHUNK_FORCE_TLS: Cell<usize> = const { Cell::new(0) };
}

/// Test-only thread-local override for [`LOSS_CHUNK_ROWS`] (`0` = default `128`).
#[doc(hidden)]
pub fn set_extent_loss_chunk_rows_for_test(rows: usize) {
    EXTENT_CHUNK_FORCE_TLS.with(|c| c.set(rows));
}

fn effective_loss_chunk_rows() -> usize {
    let forced = EXTENT_CHUNK_FORCE_TLS.with(Cell::get);
    if forced > 0 { forced } else { LOSS_CHUNK_ROWS }
}

/// Pinned dyadic margin hinge threshold `m = 0.5` (`0x3f000000`).
pub const MARGIN_M: f32 = 0.5;
/// Pinned dyadic margin loss weight `λ_margin = 0.0625` (`0x3d800000`).
pub const DEFAULT_LAMBDA_MARGIN: f32 = 0.0625;
/// Pinned dyadic anchor feature-match weight `λ_feat = 0.125` (`0x3e000000`).
pub const DEFAULT_LAMBDA_FEAT: f32 = 0.125;
/// Pinned dyadic anchor router-JS weight `λ_router = 0.125` (`0x3e000000`).
pub const DEFAULT_LAMBDA_ROUTER: f32 = 0.125;

/// Lazy stop-gradient (`0-ULP` identity forward, zero cotangent propagated backward).
pub(crate) fn stop_grad(x: &Array) -> Result<Array> {
    let out = x.try_copy()?;
    register_custom_vjp(&out, Vec::new(), |_g, _active| Ok(Vec::new()));
    Ok(out)
}

fn clone_linear(l: &Linear) -> Linear {
    match l {
        Linear::Dense { w, bias } => Linear::Dense { w: w.clone(), bias: bias.clone() },
        Linear::Quantized { wq, scales, biases, group, bits, bias } => Linear::Quantized {
            wq: wq.clone(),
            scales: scales.clone(),
            biases: biases.clone(),
            group: *group,
            bits: *bits,
            bias: bias.clone(),
        },
        Linear::Gguf { w, bias } => Linear::Gguf { w: w.clone(), bias: bias.clone() },
    }
}

/// Prepare ascending-token-ID flat gather indices `flat_ids [c * 64]` (`r * vocab + id`, `U32`)
/// and teacher `lp [c, 65]` (`F32`) arrays. Using flattened `TakeRows` (`[c * V, 1]` -> `[c, 64]`)
/// keeps backward scatter scratch `O(c * V)` (`32 MiB` LFM2 / `128 MiB` Gemma 4 at `c = 128`)
/// instead of `Prim::GatherLast`'s `O(c * 64 * V)` scratch (`2–8 GiB`).
fn prepare_teacher_chunk(records: &[RmtcRecord], vocab: usize, dev: crate::Device) -> Result<(Array, Array)> {
    let c = records.len();
    let total_elems = c
        .checked_mul(vocab)
        .ok_or_else(|| Error::InvalidArgument("kl65_per_row_f32: c * vocab overflow".into()))?;
    if u32::try_from(total_elems).is_err() {
        return Err(Error::InvalidArgument(format!(
            "kl65_per_row_f32: flattened logit size {total_elems} exceeds u32::MAX"
        )));
    }
    let mut flat_ids = Vec::with_capacity(c * RMTC_K_TOP);
    let mut lp_flat = Vec::with_capacity(c * (RMTC_K_TOP + 1));
    let mut pairs = [(0u32, 0u16); RMTC_K_TOP];
    for (r, rec) in records.iter().enumerate() {
        for (slot, (&id, &lp)) in pairs.iter_mut().zip(rec.top_ids.iter().zip(&rec.top_logprobs_f16)) {
            *slot = (id, lp);
        }
        pairs.sort_unstable_by_key(|&(id, _)| id);
        let row_base = r * vocab;
        for &(id, bits) in &pairs {
            let idx = id as usize;
            if idx >= vocab {
                return Err(Error::InvalidArgument(
                    "extent cache-teacher: duplicate or out-of-range teacher token id".into(),
                ));
            }
            flat_ids.push((row_base + idx) as u32);
            lp_flat.push(f16_to_f32(bits));
        }
        lp_flat.push(rec.log_p_tail);
    }
    let ids = Array::from_indices(&flat_ids, &[c * RMTC_K_TOP], dev)?;
    let lp = Array::from_slice(&lp_flat, &[c, RMTC_K_TOP + 1], dev)?;
    Ok((ids, lp))
}

/// Per-row 65-way sparse KL (`F32 [c]`) from student logits `z [c, V]` (`F32`) and teacher records
/// (`docs/FP_CONTRACT_EXTENT.md` §2). Does NOT clamp negative F32 training sums.
pub fn kl65_per_row_f32(z_f32: &Array, records: &[RmtcRecord]) -> Result<Array> {
    let &[c, v] = z_f32.shape() else {
        return Err(Error::InvalidArgument(format!(
            "kl65_per_row_f32 expects [C, V], got {:?}",
            z_f32.shape()
        )));
    };
    if c == 0 || c != records.len() {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let dev = z_f32.device();
    let (flat_ids, lp) = prepare_teacher_chunk(records, v, dev)?;
    let log_p = lp.try_log_softmax(-1)?;
    let p = log_p.try_exp()?;

    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;

    let lse = z_f32.try_logsumexp(-1)?.try_reshape(&[c, 1])?;
    let z_top = z_f32
        .try_reshape(&[c * v, 1])?
        .try_take_rows(&flat_ids)?
        .try_reshape(&[c, RMTC_K_TOP])?;
    let log_q_top = z_top.try_binary(&lse, BinaryOp::Sub)?;
    let sum_q = log_q_top.try_exp()?.try_sum_axes(&[-1], true)?;
    let gap = one.try_binary(&sum_q, BinaryOp::Sub)?;
    let gap_pos = gap.try_compare(&zero, CompareOp::Gt)?;
    // Safe guard so `log(gap)` has 0 value & 0 grad when `gap <= 0`.
    let safe_gap = Array::try_where(&gap_pos, &gap, &one)?;
    let log_q_tail = safe_gap.try_log()?;

    let p_top = p.try_slice(-1, 0, RMTC_K_TOP)?;
    let lp_top = log_p.try_slice(-1, 0, RMTC_K_TOP)?;
    let p_top_pos = p_top.try_compare(&zero, CompareOp::Gt)?;
    let diff_top = lp_top.try_binary(&log_q_top, BinaryOp::Sub)?;
    let prod_top = p_top.try_binary(&diff_top, BinaryOp::Mul)?;
    let kl_top = Array::try_where(&p_top_pos, &prod_top, &zero)?.try_sum_axes(&[-1], false)?;

    let p_tail = p.try_slice(-1, RMTC_K_TOP, RMTC_K_TOP + 1)?;
    let lp_tail = log_p.try_slice(-1, RMTC_K_TOP, RMTC_K_TOP + 1)?;
    let p_tail_pos = p_tail.try_compare(&zero, CompareOp::Gt)?;
    let diff_tail = lp_tail.try_binary(&log_q_tail, BinaryOp::Sub)?;
    let prod_tail = p_tail.try_binary(&diff_tail, BinaryOp::Mul)?;
    let kl_tail_inner = Array::try_where(&gap_pos, &prod_tail, &zero)?;
    let kl_tail = Array::try_where(&p_tail_pos, &kl_tail_inner, &zero)?.try_reshape(&[c])?;

    kl_top.try_binary(&kl_tail, BinaryOp::Add)
}

/// Chunked 65-way sparse KL mean scalar (`F32`, `LOSS_CHUNK_ROWS = 128`, custom VJP over `h`)
/// from pre-final-norm hidden rows `x_sup [N, D]` (`docs/FP_CONTRACT_EXTENT.md` §2).
pub fn kl65_loss_chunked(
    model: &LlamaModel,
    x_sup: &Array,
    records: &[RmtcRecord],
) -> Result<Array> {
    let n = records.len();
    if n == 0 {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let h = model.norm_hidden_for_logits(x_sup)?;
    let head = model.try_head_linear()?;
    let post = model.head_post();
    let chunk = effective_loss_chunk_rows();
    let row_kls = if n <= chunk {
        let z = post.apply(&head.forward(&h)?)?.try_astype(Dtype::F32)?;
        kl65_per_row_f32(&z, records)?
    } else {
        let mut parts = Vec::with_capacity(n.div_ceil(chunk));
        for lo in (0..n).step_by(chunk) {
            let hi = (lo + chunk).min(n);
            let hc = h.try_slice(0, lo, hi)?;
            let z = post.apply(&head.forward(&hc)?)?.try_astype(Dtype::F32)?;
            parts.push(kl65_per_row_f32(&z, &records[lo..hi])?);
        }
        let refs: Vec<&Array> = parts.iter().collect();
        let out = Array::try_concatenate(&refs, 0)?;
        let recs_owned = records.to_vec();
        let h_cap = h.clone();
        let head_cap = clone_linear(head);
        register_custom_vjp(&out, vec![h.clone()], move |g_kl, active| {
            if !active.contains(&h_cap.ptr_id()) {
                return Ok(vec![None]);
            }
            let mut gh_parts = Vec::with_capacity(n.div_ceil(chunk));
            for lo in (0..n).step_by(chunk) {
                let hi = (lo + chunk).min(n);
                let hc = h_cap.try_slice(0, lo, hi)?;
                let gc = g_kl.try_slice(0, lo, hi)?;
                let head_c = clone_linear(&head_cap);
                let rec_slice = recs_owned[lo..hi].to_vec();
                let (_, gs) = vjp(
                    move |p| {
                        let z = post.apply(&head_c.forward(&p[0])?)?.try_astype(Dtype::F32)?;
                        Ok(vec![kl65_per_row_f32(&z, &rec_slice)?])
                    },
                    std::slice::from_ref(&hc),
                    std::slice::from_ref(&gc),
                )?;
                gh_parts.push(gs[0].clone());
            }
            let refs: Vec<&Array> = gh_parts.iter().collect();
            Ok(vec![Some(Array::try_concatenate(&refs, 0)?)])
        });
        out
    };
    row_kls
        .try_sum(-1)?
        .try_binary(&Array::scalar(n as f32, x_sup.device())?, BinaryOp::Div)
}

/// Host T0 `f64` 65-way sparse KL (`docs/FP_CONTRACT_EXTENT.md` §2 — `exam` scoring only).
/// Clamps `KL < 0.0` to `0.0` here only.
pub fn kl65_exam_t0(student_logits_f32: &[f32], rec: &RmtcRecord) -> Result<f64> {
    if student_logits_f32.len() < RMTC_K_TOP {
        return Err(Error::InvalidArgument("kl65_exam_t0: vocab < 64".into()));
    }
    if student_logits_f32.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "extent step: non-finite router logit or lm_head logit".into(),
        ));
    }
    // Teacher 65-way log_softmax in ascending token-ID order.
    let mut pairs = [(0u32, 0u16); RMTC_K_TOP];
    for (slot, (&id, &lp)) in pairs.iter_mut().zip(rec.top_ids.iter().zip(&rec.top_logprobs_f16)) {
        *slot = (id, lp);
    }
    pairs.sort_unstable_by_key(|&(id, _)| id);

    let mut lp = [0.0_f64; RMTC_K_TOP + 1];
    let mut max_lp = f64::NEG_INFINITY;
    for j in 0..RMTC_K_TOP {
        let v = f64::from(f16_to_f32(pairs[j].1));
        lp[j] = v;
        if v > max_lp {
            max_lp = v;
        }
    }
    lp[RMTC_K_TOP] = f64::from(rec.log_p_tail);
    if lp[RMTC_K_TOP] > max_lp {
        max_lp = lp[RMTC_K_TOP];
    }
    let mut sum_p = 0.0_f64;
    for &v in &lp {
        if v.is_finite() {
            sum_p += exp_f64(v - max_lp);
        }
    }
    let lse_p = max_lp + ln_f64(sum_p);
    let mut log_p = [f64::NEG_INFINITY; RMTC_K_TOP + 1];
    for j in 0..=RMTC_K_TOP {
        if lp[j].is_finite() {
            log_p[j] = lp[j] - lse_p;
        }
    }

    // Student full-vocab logsumexp in ascending vocab index order.
    let mut max_z = f64::NEG_INFINITY;
    for &z in student_logits_f32 {
        let zf = f64::from(z);
        if zf > max_z {
            max_z = zf;
        }
    }
    let mut sum_z = 0.0_f64;
    for &z in student_logits_f32 {
        sum_z += exp_f64(f64::from(z) - max_z);
    }
    let lse_q = max_z + ln_f64(sum_z);

    let mut log_q_top = [0.0_f64; RMTC_K_TOP];
    let mut sum_q = 0.0_f64;
    for j in 0..RMTC_K_TOP {
        let id = pairs[j].0 as usize;
        if id >= student_logits_f32.len() {
            return Err(Error::InvalidArgument("kl65_exam_t0: teacher token id out of range".into()));
        }
        let lq = f64::from(student_logits_f32[id]) - lse_q;
        log_q_top[j] = lq;
        sum_q += exp_f64(lq);
    }
    let gap = 1.0 - sum_q;
    let mut kl = 0.0_f64;
    for j in 0..RMTC_K_TOP {
        if log_p[j].is_finite() {
            let p = exp_f64(log_p[j]);
            if p > 0.0 {
                kl += p * (log_p[j] - log_q_top[j]);
            }
        }
    }
    if log_p[RMTC_K_TOP].is_finite() && gap > 0.0 {
        let p_t = exp_f64(log_p[RMTC_K_TOP]);
        if p_t > 0.0 {
            kl += p_t * (log_p[RMTC_K_TOP] - ln_f64(gap));
        }
    }
    Ok(if kl < 0.0 { 0.0 } else { kl })
}

/// Pre-`top-k` LEGO target routing margin loss (`docs/FP_CONTRACT_EXTENT.md` §3):
/// `L_margin = mean(relu(m - (max_{e in ΔE_open} z_e - z_(k))))` on raw `F32` router logits.
/// Ties in `max` pick the lowest open expert ID; `relu(0)` grad is `0`.
pub fn lego_margin_loss(
    raw_logits_f32: &Array,
    open_start: usize,
    top_k: usize,
    margin_m: f32,
) -> Result<Array> {
    let &[t, e_tot] = raw_logits_f32.shape() else {
        return Err(Error::InvalidArgument(format!(
            "lego_margin_loss expects [T, E], got {:?}",
            raw_logits_f32.shape()
        )));
    };
    if t == 0 || open_start >= e_tot || top_k == 0 || top_k > e_tot {
        return Err(Error::InvalidArgument(format!(
            "lego_margin_loss invalid dims T={t}, E={e_tot}, open_start={open_start}, top_k={top_k}"
        )));
    }
    let dev = raw_logits_f32.device();
    let z = if raw_logits_f32.dtype() == Dtype::F32 {
        raw_logits_f32.clone()
    } else {
        raw_logits_f32.try_astype(Dtype::F32)?
    };
    // z_(k) = k-th largest of stop_grad(z) across [core | sealed | open].
    // `try_top_k` returns the top-k indices in ascending index order, so `z_(k)` is the minimum
    // of those k gathered values (`-max(-top_vals)` is exact sign-bit negation, 0-ULP).
    let top_idx = z.try_top_k(top_k)?;
    let top_vals = z.try_gather_last(&top_idx)?;
    let z_k = stop_grad(&top_vals.try_neg()?.try_max_axes(&[-1], true)?.try_neg()?)?;

    // max_{e in ΔE_open} z_e with tie-break to lowest open ID via `top_k(1) + gather_last`.
    let open = z.try_slice(-1, open_start, e_tot)?;
    let max_open_idx = open.try_top_k(1)?;
    let max_open = open.try_gather_last(&max_open_idx)?;

    let diff = max_open.try_binary(&z_k, BinaryOp::Sub)?;
    let hinge_in = Array::scalar(margin_m, dev)?.try_binary(&diff, BinaryOp::Sub)?;
    let zero = Array::scalar(0.0, dev)?;
    let active = hinge_in.try_compare(&zero, CompareOp::Gt)?;
    let hinge = Array::try_where(&active, &hinge_in, &zero)?.try_reshape(&[t])?;
    hinge
        .try_sum(-1)?
        .try_binary(&Array::scalar(t as f32, dev)?, BinaryOp::Div)
}

/// LEGO anchor feature-matching loss `mean((f32(h_s) - stop_grad(f32(h_a)))^2)`
/// (`docs/FP_CONTRACT_EXTENT.md` §4).
pub fn lego_anchor_match_loss(h_student: &Array, h_anchor: &Array) -> Result<Array> {
    if h_student.shape() != h_anchor.shape() || h_student.size() == 0 {
        return Err(Error::InvalidArgument(format!(
            "lego_anchor_match_loss shape mismatch: {:?} vs {:?}",
            h_student.shape(),
            h_anchor.shape()
        )));
    }
    let hs = h_student.try_astype(Dtype::F32)?;
    let ha = stop_grad(&h_anchor.try_astype(Dtype::F32)?)?;
    let diff = hs.try_binary(&ha, BinaryOp::Sub)?;
    let sq = diff.try_binary(&diff, BinaryOp::Mul)?;
    let n = sq.size();
    sq.try_reshape(&[n])?
        .try_sum(-1)?
        .try_binary(&Array::scalar(n as f32, h_student.device())?, BinaryOp::Div)
}

/// Scatter `[T, k]` combine weights to `[T, E_tot]` (unselected `+0.0`).
fn scatter_combine_weights(idx: &Array, weights_f32: &Array, e_tot: usize) -> Result<Array> {
    let &[t, _k] = idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "scatter_combine_weights expects [T, k], got {:?}",
            idx.shape()
        )));
    };
    let scattered = Array::try_scatter_along_last(weights_f32, idx, e_tot)?;
    // `try_scatter_along_last` returns `[T, k, E_tot]` -> sum over `k` axis to get `[T, E_tot]`.
    if scattered.ndim() == 3 {
        scattered.try_sum_axes(&[1], false)
    } else {
        scattered.try_reshape(&[t, e_tot])
    }
}

/// LEGO anchor router Jensen-Shannon divergence loss (`F32`, pre-round combine weights scattered to
/// global expert IDs, `docs/FP_CONTRACT_EXTENT.md` §4).
pub fn lego_anchor_router_js_loss(
    idx_student: &Array,
    w_student_f32: &Array,
    idx_anchor: &Array,
    w_anchor_f32: &Array,
    e_tot: usize,
) -> Result<Array> {
    let &[t, _] = idx_student.shape() else {
        return Err(Error::InvalidArgument("lego_anchor_router_js_loss expects 2-D idx".into()));
    };
    if t == 0 {
        return Err(Error::InvalidArgument("lego_anchor_router_js_loss: empty sequence".into()));
    }
    let dev = w_student_f32.device();
    let p = stop_grad(&scatter_combine_weights(idx_anchor, &w_anchor_f32.try_astype(Dtype::F32)?, e_tot)?)?;
    let q = scatter_combine_weights(idx_student, &w_student_f32.try_astype(Dtype::F32)?, e_tot)?;
    let half = Array::scalar(0.5, dev)?;
    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let m = half.try_binary(&p.try_binary(&q, BinaryOp::Add)?, BinaryOp::Mul)?;

    let m_pos = m.try_compare(&zero, CompareOp::Gt)?;
    let safe_m = Array::try_where(&m_pos, &m, &one)?;
    let log_m = safe_m.try_log()?;

    let p_pos = p.try_compare(&zero, CompareOp::Gt)?;
    let safe_p = Array::try_where(&p_pos, &p, &one)?;
    let pm_term = p.try_binary(&safe_p.try_log()?.try_binary(&log_m, BinaryOp::Sub)?, BinaryOp::Mul)?;
    let kl_pm = Array::try_where(&m_pos, &Array::try_where(&p_pos, &pm_term, &zero)?, &zero)?
        .try_sum_axes(&[-1], false)?;

    let q_pos = q.try_compare(&zero, CompareOp::Gt)?;
    let safe_q = Array::try_where(&q_pos, &q, &one)?;
    let qm_term = q.try_binary(&safe_q.try_log()?.try_binary(&log_m, BinaryOp::Sub)?, BinaryOp::Mul)?;
    let kl_qm = Array::try_where(&m_pos, &Array::try_where(&q_pos, &qm_term, &zero)?, &zero)?
        .try_sum_axes(&[-1], false)?;

    let js_row = half
        .try_binary(&kl_pm, BinaryOp::Mul)?
        .try_binary(&half.try_binary(&kl_qm, BinaryOp::Mul)?, BinaryOp::Add)?;
    js_row
        .try_sum(-1)?
        .try_binary(&Array::scalar(t as f32, dev)?, BinaryOp::Div)
}

/// Exact `F32` left-to-right total objective (`docs/FP_CONTRACT_EXTENT.md` §4):
/// `L = (((L_KL65 + λ_margin * L_margin) + L_LM) + λ_feat * L_match) + λ_router * L_router`.
#[allow(clippy::too_many_arguments)]
pub fn combine_total_loss_f32(
    l_kl65: &Array,
    l_margin: &Array,
    l_lm: &Array,
    l_match: &Array,
    l_router: &Array,
    lam_margin: f32,
    lam_feat: f32,
    lam_router: f32,
) -> Result<Array> {
    let dev = l_kl65.device();
    let s1 = l_kl65.try_binary(
        &Array::scalar(lam_margin, dev)?.try_binary(l_margin, BinaryOp::Mul)?,
        BinaryOp::Add,
    )?;
    let s2 = s1.try_binary(l_lm, BinaryOp::Add)?;
    let s3 = s2.try_binary(
        &Array::scalar(lam_feat, dev)?.try_binary(l_match, BinaryOp::Mul)?,
        BinaryOp::Add,
    )?;
    s3.try_binary(
        &Array::scalar(lam_router, dev)?.try_binary(l_router, BinaryOp::Mul)?,
        BinaryOp::Add,
    )
}

/// Chunked next-token NLL mean scalar (`F32`, `LOSS_CHUNK_ROWS = 128`, custom VJP over `h`)
/// from pre-final-norm hidden rows `x_sup [N, D]` (`docs/FP_CONTRACT_EXTENT.md` §4).
pub fn extent_lm_nll_loss_chunked(
    model: &LlamaModel,
    x_sup: &Array,
    target_ids: &[u32],
) -> Result<Array> {
    let n = target_ids.len();
    if n == 0 {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let h = model.norm_hidden_for_logits(x_sup)?;
    let head = model.try_head_linear()?;
    let post = model.head_post();
    let chunk = effective_loss_chunk_rows();
    let nll_chunk = |lin: &Linear, hc: &Array, ids: &[u32]| -> Result<Array> {
        let idx = Array::from_indices(ids, &[ids.len()], hc.device())?;
        post.apply(&lin.forward(hc)?)?
            .try_astype(Dtype::F32)?
            .try_log_softmax(-1)?
            .try_take_along_last(&idx)?
            .try_neg()
    };
    let rows = if n <= chunk {
        nll_chunk(head, &h, target_ids)?
    } else {
        let mut parts = Vec::with_capacity(n.div_ceil(chunk));
        for lo in (0..n).step_by(chunk) {
            let hi = (lo + chunk).min(n);
            parts.push(nll_chunk(head, &h.try_slice(0, lo, hi)?, &target_ids[lo..hi])?);
        }
        let refs: Vec<&Array> = parts.iter().collect();
        let out = Array::try_concatenate(&refs, 0)?;
        let ids_owned = target_ids.to_vec();
        let h_cap = h.clone();
        let head_cap = clone_linear(head);
        register_custom_vjp(&out, vec![h.clone()], move |g_nll, active| {
            if !active.contains(&h_cap.ptr_id()) {
                return Ok(vec![None]);
            }
            let mut gh_parts = Vec::with_capacity(n.div_ceil(chunk));
            for lo in (0..n).step_by(chunk) {
                let hi = (lo + chunk).min(n);
                let hc = h_cap.try_slice(0, lo, hi)?;
                let gc = g_nll.try_slice(0, lo, hi)?;
                let head_c = clone_linear(&head_cap);
                let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                let (_, gs) = vjp(
                    move |p| {
                        Ok(vec![
                            post.apply(&head_c.forward(&p[0])?)?
                                .try_astype(Dtype::F32)?
                                .try_log_softmax(-1)?
                                .try_take_along_last(&idx)?
                                .try_neg()?,
                        ])
                    },
                    std::slice::from_ref(&hc),
                    std::slice::from_ref(&gc),
                )?;
                gh_parts.push(gs[0].clone());
            }
            let refs: Vec<&Array> = gh_parts.iter().collect();
            Ok(vec![Some(Array::try_concatenate(&refs, 0)?)])
        });
        out
    };
    rows.try_sum(-1)?
        .try_binary(&Array::scalar(n as f32, x_sup.device())?, BinaryOp::Div)
}
