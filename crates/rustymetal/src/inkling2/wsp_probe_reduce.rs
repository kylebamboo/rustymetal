//! T0 host `f64` probe reduction, `512 MiB` tap-cap enforcement, and worst-slot router drift
//! guards for [`super`] (`docs/FP_CONTRACT_WSP.md` §9.4).

use super::{
    ActiveProbe, AllSlotRouters, MAX_PROBE_TAP_BYTES, ProbeMode, SlotRouterSeq, SlotTaps,
    WorstSlotRouterReport, WspInklingAccum, WspInklingStep, WspSlotAccum,
};
use crate::wsp::{RouterDriftConfig, RouterDriftStats, moe_router_drift_t0};
use crate::{Array, Dtype, Error, Result};

fn read_f32_widened(arr: &Array) -> Result<Vec<f32>> {
    let dt = arr.dtype();
    let bits = arr.to_bits()?;
    Ok(match dt {
        Dtype::F32 => bits.into_iter().map(f32::from_bits).collect(),
        _ => bits.into_iter().map(|b| dt.load(b)).collect(),
    })
}

fn mean_rows_checked_t0(
    arr: &Array,
    slot_il: usize,
    query_positions: &[usize],
) -> Result<Vec<f64>> {
    let &[q, cols] = arr.shape() else {
        return Err(Error::Internal(format!(
            "inkling2 WSP probe: expected 2-D [Q, C] tap at slot {slot_il}, got {:?}",
            arr.shape()
        )));
    };
    if q != query_positions.len() {
        return Err(Error::Internal(format!(
            "inkling2 WSP probe: tap rows {q} != query_positions.len() {}",
            query_positions.len()
        )));
    }
    let vals = read_f32_widened(arr)?;
    let mut acc = vec![0.0_f64; cols];
    for (qi, &p) in query_positions.iter().enumerate() {
        let row = &vals[qi * cols..(qi + 1) * cols];
        for (dst, &v) in acc.iter_mut().zip(row) {
            if !v.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "inkling2 WSP probe: non-finite activation at slot {slot_il} pos {p}"
                )));
            }
            *dst += f64::from(v);
        }
    }
    let inv_q = 1.0_f64 / (q as f64);
    for v in &mut acc {
        *v *= inv_q;
    }
    Ok(acc)
}

fn eval_checked_taps(logits: Option<&Array>, slot_taps: &[SlotTaps]) -> Result<()> {
    let mut total_bytes: usize = 0;
    let mut add_bytes = |a: &Array| -> Result<()> {
        let nb = a
            .size()
            .checked_mul(a.dtype().size())
            .ok_or_else(|| Error::InvalidArgument("wsp_probe: tap byte count overflow".into()))?;
        total_bytes = total_bytes
            .checked_add(nb)
            .ok_or_else(|| Error::InvalidArgument("wsp_probe: tap byte count overflow".into()))?;
        if total_bytes > MAX_PROBE_TAP_BYTES {
            return Err(Error::InvalidArgument(format!(
                "wsp_probe: tap {total_bytes} B > 512 MiB cap"
            )));
        }
        Ok(())
    };

    let mut roots: Vec<&Array> =
        Vec::with_capacity(usize::from(logits.is_some()) + slot_taps.len() * 5);
    if let Some(l) = logits {
        roots.push(l);
    }
    for st in slot_taps {
        for a in [
            &st.contrast,
            &st.pre_o,
            &st.moe_act,
            &st.router_idx,
            &st.router_w_raw,
            &st.router_w_eff,
        ]
        .into_iter()
        .flatten()
        {
            add_bytes(a)?;
            roots.push(a);
        }
    }
    if !roots.is_empty() {
        crate::eval(&roots)?;
    }
    Ok(())
}

fn reduce_router_slot(
    st: &mut SlotTaps,
    il: usize,
    q_len: usize,
    top_k: usize,
) -> Result<(Vec<u32>, SlotRouterSeq)> {
    let idx_arr = st.router_idx.take().ok_or_else(|| {
        Error::Internal(format!("inkling2 WSP probe: missing router idx at slot {il}"))
    })?;
    let w_raw_arr = st.router_w_raw.take().ok_or_else(|| {
        Error::Internal(format!("inkling2 WSP probe: missing router w_raw at slot {il}"))
    })?;
    let idx_u32 = idx_arr.to_bits()?;
    let w_raw_f32 = read_f32_widened(&w_raw_arr)?;
    drop(idx_arr);
    drop(w_raw_arr);

    let mut router_sparse = Vec::with_capacity(q_len);
    for qi in 0..q_len {
        let mut row = Vec::with_capacity(top_k);
        for s in 0..top_k {
            let flat = qi * top_k + s;
            let id = idx_u32[flat];
            let id16 = u16::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!(
                    "inkling2 WSP router probe: expert id {id} exceeds u16"
                ))
            })?;
            row.push((id16, w_raw_f32[flat]));
        }
        router_sparse.push(row);
    }
    Ok((idx_u32, router_sparse))
}

fn reduce_full_slot(
    st: &mut SlotTaps,
    il: usize,
    query_positions: &[usize],
    num_experts: usize,
    top_k: usize,
) -> Result<WspSlotAccum> {
    let q_len = query_positions.len();
    let inv_q = 1.0_f64 / (q_len as f64);
    let contrast_arr = st.contrast.take().ok_or_else(|| {
        Error::Internal(format!("inkling2 WSP probe: missing contrast tap at slot {il}"))
    })?;
    let contrast_mean = mean_rows_checked_t0(&contrast_arr, il, query_positions)?;
    drop(contrast_arr);

    let pre_o_mean = match st.pre_o.take() {
        Some(a) => {
            let m = mean_rows_checked_t0(&a, il, query_positions)?;
            drop(a);
            Some(m)
        }
        None => None,
    };

    let (idx_u32, router_sparse) = reduce_router_slot(st, il, q_len, top_k)?;

    let moe_uncond_mean = match st.moe_act.take() {
        Some(act_arr) => {
            let w_eff_arr = st.router_w_eff.take().ok_or_else(|| {
                Error::Internal(format!("inkling2 WSP probe: missing router w_eff at slot {il}"))
            })?;
            let w_eff_f32 = read_f32_widened(&w_eff_arr)?;
            let act_f32 = read_f32_widened(&act_arr)?;
            let im = act_arr.shape()[1] / top_k.max(1);
            drop(w_eff_arr);
            drop(act_arr);

            let mut means = vec![vec![0.0_f64; im]; num_experts];
            for (qi, &p) in query_positions.iter().enumerate() {
                for s in 0..top_k {
                    let flat = qi * top_k + s;
                    let e = idx_u32[flat] as usize;
                    if e >= num_experts {
                        return Err(Error::InvalidArgument(format!(
                            "inkling2 WSP probe: expert index {e} >= {num_experts} at slot {il}"
                        )));
                    }
                    let r_te = f64::from(w_eff_f32[flat]);
                    if !r_te.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "inkling2 WSP probe: non-finite activation at slot {il} pos {p}"
                        )));
                    }
                    let off = flat * im;
                    let acc = &mut means[e];
                    for (dst, &v) in acc.iter_mut().zip(&act_f32[off..off + im]) {
                        if !v.is_finite() {
                            return Err(Error::InvalidArgument(format!(
                                "inkling2 WSP probe: non-finite activation at slot {il} pos {p}"
                            )));
                        }
                        *dst += r_te * f64::from(v);
                    }
                }
            }
            for acc in &mut means {
                for v in acc {
                    *v *= inv_q;
                }
            }
            Some(means)
        }
        None => {
            st.router_w_eff = None;
            None
        }
    };

    Ok(WspSlotAccum {
        slot_il: il,
        phys_layer: st.phys_layer,
        contrast_mean,
        pre_o_mean,
        moe_uncond_mean,
        router_sparse,
    })
}

pub(super) fn reduce_step(state: ActiveProbe, logits: Array) -> Result<WspInklingStep> {
    let ActiveProbe {
        target,
        n_slots,
        n_phys,
        num_experts,
        top_k,
        query_positions,
        slots: mut slot_taps,
        ..
    } = state;

    eval_checked_taps(Some(&logits), &slot_taps)?;

    let mut out_slots = Vec::with_capacity(n_slots);
    for (il, st) in slot_taps.iter_mut().enumerate() {
        if !st.seen {
            return Err(Error::Internal(format!(
                "inkling2 WSP probe: virtual slot {il} was not visited during forward"
            )));
        }
        out_slots.push(reduce_full_slot(st, il, &query_positions, num_experts, top_k)?);
    }

    Ok(WspInklingStep {
        logits,
        accum: WspInklingAccum { n_slots, n_phys, target, query_positions, slots: out_slots },
    })
}

pub(super) fn reduce_accum_only(
    state: ActiveProbe,
) -> Result<(WspInklingAccum, Option<AllSlotRouters>)> {
    let ActiveProbe {
        mode,
        target,
        n_slots,
        n_phys,
        num_experts,
        top_k,
        query_positions,
        slots: mut slot_taps,
        ..
    } = state;
    let ProbeMode::LayerFiltered { target_phys_layer, capture_all_slot_routers, .. } = mode else {
        return Err(Error::Internal("inkling2 WSP probe: expected LayerFiltered mode".into()));
    };

    eval_checked_taps(None, &slot_taps)?;

    let q_len = query_positions.len();
    let mut out_slots = Vec::new();
    let mut all_routers = if capture_all_slot_routers {
        Some(Vec::with_capacity(n_slots))
    } else {
        None
    };

    for (il, st) in slot_taps.iter_mut().enumerate() {
        if !st.seen {
            return Err(Error::Internal(format!(
                "inkling2 WSP probe: virtual slot {il} was not visited during forward"
            )));
        }
        if st.phys_layer == target_phys_layer {
            let slot_acc = reduce_full_slot(st, il, &query_positions, num_experts, top_k)?;
            if let Some(ref mut ar) = all_routers {
                ar.push(slot_acc.router_sparse.clone());
            }
            out_slots.push(slot_acc);
        } else if let Some(ref mut ar) = all_routers {
            let (_, router_sparse) = reduce_router_slot(st, il, q_len, top_k)?;
            ar.push(router_sparse);
        }
    }

    Ok((
        WspInklingAccum { n_slots, n_phys, target, query_positions, slots: out_slots },
        all_routers,
    ))
}

pub(super) fn reduce_router_only(state: ActiveProbe) -> Result<AllSlotRouters> {
    let ActiveProbe { n_slots, top_k, query_positions, slots: mut slot_taps, .. } = state;
    eval_checked_taps(None, &slot_taps)?;
    let q_len = query_positions.len();
    let mut out = Vec::with_capacity(n_slots);
    for (il, st) in slot_taps.iter_mut().enumerate() {
        if !st.seen {
            return Err(Error::Internal(format!(
                "inkling2 WSP probe: virtual slot {il} was not visited during forward"
            )));
        }
        let (_, router_sparse) = reduce_router_slot(st, il, q_len, top_k)?;
        out.push(router_sparse);
    }
    Ok(out)
}

/// Evaluate [`moe_router_drift_t0`] independently for EVERY virtual slot `il in 0..N_slot` and
/// enforce `cfg` on the **worst virtual slot** (`min_{il} jaccard >= min_jaccard`,
/// `max_{il} tv <= max_tv`, `max_{il} d_js <= max_d_js_nats`) — NEVER averaged across slots.
pub fn check_inkling2_router_drift_worst_slot<S: AsRef<[(u16, f32)]>>(
    base_slots: &[Vec<S>],
    edited_slots: &[Vec<S>],
    cfg: &RouterDriftConfig,
) -> Result<WorstSlotRouterReport> {
    if base_slots.is_empty() || base_slots.len() != edited_slots.len() {
        return Err(Error::InvalidArgument(format!(
            "check_inkling2_router_drift_worst_slot: mismatched or empty slot counts ({} vs {})",
            base_slots.len(),
            edited_slots.len()
        )));
    }
    let mut passed = true;
    let mut worst_slot_il = 0usize;
    let mut min_jaccard = f64::INFINITY;
    let mut max_tv = f64::NEG_INFINITY;
    let mut max_d_js_nats = f64::NEG_INFINITY;
    let mut worst_stats = RouterDriftStats {
        tokens: 0,
        mean_jaccard: 1.0,
        mean_tv: 0.0,
        mean_d_js_nats: 0.0,
    };
    let mut first_fail_recorded = false;

    for il in 0..base_slots.len() {
        let stats = moe_router_drift_t0(&base_slots[il], &edited_slots[il])?;
        let slot_ok = stats.passes(cfg)?;
        if stats.mean_jaccard < min_jaccard {
            min_jaccard = stats.mean_jaccard;
        }
        if stats.mean_tv > max_tv {
            max_tv = stats.mean_tv;
            if !first_fail_recorded {
                worst_slot_il = il;
                worst_stats = stats;
            }
        }
        if stats.mean_d_js_nats > max_d_js_nats {
            max_d_js_nats = stats.mean_d_js_nats;
        }
        if !slot_ok {
            passed = false;
            if !first_fail_recorded || stats.mean_tv > worst_stats.mean_tv {
                first_fail_recorded = true;
                worst_slot_il = il;
                worst_stats = stats;
            }
        }
    }
    Ok(WorstSlotRouterReport {
        n_slots: base_slots.len(),
        worst_slot_il,
        min_jaccard,
        max_tv,
        max_d_js_nats,
        worst_stats,
        passed,
    })
}

/// Convenience wrapper over [`check_inkling2_router_drift_worst_slot`] for two [`WspInklingAccum`]s.
pub fn check_inkling2_accum_router_drift(
    base: &WspInklingAccum,
    edited: &WspInklingAccum,
    cfg: &RouterDriftConfig,
) -> Result<WorstSlotRouterReport> {
    let base_s: AllSlotRouters = base.slots.iter().map(|s| s.router_sparse.clone()).collect();
    let edit_s: AllSlotRouters = edited.slots.iter().map(|s| s.router_sparse.clone()).collect();
    check_inkling2_router_drift_worst_slot(&base_s, &edit_s, cfg)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::super::{QuerySelect, WspProbeTarget};
    use super::*;
    use crate::Device;

    fn mk_probe(slot: SlotTaps) -> ActiveProbe {
        ActiveProbe {
            mode: ProbeMode::Full,
            target: WspProbeTarget::Attention,
            seq_len: 1,
            n_slots: 1,
            n_phys: 1,
            num_experts: 2,
            top_k: 1,
            query_positions: vec![0],
            select: QuerySelect::Contiguous { lo: 0, hi: 1 },
            current_slot: None,
            slots: vec![slot],
        }
    }

    #[test]
    fn reduce_step_enforces_u16_expert_id_and_512mib_tap_cap() {
        let logits = Array::from_slice(&[0.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let contrast = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let idx = Array::from_indices(&[70_000u32], &[1, 1], Device::Cpu).unwrap();
        let w_raw = Array::from_slice(&[0.5f32], &[1, 1], Device::Cpu).unwrap();
        let err17 = reduce_step(
            mk_probe(SlotTaps {
                phys_layer: 0,
                seen: true,
                contrast: Some(contrast),
                router_idx: Some(idx),
                router_w_raw: Some(w_raw),
                ..SlotTaps::default()
            }),
            logits.clone(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(err17, Error::InvalidArgument(ref s) if s == "inkling2 WSP router probe: expert id 70000 exceeds u16"),
            "expected #17, got {err17:?}"
        );

        let big = Array::scalar(1.0f32, Device::Cpu)
            .unwrap()
            .try_broadcast_to(&[1024, 1024, 129])
            .unwrap();
        let err24a = reduce_step(
            mk_probe(SlotTaps {
                phys_layer: 0,
                seen: true,
                contrast: Some(big),
                ..SlotTaps::default()
            }),
            logits,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err24a, Error::InvalidArgument(ref s) if s.starts_with("wsp_probe: tap ") && s.ends_with(" B > 512 MiB cap")),
            "expected #24a, got {err24a:?}"
        );
    }
}
