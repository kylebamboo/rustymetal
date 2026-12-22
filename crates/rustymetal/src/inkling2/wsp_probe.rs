//! Zero-overhead, panic-safe RAII 48-slot WSP probe for Inkling 2 / Inkling 2 Loop
//! (`docs/FP_CONTRACT_WSP.md` §9.4).
//!
//! Uses a thread-local `PROBE_ACTIVE: Cell<bool>` fast check (1 predicted-false TLS load on
//! normal forward), indexes every tap by virtual slot `il in 0..N_slot` (never `.push()`),
//! lazy-slices `query_positions` inside tap hooks so full-`T` intermediates are not pinned across
//! `256 MiB` eval flushes, enforces a `512 MiB` tap cap, pins `ExecMode::Exact` at all 5 forward
//! sites without mutating `model.exec_mode`, evaluates `logits` + all slot taps in ONE batched
//! `crate::eval(&roots)`, and runs per-slot worst-case (`max`) router drift guards.

use crate::moe::Experts;
use crate::nn::LlamaModel;
use crate::wsp::{RouterDriftConfig, RouterDriftStats, moe_router_drift_t0};
use crate::{Array, Dtype, Error, Result};
use std::cell::{Cell, RefCell};

/// Maximum cumulative staged tap bytes per probe step (`512 MiB`, `docs/FP_CONTRACT_WSP.md` §2.1).
pub const MAX_PROBE_TAP_BYTES: usize = 512 * 1024 * 1024;

/// Target family captured by [`probe_inkling2_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WspProbeTarget {
    /// Captures pre-`o_proj` (`gated_attn`) and post-`attn_post_conv` contrast (`ffn_inp`), plus
    /// 48-slot unbiased router `(idx, w_raw)`.
    Attention,
    /// Captures per-layer `Experts::Dense` pre-`down` (`act`) and post-`ffn_post_conv` contrast
    /// (`ffn_out`, pre-residual-add), plus 48-slot unbiased router `(idx, w_raw)`.
    Moe,
}

/// Reduced T0 host `f64` activations and sparse router sequences for one virtual slot `il`.
#[derive(Clone, Debug)]
pub struct WspSlotAccum {
    pub slot_il: usize,
    pub phys_layer: usize,
    /// Mean contrast activation `[D]` over `query_positions` (`ffn_inp` or `ffn_out`).
    pub contrast_mean: Vec<f64>,
    /// Mean pre-`o_proj` `gated_attn` `[H * D_h]` when `WspProbeTarget::Attention`.
    pub pre_o_mean: Option<Vec<f64>>,
    /// Unconditional router-weighted `[E][I_e]` mean pre-`down` activations when
    /// `WspProbeTarget::Moe` and physical layer `phys_layer` has `Experts::Dense`.
    pub moe_uncond_mean: Option<Vec<Vec<f64>>>,
    /// Per-query-position unbiased sparse router entries `(expert_id as u16, w_raw)` (`[Q][K]`).
    pub router_sparse: Vec<Vec<(u16, f32)>>,
}

/// Complete reduced T0 host `f64` probe accumulator across all virtual slots `0..N_slot`.
#[derive(Clone, Debug)]
pub struct WspInklingAccum {
    pub n_slots: usize,
    pub n_phys: usize,
    pub target: WspProbeTarget,
    pub query_positions: Vec<usize>,
    pub slots: Vec<WspSlotAccum>,
}

/// Output of one batched cacheless Inkling 2 WSP probe step.
pub struct WspInklingStep {
    /// Evaluated Exact-tier logits (`[T, V_unpad]`).
    pub logits: Array,
    /// Reduced per-slot T0 `f64` activations and unbiased router sequences.
    pub accum: WspInklingAccum,
}

/// Worst-slot (`max` across all `il in 0..N_slot`) router drift guard summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstSlotRouterReport {
    pub n_slots: usize,
    pub worst_slot_il: usize,
    pub min_jaccard: f64,
    pub max_tv: f64,
    pub max_d_js_nats: f64,
    pub worst_stats: RouterDriftStats,
    pub passed: bool,
}

enum QuerySelect {
    Contiguous { lo: usize, hi: usize },
    Gather { indices: Array },
}

#[derive(Default)]
struct SlotTaps {
    phys_layer: usize,
    seen: bool,
    contrast: Option<Array>,
    pre_o: Option<Array>,
    moe_act: Option<Array>,
    router_idx: Option<Array>,
    router_w_raw: Option<Array>,
    router_w_eff: Option<Array>,
}

struct ActiveProbe {
    target: WspProbeTarget,
    seq_len: usize,
    n_slots: usize,
    n_phys: usize,
    num_experts: usize,
    top_k: usize,
    query_positions: Vec<usize>,
    select: QuerySelect,
    current_slot: Option<(usize, usize)>,
    slots: Vec<SlotTaps>,
}

thread_local! {
    static PROBE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PROBE_STATE: RefCell<Option<ActiveProbe>> = const { RefCell::new(None) };
}

/// Fast single-cycle TLS check used on the hot forward path (zero `RefCell` borrow off-probe).
#[inline]
pub(crate) fn is_active() -> bool {
    PROBE_ACTIVE.with(Cell::get)
}

/// Returns `true` iff an Inkling 2 WSP probe session is currently active on this thread.
pub fn is_probe_active() -> bool {
    is_active()
}

/// Test-only helper to execute a closure while an Inkling 2 `ProbeStepGuard` is installed on this
/// thread, verifying panic-safe RAII cleanup and nested-probe refusal.
#[doc(hidden)]
pub fn with_probe_guard_for_test<R>(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
    f: impl FnOnce() -> R,
) -> Result<R> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported(
            "inkling2 wsp probe requires an Inkling 2 model".into(),
        ));
    };
    let n_slots = ink.config.cache_slots();
    let n_phys = ink.layers.len();
    let (num_experts, top_k) = model.moe_geometry();
    let select = QuerySelect::Contiguous { lo: 0, hi: query_positions.len().min(tokens.len()) };
    let _guard = ProbeStepGuard::install(ActiveProbe {
        target,
        seq_len: tokens.len(),
        n_slots,
        n_phys,
        num_experts,
        top_k,
        query_positions: query_positions.to_vec(),
        select,
        current_slot: None,
        slots: (0..n_slots).map(|_| SlotTaps::default()).collect(),
    })?;
    Ok(f())
}

/// Panic-safe RAII guard for one Inkling 2 WSP probe forward step.
pub(crate) struct ProbeStepGuard {
    armed: bool,
}

impl ProbeStepGuard {
    fn install(state: ActiveProbe) -> Result<Self> {
        if PROBE_ACTIVE.with(Cell::get) {
            return Err(Error::InvalidArgument(
                "inkling2 wsp probe: nested probe session is already active on this thread".into(),
            ));
        }
        PROBE_STATE.with(|c| *c.borrow_mut() = Some(state));
        PROBE_ACTIVE.with(|f| f.set(true));
        Ok(Self { armed: true })
    }

    fn finish_step(mut self, logits: Array) -> Result<WspInklingStep> {
        self.armed = false;
        PROBE_ACTIVE.with(|f| f.set(false));
        let state = PROBE_STATE
            .with(|c| c.borrow_mut().take())
            .ok_or_else(|| Error::Internal("inkling2 wsp probe: active state disappeared".into()))?;
        reduce_step(state, logits)
    }
}

impl Drop for ProbeStepGuard {
    fn drop(&mut self) {
        if self.armed {
            PROBE_ACTIVE.with(|f| f.set(false));
            let _ = PROBE_STATE.with(|c| c.try_borrow_mut().map(|mut g| *g = None));
        }
    }
}

/// Panic-safe RAII guard setting `(il, ip)` for the active virtual slot inside `run_layer`.
#[must_use]
pub(crate) struct SlotGuard {
    prev: Option<(usize, usize)>,
    active: bool,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = PROBE_STATE.with(|c| {
                c.try_borrow_mut().map(|mut g| {
                    if let Some(s) = g.as_mut() {
                        s.current_slot = self.prev;
                    }
                })
            });
        }
    }
}

#[inline]
pub(crate) fn enter_slot(il: usize, ip: usize) -> SlotGuard {
    if !is_active() {
        return SlotGuard { prev: None, active: false };
    }
    PROBE_STATE.with(|c| match c.borrow_mut().as_mut() {
        Some(s) if il < s.n_slots => {
            let prev = s.current_slot.replace((il, ip));
            s.slots[il].phys_layer = ip;
            s.slots[il].seen = true;
            SlotGuard { prev, active: true }
        }
        _ => SlotGuard { prev: None, active: false },
    })
}

fn lazy_slice_queries(arr: &Array, seq_len: usize, select: &QuerySelect) -> Result<Array> {
    let tail = arr
        .size()
        .checked_div(seq_len)
        .ok_or_else(|| Error::Internal("wsp_probe: seq_len == 0".into()))?;
    if tail.checked_mul(seq_len) != Some(arr.size()) {
        return Err(Error::Internal(format!(
            "wsp_probe: tap shape {:?} not divisible by seq_len {seq_len}",
            arr.shape()
        )));
    }
    let flat = arr.try_reshape(&[seq_len, tail])?;
    match select {
        QuerySelect::Contiguous { lo, hi } => flat.try_slice(0, *lo, *hi)?.try_copy(),
        QuerySelect::Gather { indices } => flat.try_take_rows(indices),
    }
}

fn tap_slot_for(
    want_target: Option<WspProbeTarget>,
    arr: &Array,
    store: impl FnOnce(&mut SlotTaps, Array),
) -> Result<()> {
    PROBE_STATE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(s) = borrow.as_mut() else { return Ok(()) };
        if want_target.is_some_and(|wt| s.target != wt) {
            return Ok(());
        }
        let Some((il, _)) = s.current_slot else { return Ok(()) };
        let sliced = lazy_slice_queries(arr, s.seq_len, &s.select)?;
        store(&mut s.slots[il], sliced);
        Ok(())
    })
}

pub(crate) fn tap_pre_o_proj(gated_attn: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Attention), gated_attn, |st, a| st.pre_o = Some(a))
}

pub(crate) fn tap_attn_contrast(ffn_inp: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Attention), ffn_inp, |st, a| st.contrast = Some(a))
}

pub(crate) fn tap_moe_contrast(ffn_out: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Moe), ffn_out, |st, a| st.contrast = Some(a))
}

pub(crate) fn tap_moe_act(act: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Moe), act, |st, a| st.moe_act = Some(a))
}

pub(crate) fn tap_router(idx: &Array, w_raw: &Array, w_eff: &Array) -> Result<()> {
    PROBE_STATE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(s) = borrow.as_mut() else { return Ok(()) };
        let Some((il, _)) = s.current_slot else { return Ok(()) };
        let s_idx = lazy_slice_queries(idx, s.seq_len, &s.select)?;
        let s_raw = lazy_slice_queries(w_raw, s.seq_len, &s.select)?;
        s.slots[il].router_idx = Some(s_idx);
        s.slots[il].router_w_raw = Some(s_raw);
        if s.target == WspProbeTarget::Moe {
            let s_eff = lazy_slice_queries(w_eff, s.seq_len, &s.select)?;
            s.slots[il].router_w_eff = Some(s_eff);
        }
        Ok(())
    })
}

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

fn reduce_step(state: ActiveProbe, logits: Array) -> Result<WspInklingStep> {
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

    let mut roots: Vec<&Array> = Vec::with_capacity(1 + n_slots * 5);
    roots.push(&logits);
    for st in &slot_taps {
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
    crate::eval(&roots)?;
    drop(roots);

    let q_len = query_positions.len();
    let inv_q = 1.0_f64 / (q_len as f64);
    let mut out_slots = Vec::with_capacity(n_slots);

    for (il, st) in slot_taps.iter_mut().enumerate() {
        if !st.seen {
            return Err(Error::Internal(format!(
                "inkling2 WSP probe: virtual slot {il} was not visited during forward"
            )));
        }
        let contrast_arr = st.contrast.take().ok_or_else(|| {
            Error::Internal(format!("inkling2 WSP probe: missing contrast tap at slot {il}"))
        })?;
        let contrast_mean = mean_rows_checked_t0(&contrast_arr, il, &query_positions)?;
        drop(contrast_arr);

        let pre_o_mean = match st.pre_o.take() {
            Some(a) => {
                let m = mean_rows_checked_t0(&a, il, &query_positions)?;
                drop(a);
                Some(m)
            }
            None => None,
        };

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

        out_slots.push(WspSlotAccum {
            slot_il: il,
            phys_layer: st.phys_layer,
            contrast_mean,
            pre_o_mean,
            moe_uncond_mean,
            router_sparse,
        });
    }

    Ok(WspInklingStep {
        logits,
        accum: WspInklingAccum { n_slots, n_phys, target, query_positions, slots: out_slots },
    })
}

/// Run one cacheless, Exact-pinned Inkling 2 WSP probe forward over `tokens` at `query_positions`.
///
/// Evaluates `logits` and all 48-slot lazy-sliced taps in ONE batched `crate::eval(&roots)`,
/// reduces activations in T0 host `f64`, drops GPU tap clones before returning, and never mutates
/// `model.exec_mode`.
pub fn probe_inkling2_step(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
) -> Result<WspInklingStep> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported(
            "inkling2 wsp probe requires an Inkling 2 model".into(),
        ));
    };
    let t = tokens.len();
    let bad_q = query_positions.is_empty()
        || query_positions.iter().any(|&p| p >= t)
        || query_positions.windows(2).any(|w| w[0] >= w[1]);
    if bad_q {
        return Err(Error::InvalidArgument(
            "inkling2 wsp probe: query_positions must be non-empty, strictly increasing, and < T"
                .into(),
        ));
    }
    if target == WspProbeTarget::Moe
        && !ink
            .layers
            .iter()
            .any(|l| matches!(&l.moe.down, Experts::Dense { w } if w.dtype().is_float()))
    {
        return Err(Error::Unsupported(
            "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)".into(),
        ));
    }

    let n_slots = ink.config.cache_slots();
    let n_phys = ink.layers.len();
    let (num_experts, top_k) = model.moe_geometry();
    let p_min = query_positions[0];
    let p_max = query_positions[query_positions.len() - 1];
    let select = if p_max - p_min + 1 == query_positions.len() {
        QuerySelect::Contiguous { lo: p_min, hi: p_max + 1 }
    } else {
        let pos_u32: Vec<u32> = query_positions
            .iter()
            .map(|&p| {
                u32::try_from(p)
                    .map_err(|_| Error::InvalidArgument("query position exceeds u32".into()))
            })
            .collect::<Result<_>>()?;
        let indices = Array::from_indices(&pos_u32, &[pos_u32.len()], model.device)?;
        QuerySelect::Gather { indices }
    };

    let guard = ProbeStepGuard::install(ActiveProbe {
        target,
        seq_len: t,
        n_slots,
        n_phys,
        num_experts,
        top_k,
        query_positions: query_positions.to_vec(),
        select,
        current_slot: None,
        slots: (0..n_slots).map(|_| SlotTaps::default()).collect(),
    })?;

    let hidden = super::forward_hidden(model, ink, tokens, 1, None)?;
    let logits = model.logits_from_hidden(&hidden)?;
    guard.finish_step(logits)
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
    let base_s: Vec<Vec<Vec<(u16, f32)>>> =
        base.slots.iter().map(|s| s.router_sparse.clone()).collect();
    let edit_s: Vec<Vec<Vec<(u16, f32)>>> =
        edited.slots.iter().map(|s| s.router_sparse.clone()).collect();
    check_inkling2_router_drift_worst_slot(&base_s, &edit_s, cfg)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::Device;

    fn mk_probe(slot: SlotTaps) -> ActiveProbe {
        ActiveProbe {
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
