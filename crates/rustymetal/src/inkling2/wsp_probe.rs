//! Zero-overhead, panic-safe RAII 48-slot WSP probe for Inkling 2 / Inkling 2 Loop
//! (`docs/FP_CONTRACT_WSP.md` §9.4).
//!
//! Uses a thread-local `PROBE_ACTIVE: Cell<bool>` fast check (1 predicted-false TLS load on
//! normal forward), indexes every tap by virtual slot `il in 0..N_slot` (never `.push()`),
//! lazy-slices `query_positions` inside tap hooks so full-`T` intermediates are not pinned across
//! `256 MiB` eval flushes, enforces a `512 MiB` tap cap, pins `ExecMode::Exact` at all 5 forward
//! sites without mutating `model.exec_mode`, evaluates `logits` + all slot taps in ONE batched
//! `crate::eval(&roots)`, and runs per-slot worst-case (`max`) router drift guards.

#[path = "wsp_probe_reduce.rs"]
mod reduce;

pub use reduce::{check_inkling2_accum_router_drift, check_inkling2_router_drift_worst_slot};

use crate::moe::Experts;
use crate::nn::LlamaModel;
use crate::wsp::RouterDriftStats;
use crate::{Array, Error, Result};
use reduce::{reduce_accum_only, reduce_router_only, reduce_step};
use std::cell::{Cell, RefCell};

/// Maximum cumulative staged tap bytes per probe step (`512 MiB`, `docs/FP_CONTRACT_WSP.md` §2.1).
pub const MAX_PROBE_TAP_BYTES: usize = 512 * 1024 * 1024;

/// Maximum number of 48-slot router drift anchor snapshots retained simultaneously (`<= 1.2 MiB`).
pub const MAX_ROUTER_ANCHORS: usize = 8;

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

/// Per-query-position unbiased sparse router entries `(expert_id as u16, w_raw)` (`[Q][K]`).
pub type SlotRouterSeq = Vec<Vec<(u16, f32)>>;

/// Unbiased sparse router sequences across all virtual slots `0..N_slot`.
pub type AllSlotRouters = Vec<SlotRouterSeq>;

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
    pub router_sparse: SlotRouterSeq,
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProbeMode {
    Full,
    LayerFiltered {
        target_phys_layer: usize,
        include_moe: bool,
        capture_all_slot_routers: bool,
    },
    MoeCov {
        target_mask: Vec<bool>,
    },
    RouterOnly,
}

struct ActiveProbe {
    mode: ProbeMode,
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
        mode: ProbeMode::Full,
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

#[cfg(test)]
pub(crate) fn with_test_probe_slots<R>(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
    f: impl FnOnce() -> Result<R>,
) -> Result<(R, Vec<bool>)> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported("inkling2 wsp probe requires an Inkling 2 model".into()));
    };
    let n_slots = ink.config.cache_slots();
    let n_phys = ink.layers.len();
    let (num_experts, top_k) = model.moe_geometry();
    let select = QuerySelect::Contiguous { lo: 0, hi: query_positions.len().min(tokens.len()) };
    let guard = ProbeStepGuard::install(ActiveProbe {
        mode: ProbeMode::Full,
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
    let out = f()?;
    let st = guard.take_state()?;
    Ok((out, st.slots.into_iter().map(|s| s.seen).collect()))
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

    fn take_state(mut self) -> Result<ActiveProbe> {
        self.armed = false;
        PROBE_ACTIVE.with(|f| f.set(false));
        PROBE_STATE
            .with(|c| c.borrow_mut().take())
            .ok_or_else(|| Error::Internal("inkling2 wsp probe: active state disappeared".into()))
    }

    fn finish_step(self, logits: Array) -> Result<WspInklingStep> {
        let state = self.take_state()?;
        reduce_step(state, logits)
    }

    fn finish_accum_only(self) -> Result<(WspInklingAccum, Option<AllSlotRouters>)> {
        let state = self.take_state()?;
        reduce_accum_only(state)
    }

    fn finish_router_only(self) -> Result<AllSlotRouters> {
        let state = self.take_state()?;
        reduce_router_only(state)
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
    is_moe_act: bool,
    arr: &Array,
    store: impl FnOnce(&mut SlotTaps, Array),
) -> Result<()> {
    PROBE_STATE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(s) = borrow.as_mut() else { return Ok(()) };
        if want_target.is_some_and(|wt| s.target != wt) {
            return Ok(());
        }
        let Some((il, ip)) = s.current_slot else { return Ok(()) };
        match &s.mode {
            ProbeMode::Full => {}
            ProbeMode::RouterOnly => return Ok(()),
            ProbeMode::LayerFiltered { target_phys_layer, include_moe, .. } => {
                if ip != *target_phys_layer {
                    return Ok(());
                }
                if is_moe_act && !*include_moe {
                    return Ok(());
                }
            }
            ProbeMode::MoeCov { target_mask } => {
                if !is_moe_act || !target_mask.get(ip).copied().unwrap_or(false) {
                    return Ok(());
                }
            }
        }
        let sliced = lazy_slice_queries(arr, s.seq_len, &s.select)?;
        store(&mut s.slots[il], sliced);
        Ok(())
    })
}

pub(crate) fn tap_pre_o_proj(gated_attn: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Attention), false, gated_attn, |st, a| st.pre_o = Some(a))
}

pub(crate) fn tap_attn_contrast(ffn_inp: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Attention), false, ffn_inp, |st, a| st.contrast = Some(a))
}

pub(crate) fn tap_moe_contrast(ffn_out: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Moe), false, ffn_out, |st, a| st.contrast = Some(a))
}

pub(crate) fn tap_moe_act(act: &Array) -> Result<()> {
    tap_slot_for(Some(WspProbeTarget::Moe), true, act, |st, a| st.moe_act = Some(a))
}

pub(crate) fn tap_router(idx: &Array, w_raw: &Array, w_eff: &Array) -> Result<()> {
    PROBE_STATE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(s) = borrow.as_mut() else { return Ok(()) };
        let Some((il, ip)) = s.current_slot else { return Ok(()) };
        let (want_raw, want_eff) = match &s.mode {
            ProbeMode::Full => (true, s.target == WspProbeTarget::Moe),
            ProbeMode::RouterOnly => (true, false),
            ProbeMode::LayerFiltered {
                target_phys_layer,
                include_moe,
                capture_all_slot_routers,
            } => {
                if ip == *target_phys_layer {
                    (true, s.target == WspProbeTarget::Moe && *include_moe)
                } else if *capture_all_slot_routers {
                    (true, false)
                } else {
                    (false, false)
                }
            }
            ProbeMode::MoeCov { target_mask } => {
                let hit = target_mask.get(ip).copied().unwrap_or(false);
                (false, hit)
            }
        };
        if !want_raw && !want_eff {
            return Ok(());
        }
        let s_idx = lazy_slice_queries(idx, s.seq_len, &s.select)?;
        s.slots[il].router_idx = Some(s_idx);
        if want_raw {
            let s_raw = lazy_slice_queries(w_raw, s.seq_len, &s.select)?;
            s.slots[il].router_w_raw = Some(s_raw);
        }
        if want_eff {
            let s_eff = lazy_slice_queries(w_eff, s.seq_len, &s.select)?;
            s.slots[il].router_w_eff = Some(s_eff);
        }
        Ok(())
    })
}

fn build_query_select(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
) -> Result<QuerySelect> {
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
    let p_min = query_positions[0];
    let p_max = query_positions[query_positions.len() - 1];
    if p_max - p_min + 1 == query_positions.len() {
        Ok(QuerySelect::Contiguous { lo: p_min, hi: p_max + 1 })
    } else {
        let pos_u32: Vec<u32> = query_positions
            .iter()
            .map(|&p| {
                u32::try_from(p)
                    .map_err(|_| Error::InvalidArgument("query position exceeds u32".into()))
            })
            .collect::<Result<_>>()?;
        let indices = Array::from_indices(&pos_u32, &[pos_u32.len()], model.device)?;
        Ok(QuerySelect::Gather { indices })
    }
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
    let select = build_query_select(model, tokens, query_positions)?;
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

    let guard = ProbeStepGuard::install(ActiveProbe {
        mode: ProbeMode::Full,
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

    let hidden = super::forward_hidden(model, ink, tokens, 1, None)?;
    let logits = model.logits_from_hidden(&hidden)?;
    guard.finish_step(logits)
}

fn probe_inkling2_accum_only_inner(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
    target_phys_layer: usize,
    include_moe: bool,
    capture_all_slot_routers: bool,
) -> Result<(WspInklingAccum, Option<AllSlotRouters>)> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported(
            "inkling2 wsp probe requires an Inkling 2 model".into(),
        ));
    };
    let select = build_query_select(model, tokens, query_positions)?;
    let n_phys = ink.layers.len();
    if target_phys_layer >= n_phys {
        return Err(Error::InvalidArgument(format!(
            "inkling2 wsp probe: target_phys_layer {target_phys_layer} >= {n_phys}"
        )));
    }
    if target == WspProbeTarget::Moe && include_moe {
        let any_float = ink
            .layers
            .iter()
            .any(|l| matches!(&l.moe.down, Experts::Dense { w } if w.dtype().is_float()));
        if !any_float {
            return Err(Error::Unsupported(
                "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)".into(),
            ));
        }
        if !matches!(&ink.layers[target_phys_layer].moe.down, Experts::Dense { w } if w.dtype().is_float()) {
            return Err(Error::Unsupported(format!(
                "inkling2 wsp probe: --target moe requires dense float ffn_down_exps (layer {target_phys_layer} is quantized or offloaded)"
            )));
        }
    }

    let n_slots = ink.config.cache_slots();
    let (num_experts, top_k) = model.moe_geometry();

    let guard = ProbeStepGuard::install(ActiveProbe {
        mode: ProbeMode::LayerFiltered {
            target_phys_layer,
            include_moe,
            capture_all_slot_routers,
        },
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

    // Build lazy forward graph WITHOUT computing final `[T, V_unpad]` F32 logits; evaluating only
    // the tapped slots skips both `lm_head` and any layers after the last slot of `target_phys_layer`.
    let _hidden = super::forward_hidden(model, ink, tokens, 1, None)?;
    drop(_hidden);
    guard.finish_accum_only()
}

/// Logits-free, layer-filtered cacheless Exact Inkling 2 WSP probe (`docs/FP_CONTRACT_WSP.md` §9.4).
///
/// Skips `[T, V_unpad]` F32 logits and taps ONLY virtual slots where `phys_layer == target_phys_layer`
/// (and `moe_act` only when `include_moe == true && target == WspProbeTarget::Moe`).
/// Returned slot means are **0-ULP GPU == CPU** (`Exact`) and **0-ULP** identical to
/// [`probe_inkling2_step`] on the tapped physical layer.
pub fn probe_inkling2_accum_only(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
    target_phys_layer: usize,
    include_moe: bool,
) -> Result<WspInklingAccum> {
    probe_inkling2_accum_only_inner(
        model,
        tokens,
        query_positions,
        target,
        target_phys_layer,
        include_moe,
        false,
    )
    .map(|(accum, _)| accum)
}

/// Like [`probe_inkling2_accum_only`], also capturing unbiased 48-slot router `(idx, w_raw)`
/// across all virtual slots (`0..N_slot`) in the same logits-free forward pass for worst-slot
/// router drift anchors (`<= 196 KiB` taps, zero extra forwards).
pub fn probe_inkling2_accum_only_with_router(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
    target: WspProbeTarget,
    target_phys_layer: usize,
    include_moe: bool,
) -> Result<(WspInklingAccum, AllSlotRouters)> {
    let (accum, routers) = probe_inkling2_accum_only_inner(
        model,
        tokens,
        query_positions,
        target,
        target_phys_layer,
        include_moe,
        true,
    )?;
    let routers = routers.ok_or_else(|| {
        Error::Internal("inkling2 WSP probe: missing all-slot router capture".into())
    })?;
    Ok((accum, routers))
}

/// Logits-free Exact probe capturing ONLY unbiased 48-slot router `(idx as u16, w_raw)` across all
/// virtual slots (`0..N_slot`) for worst-slot router drift guards (**0-ULP** vs [`probe_inkling2_step`]).
pub fn probe_inkling2_router_only(
    model: &LlamaModel,
    tokens: &[u32],
    query_positions: &[usize],
) -> Result<AllSlotRouters> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported(
            "inkling2 wsp probe requires an Inkling 2 model".into(),
        ));
    };
    let select = build_query_select(model, tokens, query_positions)?;
    let n_slots = ink.config.cache_slots();
    let n_phys = ink.layers.len();
    let (num_experts, top_k) = model.moe_geometry();

    let guard = ProbeStepGuard::install(ActiveProbe {
        mode: ProbeMode::RouterOnly,
        target: WspProbeTarget::Attention,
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

    let _hidden = super::forward_hidden(model, ink, tokens, 1, None)?;
    drop(_hidden);
    guard.finish_router_only()
}

/// Evaluated raw pre-`down` MoE activations for one Inkling 2 virtual slot.
pub(crate) struct Inkling2MoeCovSlotTap {
    pub phys_layer: usize,
    pub idx: Array,
    pub w_eff: Array,
    pub act: Array,
}

/// Logits-free, layer-filtered cacheless Exact Inkling 2 probe returning evaluated raw
/// `(idx, w_eff, act)` tensors across all virtual slots whose physical layer is in
/// `target_phys_layers` (in ascending virtual-slot order `il in 0..N_slot`, enforcing the
/// `512 MiB` tap cap).
pub(crate) fn probe_inkling2_moe_cov_taps(
    model: &LlamaModel,
    tokens: &[u32],
    target_phys_layers: &[usize],
) -> Result<Vec<Inkling2MoeCovSlotTap>> {
    let Some(ink) = &model.inkling2 else {
        return Err(Error::Unsupported("inkling2 wsp probe requires an Inkling 2 model".into()));
    };
    if tokens.is_empty() {
        return Err(Error::InvalidArgument("inkling2 wsp probe requires non-empty tokens".into()));
    }
    let n_phys = ink.layers.len();
    let mut target_mask = vec![false; n_phys];
    for &l in target_phys_layers {
        if l >= n_phys {
            return Err(Error::InvalidArgument(format!("inkling2 wsp probe: target_phys_layer {l} >= {n_phys}")));
        }
        if !matches!(&ink.layers[l].moe.down, Experts::Dense { w } if w.dtype().is_float()) {
            return Err(Error::Unsupported(format!(
                "wsp build-cov: layer {l} Inkling 2 MoE down requires float Experts::Dense"
            )));
        }
        target_mask[l] = true;
    }
    let n_slots = ink.config.cache_slots();
    let (num_experts, top_k) = model.moe_geometry();
    let guard = ProbeStepGuard::install(ActiveProbe {
        mode: ProbeMode::MoeCov { target_mask: target_mask.clone() },
        target: WspProbeTarget::Moe,
        seq_len: tokens.len(),
        n_slots,
        n_phys,
        num_experts,
        top_k,
        query_positions: (0..tokens.len()).collect(),
        select: QuerySelect::Contiguous { lo: 0, hi: tokens.len() },
        current_slot: None,
        slots: (0..n_slots).map(|_| SlotTaps::default()).collect(),
    })?;
    let _hidden = super::forward_hidden(model, ink, tokens, 1, None)?;
    drop(_hidden);
    let state = guard.take_state()?;
    let mut total_bytes: usize = 0;
    let mut roots: Vec<&Array> = Vec::new();
    for st in &state.slots {
        for a in [&st.moe_act, &st.router_idx, &st.router_w_eff].into_iter().flatten() {
            let nb = a.size().checked_mul(a.dtype().size())
                .ok_or_else(|| Error::InvalidArgument("wsp_probe: tap byte count overflow".into()))?;
            total_bytes = total_bytes.checked_add(nb)
                .ok_or_else(|| Error::InvalidArgument("wsp_probe: tap byte count overflow".into()))?;
            if total_bytes > MAX_PROBE_TAP_BYTES {
                return Err(Error::InvalidArgument(format!("wsp_probe: tap {total_bytes} B > 512 MiB cap")));
            }
            roots.push(a);
        }
    }
    if !roots.is_empty() {
        crate::eval(&roots)?;
    }
    let mut out = Vec::new();
    for (il, mut st) in state.slots.into_iter().enumerate() {
        if !st.seen {
            return Err(Error::Internal(format!("inkling2 WSP probe: virtual slot {il} was not visited during forward")));
        }
        if target_mask[st.phys_layer] {
            let idx = st.router_idx.take().ok_or_else(|| Error::Internal(format!("inkling2 WSP probe: missing router idx at slot {il}")))?;
            let w_eff = st.router_w_eff.take().ok_or_else(|| Error::Internal(format!("inkling2 WSP probe: missing router w_eff at slot {il}")))?;
            let act = st.moe_act.take().ok_or_else(|| Error::Internal(format!("inkling2 WSP probe: missing moe_act at slot {il}")))?;
            out.push(Inkling2MoeCovSlotTap { phys_layer: st.phys_layer, idx, w_eff, act });
        }
    }
    Ok(out)
}
