//! Live serving bridge wiring [`DecodeGraphExecutor`], live `H5`–`H11` boundary derivation,
//! `CaptureKey` / `StepControlBlock` construction, `bank_gen` / `kv_epoch` invalidation, and
//! per-tick `LoopGuard` capture eligibility into contiguous (`batch_step.rs`, `radix.rs`) and
//! paged (`paged/batch.rs`, `paged/step.rs`) decode.
//!
//! **Static SCB seam (`cuda-s5a` handoff):** Eager host-slice forwards (`forward_batch_tokens_*`)
//! are NEVER passed into `execute_captured_roots`. After running live eligibility, `sync_bank_gen`,
//! KV fingerprint/epoch tracking, `CaptureKey`, and `StepControlBlock` validation, this bridge
//! returns `Ok(None)` (eager fallback) in production or fails closed with
//! [`ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE`] when forced capture is requested.

use super::engine::SharedScheduler;
use super::lora_set::LoraBank;
use super::paged::PagedEngineState;
use super::radix::{ActiveJob, EngineSlot};
use crate::alloc::Storage;
use crate::eval::cuda_graph::{
    CaptureDecision, CaptureKey, DecodeEligibilityInput, DecodeGraphExecutor,
    ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE, KvMode, classify_decode_step,
};
use crate::eval::decode_arena::DecodeArenaConfig;
use crate::eval::step_control::MAX_GRAPH_SLOTS;
use crate::kvcache::{KvCache, KvPlane, KvQuant, PagedKvPool, PagedSeq};
use crate::nn::LlamaModel;
use crate::{Array, Device, Error, ExecMode, Result};
use reference::rope::Scaling;
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
use std::sync::Arc;

/// True iff appending `t` tokens to contiguous `cache` triggers `H5` capacity allocation/growth.
pub(crate) fn contiguous_kv_needs_growth(cache: &KvCache, t: usize) -> bool {
    let cap = cache.capacity();
    if cap == 0 {
        return true;
    }
    if cache.config().window.is_some() || cache.config().quant.is_some_and(KvQuant::is_sealed) {
        return false;
    }
    cache.len().saturating_add(t) > cap
}

/// True iff appending `t` tokens to contiguous `cache` crosses a 64-token sealed/dyadic boundary (`H8`).
pub(crate) fn contiguous_kv_needs_dyadic_seal(cache: &KvCache, t: usize) -> bool {
    if !cache.config().quant.is_some_and(KvQuant::is_sealed) {
        return false;
    }
    let offset = cache.len();
    for l in 0..cache.num_layers() {
        if let Some((KvPlane::Sealed(p), _)) = cache.layer_ref(l) {
            return offset >= SINK_ROWS
                && offset.saturating_sub(SINK_ROWS + p.sealed_len).saturating_add(t) >= SEAL_ROWS;
        }
    }
    let before = offset.saturating_sub(SINK_ROWS) / SEAL_ROWS;
    let after = offset.saturating_add(t).saturating_sub(SINK_ROWS) / SEAL_ROWS;
    after > before
}

/// True iff appending `t` tokens to paged `seq` allocates a new tail block (`H5`).
pub(crate) fn paged_kv_needs_growth(pool: &PagedKvPool, seq: &PagedSeq, t: usize) -> bool {
    let end = seq.len().saturating_add(t);
    pool.blocks_for_tokens(end) > seq.blocks().len()
}

/// True iff appending `t` tokens to paged `seq` crosses a 64-token sealed/dyadic seal boundary (`H8`).
pub(crate) fn paged_kv_needs_dyadic_seal(pool: &PagedKvPool, seq: &PagedSeq, t: usize) -> bool {
    if pool.sealed_page_flags().is_none() {
        return false;
    }
    let before = seq.len().saturating_sub(SINK_ROWS) / SEAL_ROWS;
    let after = seq.len().saturating_add(t).saturating_sub(SINK_ROWS) / SEAL_ROWS;
    after > before
}

/// True iff appending `t` tokens to paged `seq` hits a CoW-shared block (`refcount > 1`, `H10`).
pub(crate) fn paged_kv_needs_cow_prologue(pool: &PagedKvPool, seq: &PagedSeq, t: usize) -> bool {
    if seq.blocks().is_empty() {
        return false;
    }
    let bs = pool.block_size().max(1);
    let first_blk = seq.len() / bs;
    let need_blocks = seq.len().saturating_add(t).div_ceil(bs);
    let in_write_range = seq
        .blocks()
        .iter()
        .enumerate()
        .take(need_blocks)
        .skip(first_blk)
        .any(|(_, &blk)| pool.refcount(blk) > 1);
    in_write_range || seq.blocks().last().is_some_and(|&blk| pool.refcount(blk) > 1)
}

fn slot_has_non_additive_adapter(slot: &EngineSlot) -> bool {
    !slot.lora.is_additive_or_none() || slot.lora.key.lowrank().is_some()
}

fn active_job_for<'a>(slot: &'a EngineSlot, detached: Option<&'a ActiveJob>) -> Option<&'a ActiveJob> {
    detached.or(slot.active.as_ref())
}

/// Shared per-slot contiguous `LoopGuard` capture eligibility check (used by both `B > 1`
/// `batch_step.rs` and `B = 1` `radix.rs` so `LoopGuard` never selects capture close policy on an
/// eager `H5`/`H8`/`H11`/legacy-adapter tick).
pub(in crate::serve) fn contiguous_loop_guard_capture_eligible(
    model: &LlamaModel,
    slot: &EngineSlot,
    act: &ActiveJob,
    allow_spec: bool,
    allow_packed_bank: bool,
) -> bool {
    contiguous_loop_guard_capture_eligible_with(
        model,
        slot,
        act.is_eager_close_latched(),
        act.pending_forced_close_len(),
        allow_spec,
        allow_packed_bank,
        super::loop_guard::graph_capture_decode_active(),
    )
}

pub(crate) fn contiguous_loop_guard_capture_eligible_with(
    model: &LlamaModel,
    slot: &EngineSlot,
    loop_guard_eager_latched: bool,
    loop_guard_close_len: usize,
    allow_spec: bool,
    allow_packed_bank: bool,
    capture_active: bool,
) -> bool {
    if !capture_active || model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
        return false;
    }
    if slot_has_non_additive_adapter(slot) || (!allow_packed_bank && slot.lora.adapter.is_some()) {
        return false;
    }
    let Some(cache) = slot.cache.as_contiguous() else {
        return false;
    };
    let input = DecodeEligibilityInput {
        active_slots: 1,
        tokens_per_slot: vec![1],
        has_prefill: false,
        has_speculative: allow_spec,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3: false,
        needs_kv_growth: contiguous_kv_needs_growth(cache, 1),
        needs_dyadic_seal: contiguous_kv_needs_dyadic_seal(cache, 1),
        needs_cow_prologue: false,
        kv_address_changed: false,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    matches!(classify_decode_step(&input), Ok(CaptureDecision::Captured { .. }))
}

/// Shared per-slot paged `LoopGuard` capture eligibility check (used by both `B > 1`
/// `paged/batch.rs` and `B = 1` `paged/step.rs` with live `H5`/`H8`/`H10`/legacy-adapter checks).
pub(in crate::serve) fn paged_loop_guard_capture_eligible(
    model: &LlamaModel,
    paged: &PagedEngineState,
    slot: &EngineSlot,
    act: &ActiveJob,
    allow_packed_bank: bool,
) -> bool {
    paged_loop_guard_capture_eligible_with(
        model,
        &paged.pool,
        slot,
        act.is_eager_close_latched(),
        act.pending_forced_close_len(),
        allow_packed_bank,
        super::loop_guard::graph_capture_decode_active(),
    )
}

pub(crate) fn paged_loop_guard_capture_eligible_with(
    model: &LlamaModel,
    pool: &PagedKvPool,
    slot: &EngineSlot,
    loop_guard_eager_latched: bool,
    loop_guard_close_len: usize,
    allow_packed_bank: bool,
    capture_active: bool,
) -> bool {
    if !capture_active || model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
        return false;
    }
    if slot_has_non_additive_adapter(slot) || (!allow_packed_bank && slot.lora.adapter.is_some()) {
        return false;
    }
    let Some(seq) = slot.cache.as_paged() else {
        return false;
    };
    let input = DecodeEligibilityInput {
        active_slots: 1,
        tokens_per_slot: vec![1],
        has_prefill: false,
        has_speculative: false,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3: false,
        needs_kv_growth: paged_kv_needs_growth(pool, seq, 1),
        needs_dyadic_seal: paged_kv_needs_dyadic_seal(pool, seq, 1),
        needs_cow_prologue: paged_kv_needs_cow_prologue(pool, seq, 1),
        kv_address_changed: false,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    matches!(classify_decode_step(&input), Ok(CaptureDecision::Captured { .. }))
}

fn model_arena_config(
    model: &LlamaModel,
    bucket: usize,
    max_blocks_per_slot: usize,
    total_kv_blocks: usize,
    dyadic_cap: usize,
    lora_scratch_bytes: usize,
) -> DecodeArenaConfig {
    DecodeArenaConfig {
        bucket,
        hidden_size: model.config.hidden_size.max(1),
        vocab_size: model.config.vocab_size.max(1),
        num_layers: model.config.num_layers.max(1),
        num_kv_heads: model.config.num_kv_heads.max(1),
        head_dim: model.config.head_dim.max(1),
        max_blocks_per_slot: max_blocks_per_slot.max(1),
        total_kv_blocks,
        split_k_max: 4,
        dyadic_cap: dyadic_cap.max(1),
        lora_scratch_bytes,
    }
}

/// Outcome of live decode step planning before dispatching to the static SCB encoder (`cuda-s5a`).
#[derive(Debug)]
pub(crate) enum LiveGraphPlanOutcome {
    /// Step must take the eager host-slice path (boundary, legacy adapter, non-pow2 packed LoRA,
    /// mixed `loop_depth`, or unavailable CUDA Fast/SCB kernels).
    Eager(#[cfg_attr(not(test), allow(dead_code))] CaptureDecision),
    /// Step is fully eligible and validated with live [`CaptureKey`] and [`DecodeArenaConfig`];
    /// awaits landed `cuda-s5a` static SCB decode encoder.
    StaticEncoderReady {
        #[cfg_attr(not(test), allow(dead_code))]
        key: CaptureKey,
        #[cfg_attr(not(test), allow(dead_code))]
        arena_cfg: DecodeArenaConfig,
    },
}

/// Pure live contiguous planner: syncs `bank_gen`, derives every `DecodeEligibilityInput` field
/// from live slot/cache state, observes live KV storage address fingerprints, checks legacy
/// adapter / non-power-of-two packed-LoRA bypasses, and validates `StepControlBlock` + `CaptureKey`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_contiguous_graph_step(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    slots: &[EngineSlot],
    plan_indices: &[usize],
    token_slices: &[&[u32]],
    any_spec: bool,
    has_prefill: bool,
    detached_single_act: Option<&ActiveJob>,
    require_live_kernels: bool,
) -> Result<LiveGraphPlanOutcome> {
    graph_exec.sync_bank_gen(sched.lora.bank_generation());
    if model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::CaptureDisabled,
            bump_kv_epoch: false,
        }));
    }
    let active_slots = plan_indices.len();
    if active_slots > MAX_GRAPH_SLOTS {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let tokens_per_slot: Vec<usize> = token_slices.iter().map(|s| s.len()).collect();
    let mut kv_targets: Vec<Arc<Storage>> = Vec::new();
    let mut needs_kv_growth = false;
    let mut needs_dyadic_seal = false;
    let mut any_sealed = false;
    let mut any_window = false;
    let mut dyadic_cap = 0usize;
    let mut uniform_loop_depth: Option<u32> = None;
    let mut mixed_loop_depth = false;

    for (&i, &t) in plan_indices.iter().zip(&tokens_per_slot) {
        let act = active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten());
        let depth = act.and_then(|a| a.job.cache.loop_depth).unwrap_or(0) as u32;
        match uniform_loop_depth {
            None => uniform_loop_depth = Some(depth),
            Some(prev) if prev != depth => mixed_loop_depth = true,
            _ => {}
        }
        if let Some(c) = slots[i].cache.as_contiguous() {
            needs_kv_growth |= contiguous_kv_needs_growth(c, t);
            needs_dyadic_seal |= contiguous_kv_needs_dyadic_seal(c, t);
            any_sealed |= c.config().quant.is_some_and(KvQuant::is_sealed);
            any_window |= c.config().window.is_some();
            dyadic_cap = dyadic_cap.max(c.config().dyadic_sparse.map_or(0, |s| s.top_k));
            for arr in c.arrays() {
                if let Some(st) = arr.storage() {
                    kv_targets.push(st);
                }
            }
        } else {
            needs_kv_growth = true;
        }
    }
    let live_fp = DecodeGraphExecutor::kv_storages_fingerprint(&kv_targets);
    let kv_address_changed = graph_exec.observe_kv_fingerprint(live_fp);
    let has_dora_or_ia3 = plan_indices.iter().any(|&i| slot_has_non_additive_adapter(&slots[i]));
    let loop_guard_eager_latched = plan_indices.iter().any(|&i| {
        active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten())
            .is_some_and(ActiveJob::is_eager_close_latched)
    });
    let loop_guard_close_len = plan_indices
        .iter()
        .filter_map(|&i| {
            active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten())
                .map(ActiveJob::pending_forced_close_len)
        })
        .max()
        .unwrap_or(0);
    let input = DecodeEligibilityInput {
        active_slots,
        tokens_per_slot,
        has_prefill,
        has_speculative: any_spec,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3,
        needs_kv_growth,
        needs_dyadic_seal,
        needs_cow_prologue: false,
        kv_address_changed,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    let decision = if require_live_kernels {
        graph_exec.plan_tick(&input)?
    } else {
        let d = classify_decode_step(&input)?;
        if input.kv_address_changed
            || matches!(d, CaptureDecision::Uncaptured { bump_kv_epoch: true, .. })
        {
            let _ = graph_exec.plan_tick(&DecodeEligibilityInput {
                needs_kv_growth: true,
                kv_address_changed: true,
                ..input.clone()
            });
        }
        d
    };
    let CaptureDecision::Captured { bucket } = decision else {
        return Ok(LiveGraphPlanOutcome::Eager(decision));
    };
    if mixed_loop_depth {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let step_slots: Vec<&EngineSlot> = plan_indices.iter().map(|&i| &slots[i]).collect();
    let use_bank = active_slots >= 2 && sched.lora.can_pack_decode(model, &step_slots, token_slices)?;
    // Bypass non-bank legacy adapters (prevents adapter collision under one CaptureKey) and
    // non-power-of-two packed-LoRA batches (`LoraBankStep::with_control_array` expects `bucket` rows).
    let has_legacy_adapter = !use_bank && step_slots.iter().any(|s| s.lora.adapter.is_some());
    if has_legacy_adapter || (use_bank && active_slots != bucket) {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let (lora_scratch_bytes, lora_topology_hash) = if use_bank {
        let res = sched.lora.bank_scratch_bytes_and_topology(model.device, bucket)?;
        graph_exec.sync_bank_gen(sched.lora.bank_generation());
        res
    } else {
        (0, 0)
    };
    let _scb = LoraBank::build_step_control_block(&step_slots, token_slices, None, 0)?;
    let kv_mode = if any_sealed {
        KvMode::DyadicTq4
    } else if any_window {
        KvMode::Swa
    } else {
        KvMode::Contiguous
    };
    let key = CaptureKey {
        model_id: graph_exec.model_id(),
        bucket,
        loop_depth: uniform_loop_depth.unwrap_or(0),
        kv_mode,
        bank_gen: graph_exec.bank_gen(),
        lora_topology_hash,
        kv_epoch: graph_exec.kv_epoch(),
        paged_cap: 0,
        dyadic_cap,
    };
    let arena_cfg = model_arena_config(model, bucket, 1, 0, dyadic_cap, lora_scratch_bytes);
    arena_cfg.validate()?;
    Ok(LiveGraphPlanOutcome::StaticEncoderReady { key, arena_cfg })
}

/// Live contiguous decode graph seam (returns `Ok(None)` immediately on macOS / non-forced paths
/// with zero hot-path overhead; fails closed with [`ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE`] on
/// forced capture until `cuda-s5a` lands its static SCB decode encoder).
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn try_contiguous_graph_decode(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    slots: &[EngineSlot],
    plan_indices: &[usize],
    token_slices: &[&[u32]],
    any_spec: bool,
    has_prefill: bool,
    detached_single_act: Option<&ActiveJob>,
) -> Result<Option<Array>> {
    if !graph_exec.is_live_capture_available() && !graph_exec.is_forced_capture() {
        return Ok(None);
    }
    match plan_contiguous_graph_step(
        model,
        sched,
        graph_exec,
        slots,
        plan_indices,
        token_slices,
        any_spec,
        has_prefill,
        detached_single_act,
        true,
    )? {
        LiveGraphPlanOutcome::Eager(_) => Ok(None),
        LiveGraphPlanOutcome::StaticEncoderReady { .. } => {
            if graph_exec.is_forced_capture() {
                Err(Error::Unsupported(ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE.into()))
            } else {
                Ok(None)
            }
        }
    }
}

/// Pure live paged planner: syncs `bank_gen`, derives live `H5` tail-block growth, `H8` 64-token
/// dyadic seal, `H10` CoW refcount, and KV pool storage address fingerprints, checks legacy
/// adapter / non-power-of-two packed-LoRA bypasses, and validates `StepControlBlock` + `CaptureKey`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_paged_graph_step(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    pool: &PagedKvPool,
    slots: &[EngineSlot],
    indices: &[usize],
    tok_slices: &[&[u32]],
    group_uses_bank: bool,
    has_prefill: bool,
    dyadic_top_k: usize,
    detached_single_act: Option<&ActiveJob>,
    require_live_kernels: bool,
) -> Result<LiveGraphPlanOutcome> {
    graph_exec.sync_bank_gen(sched.lora.bank_generation());
    if model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::CaptureDisabled,
            bump_kv_epoch: false,
        }));
    }
    let active_slots = indices.len();
    if active_slots > MAX_GRAPH_SLOTS {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let tokens_per_slot: Vec<usize> = tok_slices.iter().map(|s| s.len()).collect();
    let mut needs_kv_growth = false;
    let mut needs_dyadic_seal = false;
    let mut needs_cow_prologue = false;
    let mut uniform_loop_depth: Option<u32> = None;
    let mut mixed_loop_depth = false;
    for (&i, &t) in indices.iter().zip(&tokens_per_slot) {
        let act = active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten());
        let depth = act.and_then(|a| a.job.cache.loop_depth).unwrap_or(0) as u32;
        match uniform_loop_depth {
            None => uniform_loop_depth = Some(depth),
            Some(prev) if prev != depth => mixed_loop_depth = true,
            _ => {}
        }
        if let Some(seq) = slots[i].cache.as_paged() {
            needs_kv_growth |= paged_kv_needs_growth(pool, seq, t);
            needs_dyadic_seal |= paged_kv_needs_dyadic_seal(pool, seq, t);
            needs_cow_prologue |= paged_kv_needs_cow_prologue(pool, seq, t);
        } else {
            needs_kv_growth = true;
        }
    }
    let kv_targets = pool.storage_handles();
    let live_fp = DecodeGraphExecutor::kv_storages_fingerprint(&kv_targets);
    let kv_address_changed = graph_exec.observe_kv_fingerprint(live_fp);
    let has_dora_or_ia3 = indices.iter().any(|&i| slot_has_non_additive_adapter(&slots[i]));
    let loop_guard_eager_latched = indices.iter().any(|&i| {
        active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten())
            .is_some_and(ActiveJob::is_eager_close_latched)
    });
    let loop_guard_close_len = indices
        .iter()
        .filter_map(|&i| {
            active_job_for(&slots[i], (active_slots == 1).then_some(detached_single_act).flatten())
                .map(ActiveJob::pending_forced_close_len)
        })
        .max()
        .unwrap_or(0);
    let input = DecodeEligibilityInput {
        active_slots,
        tokens_per_slot,
        has_prefill,
        has_speculative: false,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3,
        needs_kv_growth,
        needs_dyadic_seal,
        needs_cow_prologue,
        kv_address_changed,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    let decision = if require_live_kernels {
        graph_exec.plan_tick(&input)?
    } else {
        let d = classify_decode_step(&input)?;
        if input.kv_address_changed
            || matches!(d, CaptureDecision::Uncaptured { bump_kv_epoch: true, .. })
        {
            let _ = graph_exec.plan_tick(&DecodeEligibilityInput {
                needs_kv_growth: true,
                kv_address_changed: true,
                ..input.clone()
            });
        }
        d
    };
    let CaptureDecision::Captured { bucket } = decision else {
        return Ok(LiveGraphPlanOutcome::Eager(decision));
    };
    if mixed_loop_depth {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let step_slots: Vec<&EngineSlot> = indices.iter().map(|&i| &slots[i]).collect();
    let has_legacy_adapter = !group_uses_bank && step_slots.iter().any(|s| s.lora.adapter.is_some());
    if has_legacy_adapter || (group_uses_bank && active_slots != bucket) {
        return Ok(LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: crate::eval::cuda_graph::GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        }));
    }
    let (lora_scratch_bytes, lora_topology_hash) = if group_uses_bank {
        let res = sched.lora.bank_scratch_bytes_and_topology(model.device, bucket)?;
        graph_exec.sync_bank_gen(sched.lora.bank_generation());
        res
    } else {
        (0, 0)
    };
    let total_blocks = pool.num_blocks();
    let block_size = pool.block_size();
    let _scb = LoraBank::build_step_control_block(&step_slots, tok_slices, Some(block_size), 0)?;
    let kv_mode = if pool.sealed_page_flags().is_some() { KvMode::DyadicTq4 } else { KvMode::Paged };
    let key = CaptureKey {
        model_id: graph_exec.model_id(),
        bucket,
        loop_depth: uniform_loop_depth.unwrap_or(0),
        kv_mode,
        bank_gen: graph_exec.bank_gen(),
        lora_topology_hash,
        kv_epoch: graph_exec.kv_epoch(),
        paged_cap: total_blocks,
        dyadic_cap: dyadic_top_k,
    };
    let max_blocks = indices
        .iter()
        .filter_map(|&i| slots[i].cache.as_paged().map(|s| s.blocks().len()))
        .max()
        .unwrap_or(1)
        .max(1);
    let arena_cfg =
        model_arena_config(model, bucket, max_blocks, total_blocks, dyadic_top_k, lora_scratch_bytes);
    arena_cfg.validate()?;
    Ok(LiveGraphPlanOutcome::StaticEncoderReady { key, arena_cfg })
}

/// Live paged decode graph seam (zero overhead on macOS / non-forced paths; fails closed with
/// [`ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE`] on forced capture until `cuda-s5a` lands).
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn try_paged_graph_decode(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    paged: &PagedEngineState,
    slots: &[EngineSlot],
    indices: &[usize],
    tok_slices: &[&[u32]],
    group_uses_bank: bool,
    has_prefill: bool,
    dyadic_top_k: usize,
    detached_single_act: Option<&ActiveJob>,
) -> Result<Option<Vec<Array>>> {
    if !graph_exec.is_live_capture_available() && !graph_exec.is_forced_capture() {
        return Ok(None);
    }
    match plan_paged_graph_step(
        model,
        sched,
        graph_exec,
        &paged.pool,
        slots,
        indices,
        tok_slices,
        group_uses_bank,
        has_prefill,
        dyadic_top_k,
        detached_single_act,
        true,
    )? {
        LiveGraphPlanOutcome::Eager(_) => Ok(None),
        LiveGraphPlanOutcome::StaticEncoderReady { .. } => {
            if graph_exec.is_forced_capture() {
                Err(Error::Unsupported(ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE.into()))
            } else {
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests;
