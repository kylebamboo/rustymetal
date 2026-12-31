//! Live serving bridge wiring [`DecodeGraphExecutor`], [`DecodeArena`], `classify_decode_step`,
//! `LoraBankStep::with_control_array`, and per-tick `LoopGuard` capture eligibility into
//! contiguous (`batch_step.rs`, `radix.rs`) and paged (`paged/batch.rs`, `paged/step.rs`) decode.

use super::engine::SharedScheduler;
use super::lora_set::LoraBank;
use super::paged::PagedEngineState;
use super::radix::EngineSlot;
use crate::alloc::Storage;
use crate::eval::cuda_graph::{
    CaptureDecision, CaptureKey, DecodeEligibilityInput, DecodeGraphExecutor, KvMode,
    classify_decode_step,
};
use crate::eval::decode_arena::DecodeArenaConfig;
use crate::kvcache::KvCache;
use crate::nn::LlamaModel;
use crate::{Array, Device, Dtype, ExecMode, Result};
use reference::rope::Scaling;
use std::sync::Arc;

/// Determine whether `LoopGuard` should drain a `1..=8`-token forced close 1 token per `[B, 1]`
/// step on this tick, gating on BOTH real graph-capture availability AND per-tick eligibility
/// (`classify_decode_step`) rather than `kernels::CUDA_BACKEND` alone.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn loop_guard_capture_eligible(
    model: &LlamaModel,
    active_slots: usize,
    has_prefill: bool,
    has_speculative: bool,
    has_dora_or_ia3: bool,
    loop_guard_eager_latched: bool,
    loop_guard_close_len: usize,
) -> bool {
    if !super::loop_guard::graph_capture_decode_active() {
        return false;
    }
    if model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
        return false;
    }
    let input = DecodeEligibilityInput {
        active_slots,
        tokens_per_slot: vec![1; active_slots],
        has_prefill,
        has_speculative,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3,
        loop_guard_eager_latched,
        loop_guard_close_len,
        ..Default::default()
    };
    matches!(classify_decode_step(&input), Ok(CaptureDecision::Captured { .. }))
}

fn slot_has_non_additive_adapter(slot: &EngineSlot) -> bool {
    !slot.lora.is_additive_or_none() || slot.lora.key.lowrank().is_some()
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

/// Attempt live CUDA graph capture/replay for a contiguous decode chunk.
///
/// Returns `Ok(None)` immediately on non-CUDA hosts, missing Fast/SCB CUDA kernels, or any
/// `H5`–`H11` / dynamic NTK / long-close boundary so eager decode runs completely untouched.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn try_contiguous_graph_decode(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    slots: &mut [EngineSlot],
    plan_indices: &[usize],
    token_slices: &[&[u32]],
    any_spec: bool,
    all_rows_per_slot: &[bool],
    has_prefill: bool,
) -> Result<Option<Array>> {
    if !graph_exec.is_live_capture_available()
        || model.exec_mode != ExecMode::Fast
        || model.device != Device::Gpu
    {
        return Ok(None);
    }
    let active_slots = plan_indices.len();
    let tokens_per_slot: Vec<usize> = token_slices.iter().map(|s| s.len()).collect();
    let has_dora_or_ia3 = plan_indices.iter().any(|&i| slot_has_non_additive_adapter(&slots[i]));
    let loop_guard_eager_latched = plan_indices
        .iter()
        .any(|&i| slots[i].active.as_ref().is_some_and(|a| a.is_eager_close_latched()));
    let loop_guard_close_len = plan_indices
        .iter()
        .filter_map(|&i| slots[i].active.as_ref().map(|a| a.pending_forced_close_len()))
        .max()
        .unwrap_or(0);
    let input = DecodeEligibilityInput {
        active_slots,
        tokens_per_slot,
        has_prefill,
        has_speculative: any_spec,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3,
        needs_kv_growth: false,
        needs_dyadic_seal: false,
        needs_cow_prologue: false,
        kv_address_changed: false,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    let CaptureDecision::Captured { bucket } = graph_exec.plan_tick(&input)? else {
        return Ok(None);
    };
    let step_slots: Vec<&EngineSlot> = plan_indices.iter().map(|&i| &slots[i]).collect();
    let use_bank = sched.lora.can_pack_decode(model, &step_slots, token_slices)?;
    let (lora_scratch_bytes, lora_topology_hash) = if use_bank {
        sched.lora.bank_scratch_bytes_and_topology(model.device, bucket)?
    } else {
        (0, 0)
    };
    let scb = LoraBank::build_step_control_block(&step_slots, token_slices, None, 0)?;
    let mut kv_targets: Vec<Arc<Storage>> = Vec::new();
    for &i in plan_indices {
        if let Some(c) = slots[i].cache.as_contiguous() {
            for arr in c.arrays() {
                if let Some(st) = arr.storage() {
                    kv_targets.push(st);
                }
            }
        }
    }
    let key = CaptureKey {
        model_id: graph_exec.model_id(),
        bucket,
        loop_depth: 0,
        kv_mode: KvMode::Contiguous,
        bank_gen: graph_exec.bank_gen(),
        lora_topology_hash,
        kv_epoch: graph_exec.kv_epoch(),
        paged_cap: 0,
        dyadic_cap: 0,
    };
    let arena_cfg = model_arena_config(model, bucket, 1, 0, 1, lora_scratch_bytes);
    let adapters: Vec<_> = plan_indices.iter().map(|&i| slots[i].lora.clone()).collect();
    let outputs = graph_exec.execute_captured_roots(key, &scb, 0, arena_cfg, kv_targets, |arena| {
        let bank_guard = if use_bank {
            Some(sched.lora.packed_decode_guard_with_control(model, scb, arena.d_scb_array.clone())?)
        } else {
            None
        };
        let mut caches: Vec<&mut KvCache> = Vec::with_capacity(plan_indices.len());
        // Collect unique mutable cache references via index-ordered split.
        for &idx in plan_indices {
            let _ = slots[idx].cache.require_contiguous()?;
        }
        let mut raw_slots: Vec<Option<&mut EngineSlot>> = slots.iter_mut().map(Some).collect();
        for &idx in plan_indices {
            if let Some(slot) = raw_slots[idx].take() {
                caches.push(slot.cache.require_contiguous_mut()?);
            }
        }
        let logits = if bank_guard.is_some() {
            model.forward_batch_tokens_selected(token_slices, &mut caches, false, all_rows_per_slot)?
        } else {
            super::lora_set::forward_batch_by_adapter(
                model, &adapters, token_slices, &mut caches, false, all_rows_per_slot,
            )?
        };
        Ok(vec![logits])
    })?;
    let logits_storage = outputs
        .into_iter()
        .next()
        .ok_or_else(|| crate::Error::Internal("cuda_graph: captured decode produced no logits".into()))?;
    let logits = Array::from_storage(
        logits_storage,
        Dtype::F32,
        &[active_slots, model.config.vocab_size],
        0,
        model.device,
    )?;
    Ok(Some(logits))
}

/// Attempt live CUDA graph capture/replay for a paged decode group.
///
/// Returns `Ok(None)` immediately on non-CUDA hosts, missing Fast/SCB CUDA kernels, or any
/// `H5`–`H11` / CoW / dynamic NTK / long-close boundary so eager decode runs completely untouched.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn try_paged_graph_decode(
    model: &LlamaModel,
    sched: &SharedScheduler,
    graph_exec: &mut DecodeGraphExecutor,
    paged: &mut PagedEngineState,
    slots: &mut [EngineSlot],
    indices: &[usize],
    tok_slices: &[&[u32]],
    all_rows: &[bool],
    bypass_sparse: &[bool],
    spill_routes: Option<&[Vec<Option<crate::kvcache::pool::PagedSpillRouteLayer>>]>,
    group_uses_bank: bool,
    has_prefill: bool,
) -> Result<Option<Vec<Array>>> {
    if !graph_exec.is_live_capture_available()
        || model.exec_mode != ExecMode::Fast
        || model.device != Device::Gpu
    {
        return Ok(None);
    }
    let active_slots = indices.len();
    let tokens_per_slot: Vec<usize> = tok_slices.iter().map(|s| s.len()).collect();
    let has_dora_or_ia3 = indices.iter().any(|&i| slot_has_non_additive_adapter(&slots[i]));
    let needs_cow_prologue = indices.iter().any(|&i| {
        slots[i].cache.as_paged().is_some_and(|seq| {
            seq.blocks()
                .last()
                .is_some_and(|&blk| paged.pool.refcount(blk) > 1)
        })
    });
    let loop_guard_eager_latched = indices
        .iter()
        .any(|&i| slots[i].active.as_ref().is_some_and(|a| a.is_eager_close_latched()));
    let loop_guard_close_len = indices
        .iter()
        .filter_map(|&i| slots[i].active.as_ref().map(|a| a.pending_forced_close_len()))
        .max()
        .unwrap_or(0);
    let input = DecodeEligibilityInput {
        active_slots,
        tokens_per_slot,
        has_prefill,
        has_speculative: false,
        is_dynamic_ntk: matches!(model.config.rope_scaling, Scaling::Dynamic { .. }),
        has_dora_or_ia3,
        needs_kv_growth: false,
        needs_dyadic_seal: false,
        needs_cow_prologue,
        kv_address_changed: false,
        loop_guard_eager_latched,
        loop_guard_close_len,
    };
    let CaptureDecision::Captured { bucket } = graph_exec.plan_tick(&input)? else {
        return Ok(None);
    };
    let step_slots: Vec<&EngineSlot> = indices.iter().map(|&i| &slots[i]).collect();
    let (lora_scratch_bytes, lora_topology_hash) = if group_uses_bank {
        sched.lora.bank_scratch_bytes_and_topology(model.device, bucket)?
    } else {
        (0, 0)
    };
    let total_blocks = paged.pool.num_blocks();
    let block_size = paged.pool.block_size();
    let scb = LoraBank::build_step_control_block(&step_slots, tok_slices, Some(block_size), 0)?;
    let mut kv_targets: Vec<Arc<Storage>> = Vec::with_capacity(paged.pool.layers() * 2);
    for l in 0..paged.pool.layers() {
        if let Ok(k) = paged.pool.k_pool(l)
            && let Some(st) = k.storage()
        {
            kv_targets.push(st);
        }
        if let Ok(v) = paged.pool.v_pool(l)
            && let Some(st) = v.storage()
        {
            kv_targets.push(st);
        }
    }
    let key = CaptureKey {
        model_id: graph_exec.model_id(),
        bucket,
        loop_depth: 0,
        kv_mode: KvMode::Paged,
        bank_gen: graph_exec.bank_gen(),
        lora_topology_hash,
        kv_epoch: graph_exec.kv_epoch(),
        paged_cap: total_blocks,
        dyadic_cap: 0,
    };
    let max_blocks = indices
        .iter()
        .filter_map(|&i| slots[i].cache.as_paged().map(|s| s.blocks().len()))
        .max()
        .unwrap_or(1)
        .max(1);
    let arena_cfg = model_arena_config(model, bucket, max_blocks, total_blocks, 1, lora_scratch_bytes);
    let outputs = graph_exec.execute_captured_roots(key, &scb, 0, arena_cfg, kv_targets, |arena| {
        let bank_guard = if group_uses_bank {
            Some(sched.lora.packed_decode_guard_with_control(model, scb, arena.d_scb_array.clone())?)
        } else {
            None
        };
        let _legacy = bank_guard.is_none().then(|| slots[indices[0]].lora.override_guard());
        let mut raw_slots: Vec<Option<&mut EngineSlot>> = slots.iter_mut().map(Some).collect();
        let mut seqs = Vec::with_capacity(indices.len());
        for &idx in indices {
            if let Some(slot) = raw_slots[idx].take() {
                seqs.push(slot.cache.require_paged_mut()?);
            }
        }
        model.forward_batch_tokens_paged_with_opts(
            &mut paged.pool,
            &mut seqs,
            tok_slices,
            all_rows,
            Some(bypass_sparse),
            spill_routes,
        )
    })?;
    let mut per_slot = Vec::with_capacity(outputs.len());
    for st in outputs {
        per_slot.push(Array::from_storage(
            st,
            Dtype::F32,
            &[1, model.config.vocab_size],
            0,
            model.device,
        )?);
    }
    Ok(Some(per_slot))
}
