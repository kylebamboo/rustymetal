//! Two-phase decode span resolution & LBA-sorted parallel miss loading (with coalesced 1-`pread`
//! split `gate_up`) for [`super::eval_node::MoeOffloadStore`] (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.2–§6.3).

#![deny(unsafe_code)]

use super::arena::{MetalComponentPlanes, SharedComponentPlanes};
use super::format_ops::is_coalesced_split_gate_up_resolved;
use super::layout::{ComponentPoolKey, ComponentSource, PhysicalMoeLayerDesc};
use super::loader::{DecodeLoadJob, PairedUpTarget, load_decode_jobs_parallel};
use super::MoeStoreError;
use crate::moe::Experts;
use crate::offload::{ExpertKey, MoeSlotDirectory, PendingSlotBatch};
use crate::{Array, Device, Result};
use std::collections::BTreeMap;
use std::ops::Range;

pub(super) struct PoolEntry {
    pub dir: MoeSlotDirectory,
    pub arena: MetalComponentPlanes,
}

/// Pre-staged decode span produced by pre-mixer `pread` overlap (zero duplicate `reserve_layer_batch`
/// or `pread`s when consumed by `dispatch_arch::run_nemochonk_moe_prepared`).
pub(crate) struct PreparedDecodeSpan {
    pub(super) views: Vec<Experts>,
    pub(super) slot_arrays: Vec<Array>,
    pub(super) orig_idx: Array,
    pub(super) span: Range<usize>,
}

pub(super) const fn virt_layer_id(phys_layer: u16, comp_idx: usize) -> Option<u16> {
    match phys_layer.checked_mul(4) { Some(base) => base.checked_add(comp_idx as u16), None => None }
}

pub(super) fn rollback_all(
    pools: &mut BTreeMap<ComponentPoolKey, PoolEntry>,
    reserved: Vec<(ComponentPoolKey, PendingSlotBatch)>,
) {
    for (key, pending) in reserved {
        if let Some(p) = pools.get_mut(&key) { p.dir.rollback_misses(pending); }
    }
}

pub(super) fn effective_layer_slot_cap(
    desc: &PhysicalMoeLayerDesc,
    pools: &BTreeMap<ComponentPoolKey, PoolEntry>,
) -> Result<usize> {
    let mut counts: BTreeMap<ComponentPoolKey, usize> = BTreeMap::new();
    for c in &desc.components { *counts.entry(c.spec.pool_key()).or_insert(0) += 1; }
    let mut cap = usize::MAX;
    for (k, mult) in counts {
        let p = pools.get(&k).ok_or(MoeStoreError::ComponentCountMismatch)?;
        cap = cap.min(p.dir.capacity() / mult.max(1));
    }
    Ok(cap)
}

fn build_decode_jobs(
    desc: &PhysicalMoeLayerDesc,
    raw_misses: Vec<(ComponentPoolKey, usize, u16, usize)>,
) -> core::result::Result<Vec<DecodeLoadJob>, MoeStoreError> {
    let is_coalesced = |exp: u16| -> bool {
        desc.components.len() >= 2
            && desc.components[0]
                .resolve_expert(exp)
                .zip(desc.components[1].resolve_expert(exp))
                .is_some_and(|(g, u)| is_coalesced_split_gate_up_resolved(&g, &u))
    };
    let mut up_by_exp: BTreeMap<u16, (ComponentPoolKey, usize)> = BTreeMap::new();
    for &(key, c_idx, exp, slot) in &raw_misses {
        if c_idx == 1 && is_coalesced(exp) {
            up_by_exp.insert(exp, (key, slot));
        }
    }
    let mut jobs = Vec::with_capacity(raw_misses.len());
    for &(key, c_idx, exp, slot) in &raw_misses {
        let coalesced = is_coalesced(exp);
        if coalesced && c_idx == 1 && raw_misses.iter().any(|&(_, ci, e, _)| ci == 0 && e == exp) {
            continue;
        }
        let src = &desc.components[c_idx];
        let resolved = src.resolve_expert(exp).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let paired_up = if coalesced && c_idx == 0 && let Some(&(u_key, u_slot)) = up_by_exp.get(&exp) {
            let u = &desc.components[1];
            Some(PairedUpTarget {
                pool_key: u_key, comp_idx: 1, slot: u_slot, src: u.clone(),
                qs_buf: vec![0_u8; u.spec.arena_qs_expert_bytes], meta_buf: vec![0_u8; u.spec.arena_meta_expert_bytes],
            })
        } else { None };
        jobs.push(DecodeLoadJob {
            pool_key: key, phys_layer: desc.phys_layer, expert: exp, comp_idx: c_idx, slot,
            src: src.clone(), source_id: resolved.source_id, file_offset: resolved.file_offset,
            qs_buf: vec![0_u8; resolved.spec.arena_qs_expert_bytes],
            meta_buf: vec![0_u8; resolved.spec.arena_meta_expert_bytes],
            paired_up,
        });
    }
    Ok(jobs)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_decode_span(
    device: Device,
    pools: &mut BTreeMap<ComponentPoolKey, PoolEntry>,
    lookahead: Option<&mut super::lookahead_runtime::LookaheadRuntime>,
    desc: &PhysicalMoeLayerDesc,
    idx_u32: &[u32],
    orig_idx: &Array,
    span: Range<usize>,
    top_k: usize,
) -> Result<PreparedDecodeSpan> {
    let mut by_pool: BTreeMap<ComponentPoolKey, Vec<(usize, &ComponentSource)>> = BTreeMap::new();
    for (c_idx, c) in desc.components.iter().enumerate() {
        by_pool.entry(c.spec.pool_key()).or_default().push((c_idx, c));
    }
    let mut reserved: Vec<(ComponentPoolKey, PendingSlotBatch)> = Vec::with_capacity(by_pool.len());
    let mut raw_misses: Vec<(ComponentPoolKey, usize, u16, usize)> = Vec::new();
    for (key, comps) in &by_pool {
        let entry = pools.get_mut(key).ok_or(MoeStoreError::ComponentCountMismatch)?;
        let mut req = Vec::with_capacity(idx_u32.len() * comps.len());
        for &(c_idx, _) in comps {
            let vl = virt_layer_id(desc.phys_layer, c_idx).ok_or(MoeStoreError::ArithmeticOverflow)?;
            for &e in idx_u32 {
                if (e as usize) < desc.num_experts { req.push(ExpertKey { layer: vl, expert: e as u16 }); }
            }
        }
        match entry.dir.reserve_layer_batch(&req) {
            Ok(pending) => {
                for &(ek, slot) in &pending.misses_to_load {
                    let c_idx = usize::from(ek.layer - desc.phys_layer * 4);
                    raw_misses.push((*key, c_idx, ek.expert, slot));
                }
                reserved.push((*key, pending));
            }
            Err(e) => { rollback_all(pools, reserved); return Err(e.into()); }
        }
    }
    let io_res = (|| -> core::result::Result<(), MoeStoreError> {
        for (key, _) in &reserved {
            if let Some(p) = pools.get_mut(key) { p.arena.check_exclusive()?; }
        }
        let fulfilled = if let Some(la) = lookahead {
            let mut exps: Vec<u16> = raw_misses.iter().map(|&(_, _, e, _)| e).collect();
            exps.sort_unstable();
            exps.dedup();
            la.fulfill_for_layer(desc.phys_layer, &exps)
        } else { BTreeMap::new() };
        let mut rem_misses = Vec::with_capacity(raw_misses.len());
        for (key, c_idx, exp, slot) in raw_misses {
            if let Some(st_c) = fulfilled.get(&exp).and_then(|s| s.components.get(c_idx)) {
                let entry = pools.get_mut(&key).ok_or(MoeStoreError::ComponentCountMismatch)?;
                entry.arena.write_slot(slot, &st_c.qs, &st_c.meta)?;
            } else { rem_misses.push((key, c_idx, exp, slot)); }
        }
        let mut jobs = build_decode_jobs(desc, rem_misses)?;
        load_decode_jobs_parallel(&mut jobs, 4)?;
        for t in &jobs {
            let entry = pools.get_mut(&t.pool_key).ok_or(MoeStoreError::ComponentCountMismatch)?;
            entry.arena.write_slot(t.slot, &t.qs_buf, &t.meta_buf)?;
            if let Some(u) = t.paired_up.as_ref() {
                let u_entry = pools.get_mut(&u.pool_key).ok_or(MoeStoreError::ComponentCountMismatch)?;
                u_entry.arena.write_slot(u.slot, &u.qs_buf, &u.meta_buf)?;
            }
        }
        Ok(())
    })();
    if let Err(e) = io_res { rollback_all(pools, reserved); return Err(e.into()); }
    for (key, pending) in reserved {
        if let Some(p) = pools.get_mut(&key) { p.dir.commit_loaded_slots(pending); }
    }
    let mut views = Vec::with_capacity(desc.components.len());
    let mut slot_arrays = Vec::with_capacity(desc.components.len());
    for (c_idx, c) in desc.components.iter().enumerate() {
        let entry = pools.get(&c.spec.pool_key()).ok_or(MoeStoreError::ComponentCountMismatch)?;
        let vl = virt_layer_id(desc.phys_layer, c_idx).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let mapped: Vec<u32> = idx_u32.iter().map(|&e| {
            if (e as usize) >= desc.num_experts { u32::MAX }
            else { entry.dir.slot_of(ExpertKey { layer: vl, expert: e as u16 }).map_or(u32::MAX, |s| s as u32) }
        }).collect();
        slot_arrays.push(Array::from_indices(&mapped, &[span.len(), top_k], device)?);
        views.push(entry.arena.as_experts_view(entry.arena.total_slots())?);
    }
    Ok(PreparedDecodeSpan { views, slot_arrays, orig_idx: orig_idx.clone(), span })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_decode_span<F>(
    device: Device,
    pools: &mut BTreeMap<ComponentPoolKey, PoolEntry>,
    lookahead: Option<&mut super::lookahead_runtime::LookaheadRuntime>,
    desc: &PhysicalMoeLayerDesc,
    idx_u32: &[u32],
    orig_idx: &Array,
    span: Range<usize>,
    top_k: usize,
    run_fn: &mut F,
) -> Result<Array>
where
    F: FnMut(&[Experts], &[Array], &Array, Range<usize>) -> Result<Array>,
{
    let prep = prepare_decode_span(device, pools, lookahead, desc, idx_u32, orig_idx, span, top_k)?;
    run_fn(&prep.views, &prep.slot_arrays, &prep.orig_idx, prep.span)
}

/// Resolve a GGUF tensor name (`blk.{i}.ffn_{gate,up,down,gate_up}_exps.weight`) to an offloaded handle.
pub(crate) fn handle_for_gguf_tensor(
    store: &std::sync::Arc<super::eval_node::MoeOffloadStore>, name: &str,
) -> Option<super::eval_node::OffloadedExpert> {
    let (layer_str, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    let phys_layer: u16 = layer_str.parse().ok()?;
    let role = match suffix {
        "ffn_gate_up_exps.weight" => super::layout::ComponentRole::GateUp,
        "ffn_gate_exps.weight" => super::layout::ComponentRole::Gate,
        "ffn_up_exps.weight" => super::layout::ComponentRole::Up,
        "ffn_down_exps.weight" => super::layout::ComponentRole::Down,
        _ => return None,
    };
    store.handle_for(phys_layer, role)
}

/// Resolve a fused `blk.{i}.ffn_gate_up_exps.weight` into `(gate, up)` offloaded handles.
pub(crate) fn split_gate_up_handles(
    store: &std::sync::Arc<super::eval_node::MoeOffloadStore>, name: &str,
) -> Option<(super::eval_node::OffloadedExpert, super::eval_node::OffloadedExpert)> {
    let (layer_str, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    if suffix != "ffn_gate_up_exps.weight" { return None; }
    let phys_layer: u16 = layer_str.parse().ok()?;
    if !store.is_layer_offloaded(phys_layer) { return None; }
    if let Some(gu) = store.handle_for(phys_layer, super::layout::ComponentRole::GateUp) {
        let half = gu.rows / 2;
        return Some((
            super::eval_node::OffloadedExpert { rows: half, ..gu.clone() },
            super::eval_node::OffloadedExpert { rows: half, ..gu },
        ));
    }
    Some((
        store.handle_for(phys_layer, super::layout::ComponentRole::Gate)?,
        store.handle_for(phys_layer, super::layout::ComponentRole::Up)?,
    ))
}
