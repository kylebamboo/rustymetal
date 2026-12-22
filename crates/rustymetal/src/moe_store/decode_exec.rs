//! Two-phase decode span resolution & LBA miss loading for [`super::eval_node::MoeOffloadStore`]
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.2–§6.3).

#![deny(unsafe_code)]

use super::arena::{MetalComponentPlanes, SharedComponentPlanes};
use super::layout::{ComponentPoolKey, ComponentSource, PhysicalMoeLayerDesc};
use super::repack::load_expert_into_slices;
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

const fn virt_layer_id(phys_layer: u16, comp_idx: usize) -> Option<u16> {
    match phys_layer.checked_mul(4) {
        Some(base) => base.checked_add(comp_idx as u16),
        None => None,
    }
}

pub(super) fn rollback_all(
    pools: &mut BTreeMap<ComponentPoolKey, PoolEntry>,
    reserved: Vec<(ComponentPoolKey, PendingSlotBatch)>,
) {
    for (key, pending) in reserved {
        if let Some(p) = pools.get_mut(&key) {
            p.dir.rollback_misses(pending);
        }
    }
}

pub(super) fn effective_layer_slot_cap(
    desc: &PhysicalMoeLayerDesc,
    pools: &BTreeMap<ComponentPoolKey, PoolEntry>,
) -> Result<usize> {
    let mut counts: BTreeMap<ComponentPoolKey, usize> = BTreeMap::new();
    for c in &desc.components {
        *counts.entry(c.spec.pool_key()).or_insert(0) += 1;
    }
    let mut cap = usize::MAX;
    for (k, mult) in counts {
        let p = pools.get(&k).ok_or(MoeStoreError::ComponentCountMismatch)?;
        cap = cap.min(p.dir.capacity() / mult.max(1));
    }
    Ok(cap)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_decode_span<F>(
    device: Device,
    pools: &mut BTreeMap<ComponentPoolKey, PoolEntry>,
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
    let mut by_pool: BTreeMap<ComponentPoolKey, Vec<(usize, &ComponentSource)>> = BTreeMap::new();
    for (c_idx, c) in desc.components.iter().enumerate() {
        by_pool.entry(c.spec.pool_key()).or_default().push((c_idx, c));
    }
    let mut reserved: Vec<(ComponentPoolKey, PendingSlotBatch)> = Vec::with_capacity(by_pool.len());
    let mut load_jobs: Vec<(ComponentPoolKey, usize, &ComponentSource, u16, usize)> = Vec::new();
    for (key, comps) in &by_pool {
        let entry = pools.get_mut(key).ok_or(MoeStoreError::ComponentCountMismatch)?;
        let mut req = Vec::with_capacity(idx_u32.len() * comps.len());
        for &(c_idx, _) in comps {
            let vl = virt_layer_id(desc.phys_layer, c_idx).ok_or(MoeStoreError::ArithmeticOverflow)?;
            for &e in idx_u32 {
                if (e as usize) < desc.num_experts {
                    req.push(ExpertKey { layer: vl, expert: e as u16 });
                }
            }
        }
        match entry.dir.reserve_layer_batch(&req) {
            Ok(pending) => {
                for &(ek, slot) in &pending.misses_to_load {
                    let c_idx = usize::from(ek.layer - desc.phys_layer * 4);
                    load_jobs.push((*key, c_idx, &desc.components[c_idx], ek.expert, slot));
                }
                reserved.push((*key, pending));
            }
            Err(e) => {
                rollback_all(pools, reserved);
                return Err(e.into());
            }
        }
    }
    let io_res = (|| -> core::result::Result<(), MoeStoreError> {
        for (key, _) in &reserved {
            if let Some(p) = pools.get_mut(key) {
                p.arena.check_exclusive()?;
            }
        }
        load_jobs.sort_by(|a, b| {
            a.2.source_id
                .cmp(&b.2.source_id)
                .then_with(|| a.2.expert_file_offset(a.3).cmp(&b.2.expert_file_offset(b.3)))
        });
        let (mut raw, mut qs, mut meta) = (Vec::new(), Vec::new(), Vec::new());
        for (key, c_idx, src, exp, slot) in load_jobs {
            qs.resize(src.spec.arena_qs_expert_bytes, 0);
            meta.resize(src.spec.arena_meta_expert_bytes, 0);
            load_expert_into_slices(desc.phys_layer, exp, c_idx, src, &mut raw, &mut qs, &mut meta)?;
            let entry = pools.get_mut(&key).ok_or(MoeStoreError::ComponentCountMismatch)?;
            entry.arena.write_slot(slot, &qs, &meta)?;
        }
        Ok(())
    })();
    if let Err(e) = io_res {
        rollback_all(pools, reserved);
        return Err(e.into());
    }
    for (key, pending) in reserved {
        if let Some(p) = pools.get_mut(&key) {
            p.dir.commit_loaded_slots(pending);
        }
    }
    let mut views = Vec::with_capacity(desc.components.len());
    let mut slot_arrays = Vec::with_capacity(desc.components.len());
    for (c_idx, c) in desc.components.iter().enumerate() {
        let entry = pools.get(&c.spec.pool_key()).ok_or(MoeStoreError::ComponentCountMismatch)?;
        let vl = virt_layer_id(desc.phys_layer, c_idx).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let mapped: Vec<u32> = idx_u32
            .iter()
            .map(|&e| {
                if (e as usize) >= desc.num_experts {
                    u32::MAX
                } else {
                    entry.dir.slot_of(ExpertKey { layer: vl, expert: e as u16 }).map_or(u32::MAX, |s| s as u32)
                }
            })
            .collect();
        slot_arrays.push(Array::from_indices(&mapped, &[span.len(), top_k], device)?);
        views.push(entry.arena.as_experts_view(entry.arena.total_slots())?);
    }
    run_fn(&views, &slot_arrays, orig_idx, span)
}

/// Resolve a GGUF tensor name (`blk.{i}.ffn_{gate,up,down,gate_up}_exps.weight`) to an offloaded handle.
pub(crate) fn handle_for_gguf_tensor(
    store: &std::sync::Arc<super::eval_node::MoeOffloadStore>,
    name: &str,
) -> Option<super::eval_node::OffloadedExpert> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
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
    store: &std::sync::Arc<super::eval_node::MoeOffloadStore>,
    name: &str,
) -> Option<(super::eval_node::OffloadedExpert, super::eval_node::OffloadedExpert)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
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
