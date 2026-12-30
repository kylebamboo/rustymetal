//! Per-component sub-pool budgeting, `--pin-moe-layers` validation, `pool_slots` hardware
//! clamping, and global prefill staging mode selection (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

use super::layout::{
    ComponentPoolKey, ComponentSpec, MAX_MOE_BUCKET_SLOTS, MoeLayerMetaDesc, MoeTopologyKind,
    PhysicalMoeLayerDesc,
};
use super::MoeStoreError;
use crate::offload::APPLE_VM_PAGE_BYTES;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolHardwareCaps { pub max_buffer_length: usize, pub max_elements: usize, pub max_experts: usize }

impl Default for PoolHardwareCaps {
    fn default() -> Self {
        Self { max_buffer_length: usize::MAX / 2, max_elements: crate::layout::MAX_ELEMENTS, max_experts: crate::moe::MAX_EXPERTS }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentPoolAllocation { pub key: ComponentPoolKey, pub pool_slots: usize, pub slot_bytes: u64, pub max_top_k: usize }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillStagingMode { OptATwoGpuBanks { bank_bytes: u64 }, OptBOneBankHostBounce { bank_bytes: u64 } }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedMoePlan {
    pub resident_layers: BTreeSet<u16>,
    pub resident_bytes: u64,
    pub offloaded_layers: Vec<u16>,
    pub component_pools: BTreeMap<ComponentPoolKey, ComponentPoolAllocation>,
    pub max_layer_arena_bytes: u64,
    pub prefill_mode: PrefillStagingMode,
    pub total_pool_bytes: u64,
}

fn pool_hard_cap(spec: ComponentSpec, max_useful: usize, caps: PoolHardwareCaps) -> Result<usize, MoeStoreError> {
    let mp = spec.max_plane_bytes_per_expert().max(1);
    let me = spec.max_elems_per_expert().ok_or(MoeStoreError::ArithmeticOverflow)?.max(1);
    Ok(max_useful.min(caps.max_buffer_length / mp).min(caps.max_elements / me).min(caps.max_experts).min(MAX_MOE_BUCKET_SLOTS))
}

fn group_stats(offloaded: &[&MoeLayerMetaDesc]) -> Result<BTreeMap<ComponentPoolKey, (ComponentSpec, usize, usize)>, MoeStoreError> {
    let mut g: BTreeMap<ComponentPoolKey, (ComponentSpec, usize, usize)> = BTreeMap::new();
    for d in offloaded {
        let mut layer_mult: BTreeMap<ComponentPoolKey, (ComponentSpec, usize)> = BTreeMap::new();
        for &spec in &d.components {
            let e = layer_mult.entry(spec.pool_key()).or_insert((spec, 0));
            e.1 += 1;
        }
        for (key, (spec, mult)) in layer_mult {
            let add_exp = d.num_experts.checked_mul(mult).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let step_slots = d.top_k.checked_mul(mult).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let e = g.entry(key).or_insert((spec, 0, 0));
            e.1 = e.1.checked_add(add_exp).ok_or(MoeStoreError::ArithmeticOverflow)?;
            e.2 = e.2.max(step_slots);
        }
    }
    Ok(g)
}

fn eval_floors(offloaded: &[&MoeLayerMetaDesc], caps: PoolHardwareCaps) -> Result<(u64, u64, u64), MoeStoreError> {
    let (mut min_sum, mut healthy_sum, mut cap_sum) = (0_u64, 0_u64, 0_u64);
    for (_, (spec, max_u, max_k)) in group_stats(offloaded)? {
        let cap = pool_hard_cap(spec, max_u, caps)?;
        if cap < max_k {
            return Err(MoeStoreError::PoolCapExceeded { need: max_k });
        }
        let sb = u64::try_from(spec.arena_total_expert_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?)
            .map_err(|_| MoeStoreError::ArithmeticOverflow)?;
        let min_s = max_k;
        let pad = (spec.plane_count() as u64) * APPLE_VM_PAGE_BYTES;
        let bytes = |s: usize| (s as u64).checked_mul(sb).and_then(|v| v.checked_add(pad)).ok_or(MoeStoreError::ArithmeticOverflow);
        let min_b = bytes(min_s)?;
        let healthy_b = bytes(max_u.min(cap).min(max_k.saturating_mul(8).max(32)).max(min_s))?;
        min_sum = min_sum.checked_add(min_b).ok_or(MoeStoreError::ArithmeticOverflow)?;
        healthy_sum = healthy_sum.checked_add(healthy_b.max(min_b)).ok_or(MoeStoreError::ArithmeticOverflow)?;
        cap_sum = cap_sum.checked_add(bytes(cap)?).ok_or(MoeStoreError::ArithmeticOverflow)?;
    }
    Ok((min_sum, healthy_sum, cap_sum))
}

fn validate_layers(layers: &[MoeLayerMetaDesc], caps: PoolHardwareCaps) -> Result<(BTreeMap<u16, &MoeLayerMetaDesc>, u64), MoeStoreError> {
    let (mut map, mut total_all) = (BTreeMap::<u16, &MoeLayerMetaDesc>::new(), 0_u64);
    for l in layers {
        if map.insert(l.phys_layer, l).is_some() { return Err(MoeStoreError::DuplicateLayerId { phys_layer: l.phys_layer }); }
        let want = match l.topology {
            MoeTopologyKind::FusedGateUpDown | MoeTopologyKind::UpDownOnly => 2,
            MoeTopologyKind::SplitGateUpDown => 3,
        };
        if l.components.len() != want { return Err(MoeStoreError::TopologyComponentMismatch { phys_layer: l.phys_layer }); }
        if l.num_experts == 0 || l.top_k == 0 || l.top_k > l.num_experts || l.num_experts > caps.max_experts {
            return Err(MoeStoreError::InvalidExpertGeometry { phys_layer: l.phys_layer });
        }
        for (idx, c) in l.components.iter().enumerate() {
            if !c.validate() { return Err(MoeStoreError::InvalidComponentSpec { phys_layer: l.phys_layer, comp_idx: idx }); }
        }
        total_all = total_all.checked_add(l.layer_arena_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?).ok_or(MoeStoreError::ArithmeticOverflow)?;
    }
    Ok((map, total_all))
}

fn all_resident_plan(resident_layers: BTreeSet<u16>, resident_bytes: u64) -> PartitionedMoePlan {
    PartitionedMoePlan {
        resident_layers, resident_bytes, offloaded_layers: Vec::new(), component_pools: BTreeMap::new(),
        max_layer_arena_bytes: 0, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 0 },
        total_pool_bytes: 0,
    }
}

/// Partition physical MoE layers into resident (`--pin-moe-layers` + hot multi-pass priority)
/// and per-component [`ComponentPoolKey`] sub-pools, plus one global prefill staging mode.
pub fn partition_moe_layers(
    layers: &[PhysicalMoeLayerDesc], auto_resident_cap: usize, pinned_layers: &[u16],
    total_moe_budget_bytes: u64, caps: PoolHardwareCaps,
) -> Result<PartitionedMoePlan, MoeStoreError> {
    let metas: Vec<MoeLayerMetaDesc> = layers.iter().map(PhysicalMoeLayerDesc::meta_desc).collect();
    partition_meta_layers(&metas, auto_resident_cap, pinned_layers, total_moe_budget_bytes, caps)
}

pub(crate) fn partition_meta_layers(
    layers: &[MoeLayerMetaDesc], auto_resident_cap: usize, pinned_layers: &[u16],
    total_moe_budget_bytes: u64, caps: PoolHardwareCaps,
) -> Result<PartitionedMoePlan, MoeStoreError> {
    partition_inner(layers, auto_resident_cap, pinned_layers, total_moe_budget_bytes, caps, false)
}

pub(crate) fn partition_meta_layers_forced(
    layers: &[MoeLayerMetaDesc], pinned_layers: &[u16], total_moe_budget_bytes: u64, caps: PoolHardwareCaps,
) -> Result<PartitionedMoePlan, MoeStoreError> {
    partition_inner(layers, pinned_layers.len(), pinned_layers, total_moe_budget_bytes, caps, true)
}

fn partition_inner(
    layers: &[MoeLayerMetaDesc], auto_resident_cap: usize, pinned_layers: &[u16],
    total_moe_budget_bytes: u64, caps: PoolHardwareCaps, force_offload_unpinned: bool,
) -> Result<PartitionedMoePlan, MoeStoreError> {
    let (layer_map, total_all) = validate_layers(layers, caps)?;
    let valid_ids: Vec<u16> = layer_map.keys().copied().collect();
    let (mut resident_layers, mut resident_bytes) = (BTreeSet::<u16>::new(), 0_u64);
    for &pin_id in pinned_layers {
        let desc = layer_map.get(&pin_id).ok_or_else(|| MoeStoreError::UnknownPinnedLayer { phys_layer: pin_id, valid: valid_ids.clone() })?;
        if resident_layers.insert(pin_id) {
            let lb = desc.layer_arena_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?;
            resident_bytes = resident_bytes.checked_add(lb).ok_or(MoeStoreError::ArithmeticOverflow)?;
        }
    }
    if resident_bytes > total_moe_budget_bytes {
        return Err(MoeStoreError::PinnedLayersExceedBudget { pinned_bytes: resident_bytes, budget_bytes: total_moe_budget_bytes });
    }
    if !force_offload_unpinned && total_all <= total_moe_budget_bytes {
        return Ok(all_resident_plan(valid_ids.into_iter().collect(), total_all));
    }
    let mut non_pinned: Vec<&MoeLayerMetaDesc> = layers.iter().filter(|l| !resident_layers.contains(&l.phys_layer)).collect();
    if force_offload_unpinned && non_pinned.is_empty() {
        return Ok(all_resident_plan(resident_layers, resident_bytes));
    }
    non_pinned.sort_by(|a, b| b.visit_count_per_forward.cmp(&a.visit_count_per_forward).then_with(|| a.phys_layer.cmp(&b.phys_layer)));
    let target_res = auto_resident_cap.max(resident_layers.len());
    let mut split = 0_usize;
    while !force_offload_unpinned && split + 1 < non_pinned.len() {
        let cand = non_pinned[split];
        let lb = cand.layer_arena_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?;
        let next_b = resident_bytes.checked_add(lb).ok_or(MoeStoreError::ArithmeticOverflow)?;
        if next_b >= total_moe_budget_bytes { break; }
        let (_, healthy, cap_sum) = eval_floors(&non_pinned[split + 1..], caps)?;
        let need = if resident_layers.len() < target_res { healthy } else { cap_sum };
        if total_moe_budget_bytes - next_b >= need {
            resident_layers.insert(cand.phys_layer);
            resident_bytes = next_b;
            split += 1;
        } else { break; }
    }
    let offloaded_slice = &non_pinned[split..];
    let pool_budget = total_moe_budget_bytes - resident_bytes;
    let (min_sum, _, _) = eval_floors(offloaded_slice, caps)?;
    if min_sum > pool_budget {
        return Err(MoeStoreError::InsufficientPoolBudget { required_min_bytes: min_sum, budget_bytes: pool_budget });
    }
    let mut max_layer_arena_bytes = 0_u64;
    let mut offloaded_layers: Vec<u16> = offloaded_slice.iter().map(|d| d.phys_layer).collect();
    for d in offloaded_slice {
        max_layer_arena_bytes = max_layer_arena_bytes.max(d.aligned_bank_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?);
    }
    offloaded_layers.sort_unstable();
    let (mut weight_sum, mut drafts) = (0_u128, Vec::new());
    for (key, (spec, max_u, max_k)) in group_stats(offloaded_slice)? {
        let cap = pool_hard_cap(spec, max_u, caps)?;
        let sb = u64::try_from(spec.arena_total_expert_bytes().ok_or(MoeStoreError::ArithmeticOverflow)?)
            .map_err(|_| MoeStoreError::ArithmeticOverflow)?;
        let min_s = max_k;
        let w = (max_u as u128) * (sb as u128);
        weight_sum += w;
        drafts.push((key, sb, min_s, cap, max_k, w));
    }
    let spare = (pool_budget - min_sum) as u128;
    let (mut component_pools, mut total_pool_bytes) = (BTreeMap::new(), 0_u64);
    for (key, sb, min_s, cap, max_k, w) in drafts {
        let extra = (spare * w).checked_div(weight_sum).map_or(0, |q| u64::try_from(q).unwrap_or(u64::MAX));
        let usable = (min_s as u64).saturating_mul(sb).saturating_add(extra);
        let pool_slots = usize::try_from(usable / sb).unwrap_or(cap).max(min_s).min(cap);
        total_pool_bytes = total_pool_bytes.saturating_add((pool_slots as u64).saturating_mul(sb));
        component_pools.insert(key, ComponentPoolAllocation { key, pool_slots, slot_bytes: sb, max_top_k: max_k });
    }
    // Opt A allocates 2 GPU banks + 1 host recycle_buf (= 3x max_layer_arena_bytes);
    // Opt B allocates 1 GPU bank + 1 host recycle_buf (= 2x max_layer_arena_bytes).
    let prefill_mode = if max_layer_arena_bytes > 0 && pool_budget >= max_layer_arena_bytes.saturating_mul(3) {
        PrefillStagingMode::OptATwoGpuBanks { bank_bytes: max_layer_arena_bytes }
    } else {
        PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: max_layer_arena_bytes }
    };
    Ok(PartitionedMoePlan {
        resident_layers, resident_bytes, offloaded_layers, component_pools,
        max_layer_arena_bytes, prefill_mode, total_pool_bytes,
    })
}
