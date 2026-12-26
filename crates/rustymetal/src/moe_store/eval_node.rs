//! Runtime `MoeOffloadStore` (`Mutex`-owned zero-`unsafe` arenas + mutually exclusive lazy
//! `PrefillStagingRing` + optional Slice 3 speculative lookahead), decode 1-sync/layer &
//! power-of-2 chunking, and training/WSP guards (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §§6–7).

#![deny(unsafe_code)]

use super::arena::{MetalComponentPlanes, SharedComponentPlanes, partition_tokens_by_slot_cap};
use super::decode_exec::{
    PoolEntry, PreparedDecodeSpan, effective_layer_slot_cap, eval_decode_span, prepare_decode_span,
};
use super::layout::{
    ComponentPoolKey, ComponentRole, ComponentSpec, PartitionedMoePlan, PhysicalMoeLayerDesc,
    PrefillStagingMode, VirtualExpertSegment,
};
use super::lookahead::{LookaheadConfig, LookaheadStats};
use super::lookahead_runtime::LookaheadRuntime;
use super::prefill_bank::run_prefill_layer_step;
use super::prefill_ring::PrefillStagingRing;
use super::MoeStoreError;
use crate::moe::Experts;
use crate::offload::{MoeSlotDirectory, OffloadRung, SlotDirSnapshot};
use crate::{Array, Device, Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, RwLock};

/// Cheap clonable handle stored inside [`Experts::Offloaded`] for one offloaded MoE projection.
#[derive(Clone)]
pub struct OffloadedExpert {
    pub store: Arc<MoeOffloadStore>,
    pub phys_layer: u16,
    pub role: ComponentRole,
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
}

struct MoeStoreState {
    pools: BTreeMap<ComponentPoolKey, PoolEntry>,
    prefill: Option<PrefillStagingRing>,
    prefill_step: usize,
    in_prefill: bool,
    lookahead: Option<LookaheadRuntime>,
}

/// Model-level owner of offloaded MoE arenas, prefill staging, and Slice 3 lookahead (`#![deny(unsafe_code)]`).
pub struct MoeOffloadStore {
    rung: OffloadRung,
    device: Device,
    layers: RwLock<BTreeMap<u16, PhysicalMoeLayerDesc>>,
    offloaded_order: Vec<u16>,
    resident_layers: BTreeSet<u16>,
    pool_specs: Vec<(ComponentPoolKey, usize, ComponentSpec)>,
    prefill_mode: PrefillStagingMode,
    has_prefill_staging: bool,
    state: Mutex<MoeStoreState>,
}

impl MoeOffloadStore {
    pub fn new(
        rung: OffloadRung, layers: Vec<PhysicalMoeLayerDesc>, plan: &PartitionedMoePlan, device: Device,
    ) -> Result<Arc<Self>> {
        Self::new_with_lookahead(rung, layers, plan, device, None)
    }

    pub fn new_with_lookahead(
        rung: OffloadRung, layers: Vec<PhysicalMoeLayerDesc>, plan: &PartitionedMoePlan,
        device: Device, lookahead: Option<LookaheadConfig>,
    ) -> Result<Arc<Self>> {
        let mut layer_map = BTreeMap::new();
        for l in layers {
            if l.num_experts == 0 || l.num_experts > usize::from(u16::MAX) {
                return Err(MoeStoreError::InvalidExpertGeometry { phys_layer: l.phys_layer }.into());
            }
            if l.components.is_empty() || l.components.len() > 4 {
                return Err(MoeStoreError::TopologyComponentMismatch { phys_layer: l.phys_layer }.into());
            }
            layer_map.insert(l.phys_layer, l);
        }
        let (mut pool_specs, mut pools) = (Vec::new(), BTreeMap::new());
        if rung == OffloadRung::HybridMoePool {
            for (key, alloc) in &plan.component_pools {
                let spec = layer_map.values().flat_map(|l| l.components.iter())
                    .find(|c| c.spec.pool_key() == *key).map(|c| c.spec)
                    .ok_or(MoeStoreError::ComponentCountMismatch)?;
                pool_specs.push((*key, alloc.pool_slots, spec));
                let arena = MetalComponentPlanes::new_zeroed(alloc.pool_slots, spec, device)?;
                pools.insert(*key, PoolEntry { dir: MoeSlotDirectory::new(alloc.pool_slots), arena });
            }
        }
        let has_prefill_staging = !plan.offloaded_layers.is_empty() && plan.max_layer_arena_bytes > 0;
        let prefill = if rung == OffloadRung::SequentialLayerDoubleBuffer && has_prefill_staging {
            Some(PrefillStagingRing::new(plan.prefill_mode, device)?)
        } else { None };
        let la_rt = match lookahead {
            Some(cfg) => Some(LookaheadRuntime::new(cfg, plan.resident_layers.clone())?),
            None => None,
        };
        Ok(Arc::new(Self {
            rung, device, layers: RwLock::new(layer_map), offloaded_order: plan.offloaded_layers.clone(),
            resident_layers: plan.resident_layers.clone(), pool_specs, prefill_mode: plan.prefill_mode,
            has_prefill_staging,
            state: Mutex::new(MoeStoreState { pools, prefill, prefill_step: 0, in_prefill: false, lookahead: la_rt }),
        }))
    }

    pub fn enable_lookahead(&self, cfg: LookaheadConfig) -> Result<()> {
        let rt = LookaheadRuntime::new(cfg, self.resident_layers.clone())?;
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).lookahead = Some(rt);
        Ok(())
    }

    pub fn lookahead_stats(&self) -> Option<LookaheadStats> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).lookahead.as_ref().map(LookaheadRuntime::stats)
    }

    pub fn directory_snapshot(&self) -> BTreeMap<ComponentPoolKey, SlotDirSnapshot> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .pools.iter().map(|(&k, p)| (k, p.dir.snapshot())).collect()
    }

    pub const fn rung(&self) -> OffloadRung { self.rung }
    pub const fn should_overlap_decode(&self, t: usize) -> bool {
        matches!(self.rung, OffloadRung::HybridMoePool) && t > 0 && t < 32
    }
    pub fn is_layer_offloaded(&self, phys_layer: u16) -> bool {
        let layers = self.layers.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        !self.resident_layers.contains(&phys_layer) && layers.contains_key(&phys_layer)
    }
    pub fn offloaded_layer_count(&self) -> usize { self.offloaded_order.len() }

    /// Append read-only virtual extent segments to `phys_layer` (startup mount only).
    pub fn append_layer_extents(
        &self,
        phys_layer: u16,
        delta_e: usize,
        segments: &[(ComponentRole, VirtualExpertSegment)],
    ) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut layers = self.layers.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = layers.get_mut(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        let new_total = desc
            .num_experts
            .checked_add(delta_e)
            .ok_or(MoeStoreError::ArithmeticOverflow)?;
        if new_total > crate::moe::MAX_EXPERTS || new_total > usize::from(u16::MAX) {
            return Err(MoeStoreError::ArithmeticOverflow.into());
        }
        for comp in &mut desc.components {
            let Some((_, seg)) = segments.iter().find(|(r, _)| *r == comp.role) else {
                return Err(MoeStoreError::ComponentCountMismatch.into());
            };
            if seg.expert_start != desc.num_experts || seg.expert_count != delta_e {
                return Err(MoeStoreError::InvalidComponentBytes.into());
            }
            comp.append_extent_segment(seg.clone())?;
        }
        desc.num_experts = new_total;
        // Drop any cached prefill staging ring so it re-sizes for the updated virtual expert count.
        st.prefill = None;
        st.in_prefill = false;
        st.prefill_step = 0;
        Ok(())
    }

    /// Inspect a layer's component specs (used by extent mounting to validate format/shape match).
    pub fn layer_component_specs(&self, phys_layer: u16) -> Option<(usize, Vec<(ComponentRole, ComponentSpec)>)> {
        let layers = self.layers.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = layers.get(&phys_layer)?;
        Some((desc.num_experts, desc.components.iter().map(|c| (c.role, c.spec)).collect()))
    }

    /// Stage decode experts for `phys_layer` while the GPU runs an independent mixer command buffer
    /// (zero arena handles bound to `eval_submit`). Returns `Ok(None)` when prefill/chunked fallback
    /// is required; verifies `Arc::get_mut` exclusivity (`ArenaInUse`) before any CPU write.
    pub(crate) fn stage_decode_layer_overlap(
        &self,
        phys_layer: u16,
        orig_idx: &Array,
    ) -> Result<Option<PreparedDecodeSpan>> {
        if crate::grad::is_tracing() {
            return Err(MoeStoreError::TrainingUnsupported.into());
        }
        let &[t, top_k] = orig_idx.shape() else {
            return Err(Error::InvalidArgument(format!("offload: expected 2-D idx [T, k], got {:?}", orig_idx.shape())));
        };
        if !self.should_overlap_decode(t) {
            return Ok(None);
        }
        let layers = self.layers.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = layers.get(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        let idx_u32 = orig_idx.to_bits()?;
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.in_prefill || st.prefill.is_some() {
            (st.prefill, st.in_prefill, st.prefill_step) = (None, false, 0);
        }
        if st.pools.is_empty() && !self.pool_specs.is_empty() {
            st.pools = self.build_decode_pools()?;
        }
        let eff_cap = effective_layer_slot_cap(desc, &st.pools)?;
        let uniq: BTreeSet<u32> = idx_u32.iter().copied().filter(|&e| (e as usize) < desc.num_experts).collect();
        if uniq.len() > eff_cap {
            return Ok(None);
        }
        let MoeStoreState { pools, lookahead, .. } = &mut *st;
        let prep = prepare_decode_span(
            self.device,
            pools,
            lookahead.as_mut(),
            desc,
            &idx_u32,
            orig_idx,
            0..t,
            top_k,
        )?;
        Ok(Some(prep))
    }

    pub fn handle_for(self: &Arc<Self>, phys_layer: u16, role: ComponentRole) -> Option<OffloadedExpert> {
        if !self.is_layer_offloaded(phys_layer) { return None; }
        let layers = self.layers.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = layers.get(&phys_layer)?;
        let c = desc.components.iter().find(|c| c.role == role)?;
        Some(OffloadedExpert { store: Arc::clone(self), phys_layer, role, num_experts: desc.num_experts, rows: c.spec.rows, cols: c.spec.cols })
    }

    fn next_offloaded_layer(&self, phys_layer: u16) -> Option<u16> {
        self.offloaded_order.get(self.offloaded_order.iter().position(|&l| l == phys_layer)? + 1).copied()
    }

    fn build_decode_pools(&self) -> Result<BTreeMap<ComponentPoolKey, PoolEntry>> {
        self.pool_specs.iter().map(|&(key, slots, spec)| {
            Ok((key, PoolEntry { dir: MoeSlotDirectory::new(slots), arena: MetalComponentPlanes::new_zeroed(slots, spec, self.device)? }))
        }).collect()
    }

    /// Execute one offloaded MoE layer with 1 GPU sync (decode + optional lookahead) or global ping-pong (prefill/Rung 3).
    pub fn eval_layer<F>(&self, phys_layer: u16, orig_idx: &Array, eval_deps: &[&Array], mut run_fn: F) -> Result<Array>
    where
        F: FnMut(&[Experts], &[Array], &Array, Range<usize>) -> Result<Array>,
    {
        if crate::grad::is_tracing() { return Err(MoeStoreError::TrainingUnsupported.into()); }
        let mut roots = Vec::with_capacity(1 + eval_deps.len());
        roots.push(orig_idx);
        roots.extend_from_slice(eval_deps);
        crate::eval(&roots)?;
        let layers = self.layers.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = layers.get(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        let &[t, top_k] = orig_idx.shape() else {
            return Err(Error::InvalidArgument(format!("offload: expected 2-D idx [T, k], got {:?}", orig_idx.shape())));
        };
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.rung == OffloadRung::SequentialLayerDoubleBuffer || (t >= 32 && self.has_prefill_staging) {
            if let Some(la) = st.lookahead.as_mut() { la.abandon(); }
            if st.prefill.is_none() {
                for p in st.pools.values_mut() { p.arena.check_exclusive()?; }
                st.pools.clear();
                st.prefill = Some(PrefillStagingRing::new(self.prefill_mode, self.device)?);
            }
            let MoeStoreState { pools, prefill, prefill_step, in_prefill, .. } = &mut *st;
            let ring = prefill.as_mut().ok_or(MoeStoreError::ArenaBufferTooSmall)?;
            return run_prefill_layer_step(ring, pools, in_prefill, prefill_step, desc, self.next_offloaded_layer(desc.phys_layer), &layers, orig_idx, t, &mut run_fn);
        }
        if st.in_prefill || st.prefill.is_some() { (st.prefill, st.in_prefill, st.prefill_step) = (None, false, 0); }
        if st.pools.is_empty() && !self.pool_specs.is_empty() { st.pools = self.build_decode_pools()?; }
        let idx_u32 = orig_idx.to_bits()?;
        let cur_step = st.lookahead.as_mut().and_then(|la| la.on_layer_arrive(phys_layer, &idx_u32, desc.num_experts));
        let eff_cap = effective_layer_slot_cap(desc, &st.pools)?;
        let tok_rows: Vec<&[u32]> = idx_u32.chunks_exact(top_k).collect();
        let uniq: BTreeSet<u32> = idx_u32.iter().copied().filter(|&e| (e as usize) < desc.num_experts).collect();
        let MoeStoreState { pools, lookahead, .. } = &mut *st;
        let res = if uniq.len() <= eff_cap {
            eval_decode_span(self.device, pools, lookahead.as_mut(), desc, &idx_u32, orig_idx, 0..t, top_k, &mut run_fn)?
        } else {
            let spans = partition_tokens_by_slot_cap(&tok_rows, desc.num_experts, top_k, eff_cap)?;
            let mut outs = Vec::with_capacity(spans.len());
            for span in spans {
                let sub_idx = orig_idx.try_slice(0, span.start, span.end)?;
                let sub_u32 = &idx_u32[span.start * top_k..span.end * top_k];
                let chunk_out = eval_decode_span(self.device, pools, lookahead.as_mut(), desc, sub_u32, &sub_idx, span, top_k, &mut run_fn)?;
                crate::eval(&[&chunk_out])?;
                outs.push(chunk_out);
            }
            let refs: Vec<&Array> = outs.iter().collect();
            if refs.len() == 1 { outs.swap_remove(0) } else { Array::try_concatenate(&refs, 0)? }
        };
        if (1..=4).contains(&t) && let (Some(step), Some(la)) = (cur_step, lookahead.as_mut()) {
            la.dispatch_next_for_decode(step, eval_deps.first().copied(), t, &layers, pools);
        }
        Ok(res)
    }
}
