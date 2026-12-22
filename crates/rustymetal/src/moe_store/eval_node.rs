//! Runtime `MoeOffloadStore` (`Mutex`-owned zero-`unsafe` arenas + `PrefillStagingRing`),
//! decode 1-sync/layer & power-of-2 micro-batch fallback, and training/WSP guards
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::arena::{MetalComponentPlanes, partition_tokens_by_slot_cap};
use super::decode_exec::{PoolEntry, effective_layer_slot_cap, eval_decode_span};
use super::layout::{ComponentPoolKey, ComponentRole, PartitionedMoePlan, PhysicalMoeLayerDesc};
use super::prefill_ring::{DirectoryLifecycle, EvalSubmitSync, PrefillStagingRing};
use super::MoeStoreError;
use crate::moe::Experts;
use crate::offload::{MoeSlotDirectory, OffloadRung};
use crate::{Array, Device, Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};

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

struct AllDirs<'a>(&'a mut BTreeMap<ComponentPoolKey, PoolEntry>);

impl DirectoryLifecycle for AllDirs<'_> {
    fn clear_all(&mut self) {
        for p in self.0.values_mut() { p.dir.clear_all(); }
    }
    fn seed_prefill_banks(&mut self, _b0: Option<(u16, usize)>, _b1: Option<(u16, usize)>, _n: usize) {}
}

struct MoeStoreState {
    pools: BTreeMap<ComponentPoolKey, PoolEntry>,
    prefill: Option<PrefillStagingRing>,
    sync: EvalSubmitSync,
    prefill_step: usize,
    in_prefill: bool,
}

/// Model-level owner of offloaded MoE arenas and prefill staging ring (`#![deny(unsafe_code)]`).
pub struct MoeOffloadStore {
    rung: OffloadRung,
    device: Device,
    layers: BTreeMap<u16, PhysicalMoeLayerDesc>,
    offloaded_order: Vec<u16>,
    resident_layers: BTreeSet<u16>,
    state: Mutex<MoeStoreState>,
}

impl MoeOffloadStore {
    pub fn new(
        rung: OffloadRung,
        layers: Vec<PhysicalMoeLayerDesc>,
        plan: &PartitionedMoePlan,
        device: Device,
    ) -> Result<Arc<Self>> {
        let mut layer_map = BTreeMap::new();
        for l in layers { layer_map.insert(l.phys_layer, l); }
        let mut pools = BTreeMap::new();
        if rung == OffloadRung::HybridMoePool {
            for (key, alloc) in &plan.component_pools {
                let spec = layer_map.values()
                    .flat_map(|l| l.components.iter())
                    .find(|c| c.spec.pool_key() == *key)
                    .map(|c| c.spec)
                    .ok_or(MoeStoreError::ComponentCountMismatch)?;
                let arena = MetalComponentPlanes::new_zeroed(alloc.pool_slots, spec, device)?;
                pools.insert(*key, PoolEntry { dir: MoeSlotDirectory::new(alloc.pool_slots), arena });
            }
        }
        let prefill = if !plan.offloaded_layers.is_empty() && plan.max_layer_arena_bytes > 0 {
            Some(PrefillStagingRing::new(plan.prefill_mode, device)?)
        } else {
            None
        };
        Ok(Arc::new(Self {
            rung, device, layers: layer_map,
            offloaded_order: plan.offloaded_layers.clone(),
            resident_layers: plan.resident_layers.clone(),
            state: Mutex::new(MoeStoreState {
                pools, prefill, sync: EvalSubmitSync::default(), prefill_step: 0, in_prefill: false,
            }),
        }))
    }

    pub const fn rung(&self) -> OffloadRung { self.rung }
    pub fn is_layer_offloaded(&self, phys_layer: u16) -> bool { !self.resident_layers.contains(&phys_layer) && self.layers.contains_key(&phys_layer) }
    pub fn offloaded_layer_count(&self) -> usize { self.offloaded_order.len() }

    pub fn handle_for(self: &Arc<Self>, phys_layer: u16, role: ComponentRole) -> Option<OffloadedExpert> {
        if !self.is_layer_offloaded(phys_layer) { return None; }
        let desc = self.layers.get(&phys_layer)?;
        let c = desc.components.iter().find(|c| c.role == role)?;
        Some(OffloadedExpert {
            store: Arc::clone(self), phys_layer, role, num_experts: desc.num_experts, rows: c.spec.rows, cols: c.spec.cols,
        })
    }

    fn next_offloaded_layer(&self, phys_layer: u16) -> Option<u16> {
        let pos = self.offloaded_order.iter().position(|&l| l == phys_layer)?;
        self.offloaded_order.get(pos + 1).copied()
    }

    /// Execute one offloaded MoE layer with 1 GPU sync (decode) or global ping-pong (prefill/Rung 3).
    pub fn eval_layer<F>(&self, phys_layer: u16, orig_idx: &Array, eval_deps: &[&Array], mut run_fn: F) -> Result<Array>
    where
        F: FnMut(&[Experts], &[Array], &Array, Range<usize>) -> Result<Array>,
    {
        if crate::grad::is_tracing() {
            return Err(MoeStoreError::TrainingUnsupported.into());
        }
        let mut roots = Vec::with_capacity(1 + eval_deps.len());
        roots.push(orig_idx);
        roots.extend_from_slice(eval_deps);
        crate::eval(&roots)?;
        let desc = self.layers.get(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        let &[t, top_k] = orig_idx.shape() else {
            return Err(Error::InvalidArgument(format!("offload: expected 2-D idx [T, k], got {:?}", orig_idx.shape())));
        };
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.rung == OffloadRung::SequentialLayerDoubleBuffer || (t >= 32 && st.prefill.is_some()) {
            return self.eval_prefill_layer(&mut st, desc, orig_idx, t, &mut run_fn);
        }
        if st.in_prefill {
            st.sync.wait_all()?;
            let MoeStoreState { pools, prefill, sync, .. } = &mut *st;
            if let Some(ring) = prefill.as_mut() {
                ring.finish_prefill_into_decode(&mut AllDirs(pools), sync)?;
            }
            st.in_prefill = false;
            st.prefill_step = 0;
        }
        let idx_u32 = orig_idx.to_bits()?;
        let eff_cap = effective_layer_slot_cap(desc, &st.pools)?;
        let tok_rows: Vec<&[u32]> = idx_u32.chunks_exact(top_k).collect();
        let mut uniq = BTreeSet::new();
        for &e in &idx_u32 {
            if (e as usize) < desc.num_experts { uniq.insert(e); }
        }
        if uniq.len() <= eff_cap {
            eval_decode_span(self.device, &mut st.pools, desc, &idx_u32, orig_idx, 0..t, top_k, &mut run_fn)
        } else {
            let spans = partition_tokens_by_slot_cap(&tok_rows, desc.num_experts, top_k, eff_cap)?;
            let mut outs = Vec::with_capacity(spans.len());
            for span in spans {
                let sub_idx = orig_idx.try_slice(0, span.start, span.end)?;
                let sub_u32 = &idx_u32[span.start * top_k..span.end * top_k];
                let chunk_out = eval_decode_span(self.device, &mut st.pools, desc, sub_u32, &sub_idx, span, top_k, &mut run_fn)?;
                crate::eval(&[&chunk_out])?;
                outs.push(chunk_out);
            }
            let refs: Vec<&Array> = outs.iter().collect();
            if refs.len() == 1 { Ok(outs.swap_remove(0)) } else { Array::try_concatenate(&refs, 0) }
        }
    }

    fn eval_prefill_layer<F>(&self, st: &mut MoeStoreState, desc: &PhysicalMoeLayerDesc, orig_idx: &Array, t: usize, run_fn: &mut F) -> Result<Array>
    where
        F: FnMut(&[Experts], &[Array], &Array, Range<usize>) -> Result<Array>,
    {
        let MoeStoreState { pools, prefill, sync, prefill_step, in_prefill } = st;
        let ring = prefill.as_mut().ok_or(MoeStoreError::ArenaBufferTooSmall)?;
        if !*in_prefill {
            ring.enter_prefill(&mut AllDirs(pools), sync, Some(desc.phys_layer), &self.layers)?;
            *in_prefill = true;
            *prefill_step = 0;
        }
        let binding = ring.prepare_step_bank(*prefill_step, desc.phys_layer, &self.layers, &mut AllDirs(pools), sync)?;
        let bank = ring.bank(binding.bank_idx);
        let mut views = Vec::with_capacity(desc.components.len());
        for (c, &(q_off, m_off)) in desc.components.iter().zip(&binding.plane_offsets) {
            views.push(bank.view_experts(c.spec, binding.num_experts, q_off, m_off)?);
        }
        let slots: Vec<Array> = vec![orig_idx.clone(); desc.components.len()];
        let out = run_fn(&views, &slots, orig_idx, 0..t)?;
        let ticket = sync.submit_roots(&[&out])?;
        let next_l = self.next_offloaded_layer(desc.phys_layer);
        ring.record_bank_dispatch_and_prefetch_next(binding.bank_idx, ticket, next_l, &self.layers)?;
        *prefill_step += 1;
        if next_l.is_none() {
            sync.wait_all()?;
        }
        Ok(out)
    }
}
