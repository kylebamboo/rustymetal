//! Spill sealed pages in batches and stage the next decode step's page-ins off the engine thread.

use super::PagedEngineState;
use crate::array::State;
use crate::kvcache::pool::PagedSpillRouteLayer;
use crate::kvcache::tq4::paged_sealed;
use crate::kvcache::PagedSeq;
use crate::serve::ctx_shift::SpillTelemetry;
use crate::serve::engine::SharedScheduler;
use crate::serve::radix::ActiveJob;
use crate::serve::spill_arena::{
    PagedSpillRuntime, PendingSpillStep, SealedPagePayload, SpillRouteScratch, SpillStepCounts,
};
use crate::{Array, Device, Error, Result};
use std::sync::Arc;

fn refill(array: &mut Array, bits: &[u32]) -> Result<()> {
    // Only recycle storage after the previous forward and all of its graph readers are gone.
    if array.ref_count() == 1
        && let State::Ready(storage) = &mut *array.0.state()
        && let Some(storage) = Arc::get_mut(storage)
    {
        return storage.write(0, bits);
    }
    let mut storage = crate::alloc::Storage::alloc(std::mem::size_of_val(bits))?;
    storage.write(0, bits)?;
    *array = Array::from_storage(Arc::new(storage), array.dtype(), array.shape(), 0, Device::Gpu)?;
    Ok(())
}

impl SpillRouteScratch {
    fn new(bitmap_words: usize, heads: usize, top_k: usize, kappa: usize) -> Result<Self> {
        let bitmap = vec![0; bitmap_words];
        let selected = vec![u32::MAX; heads * top_k];
        let deferred = vec![u32::MAX; heads * kappa];
        let route = PagedSpillRouteLayer {
            kappa,
            residency_bitmap: Array::from_indices(&bitmap, &[bitmap_words], Device::Gpu)?,
            lambda_per_layer: Array::from_slice(&[0.0], &[1], Device::Gpu)?,
            selected_out: Array::from_indices(&selected, &[heads, top_k], Device::Gpu)?,
            deferred_out: Array::from_indices(&deferred, &[heads, kappa], Device::Gpu)?,
        };
        Ok(Self { route, bitmap, selected, deferred })
    }
}

fn read_route(array: &Array, into: &mut [u32]) -> Result<()> {
    let storage = array.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
    storage.buffer().read(array.offset(), into)?;
    Ok(())
}

fn ensure_capped_spill_backing(full_backing: bool) -> Result<()> {
    if !full_backing {
        return Err(Error::Internal("capped KV spill admissions require full sealed GPU backing".into()));
    }
    Ok(())
}

/// Join each participating slot's previous step before building its next routing inputs.
pub(crate) fn build_spill_routes(
    paged: &mut PagedEngineState,
    slot_ids: &[usize],
    seq_lens: &[usize],
    token_counts: &[usize],
    bypass_sparse: &[bool],
    top_k: usize,
) -> Result<Option<Vec<Vec<Option<PagedSpillRouteLayer>>>>> {
    let Some(rt) = paged.spill.as_mut() else { return Ok(None) };
    let capped_routing = top_k > 0 && paged.pool.has_sparse_metadata();
    if capped_routing {
        ensure_capped_spill_backing(paged.pool.has_full_sealed_gpu_backing())?;
    }
    for (&id, &bypass) in slot_ids.iter().zip(bypass_sparse) {
        if bypass { rt.cancel_slot_prefetch(id); }
        else { commit_prefetch(&mut paged.pool, rt, id)?; }
    }
    if !capped_routing {
        return Ok(None);
    }
    let layers = paged.pool.layers();
    let heads = paged.pool.hkv();
    let kappa = rt.cfg.kappa;
    let mut out = Vec::with_capacity(slot_ids.len());
    let mut any = false;
    for (s, &slot_id) in slot_ids.iter().enumerate() {
        let len_after = seq_lens[s].saturating_add(token_counts[s]);
        let blocks_after = paged_sealed::complete(len_after);
        let sealed_fresh = blocks_after > paged_sealed::complete(seq_lens[s]);
        if bypass_sparse[s] || token_counts[s] != 1 || sealed_fresh || blocks_after <= top_k {
            out.push((0..layers).map(|_| None).collect());
            continue;
        }
        let Some(slot) = rt.slots.get(slot_id) else { return Err(Error::Internal("missing spill slot".into())); };
        let scratch = &mut rt.scratch[slot_id].routes;
        scratch.resize_with(layers, || None);
        let mut per_layer = Vec::with_capacity(layers);
        for (l, entry) in scratch.iter_mut().enumerate() {
            let Some(lru) = slot.layer(l) else {
                per_layer.push(None);
                continue;
            };
            if entry.as_ref().is_none_or(|s| s.route.selected_out.shape() != [heads, top_k]) {
                *entry = Some(SpillRouteScratch::new(paged.num_blocks.max(1).div_ceil(32), heads, top_k, kappa)?);
            }
            let Some(scratch) = entry else { continue };
            let route = &mut scratch.route;
            lru.fill_residency_bitmap(&mut scratch.bitmap);
            refill(&mut route.residency_bitmap, &scratch.bitmap)?;
            refill(&mut route.lambda_per_layer, &[lru.lambda().to_bits()])?;
            scratch.selected.fill(u32::MAX);
            scratch.deferred.fill(u32::MAX);
            refill(&mut route.selected_out, &scratch.selected)?;
            refill(&mut route.deferred_out, &scratch.deferred)?;
            any = true;
            per_layer.push(Some(PagedSpillRouteLayer {
                kappa,
                residency_bitmap: route.residency_bitmap.clone(),
                lambda_per_layer: route.lambda_per_layer.clone(),
                selected_out: route.selected_out.clone(),
                deferred_out: route.deferred_out.clone(),
            }));
        }
        out.push(per_layer);
    }
    Ok(any.then_some(out))
}

fn spill_evicted_pages(
    pool: &crate::kvcache::PagedKvPool,
    rt: &PagedSpillRuntime,
    live_pages: &[u32],
    evicted: Vec<(usize, u32)>,
    counts: &mut SpillStepCounts,
) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    let writes: Vec<_> = evicted.into_iter().filter_map(|(layer, pid)| {
        if !live_pages.contains(&pid) || !seen.insert((layer, pid)) { return None; }
        let generation = pool.block_generation(pid);
        (!rt.arena.has_page(layer, pid, generation)).then_some(((layer, pid), generation))
    }).collect();
    if writes.is_empty() { return Ok(()); }
    let reqs: Vec<_> = writes.iter().map(|&(req, _)| req).collect();
    let _pins: Vec<_> = reqs.iter().map(|&(layer, pid)| rt.pins.pin(layer, pid)).collect();
    let pages = pool.extract_sealed_pages(&reqs)?;
    for (((layer, pid), generation), raw) in writes.into_iter().zip(pages) {
        if let Ok((_, _, transcoded)) = rt.arena.spill_page(layer, pid, generation, &SealedPagePayload::from(raw)) {
            counts.page_outs += 1;
            counts.transcoded += u64::from(transcoded);
        }
    }
    Ok(())
}

fn commit_prefetch(pool: &mut crate::kvcache::PagedKvPool, rt: &mut PagedSpillRuntime, id: usize) -> Result<()> {
    let Some(scratch) = rt.scratch.get_mut(id) else { return Ok(()); };
    let Some(step) = scratch.pending.take() else { return Ok(()); };
    let staged = rt.arena.await_slot_step_barrier(id, step.step_id);
    let valid: Vec<_> = staged.iter().filter(|p| {
        step.page_ids.contains(&p.page_id) && pool.block_generation(p.page_id) == p.generation
    }).collect();
    let mut committed = vec![Vec::new(); step.decisions.len()];
    if !valid.is_empty() {
        // Worker reads own their slab descriptor. Pin GPU pages only during the
        // upload, so an idle slot cannot hold another slot's pages pinned.
        let _pins: Vec<_> = valid.iter().map(|p| rt.pins.pin(p.layer, p.page_id)).collect();
        let uploads: Vec<_> = valid.iter().map(|p| (p.layer, p.page_id, p.v_width, p.payload.as_slice())).collect();
        for (page, uploaded) in valid.into_iter().zip(pool.upload_sealed_pages(&uploads)?) {
            if uploaded {
                scratch.counts.page_ins += 1;
                committed[page.layer].push(page.page_id);
            }
        }
    }

    let mut evicted = Vec::new();
    for (l, (decision, committed)) in step.decisions.into_iter().zip(committed).enumerate() {
        let Some(lru) = rt.slots[id].layer_mut(l) else { continue };
        if let Some(dec) = decision {
            evicted.extend(lru.commit_step_barrier(&step.page_ids, &dec, &committed).into_iter().map(|pid| (l, pid)));
        } else {
            for pid in committed {
                evicted.extend(lru.insert_resident(pid).into_iter().map(|pid| (l, pid)));
            }
        }
    }
    let mut counts = std::mem::take(&mut rt.scratch[id].counts);
    let spilled = spill_evicted_pages(pool, rt, &step.page_ids, evicted, &mut counts);
    rt.scratch[id].counts = counts;
    spilled
}

fn dispatch_next_step(
    pool: &crate::kvcache::PagedKvPool,
    rt: &mut PagedSpillRuntime,
    id: usize,
    page_ids: &[u32],
    route_layers: Option<&[Option<PagedSpillRouteLayer>]>,
) -> Result<()> {
    let num_layers = pool.layers();
    let mut decisions = vec![None; num_layers];
    let mut reqs = Vec::new();
    let mut any_gpu_route = false;
    if let Some(layers) = route_layers {
        let roots: Vec<_> = layers.iter().flatten().flat_map(|r| [&r.selected_out, &r.deferred_out]).collect();
        crate::eval(&roots)?;
        let hkv = pool.hkv();
        for (l, rl) in layers.iter().enumerate().take(num_layers) {
            let (Some(route), Some(lru), Some(scratch)) =
                (rl, rt.slots[id].layer(l), rt.scratch[id].routes.get_mut(l).and_then(Option::as_mut))
            else { continue };
            read_route(&route.selected_out, &mut scratch.selected)?;
            if scratch.selected.iter().all(|&p| p == u32::MAX) { continue; }
            read_route(&route.deferred_out, &mut scratch.deferred)?;
            let Ok(dec) = lru.decision_from_gpu(page_ids, hkv, &scratch.selected, &scratch.deferred) else {
                continue;
            };
            any_gpu_route = true;
            reqs.extend(dec.cold_faults.iter().chain(&dec.deferred_prefetch)
                .map(|&pid| (l, pid, pool.block_generation(pid))));
            decisions[l] = Some(dec);
        }
    }
    if !any_gpu_route {
        for l in 0..num_layers {
            let Some(lru) = rt.slots[id].layer(l) else { continue };
            reqs.extend(page_ids.iter().copied().filter(|&pid| !lru.is_resident(pid))
                .map(|pid| (l, pid, pool.block_generation(pid)))
                .filter(|&(l, pid, generation)| rt.arena.has_page(l, pid, generation))
                .take(rt.cfg.kappa));
        }
    }
    rt.step_id = rt.step_id.wrapping_add(1);
    rt.arena.dispatch_slot_prefetch(id, rt.step_id, reqs);
    rt.scratch[id].pending = Some(PendingSpillStep {
        step_id: rt.step_id, page_ids: page_ids.to_vec(), decisions,
    });
    Ok(())
}

/// Record completed page movements and queue reads for the next decode step.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn commit_paged_spill_step(
    paged: &mut PagedEngineState,
    slot_id: usize,
    seq: &PagedSeq,
    route_layers: Option<&[Option<PagedSpillRouteLayer>]>,
    top_k: usize,
    is_prefill: bool,
    act: &ActiveJob,
    sched: &SharedScheduler,
) {
    if act.job.cache.escalate_exact { return; }
    let Some(rt) = paged.spill.as_mut() else { return };
    if is_prefill {
        rt.cancel_slot_prefetch(slot_id);
    }
    let Some(slot) = rt.slots.get_mut(slot_id) else { return };
    let total_blocks = paged_sealed::complete(seq.len());
    let page_ids = &seq.blocks()[..total_blocks.min(seq.blocks().len())];
    if page_ids.is_empty() {
        slot.retain_pages(&[]);
        return;
    }
    let num_layers = paged.pool.layers();
    let mut evicted = Vec::new();
    for l in 0..num_layers {
        if let Some(lru) = slot.layer_mut(l) {
            lru.retain_pages(page_ids);
            for &pid in page_ids {
                let blk_gen = paged.pool.block_generation(pid);
                if !lru.is_resident(pid) && !rt.arena.has_page(l, pid, blk_gen) {
                    evicted.extend(lru.insert_resident(pid).into_iter().map(|ev_pid| (l, ev_pid)));
                }
            }
        }
    }
    let mut counts = std::mem::take(&mut rt.scratch[slot_id].counts);
    let _ = spill_evicted_pages(&paged.pool, rt, page_ids, evicted, &mut counts);
    if !is_prefill {
        let _ = dispatch_next_step(&paged.pool, rt, slot_id, page_ids, route_layers);
    }

    let SpillStepCounts { page_ins, page_outs, transcoded } = counts;
    let live_bytes = rt.arena.live_bytes();
    if page_ins > 0 || page_outs > 0 || live_bytes > 0 {
        let res_count = rt.slots[slot_id]
            .layer(0)
            .map_or(total_blocks, |l| l.resident_pages().len().min(total_blocks));
        let cold = total_blocks.saturating_sub(res_count);
        let mass = cold as f32 / total_blocks.max(1) as f32;
        let churn = ((page_ins + page_outs) as usize).div_ceil(num_layers.max(1)) as u32;
        let k = if top_k > 0 { top_k.min(total_blocks) } else { total_blocks };
        if let Some(sp) = act.job.cache.kv_spill.as_ref() {
            sp.record(SpillTelemetry { reason: "kv_spill", mass, churn, top_k: k, total_blocks });
        }
        sched.metrics.record_kv_spill_event();
        sched.metrics.record_kv_spill_pages(page_ins, page_outs, transcoded, live_bytes as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant};
    use crate::{Dtype, ExecMode};

    #[test]
    fn spill_routes_reject_missing_full_backing_before_encoding() -> Result<()> {
        let mut model = crate::serve::disk_cache::tests::tiny_gqa_model_64();
        model.device = Device::Gpu;
        model.exec_mode = ExecMode::Fast;
        let cfg = KvCacheConfig {
            quant: Some(KvQuant::SealedTq4),
            store_dtype: Some(Dtype::BF16),
            dyadic_sparse: Some(DyadicSparseConfig::new(1)),
            ..KvCacheConfig::default()
        };
        let spill = crate::serve::spill_arena::KvSpillConfig { gpu_pages: Some(8), ..Default::default() };
        let mut paged = PagedEngineState::new(&model, cfg, 1, 512, Some(8), None, &spill, None)?;
        assert!(paged.pool.has_sparse_metadata());
        assert!(paged.pool.has_full_sealed_gpu_backing());
        paged.pool.set_full_sealed_gpu_backing_for_test(false);
        assert!(matches!(build_spill_routes(&mut paged, &[0], &[145], &[1], &[false], 1),
            Err(Error::Internal(message)) if message == "capped KV spill admissions require full sealed GPU backing"));
        assert!(build_spill_routes(&mut paged, &[0], &[145], &[1], &[false], 0)?.is_none());
        assert!(paged.spill.as_ref().is_some_and(|rt| rt.scratch[0].routes.is_empty()));

        paged.pool.set_full_sealed_gpu_backing_for_test(true);
        assert!(build_spill_routes(&mut paged, &[0], &[145], &[1], &[false], 1)?.is_some());
        Ok(())
    }
}
