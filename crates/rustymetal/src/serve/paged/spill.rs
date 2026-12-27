//! Live tiered sealed-page spilling glue for `rustymetal serve --paged-kv`:
//! builds per-layer GPU LRU routing buffers, spills evicted `(layer, page_id)` payloads via
//! `SpillArena::spill_page` (with `V4->V2` transcoding), executes async step-barrier prefetch &
//! stride-aware GPU fault-in upload, and emits real telemetry + Prometheus counters.

use super::PagedEngineState;
use crate::kvcache::pool::PagedSpillRouteLayer;
use crate::kvcache::tq4::paged_sealed::{self, lru_dual::DualStepDecision};
use crate::kvcache::PagedSeq;
use crate::serve::ctx_shift::SpillTelemetry;
use crate::serve::engine::SharedScheduler;
use crate::serve::radix::ActiveJob;
use crate::serve::spill_arena::{PagedSpillRuntime, SealedPagePayload};
use crate::{Array, Device, Result};

/// Build per-(slot, layer) GPU LRU routing buffers when spilling & sparse paged KV are active.
pub(crate) fn build_spill_routes(
    paged: &PagedEngineState,
    slot_ids: &[usize],
    seq_lens: &[usize],
    token_counts: &[usize],
    bypass_sparse: &[bool],
    top_k: usize,
) -> Result<Option<Vec<Vec<Option<PagedSpillRouteLayer>>>>> {
    let Some(rt) = paged.spill.as_ref() else { return Ok(None) };
    if top_k == 0 || !paged.pool.has_sparse_metadata() {
        return Ok(None);
    }
    let layers = paged.pool.layers();
    let hkv = paged.pool.hkv();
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
        any = true;
        let mut per_layer = Vec::with_capacity(layers);
        for l in 0..layers {
            let Some(lru) = rt.slots.get(slot_id).and_then(|sl| sl.layer(l)) else {
                per_layer.push(None);
                continue;
            };
            let bm = lru.residency_bitmap(paged.num_blocks);
            let residency_bitmap = Array::from_indices(&bm, &[bm.len()], Device::Gpu)?;
            let lambda_per_layer = Array::from_slice(&[lru.lambda()], &[1], Device::Gpu)?;
            let selected_out = Array::from_indices(&vec![u32::MAX; hkv * top_k], &[hkv, top_k], Device::Gpu)?;
            let deferred_out = Array::from_indices(&vec![u32::MAX; hkv * kappa], &[hkv, kappa], Device::Gpu)?;
            per_layer.push(Some(PagedSpillRouteLayer {
                residency_bitmap,
                lambda_per_layer,
                kappa,
                selected_out,
                deferred_out,
            }));
        }
        out.push(per_layer);
    }
    Ok(any.then_some(out))
}

fn spill_evicted_page(
    pool: &crate::kvcache::PagedKvPool,
    rt: &PagedSpillRuntime,
    live_pages: &[u32],
    layer: usize,
    ev_pid: u32,
    page_outs: &mut u64,
    transcoded: &mut u64,
) {
    if !live_pages.contains(&ev_pid) {
        return;
    }
    let _pin = rt.pins.pin(layer, ev_pid);
    let blk_gen = pool.block_generation(ev_pid);
    if let Ok(raw) = pool.extract_sealed_page(layer, ev_pid) {
        let payload: SealedPagePayload = raw.into();
        if let Ok((_, _, did_tr)) = rt.arena.spill_page(layer, ev_pid, blk_gen, &payload) {
            *page_outs += 1;
            *transcoded += u64::from(did_tr);
        }
    }
}

/// Commit real LRU state, spill evicted pages to `SpillArena`, execute async step-barrier
/// prefetch & stride-aware GPU fault-in upload, and record real telemetry + Prometheus counters.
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
    if act.job.cache.escalate_exact {
        return;
    }
    let Some(rt) = paged.spill.as_mut() else { return };
    let total_blocks = paged_sealed::complete(seq.len());
    if slot_id >= rt.slots.len() {
        return;
    }
    if total_blocks == 0 {
        rt.slots[slot_id].retain_pages(&[]);
        return;
    }
    let page_ids = &seq.blocks()[..total_blocks.min(seq.blocks().len())];
    let num_layers = paged.pool.layers();
    rt.step_id = rt.step_id.wrapping_add(1);
    let step_id = rt.step_id;
    let (mut page_ins, mut page_outs, mut transcoded) = (0u64, 0u64, 0u64);

    // 1. Prune orphaned resident IDs, insert newly sealed pages, and spill evicted excess pages.
    for l in 0..num_layers {
        let mut evicted_all = Vec::new();
        if let Some(lru) = rt.slots[slot_id].layer_mut(l) {
            lru.retain_pages(page_ids);
            for &pid in page_ids {
                let blk_gen = paged.pool.block_generation(pid);
                if !lru.is_resident(pid) && !rt.arena.has_page(l, pid, blk_gen) {
                    evicted_all.extend(lru.insert_resident(pid));
                }
            }
        }
        for ev_pid in evicted_all {
            spill_evicted_page(&paged.pool, rt, page_ids, l, ev_pid, &mut page_outs, &mut transcoded);
        }
    }

    // 2. Decode step: collect GPU LRU routing decisions or dense cold-page prefetches, await step barrier.
    if !is_prefill {
        let mut decisions: Vec<Option<DualStepDecision>> = vec![None; num_layers];
        let mut prefetch_reqs: Vec<(usize, u32, u32)> = Vec::new();
        let mut pin_guards = Vec::new();
        let mut any_gpu_route = false;

        if let Some(layers) = route_layers {
            for (l, rl_opt) in layers.iter().enumerate().take(num_layers) {
                let Some(rl) = rl_opt else { continue };
                let Ok(sel_bits) = rl.selected_out.to_bits() else { continue };
                if !sel_bits.iter().any(|&x| x != u32::MAX) {
                    continue;
                }
                any_gpu_route = true;
                let def_bits = rl.deferred_out.to_bits().unwrap_or_default();
                let Some(lru) = rt.slots[slot_id].layer(l) else { continue };
                let dec = lru.decision_from_gpu(page_ids, &sel_bits, &def_bits);
                for &pid in dec.cold_faults.iter().chain(&dec.deferred_prefetch) {
                    pin_guards.push(rt.pins.pin(l, pid));
                    prefetch_reqs.push((l, pid, paged.pool.block_generation(pid)));
                }
                decisions[l] = Some(dec);
            }
        }

        if !any_gpu_route {
            let kappa = rt.cfg.kappa;
            for l in 0..num_layers {
                let Some(lru) = rt.slots[slot_id].layer(l) else { continue };
                let mut picked = 0usize;
                for &pid in page_ids {
                    let blk_gen = paged.pool.block_generation(pid);
                    if !lru.is_resident(pid) && rt.arena.has_page(l, pid, blk_gen) {
                        pin_guards.push(rt.pins.pin(l, pid));
                        prefetch_reqs.push((l, pid, blk_gen));
                        picked += 1;
                        if picked == kappa {
                            break;
                        }
                    }
                }
            }
        }

        rt.arena.dispatch_prefetch(step_id, prefetch_reqs);
        let staged = rt.arena.await_step_barrier(step_id);
        let mut committed_by_layer: Vec<Vec<u32>> = vec![Vec::new(); num_layers];
        for st in staged {
            if st.layer < num_layers
                && paged.pool.upload_sealed_page(st.layer, st.page_id, st.v_width, &st.payload).is_ok()
            {
                page_ins += 1;
                committed_by_layer[st.layer].push(st.page_id);
            }
        }
        drop(pin_guards);

        for (l, dec_opt) in decisions.into_iter().enumerate() {
            let mut evicted_all = Vec::new();
            if let Some(dec) = dec_opt {
                if let Some(lru) = rt.slots[slot_id].layer_mut(l) {
                    evicted_all.extend(lru.commit_step_barrier(page_ids, &dec, &committed_by_layer[l]));
                }
            } else if !committed_by_layer[l].is_empty()
                && let Some(lru) = rt.slots[slot_id].layer_mut(l)
            {
                for &pid in &committed_by_layer[l] {
                    evicted_all.extend(lru.insert_resident(pid));
                }
            }
            for ev_pid in evicted_all {
                spill_evicted_page(&paged.pool, rt, page_ids, l, ev_pid, &mut page_outs, &mut transcoded);
            }
        }
        let _ = paged.pool.flush_sealed_page_flags();
    }

    // 3. Emit real telemetry & Prometheus counters when spilling occurred or arena holds live bytes.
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
