//! Ragged `B > 1` batched decode + optional piggyback prefill for `rustymetal serve --paged-kv`.
//!
//! Partitions ready decoding slots by [`SlotLora`], runs 2-tier LRU reclamation before every
//! batch, isolates overcommit exhaustion to the single offending slot (HTTP `503`), and executes
//! strictly via [`LlamaModel::forward_batch_tokens_paged`].

use super::step::{
    complete_paged_slot, fail_paged_slot_error, fail_paged_slot_with_code,
    finish_paged_prefill_chunk,
};
use super::{PagedEngineState, ensure_free_blocks_for_step, late_bind_paged_radix_prefix};
use crate::grammar::VocabByteTrie;
use crate::kvcache::{PagedSeq, pool::POOL_EXHAUSTED_PREFIX};
use crate::serve::batch_prefill::{PiggybackPrefill, PrefillOutcome};
use crate::serve::batch_sample::{parallel_pre_sample, pre_batch_gpu_sample, sample_for_slot};
use crate::serve::batch_step::MAX_DECODE_BATCH;
use crate::serve::engine::tick::{EngineCtx, EngineState};
use crate::serve::engine::pick_next_prefill_slot;
use crate::serve::lora_set::SlotLora;
use crate::serve::radix::{EngineSlot, emit_verified_token, next_prefill_end};
use crate::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

struct PagedReadySlot {
    idx: usize,
    sampled: u32,
    forced_run: Vec<u32>,
}

struct PagedChunkPlan {
    idx: usize,
    tokens: Vec<u32>,
    prefill: Option<(usize, usize)>,
}

fn same_slot_lora(a: &SlotLora, b: &SlotLora) -> bool {
    match (&a.adapter, &b.adapter) {
        (None, None) => true,
        (Some(x), Some(y)) => std::sync::Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn partition_plan_indices(
    plans: &[PagedChunkPlan],
    slots: &[EngineSlot],
    plan_positions: &[usize],
) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &pi in plan_positions {
        let lora = &slots[plans[pi].idx].lora;
        match groups
            .iter_mut()
            .find(|g| same_slot_lora(&slots[plans[g[0]].idx].lora, lora))
        {
            Some(g) => g.push(pi),
            None => groups.push(vec![pi]),
        }
    }
    groups
}

fn collect_mut_paged_seqs<'a>(
    slots: &'a mut [EngineSlot],
    indices: &[usize],
) -> Result<Vec<&'a mut PagedSeq>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal(
                "paged batch slot indices not strictly sorted".into(),
            ));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("paged batch empty tail".into()))?;
        out.push(head.cache.require_paged_mut()?);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}

/// Select at most one eligible prefilling paged slot to piggyback onto the active decode batch.
#[allow(clippy::too_many_arguments)]
fn select_paged_piggyback(
    ctx: &EngineCtx<'_>,
    paged: &mut PagedEngineState,
    clock: u64,
    pending_queue: usize,
    active_decode_rows: usize,
    any_active_stream_decode: bool,
    slots: &mut [EngineSlot],
    fallback_slots: &mut Vec<usize>,
) -> Option<PiggybackPrefill> {
    let chosen = pick_next_prefill_slot(fallback_slots.iter().filter_map(|&idx| {
        let slot = &slots[idx];
        let act = slot.active.as_ref()?;
        if act.job.needs_slot_step() {
            return None;
        }
        let rem = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
        Some((idx, rem, act.started_at, slot.id))
    }))?;
    let total_slots = slots.len();
    let (mut active_slots, mut any_non_stream, mut any_long_prompt) = (0usize, false, false);
    for s in slots.iter() {
        if let Some(a) = s.active.as_ref() {
            active_slots += 1;
            any_non_stream |= !a.job.stream;
            any_long_prompt |= a.job.prompt_tokens.len() > 2048;
        }
    }
    let slot = &mut slots[chosen];
    let mut act = slot.active.take()?;
    late_bind_paged_radix_prefix(paged, clock, slot, &mut act, ctx.allow_prefix_reuse, None);
    let prompt_len = act.job.prompt_tokens.len();
    let start = act.prefill_pos;
    if start >= prompt_len {
        slot.active = Some(act);
        return None;
    }
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_tick(
        true,
        pending_queue,
        active_slots,
        total_slots,
        any_non_stream,
        any_long_prompt,
        active_decode_rows,
        any_active_stream_decode,
        None,
    );
    let swa_cap = paged.pool.max_swa_append_tokens();
    let step_prefill_chunk = swa_cap.map_or(step_prefill_chunk, |cap| step_prefill_chunk.min(cap).max(1));
    let anchors = [
        act.sys_anchor_at,
        act.shared_anchor_at,
        act.body_anchor_at,
        act.prompt_anchor_at,
    ];
    let end = next_prefill_end(start, step_prefill_chunk, prompt_len, &anchors);
    let ceil = ctx
        .chunk_policy
        .prefill_chunk
        .min(ctx.chunk_policy.mem_ceiling);
    let ceil = swa_cap.map_or(ceil, |cap| ceil.min(cap).max(1));
    let uncapped_end = next_prefill_end(start, ceil, prompt_len, &anchors);
    let tile_capped = ctx.chunk_policy.uses_tile_slack(true) && end < uncapped_end;
    if end <= start {
        slot.active = Some(act);
        return None;
    }
    let tokens = act.job.prompt_tokens[start..end].to_vec();
    slot.active = Some(act);
    fallback_slots.retain(|&i| i != chosen);
    Some(PiggybackPrefill { idx: chosen, start, end, tokens, tile_capped })
}

/// Choose the single offending slot in `group` to abort with HTTP 503 under overcommit exhaustion:
/// prefer piggyback prefill if present, else highest individual block need, tie-break newest
/// `started_at` then highest `slot.id`.
fn pick_offending_slot(
    paged: &PagedEngineState,
    slots: &[EngineSlot],
    group: &[&PagedChunkPlan],
) -> usize {
    let mut best = 0usize;
    let mut best_key: Option<(bool, usize, Instant, usize)> = None;
    for (pos, p) in group.iter().enumerate() {
        let is_prefill = p.prefill.is_some();
        let ind_need = slots[p.idx]
            .cache
            .as_paged()
            .map_or(0, |s| paged.pool.blocks_needed_for_append(&[s], &[p.tokens.len()]));
        let started = slots[p.idx]
            .active
            .as_ref()
            .map_or_else(Instant::now, |a| a.started_at);
        let key = (is_prefill, ind_need, started, p.idx);
        if best_key.is_none_or(|bk| key > bk) {
            best_key = Some(key);
            best = pos;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn run_paged_decode_chunk(
    ctx: &EngineCtx<'_>,
    vocab_trie: Option<&VocabByteTrie>,
    paged: &mut PagedEngineState,
    clock: &mut u64,
    slots: &mut [EngineSlot],
    graph_exec: &mut crate::eval::cuda_graph::DecodeGraphExecutor,
    chunk: &[PagedReadySlot],
    piggyback: Option<PiggybackPrefill>,
) {
    let mut plans: Vec<PagedChunkPlan> = Vec::with_capacity(chunk.len() + 1);
    for item in chunk {
        if !item.forced_run.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + item.forced_run.len());
            batch_in.push(item.sampled);
            let mut finished = false;
            let mut failed_err: Option<Error> = None;
            {
                let Some(act) = slots[item.idx].active.as_mut() else {
                    continue;
                };
                let prompt_len = act.job.prompt_tokens.len();
                for &ftok in &item.forced_run {
                    act.record_forced_run_token();
                    match emit_verified_token(
                        ctx.tok,
                        &ctx.stop_ids,
                        vocab_trie,
                        prompt_len,
                        act,
                        ftok,
                        Some(&ctx.sched.metrics),
                    ) {
                        Ok(true) => {
                            finished = true;
                            break;
                        }
                        Ok(false) => batch_in.push(ftok),
                        Err(e) => {
                            failed_err = Some(e);
                            break;
                        }
                    }
                }
            }
            if let Some(e) = failed_err {
                if let Some(act) = slots[item.idx].active.take() {
                    fail_paged_slot_error(
                        ctx.sched,
                        paged,
                        &mut slots[item.idx],
                        act.job.req_id,
                        &act.job.tx,
                        &e,
                    );
                }
                continue;
            }
            if finished {
                if let Some(mut act) = slots[item.idx].active.take() {
                    complete_paged_slot(ctx, paged, clock, &mut slots[item.idx], &mut act);
                }
                continue;
            }
            plans.push(PagedChunkPlan { idx: item.idx, tokens: batch_in, prefill: None });
            continue;
        }
        if slots[item.idx].active.is_some() {
            plans.push(PagedChunkPlan {
                idx: item.idx,
                tokens: vec![item.sampled],
                prefill: None,
            });
        }
    }
    let (pb_tokens, pb_tile_capped) = piggyback
        .as_ref()
        .map_or((0usize, false), |pb| (pb.tokens.len(), pb.tile_capped));
    if let Some(pb) = piggyback {
        plans.push(PagedChunkPlan {
            idx: pb.idx,
            tokens: pb.tokens,
            prefill: Some((pb.start, pb.end)),
        });
    }
    plans.sort_unstable_by_key(|p| p.idx);
    if plans.is_empty() {
        return;
    }

    ctx.sched.metrics.inc_decode();
    if pb_tokens > 0 {
        ctx.sched
            .metrics
            .record_piggyback(pb_tokens as u64, pb_tile_capped);
    }

    let step_slots: Vec<_> = plans.iter().map(|plan| &slots[plan.idx]).collect();
    let step_tokens: Vec<_> = plans.iter().map(|plan| plan.tokens.as_slice()).collect();
    let use_bank = match ctx.sched.lora.can_pack_decode(ctx.model, &step_slots, &step_tokens) {
        Ok(eligible) => eligible && plans.iter().all(|plan| plan.prefill.is_none()),
        Err(error) => {
            for plan in &plans {
                let slot = &mut slots[plan.idx];
                if let Some(act) = slot.active.take() {
                    fail_paged_slot_error(ctx.sched, paged, slot, act.job.req_id, &act.job.tx, &error);
                }
            }
            return;
        }
    };
    let plan_positions: Vec<_> = (0..plans.len()).collect();
    let mut groups: VecDeque<_> = if use_bank {
        VecDeque::from([(plan_positions, true)])
    } else {
        partition_plan_indices(&plans, slots, &plan_positions)
            .into_iter()
            .map(|group| (group, false))
            .collect()
    };

    *clock += 1;
    let step_clock = *clock;

    while let Some((mut g, mut group_uses_bank)) = groups.pop_front() {
        // 2-tier LRU reclamation + single-offending-slot isolation under overcommit.
        let initial_len = g.len();
        let indices = loop {
            if g.is_empty() {
                break Vec::new();
            }
            let idxs: Vec<usize> = g.iter().map(|&pi| plans[pi].idx).collect();
            let cnts: Vec<usize> = g.iter().map(|&pi| plans[pi].tokens.len()).collect();
            match ensure_free_blocks_for_step(paged, slots, &idxs, &cnts, ctx.sched) {
                Ok(()) => break idxs,
                Err((need, free)) => {
                    let group_plans: Vec<&PagedChunkPlan> = g.iter().map(|&pi| &plans[pi]).collect();
                    let victim_pos = pick_offending_slot(paged, slots, &group_plans);
                    let victim_pi = g.remove(victim_pos);
                    let v_idx = plans[victim_pi].idx;
                    let msg = format!("{POOL_EXHAUSTED_PREFIX} (need {need} blocks, {free} free)");
                    if let Some(act) = slots[v_idx].active.take() {
                        fail_paged_slot_with_code(
                            ctx.sched,
                            paged,
                            &mut slots[v_idx],
                            act.job.req_id,
                            &act.job.tx,
                            503,
                            &msg,
                        );
                    }
                }
            }
        };
        if indices.is_empty() {
            continue;
        }
        let tok_slices: Vec<&[u32]> = g.iter().map(|&pi| plans[pi].tokens.as_slice()).collect();
        if group_uses_bank && g.len() < initial_len {
            // The surviving row counts can change the legacy GGUF activation schedules.
            let step_slots: Vec<_> = indices.iter().map(|&idx| &slots[idx]).collect();
            match ctx.sched.lora.can_pack_decode(ctx.model, &step_slots, &tok_slices) {
                Ok(true) => {}
                Ok(false) => {
                    let sub_groups = partition_plan_indices(&plans, slots, &g);
                    if sub_groups.len() == 1 {
                        group_uses_bank = false;
                    } else {
                        for group in sub_groups.into_iter().rev() {
                            groups.push_front((group, false));
                        }
                        continue;
                    }
                }
                Err(e) => {
                    for &idx in &indices {
                        if let Some(act) = slots[idx].active.take() {
                            fail_paged_slot_error(ctx.sched, paged, &mut slots[idx], act.job.req_id, &act.job.tx, &e);
                        }
                    }
                    continue;
                }
            }
        }
        let all_rows = vec![false; g.len()];
        let top_k = ctx.kv_cfg.dyadic_sparse.map_or(0, |s| s.top_k);
        let slot_ids: Vec<usize> = indices.iter().map(|&i| slots[i].id).collect();
        let seq_lens: Vec<usize> = indices.iter().map(|&i| slots[i].cache.len()).collect();
        let tok_counts: Vec<usize> = tok_slices.iter().map(|s| s.len()).collect();
        let bypass_sparse: Vec<bool> = indices
            .iter()
            .map(|&i| slots[i].active.as_ref().is_some_and(|a| a.job.cache.escalate_exact))
            .collect();
        let spill_routes = match super::spill::build_spill_routes(
            paged,
            &slot_ids,
            &seq_lens,
            &tok_counts,
            &bypass_sparse,
            top_k,
        ) {
            Ok(r) => r,
            Err(e) => {
                for &idx in &indices {
                    if let Some(act) = slots[idx].active.take() {
                        fail_paged_slot_error(ctx.sched, paged, &mut slots[idx], act.job.req_id, &act.job.tx, &e);
                    }
                }
                continue;
            }
        };
        let group_has_prefill = g.iter().any(|&pi| plans[pi].prefill.is_some());
        let fwd_res = match crate::serve::graph_decode::try_paged_graph_decode(
            ctx.model,
            ctx.sched,
            graph_exec,
            paged,
            slots,
            &indices,
            &tok_slices,
            &all_rows,
            &bypass_sparse,
            spill_routes.as_deref(),
            group_uses_bank,
            group_has_prefill,
        ) {
            Ok(Some(captured)) => Ok(captured),
            Err(e) => Err(e),
            Ok(None) => (|| {
                let step_slots: Vec<_> = indices.iter().map(|&idx| &slots[idx]).collect();
                let bank = if group_uses_bank {
                    Some(ctx.sched.lora.packed_decode_guard(
                        ctx.model, &step_slots, &tok_slices, Some(paged.pool.block_size()),
                    )?)
                } else {
                    None
                };
                let _legacy = bank.is_none().then(|| step_slots[0].lora.override_guard());
                let mut seqs = collect_mut_paged_seqs(slots, &indices)?;
                ctx.model.forward_batch_tokens_paged_with_opts(
                    &mut paged.pool,
                    &mut seqs,
                    &tok_slices,
                    &all_rows,
                    Some(&bypass_sparse),
                    spill_routes.as_deref(),
                )
            })(),
        };
        let per_slot_logits = match fwd_res {
            Ok(v) => v,
            Err(e) => {
                for &idx in &indices {
                    if let Some(act) = slots[idx].active.take() {
                        fail_paged_slot_error(
                            ctx.sched,
                            paged,
                            &mut slots[idx],
                            act.job.req_id,
                            &act.job.tx,
                            &e,
                        );
                    }
                }
                continue;
            }
        };
        for (pos, (&pi, logits)) in g.iter().zip(per_slot_logits).enumerate() {
            let p = &plans[pi];
            let slot = &mut slots[p.idx];
            if let Some((_, pend)) = p.prefill {
                let Some(mut act) = slot.active.take() else {
                    continue;
                };
                let outcome = finish_paged_prefill_chunk(
                    slot,
                    &mut act,
                    pend,
                    logits,
                    ctx.allow_prefix_reuse,
                    paged,
                    step_clock,
                    Some(ctx.sched),
                );
                match outcome {
                    PrefillOutcome::DoneMaxNewZero => {
                        complete_paged_slot(ctx, paged, clock, slot, &mut act);
                    }
                    PrefillOutcome::Intermediate | PrefillOutcome::ReadyToDecode => {
                        slot.active = Some(act);
                    }
                }
            } else {
                slot.cached_tokens.extend_from_slice(&p.tokens);
                let cached_len = slot.cached_tokens.len();
                if let Some(act) = slot.active.as_mut() {
                    if let Some(seq) = slot.cache.as_paged() {
                        let layers = spill_routes.as_ref().and_then(|v| v.get(pos)).map(Vec::as_slice);
                        super::spill::commit_paged_spill_step(paged, slot.id, seq, layers, top_k, false, act, ctx.sched);
                    }
                    act.next_logits = Some(logits);
                    ctx.sched.update_slot(
                        slot.id,
                        true,
                        Some(act.job.req_id),
                        cached_len,
                        act.completion_tokens,
                    );
                }
            }
        }
    }
}

fn route_to_fallback(
    slots: &mut [EngineSlot],
    items: &[PagedReadySlot],
    fallback: &mut Vec<usize>,
) {
    for item in items {
        if let Some(act) = slots[item.idx].active.as_mut() {
            act.pending_token = Some(item.sampled);
        }
        fallback.push(item.idx);
    }
}

/// Ragged `B > 1` batched decode + optional piggyback prefill pass for `--paged-kv`.
pub(in crate::serve) fn step_ready_decode_batch_paged(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    allow_piggyback: bool,
) -> (Vec<usize>, bool) {
    let Some(paged) = st.paged.as_mut() else {
        return (Vec::new(), false);
    };
    // 1. Cancellation pass across all active slots.
    for slot in st.slots.iter_mut() {
        if slot
            .active
            .as_ref()
            .is_some_and(|a| a.job.cancelled.load(Ordering::Relaxed))
            && let Some(act) = slot.active.take()
        {
            super::step::cancel_paged_slot(ctx, paged, &mut st.clock, slot, &act);
        }
    }

    // 2. Pre-forward sample & partition pass.
    let pre_sampled = pre_batch_gpu_sample(&st.slots);
    let mut cpu_pre =
        parallel_pre_sample(ctx.tok, st.vocab_trie.as_ref(), &mut st.slots, &pre_sampled);
    let mut fallback_slots = Vec::new();
    let mut ready_decode: Vec<PagedReadySlot> = Vec::new();
    for idx in 0..st.slots.len() {
        let Some(mut act) = st.slots[idx].active.take() else {
            continue;
        };
        if act.job.needs_slot_step() || act.prefill_pos < act.job.prompt_tokens.len() {
            st.slots[idx].active = Some(act);
            fallback_slots.push(idx);
            continue;
        }
        let pre_tok = match cpu_pre[idx].take() {
            Some(Ok(t)) => Some(t),
            Some(Err(e)) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                continue;
            }
            None => pre_sampled[idx],
        };
        let sampled = match sample_for_slot(
            ctx.tok,
            &ctx.stop_ids,
            st.vocab_trie.as_ref(),
            &st.slots[idx],
            &mut act,
            pre_tok,
            Some(&ctx.sched.metrics),
        ) {
            Ok(None) => {
                complete_paged_slot(ctx, paged, &mut st.clock, &mut st.slots[idx], &mut act);
                continue;
            }
            Ok(Some(s)) => s,
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                continue;
            }
        };
        let mut rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
        if let Some(cap) = paged.pool.max_swa_append_tokens() {
            rem_budget = rem_budget.min(cap.saturating_sub(1));
        }
        let capture_active = crate::serve::graph_decode::loop_guard_capture_eligible(
            ctx.model,
            1,
            false,
            false,
            !st.slots[idx].lora.is_additive_or_none() || st.slots[idx].lora.key.lowrank().is_some(),
            act.is_eager_close_latched(),
            act.pending_forced_close_len(),
        );
        let forced_run = match act.forced_run_with_capture(st.vocab_trie.as_ref(), rem_budget, capture_active) {
            Ok(run) => run,
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                continue;
            }
        };
        st.slots[idx].active = Some(act);
        ready_decode.push(PagedReadySlot { idx, sampled, forced_run });
    }

    // 3. Optional piggyback prefill.
    let piggyback = if allow_piggyback && !ready_decode.is_empty() {
        let take = ready_decode.len().min(MAX_DECODE_BATCH - 1);
        let active_decode_rows: usize = ready_decode[..take]
            .iter()
            .map(|r| 1 + r.forced_run.len())
            .sum();
        let any_active_stream_decode = ready_decode
            .iter()
            .any(|r| st.slots[r.idx].active.as_ref().is_some_and(|a| a.job.stream));
        select_paged_piggyback(
            ctx,
            paged,
            st.clock,
            ctx.sched.pending_len(),
            active_decode_rows,
            any_active_stream_decode,
            &mut st.slots,
            &mut fallback_slots,
        )
    } else {
        None
    };

    if ready_decode.len() + usize::from(piggyback.is_some()) < 2 {
        route_to_fallback(&mut st.slots, &ready_decode, &mut fallback_slots);
        fallback_slots.sort_unstable();
        return (fallback_slots, false);
    }

    // 4. Execute ragged paged chunks of MAX_DECODE_BATCH.
    let mut prefill_stepped = false;
    let mut decode_slice = ready_decode.as_slice();
    if let Some(pb) = piggyback {
        prefill_stepped = true;
        let take = decode_slice.len().min(MAX_DECODE_BATCH - 1);
        let (first, rest) = decode_slice.split_at(take);
        decode_slice = rest;
        run_paged_decode_chunk(
            ctx,
            st.vocab_trie.as_ref(),
            paged,
            &mut st.clock,
            &mut st.slots,
            &mut st.graph_exec,
            first,
            Some(pb),
        );
    }
    for chunk in decode_slice.chunks(MAX_DECODE_BATCH) {
        if chunk.len() < 2 {
            route_to_fallback(&mut st.slots, chunk, &mut fallback_slots);
            continue;
        }
        run_paged_decode_chunk(
            ctx,
            st.vocab_trie.as_ref(),
            paged,
            &mut st.clock,
            &mut st.slots,
            &mut st.graph_exec,
            chunk,
            None,
        );
    }
    fallback_slots.sort_unstable();
    (fallback_slots, prefill_stepped)
}
