//! Cooperative `B > 1` ragged batched decode step for [`super::engine::run_engine_loop`].
//!
//! Partitions active serving slots into ragged `B > 1` batched multi-token forward passes
//! (`LlamaModel::forward_batch_tokens`, up to [`MAX_DECODE_BATCH`] slots sharing ONE weight read and
//! ONE [`crate::eval`]) — keeping grammar forced-token runs and MTP verification inside the same
//! batch. Qwen4 drafts and syncs with `propose_draft_batch` / `populate_state_only_batch`. DeepSeek2
//! and Glm5Next call per-slot `propose_draft_with_grammar` / `populate_state_only`.

use super::batch_prefill::{complete_slot, fail_slot};
use super::batch_sample::sample_for_slot;
use super::engine::tick::EngineCtx;
use super::radix::{
    EngineSlot, RadixPrefixCache, cancel_active_slot, capture_slot_checkpoint,
    emit_verified_token, flush_pending_mtp,
};
use crate::grammar::VocabByteTrie;
use crate::mtp::MtpHeadRef;
use crate::nn::KvCache;
use crate::{Array, Error, Result};
use std::sync::atomic::Ordering;

mod mtp_depth;
mod mtp_heads;

/// Maximum slots folded into one ragged batched decode forward pass (matches
/// `MAX_GDN_BATCH = 16` and `MAX_FLASH_DECODE_BATCH = 16` so `--slots 8..16` share one weight read).
pub(super) const MAX_DECODE_BATCH: usize = 16;

struct ReadySlot {
    idx: usize,
    sampled: u32,
    forced_run: Vec<u32>,
}

struct ChunkSlotPlan {
    idx: usize,
    tokens: Vec<u32>,
    draft_len: usize,
    mtp_anchor_committed: bool,
    base_len: usize,
    prefill: Option<(usize, usize)>,
}

fn collect_mut_caches<'a>(slots: &'a mut [EngineSlot], indices: &[usize]) -> Result<Vec<&'a mut KvCache>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("batch decode slot indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("batch decode empty tail".into()))?;
        out.push(head.cache.require_contiguous_mut()?);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}

fn route_to_fallback(slots: &mut [EngineSlot], items: &[ReadySlot], fallback: &mut Vec<usize>) {
    for item in items {
        if let Some(act) = slots[item.idx].active.as_mut() {
            act.pending_token = Some(item.sampled);
        }
        fallback.push(item.idx);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_decode_chunk(
    ctx: &EngineCtx<'_>, vocab_trie: Option<&VocabByteTrie>, mtp_head: Option<MtpHeadRef<'_>>,
    allow_spec_lookup: bool, mtp_draft_k: usize, active_slots: usize,
    radix: &mut RadixPrefixCache, clock: &mut u64, slots: &mut [EngineSlot],
    graph_exec: &mut crate::eval::cuda_graph::DecodeGraphExecutor,
    chunk: &[ReadySlot], piggyback: Option<super::batch_prefill::PiggybackPrefill>,
    prof: &mut super::batch_profile::BatchStepClock,
) -> Result<()> {
    let (model, tok, stop_ids, sched, spec) = (ctx.model, ctx.tok, ctx.stop_ids.as_slice(), ctx.sched, &ctx.spec);
    let (allow_prefix_reuse, ring_cfg) = (ctx.allow_prefix_reuse, ctx.rewind_ring);
    let (mtp_draft_p_min, mtp_min_accept, pruned_draft_head) =
        (ctx.mtp_draft_p_min, ctx.mtp_min_accept, ctx.pruned_draft_head);
    // 1. Emit any grammar forced-run tokens up front (identical to `radix.rs:487-502`),
    //    and collect per-slot token plans (`forced_run` or candidate MTP / 1-token decode).
    let mut plans: Vec<ChunkSlotPlan> = Vec::with_capacity(chunk.len());
    let mut mtp_plan_pos: Vec<usize> = Vec::new();
    let mut mtp_slot_indices: Vec<usize> = Vec::new();
    let mut mtp_k_per_slot: Vec<usize> = Vec::new();
    let mut mtp_anchors: Vec<u32> = Vec::new();
    let mut mtp_prev_hcs: Vec<Array> = Vec::new();

    for item in chunk {
        let slot = &mut slots[item.idx];
        if !item.forced_run.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + item.forced_run.len());
            batch_in.push(item.sampled);
            let mut finished = false;
            {
                let Some(act) = slot.active.as_mut() else { continue };
                let prompt_len = act.job.prompt_tokens.len();
                for &ftok in &item.forced_run {
                    act.record_forced_run_token();
                    if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, ftok, Some(&sched.metrics))? {
                        finished = true;
                        break;
                    }
                    batch_in.push(ftok);
                }
            }
            if finished {
                flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
                let done_act = slot.active.take();
                if let Some(mut act) = done_act {
                    complete_slot(ctx, radix, clock, slots, item.idx, &mut act);
                }
                continue;
            }
            let base_len = slot.cache.len();
            plans.push(ChunkSlotPlan {
                idx: item.idx,
                tokens: batch_in,
                draft_len: 0,
                mtp_anchor_committed: false,
                base_len,
                prefill: None,
            });
            continue;
        }

        let Some(act) = slot.active.as_ref() else { continue };
        let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
        let max_k = mtp_head.map_or(0, |h| mtp_draft_k.min(h.max_k()).min(spec.cfg.draft_max));
        let can_mtp = act.job.allow_spec() && !act.has_pending_close() && allow_spec_lookup
            && max_k > 0
            && slot.lora.is_additive_or_none()
            && rem_budget > 0
            && slot.mtp_state.as_ref().is_some_and(|ms| ms.len() + 1 == slot.cached_tokens.len())
            && slot.mtp_last_hc.is_some();
        if can_mtp {
            let ctx_len = slot.cached_tokens.len();
            let slot_k = slot.active.as_mut().map_or(0, |act| {
                act.mtp_stats.effective_depth_with_cap(
                    spec.depth_cap(max_k, ctx_len, active_slots), mtp_min_accept, crate::mtp::DEFAULT_MTP_DEPTH_FLOOR,
                )
            });
            let sealed_cap = slot.cache.as_contiguous().and_then(KvCache::max_sealed_verify_draft).unwrap_or(usize::MAX);
            let kd = slot_k.min(rem_budget).min(sealed_cap);
            if kd > 0
                && slot.cache.config_chunk().is_none_or(|c| c > kd)
                && let Some(prev_hc) = slot.mtp_last_hc.clone()
            {
                mtp_plan_pos.push(plans.len());
                mtp_slot_indices.push(item.idx);
                mtp_k_per_slot.push(kd);
                mtp_anchors.push(item.sampled);
                mtp_prev_hcs.push(prev_hc);
            }
        }
        let base_len = slot.cache.len();
        plans.push(ChunkSlotPlan {
            idx: item.idx,
            tokens: vec![item.sampled],
            draft_len: 0,
            mtp_anchor_committed: false,
            base_len,
            prefill: None,
        });
    }
    let (pb_tokens, pb_tile_capped) = piggyback
        .as_ref()
        .map_or((0usize, false), |pb| (pb.tokens.len(), pb.tile_capped));
    if let Some(pb) = piggyback {
        let base_len = slots[pb.idx].cache.len();
        plans.push(ChunkSlotPlan {
            idx: pb.idx,
            tokens: pb.tokens,
            draft_len: 0,
            mtp_anchor_committed: false,
            base_len,
            prefill: Some((pb.start, pb.end)),
        });
        plans.sort_unstable_by_key(|p| p.idx);
    }
    if plans.is_empty() {
        return Ok(());
    }

    // 2. Propose greedy (optionally grammar-constrained) MTP drafts. Qwen4 shares one `blk.N`
    //    weight read per draft step; DeepSeek2 and Glm5Next propose per slot.
    if let Some(mtp) = mtp_head
        && !mtp_slot_indices.is_empty()
    {
        let drafts = mtp_heads::propose_drafts(
            model,
            mtp,
            slots,
            &mtp_slot_indices,
            &mtp_prev_hcs,
            &mtp_anchors,
            &mtp_k_per_slot,
            stop_ids,
            vocab_trie,
            mtp_draft_p_min,
            pruned_draft_head,
        )?;
        for (&ppos, draft) in mtp_plan_pos.iter().zip(drafts) {
            plans[ppos].mtp_anchor_committed = true;
            let max_d = slots[plans[ppos].idx].cache.as_contiguous().and_then(KvCache::max_sealed_verify_draft).unwrap_or(usize::MAX);
            let take = draft.len().min(max_d);
            if take > 0 {
                plans[ppos].draft_len = take;
                plans[ppos].tokens.extend_from_slice(&draft[..take]);
            }
        }
    }
    // 2b. Draft-model / n-gram drafts for plain 1-token decode slots (`serve/spec.rs`).
    // Suppressed on piggyback ticks so `active_decode_rows` stays exact for tile-slack sizing.
    if pb_tokens == 0 && allow_spec_lookup && mtp_head.is_none() && spec.batched_enabled() {
        let pos: Vec<usize> = (0..plans.len())
            .filter(|&i| plans[i].prefill.is_none() && plans[i].tokens.len() == 1 && !plans[i].mtp_anchor_committed
                && slots[plans[i].idx].active.as_ref().is_some_and(|act| act.job.allow_spec() && !act.has_pending_close()))
            .collect();
        let cands: Vec<(usize, u32)> = pos.iter().map(|&i| (plans[i].idx, plans[i].tokens[0])).collect();
        // Draft-model failures are absorbed inside (empty drafts, that request drafts no more); an
        // internal error here only costs this tick's speculation.
        let drafts = super::spec::propose_batch_drafts(spec, stop_ids, vocab_trie, slots, &cands, active_slots)
            .inspect_err(|e| eprintln!("speculative drafting skipped this step: {e}"))
            .unwrap_or_default();
        for (i, mut d) in pos.into_iter().zip(drafts) {
            if let Some(max_d) = slots[plans[i].idx].cache.as_contiguous().and_then(KvCache::max_sealed_verify_draft) {
                d.truncate(max_d);
            }
            plans[i].draft_len = d.len();
            plans[i].tokens.extend(d);
        }
    }
    prof.mark_draft();
    sched.metrics.inc_decode();
    if pb_tokens > 0 {
        sched.metrics.record_piggyback(pb_tokens as u64, pb_tile_capped);
    }
    // 3. Execute ONE ragged multi-token batched forward pass (`forward_batch_tokens_selected`) + ONE `eval`.
    let any_spec = plans.iter().any(|p| p.draft_len > 0);
    let plan_indices: Vec<usize> = plans.iter().map(|p| p.idx).collect();
    let token_slices: Vec<&[u32]> = plans.iter().map(|p| p.tokens.as_slice()).collect();
    let m_tot: usize = token_slices.iter().map(|s| s.len()).sum();
    let all_rows_per_slot: Vec<bool> = plans.iter().map(|p| p.draft_len > 0).collect();
    let verify_rows: Vec<usize> = plans
        .iter()
        .map(|p| if p.draft_len > 0 { p.tokens.len() } else { 0 })
        .collect();
    let has_prefill = plans.iter().any(|p| p.prefill.is_some());
    let all_logits = if let Some(captured) = super::graph_decode::try_contiguous_graph_decode(
        model,
        sched,
        graph_exec,
        slots,
        &plan_indices,
        &token_slices,
        any_spec,
        &all_rows_per_slot,
        has_prefill,
    )? {
        captured
    } else {
        let step_slots: Vec<_> = plan_indices.iter().map(|&i| &slots[i]).collect();
        let bank = if !has_prefill
            && sched.lora.can_pack_decode(model, &step_slots, &token_slices)?
        {
            Some(sched.lora.packed_decode_guard(model, &step_slots, &token_slices, None)?)
        } else {
            None
        };
        let adapters: Vec<_> = step_slots.into_iter().map(|slot| slot.lora.clone()).collect();
        let mut chunk_caches = collect_mut_caches(slots, &plan_indices)?;
        KvCache::try_with_sealed_verify_batch(&mut chunk_caches, &verify_rows, |caches| {
            if bank.is_some() {
                model.forward_batch_tokens_selected(&token_slices, caches, any_spec, &all_rows_per_slot)
            } else {
                super::lora_set::forward_batch_by_adapter(
                    model, &adapters, &token_slices, caches, any_spec, &all_rows_per_slot,
                )
            }
        })?
    };
    let mut batch_hcs: Vec<Option<Array>> = Vec::with_capacity(plans.len());
    for p in &plans {
        batch_hcs.push(slots[p.idx].cache.require_contiguous_mut()?.qwen4_last_res_hc.take());
    }
    let mut prefill_new_hc: Option<(usize, Array)> = None;
    for (pi, p) in plans.iter().enumerate() {
        if let Some((pstart, _)) = p.prefill {
            let ch_hc = batch_hcs[pi].take();
            let last_hc = if spec.sidecar.is_some() {
                super::spec_sidecar::last_hidden(ch_hc, model.config.hidden_size, None)?
            } else {
                super::batch_prefill::advance_prefill_mtp(
                    model, mtp_head, &mut slots[p.idx], pstart, &p.tokens, ch_hc,
                )?
            };
            if let Some(lhc) = last_hc {
                prefill_new_hc = Some((pi, lhc));
            }
        }
    }
    prof.mark_build();
    {
        let mut roots: Vec<&Array> = Vec::new();
        for (p, hc_opt) in plans.iter().zip(&batch_hcs) {
            roots.extend(slots[p.idx].cache.require_contiguous()?.arrays());
            if let Some(ms) = slots[p.idx].mtp_state.as_ref() {
                roots.extend(ms.arrays());
            }
            if let Some(h) = hc_opt {
                roots.push(h);
            }
        }
        if let Some((_, ref lhc)) = prefill_new_hc {
            roots.push(lhc);
        }
        roots.push(&all_logits);
        crate::eval(&roots)?;
    }
    prof.mark_eval();

    // 4. Verify MTP drafts (or commit forced-run / 1-token outputs) and collect all `blk.N`
    //    KV-sync inputs for ONE batched `populate_state_only_batch` call.
    //    Keep `slot.active` intact across `?` calls and defer `complete_slot` until after Step 5
    //    so any error cleanly triggers `fail_slot` on every slot in the chunk.
    let mut sync_slot_indices: Vec<usize> = Vec::new();
    let mut sync_hcs: Vec<Array> = Vec::new();
    let mut sync_tokens: Vec<Vec<u32>> = Vec::new();
    let mut completed_indices: Vec<usize> = Vec::new();
    // Pre-verify all speculative MTP slots concurrently (parallel CPU grammar masking + sampling).
    let mut plan_spans: Vec<(usize, usize)> = Vec::with_capacity(plans.len());
    let mut mtp_verify_items: Vec<(usize, u32, &[u32], Vec<Array>)> = Vec::new();
    let mut mtp_outcome_pos: Vec<Option<usize>> = vec![None; plans.len()];
    let mut row_cursor = 0usize;
    for (pi, p) in plans.iter().enumerate() {
        let n_logit_rows = if p.draft_len > 0 { p.tokens.len() } else { 1 };
        let (lo, hi) = (row_cursor, row_cursor + n_logit_rows);
        row_cursor = hi;
        plan_spans.push((lo, hi));
        if p.draft_len > 0 && slots[p.idx].active.is_some() {
            let draft = &p.tokens[1..];
            let mut rows = Vec::with_capacity(draft.len());
            for i in 0..draft.len() {
                rows.push(all_logits.try_slice(0, lo + i, lo + i + 1)?);
            }
            mtp_outcome_pos[pi] = Some(mtp_verify_items.len());
            mtp_verify_items.push((p.idx, p.tokens[0], draft, rows));
        }
    }
    let mut mtp_outcomes: Vec<Option<Result<super::batch_sample::MtpVerifyOutcome>>> =
        super::batch_sample::verify_mtp_slots(tok, stop_ids, vocab_trie, slots, &mtp_verify_items, Some(&sched.metrics))
            .into_iter()
            .map(Some)
            .collect();

    *clock += 1;
    for ((pi, (p, hc_opt)), &(lo, hi)) in plans.iter().zip(batch_hcs).enumerate().zip(&plan_spans) {
        let m = p.tokens.len();
        let slot = &mut slots[p.idx];

        if let Some((_, pend)) = p.prefill {
            let new_lhc = prefill_new_hc.take_if(|(idx, _)| *idx == pi).map(|(_, a)| a);
            let last_logits = all_logits.try_slice(0, hi - 1, hi)?;
            let Some(mut act) = slot.active.take() else { continue };
            let cache_prompt = act.job.cache_prompt;
            let out = super::batch_prefill::finish_prefill_chunk(
                slot, &mut act, pend, last_logits, new_lhc,
                allow_prefix_reuse, radix, *clock, Some(sched),
            );
            slot.active = Some(act);
            let (outcome, pin_anchor) = out?;
            if pin_anchor || outcome != super::batch_prefill::PrefillOutcome::Intermediate {
                let _ = capture_slot_checkpoint(
                    slots, p.idx, pin_anchor, allow_prefix_reuse, cache_prompt, ring_cfg, *clock, Some(sched),
                );
            }
            if matches!(outcome, super::batch_prefill::PrefillOutcome::DoneMaxNewZero) {
                completed_indices.push(p.idx);
            }
            continue;
        }

        if p.draft_len == 0 {
            slot.cache.require_contiguous_mut()?.clear_speculative();
            // A decode step of an MTP-capable slot without a draft (chunk depth 0, or an empty
            // draft) drives the backed-off re-probe in `slot_batch_mtp_k`.
            if mtp_head.is_some()
                && slot.lora.is_additive_or_none()
                && let Some(act) = slot.active.as_mut()
            {
                act.mtp_stats.note_undrafted_token();
            }
            // Non-speculative slot (forced-run, 1-token decode, or empty MTP draft).
            if spec.sidecar.is_some() {
                slot.mtp_last_hc = super::spec_sidecar::last_hidden(hc_opt, model.config.hidden_size, None)?;
            } else if p.mtp_anchor_committed {
                // `propose_draft_batch` already committed the anchor token (`ms.len() == L`);
                // keep `ms` intact and retain `hc_opt` for the next step (matching `radix.rs:554-568`).
                slot.mtp_last_hc = hc_opt;
            } else if mtp_head.is_some()
                && let Some(ms) = slot.mtp_state.as_mut()
                && let Some(prev) = slot.mtp_last_hc.as_ref()
                && let Some(ch_hc) = hc_opt.as_ref()
            {
                if ms.len() + 1 == slot.cached_tokens.len() {
                    let mtp_in = if m == 1 {
                        prev.clone()
                    } else {
                        let prefix = ch_hc.try_slice(1, 0, m - 1)?;
                        Array::try_concatenate(&[prev, &prefix], 1)?
                    };
                    sync_slot_indices.push(p.idx);
                    sync_hcs.push(mtp_in);
                    sync_tokens.push(p.tokens.clone());
                    slot.mtp_last_hc = Some(ch_hc.try_slice(1, m - 1, m)?.try_copy()?);
                } else {
                    ms.clear();
                    slot.mtp_last_hc = None;
                }
            } else if let Some(ms) = slot.mtp_state.as_mut() {
                ms.clear();
                slot.mtp_last_hc = None;
            }
            slot.cached_tokens.extend_from_slice(&p.tokens);
            let cached_len = slot.cached_tokens.len();
            if let Some(act) = slot.active.as_mut() {
                act.next_logits = Some(all_logits.try_slice(0, hi - 1, hi)?);
                sched.update_slot(slot.id, true, Some(act.job.req_id), cached_len, act.completion_tokens);
            }
            continue;
        }

        // Speculative verification slot (`tokens = [sampled, draft[0..draft_len]]`): Qwen4 MTP, or a
        // `serve/spec.rs` draft-model / n-gram draft (no `blk.N` hidden state to sync).
        let mtp_hc = match hc_opt {
            Some(h) if p.mtp_anchor_committed => Some(h),
            None if p.mtp_anchor_committed => return Err(Error::Internal("batch MTP verify missing captured hidden".into())),
            _ => None,
        };
        let Some(oi) = mtp_outcome_pos[pi] else { continue };
        let outcome = mtp_outcomes[oi]
            .take()
            .ok_or_else(|| Error::Internal("missing MTP verify outcome".into()))??;
        let draft = &p.tokens[1..];
        if let Some(act_ref) = slot.active.as_mut() {
            if p.mtp_anchor_committed {
                act_ref.mtp_stats.record_step(draft.len(), outcome.step_accepted);
            } else {
                spec.record(act_ref, spec.batch_source(), draft.len(), outcome.step_accepted);
            }
        }
        if outcome.rejected_or_done {
            let i = outcome.stop_idx;
            let keep = p.base_len + 1 + i;
            slot.cache.require_contiguous_mut()?.truncate_speculative_no_eval(keep)?;
            slot.cached_tokens.truncate(keep);
            if i > 0 && let Some(batch_hc) = mtp_hc.as_ref() {
                sync_slot_indices.push(p.idx);
                sync_hcs.push(batch_hc.try_slice(1, 0, i)?);
                sync_tokens.push(draft[..i].to_vec());
            }
            if outcome.done {
                slot.mtp_last_hc = mtp_hc.map(|h| h.try_slice(1, i, i + 1)?.try_contiguous()).transpose()?;
                completed_indices.push(p.idx);
            } else {
                slot.mtp_last_hc = mtp_hc.map(|h| h.try_slice(1, i, i + 1)?.try_copy()).transpose()?;
                let cached_len = slot.cached_tokens.len();
                if let Some(act_ref) = slot.active.as_mut() {
                    act_ref.pending_token = Some(outcome.rejected_tok);
                    sched.update_slot(slot.id, true, Some(act_ref.job.req_id), cached_len, act_ref.completion_tokens);
                }
            }
        } else {
            slot.cache.require_contiguous_mut()?.clear_speculative();
            let n_d = draft.len();
            if let Some(batch_hc) = mtp_hc {
                sync_slot_indices.push(p.idx);
                sync_hcs.push(batch_hc.try_slice(1, 0, n_d)?);
                sync_tokens.push(draft.to_vec());
                slot.mtp_last_hc = Some(batch_hc.try_slice(1, n_d, n_d + 1)?.try_copy()?);
            }
            let cached_len = slot.cached_tokens.len();
            if let Some(act_ref) = slot.active.as_mut() {
                act_ref.next_logits = Some(all_logits.try_slice(0, lo + n_d, lo + n_d + 1)?);
                sched.update_slot(slot.id, true, Some(act_ref.job.req_id), cached_len, act_ref.completion_tokens);
            }
        }
    }

    // 5. Sync MTP state. Qwen4 uses one `populate_state_only_batch`; DeepSeek2 and Glm5Next sync
    //    per slot. Keep non-completed slots' sync and lazy rollback unevaluated so they fuse into
    //    the next tick's command buffer; only drain synchronously for slots completing this tick.
    if let Some(mtp) = mtp_head
        && !sync_slot_indices.is_empty()
    {
        mtp_heads::populate_states(model, mtp, slots, &sync_slot_indices, &sync_hcs, &sync_tokens)?;
    }
    if !completed_indices.is_empty() {
        let mut roots: Vec<&Array> = Vec::new();
        for &idx in &completed_indices {
            roots.extend(slots[idx].cache.require_contiguous()?.arrays());
            if let Some(ms) = slots[idx].mtp_state.as_ref() {
                roots.extend(ms.arrays());
            }
            if let Some(ref h) = slots[idx].mtp_last_hc {
                roots.push(h);
            }
        }
        if !roots.is_empty() {
            crate::eval(&roots)?;
        }
    }
    for idx in completed_indices {
        let done_act = slots[idx].active.take();
        if let Some(mut act) = done_act {
            complete_slot(ctx, radix, clock, slots, idx, &mut act);
        }
    }
    prof.mark_verify();
    prof.finish(plans.len(), m_tot, pb_tokens);
    Ok(())
}

/// Advance all ready decoding slots in batched chunks of [`MAX_DECODE_BATCH`], optionally
/// piggybacking one prefilling slot (`step_prefill_chunk` tokens) into the first chunk so decode
/// slots ride for free on the prefill weight read. Returns `(fallback_slots, prefill_stepped)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_ready_decode_batch(
    ctx: &EngineCtx<'_>, vocab_trie: Option<&VocabByteTrie>, pending_queue: usize,
    allow_piggyback: bool, radix: &mut RadixPrefixCache, clock: &mut u64, slots: &mut [EngineSlot],
    graph_exec: &mut crate::eval::cuda_graph::DecodeGraphExecutor,
) -> (Vec<usize>, bool) {
    let (model, tok, stop_ids, sched, spec) = (ctx.model, ctx.tok, ctx.stop_ids.as_slice(), ctx.sched, &ctx.spec);
    let (kv_cfg, chunk_policy) = (ctx.kv_cfg, ctx.chunk_policy);
    let (allow_prefix_reuse, allow_spec_lookup) = (ctx.allow_prefix_reuse, ctx.allow_spec_lookup);
    let mtp_draft_k = ctx.mtp_draft_k;
    // 1. Cancellation pass across all active slots (unified SSE cancel cleanup).
    for slot in slots.iter_mut() {
        if slot.active.as_ref().is_some_and(|a| a.job.cancelled.load(Ordering::Relaxed))
            && let Some(act) = slot.active.take()
        {
            cancel_active_slot(model, kv_cfg, allow_prefix_reuse, radix, sched, clock, slot, &act);
        }
    }

    if super::spec_sidecar::needs_slot_steps(spec, slots) {
        return (slots.iter().enumerate().filter_map(|(i, s)| s.active.as_ref().map(|_| i)).collect(), false);
    }

    // 2. Pre-forward sample & partition pass across remaining active slots.
    let mut prof = super::batch_profile::BatchStepClock::start();
    let pre_sampled = super::batch_sample::pre_batch_gpu_sample(slots);
    let mut cpu_pre = super::batch_sample::parallel_pre_sample(tok, vocab_trie, slots, &pre_sampled);
    let mut fallback_slots = Vec::new();
    let mut ready_decode: Vec<ReadySlot> = Vec::new();
    for idx in 0..slots.len() {
        let Some(mut act) = slots[idx].active.take() else { continue };
        if act.job.needs_slot_step() || act.prefill_pos < act.job.prompt_tokens.len() {
            slots[idx].active = Some(act);
            fallback_slots.push(idx);
            continue;
        }
        let pre_tok = match cpu_pre[idx].take() {
            Some(Ok(t)) => Some(t),
            Some(Err(e)) => {
                fail_slot(model, kv_cfg, sched, &mut slots[idx], act.job.req_id, &act.job.tx, &e);
                continue;
            }
            None => pre_sampled[idx],
        };
        let sampled = match sample_for_slot(tok, stop_ids, vocab_trie, &slots[idx], &mut act, pre_tok, Some(&sched.metrics)) {
            Ok(None) => {
                complete_slot(ctx, radix, clock, slots, idx, &mut act);
                continue;
            }
            Ok(Some(s)) => s,
            Err(e) => {
                fail_slot(model, kv_cfg, sched, &mut slots[idx], act.job.req_id, &act.job.tx, &e);
                continue;
            }
        };
        // A chunked (window) cache takes at most `chunk` tokens per batched forward: the sampled
        // token plus at most `chunk - 1` forced ones. Under active graph capture, a `1..=8`-token
        // `LoopGuard` close drains 1 token per `[B, 1]` tick instead of forming a ragged chunk.
        let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
        let max_run = slots[idx].cache.config_chunk().map_or(rem_budget, |c| rem_budget.min(c.saturating_sub(1)));
        let capture_active = super::graph_decode::loop_guard_capture_eligible(
            model,
            1,
            false,
            false,
            !slots[idx].lora.is_additive_or_none() || slots[idx].lora.key.lowrank().is_some(),
            act.is_eager_close_latched(),
            act.pending_forced_close_len(),
        );
        let forced_run = match act.forced_run_with_capture(vocab_trie, max_run, capture_active) {
            Ok(run) => run,
            Err(e) => {
                fail_slot(model, kv_cfg, sched, &mut slots[idx], act.job.req_id, &act.job.tx, &e);
                continue;
            }
        };
        let special =
            model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::Specialized;
        let cache_ok = !special || (!slots[idx].cache.is_windowed() && !slots[idx].cache.is_quantised());
        if !cache_ok {
            act.pending_token = Some(sampled);
            slots[idx].active = Some(act);
            fallback_slots.push(idx);
        } else {
            slots[idx].active = Some(act);
            ready_decode.push(ReadySlot { idx, sampled, forced_run });
        }
    }

    // 3. Piggyback at most 1 prefill slot onto the decode batch (true continuous batching);
    //    single-slot or unsupported models fall back to `step_slot`.
    let piggyback = if allow_piggyback && !ready_decode.is_empty() && model.supports_batch_decode() {
        let take = ready_decode.len().min(MAX_DECODE_BATCH - 1);
        let active_decode_rows: usize = ready_decode[..take]
            .iter()
            .map(|r| 1 + r.forced_run.len())
            .sum();
        let any_active_stream_decode = ready_decode
            .iter()
            .any(|r| slots[r.idx].active.as_ref().is_some_and(|a| a.job.stream));
        super::batch_prefill::select_piggyback_prefill(
            model,
            chunk_policy,
            pending_queue,
            active_decode_rows,
            any_active_stream_decode,
            allow_prefix_reuse,
            radix,
            *clock,
            slots,
            &mut fallback_slots,
        )
    } else {
        None
    };
    if ready_decode.len() + usize::from(piggyback.is_some()) < 2 || !model.supports_batch_decode() {
        route_to_fallback(slots, &ready_decode, &mut fallback_slots);
        fallback_slots.sort_unstable();
        return (fallback_slots, false);
    }

    // 4. Ragged multi-token batched forward in chunks of MAX_DECODE_BATCH.
    let mtp_head = if allow_spec_lookup && mtp_draft_k > 0 && model.adapter.is_none() {
        model.mtp_head()
    } else {
        None
    };
    let mut prefill_stepped = false;
    let mut decode_slice = ready_decode.as_slice();
    if let Some(pb) = piggyback {
        prefill_stepped = true;
        let pb_idx = pb.idx;
        let take = decode_slice.len().min(MAX_DECODE_BATCH - 1);
        let (first, rest) = decode_slice.split_at(take);
        decode_slice = rest;
        prof.mark_sample();
        // Suppress speculative drafting (`allow_spec_lookup = false`, `mtp_draft_k = 0`) on
        // piggyback ticks so `active_decode_rows` stays exact for Pillar 3 tile-slack sizing.
        let active_slots = mtp_depth::live_active_slots(slots).max(first.len());
        if let Err(e) = run_decode_chunk(
            ctx, vocab_trie, mtp_head, false, 0, active_slots, radix, clock, slots, graph_exec, first, Some(pb), &mut prof,
        ) {
            for idx in first.iter().map(|i| i.idx).chain(std::iter::once(pb_idx)) {
                let slot = &mut slots[idx];
                if let Some(act) = slot.active.take() {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                }
            }
        }
    }
    for chunk in decode_slice.chunks(MAX_DECODE_BATCH) {
        if chunk.len() < 2 {
            route_to_fallback(slots, chunk, &mut fallback_slots);
            continue;
        }
        let active_slots = mtp_depth::live_active_slots(slots).max(chunk.len());
        prof.mark_sample();
        if let Err(e) = run_decode_chunk(
            ctx, vocab_trie, mtp_head, allow_spec_lookup, mtp_draft_k, active_slots, radix, clock, slots, graph_exec, chunk, None, &mut prof,
        ) {
            for item in chunk {
                let slot = &mut slots[item.idx];
                if let Some(act) = slot.active.take() {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                }
            }
        }
    }
    fallback_slots.sort_unstable();
    (fallback_slots, prefill_stepped)
}

