//! Single-slot fallback stepping and slot lifecycle helpers for `rustymetal serve --paged-kv`.
//!
//! All forwards execute strictly through [`LlamaModel::forward_batch_tokens_paged`] (zero silent
//! contiguous `KvCache` fallback). Runs 2-tier LRU reclamation (`PagedRadixCache` -> idle slots)
//! before every step; under overcommit exhaustion, fails and releases ONLY the offending slot
//! with HTTP `503`.

use super::{
    PagedEngineState, ensure_free_blocks_for_step, late_bind_paged_radix_prefix, reset_paged_slot,
};
use crate::kvcache::pool::{POOL_EXHAUSTED_PREFIX, is_pool_exhausted_error};
use crate::serve::batch_prefill::PrefillOutcome;
use crate::serve::engine::tick::{EngineCtx, EngineState};
use crate::serve::engine::{JobEvent, SharedScheduler};
use crate::serve::radix::{
    ActiveJob, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, emit_verified_token, next_prefill_end,
};
use crate::{Array, Error};
use std::sync::atomic::Ordering;
use std::time::Instant;

pub(super) fn fail_paged_slot_with_code(
    sched: &SharedScheduler,
    paged: &mut PagedEngineState,
    slot: &mut EngineSlot,
    req_id: u64,
    tx: &std::sync::mpsc::Sender<JobEvent>,
    code: u16,
    msg: &str,
) {
    if code == 503 {
        eprintln!("[slot {}] req #{req_id}: {msg}; aborting slot", slot.id);
    } else {
        eprintln!("[slot {}] req #{req_id}: error: {msg}", slot.id);
    }
    let _ = tx.send(JobEvent::Error { code, message: msg.to_string() });
    slot.active = None;
    reset_paged_slot(slot, Some(sched), paged.spill.as_mut());
}

pub(super) fn fail_paged_slot_error(
    sched: &SharedScheduler,
    paged: &mut PagedEngineState,
    slot: &mut EngineSlot,
    req_id: u64,
    tx: &std::sync::mpsc::Sender<JobEvent>,
    err: &Error,
) {
    let code = if is_pool_exhausted_error(err) { 503 } else { 500 };
    let msg = err.to_string();
    fail_paged_slot_with_code(sched, paged, slot, req_id, tx, code, &msg);
}

pub(super) fn cancel_paged_slot(
    ctx: &EngineCtx<'_>,
    paged: &mut PagedEngineState,
    clock: &mut u64,
    slot: &mut EngineSlot,
    act: &ActiveJob,
) {
    eprintln!(
        "[slot {}] req #{}: client disconnected, aborting slot",
        slot.id, act.job.req_id
    );
    if act.job.is_aux() || !ctx.allow_prefix_reuse || !act.job.cache_prompt {
        reset_paged_slot(slot, Some(ctx.sched), paged.spill.as_mut());
        return;
    }
    if let Some(sp) = paged.spill.as_mut() {
        sp.cancel_slot_prefetch(slot.id);
    }
    *clock += 1;
    slot.last_used = *clock;
    if let Some(seq) = slot.cache.as_paged()
        && !slot.cached_tokens.is_empty()
        && seq.len() == slot.cached_tokens.len()
        && let Ok(forked) = seq.fork()
    {
        paged
            .radix
            .insert(slot.cached_tokens.clone(), forked, *clock, &slot.ns);
    }
    ctx.sched
        .update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
}

pub(in crate::serve) fn complete_paged_slot(
    ctx: &EngineCtx<'_>,
    paged: &mut PagedEngineState,
    clock: &mut u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act
        .prefill_done_at
        .map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    let slot_id = slot.id;
    eprintln!(
        "[slot {slot_id}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode)",
        act.job.req_id,
        act.job.prompt_tokens.len(),
        act.reused_tokens,
        n_gen,
        elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s,
    );
    ctx.sched.metrics.record_completion(act);
    if let Some(sp) = act.job.cache.kv_spill.as_ref()
        && !slot.cached_tokens.is_empty()
    {
        sp.record_transcript_tokens(slot.cached_tokens.clone());
    }
    *clock += 1;
    slot.last_used = *clock;
    if act.job.is_aux() {
        reset_paged_slot(slot, Some(ctx.sched), paged.spill.as_mut());
    } else {
        if let Some(sp) = paged.spill.as_mut() {
            sp.cancel_slot_prefetch(slot.id);
        }
        if ctx.allow_prefix_reuse
            && act.job.cache_prompt
            && !act.job.cancelled.load(Ordering::Relaxed)
            && let Some(seq) = slot.cache.as_paged()
            && !slot.cached_tokens.is_empty()
            && seq.len() == slot.cached_tokens.len()
            && let Ok(forked) = seq.fork()
        {
            paged
                .radix
                .insert(slot.cached_tokens.clone(), forked, *clock, &slot.ns);
        }
        ctx.sched
            .update_slot(slot_id, false, None, slot.cached_tokens.len(), n_gen);
    }
    crate::serve::radix::prefix_diag::record_finished(ctx.sched, slot, act, false);
    if let Some(anchor) = &act.job.cache.response_anchor
        && ctx.allow_prefix_reuse
        && act.job.cache_prompt
        && !act.job.cancelled.load(Ordering::Relaxed)
        && let Some(tokens) = act.job.prompt_tokens.get(..anchor.token_len)
        && let Some(weak) = paged.radix.weak_prefix(tokens, &slot.ns)
    {
        anchor.publish(&slot.ns, crate::serve::responses::store::WeakKvAnchor::Radix(weak));
    }
    if let Some(done) = act.job.cache.completion.take() {
        let _ = act.job.tx.send(done);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_paged_prefill_chunk(
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    end: usize,
    logits: Array,
    allow_prefix_reuse: bool,
    paged: &mut PagedEngineState,
    clock: u64,
    sched: Option<&SharedScheduler>,
) -> PrefillOutcome {
    let prompt_len = act.job.prompt_tokens.len();
    slot.cached_tokens
        .extend_from_slice(&act.job.prompt_tokens[act.prefill_pos..end]);
    act.prefill_pos = end;
    if allow_prefix_reuse
        && act.job.cache_prompt
        && !act.job.is_aux()
        && (act.sys_anchor_at == Some(end) || act.shared_anchor_at == Some(end))
        && let Some(seq) = slot.cache.as_paged()
        && seq.len() == end
        && let Ok(forked) = seq.fork_prefix(end)
    {
        paged
            .radix
            .insert(slot.cached_tokens.clone(), forked, clock, &slot.ns);
    }
    if end == prompt_len
        && allow_prefix_reuse
        && act.job.cache_prompt
        && !act.job.is_aux()
        && prompt_len >= MIN_LEARNED_PREFIX_TOKENS
    {
        paged.radix.record_prompt(slot.cached_tokens.clone(), &slot.ns);
    }
    if prompt_len - act.reused_tokens >= 2048 {
        eprintln!(
            "[slot {}] req #{}: prefill {end}/{prompt_len} ({:.0}%)",
            slot.id,
            act.job.req_id,
            100.0 * end as f64 / prompt_len as f64
        );
    }
    if let Some(s) = sched {
        if let Some(seq) = slot.cache.as_paged() {
            let top_k = paged.pool.sparse_top_k();
            super::spill::commit_paged_spill_step(paged, slot.id, seq, None, top_k, true, act, s);
        }
        s.update_slot(
            slot.id,
            true,
            Some(act.job.req_id),
            slot.cached_tokens.len(),
            act.completion_tokens,
        );
    }
    if end < prompt_len {
        return PrefillOutcome::Intermediate;
    }
    act.prefill_done_at = Some(Instant::now());
    if act.job.max_new == 0 {
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: "length",
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: 0,
            tool_calls: Vec::new(),
        });
        return PrefillOutcome::DoneMaxNewZero;
    }
    act.next_logits = Some(logits);
    PrefillOutcome::ReadyToDecode
}

/// Step one fallback slot (`B = 1`: prefill chunk, aux job, or lone decoding slot) via
/// `forward_batch_tokens_paged`. Returns prompt tokens forward-evaluated.
pub(in crate::serve) fn step_fallback_slot_paged(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    slot_idx: usize,
    step_prefill_chunk: usize,
) -> usize {
    let Some(mut act) = st.slots[slot_idx].active.take() else {
        return 0;
    };
    let Some(paged) = st.paged.as_mut() else {
        st.slots[slot_idx].active = Some(act);
        return 0;
    };
    if act.job.cancelled.load(Ordering::Relaxed) {
        cancel_paged_slot(ctx, paged, &mut st.clock, &mut st.slots[slot_idx], &act);
        return 0;
    }
    st.clock += 1;
    let clock = st.clock;
    ctx.sched.metrics.inc_decode();
    let allow_prefix_reuse = ctx.allow_prefix_reuse && !act.job.is_aux();
    let prompt_len = act.job.prompt_tokens.len();
    let (prev_pos, prev_reused) = (act.prefill_pos, act.reused_tokens);
    let _subspace = match act.job.cache.subspace.override_readout() {
        Ok(guard) => guard,
        Err(e) => {
            fail_paged_slot_error(ctx.sched, paged, &mut st.slots[slot_idx], act.job.req_id, &act.job.tx, &e);
            return 0;
        }
    };

    if act.prefill_pos < prompt_len {
        late_bind_paged_radix_prefix(
            paged,
            clock,
            &mut st.slots[slot_idx],
            &mut act,
            allow_prefix_reuse,
            Some(ctx.sched),
        );
        let effective_chunk = paged
            .pool
            .max_swa_append_tokens()
            .map_or(step_prefill_chunk, |cap| step_prefill_chunk.min(cap).max(1));
        let end = next_prefill_end(
            act.prefill_pos,
            effective_chunk,
            prompt_len,
            &[
                act.sys_anchor_at,
                act.shared_anchor_at,
                act.body_anchor_at,
                act.prompt_anchor_at,
            ],
        );
        let chunk = &act.job.prompt_tokens[act.prefill_pos..end];
        if let Err((need, free)) = ensure_free_blocks_for_step(
            paged,
            &mut st.slots,
            &[slot_idx],
            &[chunk.len()],
            ctx.sched,
        ) {
            let msg = format!("{POOL_EXHAUSTED_PREFIX} (need {need} blocks, {free} free)");
            fail_paged_slot_with_code(
                ctx.sched,
                paged,
                &mut st.slots[slot_idx],
                act.job.req_id,
                &act.job.tx,
                503,
                &msg,
            );
            return 0;
        }
        let logits_res = {
            let slot = &mut st.slots[slot_idx];
            let _lora = slot.lora.override_guard();
            match slot.cache.require_paged_mut() {
                Ok(seq) => ctx.model.forward_batch_tokens_paged_with_opts(
                    &mut paged.pool,
                    &mut [seq],
                    &[chunk],
                    &[false],
                    Some(&[act.job.cache.escalate_exact]),
                    None,
                ),
                Err(e) => Err(e),
            }
        };
        let logits = match logits_res {
            Ok(mut v) if !v.is_empty() => v.swap_remove(0),
            Ok(_) => {
                fail_paged_slot_with_code(
                    ctx.sched,
                    paged,
                    &mut st.slots[slot_idx],
                    act.job.req_id,
                    &act.job.tx,
                    500,
                    "paged forward returned no logits",
                );
                return 0;
            }
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[slot_idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                return 0;
            }
        };
        let outcome = finish_paged_prefill_chunk(
            &mut st.slots[slot_idx],
            &mut act,
            end,
            logits,
            allow_prefix_reuse,
            paged,
            clock,
            Some(ctx.sched),
        );
        let evaluated = act
            .prefill_pos
            .saturating_sub(prev_pos)
            .saturating_sub(act.reused_tokens.saturating_sub(prev_reused));
        match outcome {
            PrefillOutcome::Intermediate => {
                st.slots[slot_idx].active = Some(act);
                return evaluated;
            }
            PrefillOutcome::DoneMaxNewZero => {
                complete_paged_slot(ctx, paged, &mut st.clock, &mut st.slots[slot_idx], &mut act);
                return evaluated;
            }
            PrefillOutcome::ReadyToDecode => {}
        }
    }

    let evaluated = act
        .prefill_pos
        .saturating_sub(prev_pos)
        .saturating_sub(act.reused_tokens.saturating_sub(prev_reused));

    // Decode step: sample & emit token, handle grammar forced runs, then advance paged KV.
    let sampled = if let Some(t) = act.pending_token.take() {
        t
    } else {
        let Some(logits) = act.next_logits.take() else {
            fail_paged_slot_with_code(
                ctx.sched,
                paged,
                &mut st.slots[slot_idx],
                act.job.req_id,
                &act.job.tx,
                500,
                "decode step missing next_logits",
            );
            return evaluated;
        };
        let s = match act.select_token(ctx.tok, st.vocab_trie.as_ref(), &logits) {
            Ok(tok) => tok,
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[slot_idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                return evaluated;
            }
        };
        match emit_verified_token(
            ctx.tok,
            &ctx.stop_ids,
            st.vocab_trie.as_ref(),
            prompt_len,
            &mut act,
            s,
            Some(&ctx.sched.metrics),
        ) {
            Ok(true) => {
                complete_paged_slot(ctx, paged, &mut st.clock, &mut st.slots[slot_idx], &mut act);
                return evaluated;
            }
            Ok(false) => s,
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[slot_idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                return evaluated;
            }
        }
    };

    let mut rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
    if let Some(cap) = paged.pool.max_swa_append_tokens() {
        rem_budget = rem_budget.min(cap.saturating_sub(1));
    }
    let mut batch_in = vec![sampled];
    {
        let capture_active = crate::serve::graph_decode::paged_loop_guard_capture_eligible(
            ctx.model,
            paged,
            &st.slots[slot_idx],
            &act,
            false,
        );
        match act.forced_run_with_capture(st.vocab_trie.as_ref(), rem_budget, capture_active) {
            Ok(forced_run) => {
                for ftok in forced_run {
                    act.record_forced_run_token();
                    match emit_verified_token(
                        ctx.tok,
                        &ctx.stop_ids,
                        st.vocab_trie.as_ref(),
                        prompt_len,
                        &mut act,
                        ftok,
                        Some(&ctx.sched.metrics),
                    ) {
                        Ok(true) => {
                            complete_paged_slot(
                                ctx,
                                paged,
                                &mut st.clock,
                                &mut st.slots[slot_idx],
                                &mut act,
                            );
                            return evaluated;
                        }
                        Ok(false) => batch_in.push(ftok),
                        Err(e) => {
                            fail_paged_slot_error(
                                ctx.sched,
                                paged,
                                &mut st.slots[slot_idx],
                                act.job.req_id,
                                &act.job.tx,
                                &e,
                            );
                            return evaluated;
                        }
                    }
                }
            }
            Err(e) => {
                fail_paged_slot_error(
                    ctx.sched,
                    paged,
                    &mut st.slots[slot_idx],
                    act.job.req_id,
                    &act.job.tx,
                    &e,
                );
                return evaluated;
            }
        }
    }

    if let Err((need, free)) = ensure_free_blocks_for_step(
        paged,
        &mut st.slots,
        &[slot_idx],
        &[batch_in.len()],
        ctx.sched,
    ) {
        let msg = format!("{POOL_EXHAUSTED_PREFIX} (need {need} blocks, {free} free)");
        fail_paged_slot_with_code(
            ctx.sched,
            paged,
            &mut st.slots[slot_idx],
            act.job.req_id,
            &act.job.tx,
            503,
            &msg,
        );
        return evaluated;
    }

    let top_k = ctx.kv_cfg.dyadic_sparse.map_or(0, |s| s.top_k);
    let bypass = [act.job.cache.escalate_exact];
    let spill_routes = match super::spill::build_spill_routes(
        paged,
        &[st.slots[slot_idx].id],
        &[st.slots[slot_idx].cache.len()],
        &[batch_in.len()],
        &bypass,
        top_k,
    ) {
        Ok(r) => r,
        Err(e) => {
            fail_paged_slot_error(ctx.sched, paged, &mut st.slots[slot_idx], act.job.req_id, &act.job.tx, &e);
            return evaluated;
        }
    };
    let next_res = match crate::serve::graph_decode::try_paged_graph_decode(
        ctx.model,
        ctx.sched,
        &mut st.graph_exec,
        paged,
        &st.slots,
        &[slot_idx],
        &[batch_in.as_slice()],
        false,
        false,
        top_k,
        Some(&act),
    ) {
        Ok(Some(captured)) => Ok(captured),
        Err(e) => Err(e),
        Ok(None) => {
            let slot = &mut st.slots[slot_idx];
            let _lora = slot.lora.override_guard();
            match slot.cache.require_paged_mut() {
                Ok(seq) => ctx.model.forward_batch_tokens_paged_with_opts(
                    &mut paged.pool,
                    &mut [seq],
                    &[batch_in.as_slice()],
                    &[false],
                    Some(&bypass),
                    spill_routes.as_deref(),
                ),
                Err(e) => Err(e),
            }
        }
    };
    let next = match next_res {
        Ok(mut v) if !v.is_empty() => v.swap_remove(0),
        Ok(_) => {
            fail_paged_slot_with_code(
                ctx.sched,
                paged,
                &mut st.slots[slot_idx],
                act.job.req_id,
                &act.job.tx,
                500,
                "paged decode returned no logits",
            );
            return evaluated;
        }
        Err(e) => {
            fail_paged_slot_error(
                ctx.sched,
                paged,
                &mut st.slots[slot_idx],
                act.job.req_id,
                &act.job.tx,
                &e,
            );
            return evaluated;
        }
    };
    let slot = &mut st.slots[slot_idx];
    slot.cached_tokens.extend_from_slice(&batch_in);
    if let Some(seq) = slot.cache.as_paged() {
        let layers = spill_routes.as_ref().and_then(|v| v.first()).map(Vec::as_slice);
        super::spill::commit_paged_spill_step(paged, slot.id, seq, layers, top_k, false, &act, ctx.sched);
    }
    act.next_logits = Some(next);
    ctx.sched.update_slot(
        slot.id,
        true,
        Some(act.job.req_id),
        slot.cached_tokens.len(),
        act.completion_tokens,
    );
    slot.active = Some(act);
    evaluated
}

#[cfg(test)]
mod tests {
    use super::fail_paged_slot_error;
    use crate::kvcache::{BlockAllocator, KV_BLOCK_SIZE, KvCacheConfig};
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::tick::{EngineCtx, EngineState};
    use crate::serve::engine::{JobEvent, SharedScheduler};
    use crate::serve::http_audio_exact::audio_fixture::build_tiny_causal;
    use crate::serve::loop_guard::tests::build_test_tokenizer;
    use crate::serve::profile::ServeProfile;
    use crate::{Device, Error, ExecMode, Result};
    use std::sync::{Arc, mpsc};

    #[test]
    fn fail_paged_slot_error_classifies_pool_exhaustion() -> Result<()> {
        let model = build_tiny_causal(Device::Cpu, None);
        let tok = build_test_tokenizer(&[], &[])?;
        let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
        let sched = SharedScheduler::new(
            "paged-pool-exhaustion".into(), 2 * KV_BLOCK_SIZE, 1, 8, false, None, false,
            ExecMode::Exact, render,
        );
        sched.set_paged_kv(true);
        sched.set_paged_kv_test_blocks(Some(1));
        let ctx = EngineCtx::new(
            &model, &tok, &sched, KvCacheConfig::default(), KV_BLOCK_SIZE, ServeProfile::Auto,
            None, 0, 0.0, 0.0,
        )?;
        let mut state = EngineState::new(&ctx)?;
        let Some(paged) = state.paged.as_mut() else { panic!("expected paged KV") };
        let slot = &mut state.slots[0];
        let mut seq = paged.pool.new_seq();
        let tokens = KV_BLOCK_SIZE + 1;
        let Err(append_err) = paged.pool.begin_append(&mut seq, tokens) else {
            panic!("single append should exhaust the pool");
        };
        let mut seqs = [&mut seq];
        let Err(batch_err) = paged.pool.begin_batch_append(&mut seqs, &[tokens]) else {
            panic!("batch append should exhaust the pool");
        };
        let allocator_err = BlockAllocator::new(0)?.alloc().unwrap_err();
        let pool_message = "unsupported: PagedKvPool exhausted (need 2 blocks, 1 free)";
        for (err, want_code, want_message) in [
            (allocator_err, 503, "unsupported: PagedKvPool exhausted (0 blocks in use)"),
            (append_err, 503, pool_message),
            (batch_err, 503, pool_message),
            (Error::Unsupported("other reason".into()), 500, "unsupported: other reason"),
            (
                Error::Internal("PagedKvPool exhausted (test)".into()),
                500,
                "internal error: PagedKvPool exhausted (test)",
            ),
        ] {
            let (tx, rx) = mpsc::channel();
            fail_paged_slot_error(&sched, paged, slot, 1, &tx, &err);
            let event = rx.try_recv();
            assert!(matches!(event, Ok(JobEvent::Error { code, ref message })
                if code == want_code && message == want_message), "{event:?}");
        }
        Ok(())
    }
}
