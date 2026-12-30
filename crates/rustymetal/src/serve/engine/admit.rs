//! Admission phase of the engine loop: bind popped [`GenerationJob`]s to idle slots, restoring
//! reusable prefix KV (slot / radix / peer), planning anchors and building per-request sampling state.

use super::tick::{EngineCtx, EngineState};
use super::{GenerationJob, JobEvent, SharedScheduler};
use crate::Result;
use crate::grammar::{GrammarActivation, GrammarSession, VocabByteTrie};
use crate::random::{DryBreakers, SamplerState, dry_breakers_from_tokenizer};
use crate::serve::chat::TokenStreamDecoder;
use crate::serve::radix::{
    ActiveJob, BODY_TAIL_SLACK, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixNamespace, RadixPrefixCache, apply_reuse_plan,
    common_prefix_len, plan_slot_reuse, select_idle_slot,
};
use crate::serve::tools::opener::CallOpener;
use crate::serve::tools::{ToolFamily, ToolStreamParser};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Prefix positions at which to snapshot reusable KV anchors once prefill reaches them.
struct AnchorPlan {
    sys: Option<usize>,
    shared: Option<usize>,
    body: Option<usize>,
    prompt: Option<usize>,
}

/// Per-request sampling/streaming state built at admission.
struct RequestState {
    sampler: SamplerState,
    decoder: TokenStreamDecoder,
    loop_guard: Option<super::super::loop_guard::LoopGuardState>,
    grammar_session: Option<GrammarSession>,
    tool_parser: ToolStreamParser,
    call_opener: Option<CallOpener>,
}

/// Tokens beyond the prompt a request's cache is sized for at admission ([`reserve_hint`]): at most one growth step.
const RESERVE_HEADROOM: usize = 512;

/// The KV reserve hint of a request: its prompt plus `min(max_new, RESERVE_HEADROOM)` tokens, never above the slot's
/// context. Not the whole `max_new`: that is `--ctx-size` for an unbounded request, tens of GB across slots.
pub(in crate::serve) fn reserve_hint(prompt: usize, max_new: usize, ctx_size: usize) -> usize {
    prompt.saturating_add(max_new.min(RESERVE_HEADROOM)).min(ctx_size)
}

/// Phase 2: admit popped jobs onto idle slots in order, requeueing the remainder once no slot fits.
pub(in crate::serve) fn admit_jobs(ctx: &EngineCtx<'_>, st: &mut EngineState, admit_jobs: Vec<(GenerationJob, Instant)>) {
    let admit_prompts: Vec<_> = admit_jobs.iter().map(|(j, _)| {
        (j.cache_prompt && !j.is_aux()).then(|| (j.prompt_tokens.clone(), j.prefix_namespace()))
    }).collect();
    let mut admit_iter = admit_jobs.into_iter().enumerate();
    while let Some((admit_i, (mut job, enqueued_at))) = admit_iter.next() {
        if job.cancelled.load(Ordering::Acquire) {
            continue;
        }
        job.lora = job.lora.with_loop_depth(job.cache.loop_depth).with_turn_modality(!job.media.is_empty(), !job.audio.is_empty());
        if let Some(turn) = job.cache.reasoning.as_mut() {
            turn.set_scope(&job.lora);
        }
        // images & audio: run the projector(s) for any media not held yet
        if !job.media.is_empty() {
            let res = match ctx.model.media.as_deref() {
                Some(store) => job.media.iter_mut().try_for_each(|p| store.ensure(p)),
                None => Err(crate::Error::Unsupported(crate::vision::media::NO_PROJECTOR.into())),
            };
            if let Err(e) = res {
                let (code, message) = crate::serve::media::vision_worker_error(e);
                let _ = job.tx.send(JobEvent::Error { code, message });
                continue;
            }
        }
        if !job.audio.is_empty() {
            if job.cancelled.load(Ordering::Acquire) {
                continue;
            }
            let res = match ctx.model.media.as_deref() {
                Some(store) => job.audio.iter_mut().try_for_each(|p| store.ensure_audio(p)),
                None => Err(crate::Error::Unsupported(crate::vision::media::NO_AUDIO_PROJECTOR.into())),
            };
            if let Err(e) = res {
                let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
                continue;
            }
        }
        if job.cancelled.load(Ordering::Acquire) {
            continue;
        }
        if (!job.cache_prompt
            || !ctx.allow_prefix_reuse
            || job.has_media()
            || st.paged.is_some()
            || job.cache.loop_depth.is_some())
            && let Some(turn) = job.cache.reasoning.as_mut()
        {
            turn.anchor = None;
        }
        if let Some(paged) = st.paged.as_ref()
            && let Err(msg) = crate::serve::paged::check_prompt_fits_pool(paged, job.prompt_tokens.len())
        {
            let _ = job.tx.send(JobEvent::Error { code: 400, message: msg });
            continue;
        }
        let max_reuse = job.max_prefix_reuse();
        let ns = job.prefix_namespace();
        let radix_reuse = if ctx.allow_prefix_reuse && job.cache_prompt && max_reuse > 0 {
            if let Some(paged) = st.paged.as_ref() {
                paged.radix.best_prefix_len(&job.prompt_tokens, max_reuse, &ns)
            } else {
                st.radix.best_prefix_len(&job.prompt_tokens, max_reuse, &ns)
            }
        } else {
            0
        };
        if !job.is_aux() && super::aux_lane::serial_scratch_active(ctx, st) {
            requeue_front(ctx.sched, (job, enqueued_at), admit_iter.map(|(_, j)| j));
            break;
        }
        let slot_idx = if job.is_aux() {
            if st.paged.is_some() {
                let limit = ctx.sched.ctx_size.min(4096);
                let prompt = job.prompt_tokens.len();
                if prompt >= limit {
                    let _ = job.tx.send(JobEvent::Error {
                        code: 400,
                        message: format!("auxiliary prompt must be shorter than {limit} tokens"),
                    });
                    continue;
                }
                job.max_new = job.max_new.min(limit - prompt);
                if let Some(idx) = select_idle_slot(&st.slots[..ctx.sched.num_slots], &job, false, 0) {
                    idx
                } else {
                    requeue_front(ctx.sched, (job, enqueued_at), admit_iter.map(|(_, j)| j));
                    break;
                }
            } else {
                let Some((aux, idx)) = super::aux_lane::reserve_slot(ctx, st, job, enqueued_at) else { continue };
                job = aux;
                idx
            }
        } else if let Some(idx) = select_idle_slot(&st.slots[..ctx.sched.num_slots], &job, ctx.allow_prefix_reuse, radix_reuse) {
            idx
        } else {
            requeue_front(ctx.sched, (job, enqueued_at), admit_iter.map(|(_, j)| j));
            break;
        };
        admit_onto_slot(ctx, st, job, enqueued_at, slot_idx, max_reuse, admit_i, &admit_prompts);
        super::aux_lane::release_idle(ctx, st);
    }
}

/// Phase 2 (no idle slot): push `job` and every not-yet-admitted job back onto the queue front, in order.
fn requeue_front(sched: &SharedScheduler, job: (GenerationJob, Instant), rest: impl Iterator<Item = (GenerationJob, Instant)>) {
    if let Ok(mut g) = sched.inner.lock() {
        let rest: Vec<(GenerationJob, Instant)> = rest.collect();
        for rem in rest.into_iter().rev() {
            super::aux_lane::requeue(&mut g, rem);
        }
        super::aux_lane::requeue(&mut g, job);
    }
}

/// Phase 2a: bind `job` to idle slot `slot_idx` (restore prefix KV, plan anchors, build sampling state, go active).
///
/// On any per-request failure the client gets a `JobEvent::Error` and the job is dropped.
#[allow(clippy::too_many_arguments)]
fn admit_onto_slot(
    ctx: &EngineCtx<'_>, st: &mut EngineState, mut job: GenerationJob, enqueued_at: Instant, slot_idx: usize, max_reuse: usize,
    admit_i: usize, admit_prompts: &[Option<(Vec<u32>, PrefixNamespace)>],
) {
    job.lora = job.lora.with_loop_depth(job.cache.loop_depth).with_turn_modality(!job.media.is_empty(), !job.audio.is_empty());
    if let Some(turn) = job.cache.reasoning.as_mut() {
        turn.set_scope(&job.lora);
    }
    let ns = job.prefix_namespace();
    if job.cache.subspace.kv_modifier_hash() != [0; 32] {
        let _ = job.tx.send(JobEvent::Error { code: 400, message: "subspace: trunk execution is not supported".into() });
        return;
    }
    let depth_cache = match job.cache.loop_depth.map(|depth| {
        if st.paged.is_some() || job.is_aux() || job.has_media() {
            return Err(crate::Error::Unsupported("loop_depth requires a contiguous text generation slot".into()));
        }
        crate::serve::loop_depth::new_cache(ctx.model, ctx.kv_cfg, depth)
    }).transpose() {
        Ok(cache) => cache,
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
            return;
        }
    };
    let slot_lora = match ctx.sched.lora.resolve_slot(&job.lora) {
        Ok(a) => a,
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
            return;
        }
    };
    // Build sampling/grammar state before mutating slot cache so bad requests cannot poison a slot.
    let state = match build_request_state(ctx, &mut st.vocab_trie, &mut job) {
        Ok(s) => s,
        Err((code, message)) => {
            let _ = job.tx.send(JobEvent::Error { code, message });
            return;
        }
    };
    let reuse_ok = ctx.allow_prefix_reuse && job.cache_prompt && !job.is_aux();
    st.clock += 1;
    crate::serve::ctx_shift::sanitize_slot(&mut st.slots[slot_idx], Some(ctx.sched));
    // Disk entries match the server's static model fingerprint (base or server-wide lowrank overlay).
    if reuse_ok
        && max_reuse > 0
        && ns.is_disk_cacheable()
        && let Some(disk) = st.disk.as_mut()
    {
        let beat = plan_slot_reuse(&st.slots[slot_idx], &job, true).tokens().max(st.radix.best_prefix_len(&job.prompt_tokens, max_reuse, &ns));
        let mtp_cfg = st.slots[slot_idx].mtp_state.is_some().then_some(ctx.kv_cfg.for_draft());
        disk.promote(
            ctx.model, ctx.kv_cfg, mtp_cfg, &mut st.radix, &job.prompt_tokens, max_reuse, beat, st.clock,
            ctx.sched.radix_owner_id(), &job.lora,
        );
    }
    let peer_lcp = if reuse_ok && max_reuse > 0 {
        crate::serve::radix::peer_prefix_lcp(&job.prompt_tokens, max_reuse, &ns, admit_prompts, admit_i, &st.slots)
    } else {
        0
    };
    let break_info = if reuse_ok && let Some(layout) = job.cache.layout.as_ref() {
        let slots = st.slots[..ctx.sched.num_slots].iter().filter(|slot| slot.ns == ns).map(crate::serve::radix::prefix_diag::reusable_cached_tokens);
        ctx.sched.prefixes.lock().map_or_else(|_| Default::default(), |history| {
            if let Some(paged) = st.paged.as_ref() {
                let candidates = slots.chain(paged.radix.diagnostic_prefixes(&ns));
                history.classify(&job.prompt_tokens, &ns, layout, candidates)
            } else {
                let candidates = slots.chain(st.radix.diagnostic_prefixes(&ns));
                history.classify(&job.prompt_tokens, &ns, layout, candidates)
            }
        })
    } else {
        Default::default()
    };
    let slot = &mut st.slots[slot_idx];
    slot.last_used = st.clock;
    let slot_lcp = if reuse_ok && slot.ns == ns { common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse) } else { 0 };
    let radix_lcp = if reuse_ok {
        if let Some(paged) = st.paged.as_ref() {
            paged.radix.best_lcp(&job.prompt_tokens, max_reuse, MIN_LEARNED_PREFIX_TOKENS, &ns)
        } else {
            st.radix.best_lcp(&job.prompt_tokens, max_reuse, MIN_LEARNED_PREFIX_TOKENS, &ns)
        }
    } else {
        0
    };
    let prev_lcp = slot_lcp.max(radix_lcp).max(peer_lcp);
    let reused = match if let Some(cache) = depth_cache {
        super::slot_ops::reset_slot(slot, cache, Some(ctx.sched));
        let hit = if reuse_ok { st.radix.lookup(&job.prompt_tokens, max_reuse, st.clock, &ns) } else { None };
        Ok(hit.and_then(|(n, prefix, mtp)| {
            crate::serve::radix::import_radix_hit_into_slot(
                slot, &job.prompt_tokens, n, &prefix, mtp, &ns, Some(ctx.sched),
            ).ok()
        }).unwrap_or(0))
    } else if let Some(paged) = st.paged.as_mut() {
        if job.is_aux() {
            crate::serve::paged::reset_paged_slot(slot, Some(ctx.sched), paged.spill.as_mut());
            Ok(0)
        } else {
            let plan = plan_slot_reuse(slot, &job, ctx.allow_prefix_reuse);
            crate::serve::paged::restore_paged_prefix(
                paged, st.clock, slot, &job.prompt_tokens, max_reuse, &ns,
                ctx.allow_prefix_reuse, job.cache_prompt, plan, Some(ctx.sched),
            )
        }
    } else if job.is_aux() {
        Ok(0)
    } else {
        restore_prefix_kv(ctx, &mut st.radix, st.clock, slot, &job, &ns, max_reuse, peer_lcp)
    } {
        Ok(n) => n,
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
            return;
        }
    };
    slot.lora = slot_lora;
    slot.ns = ns;
    let reused = if job.allow_native_mtp() {
        let _lora = slot.lora.override_guard();
        match crate::serve::radix::resume_mtp(ctx.model, slot) {
            Ok(()) => slot.cached_tokens.len().min(reused),
            Err(e) => {
                super::slot_ops::reset_slot_after_failure(
                    slot, ctx.model.new_cache_with(ctx.kv_cfg), ctx.sched,
                );
                let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                return;
            }
        }
    } else {
        reused
    };
    // per request, bounded: the prompt plus a small headroom, so the first decode steps never reallocate the stores
    // (the stall of a prompt that lands on a capacity boundary), without sizing a one-line chat's stores for
    // --ctx-size (the slot's cache would zero-fill it and radix entries would share it)
    if !job.is_aux() && let Some(cache) = slot.cache.as_contiguous_mut() {
        ctx.model.reserve_kv(cache, reserve_hint(job.prompt_tokens.len(), job.max_new, ctx.sched.ctx_size));
    }
    let anchors = plan_anchors(ctx, &job, reused, max_reuse, prev_lcp);
    let req_id = job.req_id;
    let prompt_len = job.prompt_tokens.len();
    eprintln!(
        "[slot {}] req #{req_id}: start (prompt={} tokens, reused_kv={}, max_new={})",
        slot.id, prompt_len, reused, job.max_new
    );
    if job.cache.layout.is_some() {
        let break_info = if reused > break_info.token { Default::default() } else { break_info };
        ctx.sched.metrics.record_prefix_break(break_info.reason);
        let _ = job.tx.send(JobEvent::Admitted { reused_tokens: reused, break_info, cache_enabled: reuse_ok });
    }
    ctx.sched.update_slot(slot.id, true, Some(req_id), reused, 0);
    slot.active = Some(ActiveJob {
        job,
        reused_tokens: reused,
        prefill_pos: reused,
        sys_anchor_at: anchors.sys,
        shared_anchor_at: anchors.shared,
        body_anchor_at: anchors.body,
        prompt_anchor_at: anchors.prompt,
        next_logits: None,
        pending_token: None,
        sampler: state.sampler,
        completion_tokens: 0,
        decoder: state.decoder,
        loop_guard: state.loop_guard,
        emitted_answer: String::new(),
        grammar_session: state.grammar_session,
        tool_parser: state.tool_parser,
        call_opener: state.call_opener,
        enqueued_at,
        started_at: Instant::now(),
        prefill_done_at: None,
        first_token_at: None,
        last_token_at: None,
        pld_miss: false,
        mtp_stats: crate::qwen4::MtpRequestStats::default(),
        spec_stats: crate::serve::spec::SpecRequestStats::default(),
    });
}

/// Phase 2b: load the best reusable prompt prefix into `slot` (radix hit if longer than the slot plan,
/// else the slot's own reuse plan) and return how many prompt tokens are already in KV.
#[allow(clippy::too_many_arguments)]
fn restore_prefix_kv(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: u64, slot: &mut EngineSlot, job: &GenerationJob,
    ns: &PrefixNamespace, max_reuse: usize, peer_lcp: usize,
) -> Result<usize> {
    let plan = plan_slot_reuse(slot, job, ctx.allow_prefix_reuse);
    let radix_hit = if ctx.allow_prefix_reuse && job.cache_prompt {
        radix.lookup(&job.prompt_tokens, max_reuse, clock, ns)
    } else {
        None
    };
    match radix_hit.filter(|(rn, _, _)| *rn > plan.tokens()) {
        Some((rn, shared_pfx, shared_mtp)) => {
            match crate::serve::radix::import_radix_hit_into_slot(
                slot, &job.prompt_tokens, rn, &shared_pfx, shared_mtp, ns, Some(ctx.sched),
            ) {
                Ok(n) => Ok(n),
                Err(_) => apply_reuse_plan(ctx.model, ctx.kv_cfg, ctx.rewind_ring, Some(ctx.sched), slot, plan),
            }
        }
        None => {
            let n = apply_reuse_plan(ctx.model, ctx.kv_cfg, ctx.rewind_ring, Some(ctx.sched), slot, plan)?;
            if n > 0 && n == max_reuse && peer_lcp == 0 && !slot.cache.has_recurrent_state()
                && let Some(cache) = slot.cache.as_contiguous()
            {
                radix.release_exclusive_stateless_entry(&job.prompt_tokens[..n], cache, ns);
            }
            Ok(n)
        }
    }
}

/// Phase 2c: choose distinct system / shared (explicit or learned) / body / prompt anchor positions past `reused`.
fn plan_anchors(ctx: &EngineCtx<'_>, job: &GenerationJob, reused: usize, max_reuse: usize, prev_lcp: usize) -> AnchorPlan {
    #[cfg(test)]
    crate::serve::http_audio_exact::observe_cache_boundary(job.explicit_prefix_len);
    let reuse_ok = ctx.allow_prefix_reuse && job.cache_prompt && !job.is_aux();
    let sys = (reuse_ok && job.system_prefix_len > reused && job.system_prefix_len <= max_reuse)
        .then_some(job.system_prefix_len);
    let explicit_at = job.explicit_prefix_len.filter(|&n| reuse_ok && n > reused && n <= max_reuse);
    let learned_at = (reuse_ok
        && prev_lcp >= reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
        && Some(prev_lcp) != sys)
        .then_some(prev_lcp);
    let shared = explicit_at.or(learned_at);
    let body_cand = max_reuse.saturating_sub(BODY_TAIL_SLACK);
    let body = (reuse_ok
        && ctx.is_recurrent_model
        && body_cand > reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
        && Some(body_cand) != sys
        && Some(body_cand) != shared)
        .then_some(body_cand);
    let prompt = (reuse_ok
        && ctx.is_recurrent_model
        && max_reuse > reused
        && Some(max_reuse) != sys
        && Some(max_reuse) != shared
        && Some(max_reuse) != body)
        .then_some(max_reuse);
    // a prefix snapshot never ends inside an image (its start id would be missing)
    let snap = |a: Option<usize>| a.map(|n| crate::vision::media::image_safe_boundary(&job.prompt_tokens, n)).filter(|&n| n > reused);
    AnchorPlan { sys: snap(sys), shared: snap(shared), body: snap(body), prompt: snap(prompt) }
}

/// Phase 2d: build the request's sampler (with DRY breakers), stream decoder, grammar session and tool parser.
///
/// Errors carry the HTTP status to report (`400` bad request params, `500` vocab trie build failure).
fn build_request_state(
    ctx: &EngineCtx<'_>, vocab_trie: &mut Option<VocabByteTrie>, job: &mut GenerationJob,
) -> std::result::Result<RequestState, (u16, String)> {
    let breakers = if job.params.dry_multiplier > 0.0 && job.params.dry_penalty_last_n != 0 {
        if job.custom_dry_breakers {
            dry_breakers_from_tokenizer(ctx.tok, &job.params.dry_sequence_breakers).map_err(|e| (400, e.to_string()))?
        } else {
            ctx.default_breakers.clone()
        }
    } else {
        DryBreakers::default()
    };
    let sampler = SamplerState::new(&job.params, breakers, &job.prompt_tokens);
    let mut decoder = TokenStreamDecoder::new(job.protocol, job.split_reasoning, job.stop_strings.clone());
    let loop_guard = job.loop_guard.take().map(|guard| {
        guard.admit(job.protocol, ctx.tok, &ctx.stop_ids, job.max_new)
    }).transpose().map_err(|err| (400, err.to_string()))?;
    if loop_guard.is_some() { decoder.track_thoughts(); }
    if let Some((family, _)) = &job.tools {
        // A grammar that matches one call per message restarts for the next, so the stream goes on.
        let multi_message = job.grammar.as_ref().is_none_or(|(g, _)| g.restarts());
        family.configure_decoder(&mut decoder, multi_message);
    }
    // The call-open detector arms the lazy `auto` tool grammar on the family's trigger (thoughts
    // included) and tells the parser which markers in the answer open a call. A forced grammar
    // claims the answer from its first token, so there every marker is a call.
    let forced = matches!(job.grammar, Some((_, GrammarActivation::OnAnswerStart)));
    let opener = job.tools.as_ref().map(|(family, _)| CallOpener::new(*family, ctx.tok, forced));
    let grammar_session = if let Some((g_spec, act_mode)) = job.grammar.as_ref() {
        if vocab_trie.is_none() {
            let vt = VocabByteTrie::build(ctx.tok, &ctx.stop_ids, ctx.model.config.vocab_size)
                .map_err(|e| (500, e.to_string()))?;
            *vocab_trie = Some(vt);
        }
        let v_sz = vocab_trie.as_ref().map_or(ctx.model.config.vocab_size, |t| t.vocab_size);
        let mut gs = GrammarSession::new(g_spec, act_mode.clone(), false, v_sz).map_err(|e| (400, e.to_string()))?;
        if opener.is_some() {
            gs.use_external_trigger();
        }
        gs.update_channel_gate(decoder.answer_preamble_allowlist(ctx.tok), "");
        Some(gs)
    } else {
        None
    };
    let tool_parser = match &job.tools {
        Some((fam, defs)) => {
            // Kimi's call ids count the calls of the whole conversation: those already in the history come
            // first (counted from the request, not the prompt, whose tokens may hold the marker as plain text)
            let base = if *fam == ToolFamily::Kimi { job.history_calls } else { 0 };
            ToolStreamParser::new(true, *fam, defs.clone(), job.req_id).with_id_base(base)
        }
        None => ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), job.req_id),
    };
    Ok(RequestState { sampler, decoder, loop_guard, grammar_session, tool_parser, call_opener: opener })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCacheConfig;

    /// A one-line chat on a server with a huge `--ctx-size` and an unbounded `max_tokens` reserves a few hundred rows
    /// per layer (not `ctx_size` of them: 4 slots x 131072 rows would zero-fill tens of GB at once), and a prompt that
    /// lands exactly on a capacity boundary is sized past it, so its first decode steps do not reallocate the stores.
    #[test]
    fn serve_reserve_is_bounded_and_clears_the_boundary() {
        let cfg = KvCacheConfig::default();
        let (ctx, unbounded) = (131_072, usize::MAX);
        assert!(cfg.rows_at(reserve_hint(12, unbounded, ctx)) <= 1024);
        assert_eq!(reserve_hint(12, 4, ctx), 16);
        assert_eq!(reserve_hint(100_000, unbounded, 100_100), 100_100, "never above the slot's context");
        for k in [8, 12, 13, 15] {
            let prompt = 1usize << k;
            assert!(cfg.rows_at(reserve_hint(prompt, unbounded, ctx)) > prompt, "2^{k}");
            assert!(cfg.rows_at(reserve_hint(prompt, unbounded, ctx)) <= cfg.rows_at(prompt + 1) + crate::kvcache::KV_GROWTH_STEP, "2^{k}");
        }
    }

    fn text_test_inputs() -> (crate::nn::LlamaModel, crate::tokenizer::Tokenizer, std::sync::Arc<SharedScheduler>) {
        use crate::serve::chat::ChatRenderConfig;
        use std::sync::Arc;

        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let mut model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu).unwrap().load_model().unwrap();
        model.exec_mode = crate::ExecMode::Exact;
        let vocab: String = (1..model.config.vocab_size)
            .map(|i| format!(r#","tok{i}":{i}"#)).collect();
        let tok = crate::tokenizer::Tokenizer::from_json(&crate::json::parse(&format!(
            r###"{{"pre_tokenizer":{{"type":"WhitespaceSplit"}},"model":{{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","vocab":{{"[UNK]":0{vocab}}}}}}}"###,
        )).unwrap()).unwrap();
        let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None).unwrap());
        let sched = SharedScheduler::new(
            "nanbeige".into(), 64, 1, 8, false, None, false, crate::ExecMode::Exact, render,
        );
        (model, tok, sched)
    }

    #[test]
    fn loop_depth_engine_sinks_cannot_poison_even_with_cache_prompt_true() {
        use crate::serve::engine::tick::{run_admit_phase, step_one_prefill};
        use crate::serve::lora_set::AdapterSetKey;
        use crate::serve::profile::ServeProfile;
        use crate::serve::radix::reuse::tests::dummy_job;

        assert!(!AdapterSetKey::default().with_loop_depth(Some(2)).is_static_model_key());
        let (model, tok, sched) = text_test_inputs();
        let ctx = EngineCtx::new(
            &model, &tok, &sched, KvCacheConfig::default(), 32, ServeProfile::Auto, None, 0, 0.0, 0.0,
        ).unwrap();
        let mut state = EngineState::new(&ctx).unwrap();

        // Direct GenerationJob with `cache_prompt: true` and `loop_depth: Some(1)` (bypasses HTTP routes).
        let vocab = model.config.vocab_size as u32;
        let prompt: Vec<u32> = (1u32..=20).map(|i| i % vocab).collect();
        let mut depth_job = dummy_job(prompt.clone());
        depth_job.req_id = 1;
        depth_job.cache_prompt = true;
        depth_job.system_prefix_len = 8;
        depth_job.explicit_prefix_len = Some(16);
        depth_job.max_new = 0;
        depth_job.cache.loop_depth = Some(1);
        let (tx1, rx1) = std::sync::mpsc::channel();
        depth_job.tx = tx1;
        let depth_ns = depth_job.prefix_namespace();
        state.radix.enable_spill();

        run_admit_phase(&ctx, &mut state, Vec::new(), vec![(depth_job, Instant::now())]);
        assert_eq!(state.slots[0].lora.key, AdapterSetKey::default().with_loop_depth(Some(1)));
        assert_eq!(state.slots[0].ns, depth_ns);
        assert_eq!(state.slots[0].active.as_ref().unwrap().sys_anchor_at, Some(8));
        assert_eq!(state.slots[0].active.as_ref().unwrap().shared_anchor_at, Some(16));
        for _ in 0..3 {
            assert!(step_one_prefill(&ctx, &mut state, None) > 0);
        }
        assert!(state.slots[0].active.is_none());
        assert_eq!(state.slots[0].ns, PrefixNamespace::default());
        assert!(state.radix.take_spills().is_empty());
        assert_eq!(state.radix.best_prefix_len(&prompt, prompt.len() - 1, &depth_ns), prompt.len() - 1);
        assert!(rx1.try_iter().any(|ev| matches!(ev, JobEvent::Done { reused_tokens: 0, .. })));

        let mut retry = dummy_job(prompt.clone());
        retry.cache.loop_depth = Some(1);
        retry.max_new = 0;
        run_admit_phase(&ctx, &mut state, Vec::new(), vec![(retry, Instant::now())]);
        assert_eq!(state.slots[0].active.as_ref().unwrap().reused_tokens, prompt.len() - 1);
        assert_eq!(step_one_prefill(&ctx, &mut state, None), 1);
        assert!(state.radix.take_spills().is_empty());

        // Neither radix nor slot prefix lookup for a full-depth request may hit the reduced-depth KV.
        assert_eq!(state.radix.best_prefix_len(&prompt, prompt.len() - 1, &PrefixNamespace::default()), 0);
        let mut full_job = dummy_job(prompt.clone());
        full_job.req_id = 2;
        full_job.cache_prompt = true;
        full_job.max_new = 0;
        let (tx2, rx2) = std::sync::mpsc::channel();
        full_job.tx = tx2;
        assert_eq!(plan_slot_reuse(&state.slots[0], &full_job, true).tokens(), 0);
        run_admit_phase(&ctx, &mut state, Vec::new(), vec![(full_job, Instant::now())]);
        assert_eq!(state.slots[0].active.as_ref().unwrap().reused_tokens, 0);
        assert!(step_one_prefill(&ctx, &mut state, None) > 0);
        assert!(rx2.try_iter().any(|ev| matches!(ev, JobEvent::Done { reused_tokens: 0, .. })));
    }

    #[test]
    fn slot_save_refuses_nonstatic_namespace_and_erase_restores_base() -> Result<()> {
        use crate::serve::profile::ServeProfile;
        use crate::serve::slot_store::{SlotOp, SlotOpKind};

        let (model, tok, sched) = text_test_inputs();
        let ctx = EngineCtx::new(
            &model, &tok, &sched, KvCacheConfig::default(), 32, ServeProfile::Auto, None, 0, 0.0, 0.0,
        )?;
        let mut state = EngineState::new(&ctx)?;
        state.slots[0].ns = PrefixNamespace::new(0, Default::default(), [0; 32], true);
        let dir = crate::tmp_path::TmpPath::dir("slot_save", "namespace");
        let path = dir.join("slot.bin");
        let (tx, rx) = std::sync::mpsc::channel();
        super::super::slot_ops::run_slot_ops(&ctx, &mut state, vec![SlotOp {
            id: 0,
            kind: SlotOpKind::Save { path: path.clone(), filename: "slot.bin".into() },
            tx: tx.clone(),
        }]);
        assert_eq!(
            rx.recv().unwrap(),
            Err((400, "slot 0 holds KV outside the static model namespace; only static-model slots can be saved".into())),
        );
        assert!(!path.exists());
        super::super::slot_ops::run_slot_ops(&ctx, &mut state, vec![SlotOp { id: 0, kind: SlotOpKind::Erase, tx }]);
        assert!(rx.recv().unwrap().is_ok());
        assert_eq!(state.slots[0].ns, PrefixNamespace::default());
        Ok(())
    }

    #[test]
    fn subspace_exact_length_radix_hit_replays_final_token_at_zero_ulp() -> Result<()> {
        use crate::serve::engine::tick::{run_admit_phase, step_one_prefill};
        use crate::serve::profile::ServeProfile;
        use crate::serve::radix::reuse::tests::dummy_job;
        use crate::steer::bank::{HookPoint, SubspaceOverlay, test_bank};

        let (model, tok, sched) = text_test_inputs();
        let ctx = EngineCtx::new(
            &model, &tok, &sched, KvCacheConfig::default(), 32, ServeProfile::Auto, None, 0, 0.0, 0.0,
        )?;
        let prompt = vec![1, 2, 3, 4, 5];
        let bank = test_bank(model.config.hidden_size, crate::Device::Cpu, HookPoint::ReadoutPostNorm);
        let on = bank.select(&[(1, 1.0)])?;
        let off = SubspaceOverlay::default();

        for (producer, consumer) in [(&off, &on), (&on, &off)] {
            let mut state = EngineState::new(&ctx)?;
            let mut producer_cache = model.new_cache();
            let producer_bits = {
                let _overlay = producer.override_readout()?;
                model.forward(&prompt, &mut producer_cache, true)?.to_bits()?
            };
            let prefix = producer_cache.export_shared_prefix()?;
            let ns = PrefixNamespace::default();
            state.radix.insert(prompt.clone(), prefix, None, 0, &ns);
            assert_eq!(state.radix.best_prefix_len(&prompt, prompt.len(), &ns), prompt.len());

            let mut job = dummy_job(prompt.clone());
            job.cache.subspace = consumer.clone();
            job.max_new = 1;
            let (tx, rx) = std::sync::mpsc::channel();
            job.tx = tx;
            assert_eq!(job.prefix_namespace(), ns);
            run_admit_phase(&ctx, &mut state, Vec::new(), vec![(job, Instant::now())]);

            let slot = &state.slots[0];
            let act = slot.active.as_ref().unwrap();
            let n = prompt.len() - 1;
            assert_eq!((act.prefill_pos, act.reused_tokens, slot.cache.len()), (n, n, n));
            assert!(act.next_logits.is_none());
            let cold = {
                let _overlay = consumer.override_readout()?;
                model.forward(&prompt, &mut model.new_cache(), true)?.to_bits()?
            };
            assert_ne!(producer_bits, cold);
            let (steps, sampled_logits) = crate::serve::radix::capture_sample_logits(|| {
                step_one_prefill(&ctx, &mut state, None)
            });
            assert_eq!(steps, 1);
            assert_eq!(sampled_logits, vec![cold]);
            assert!(rx.try_iter().any(|event| matches!(
                event, JobEvent::Done { reused_tokens, completion_tokens: 1, .. } if reused_tokens == n
            )));
        }
        Ok(())
    }

}
