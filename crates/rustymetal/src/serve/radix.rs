//! Cross-slot Copy-on-Write LRU Radix Prefix KV Cache and Lossless Prompt-Lookup Speculative
//! Draft Generator for `rustymetal serve`.
//!
//! - [`RadixPrefixCache`] stores up to `MAX_RADIX_ENTRIES` evaluated [`KvSharedPrefix`] checkpoints
//!   keyed by token prefixes across all server slots. When any slot finishes prefilling a system
//!   prompt, explicit `cache_control` / `cache_prefix_tokens` boundary, or learned LCP prefix, it
//!   publishes a CoW handle so any other slot (even concurrently!) can adopt the longest matching
//!   prefix in `O(layers)` without copying KV bytes or re-prefilling.
//! - [`step_slot`] runs single-slot decode, delegating draft-model / n-gram speculation to
//!   `spec::single_slot_step` (lossless verification, O(1) KV rollback on rejection).

use super::chat::TokenStreamDecoder;
use super::engine::{GenerationJob, JobEvent};
use super::tools::opener::{CallOpener, TokenText, route_answer};
use super::tools::{ToolCallDelta, ToolStreamParser};
use crate::grammar::{GrammarSession, HostMaskStep, VocabByteTrie};
use crate::kvcache::KvPrefixSnapshot;
use crate::nn::LlamaModel;
use crate::mtp::{MtpRequestStats, MtpState};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain, sample_chain_f32_in_place};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

/// Minimum shared-prefix extension (beyond an already-matched anchor) for automatic LCP anchor
/// learning on hybrid/recurrent models without explicit `cache_control` / `cache_prefix_tokens`.
pub(super) const MIN_LEARNED_PREFIX_TOKENS: usize = 16;

/// Pre-closure body anchor slack (`max_reuse - BODY_TAIL_SLACK`) captured on long recurrent prompts
/// so validation retries that append error feedback before `<|im_end|>\n<|im_start|>assistant\n`
/// still hit the full document body instead of falling back to the short system/learned prefix.
pub(super) const BODY_TAIL_SLACK: usize = 12;

#[derive(Clone)]
pub(super) struct PrefixAnchor {
    pub(super) tokens: Vec<u32>,
    pub(super) snap: KvPrefixSnapshot,
    pub(super) mtp_last_hc: Option<Array>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum AnchorKind {
    System,
    Shared,
    Body,
    Prompt,
}

#[derive(Clone)]
pub(super) enum ReusePlan {
    Fresh,
    Continue(usize),
    TruncateStateless(usize),
    RestoreAnchor(AnchorKind, usize),
    RestoreRing {
        checkpoint: std::sync::Arc<crate::kvcache::rewind::TurnCheckpoint>,
        token_len: usize,
        cache_gen: u64,
    },
}

impl ReusePlan {
    pub(super) fn tokens(&self) -> usize {
        match self {
            ReusePlan::Fresh => 0,
            ReusePlan::Continue(n)
            | ReusePlan::TruncateStateless(n)
            | ReusePlan::RestoreAnchor(_, n)
            | ReusePlan::RestoreRing { token_len: n, .. } => *n,
        }
    }
}

pub(super) struct ActiveJob {
    pub(super) job: GenerationJob,
    pub(super) reused_tokens: usize,
    pub(super) prefill_pos: usize,
    pub(super) sys_anchor_at: Option<usize>,
    pub(super) shared_anchor_at: Option<usize>,
    pub(super) body_anchor_at: Option<usize>,
    pub(super) prompt_anchor_at: Option<usize>,
    pub(super) next_logits: Option<Array>,
    pub(super) pending_token: Option<u32>,
    pub(super) sampler: SamplerState,
    pub(super) completion_tokens: usize,
    pub(super) decoder: TokenStreamDecoder,
    pub(super) emitted_answer: String,
    pub(super) grammar_session: Option<GrammarSession>,
    pub(super) tool_parser: ToolStreamParser,
    /// Where tool calls open (arms the lazy tool grammar, gates the parser); `None` without tools.
    pub(super) call_opener: Option<CallOpener>,
    pub(super) enqueued_at: Instant,
    pub(super) started_at: Instant,
    pub(super) prefill_done_at: Option<Instant>,
    pub(super) first_token_at: Option<Instant>,
    pub(super) last_token_at: Option<Instant>,
    pub(super) pld_miss: bool,
    pub(super) mtp_stats: MtpRequestStats,
    pub(super) spec_stats: super::spec::SpecRequestStats,
}

impl ActiveJob {
    /// Whether the grammar is masking this slot now. A lazy `auto` tool grammar stays dormant
    /// until its call-open token, and a dormant one must not cost the slot GPU batch sampling,
    /// batched MTP depth or stochastic drafting.
    pub(super) fn grammar_engaged(&self) -> bool {
        self.grammar_session.as_ref().is_some_and(GrammarSession::is_active)
    }
}

pub(super) struct EngineSlot {
    pub(super) id: usize,
    pub(super) cache: super::paged::SlotKv,
    pub(super) mtp_state: Option<MtpState>,
    pub(super) mtp_last_hc: Option<Array>,
    /// Per-slot `--draft-model` KV state (`None` without a draft model).
    pub(super) draft: Option<super::spec::SlotDraftState>,
    pub(super) cached_tokens: Vec<u32>,
    pub(super) system_anchor: Option<PrefixAnchor>,
    pub(super) shared_anchor: Option<PrefixAnchor>,
    pub(super) body_anchor: Option<PrefixAnchor>,
    pub(super) prompt_anchor: Option<PrefixAnchor>,
    pub(super) last_used: u64,
    pub(super) active: Option<ActiveJob>,
    /// Set by a context shift (`--context-shift`): only the first `n` cached rows still match a
    /// fresh prefill of `cached_tokens`; the slot is cut back to them before any reuse.
    pub(super) shifted_keep: Option<usize>,
    /// Adapter set of the KV held by `cache` (and of the active job's forwards).
    pub(super) lora: super::lora_set::SlotLora,
    /// Monotonic generation bumped whenever `cache` is reset, imported, shifted, or poisoned.
    pub(super) cache_gen: u64,
    /// Per-slot pageable host-memory turn-boundary rewind ring (0 wired Metal RAM for inactive entries).
    pub(super) rewind_ring: ring::SlotRewindRing,
}

impl EngineSlot {
    /// Bump `cache_gen` and drop every entry in this slot's rewind ring, syncing telemetry.
    pub(in crate::serve) fn invalidate_rewind_ring(&mut self, sched: Option<&super::engine::SharedScheduler>) {
        self.cache_gen = self.cache_gen.wrapping_add(1);
        let freed = self.rewind_ring.clear();
        if let Some(s) = sched {
            s.metrics.sub_rewind_bytes(freed as u64);
            s.update_slot_rewind(self.id, self.rewind_ring.status());
        }
    }
}

pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

mod mtp_step;
pub(super) mod reuse;
pub(super) mod prefix_diag;
pub(super) use prefix_diag::peer_prefix_lcp;
pub(in crate::serve) mod ring;
pub(super) use reuse::{
    apply_reuse_plan, import_radix_hit_into_slot, late_bind_radix_prefix,
    plan_slot_reuse, resume_mtp, select_idle_slot,
};
pub(in crate::serve) use ring::{
    RewindRingConfig, SlotRewindRing, SlotRewindStatus, cancel_active_slot, capture_slot_checkpoint,
};

pub(super) fn next_prefill_end(
    pos: usize,
    chunk: usize,
    prompt_len: usize,
    anchors: &[Option<usize>],
) -> usize {
    let mut end = (pos + chunk).min(prompt_len);
    for &b in anchors.iter().flatten() {
        if b > pos && b < end {
            end = b;
        }
    }
    end
}

/// Publish a slot's completed `body_anchor` and `prompt_anchor` (or stateless `max_reuse` prefix)
/// into `RadixPrefixCache` AFTER decoding finishes (or before eviction), avoiding any CoW buffer
/// sharing during the request's own decode loop while ensuring cross-slot and interleaved retries
/// hit the full 14k+ prompt anchor instead of a short learned prefix.
pub(super) fn publish_completed_anchors(
    slot: &EngineSlot,
    radix: &mut RadixPrefixCache,
    prompt_len: usize,
    include_prompt: bool,
    clock: u64,
) {
    let Some(cache) = slot.cache.as_contiguous() else { return };
    if slot.shifted_keep.is_some() {
        return;
    }
    // The MTP state cut to `n` tokens, with the hidden state at `n - 1` when the anchor kept it
    // (otherwise a hit re-derives it, see `resume_mtp`).
    let mtp_at = |n: usize, lhc: Option<&Array>| -> Option<(MtpState, Option<Array>)> {
        let ms = slot.mtp_state.as_ref()?;
        if n == 0 || ms.len() < n - 1 {
            return None;
        }
        let mut ms_sub = ms.clone();
        ms_sub.truncate(n - 1);
        crate::eval(&ms_sub.arrays()).ok()?;
        Some((ms_sub, lhc.cloned()))
    };
    let mut published_any = false;
    for anch in [slot.body_anchor.as_ref(), slot.prompt_anchor.as_ref().filter(|_| include_prompt)].into_iter().flatten() {
        let n = anch.tokens.len();
        if n > 0
            && n <= cache.len()
            && slot.cached_tokens.starts_with(&anch.tokens)
            && let Ok(shared) = cache.export_shared_from_snapshot(&anch.snap)
        {
            radix.insert(
                anch.tokens.clone(),
                shared,
                mtp_at(n, anch.mtp_last_hc.as_ref()),
                clock,
                &slot.lora.key,
            );
            published_any = true;
        }
    }
    if !published_any && !cache.has_recurrent_state() && prompt_len > 1 {
        let n = (prompt_len - 1).min(cache.len()).min(slot.cached_tokens.len());
        if n >= MIN_LEARNED_PREFIX_TOKENS
            && let Ok(shared) = cache.export_shared_stateless_at(n)
        {
            radix.insert(slot.cached_tokens[..n].to_vec(), shared, mtp_at(n, None), clock, &slot.lora.key);
        }
    }
}

pub(super) fn sample_one(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    seed: u64,
    step: usize,
    ext: &mut super::logprobs::SampleExt,
) -> Result<u32> {
    #[cfg(test)]
    let observed = super::http_audio_exact::observe_logits(logits)?;
    let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = Key::new(seed).fold_in(s32);
    let biased = ext.biased(logits)?;
    let logits = biased.as_ref().unwrap_or(logits);
    let tok = sample_core(logits, params, sampler, grammar, key, ext)?;
    #[cfg(test)]
    super::http_audio_exact::observe_sample(observed, tok);
    ext.record(tok);
    Ok(tok)
}

fn sample_core(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    key: Key,
    ext: &mut super::logprobs::SampleExt,
) -> Result<u32> {
    if let Some((gs, trie)) = grammar {
        let vocab = logits.size();
        let mut need_dense = false;
        let step = gs.mask_evaluated_row(logits, trie)?;
        ext.capture_mask(&step);
        match step {
            HostMaskStep::Forced(only_tok) => {
                if params.mirostat == 2 {
                    sampler.mirostat_mu = reference::ops::add(
                        sampler.mirostat_mu,
                        reference::ops::mul(params.mirostat_eta, params.mirostat_tau),
                    );
                }
                return Ok(only_tok);
            }
            HostMaskStep::Sparse(pairs) => {
                if let Some(tok) = reference::sampler::sample_token_sparse(pairs, vocab, params, sampler, key.0)
                    .map_err(Error::InvalidArgument)?
                {
                    return Ok(tok);
                }
                need_dense = true;
            }
            HostMaskStep::Masked(row) => return sample_chain_f32_in_place(row, params, sampler, key),
            HostMaskStep::Dormant => {}
        }
        if need_dense {
            return sample_chain_f32_in_place(gs.materialize_sparse_into_dense(vocab), params, sampler, key);
        }
    }
    ext.capture_logits(logits)?;
    sample_chain(logits, params, sampler, key)
}

pub(super) fn flush_pending_mtp(mtp_state: Option<&MtpState>, mtp_last_hc: Option<&Array>) -> Result<()> {
    let mut roots: Vec<&Array> = mtp_state.map_or_else(Vec::new, MtpState::arrays);
    if let Some(h) = mtp_last_hc {
        roots.push(h);
    }
    if roots.iter().any(|a| !a.is_evaluated()) {
        crate::eval(&roots)?;
    }
    Ok(())
}

fn send_delta(
    tx: &mpsc::Sender<JobEvent>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ToolCallDelta>,
    logprobs: Vec<super::logprobs::TokenLogprob>,
) -> bool {
    if reasoning.is_empty() && content.is_empty() && tool_calls.is_empty() && logprobs.is_empty() {
        return true;
    }
    tx.send(JobEvent::Delta { reasoning, content, tool_calls, logprobs }).is_ok()
}

fn observe_turn(act: &mut ActiveJob, reasoning: &str, content: &str, tool_call: bool) {
    let cache = &mut act.job.cache;
    if cache.layout.is_some() {
        cache.thought_seen |= !reasoning.is_empty();
        if cache.visible.len() + content.len() <= 128 << 10 {
            cache.visible.push_str(content);
        }
    }
    if let Some(turn) = cache.reasoning.as_mut() {
        turn.observe(reasoning, content, tool_call);
    }
}

fn complete_turn(act: &mut ActiveJob, event: JobEvent) {
    if act.job.cache.response_anchor.is_some() {
        act.job.cache.completion = Some(event);
        return;
    }
    if let Some(turn) = act.job.cache.reasoning.as_ref() {
        if turn.anchor.is_some() {
            act.job.cache.completion = Some(event);
            return;
        }
        turn.remember(act.tool_parser.completed_calls());
    }
    let _ = act.job.tx.send(event);
}

/// Emit one verified token through `act.decoder`, `act.grammar_session`, `act.tool_parser`, and
/// `act.job.tx`. Returns `Ok(true)` if the job finished (`stop`, `tool_calls`, `max_new`, or
/// client disconnect), or `Ok(false)` to continue decoding.
pub(super) fn emit_verified_token(
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    prompt_len: usize,
    act: &mut ActiveJob,
    sampled: u32,
    metrics: Option<&super::metrics::ServeMetrics>,
) -> Result<bool> {
    act.sampler.accept(sampled);
    let unseen = act.grammar_session.as_ref().is_some_and(|gs| !gs.is_active());
    if let (Some(gs), Some(trie)) = (act.grammar_session.as_mut(), vocab_trie) {
        gs.accept_token(trie, sampled)?;
    }
    let out = act.decoder.push_token(tok, stop_ids, sampled)?;
    let lps = act.job.ext.take_for_emit(sampled, out.stopped_by_token);
    if !out.stopped_by_token {
        act.completion_tokens += 1;
        let now = Instant::now();
        if act.first_token_at.is_none() {
            act.first_token_at = Some(now);
            act.last_token_at = Some(now);
        } else {
            if let Some(prev) = act.last_token_at
                && let Some(m) = metrics
            {
                m.record_decode_itl(now.saturating_duration_since(prev));
            }
            act.last_token_at = Some(now);
        }
    }
    if !out.content_delta.is_empty() {
        act.emitted_answer.push_str(&out.content_delta);
    }
    if let Some(gs) = act.grammar_session.as_mut() {
        gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
    }
    if act.decoder.take_block_boundary() {
        act.tool_parser.start_block();
    }
    // The call-open detector sees every token's own text, thoughts included.
    let piece = match act.call_opener {
        Some(_) => tok.token_piece_bytes(sampled, false)?,
        None => Vec::new(),
    };
    let message_end = act.decoder.take_tool_message_end();
    let step = TokenText {
        sampled: Some(sampled),
        piece: &piece,
        reasoning: &out.reasoning_delta,
        content: &out.content_delta,
        unseen,
        message_end,
    };
    let (vis_content, tc_deltas) =
        route_answer(act.call_opener.as_mut(), act.grammar_session.as_mut(), &mut act.tool_parser, step);
    observe_turn(act, &out.reasoning_delta, &vis_content, !tc_deltas.is_empty());
    if act.tool_parser.take_call_boundary() {
        act.decoder.tool_call_boundary();
    }
    if !send_delta(&act.job.tx, out.reasoning_delta, vis_content, tc_deltas, lps) {
        act.job.cancelled.store(true, Ordering::Relaxed);
        return Ok(true);
    }
    if out.stopped && (act.completion_tokens < act.job.max_new || !act.tool_parser.is_buffering_call()) {
        let (tail_c, tail_tc) = act.tool_parser.finish();
        observe_turn(act, "", &tail_c, !tail_tc.is_empty());
        let _ = send_delta(&act.job.tx, String::new(), tail_c, tail_tc, Vec::new());
        let reason = if act.tool_parser.has_tool_calls() {
            "tool_calls"
        } else {
            "stop"
        };
        complete_turn(act, JobEvent::Done {
            finish_reason: reason,
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
            tool_calls: act.tool_parser.completed_calls().to_vec(),
        });
        return Ok(true);
    }
    if act.completion_tokens >= act.job.max_new {
        let (rf, cf) = act.decoder.finish_on_length(tok)?;
        let (vis_cf, tc_f) = route_answer(
            act.call_opener.as_mut(),
            None,
            &mut act.tool_parser,
            TokenText { reasoning: &rf, content: &cf, ..TokenText::default() },
        );
        let tail_c = act.tool_parser.finish_on_length();
        let combined_c = format!("{vis_cf}{tail_c}");
        observe_turn(act, &rf, &combined_c, !tc_f.is_empty());
        let _ = send_delta(&act.job.tx, rf, combined_c, tc_f, Vec::new());
        // A turn cut by the token budget reports `length` even when calls were parsed: the last
        // call may be truncated.
        let reason = "length";
        complete_turn(act, JobEvent::Done {
            finish_reason: reason,
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
            tool_calls: act.tool_parser.completed_calls().to_vec(),
        });
        return Ok(true);
    }
    Ok(false)
}

/// Execute one cooperative prefill chunk or one token (with Rank 8 Grammar PDA forced-token
/// batched fast-forward and lossless Prompt-Lookup speculative verification up to `M <= 4`)
/// decode step on `slot`.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_slot(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    prefill_chunk: usize,
    allow_prefix_reuse: bool,
    allow_spec_lookup: bool,
    mtp_draft_k: usize,
    mtp_draft_p_min: f32,
    mtp_min_accept: f32,
    pruned_draft_head: Option<&crate::mtp::PrunedDraftHead>,
    spec: &super::spec::SpecCtx<'_>,
    radix: &mut RadixPrefixCache,
    ring_cfg: RewindRingConfig,
    sched: &super::engine::SharedScheduler,
    clock: u64,
    slots: &mut [EngineSlot],
    slot_idx: usize,
    act: &mut ActiveJob,
) -> Result<bool> {
    let allow_spec_lookup = allow_spec_lookup && act.job.allow_spec();
    let sidecar = act.job.allow_spec() && spec.sidecar.is_some();
    let allow_prefix_reuse = allow_prefix_reuse && !act.job.is_aux() && act.job.cache.loop_depth.is_none();
    if let Some(head) = spec.sidecar.filter(|_| act.job.allow_spec())
        && !act.spec_stats.sidecar_checked
    {
        head.check_adapter(model)?;
        act.spec_stats.sidecar_checked = true;
        act.spec_stats.sidecar = Some(Box::default());
    }
    if sidecar {
        slots[slot_idx].cache.require_contiguous_mut()?.set_mtp_capture(true);
    }
    let mtp_head = model
        .mtp_head()
        .filter(|_| act.job.allow_spec() && mtp_draft_k > 0 && model.adapter.is_none());
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos < prompt_len {
        let (outcome, pin_anchor) = {
            let slot = &mut slots[slot_idx];
            reuse::late_bind_radix_prefix(model, radix, clock, slot, act, allow_prefix_reuse, Some(sched));
            if sidecar {
                slot.cache.require_contiguous_mut()?.set_mtp_capture(true);
            }
            let end = next_prefill_end(
                act.prefill_pos,
                prefill_chunk,
                prompt_len,
                &[
                    act.sys_anchor_at,
                    act.shared_anchor_at,
                    act.body_anchor_at,
                    act.prompt_anchor_at,
                    act.job.cache.reasoning.as_ref().and_then(|turn| turn.anchor),
                ],
            );
            let end = if model.whole_images_per_forward() { crate::vision::media::whole_image_end(&act.job.prompt_tokens, act.prefill_pos, end) } else { end };
            let generation_end = prompt_len.saturating_add(act.job.max_new).min(sched.ctx_size);
            if allow_prefix_reuse && act.job.cache_prompt && !act.job.has_media()
                && let Some(turn) = act.job.cache.reasoning.as_mut()
            {
                turn.capture(slot, &act.job.prompt_tokens[..act.prefill_pos], slot.mtp_last_hc.as_ref(), ring_cfg, sched, model, generation_end);
            }
            let chunk = &act.job.prompt_tokens[act.prefill_pos..end];
            let logits = super::loop_depth::forward(model, slot.cache.require_contiguous_mut()?, chunk, act.job.cache.loop_depth)?;
            let ch_hc = slot.cache.require_contiguous_mut()?.qwen4_last_res_hc.take();
            let new_last_hc = if sidecar {
                super::spec_sidecar::last_hidden(ch_hc, model.config.hidden_size, None)?
            } else {
                super::batch_prefill::advance_prefill_mtp(model, mtp_head, slot, act.prefill_pos, chunk, ch_hc)?
            };
            {
                let mut extra = Vec::new();
                if let Some(ms) = slot.mtp_state.as_ref() {
                    extra.extend(ms.arrays());
                }
                if let Some(ref lhc) = new_last_hc {
                    extra.push(lhc);
                }
                if end == prompt_len && act.job.max_new > 0 {
                    extra.push(&logits);
                }
                slot.cache.require_contiguous()?.eval_arrays(&extra)?;
            }
            if allow_prefix_reuse && act.job.cache_prompt && !act.job.has_media()
                && let Some(turn) = act.job.cache.reasoning.as_mut()
            {
                turn.capture(slot, &act.job.prompt_tokens[..end], new_last_hc.as_ref(), ring_cfg, sched, model, generation_end);
            }
            super::batch_prefill::finish_prefill_chunk(
                slot,
                act,
                end,
                logits,
                new_last_hc,
                allow_prefix_reuse,
                radix,
                clock,
                None,
            )?
        };
        if pin_anchor || outcome != super::batch_prefill::PrefillOutcome::Intermediate {
            let _ = capture_slot_checkpoint(
                slots,
                slot_idx,
                pin_anchor,
                allow_prefix_reuse,
                act.job.cache_prompt,
                ring_cfg,
                clock,
                Some(sched),
            );
        }
        match outcome {
            super::batch_prefill::PrefillOutcome::Intermediate => return Ok(false),
            super::batch_prefill::PrefillOutcome::DoneMaxNewZero => return Ok(true),
            super::batch_prefill::PrefillOutcome::ReadyToDecode => {}
        }
    }
    let active_slots = mtp_step::active_slots_for_step(slots, slot_idx);
    let slot = &mut slots[slot_idx];

    let sampled = if let Some(tok) = act.pending_token.take() {
        tok
    } else {
        let logits = act
            .next_logits
            .take()
            .ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
        if let Some(gs) = act.grammar_session.as_mut() {
            gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
        }
        let step_idx = act.completion_tokens;
        let g_arg = match (act.grammar_session.as_mut(), vocab_trie) {
            (Some(gs), Some(tr)) => Some((gs, tr)),
            _ => None,
        };
        let s = sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx, &mut act.job.ext)?;
        if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, s, Some(&sched.metrics))? {
            flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
            return Ok(true);
        }
        s
    };

    let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);

    // Rank 8 Forced-Token Batched Fast-Forward (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §5):
    // When the active grammar PDA deterministically forces a multi-token chain `[t_0, ..., t_{k-1}]`
    // (100% acceptance without evaluating logits at intermediate forced tokens, works on BOTH
    // stateless AND hybrid/recurrent Qwen4/Qwen3.5/Inkling2 models!), emit the forced run and
    // advance `[sampled, t_0, ..., t_{k-1}]` in ONE batched `model.forward` pass!
    if rem_budget > 0
        && act.job.stop_strings.is_empty()
        && let (Some(gs), Some(trie)) = (act.grammar_session.as_ref(), vocab_trie)
    {
        let forced_run = gs.peek_forced_run(trie, rem_budget)?;
        if !forced_run.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + forced_run.len());
            batch_in.push(sampled);
            for &ftok in &forced_run {
                if act.job.params.mirostat == 2 {
                    act.sampler.mirostat_mu = reference::ops::add(
                        act.sampler.mirostat_mu,
                        reference::ops::mul(act.job.params.mirostat_eta, act.job.params.mirostat_tau),
                    );
                }
                act.mtp_stats.forced_tokens += 1;
                if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, ftok, Some(&sched.metrics))? {
                    flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
                    return Ok(true);
                }
                batch_in.push(ftok);
            }
            let next = super::loop_depth::forward(model, slot.cache.require_contiguous_mut()?, &batch_in, act.job.cache.loop_depth)?;
            let ff_last_hc = if sidecar {
                super::spec_sidecar::last_hidden(slot.cache.require_contiguous_mut()?.take_mtp_hidden(), model.config.hidden_size, None)?
            } else {
                match (
                    mtp_head,
                    slot.mtp_state.as_mut(),
                    slot.mtp_last_hc.as_ref(),
                    slot.cache.require_contiguous_mut()?.qwen4_last_res_hc.take(),
                ) {
                    (Some(mtp), Some(ms), Some(prev), Some(ch_hc))
                        if ms.len() + 1 == slot.cached_tokens.len() =>
                    {
                        Some(mtp.advance_prefill_chunk(model, Some(prev), &ch_hc, &batch_in, ms)?)
                    }
                    (_, ms_opt, _, _) => {
                        if let Some(ms) = ms_opt {
                            ms.clear();
                        }
                        None
                    }
                }
            };
            {
                let mut roots = slot.cache.require_contiguous()?.arrays();
                if let Some(ms) = slot.mtp_state.as_ref() {
                    roots.extend(ms.arrays());
                }
                if let Some(ref lhc) = ff_last_hc {
                    roots.push(lhc);
                }
                roots.push(&next);
                crate::eval(&roots)?;
            }
            slot.mtp_last_hc = ff_last_hc;
            slot.cached_tokens.extend_from_slice(&batch_in);
            act.next_logits = Some(next);
            return Ok(false);
        }
    }

    // Lossless `0-ULP` MTP speculative verification (Qwen4, DeepSeek2 / GLM, GLM-5).
    if allow_spec_lookup
        && let Some(done) = mtp_step::mtp_verify_step(
            model, tok, stop_ids, vocab_trie, mtp_draft_k, mtp_draft_p_min, mtp_min_accept, active_slots, spec, pruned_draft_head, mtp_head, rem_budget, slot, act, sampled, Some(&sched.metrics),
        )?
    {
        return Ok(done);
    }

    // Generic speculation (draft model / n-gram lookup); with an MTP head it runs on the steps
    // where MTP did not draft, and the MTP state then follows the committed tokens.
    if allow_spec_lookup && (sidecar || !slot.cache.has_recurrent_state()) && rem_budget > 1 {
        let is_moe = model.config.moe.is_some();
        let n0 = slot.cached_tokens.len();
        if let Some(done) =
            super::spec::single_slot_step(spec, model, tok, stop_ids, vocab_trie, is_moe, slot, act, sampled, Some(&sched.metrics), active_slots)?
        {
            if spec.sidecar.is_none() {
                mtp_step::sync_mtp_after_spec(model, mtp_head, slot, n0)?;
            }
            return Ok(done);
        }
    }

    let next = super::loop_depth::forward(model, slot.cache.require_contiguous_mut()?, &[sampled], act.job.cache.loop_depth)?;
    let single_lhc = if sidecar {
        super::spec_sidecar::last_hidden(slot.cache.require_contiguous_mut()?.take_mtp_hidden(), model.config.hidden_size, None)?
    } else {
        match (
            mtp_head,
            slot.mtp_state.as_mut(),
            slot.mtp_last_hc.as_ref(),
            slot.cache.require_contiguous_mut()?.qwen4_last_res_hc.take(),
        ) {
            (Some(mtp), Some(ms), Some(prev), Some(ch_hc))
                if ms.len() + 1 == slot.cached_tokens.len() =>
            {
                Some(mtp.advance_prefill_chunk(model, Some(prev), &ch_hc, &[sampled], ms)?)
            }
            (_, ms_opt, _, _) => {
                if let Some(ms) = ms_opt {
                    ms.clear();
                }
                None
            }
        }
    };
    {
        let mut roots = slot.cache.require_contiguous()?.arrays();
        if let Some(ms) = slot.mtp_state.as_ref() {
            roots.extend(ms.arrays());
        }
        if let Some(ref h) = single_lhc {
            roots.push(h);
        }
        roots.push(&next);
        crate::eval(&roots)?;
    }
    slot.mtp_last_hc = single_lhc;
    slot.cached_tokens.push(sampled);
    act.next_logits = Some(next);
    Ok(false)
}
pub(super) mod cache;
pub(crate) use cache::RadixPrefixCache;
pub(in crate::serve) use cache::default_radix_max_bytes;
