//! Single-slot MTP speculative decode step (Qwen4, DeepSeek2 / GLM, GLM-5) and keeping a slot's
//! MTP state in step with tokens committed by other drafters (n-gram lookup).

use super::{ActiveJob, EngineSlot, emit_verified_token};
use crate::grammar::{GrammarSession, VocabByteTrie};
use crate::mtp::{DEFAULT_MTP_DEPTH_FLOOR, MtpHeadRef, PrunedDraftHead};
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Live active slot count while `slots[slot_idx]`'s [`ActiveJob`] is temporarily taken out by
/// `step_fallback_slot` (`1` for `slot_idx` itself plus every sibling with `active.is_some()`).
#[inline]
pub(super) fn active_slots_for_step(slots: &[EngineSlot], slot_idx: usize) -> usize {
    1 + slots
        .iter()
        .enumerate()
        .filter(|&(i, s)| i != slot_idx && s.active.is_some())
        .count()
}

/// Lossless `0-ULP` MTP speculative verification. `Some(done)` when this step drafted and
/// verified; `None` when the slot is not eligible or the adaptive depth is `0` (the caller then
/// decodes `sampled` another way; an eligible slot counts that token towards the re-probe).
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn mtp_verify_step(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    mtp_draft_k: usize,
    mtp_draft_p_min: f32,
    mtp_min_accept: f32,
    active_slots: usize,
    spec: &crate::serve::spec::SpecCtx<'_>,
    pruned_draft_head: Option<&PrunedDraftHead>,
    mtp_head: Option<MtpHeadRef<'_>>,
    rem_budget: usize,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    sampled: u32,
    metrics: Option<&crate::serve::metrics::ServeMetrics>,
) -> Result<Option<bool>> {
    let prompt_len = act.job.prompt_tokens.len();
    let (Some(mtp), Some(ms), Some(prev_hc)) = (mtp_head, slot.mtp_state.as_mut(), slot.mtp_last_hc.clone()) else {
        return Ok(None);
    };
    if rem_budget == 0
        || !slot.lora.is_additive_or_none()
        || ms.len() + 1 != slot.cached_tokens.len()
        || slot.cache.config_chunk().is_some_and(|c| c <= mtp_draft_k.min(mtp.max_k()))
    {
        return Ok(None);
    }
    let kd = act
        .mtp_stats
        .effective_depth_with_cap(
            spec.depth_cap(mtp_draft_k.min(mtp.max_k()).min(spec.cfg.draft_max), slot.cached_tokens.len(), active_slots),
            mtp_min_accept,
            DEFAULT_MTP_DEPTH_FLOOR,
        )
        .min(rem_budget);
    if kd == 0 {
        act.mtp_stats.note_undrafted_token();
        return Ok(None);
    }
    let mut g_probe = act.grammar_session.as_mut().map(GrammarSession::draft_probe);
    let g_draft = g_probe.as_mut().zip(vocab_trie);
    // Tie-breaker (`FP > Surface > Perf`): bypass `PrunedDraftHead` on non-greedy/sampled
    // requests (`temperature > 0`) as well as active `DraftMaskPlan::Multiple` grammar steps.
    let step_pruned = pruned_draft_head
        .filter(|_| !PrunedDraftHead::should_bypass_temperature(act.job.params.temperature));
    let draft = mtp.propose_draft_with_sampling_and_head(
        model,
        &prev_hc,
        sampled,
        ms,
        stop_ids,
        kd,
        g_draft,
        None,
        mtp_draft_p_min,
        step_pruned,
    )?;
    if draft.is_empty() {
        // `propose` already committed `sampled`'s MTP position.
        act.mtp_stats.note_undrafted_token();
        let cache = slot.cache.require_contiguous_mut()?;
        let next = model.forward(&[sampled], cache, true)?;
        let nhc = cache.take_mtp_hidden();
        {
            let mut roots = cache.arrays();
            if let Some(ref h) = nhc {
                roots.push(h);
            }
            roots.push(&next);
            crate::eval(&roots)?;
        }
        slot.mtp_last_hc = nhc;
        slot.cached_tokens.push(sampled);
        act.next_logits = Some(next);
        return Ok(Some(false));
    }
    let base_len = slot.cache.len();
    let mut verify_in = Vec::with_capacity(1 + draft.len());
    verify_in.push(sampled);
    verify_in.extend_from_slice(&draft);
    let (all_logits, batch_hc) = {
        let cache = slot.cache.require_contiguous_mut()?;
        let all_logits = cache.forward_speculative(model, &verify_in)?;
        let batch_hc = cache
            .take_mtp_hidden()
            .ok_or_else(|| Error::Internal("MTP verify missing captured hidden state".into()))?;
        let mut roots = cache.arrays();
        roots.push(&all_logits);
        roots.push(&batch_hc);
        crate::eval(&roots)?;
        (all_logits, batch_hc)
    };
    slot.cached_tokens.push(sampled);
    let mut step_accepted = 0usize;
    for (i, &d_tok) in draft.iter().enumerate() {
        let row = all_logits.try_slice(0, i, i + 1)?;
        let v_tok = act.sample_one(&row, vocab_trie)?;
        let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok, metrics)?;
        if v_tok == d_tok {
            step_accepted += 1;
        }
        if done || v_tok != d_tok || act.has_pending_close() {
            act.mtp_stats.record_step(draft.len(), step_accepted);
            let keep = base_len + 1 + i;
            slot.cache.require_contiguous_mut()?.truncate_speculative(keep)?;
            slot.cached_tokens.truncate(keep);
            if i > 0 {
                let mtp_in = batch_hc.try_slice(1, 0, i)?;
                mtp.populate_state_only(model, &mtp_in, &draft[..i], ms)?;
            }
            if done {
                let lhc = batch_hc.try_slice(1, i, i + 1)?.try_contiguous()?;
                let mut roots = slot.cache.require_contiguous()?.arrays();
                if i > 0 {
                    roots.extend(ms.arrays());
                }
                roots.push(&lhc);
                crate::eval(&roots)?;
                slot.mtp_last_hc = Some(lhc);
                return Ok(Some(true));
            }
            slot.mtp_last_hc = Some(batch_hc.try_slice(1, i, i + 1)?);
            act.pending_token = Some(v_tok);
            return Ok(Some(false));
        }
        slot.cached_tokens.push(v_tok);
    }
    act.mtp_stats.record_step(draft.len(), step_accepted);
    slot.cache.require_contiguous_mut()?.clear_speculative();
    let n_d = draft.len();
    let mtp_in = batch_hc.try_slice(1, 0, n_d)?;
    mtp.populate_state_only(model, &mtp_in, &draft, ms)?;
    slot.mtp_last_hc = Some(batch_hc.try_slice(1, n_d, n_d + 1)?);
    act.next_logits = Some(all_logits.try_slice(0, n_d, n_d + 1)?);
    Ok(Some(false))
}

/// After another drafter (n-gram lookup) committed `slot.cached_tokens[n0..]` with one batched
/// forward, advance the MTP state over those positions from the hidden states that forward
/// captured, so MTP can draft again on the next step. Clears the state when it cannot follow.
pub(in crate::serve) fn sync_mtp_after_spec(
    model: &LlamaModel,
    mtp_head: Option<MtpHeadRef<'_>>,
    slot: &mut EngineSlot,
    n0: usize,
) -> Result<()> {
    let captured = slot.cache.as_contiguous_mut().and_then(crate::kvcache::KvCache::take_mtp_hidden);
    let Some(ms) = slot.mtp_state.as_mut() else { return Ok(()) };
    let n1 = slot.cached_tokens.len();
    let rows = n1.saturating_sub(n0);
    let advanced = match (mtp_head, slot.mtp_last_hc.as_ref(), captured) {
        (Some(mtp), Some(prev), Some(h)) if rows > 0 && ms.len() + 1 == n0 && h.shape().get(1).is_some_and(|&t| t >= rows) => {
            let h_rows = h.try_slice(1, 0, rows)?;
            Some(mtp.advance_prefill_chunk(model, Some(prev), &h_rows, &slot.cached_tokens[n0..n1], ms)?)
        }
        _ => None,
    };
    match advanced {
        Some(last) => {
            let mut roots = ms.arrays();
            roots.push(&last);
            crate::eval(&roots)?;
            slot.mtp_last_hc = Some(last);
        }
        None => {
            ms.clear();
            slot.mtp_last_hc = None;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCacheConfig;
    use crate::mtp::MtpRequestStats;
    use crate::nn::KvCache;
    use crate::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
    use crate::serve::engine::GenerationJob;
    use crate::serve::radix::{RewindRingConfig, SlotRewindRing};
    use crate::serve::tools::{ToolFamily, ToolStreamParser};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn make_active_job(req_id: u64) -> ActiveJob {
        let (tx, _rx) = std::sync::mpsc::channel();
        ActiveJob {
            job: GenerationJob {
                cache: Default::default(),
                req_id,
                prompt_tokens: vec![1; 4],
                system_prefix_len: 0,
                history_calls: 0,
                explicit_prefix_len: None,
                cache_prompt: false,
                stream: false,
                protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
                split_reasoning: false,
                max_new: 16,
                loop_guard: None,
                params: Default::default(),
                custom_dry_breakers: false,
                seed: 0,
                stop_strings: Vec::new(),
                grammar: None,
                tools: None,
                ext: Default::default(),
                lora: Default::default(),
                media: Vec::new(),
                audio: Vec::new(),
                cancelled: Arc::new(AtomicBool::new(false)),
                tx,
            },
            reused_tokens: 0,
            prefill_pos: 4,
            sys_anchor_at: None,
            shared_anchor_at: None,
            body_anchor_at: None,
            prompt_anchor_at: None,
            next_logits: None,
            pending_token: None,
            sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
            completion_tokens: 0,
            decoder: TokenStreamDecoder::new(
                ThoughtProtocol::XmlThink { prefilled_open: false },
                false,
                Vec::new(),
            ),
            loop_guard: None,
            emitted_answer: String::new(),
            grammar_session: None,
            tool_parser: ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), 1),
            call_opener: None,
            enqueued_at: Instant::now(),
            started_at: Instant::now(),
            prefill_done_at: None,
            first_token_at: None,
            last_token_at: None,
            pld_miss: false,
            mtp_stats: Default::default(),
            spec_stats: Default::default(),
        }
    }

    fn make_slot(id: usize, active: Option<ActiveJob>) -> EngineSlot {
        EngineSlot {
            id,
            cache: KvCache::new(1, KvCacheConfig::default()).into(),
            mtp_state: None,
            mtp_last_hc: None,
            draft: None,
            cached_tokens: Vec::new(),
            system_anchor: None,
            shared_anchor: None,
            body_anchor: None,
            prompt_anchor: None,
            last_used: 0,
            active,
            shifted_keep: None,
            lora: Default::default(),
            ns: Default::default(),
            cache_gen: 0,
            rewind_ring: SlotRewindRing::new(id, RewindRingConfig::default()),
        }
    }

    #[test]
    fn loop_guard_verified_tail_stops_after_trigger_with_untriggered_bit_parity() -> Result<()> {
        use crate::Array;
        use crate::serve::batch_sample::verify_mtp_slots;
        use crate::serve::radix::capture_sample_logits;
        use crate::serve::loop_guard::{LoopGuardConfig, LoopGuardState, tests::build_test_tokenizer};

        let tok = build_test_tokenizer(&["<think>", "</think>"], &[])?;
        let protocol = ThoughtProtocol::XmlThink { prefilled_open: true };
        let draft = [u32::from(b'x'), u32::from(b'y')];
        let mut rows = Vec::new();
        for &token in &draft {
            let mut values = vec![f32::NEG_INFINITY; tok.vocab_size()];
            values[token as usize] = 1.0;
            rows.push(Array::from_slice(&values, &[1, values.len()], crate::Device::Cpu)?);
        }

        let run = |guard, budget| -> Result<_> {
            let mut act = make_active_job(0);
            let (tx, _rx) = std::sync::mpsc::channel();
            act.job.tx = tx;
            act.decoder = TokenStreamDecoder::new(protocol, true, Vec::new());
            act.job.max_new = 64;
            act.loop_guard = if guard {
                Some(LoopGuardState::new(LoopGuardConfig::default(), protocol, &tok, &[], 64, None, budget)?)
            } else {
                None
            };
            let mut slots = [make_slot(0, Some(act))];
            let (mut outcomes, bits) = capture_sample_logits(|| {
                verify_mtp_slots(&tok, &[], None, &mut slots, &[(0, 1, &draft, rows.clone())], None)
            });
            let outcome = outcomes.remove(0)?;
            let act = slots[0].active.as_ref().ok_or_else(|| crate::Error::Internal("missing test slot".into()))?;
            Ok((outcome, bits, act.has_pending_close(), act.completion_tokens, slots[0].cached_tokens.clone()))
        };
        let (off, off_bits, off_pending, off_count, off_kv) = run(false, None)?;
        let (monitoring, monitor_bits, monitor_pending, monitor_count, monitor_kv) = run(true, None)?;
        assert_eq!(off_bits, monitor_bits);
        assert_eq!(off_kv, monitor_kv);
        assert_eq!(off_count, monitor_count);
        assert_eq!(off.step_accepted, monitoring.step_accepted);
        assert!(!off_pending && !monitor_pending && !monitoring.rejected_or_done);
        assert_eq!(monitor_count, 2);

        let (cut, bits, pending, count, kv) = run(true, Some(1))?;
        assert!(cut.rejected_or_done && !cut.done && pending);
        assert_eq!((cut.step_accepted, cut.stop_idx, cut.rejected_tok, count), (1, 0, draft[0], 1));
        assert_eq!(bits, off_bits[..1]);
        assert_eq!(kv, [1]);
        Ok(())
    }

    #[test]
    fn active_slots_for_step_counts_taken_slot_plus_live_siblings() {
        let mut slots: Vec<EngineSlot> = (0..10).map(|id| make_slot(id, None)).collect();
        // Only slot 0 is running (its `active` was taken out by `step_fallback_slot`).
        assert_eq!(active_slots_for_step(&slots, 0), 1);
        // Activate 3 siblings (slots 1, 2, 3) -> live concurrency is 4.
        for (i, s) in slots.iter_mut().enumerate().take(4).skip(1) {
            s.active = Some(make_active_job(i as u64));
        }
        assert_eq!(active_slots_for_step(&slots, 0), 4);
        // Activate 5 more siblings (slots 4..9) -> live concurrency is 9 (EWMA cap = 0).
        for (i, s) in slots.iter_mut().enumerate().take(9).skip(4) {
            s.active = Some(make_active_job(i as u64));
        }
        assert_eq!(active_slots_for_step(&slots, 0), 9);
        // Verify EWMA concurrency cap at those exact live counts.
        let mut st = MtpRequestStats::default();
        assert_eq!(st.effective_depth_ewma(3, 0.12, DEFAULT_MTP_DEPTH_FLOOR, 512, 1), 3);
        assert_eq!(st.effective_depth_ewma(3, 0.12, DEFAULT_MTP_DEPTH_FLOOR, 512, 4), 2);
        assert_eq!(st.effective_depth_ewma(3, 0.12, DEFAULT_MTP_DEPTH_FLOOR, 512, 9), 0);
    }
    #[test]
    fn spec_ctx_k_max_tapers_and_reenables_after_a_live_slot_leaves() {
        use crate::serve::spec::{SpecConfig, SpecCounters, SpecCtx, SpecSource};
        let mut slot = make_slot(0, None);
        let mut act = make_active_job(0);
        let counters = SpecCounters::default();
        let ctx = SpecCtx {
            cfg: SpecConfig { max_ctx: 131_072, max_slots: 2, ngram_draft_max: 4, ..Default::default() },
            counters: &counters, draft: None, sidecar: None, target_vocab: 16, media_placeholder: None,
            min_accept: 0.12,
        };
        for source in [SpecSource::Sidecar, SpecSource::DraftModel, SpecSource::Ngram] {
            for (len, expected) in [(32_767, 4), (32_768, 3), (65_536, 2), (131_072, 1), (131_073, 0)] {
                slot.cache.as_contiguous_mut().unwrap().len = len;
                assert_eq!(ctx.k_max(&slot, &mut act, source, 1), expected);
            }
            slot.cache.as_contiguous_mut().unwrap().len = 65_536;
            assert_eq!(ctx.k_max(&slot, &mut act, source, 3), 0);
            assert_eq!(ctx.k_max(&slot, &mut act, source, 2), 2);
        }
    }

}
