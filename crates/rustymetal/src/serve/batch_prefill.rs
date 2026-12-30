//! Continuous-batching prefill piggyback helpers for [`super::batch_step`] and [`super::radix`].
//!
//! Packs 1 prefilling slot (`512..=2048` prompt tokens) into the same ragged
//! `forward_batch_tokens_selected` pass as `B - 1` active decoding slots (`1 + forced_run` tokens
//! each), so all decoding slots ride for free on the prefill chunk's single model-weight read.

use super::engine::tick::EngineCtx;
use super::engine::{JobEvent, SharedScheduler, pick_next_prefill_slot};
use super::profile::CoopChunkPolicy;
use super::radix::{
    ActiveJob, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixAnchor, RadixPrefixCache,
    capture_slot_checkpoint, late_bind_radix_prefix, next_prefill_end,
    publish_completed_anchors,
};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::mtp::{MtpHeadRef, MtpState};
use crate::{Array, Error, Result};
use std::sync::{atomic::Ordering, mpsc};
use std::time::Instant;

/// Prefill chunk selected to piggyback onto a batched decode forward pass.
pub(super) struct PiggybackPrefill {
    pub(super) idx: usize,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) tokens: Vec<u32>,
    pub(super) tile_capped: bool,
}

/// Outcome of committing one evaluated prefill chunk on a slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PrefillOutcome {
    /// More prompt tokens remain before decoding can begin.
    Intermediate,
    /// Prompt finished and `max_new == 0` (already sent `JobEvent::Done`).
    DoneMaxNewZero,
    /// Prompt finished and `act.next_logits` is populated for first-token sampling.
    ReadyToDecode,
}

/// Select at most one eligible prefilling slot from `fallback_slots` (shortest remaining prompt
/// first) to piggyback onto the active decode batch, removing it from `fallback_slots`.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_piggyback_prefill(
    model: &LlamaModel,
    chunk_policy: CoopChunkPolicy,
    pending_queue: usize,
    active_decode_rows: usize,
    any_active_stream_decode: bool,
    allow_prefix_reuse: bool,
    radix: &mut RadixPrefixCache,
    clock: u64,
    slots: &mut [EngineSlot],
    fallback_slots: &mut Vec<usize>,
) -> Option<PiggybackPrefill> {
    let chosen = pick_next_prefill_slot(fallback_slots.iter().filter_map(|&idx| {
        let slot = &slots[idx];
        let act = slot.active.as_ref()?;
        if act.job.needs_slot_step()
            || (allow_prefix_reuse && act.job.cache_prompt && !act.job.has_media()
                && act.job.cache.reasoning.as_ref()
                    .is_some_and(|turn| turn.needs_rewind_checkpoint(act.prefill_pos)))
        {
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
    let special =
        model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::Specialized;
    let cache_ok = !special || (!slot.cache.is_windowed() && !slot.cache.is_quantised());
    if !cache_ok {
        return None;
    }
    let mut act = slot.active.take()?;
    late_bind_radix_prefix(model, radix, clock, slot, &mut act, allow_prefix_reuse, None);
    let prompt_len = act.job.prompt_tokens.len();
    let start = act.prefill_pos;
    if start >= prompt_len {
        slot.active = Some(act);
        return None;
    }
    // `forward` splits calls longer than the cache's chunk; the batched forward does not
    let slot_chunk = slot.cache.config_chunk().map(|c| c.max(1));
    let step_prefill_chunk = chunk_policy.chunk_for_tick(
        true,
        pending_queue,
        active_slots,
        total_slots,
        any_non_stream,
        any_long_prompt,
        active_decode_rows,
        any_active_stream_decode,
        slot_chunk,
    );
    let anchors = [
        act.sys_anchor_at,
        act.shared_anchor_at,
        act.body_anchor_at,
        act.prompt_anchor_at,
    ];
    let end = next_prefill_end(start, step_prefill_chunk, prompt_len, &anchors);
    let ceil = chunk_policy.prefill_chunk.min(chunk_policy.mem_ceiling);
    let uncapped_chunk = slot_chunk.map_or(ceil, |c| ceil.min(c));
    let uncapped_end = next_prefill_end(start, uncapped_chunk, prompt_len, &anchors);
    let tile_capped = chunk_policy.uses_tile_slack(true) && end < uncapped_end;
    // a non-causal image block runs in the single-slot path, whole
    if end <= start || (model.whole_images_per_forward() && act.job.prompt_tokens[start..].iter().any(|&t| crate::vision::media::is_media(t))) {
        slot.active = Some(act);
        return None;
    }
    let tokens = act.job.prompt_tokens[start..end].to_vec();
    slot.active = Some(act);
    fallback_slots.retain(|&i| i != chosen);
    Some(PiggybackPrefill { idx: chosen, start, end, tokens, tile_capped })
}

/// Advance Qwen4 `blk.N` MTP state lazily for an evaluated/pending prefill chunk `chunk` starting
/// at `prefill_pos`. Returns the new `mtp_last_hc` to include in `crate::eval(&roots)`.
pub(super) fn advance_prefill_mtp(
    model: &LlamaModel,
    mtp_head: Option<MtpHeadRef<'_>>,
    slot: &mut EngineSlot,
    prefill_pos: usize,
    chunk: &[u32],
    ch_hc: Option<Array>,
) -> Result<Option<Array>> {
    match (mtp_head, slot.mtp_state.as_mut(), ch_hc) {
        (Some(mtp), Some(ms), Some(ch_hc))
            if (prefill_pos == 0 && ms.is_empty())
                || (prefill_pos > 0
                    && ms.len() + 1 == prefill_pos
                    && slot.mtp_last_hc.is_some()) =>
        {
            let _lora = slot.lora.override_guard();
            let prev = if prefill_pos == 0 { None } else { slot.mtp_last_hc.as_ref() };
            Ok(Some(mtp.advance_prefill_chunk(model, prev, &ch_hc, chunk, ms)?))
        }
        (_, ms_opt, _) => {
            if let Some(ms) = ms_opt {
                ms.clear();
            }
            Ok(None)
        }
    }
}

/// Commit one evaluated prefill chunk on `slot`, publishing any hit prefix anchors into `radix`.
/// Returns `(outcome, should_pin_rewind_anchor)` so callers with `&mut [EngineSlot]` can capture
/// the pinned host rewind anchor at this exact prefill boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_prefill_chunk(
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    end: usize,
    logits: Array,
    new_last_hc: Option<Array>,
    allow_prefix_reuse: bool,
    radix: &mut RadixPrefixCache,
    clock: u64,
    sched: Option<&SharedScheduler>,
) -> Result<(PrefillOutcome, bool)> {
    let prompt_len = act.job.prompt_tokens.len();
    slot.mtp_last_hc = new_last_hc;
    slot.cached_tokens.extend_from_slice(&act.job.prompt_tokens[act.prefill_pos..end]);
    act.prefill_pos = end;
    let export_mtp = |s: &EngineSlot| -> Option<(MtpState, Option<Array>)> {
        match (s.mtp_state.as_ref(), s.mtp_last_hc.as_ref()) {
            (Some(ms), Some(hc)) if ms.len() + 1 == s.cached_tokens.len() => {
                Some((ms.clone(), Some(hc.clone())))
            }
            _ => None,
        }
    };
    if act.sys_anchor_at == Some(end) {
        let cache = slot.cache.require_contiguous()?;
        slot.system_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
        if allow_prefix_reuse
            && act.job.cache_prompt
            && act.job.cache.loop_depth.is_none()
            && let Ok(shared) = cache.export_shared_prefix()
        {
            radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock, &slot.lora.key);
        }
    }
    if act.shared_anchor_at == Some(end) {
        let cache = slot.cache.require_contiguous()?;
        slot.shared_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
        if allow_prefix_reuse
            && act.job.cache_prompt
            && act.job.cache.loop_depth.is_none()
            && let Ok(shared) = cache.export_shared_prefix()
        {
            radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock, &slot.lora.key);
        }
    }
    if act.body_anchor_at == Some(end) {
        let cache = slot.cache.require_contiguous()?;
        slot.body_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
    }
    if act.prompt_anchor_at == Some(end) {
        let cache = slot.cache.require_contiguous()?;
        slot.prompt_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
    }
    let pin_anchor = allow_prefix_reuse
        && act.job.cache_prompt
        && act.job.cache.loop_depth.is_none()
        && slot.cache.has_recurrent_state()
        && slot.shifted_keep.is_none()
        && (act.sys_anchor_at == Some(end)
            || act.shared_anchor_at == Some(end)
            || (end == prompt_len && !slot.rewind_ring.has_pinned_anchor()));
    if end == prompt_len
        && allow_prefix_reuse
        && act.job.cache_prompt
        && act.job.cache.loop_depth.is_none()
        && prompt_len >= MIN_LEARNED_PREFIX_TOKENS
    {
        radix.record_prompt(slot.cached_tokens.clone());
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
        s.update_slot(slot.id, true, Some(act.job.req_id), slot.cached_tokens.len(), act.completion_tokens);
    }
    if end < prompt_len {
        return Ok((PrefillOutcome::Intermediate, pin_anchor));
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
        return Ok((PrefillOutcome::DoneMaxNewZero, pin_anchor));
    }
    act.next_logits = Some(logits);
    Ok((PrefillOutcome::ReadyToDecode, pin_anchor))
}

/// Phase 5b (done): log request throughput, publish completed anchors, capture turn-end ring
/// checkpoint, and mark the slot idle.
pub(super) fn complete_slot(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: &mut u64,
    slots: &mut [EngineSlot], slot_idx: usize, act: &mut ActiveJob,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    let slot_id = slots[slot_idx].id;
    eprintln!(
        "[slot {slot_id}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode{}{})",
        act.job.req_id,
        act.job.prompt_tokens.len(),
        act.reused_tokens,
        n_gen,
        elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s,
        act.mtp_stats.log_suffix(),
        act.spec_stats.log_suffix()
    );
    ctx.sched.metrics.record_completion(act);
    *clock += 1;
    slots[slot_idx].last_used = *clock;
    let excised = crate::serve::chat::render::reasoning_cache::finish_turn(ctx, radix, &mut slots[slot_idx], act, *clock);
    if excised {
        act.spec_stats.sidecar = None;
    } else if ctx.allow_prefix_reuse && act.job.cache_prompt && act.job.cache.loop_depth.is_none() {
        publish_completed_anchors(
            &slots[slot_idx],
            radix,
            act.job.prompt_tokens.len(),
            true,
            *clock,
        );
    }
    if !act.job.cancelled.load(Ordering::Relaxed) {
        let _ = capture_slot_checkpoint(
            slots,
            slot_idx,
            false,
            ctx.allow_prefix_reuse,
            act.job.cache_prompt && act.job.cache.loop_depth.is_none(),
            ctx.rewind_ring,
            *clock,
            Some(ctx.sched),
        );
    }
    ctx.sched.update_slot(slot_id, false, None, slots[slot_idx].cached_tokens.len(), n_gen);
    ctx.sched.update_slot_rewind(slot_id, slots[slot_idx].rewind_ring.status());
    crate::serve::radix::prefix_diag::record_finished(ctx.sched, &slots[slot_idx], act, excised);
    if let Some(anchor) = &act.job.cache.response_anchor {
        record_response_anchor(&slots[slot_idx], radix, act, anchor, *clock, ctx.allow_prefix_reuse);
    }
    if let Some(done) = act.job.cache.completion.take() {
        let _ = act.job.tx.send(done);
    }
}

fn record_response_anchor(
    slot: &EngineSlot, radix: &mut RadixPrefixCache, act: &ActiveJob,
    anchor: &super::responses::store::PendingAnchor, clock: u64, allow_prefix_reuse: bool,
) {
    use super::responses::store::WeakKvAnchor;
    if slot.shifted_keep.is_some()
        || !allow_prefix_reuse
        || !act.job.cache_prompt
        || act.job.cache.loop_depth.is_some()
        || act.job.cancelled.load(Ordering::Relaxed)
    {
        return;
    }
    let tokens = &act.job.prompt_tokens[..anchor.token_len];
    if !slot.cache.has_recurrent_state()
        && slot.mtp_state.is_none()
        && slot.cached_tokens.starts_with(tokens)
        && radix.weak_prefix(tokens, &slot.lora.key).is_none()
        && let Some(cache) = slot.cache.as_contiguous()
        && let Ok(shared) = cache.export_shared_stateless_at(tokens.len())
    {
        // Completion is the first point at which a Responses anchor can be published.
        radix.insert(tokens.to_vec(), shared, None, clock, &slot.lora.key);
    }
    let handle = radix.weak_prefix(tokens, &slot.lora.key).map(WeakKvAnchor::Radix).or_else(|| {
        slot.rewind_ring.best_match(
            slot.id, slot.cache_gen, &slot.lora.key, &slot.cached_tokens,
            tokens, tokens.len(), slot.cache.len(),
        ).filter(|checkpoint| checkpoint.token_len == tokens.len()).map(|checkpoint| WeakKvAnchor::Turn(std::sync::Arc::downgrade(&checkpoint)))
    });
    if let Some(handle) = handle {
        let _ = anchor.handle.set(handle);
    }
}

pub(super) fn fail_slot(
    model: &LlamaModel, kv_cfg: KvCacheConfig, sched: &SharedScheduler,
    slot: &mut EngineSlot, req_id: u64, tx: &mpsc::Sender<JobEvent>, err: &Error,
) {
    eprintln!("[slot {}] req #{req_id}: error: {err}", slot.id);
    let _ = tx.send(JobEvent::Error { code: 500, message: err.to_string() });
    if let Ok(mut fresh) = model.new_cache_with(kv_cfg) {
        fresh.set_radix_owner_id(sched.radix_owner_id());
        fresh.qwen4_capture_res_hc = slot.mtp_state.is_some();
        slot.cache = fresh.into();
    }
    if let Some(ms) = slot.mtp_state.as_mut() {
        ms.clear();
    }
    slot.mtp_last_hc = None;
    slot.cached_tokens.clear();
    slot.shifted_keep = None;
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.active = None;
    slot.invalidate_rewind_ring(Some(sched));
    sched.update_slot(slot.id, false, None, 0, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn fail_slot_clears_shifted_keep() {
        use super::fail_slot;
        use crate::kvcache::{KvCache, KvCacheConfig};
        use crate::nn::LlamaModel;
        use crate::serve::engine::SharedScheduler;
        use crate::serve::radix::{EngineSlot, RewindRingConfig, SlotRewindRing};
        use crate::{Array, Device, Error};
        use std::sync::Arc;

        let cfg_json = r#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 10000.0
        }"#;
        let mcfg = crate::nn::Config::from_json(&crate::json::parse(cfg_json).unwrap()).unwrap();
        let mut arrays = std::collections::HashMap::new();
        for (name, shape, val) in [
            ("model.embed_tokens.weight", &[32usize, 16][..], 0.01f32),
            ("model.layers.0.input_layernorm.weight", &[16], 1.0),
            ("model.layers.0.self_attn.q_proj.weight", &[16, 16], 0.01),
            ("model.layers.0.self_attn.k_proj.weight", &[16, 16], 0.01),
            ("model.layers.0.self_attn.v_proj.weight", &[16, 16], 0.01),
            ("model.layers.0.self_attn.o_proj.weight", &[16, 16], 0.01),
            ("model.layers.0.post_attention_layernorm.weight", &[16], 1.0),
            ("model.layers.0.mlp.gate_proj.weight", &[32, 16], 0.01),
            ("model.layers.0.mlp.up_proj.weight", &[32, 16], 0.01),
            ("model.layers.0.mlp.down_proj.weight", &[16, 32], 0.01),
            ("model.norm.weight", &[16], 1.0),
        ] {
            let n: usize = shape.iter().product();
            arrays.insert(name.to_string(), Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap());
        }
        let model = LlamaModel::from_weights(mcfg, &crate::nn::Weights::from_arrays(arrays), Device::Cpu).unwrap();
        let sched = SharedScheduler::new(
            "t".into(), 64, 1, 8, false, None, false, crate::ExecMode::Exact,
            Arc::new(crate::serve::chat::ChatRenderConfig {
                sort_tools: false, reasoning_policy: Default::default(), reasoning: Default::default(),
                use_jinja: false, default_template: None, tool_use_template: None,
                default_kwargs: Vec::new(), is_qwen4: false, default_tools_aware: false,
                default_reads_effort: false, default_small4_effort: false, default_v15_effort: false,
                default_harmony: false, default_nemotron: false,
            }),
        );
        let mut slot = EngineSlot {
            id: 0,
            cache: KvCache::new(1, KvCacheConfig::default()).into(),
            mtp_state: None,
            mtp_last_hc: None,
            draft: None,
            cached_tokens: vec![1, 2, 3, 4],
            system_anchor: None,
            shared_anchor: None,
            body_anchor: None,
            prompt_anchor: None,
            last_used: 0,
            active: None,
            shifted_keep: Some(2),
            lora: Default::default(),
            cache_gen: 0,
            rewind_ring: SlotRewindRing::new(0, RewindRingConfig::default()),
        };
        let (tx, _rx) = std::sync::mpsc::channel();
        fail_slot(&model, KvCacheConfig::default(), &sched, &mut slot, 42, &tx, &Error::Internal("boom".into()));
        assert_eq!(slot.shifted_keep, None);
        assert!(slot.cached_tokens.is_empty());
    }
}
