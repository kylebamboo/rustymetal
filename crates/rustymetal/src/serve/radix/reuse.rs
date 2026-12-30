//! Slot prefix-anchor planning, O(1) prefix rewind, and longest-prefix slot selection for
//! `rustymetal serve`.

use super::cache::SharedMtpPrefix;
use super::ring::RewindRingConfig;
use super::prefix_diag::reusable_cached_tokens;
use super::{
    ActiveJob, AnchorKind, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixAnchor, PrefixNamespace, RadixPrefixCache, ReusePlan,
    common_prefix_len,
};
use crate::kvcache::rewind::{RestoreRejectReason, restore_checkpoint_into_cache};
use crate::kvcache::KvCacheConfig;
use crate::kvcache::shared_trunk::ScopedKvPrefix;
use crate::nn::LlamaModel;
use crate::serve::engine::{GenerationJob, SharedScheduler};
use crate::Result;

/// Import a `RadixPrefixCache` CoW prefix (and optional MTP state/hidden anchor) into `slot`.
/// Restores full hybrid/recurrent state (GDN, N-gram PLE history, QSA KV, MTP) atomically.
/// A partial (stateless) hit brings the entry's MTP state cut to the hit without the last hidden
/// state; [`resume_mtp`] re-derives it.
pub(in crate::serve) fn import_radix_hit_into_slot(
    slot: &mut EngineSlot,
    prompt_tokens: &[u32],
    rn: usize,
    shared_pfx: &ScopedKvPrefix,
    shared_mtp: SharedMtpPrefix,
    ns: &PrefixNamespace,
    sched: Option<&SharedScheduler>,
) -> Result<usize> {
    let cache = slot.cache.require_contiguous_mut()?;
    let capture = cache.qwen4_capture_res_hc || slot.mtp_state.is_some();
    cache.import_scoped_shared_prefix(shared_pfx, ns.digest())?;
    cache.set_mtp_capture(capture);
    if slot.mtp_state.is_some() {
        match shared_mtp {
            Some((ms, lhc)) => {
                slot.mtp_state = Some(ms);
                slot.mtp_last_hc = lhc;
            }
            None => {
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.clear();
                }
                slot.mtp_last_hc = None;
            }
        }
    }
    slot.ns = ns.clone();
    slot.cached_tokens.clear();
    slot.cached_tokens.extend_from_slice(&prompt_tokens[..rn]);
    slot.system_anchor = None;
    slot.shared_anchor = Some(PrefixAnchor {
        tokens: prompt_tokens[..rn].to_vec(),
        snap: shared_pfx.snapshot().clone(),
        mtp_last_hc: slot.mtp_last_hc.clone(),
    });
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.invalidate_rewind_ring(sched);
    Ok(rn)
}

/// Re-derive a slot's MTP drafting state after a prefix rewind left it without the hidden state
/// of the last cached position (a partial prefix reuse or partial radix hit on a stateless cache)
/// or dropped the deep MTP blocks' carried rows. The last `B` cached tokens (`B` = MTP blocks) are
/// cut from the KV cache and run through the main model again (base model only: the slot must
/// hold adapter-free KV), and the MTP state is re-populated from the recovered hidden states.
/// Where that is not possible (recurrent caches, adapters) a state without its hidden is cleared,
/// as before. On a forward error the slot is left consistent (cache, tokens, cleared MTP state).
pub(in crate::serve) fn resume_mtp(model: &LlamaModel, slot: &mut EngineSlot) -> Result<()> {
    let EngineSlot { cache, mtp_state, mtp_last_hc, cached_tokens, lora, shared_anchor, .. } = slot;
    let Some(ms) = mtp_state.as_mut() else { return Ok(()) };
    let Some(cache) = cache.as_contiguous_mut() else { return Ok(()) };
    let n = cached_tokens.len();
    let have_hc = mtp_last_hc.is_some() && ms.len() + 1 == n;
    if n == 0 || (have_hc && !ms.needs_rebuild()) {
        return Ok(());
    }
    let head = model.mtp_head().filter(|_| model.adapter.is_none());
    let start = n.saturating_sub(ms.num_blocks());
    let rerun = head.filter(|_| {
        lora.is_additive_or_none() && !cache.has_recurrent_state() && cache.len() == n
    });
    let Some(head) = rerun.filter(|_| ms.rewind_for_rebuild(start)) else {
        if !have_hc {
            ms.clear();
            *mtp_last_hc = None;
        }
        return Ok(());
    };
    *mtp_last_hc = None;
    let tail = cached_tokens[start..n].to_vec();
    let res = (|| -> Result<crate::Array> {
        let _lora = lora.override_guard();
        cache.truncate_stateless(start)?;
        cache.set_mtp_capture(true);
        let _logits = model.forward(&tail, cache, true)?;
        let h = cache
            .take_mtp_hidden()
            .ok_or_else(|| crate::Error::Internal("MTP resume: forward captured no hidden state".into()))?;
        let last = head.advance_prefill_chunk(model, None, &h, &tail, ms)?;
        let mut roots = cache.arrays();
        roots.extend(ms.arrays());
        roots.push(&last);
        crate::eval(&roots)?;
        Ok(last)
    })();
    match res {
        Ok(last) => {
            if let Some(a) = shared_anchor.as_mut().filter(|a| a.tokens.len() == n) {
                a.mtp_last_hc = Some(last.clone());
            }
            *mtp_last_hc = Some(last);
            Ok(())
        }
        Err(e) => {
            cached_tokens.truncate(cache.len());
            ms.clear();
            Err(e)
        }
    }
}

/// Late-bind a shared prefix published into `radix` by an earlier sibling slot (e.g. slot 0 in a
/// concurrent cold `B > 1` wave) right before a cold slot runs its first prefill chunk.
pub(in crate::serve) fn late_bind_radix_prefix(
    model: &LlamaModel,
    radix: &mut RadixPrefixCache,
    clock: u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    allow_prefix_reuse: bool,
    sched: Option<&SharedScheduler>,
) -> Option<usize> {
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos != 0
        || act.reused_tokens != 0
        || !allow_prefix_reuse
        || !act.job.cache_prompt
        || prompt_len <= 1
    {
        return None;
    }
    let ns = act.job.prefix_namespace();
    if slot.ns != ns {
        return None;
    }
    let (rn, shared_pfx, shared_mtp) = radix.lookup(&act.job.prompt_tokens, act.job.max_prefix_reuse(), clock, &ns)?;
    if rn == 0 {
        return None;
    }
    import_radix_hit_into_slot(slot, &act.job.prompt_tokens, rn, &shared_pfx, shared_mtp, &ns, sched).ok()?;
    if act.job.allow_native_mtp() && let Err(e) = resume_mtp(model, slot) {
        eprintln!("[slot {}] req #{}: MTP resume failed: {e}", slot.id, act.job.req_id);
        if let Some(ms) = slot.mtp_state.as_mut() {
            ms.clear();
        }
        slot.mtp_last_hc = None;
    }
    let rn = slot.cached_tokens.len();
    if rn == 0 {
        return None;
    }
    act.reused_tokens = rn;
    act.prefill_pos = rn;
    for anch in [
        &mut act.sys_anchor_at,
        &mut act.shared_anchor_at,
        &mut act.body_anchor_at,
        &mut act.prompt_anchor_at,
    ] {
        if anch.is_some_and(|n| n <= rn) {
            *anch = None;
        }
    }
    eprintln!(
        "[slot {}] req #{}: late-bound radix prefix ({rn} tokens)",
        slot.id, act.job.req_id
    );
    Some(rn)
}

pub(in crate::serve) fn plan_slot_reuse(
    slot: &EngineSlot,
    job: &GenerationJob,
    allow_prefix_reuse: bool,
) -> ReusePlan {
    let cached = reusable_cached_tokens(slot);
    if !allow_prefix_reuse
        || !job.cache_prompt
        || job.prompt_tokens.len() <= 1
        || cached.is_empty()
        || slot.ns != job.prefix_namespace()
    {
        return ReusePlan::Fresh;
    }
    let max_reuse = job.max_prefix_reuse();
    if cached.len() <= max_reuse && job.prompt_tokens.starts_with(cached) {
        if cached.len() == slot.cached_tokens.len() {
            return ReusePlan::Continue(cached.len());
        }
        if !slot.cache.has_recurrent_state() {
            return ReusePlan::TruncateStateless(cached.len());
        }
    }
    if !slot.cache.has_recurrent_state() {
        let lcp = common_prefix_len(cached, &job.prompt_tokens).min(max_reuse);
        return if lcp > 0 {
            ReusePlan::TruncateStateless(lcp)
        } else {
            ReusePlan::Fresh
        };
    }
    let valid_anchor = |a: &PrefixAnchor| -> Option<usize> {
        let n = a.tokens.len();
        (n > 0
            && n <= max_reuse
            && n <= slot.cache.len()
            && n <= cached.len()
            && cached.starts_with(&a.tokens)
            && job.prompt_tokens.starts_with(&a.tokens))
        .then_some(n)
    };
    let best_anchor = [
        slot.prompt_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Prompt)),
        slot.body_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Body)),
        slot.shared_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Shared)),
        slot.system_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::System)),
    ]
    .into_iter()
    .flatten()
    .max_by_key(|&(n, _)| n);
    let best_ring = slot.rewind_ring.best_match(
        slot.id,
        slot.cache_gen,
        &slot.ns,
        cached,
        &job.prompt_tokens,
        max_reuse,
        slot.cache.len().min(cached.len()),
    );
    let anchor_len = best_anchor.map_or(0, |(n, _)| n);
    if let Some(cp) = best_ring
        && cp.token_len >= anchor_len
    {
        let token_len = cp.token_len;
        return ReusePlan::RestoreRing {
            checkpoint: cp,
            token_len,
            cache_gen: slot.cache_gen,
        };
    }
    match best_anchor {
        Some((n, kind)) => ReusePlan::RestoreAnchor(kind, n),
        None => ReusePlan::Fresh,
    }
}

pub(in crate::serve) fn apply_reuse_plan(
    model: &LlamaModel,
    kv_cfg: KvCacheConfig,
    ring_cfg: RewindRingConfig,
    sched: Option<&SharedScheduler>,
    slot: &mut EngineSlot,
    plan: ReusePlan,
) -> Result<usize> {
    let reset_fresh = |slot: &mut EngineSlot| -> Result<()> {
        let owner = sched
            .map(|s| s.radix_owner_id())
            .unwrap_or_else(|| slot.cache.as_contiguous().map_or(0, crate::kvcache::KvCache::radix_owner_id));
        let mut fresh = model.new_cache_with(kv_cfg)?;
        fresh.set_radix_owner_id(owner);
        fresh.qwen4_capture_res_hc = slot.mtp_state.is_some();
        slot.cache = fresh.into();
        if let Some(ms) = slot.mtp_state.as_mut() {
            ms.clear();
        }
        slot.mtp_last_hc = None;
        slot.cached_tokens.clear();
        slot.invalidate_rewind_ring(sched);
        Ok(())
    };
    let reused = match plan {
        ReusePlan::Continue(n) => {
            if let Some(ms) = slot.mtp_state.as_mut() {
                ms.truncate(n.saturating_sub(1));
            }
            n
        }
        ReusePlan::TruncateStateless(n) => {
            if slot.cache.require_contiguous_mut()?.truncate_stateless(n).is_ok() {
                slot.cached_tokens.truncate(n);
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.truncate(n.saturating_sub(1));
                }
                slot.mtp_last_hc = None;
                n
            } else {
                reset_fresh(slot)?;
                0
            }
        }
        ReusePlan::RestoreAnchor(kind, n) => {
            let anch = match kind {
                AnchorKind::System => slot.system_anchor.as_ref().cloned(),
                AnchorKind::Shared => slot.shared_anchor.as_ref().cloned(),
                AnchorKind::Body => slot.body_anchor.as_ref().cloned(),
                AnchorKind::Prompt => slot.prompt_anchor.as_ref().cloned(),
            };
            if let Some(an) = anch
                && slot.cache.require_contiguous_mut()?.restore_prefix(&an.snap).is_ok()
            {
                slot.cached_tokens.truncate(n);
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.truncate(n.saturating_sub(1));
                }
                slot.mtp_last_hc = an.mtp_last_hc;
                let freed = slot.rewind_ring.prune_after_rewind(&slot.cached_tokens, n);
                if let Some(s) = sched {
                    s.metrics.sub_rewind_bytes(freed as u64);
                    s.update_slot_rewind(slot.id, slot.rewind_ring.status());
                }
                n
            } else {
                reset_fresh(slot)?;
                0
            }
        }
        ReusePlan::RestoreRing {
            checkpoint,
            token_len,
            cache_gen,
        } => {
            let restore_res = if slot.cache_gen != cache_gen
                || slot.rewind_ring.bound_gen() != slot.cache_gen
                || slot.ns != *slot.rewind_ring.bound_namespace()
            {
                Err(RestoreRejectReason::StaleCacheGen)
            } else if checkpoint.token_len != token_len
                || !slot.cached_tokens.starts_with(&checkpoint.tokens)
            {
                Err(RestoreRejectReason::PrefixTokenMismatch)
            } else if let Some(cache) = slot.cache.as_contiguous_mut() {
                restore_checkpoint_into_cache(
                    cache,
                    &checkpoint,
                    ring_cfg.arch_fingerprint,
                    ring_cfg.kv_quant_tag,
                    model.device,
                )
            } else {
                Err(RestoreRejectReason::StaleCacheGen)
            };
            match restore_res {
                Ok(restored_hc) => {
                    slot.cached_tokens.truncate(token_len);
                    if let Some(ms) = slot.mtp_state.as_mut() {
                        ms.truncate(token_len.saturating_sub(1));
                    }
                    slot.mtp_last_hc = restored_hc;
                    let freed = slot.rewind_ring.prune_after_rewind(&slot.cached_tokens, token_len);
                    slot.rewind_ring.record_hit();
                    if let Some(s) = sched {
                        s.metrics.inc_rewind_hit();
                        s.metrics.sub_rewind_bytes(freed as u64);
                        s.update_slot_rewind(slot.id, slot.rewind_ring.status());
                    }
                    token_len
                }
                Err(reason) => {
                    eprintln!(
                        "[slot {}] rewind ring: restore rejected ({}); falling back to fresh prefill",
                        slot.id,
                        reason.as_str()
                    );
                    reset_fresh(slot)?;
                    if let Some(s) = sched {
                        s.metrics.inc_rewind_miss();
                    }
                    0
                }
            }
        }
        ReusePlan::Fresh => {
            let wrong_layers = slot.cache.as_contiguous().is_some_and(|c| c.poisoned || c.num_layers() != model.cache_layers());
            if !slot.cached_tokens.is_empty() || !slot.cache.is_empty() || wrong_layers {
                if slot.cache.has_recurrent_state()
                    && ring_cfg.is_enabled()
                    && let Some(s) = sched
                {
                    s.metrics.inc_rewind_miss();
                }
                reset_fresh(slot)?;
            }
            0
        }
    };
    for anch in [
        &mut slot.system_anchor,
        &mut slot.shared_anchor,
        &mut slot.body_anchor,
        &mut slot.prompt_anchor,
    ] {
        if anch
            .as_ref()
            .is_some_and(|a| a.tokens.len() > reused || !slot.cached_tokens.starts_with(&a.tokens))
        {
            *anch = None;
        }
    }
    Ok(reused)
}

pub(in crate::serve) fn select_idle_slot(
    slots: &[EngineSlot],
    job: &GenerationJob,
    allow_prefix_reuse: bool,
    radix_reuse: usize,
) -> Option<usize> {
    if allow_prefix_reuse && job.cache_prompt && job.prompt_tokens.len() > 1 {
        let max_reuse = job.max_prefix_reuse();
        let ns = job.prefix_namespace();
        let best_prefix = slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .filter_map(|(i, s)| {
                let cached = reusable_cached_tokens(s);
                let cached_len = cached.len();
                let slot_n = s.cache.reusable_prefix(plan_slot_reuse(s, job, true).tokens());
                let eff_n = slot_n.max(radix_reuse);
                let lcp = if s.ns == ns {
                    common_prefix_len(cached, &job.prompt_tokens).min(max_reuse)
                } else {
                    0
                };
                let protect_hot = (!s.rewind_ring.is_empty() || cached_len >= 1024)
                    && lcp.saturating_mul(2) < cached_len;
                let tier = if eff_n > 0 {
                    (2u8, eff_n)
                } else if lcp >= MIN_LEARNED_PREFIX_TOKENS && !protect_hot {
                    (1u8, lcp)
                } else {
                    return None;
                };
                // Prefer native in-place reuse only when the slot beats radix reuse, wastes 0
                // tokens, or holds no rewind ring with <= 1024 wasted tokens (so short side-calls
                // never evict a hot coding slot while another slot sits empty or cheaper).
                let wasted_if_native = cached_len.saturating_sub(slot_n);
                let native = u8::from(
                    slot_n > 0
                        && slot_n >= radix_reuse
                        && (slot_n > radix_reuse
                            || wasted_if_native == 0
                            || (s.rewind_ring.is_empty() && wasted_if_native <= 1024)),
                );
                let wasted = if native != 0 {
                    wasted_if_native
                } else {
                    cached_len
                };
                Some((
                    i,
                    tier,
                    native,
                    std::cmp::Reverse(wasted),
                    lcp,
                    s.last_used,
                ))
            })
            .max_by_key(|&(_, tier, native, keep_short, lcp, lu)| {
                (tier, native, keep_short, lcp, std::cmp::Reverse(lu))
            })
            .map(|(i, _, _, _, _, _)| i);
        if best_prefix.is_some() {
            return best_prefix;
        }
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.active.is_none())
        .min_by_key(|(_, s)| {
            let cached_len = reusable_cached_tokens(s).len();
            (
                cached_len > 0,
                !s.rewind_ring.is_empty(),
                cached_len,
                s.last_used,
            )
        })
        .map(|(i, _)| i)
}

#[cfg(test)]
pub(in crate::serve) mod tests {
    use super::*;
    use crate::kvcache::KvCache;
    use crate::kvcache::rewind::{TurnCheckpoint, hash_tokens};
    use crate::linear::LinearState;
    use crate::serve::chat::ThoughtProtocol;
    use crate::serve::radix::SlotRewindRing;
    use crate::{Array, Device};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

    pub(in crate::serve) fn dummy_job(prompt_tokens: Vec<u32>) -> GenerationJob {
        let (tx, _rx) = mpsc::channel();
        GenerationJob {
            cache: Default::default(),
            req_id: 1,
            prompt_tokens,
            system_prefix_len: 0,
            history_calls: 0,
            explicit_prefix_len: None,
            cache_prompt: true,
            stream: false,
            protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
            split_reasoning: false,
            max_new: 8,
            loop_guard: None,
            params: crate::random::SamplerChainParams::default(),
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
        }
    }

    fn slot_with_tokens(id: usize, tokens: Vec<u32>, with_ring: bool, last_used: u64) -> EngineSlot {
        let mut cache = KvCache::new(1, KvCacheConfig::default());
        cache.len = tokens.len();
        let cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 1 << 20,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let mut slot = EngineSlot {
            id,
            cache: cache.into(),
            mtp_state: None,
            mtp_last_hc: None,
            draft: None,
            cached_tokens: tokens.clone(),
            system_anchor: None,
            shared_anchor: None,
            body_anchor: None,
            prompt_anchor: None,
            last_used,
            active: None,
            shifted_keep: None,
            lora: Default::default(),
            ns: Default::default(),
            cache_gen: 0,
            rewind_ring: SlotRewindRing::new(id, cfg),
        };
        if with_ring && !tokens.is_empty() {
            let conv = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2], Device::Cpu).unwrap();
            let s = Array::from_slice(&[3.0f32, 4.0], &[1, 1, 1, 2], Device::Cpu).unwrap();
            crate::eval(&[&conv, &s]).unwrap();
            slot.cache.as_contiguous_mut().unwrap().linear[0] = Some(LinearState { conv, s });
            let pfx = &tokens[..tokens.len().min(64)];
            let cp = Arc::new(TurnCheckpoint {
                arch_fingerprint: 0xAA,
                kv_quant_tag: 0,
                layer_count: 1,
                layer_mask: 1,
                token_len: pfx.len(),
                mm_pos: Default::default(),
                first_media_pos: None,
                prefix_hash: hash_tokens(pfx),
                tokens: Arc::from(pfx),
                host_bytes: 64,
                linear: vec![None],
                qwen4_ple_conv: vec![None],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None],
                mtp_last_hc: None,
            });
            let mut tmp = vec![slot];
            let _ = crate::serve::radix::ring::insert_checkpoint_global(&mut tmp, 0, cp, true, 1, cfg.max_host_bytes, None);
            return tmp.swap_remove(0);
        }
        slot
    }

    #[test]
    fn side_call_preserves_hot_ring() {
        // Bug 1: Slot 0 holds a 2048-token hot coding session with a 64-token pinned anchor;
        // Slot 1 is empty. A side-call matches radix_reuse = 64 (same as Slot 0's anchor).
        // Slot 1 (empty, wasted=0) MUST be chosen instead of evicting hot Slot 0!
        let hot_toks: Vec<u32> = (1..=2048).collect();
        let slots = vec![
            slot_with_tokens(0, hot_toks.clone(), true, 10),
            slot_with_tokens(1, Vec::new(), false, 1),
        ];
        let mut side_prompt: Vec<u32> = (1..=64).collect();
        side_prompt.extend(9000..9032);
        let side_job = dummy_job(side_prompt);
        assert_eq!(select_idle_slot(&slots, &side_job, true, 64), Some(1));

        // Bug 2: Even when radix_reuse == 0, a 24-token shared preamble (lcp=24 >= 16,
        // lcp*2 = 48 < 2048) MUST NOT evict hot Slot 0 when Slot 1 is empty.
        let mut short_lcp_prompt: Vec<u32> = (1..=24).collect();
        short_lcp_prompt.extend(8000..8040);
        let short_job = dummy_job(short_lcp_prompt);
        assert_eq!(select_idle_slot(&slots, &short_job, true, 0), Some(1));

        // Fallback ordering: when both slots are non-empty and unrelated, a non-ring slot
        // evicts before a slot carrying a live rewind ring.
        let slots_both_warm = vec![
            slot_with_tokens(0, hot_toks, true, 1),
            slot_with_tokens(1, (5000..7500).collect(), false, 99),
        ];
        let unrelated = dummy_job((30_000..30_050).collect());
        assert_eq!(select_idle_slot(&slots_both_warm, &unrelated, true, 0), Some(1));
    }

    fn tiny_cpu_model() -> LlamaModel {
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
        let cfg = crate::nn::Config::from_json(&crate::json::parse(cfg_json).unwrap()).unwrap();
        let mut arrays = std::collections::HashMap::new();
        let mut put = |name: &str, shape: &[usize], val: f32| {
            let n: usize = shape.iter().product();
            arrays.insert(name.to_string(), Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[32, 16], 0.01);
        put("model.layers.0.input_layernorm.weight", &[16], 1.0);
        put("model.layers.0.self_attn.q_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.k_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.v_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.o_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.post_attention_layernorm.weight", &[16], 1.0);
        put("model.layers.0.mlp.gate_proj.weight", &[32, 16], 0.01);
        put("model.layers.0.mlp.up_proj.weight", &[32, 16], 0.01);
        put("model.layers.0.mlp.down_proj.weight", &[16, 32], 0.01);
        put("model.norm.weight", &[16], 1.0);
        LlamaModel::from_weights(cfg, &crate::nn::Weights::from_arrays(arrays), Device::Cpu).unwrap()
    }

    #[test]
    fn restore_err_fallback() {
        let model = tiny_cpu_model();
        let kv_cfg = KvCacheConfig::default();
        let ring_cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 1 << 20,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let mut slot = slot_with_tokens(0, vec![1, 2, 3, 4, 5, 6], true, 1);
        let bad_cp = Arc::new(TurnCheckpoint {
            arch_fingerprint: 0xDEAD, // intentional mismatch -> atomic reject + fresh fallback
            kv_quant_tag: 0,
            layer_count: model.cache_layers(),
            layer_mask: 1,
            token_len: 4,
            mm_pos: Default::default(),
            first_media_pos: None,
            prefix_hash: hash_tokens(&[1, 2, 3, 4]),
            tokens: Arc::from(&[1u32, 2, 3, 4][..]),
            host_bytes: 64,
            linear: vec![None; model.cache_layers()],
            qwen4_ple_conv: vec![None; model.cache_layers()],
            qwen4_prev_tokens: Vec::new(),
            inkling2_conv: vec![None; model.cache_layers()],
            mtp_last_hc: None,
        });
        let prev_gen = slot.cache_gen;
        let reused = apply_reuse_plan(
            &model,
            kv_cfg,
            ring_cfg,
            None,
            &mut slot,
            ReusePlan::RestoreRing {
                checkpoint: bad_cp,
                token_len: 4,
                cache_gen: prev_gen,
            },
        )
        .expect("restore rejection must fall back to fresh prefill without error");
        assert_eq!(reused, 0);
        assert_eq!(slot.cache_gen, prev_gen + 1);
        assert!(slot.rewind_ring.is_empty());
        assert!(slot.cached_tokens.is_empty());
        assert_eq!(slot.cache.len(), 0);
    }

    #[test]
    fn shifted_slot_caps_plan_and_idle_selection_to_shifted_keep() {
        // Slot 0 holds 32 cached tokens, but was context-shifted with shifted_keep = Some(4):
        // positions 4..32 no longer match a fresh prefill and MUST NOT be counted as reusable.
        // Slot 1 holds 12 unshifted cached tokens matching the prompt.
        let prompt: Vec<u32> = (1..=40).collect();
        let job = dummy_job(prompt);

        let mut shifted = slot_with_tokens(0, (1..=32).collect(), false, 10);
        shifted.shifted_keep = Some(4);
        assert!(matches!(plan_slot_reuse(&shifted, &job, true), ReusePlan::TruncateStateless(4)));

        let unshifted = slot_with_tokens(1, (1..=12).collect(), false, 5);
        assert!(matches!(plan_slot_reuse(&unshifted, &job, true), ReusePlan::Continue(12)));

        // Slot 1 (12 reusable tokens) must beat shifted Slot 0 (only 4 reusable tokens, not 32).
        let slots = vec![shifted, unshifted];
        assert_eq!(select_idle_slot(&slots, &job, true, 0), Some(1));

        // shifted_keep == Some(0) exposes 0 reusable tokens -> ReusePlan::Fresh.
        let mut shifted_zero = slot_with_tokens(0, (1..=32).collect(), false, 10);
        shifted_zero.shifted_keep = Some(0);
        assert!(matches!(plan_slot_reuse(&shifted_zero, &job, true), ReusePlan::Fresh));
    }
}
