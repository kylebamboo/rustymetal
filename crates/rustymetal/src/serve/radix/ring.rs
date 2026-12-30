//! Per-slot turn-boundary rewind ring wrapper, global pageable host-memory budget enforcement,
//! and unified SSE cancellation cleanup for `rustymetal serve`.

use super::{
    ActiveJob, EngineSlot, PrefixNamespace, RadixPrefixCache, flush_pending_mtp, publish_completed_anchors,
};
use crate::kvcache::KvCacheConfig;
use crate::kvcache::rewind::{
    RingInsertOutcome, TurnCheckpoint, TurnRewindRing, capture_turn_checkpoint,
    compute_arch_fingerprint, kv_quant_tag,
};
use crate::nn::LlamaModel;
use crate::serve::engine::SharedScheduler;
use std::collections::VecDeque;
use std::sync::Arc;

/// Pinned stderr notice when prefix reuse is disabled for the model / KV mode.
pub(in crate::serve) const REWIND_DISABLED_PREFIX_REUSE_MSG: &str =
    "rewind ring disabled: prefix reuse is disabled for this model / KV mode";

/// Startup-resolved rewind ring configuration for one model runtime.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::serve) struct RewindRingConfig {
    pub(in crate::serve) cap: usize,
    pub(in crate::serve) max_host_bytes: usize,
    pub(in crate::serve) arch_fingerprint: u64,
    pub(in crate::serve) kv_quant_tag: u8,
}

impl RewindRingConfig {
    /// Resolve effective rewind ring parameters, returning any startup notice to log.
    pub(in crate::serve) fn resolve_with_notice(
        eff_slots: usize,
        eff_budget_mib: u64,
        allow_prefix_reuse: bool,
        arch_fingerprint: u64,
        kv_quant_tag: u8,
    ) -> (Self, Option<&'static str>) {
        if !allow_prefix_reuse {
            let notice = (eff_slots > 0 && eff_budget_mib > 0).then_some(REWIND_DISABLED_PREFIX_REUSE_MSG);
            return (Self { cap: 0, max_host_bytes: 0, arch_fingerprint, kv_quant_tag }, notice);
        }
        if eff_slots == 0 || eff_budget_mib == 0 {
            return (Self { cap: 0, max_host_bytes: 0, arch_fingerprint, kv_quant_tag }, None);
        }
        let max_host_bytes = usize::try_from(eff_budget_mib.saturating_mul(1u64 << 20)).unwrap_or(usize::MAX);
        (Self { cap: eff_slots, max_host_bytes, arch_fingerprint, kv_quant_tag }, None)
    }

    pub(in crate::serve) fn for_model(
        eff_slots: usize,
        eff_budget_mib: u64,
        allow_prefix_reuse: bool,
        model: &LlamaModel,
        kv_cfg: &KvCacheConfig,
    ) -> Self {
        let fp = compute_arch_fingerprint(model, kv_cfg);
        let qtag = kv_quant_tag(kv_cfg);
        let (cfg, notice) = Self::resolve_with_notice(eff_slots, eff_budget_mib, allow_prefix_reuse, fp, qtag);
        if let Some(msg) = notice {
            eprintln!("{msg}");
        }
        cfg
    }

    pub(in crate::serve) fn is_enabled(self) -> bool {
        self.cap > 0 && self.max_host_bytes > 0
    }
}

/// Point-in-time rewind-ring telemetry for one slot (`GET /slots`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotRewindStatus {
    pub entries: usize,
    pub cap: usize,
    pub bytes: usize,
    pub hits: u64,
    pub anchor_tokens: usize,
}

/// Per-slot wrapper around [`TurnRewindRing`] binding entries to `(slot_id, cache_gen, namespace)`.
#[derive(Clone, Debug)]
pub(in crate::serve) struct SlotRewindRing {
    slot_id: usize,
    ring: TurnRewindRing,
    bound_gen: u64,
    bound_namespace: PrefixNamespace,
    anchor_clock: u64,
    recent_clocks: VecDeque<u64>,
    hits: u64,
}

impl SlotRewindRing {
    pub(in crate::serve) fn new(slot_id: usize, cfg: RewindRingConfig) -> Self {
        Self {
            slot_id,
            ring: TurnRewindRing::new(cfg.cap, cfg.max_host_bytes),
            bound_gen: 0,
            bound_namespace: PrefixNamespace::default(),
            anchor_clock: 0,
            recent_clocks: VecDeque::new(),
            hits: 0,
        }
    }

    pub(in crate::serve) fn is_enabled(&self) -> bool { self.ring.is_enabled() }
    pub(in crate::serve) fn is_empty(&self) -> bool { self.ring.is_empty() }
    pub(in crate::serve) fn has_pinned_anchor(&self) -> bool { self.ring.pinned_anchor().is_some() }
    pub(in crate::serve) fn live_bytes(&self) -> usize { self.ring.live_host_bytes() }
    pub(in crate::serve) fn anchor_bytes(&self) -> usize { self.ring.anchor_bytes() }
    pub(in crate::serve) fn bound_gen(&self) -> u64 { self.bound_gen }
    pub(in crate::serve) fn bound_namespace(&self) -> &PrefixNamespace { &self.bound_namespace }
    pub(in crate::serve) fn record_hit(&mut self) { self.hits = self.hits.saturating_add(1); }

    pub(in crate::serve) fn status(&self) -> SlotRewindStatus {
        SlotRewindStatus {
            entries: self.ring.recent_len(),
            cap: self.ring.max_recent_slots(),
            bytes: self.ring.live_host_bytes(),
            hits: self.hits,
            anchor_tokens: self.ring.anchor_tokens(),
        }
    }

    /// Drop every checkpoint in this slot's ring, returning freed host bytes.
    pub(in crate::serve) fn clear(&mut self) -> usize {
        let freed = self.ring.clear();
        self.anchor_clock = 0;
        self.recent_clocks.clear();
        freed
    }

    /// Match the longest valid checkpoint strictly bound to `(slot_id, cache_gen, namespace)`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn best_match(
        &self,
        slot_id: usize,
        cache_gen: u64,
        ns: &PrefixNamespace,
        cached_tokens: &[u32],
        prompt_tokens: &[u32],
        max_reuse: usize,
        cache_len: usize,
    ) -> Option<Arc<TurnCheckpoint>> {
        if self.slot_id != slot_id || self.bound_gen != cache_gen || self.bound_namespace != *ns {
            return None;
        }
        self.ring
            .best_rewind_match(cached_tokens, prompt_tokens, max_reuse, cache_len)
    }

    /// Prune any checkpoints past `new_len` or diverging from `cached_tokens`.
    pub(in crate::serve) fn prune_after_rewind(&mut self, cached_tokens: &[u32], new_len: usize) -> usize {
        let keep_flags: Vec<bool> = self
            .ring
            .recent_turns()
            .iter()
            .map(|c| c.token_len <= new_len && cached_tokens.starts_with(&c.tokens))
            .collect();
        let freed = self.ring.prune_after_rewind(cached_tokens, new_len);
        if self.ring.pinned_anchor().is_none() {
            self.anchor_clock = 0;
        }
        let mut idx = 0usize;
        self.recent_clocks.retain(|_| {
            let keep = keep_flags.get(idx).copied().unwrap_or(false);
            idx += 1;
            keep
        });
        freed
    }

    fn oldest_recent_key(&self) -> Option<(u64, usize, usize)> {
        let front = self.ring.recent_turns().front()?;
        let clk = self.recent_clocks.front().copied().unwrap_or(0);
        Some((clk, self.slot_id, front.token_len))
    }

    fn pinned_anchor_key(&self) -> Option<(u64, usize, usize)> {
        let anc = self.ring.pinned_anchor()?;
        Some((self.anchor_clock, self.slot_id, anc.token_len))
    }

    fn evict_oldest_recent(&mut self) -> Option<usize> {
        let freed = self.ring.evict_oldest_recent()?;
        let _ = self.recent_clocks.pop_front();
        Some(freed)
    }

    fn evict_pinned_anchor(&mut self) -> Option<usize> {
        let freed = self.ring.evict_pinned_anchor()?;
        self.anchor_clock = 0;
        Some(freed)
    }

    fn insert_local(
        &mut self,
        cp: Arc<TurnCheckpoint>,
        pin_as_anchor: bool,
        clock: u64,
        cache_gen: u64,
        ns: &PrefixNamespace,
    ) -> RingInsertOutcome {
        if self.bound_gen != cache_gen || self.bound_namespace != *ns {
            let _ = self.clear();
            self.bound_gen = cache_gen;
            self.bound_namespace = ns.clone();
        }
        let replacing_back = !pin_as_anchor
            && self
                .ring
                .recent_turns()
                .back()
                .is_some_and(|b| b.tokens == cp.tokens);
        let outcome = self.ring.insert(cp, pin_as_anchor);
        if let RingInsertOutcome::Inserted { total_evicted, .. } = outcome {
            if pin_as_anchor {
                self.anchor_clock = clock;
                for _ in 0..total_evicted {
                    let _ = self.recent_clocks.pop_front();
                }
            } else {
                if replacing_back {
                    let _ = self.recent_clocks.pop_back();
                }
                for _ in 0..total_evicted {
                    let _ = self.recent_clocks.pop_front();
                }
                self.recent_clocks.push_back(clock);
            }
        }
        outcome
    }
}

/// Insert `cp` into `slots[target_idx].rewind_ring`, enforcing the global host budget across slots
/// (peer eviction first in deterministic `(clock ASC, slot_id ASC, len ASC)` order, then self FIFO).
/// Returns an optional pinned stderr log line when a snapshot is dropped or entries are evicted.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn insert_checkpoint_global(
    slots: &mut [EngineSlot],
    target_idx: usize,
    cp: Arc<TurnCheckpoint>,
    pin_as_anchor: bool,
    clock: u64,
    max_host_bytes: usize,
    sched: Option<&SharedScheduler>,
) -> Option<String> {
    let max_host_bytes = max_host_bytes.saturating_sub(sched.map_or(0, |s| s.metrics.replay_bytes() as usize));
    if !slots[target_idx].rewind_ring.is_enabled() || max_host_bytes == 0 {
        return None;
    }
    let target_id = slots[target_idx].id;
    let new_bytes = cp.host_bytes;
    let target_anchor_bytes = slots[target_idx].rewind_ring.anchor_bytes();

    // Lock 1 (global + local): reject oversized candidates BEFORE dropping prev_anchor or peers.
    let oversized = if pin_as_anchor {
        new_bytes > max_host_bytes
    } else {
        new_bytes > max_host_bytes || target_anchor_bytes.saturating_add(new_bytes) > max_host_bytes
    };
    if oversized {
        return Some(format!(
            "[slot {target_id}] rewind ring: snapshot dropped (size {new_bytes} B exceeds budget {max_host_bytes} B)"
        ));
    }

    let replacing_back_bytes = if !pin_as_anchor {
        slots[target_idx]
            .rewind_ring
            .ring
            .recent_turns()
            .back()
            .filter(|b| b.tokens == cp.tokens)
            .map_or(0, |b| b.host_bytes)
    } else {
        0
    };
    let total_live: usize = slots.iter().map(|s| s.rewind_ring.live_bytes()).sum();
    let mut effective_live = if pin_as_anchor {
        total_live.saturating_sub(target_anchor_bytes)
    } else {
        total_live.saturating_sub(replacing_back_bytes)
    };

    // Evict peer slots first in deterministic `(clock ASC, slot_id ASC, len ASC)` order
    // (peer recent turns before peer pinned anchors).
    let mut peer_evicted = 0usize;
    while effective_live.saturating_add(new_bytes) > max_host_bytes {
        let recent_victim = slots
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != target_idx)
            .filter_map(|(i, s)| s.rewind_ring.oldest_recent_key().map(|k| (k, i)))
            .min_by_key(|&(k, _)| k)
            .map(|(_, i)| i);
        if let Some(vi) = recent_victim
            && let Some(freed) = slots[vi].rewind_ring.evict_oldest_recent()
        {
            effective_live = effective_live.saturating_sub(freed);
            peer_evicted += 1;
            if let Some(sc) = sched {
                sc.update_slot_rewind(slots[vi].id, slots[vi].rewind_ring.status());
            }
            continue;
        }
        let anchor_victim = slots
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != target_idx)
            .filter_map(|(i, s)| s.rewind_ring.pinned_anchor_key().map(|k| (k, i)))
            .min_by_key(|&(k, _)| k)
            .map(|(_, i)| i);
        if let Some(vi) = anchor_victim
            && let Some(freed) = slots[vi].rewind_ring.evict_pinned_anchor()
        {
            effective_live = effective_live.saturating_sub(freed);
            peer_evicted += 1;
            if let Some(sc) = sched {
                sc.update_slot_rewind(slots[vi].id, slots[vi].rewind_ring.status());
            }
            continue;
        }
        break;
    }

    if sched.is_some_and(|s| s.metrics.replay_bytes() > 0)
        && effective_live.saturating_add(new_bytes) > max_host_bytes
    {
        if let Some(sc) = sched {
            sc.metrics.set_rewind_bytes(slots.iter().map(|s| s.rewind_ring.live_bytes() as u64).sum());
            sc.metrics.add_rewind_evictions(peer_evicted as u64);
        }
        return Some(format!(
            "[slot {target_id}] rewind ring: snapshot dropped (live replay reservations leave insufficient host budget)"
        ));
    }

    let (cache_gen, namespace) = (slots[target_idx].cache_gen, slots[target_idx].ns.clone());
    let outcome = slots[target_idx]
        .rewind_ring
        .insert_local(cp, pin_as_anchor, clock, cache_gen, &namespace);
    let total_live_after: usize = slots.iter().map(|s| s.rewind_ring.live_bytes()).sum();

    let (budget_evicted, total_evicted) = match outcome {
        RingInsertOutcome::Inserted {
            budget_evicted,
            total_evicted,
            ..
        } => (peer_evicted + budget_evicted, peer_evicted + total_evicted),
        RingInsertOutcome::DroppedOversized {
            size_bytes,
            budget_bytes,
        } => {
            if let Some(sc) = sched {
                sc.metrics.set_rewind_bytes(total_live_after as u64);
                sc.update_slot_rewind(target_id, slots[target_idx].rewind_ring.status());
            }
            return Some(format!(
                "[slot {target_id}] rewind ring: snapshot dropped (size {size_bytes} B exceeds budget {budget_bytes} B)"
            ));
        }
        RingInsertOutcome::Disabled => return None,
    };

    if let Some(sc) = sched {
        if total_evicted > 0 {
            sc.metrics.add_rewind_evictions(total_evicted as u64);
        }
        sc.metrics.set_rewind_bytes(total_live_after as u64);
        sc.update_slot_rewind(target_id, slots[target_idx].rewind_ring.status());
    }
    if budget_evicted > 0 {
        Some(format!(
            "[slot {target_id}] rewind ring: evicted {budget_evicted} entries to satisfy budget ({total_live_after} B / {max_host_bytes} B)"
        ))
    } else {
        None
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_CAPTURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Capture a pageable host checkpoint from `slots[target_idx]` and insert into its rewind ring.
/// On capture error or budget drop, logs the pinned stderr string and continues without error.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn capture_slot_checkpoint(
    slots: &mut [EngineSlot],
    target_idx: usize,
    pin_as_anchor: bool,
    allow_prefix_reuse: bool,
    cache_prompt: bool,
    ring_cfg: RewindRingConfig,
    clock: u64,
    sched: Option<&SharedScheduler>,
) -> Option<String> {
    if !allow_prefix_reuse || !cache_prompt || !ring_cfg.is_enabled() {
        return None;
    }
    let slot = &slots[target_idx];
    if !slot.cache.has_recurrent_state() || slot.shifted_keep.is_some() {
        return None;
    }
    let len = slot.cached_tokens.len().min(slot.cache.len());
    let safe = crate::vision::media::image_safe_boundary(&slot.cached_tokens, len);
    if safe == 0 || safe != len {
        return None;
    }
    #[cfg(test)]
    if FAIL_NEXT_CAPTURE.with(|c| c.replace(false)) {
        let msg = format!(
            "[slot {}] rewind ring: snapshot capture failed: injected test capture error; continuing without checkpoint",
            slot.id
        );
        eprintln!("{msg}");
        return Some(msg);
    }
    let cache = slot.cache.as_contiguous()?;
    let cp = match capture_turn_checkpoint(cache, &slot.cached_tokens[..safe], slot.mtp_last_hc.as_ref(), ring_cfg.arch_fingerprint, ring_cfg.kv_quant_tag) {
        Ok(cp) => Arc::new(cp),
        Err(err) => {
            let msg = format!("[slot {}] rewind ring: snapshot capture failed: {err}; continuing without checkpoint", slot.id);
            eprintln!("{msg}");
            return Some(msg);
        }
    };
    let msg = insert_checkpoint_global(
        slots,
        target_idx,
        cp,
        pin_as_anchor,
        clock,
        ring_cfg.max_host_bytes,
        sched,
    );
    if let Some(ref m) = msg {
        eprintln!("{m}");
    }
    msg
}

/// Unified SSE cancellation cleanup shared by `tick.rs` and `batch_step.rs`:
/// clears speculative state + `qwen4_last_res_hc`, drains `cache.arrays()`, resets slot + bumps
/// `cache_gen` + clears ring on error or `poisoned`, NEVER pushes an aborted turn snapshot, and
/// preserves prior valid anchor & ring entries when the cache remains healthy.
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn cancel_active_slot(
    model: &LlamaModel,
    kv_cfg: KvCacheConfig,
    allow_prefix_reuse: bool,
    radix: &mut RadixPrefixCache,
    sched: &SharedScheduler,
    clock: &mut u64,
    slot: &mut EngineSlot,
    act: &ActiveJob,
) {
    eprintln!(
        "[slot {}] req #{}: client disconnected, aborting slot",
        slot.id, act.job.req_id
    );
    let cache_ok = slot.cache.as_contiguous_mut().is_some_and(|c| {
        c.clear_speculative();
        c.qwen4_last_res_hc = None;
        !c.poisoned && crate::eval(&c.arrays()).is_ok()
    });
    if slot.cache.is_paged() { return; }
    if !cache_ok || act.job.cache.loop_depth.is_some() {
        crate::serve::engine::slot_ops::reset_slot_after_failure(slot, model.new_cache_with(kv_cfg), sched);
        sched.update_slot(slot.id, false, None, 0, 0);
        return;
    }
    if let Err(e) = flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref()) {
        eprintln!(
            "[slot {}] req #{}: mtp flush on cancel failed: {e}",
            slot.id, act.job.req_id
        );
        if let Some(ms) = slot.mtp_state.as_mut() {
            ms.clear();
        }
        slot.mtp_last_hc = None;
    }
    *clock += 1;
    if allow_prefix_reuse && act.job.cache_prompt {
        publish_completed_anchors(slot, radix, act.job.prompt_tokens.len(), false, *clock);
    }
    sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
    sched.update_slot_rewind(slot.id, slot.rewind_ring.status());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCache;
    use crate::kvcache::rewind::hash_tokens;
    use crate::linear::LinearState;
    use crate::{Array, Device};

    fn make_slot(id: usize, cfg: RewindRingConfig) -> EngineSlot {
        let mut cache = KvCache::new(1, KvCacheConfig::default());
        let conv = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2], Device::Cpu).unwrap();
        let s = Array::from_slice(&[3.0f32, 4.0], &[1, 1, 1, 2], Device::Cpu).unwrap();
        crate::eval(&[&conv, &s]).unwrap();
        cache.linear[0] = Some(LinearState { conv, s });
        cache.len = 4;
        EngineSlot {
            id, cache: cache.into(), mtp_state: None, mtp_last_hc: None, draft: None,
            cached_tokens: vec![10, 20, 30, 40], system_anchor: None, shared_anchor: None,
            body_anchor: None, prompt_anchor: None, last_used: 0, active: None,
            shifted_keep: None, lora: Default::default(), ns: Default::default(), cache_gen: 0,
            rewind_ring: SlotRewindRing::new(id, cfg),
        }
    }

    #[test]
    fn slot_rewind_ring_rejects_namespace_mismatch() {
        let cfg = RewindRingConfig { cap: 2, max_host_bytes: 1 << 20, ..Default::default() };
        let mut slots = [make_slot(0, cfg)];
        let ns = PrefixNamespace::new(0, Default::default(), [3; 32], false);
        slots[0].ns = ns.clone();
        assert!(capture_slot_checkpoint(&mut slots, 0, true, true, true, cfg, 1, None).is_none());
        let slot = &slots[0];
        let cached = &slot.cached_tokens;
        let prompt: Vec<_> = cached.iter().copied().chain([99]).collect();
        let best = |ns| slot.rewind_ring.best_match(0, slot.cache_gen, ns, cached, &prompt, 4, 4);
        assert!(best(&ns).is_some());
        assert!(best(&PrefixNamespace::default()).is_none());
    }

    #[test]
    fn quantized_prompt_end_checkpoints_keep_global_planes_private() -> crate::Result<()> {
        for quant in [crate::kvcache::KvQuant::Tq4, crate::kvcache::KvQuant::SealedTq4] {
            let config = KvCacheConfig { quant: Some(quant), tq4_protect_boundaries: false, ..KvCacheConfig::default() };
            let cfg = RewindRingConfig { cap: 4, max_host_bytes: 1 << 20, arch_fingerprint: 1, kv_quant_tag: crate::kvcache::rewind::kv_quant_tag(&config) };
            let mut slots = [make_slot(0, cfg)];
            let conv = slots[0].cache.as_contiguous_mut().unwrap().linear[0].take();
            slots[0].cache = KvCache::new(2, config).into();
            let prompt = Array::from_slice(&[0.25f32; 256], &[1, 1, 4, 64], Device::Cpu)?;
            let value = Array::from_slice(&[0.5f32; 256], &[1, 1, 4, 64], Device::Cpu)?;
            let kv = slots[0].cache.as_contiguous_mut().unwrap().append_kv_layer(0, &prompt, &value)?;
            slots[0].cache.as_contiguous_mut().unwrap().commit(vec![Some(kv), None], vec![None, conv], 4);
            crate::eval(&slots[0].cache.as_contiguous().unwrap().arrays())?;
            assert!(capture_slot_checkpoint(&mut slots, 0, true, true, true, cfg, 1, None).is_none());
            assert!(capture_slot_checkpoint(&mut slots, 0, false, true, true, cfg, 2, None).is_none());
            assert!(slots[0].rewind_ring.has_pinned_anchor());
            assert_eq!(slots[0].rewind_ring.status().entries, 1);
            assert!(slots[0].cache.as_contiguous().unwrap().arrays().iter().all(|a| !a.is_shared_beyond(2)));
        }
        Ok(())
    }

    #[test]
    fn disabled_when_reuse_off() {
        let (cfg, notice) = RewindRingConfig::resolve_with_notice(4, 512, false, 0x1, 0);
        assert_eq!(cfg.cap, 0);
        assert_eq!(cfg.max_host_bytes, 0);
        assert!(!cfg.is_enabled());
        assert_eq!(
            notice,
            Some("rewind ring disabled: prefix reuse is disabled for this model / KV mode")
        );

        let (cfg_off, notice_off) = RewindRingConfig::resolve_with_notice(0, 512, false, 0x1, 0);
        assert!(!cfg_off.is_enabled());
        assert_eq!(notice_off, None);
    }

    #[test]
    fn over_budget_drop() {
        let cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 16,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let mut slots = vec![make_slot(0, cfg)];
        let msg = capture_slot_checkpoint(&mut slots, 0, false, true, true, cfg, 1, None)
            .expect("oversized snapshot must produce pinned drop notice");
        assert!(
            msg.starts_with("[slot 0] rewind ring: snapshot dropped (size ")
                && msg.ends_with(" B exceeds budget 16 B)"),
            "{msg}"
        );
        assert!(slots[0].rewind_ring.is_empty());
    }

    #[test]
    fn copy_err_drop() {
        let cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 1 << 20,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let mut slots = vec![make_slot(0, cfg)];
        FAIL_NEXT_CAPTURE.with(|c| c.set(true));
        let msg = capture_slot_checkpoint(&mut slots, 0, false, true, true, cfg, 1, None)
            .expect("capture error must produce pinned log line");
        assert!(
            msg.starts_with("[slot 0] rewind ring: snapshot capture failed: ")
                && msg.ends_with("; continuing without checkpoint"),
            "{msg}"
        );
        assert!(slots[0].rewind_ring.is_empty());
    }

    #[test]
    fn global_budget_evicts_peers_deterministically_before_self() {
        let cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 100,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let mut slots = vec![make_slot(0, cfg), make_slot(1, cfg)];
        let mk = |toks: &[u32], bytes: usize| {
            Arc::new(TurnCheckpoint {
                arch_fingerprint: 0xAA,
                kv_quant_tag: 0,
                layer_count: 1,
                layer_mask: 1,
                token_len: toks.len(),
                mm_pos: Default::default(),
                first_media_pos: None,
                prefix_hash: hash_tokens(toks),
                tokens: Arc::from(toks),
                host_bytes: bytes,
                linear: vec![None],
                qwen4_ple_conv: vec![None],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None],
                mtp_last_hc: None,
            })
        };
        assert!(insert_checkpoint_global(&mut slots, 0, mk(&[1, 2], 40), false, 1, 100, None).is_none());
        assert!(insert_checkpoint_global(&mut slots, 1, mk(&[3, 4], 40), false, 2, 100, None).is_none());
        // Slot 1 inserts another 40 B -> total would be 120 > 100; peer slot 0 (clock 1) evicted first!
        let msg = insert_checkpoint_global(&mut slots, 1, mk(&[3, 4, 5], 40), false, 3, 100, None)
            .expect("expected budget eviction notice");
        assert_eq!(
            msg,
            "[slot 1] rewind ring: evicted 1 entries to satisfy budget (80 B / 100 B)"
        );
        assert!(slots[0].rewind_ring.is_empty());
        assert_eq!(slots[1].rewind_ring.status().entries, 2);
        assert_eq!(slots[1].rewind_ring.live_bytes(), 80);
    }

    #[test]
    fn cancel_preserves_valid_ring_and_clears_on_poisoned() {
        let cfg = RewindRingConfig {
            cap: 4,
            max_host_bytes: 1 << 20,
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
        };
        let cfg_json = r#"{
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 32,
            "vocab_size": 32, "rms_norm_eps": 1e-6, "tie_word_embeddings": true, "rope_theta": 10000.0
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
        let mut slots = vec![make_slot(0, cfg)];
        assert!(capture_slot_checkpoint(&mut slots, 0, true, true, true, cfg, 1, Some(&sched)).is_none());
        assert!(slots[0].rewind_ring.has_pinned_anchor());
        let (tx, _rx) = std::sync::mpsc::channel();
        let act = ActiveJob {
            job: crate::serve::engine::GenerationJob {
                cache: Default::default(),
                req_id: 1, prompt_tokens: vec![10, 20, 30, 40], system_prefix_len: 0,
                history_calls: 0, explicit_prefix_len: None, cache_prompt: true, stream: true,
                protocol: crate::serve::chat::ThoughtProtocol::XmlThink { prefilled_open: false },
                split_reasoning: false, max_new: 8, loop_guard: None, params: Default::default(), custom_dry_breakers: false,
                seed: 0, stop_strings: Vec::new(), grammar: None, tools: None, ext: Default::default(),
                lora: Default::default(), media: Vec::new(), audio: Vec::new(),
                cancelled: Arc::new(std::sync::atomic::AtomicBool::new(true)), tx,
            },
            reused_tokens: 0, prefill_pos: 4, sys_anchor_at: None, shared_anchor_at: None,
            body_anchor_at: None, prompt_anchor_at: None, next_logits: None, pending_token: None,
            sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
            completion_tokens: 2,
            decoder: crate::serve::chat::TokenStreamDecoder::new(
                crate::serve::chat::ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new(),
            ),
            loop_guard: None,
            emitted_answer: String::new(), grammar_session: None,
            tool_parser: crate::serve::tools::ToolStreamParser::new(false, crate::serve::tools::ToolFamily::QwenJson, Vec::new(), 1),
            call_opener: None, enqueued_at: std::time::Instant::now(), started_at: std::time::Instant::now(),
            prefill_done_at: None, first_token_at: None, last_token_at: None, pld_miss: false,
            mtp_stats: Default::default(), spec_stats: Default::default(),
        };
        let mut radix = RadixPrefixCache::new(1);
        let mut clock = 1u64;

        // 1. Healthy SSE cancel: clears qwen4_last_res_hc, preserves valid pinned anchor, NEVER pushes aborted turn!
        slots[0].cache.as_contiguous_mut().unwrap().qwen4_last_res_hc = Some(Array::from_slice(&[1.0f32], &[1], Device::Cpu).unwrap());
        cancel_active_slot(&model, KvCacheConfig::default(), true, &mut radix, &sched, &mut clock, &mut slots[0], &act);
        assert!(slots[0].cache.as_contiguous().unwrap().qwen4_last_res_hc.is_none());
        assert!(slots[0].rewind_ring.has_pinned_anchor());
        assert_eq!(slots[0].rewind_ring.status().entries, 0, "aborted turn must never be pushed");
        assert_eq!(slots[0].cache_gen, 0);

        // 2. Poisoned SSE cancel: resets cache, bumps cache_gen, clears ring!
        slots[0].cache.as_contiguous_mut().unwrap().poisoned = true;
        cancel_active_slot(&model, KvCacheConfig::default(), true, &mut radix, &sched, &mut clock, &mut slots[0], &act);
        assert_eq!(slots[0].cache_gen, 1);
        assert!(slots[0].rewind_ring.is_empty());
        assert!(!slots[0].cache.as_contiguous().unwrap().poisoned);
        assert_eq!(sched.metrics.snapshot(&sched).rewind_ring_bytes, 0);
    }
}
