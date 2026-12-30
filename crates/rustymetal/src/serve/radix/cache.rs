//! Cross-slot LRU Copy-on-Write [`KvSharedPrefix`] Radix Prefix Cache for `rustymetal serve`
//! (n-gram prompt lookup lives in `serve/spec.rs`).

use super::{EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixNamespace, common_prefix_len};
use crate::Array;
use crate::kvcache::KvSharedPrefix;
use crate::kvcache::shared_trunk::ScopedKvPrefix;
use crate::mtp::MtpState;
use crate::serve::lora_set::AdapterSetKey;

/// MTP state of a prefix entry and the main model's hidden state at its last position. The hidden
/// state is absent for entries published without it (stateless learned prefixes) and for partial
/// (common-prefix) hits, whose MTP state is cut to the hit; `resume_mtp` re-derives it.
pub(crate) type SharedMtpPrefix = Option<(MtpState, Option<Array>)>;

/// Maximum shareable CoW prefix checkpoints retained across slots (bounded memory; evicted by LRU).
const MAX_RADIX_ENTRIES: usize = 16;

pub(in crate::serve) fn default_radix_max_bytes() -> usize {
    const MIN_CAP: usize = 128 << 20;
    const MAX_CAP: usize = 8 << 30;
    const FALLBACK: usize = 1 << 30;
    crate::device_info()
        .ok()
        .and_then(|d| d.physical_memory)
        .map_or(FALLBACK, |ram| {
            usize::try_from(ram / 8)
                .unwrap_or(MAX_CAP)
                .clamp(MIN_CAP, MAX_CAP)
        })
}

struct RadixEntry {
    tokens: Vec<u32>,
    ns: PrefixNamespace,
    prefix: KvSharedPrefix,
    mtp: SharedMtpPrefix,
    last_used: u64,
    lifetime: std::sync::Arc<()>,
}

/// Cross-slot LRU prefix cache of evaluated Copy-on-Write [`KvSharedPrefix`] checkpoints
/// (bounded by both `cap` and `max_bytes` of distinct physical `Storage` buffers so long-context
/// 14k–32k prompt anchors coexist with system/learned prefixes without retaining unbounded VRAM).
pub(crate) struct RadixPrefixCache {
    entries: Vec<RadixEntry>,
    recent_prompts: std::collections::VecDeque<(Vec<u32>, PrefixNamespace)>,
    cap: usize,
    max_bytes: usize,
    total_bytes: usize,
    /// Entries published since the last drain, offered to the `--cache-disk` cache (`None`: off).
    spill: Option<Vec<crate::serve::disk_cache::SpillItem>>,
}

impl RadixPrefixCache {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self::new_with_limits(num_slots, None, None)
    }

    pub(crate) fn new_with_limits(
        num_slots: usize,
        cap_override: Option<usize>,
        max_bytes_override: Option<usize>,
    ) -> Self {
        let cap = if num_slots == 0 {
            0
        } else {
            cap_override.unwrap_or_else(|| (num_slots.max(1).saturating_mul(6)).clamp(6, MAX_RADIX_ENTRIES))
        };
        let max_bytes = max_bytes_override.unwrap_or_else(default_radix_max_bytes);
        Self {
            entries: Vec::new(),
            recent_prompts: std::collections::VecDeque::new(),
            cap,
            max_bytes,
            total_bytes: 0,
            spill: None,
        }
    }

    #[cfg(test)]
    pub(in crate::serve) fn cap(&self) -> usize {
        self.cap
    }

    #[cfg(test)]
    pub(in crate::serve) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(in crate::serve) fn diagnostic_prefixes<'a>(&'a self, ns: &'a PrefixNamespace) -> impl Iterator<Item = &'a [u32]> {
        self.entries.iter().filter(move |entry| &entry.ns == ns).map(|entry| entry.tokens.as_slice())
    }

    /// Record published entries for the disk prompt cache from now on.
    pub(in crate::serve) fn enable_spill(&mut self) {
        self.spill.get_or_insert_with(Vec::new);
    }

    /// Entries published since the last call (empty when spilling is off).
    pub(in crate::serve) fn take_spills(&mut self) -> Vec<crate::serve::disk_cache::SpillItem> {
        self.spill.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Insert an entry loaded from the disk cache (not offered back to it), tagged with the
    /// active static model key (`AdapterSetKey::default()` or the server's `wsp-lowrank-edit-v1` key).
    pub(in crate::serve) fn insert_from_disk(
        &mut self,
        tokens: Vec<u32>,
        prefix: KvSharedPrefix,
        mtp: SharedMtpPrefix,
        clock: u64,
        lora: &AdapterSetKey,
    ) {
        if !lora.is_static_model_key() {
            return;
        }
        let ns = PrefixNamespace::static_model(lora.clone());
        let spill = self.spill.take();
        self.insert(tokens, prefix, mtp, clock, &ns);
        self.spill = spill;
    }

    fn distinct_entry_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        let mut total = 0usize;
        for e in &self.entries {
            total = total.saturating_add(e.prefix.add_unique_bytes(&mut seen));
            if let Some((ref ms, ref hc)) = e.mtp {
                total = total.saturating_add(ms.add_unique_bytes(hc.as_ref(), &mut seen));
            }
        }
        total
    }

    /// Record a completed prompt's token IDs (zero KV buffer retention) so cross-slot `best_lcp`
    /// can discover shared preambles without exporting a CoW `KvSharedPrefix` mid-prefill.
    pub(in crate::serve) fn record_prompt(&mut self, tokens: Vec<u32>, ns: &PrefixNamespace) {
        if tokens.is_empty() || self.recent_prompts.iter().any(|(t, key)| *t == tokens && key == ns) {
            return;
        }
        let recent_cap = self.cap.max(MAX_RADIX_ENTRIES);
        if self.recent_prompts.len() >= recent_cap {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back((tokens, ns.clone()));
    }

    fn entry_match_len(e: &RadixEntry, prompt_tokens: &[u32], max_reuse: usize) -> usize {
        let n = e.tokens.len();
        if n == 0 {
            return 0;
        }
        if e.prefix.has_recurrent_state() {
            if n <= max_reuse && prompt_tokens.starts_with(&e.tokens) {
                n
            } else {
                0
            }
        } else {
            common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse)
        }
    }

    /// Release a stateless `RadixEntry` whose tokens match `exact_tokens` **only** when `cache`
    /// and this entry are the sole two holders (`Arc::strong_count == 2`) of every KV buffer.
    /// Avoids a full-KV CoW copy storm on 1-token warm retries (e.g. Gemma 4's 2.43 GiB KV)
    /// while leaving shared system prefixes (`exact_tokens != sys_anchor`) and multi-slot shared
    /// entries untouched; `publish_completed_anchors` re-inserts the entry when the request ends.
    pub(crate) fn release_exclusive_stateless_entry(
        &mut self,
        exact_tokens: &[u32],
        cache: &crate::nn::KvCache,
        ns: &PrefixNamespace,
    ) -> bool {
        if exact_tokens.is_empty() || cache.has_recurrent_state() || cache.has_shared_trunk() {
            return false;
        }
        let Some(idx) = self.entries.iter().position(|e| {
            e.tokens == exact_tokens && &e.ns == ns && cache.shares_stateless_kv_exclusively_with(&e.prefix)
        }) else {
            return false;
        };
        self.entries.swap_remove(idx);
        self.total_bytes = self.distinct_entry_bytes();
        true
    }

    /// Length of the longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`
    /// (read-only: does not update LRU timestamps).
    pub(in crate::serve) fn best_prefix_len(&self, prompt_tokens: &[u32], max_reuse: usize, ns: &PrefixNamespace) -> usize {
        self.entries
            .iter()
            .filter(|e| &e.ns == ns)
            .map(|e| Self::entry_match_len(e, prompt_tokens, max_reuse))
            .max()
            .unwrap_or(0)
    }

    pub(in crate::serve) fn weak_prefix(
        &self, tokens: &[u32], ns: &PrefixNamespace,
    ) -> Option<std::sync::Weak<()>> {
        self.entries.iter().find(|entry| &entry.ns == ns
            && Self::entry_match_len(entry, tokens, tokens.len()) == tokens.len())
            .map(|entry| std::sync::Arc::downgrade(&entry.lifetime))
    }

    /// Longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`.
    pub(crate) fn lookup(
        &mut self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        clock: u64,
        ns: &PrefixNamespace,
    ) -> Option<(usize, ScopedKvPrefix, SharedMtpPrefix)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate().filter(|(_, e)| &e.ns == ns) {
            let m = Self::entry_match_len(e, prompt_tokens, max_reuse);
            if m > 0 && best.is_none_or(|(_, bm)| m > bm) {
                best = Some((i, m));
            }
        }
        let (idx, match_len) = best?;
        self.entries[idx].last_used = clock;
        let e = &self.entries[idx];
        let (prefix, mtp) = if match_len == e.tokens.len() {
            (e.prefix.clone(), e.mtp.clone())
        } else {
            let mtp = e.mtp.as_ref().map(|(ms, _)| {
                let mut ms = ms.clone();
                ms.truncate(match_len - 1);
                (ms, None)
            });
            (e.prefix.slice_stateless(match_len)?, mtp)
        };
        Some((match_len, ScopedKvPrefix::new(prefix, e.ns.digest()), mtp))
    }

    /// Longest common prefix length (`>= min_len`, `<= max_reuse`) shared with any existing entry
    /// or recently completed prompt across slots.
    pub(in crate::serve) fn best_lcp(
        &self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        min_len: usize,
        ns: &PrefixNamespace,
    ) -> usize {
        self.diagnostic_prefixes(ns)
            .chain(self.recent_prompts.iter().filter(|(_, key)| key == ns).map(|(tokens, _)| tokens.as_slice()))
            .map(|toks| common_prefix_len(toks, prompt_tokens).min(max_reuse))
            .filter(|&l| l >= min_len)
            .max()
            .unwrap_or(0)
    }

    /// Insert or refresh an evaluated CoW prefix checkpoint for `tokens` within `max_bytes`
    /// of distinct `Storage` buffers.
    pub(crate) fn insert(
        &mut self,
        tokens: Vec<u32>,
        prefix: KvSharedPrefix,
        mtp: SharedMtpPrefix,
        clock: u64,
        ns: &PrefixNamespace,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.record_prompt(tokens.clone(), ns);
        if self.cap == 0 || self.max_bytes == 0 {
            return;
        }
        let mut solo_seen = std::collections::HashSet::new();
        let mut entry_bytes = prefix.add_unique_bytes(&mut solo_seen);
        if let Some((ref ms, ref hc)) = mtp {
            entry_bytes = entry_bytes.saturating_add(ms.add_unique_bytes(hc.as_ref(), &mut solo_seen));
        }
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens && &e.ns == ns) {
            self.entries.swap_remove(pos);
        }
        // Only static-fingerprint KV (base model or server-wide lowrank overlay) goes to the disk prompt cache.
        if let Some(sp) = self.spill.as_mut().filter(|_| ns.is_disk_cacheable()) {
            sp.push((tokens.clone(), prefix.clone(), mtp.clone()));
        }
        self.entries.push(RadixEntry {
            tokens,
            ns: ns.clone(),
            prefix,
            mtp,
            last_used: clock,
            lifetime: std::sync::Arc::new(()),
        });
        self.total_bytes = self.distinct_entry_bytes();
        while self.entries.len() > 1
            && (self.entries.len() > self.cap || self.total_bytes > self.max_bytes)
        {
            let last_idx = self.entries.len() - 1;
            let evict_idx = self.entries[..last_idx]
                .iter()
                .enumerate()
                .filter(|(_, e)| ns.is_disk_cacheable() || !e.ns.is_disk_cacheable())
                .min_by_key(|(_, e)| e.last_used)
                .map_or(last_idx, |(i, _)| i);
            self.entries.remove(evict_idx);
            self.total_bytes = self.distinct_entry_bytes();
        }
    }
}

/// Publish a slot's completed `body_anchor` and `prompt_anchor` (or stateless `max_reuse` prefix)
/// into `RadixPrefixCache` AFTER decoding finishes (or before eviction), avoiding any CoW buffer
/// sharing during the request's own decode loop while ensuring cross-slot and interleaved retries
/// hit the full 14k+ prompt anchor instead of a short learned prefix.
pub(in crate::serve) fn publish_completed_anchors(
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
                &slot.ns,
            );
            published_any = true;
        }
    }
    if !published_any && !cache.has_recurrent_state() && prompt_len > 1 {
        let n = (prompt_len - 1).min(cache.len()).min(slot.cached_tokens.len());
        if n >= MIN_LEARNED_PREFIX_TOKENS
            && let Ok(shared) = cache.export_shared_stateless_at(n)
        {
            radix.insert(slot.cached_tokens[..n].to_vec(), shared, mtp_at(n, None), clock, &slot.ns);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::radix::namespace::test_namespaces;
    use crate::{Array, Device, Result};

    #[test]
    fn radix_salting_isolates_loop_depth_adapters_and_kv_modifier() -> Result<()> {
        let tokens = [10, 20, 30, 40];
        let namespaces = test_namespaces();
        let mut radix = RadixPrefixCache::new(1);
        radix.enable_spill();
        for (i, ns) in namespaces.iter().enumerate() {
            let mut cache = crate::kvcache::KvCache::new(1, Default::default());
            let plane = Array::from_slice(&[i as f32; 4], &[1, 1, 4, 1], Device::Cpu)?;
            use crate::kvcache::KvPlane;
            cache.commit(vec![Some((KvPlane::Single(plane.clone()), KvPlane::Single(plane)))], vec![None], 4);
            radix.insert(tokens.to_vec(), cache.export_shared_prefix()?, None, i as u64, ns);
            for not_yet in &namespaces[i + 1..] {
                assert_eq!(radix.best_prefix_len(&tokens, 4, not_yet), 0);
                assert_eq!(radix.best_lcp(&tokens, 4, 1, not_yet), 0);
                assert!(radix.weak_prefix(&tokens, not_yet).is_none());
            }
        }
        let mut limited = RadixPrefixCache::new_with_limits(1, Some(1), None);
        let (_, base, _) = radix.lookup(&tokens, 4, 10, &namespaces[0]).unwrap();
        let mut base_cache = crate::kvcache::KvCache::new(1, Default::default());
        base_cache.import_scoped_shared_prefix(&base, namespaces[0].digest())?;
        limited.insert(tokens.to_vec(), base_cache.export_shared_prefix()?, None, 0, &namespaces[0]);
        limited.insert(tokens.to_vec(), base_cache.export_shared_prefix()?, None, 1, &namespaces[1]);
        assert_eq!(limited.best_prefix_len(&tokens, 4, &namespaces[0]), 4);
        assert_eq!(limited.best_prefix_len(&tokens, 4, &namespaces[1]), 0);
        assert_eq!(radix.take_spills().len(), 1);
        for (i, ns) in namespaces.iter().enumerate() {
            let (n, hit, _) = radix.lookup(&tokens, 3, 10, ns).unwrap();
            let mut cache = crate::kvcache::KvCache::new(1, Default::default());
            let other = &namespaces[(i + 1) % namespaces.len()];
            assert!(matches!(
                cache.import_scoped_shared_prefix(&hit, other.digest()),
                Err(crate::Error::InvalidArgument(msg)) if msg == "shared KV prefix namespace mismatch"
            ));
            assert_eq!(cache.len(), 0);
            cache.import_scoped_shared_prefix(&hit, ns.digest())?;
            assert_eq!(n, 3);
            assert_eq!(cache.len(), 3);
            let keys = cache.stores(0).unwrap().0.try_slice(2, 0, n)?;
            assert_eq!(keys.to_bits()?, vec![(i as f32).to_bits(); n]);
        }
        Ok(())
    }
}
