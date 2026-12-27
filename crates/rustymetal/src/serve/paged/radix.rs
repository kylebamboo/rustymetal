//! Copy-on-Write LRU Radix Prefix Cache backed by RAII [`PagedSeq`] forks (zero `Array` clones,
//! zero cross-LoRA hits).

use crate::kvcache::PagedSeq;
use crate::serve::lora_set::AdapterSetKey;
use crate::serve::radix::common_prefix_len;
use std::collections::VecDeque;
use std::sync::{Arc, Weak};

/// Default upper bound on cached paged radix entries per model instance.
const MAX_PAGED_RADIX_ENTRIES: usize = 16;

struct PagedRadixEntry {
    entry_id: u64,
    tokens: Vec<u32>,
    /// LoRA adapter set the KV was computed under: entries only match requests of the same set.
    lora: AdapterSetKey,
    seq: PagedSeq,
    last_used: u64,
    lifetime: Arc<()>,
}

/// Cross-slot LRU prefix cache storing [`PagedSeq`] block tables (`fork_prefix`) rather than
/// `Array` clones, keeping `PagedKvPool` `Storage` refcounts strictly exclusive for in-place
/// donation while enabling `O(blocks)` zero-copy cross-slot prefix sharing.
pub(crate) struct PagedRadixCache {
    entries: Vec<PagedRadixEntry>,
    recent_prompts: VecDeque<Vec<u32>>,
    cap: usize,
    next_entry_id: u64,
}

impl PagedRadixCache {
    pub(crate) fn new(num_slots: usize, cap_override: Option<usize>) -> Self {
        let cap = if num_slots == 0 {
            0
        } else {
            cap_override
                .unwrap_or_else(|| (num_slots.max(1).saturating_mul(6)).clamp(6, MAX_PAGED_RADIX_ENTRIES))
        };
        Self {
            entries: Vec::new(),
            recent_prompts: VecDeque::new(),
            cap,
            next_entry_id: 1,
        }
    }

    /// Record a completed prompt's token IDs (zero block retention) for LCP discovery.
    pub(crate) fn record_prompt(&mut self, tokens: Vec<u32>) {
        if tokens.is_empty() || self.recent_prompts.iter().any(|p| *p == tokens) {
            return;
        }
        let recent_cap = self.cap.max(MAX_PAGED_RADIX_ENTRIES);
        if self.recent_prompts.len() >= recent_cap {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(tokens);
    }

    /// Insert or refresh a CoW [`PagedSeq`] prefix entry keyed by `(tokens, lora)`.
    pub(crate) fn insert(
        &mut self,
        tokens: Vec<u32>,
        seq: PagedSeq,
        clock: u64,
        lora: &AdapterSetKey,
    ) {
        if self.cap == 0 || tokens.is_empty() || seq.len() != tokens.len() {
            return;
        }
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.lora == *lora && e.tokens == tokens)
        {
            existing.seq = seq;
            existing.last_used = clock;
            return;
        }
        while self.entries.len() >= self.cap {
            if !self.evict_lru() {
                break;
            }
        }
        let entry_id = self.next_entry_id;
        self.next_entry_id = self.next_entry_id.wrapping_add(1);
        self.entries.push(PagedRadixEntry {
            entry_id,
            tokens,
            lora: lora.clone(),
            seq,
            last_used: clock,
            lifetime: Arc::new(()),
        });
    }

    /// Evict the least-recently-used entry ordered deterministically by `(last_used, entry_id)`.
    /// Dropping its [`PagedSeq`] releases its physical block references immediately.
    pub(crate) fn evict_lru(&mut self) -> bool {
        let Some((idx, _)) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| (e.last_used, e.entry_id))
        else {
            return false;
        };
        self.entries.swap_remove(idx);
        true
    }

    /// Length of the longest cached prefix of `prompt_tokens` (`1..=max_reuse`) matching `lora`
    /// without mutating LRU timestamps.
    pub(crate) fn best_prefix_len(
        &self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        lora: &AdapterSetKey,
    ) -> usize {
        if max_reuse == 0 {
            return 0;
        }
        self.entries
            .iter()
            .filter(|e| e.lora == *lora)
            .map(|e| e.seq.reusable_prefix(common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse)))
            .max()
            .unwrap_or(0)
    }

    /// Look up the longest cached prefix of `prompt_tokens` (`1..=max_reuse`) matching `lora`,
    /// update its `last_used`, and return `(matched_len, forked_seq)`.
    pub(crate) fn lookup_fork(
        &mut self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        clock: u64,
        lora: &AdapterSetKey,
    ) -> Option<(usize, PagedSeq)> {
        if max_reuse == 0 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate().filter(|(_, e)| e.lora == *lora) {
            let m = e.seq.reusable_prefix(common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse));
            if m > 0 && best.is_none_or(|(_, bm)| m > bm) {
                best = Some((i, m));
            }
        }
        let (idx, match_len) = best?;
        self.entries[idx].last_used = clock;
        let forked = self.entries[idx].seq.fork_prefix(match_len).ok()?;
        Some((match_len, forked))
    }

    /// Longest common prefix (`>= min_len`, `<= max_reuse`) across cached entries and recent prompts.
    pub(crate) fn best_lcp(
        &self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        min_len: usize,
    ) -> usize {
        self.entries
            .iter()
            .map(|e| e.tokens.as_slice())
            .chain(self.recent_prompts.iter().map(Vec::as_slice))
            .map(|toks| common_prefix_len(toks, prompt_tokens).min(max_reuse))
            .filter(|&l| l >= min_len)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn diagnostic_prefixes<'a>(
        &'a self,
        lora: &'a AdapterSetKey,
    ) -> impl Iterator<Item = &'a [u32]> {
        self.entries
            .iter()
            .filter(move |e| &e.lora == lora)
            .map(|e| e.tokens.as_slice())
    }

    pub(crate) fn weak_prefix(
        &self,
        tokens: &[u32],
        lora: &AdapterSetKey,
    ) -> Option<Weak<()>> {
        self.entries
            .iter()
            .find(|e| {
                &e.lora == lora
                    && e.seq.reusable_prefix(common_prefix_len(&e.tokens, tokens)) == tokens.len()
            })
            .map(|e| Arc::downgrade(&e.lifetime))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::{KvCacheConfig, PagedKvPool};
    use crate::linear::LinearState;
    use crate::{Array, Device, Dtype};

    #[test]
    fn paged_radix_recurrent_seq_only_hits_exact_anchor() {
        let mut pool = PagedKvPool::new(1, 4, 1, 4, 8, Dtype::F32, Device::Cpu).unwrap();
        let mut seq = pool.new_seq();
        let k = Array::from_slice(&[0.1f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        let v = Array::from_slice(&[0.2f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        {
            let mut tx = pool.begin_append(&mut seq, 4).unwrap();
            tx.write_layer(0, &k, &v).unwrap();
            tx.commit().unwrap();
        }
        let conv = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let s = Array::from_slice(&[2.0f32; 4], &[1, 1, 2, 2], Device::Cpu).unwrap();
        crate::eval(&[&conv, &s]).unwrap();
        let conv_bits = conv.to_bits().unwrap();
        let s_bits = s.to_bits().unwrap();
        seq.linear = Some(vec![Some(LinearState { conv, s })]);

        let lora = AdapterSetKey::default();
        let mut radix = PagedRadixCache::new(2, Some(4));
        radix.insert(vec![10, 20, 30, 40], seq, 1, &lora);

        // Partial prefix (len 2 or 3 < 4) must NOT hit or fork recurrent state.
        assert_eq!(radix.best_prefix_len(&[10, 20, 99, 100], 3, &lora), 0);
        assert!(radix.lookup_fork(&[10, 20, 30, 99], 3, 2, &lora).is_none());
        assert!(radix.weak_prefix(&[10, 20], &lora).is_none());

        // Exact anchor hit (len == 4 <= max_reuse) forks cleanly with identical LinearState.
        assert_eq!(radix.best_prefix_len(&[10, 20, 30, 40, 50], 4, &lora), 4);
        assert!(radix.weak_prefix(&[10, 20, 30, 40], &lora).is_some());
        let (matched, forked) = radix.lookup_fork(&[10, 20, 30, 40, 50], 4, 3, &lora).unwrap();
        assert_eq!(matched, 4);
        assert!(forked.has_recurrent_state());
        let st = forked.linear_state(0).unwrap();
        assert_eq!(st.conv.to_bits().unwrap(), conv_bits);
        assert_eq!(st.s.to_bits().unwrap(), s_bits);
    }

    #[test]
    fn estimate_path_paged_kv_bytes_compacts_qwen35_and_includes_recurrent() {
        let dir = std::env::temp_dir().join(format!("rmx-est-qwen35-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let hybrid_cfg = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
            "torch_dtype":"bfloat16","text_config":{"model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":8,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"intermediate_size":128,"vocab_size":64,
            "rms_norm_eps":1e-6,"attn_output_gate":true,"full_attention_interval":4,
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention",
                           "linear_attention","linear_attention","linear_attention","full_attention"],
            "linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,
            "linear_num_value_heads":4,"linear_value_head_dim":8,"tie_word_embeddings":true,
            "rope_parameters":{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}"#;
        std::fs::write(dir.join("config.json"), hybrid_cfg).unwrap();
        let kv = KvCacheConfig::default();
        let est_hybrid = crate::serve::paged::estimate_path_paged_kv_bytes(&dir, 512, 2, &kv, true).unwrap();
        let est_pool_2l = PagedKvPool::estimate_bucketed_bytes(2, 4, 2, 256, 64, Dtype::BF16, None, true) as u64;
        let est_pool_8l = PagedKvPool::estimate_bucketed_bytes(8, 4, 2, 256, 64, Dtype::BF16, None, true) as u64;
        let _ = std::fs::remove_dir_all(&dir);
        assert!(est_hybrid > est_pool_2l, "hybrid path estimate must include per-slot/radix recurrent bytes");
        assert!(est_hybrid < est_pool_8l, "3:1 hybrid path estimate must be compacted vs 8-layer pool");
    }
}
