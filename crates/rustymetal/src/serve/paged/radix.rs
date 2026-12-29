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
            .map(|e| e.seq.reusable_radix_prefix(common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse)))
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
            let m = e.seq.reusable_radix_prefix(common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse));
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
                    && e.seq.reusable_radix_prefix(common_prefix_len(&e.tokens, tokens)) == tokens.len()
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

    #[test]
    fn estimate_path_paged_kv_bytes_gguf_lfm2_head_array_and_qwen35_recurrent_mask() {
        use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
        use crate::gguf_write::{GgufWriter, TensorSpec};
        use crate::kvcache::KvQuant;
        use crate::kvcache::pool::{gdn_recurrent_bytes, shortconv_recurrent_bytes};
        use crate::serve::paged::{estimate_path_paged_kv_bytes, paged_raw_bytes, paged_slot_geometry};

        // 1. LFM2 GGUF with per-layer `attention.head_count` array (`[0, 2, 0, 2]`) and
        //    `attention.head_count_kv` array (`[0, 1, 0, 1]`): exact parity with loaded model.
        let p_lfm2 = std::env::temp_dir().join(format!("rmx-est-lfm2-arr-{}.gguf", std::process::id()));
        let (d, nh, nkv, hd, k, ff, v) = (64usize, 2, 1, 32, 3, 64, 32);
        let pat = "CACA";
        let heads_arr: Vec<u32> = pat.chars().map(|c| if c == 'A' { nh as u32 } else { 0 }).collect();
        let kv_arr: Vec<u32> = pat.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
        let md_lfm2 = vec![
            ("general.architecture".into(), Value::String("lfm2".into())),
            ("lfm2.block_count".into(), Value::U32(pat.len() as u32)),
            ("lfm2.context_length".into(), Value::U32(256)),
            ("lfm2.embedding_length".into(), Value::U32(d as u32)),
            ("lfm2.feed_forward_length".into(), Value::U32(ff as u32)),
            ("lfm2.attention.head_count".into(), Value::Array(ArrayValue::U32(heads_arr))),
            ("lfm2.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv_arr))),
            ("lfm2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("lfm2.rope.freq_base".into(), Value::F32(10000.0)),
            ("lfm2.shortconv.l_cache".into(), Value::U32(k as u32)),
            ("lfm2.vocab_size".into(), Value::U32(v as u32)),
        ];
        let mut specs = Vec::new();
        let mut blobs = Vec::new();
        let mut add = |name: String, shape: &[usize]| {
            let n: usize = shape.iter().product();
            blobs.push(vec![0u8; n * 4]);
            specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
        };
        add("token_embd.weight".into(), &[v, d]);
        add("token_embd_norm.weight".into(), &[d]);
        for (i, ch) in pat.chars().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), &[d]);
            add(p("ffn_norm.weight"), &[d]);
            if ch == 'C' {
                add(p("shortconv.in_proj.weight"), &[3 * d, d]);
                add(p("shortconv.conv.weight"), &[d, k]);
                add(p("shortconv.out_proj.weight"), &[d, d]);
            } else {
                add(p("attn_q.weight"), &[nh * hd, d]);
                add(p("attn_k.weight"), &[nkv * hd, d]);
                add(p("attn_v.weight"), &[nkv * hd, d]);
                add(p("attn_output.weight"), &[d, nh * hd]);
                add(p("attn_q_norm.weight"), &[hd]);
                add(p("attn_k_norm.weight"), &[hd]);
            }
            add(p("ffn_gate.weight"), &[ff, d]);
            add(p("ffn_up.weight"), &[ff, d]);
            add(p("ffn_down.weight"), &[d, ff]);
        }
        let mut w = GgufWriter::new(std::fs::File::create(&p_lfm2).unwrap(), &md_lfm2, specs).unwrap();
        for b in &blobs {
            w.write_tensor(b).unwrap();
        }
        w.finish().unwrap();

        let lfm2_model = Gguf::open(&p_lfm2, Device::Cpu).unwrap().load_model().unwrap();
        let (ctx, slots) = (512usize, 2usize);
        let radix = slots.saturating_mul(6).clamp(6, 16);
        let kv_dense = KvCacheConfig::default();
        let (per_slot_blk, blk_sz) = paged_slot_geometry(ctx, None);
        let want_lfm2_dense = PagedKvPool::estimate_bucketed_bytes_for_model(&lfm2_model, slots * per_slot_blk, blk_sz, &kv_dense)
            .saturating_add(paged_raw_bytes(&lfm2_model, &kv_dense, slots, None)) as u64;
        let got_lfm2_dense = estimate_path_paged_kv_bytes(&p_lfm2, ctx, slots, &kv_dense, false).unwrap();
        assert_eq!(got_lfm2_dense, want_lfm2_dense, "LFM2 array head_count dense estimate mismatch");
        assert_eq!(
            paged_raw_bytes(&lfm2_model, &kv_dense, slots, None),
            shortconv_recurrent_bytes(2, k, d) * (slots + radix),
        );
        let _ = std::fs::remove_file(&p_lfm2);

        // 2. Qwen3.5 GGUF with `nextn_predict_layers = 1` + nonperiodic `attention.recurrent_layers`
        //    mask `[true, false, true, true, false]` (5 decoder layers: 2 full attn + 3 linear):
        //    both `model_config()` path and header-only fallback must match exact compacted+GDN bytes.
        for with_ssm_tensors in [true, false] {
            let p_q35 = std::env::temp_dir().join(format!(
                "rmx-est-q35-mask-{}-{}.gguf",
                std::process::id(),
                usize::from(with_ssm_tensors)
            ));
            let mask = vec![true, false, true, true, false];
            let md_q35 = vec![
                ("general.architecture".into(), Value::String("qwen35".into())),
                ("qwen35.block_count".into(), Value::U32(6)),
                ("qwen35.nextn_predict_layers".into(), Value::U32(1)),
                ("qwen35.embedding_length".into(), Value::U32(64)),
                ("qwen35.feed_forward_length".into(), Value::U32(128)),
                ("qwen35.vocab_size".into(), Value::U32(32)),
                ("qwen35.attention.head_count".into(), Value::U32(4)),
                ("qwen35.attention.head_count_kv".into(), Value::U32(2)),
                ("qwen35.attention.key_length".into(), Value::U32(64)),
                ("qwen35.attention.value_length".into(), Value::U32(64)),
                ("qwen35.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
                ("qwen35.rope.dimension_count".into(), Value::U32(32)),
                ("qwen35.full_attention_interval".into(), Value::U32(4)),
                ("qwen35.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(mask))),
                ("qwen35.ssm.conv_kernel".into(), Value::U32(4)),
                ("qwen35.ssm.state_size".into(), Value::U32(32)),
                ("qwen35.ssm.group_count".into(), Value::U32(2)),
                ("qwen35.ssm.time_step_rank".into(), Value::U32(4)),
                ("qwen35.ssm.inner_size".into(), Value::U32(32)),
            ];
            let mut q_specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![64, 32] }];
            let mut q_blobs = vec![vec![0u8; 64 * 32 * 2]];
            if with_ssm_tensors {
                for l in [0usize, 2, 3] {
                    q_specs.push(TensorSpec { name: format!("blk.{l}.ssm_a"), ty: GgmlType::F32, dims: vec![4] });
                    q_blobs.push(vec![0u8; 16]);
                }
            }
            let mut wq = GgufWriter::new(std::fs::File::create(&p_q35).unwrap(), &md_q35, q_specs).unwrap();
            for b in &q_blobs {
                wq.write_tensor(b).unwrap();
            }
            wq.finish().unwrap();
            if with_ssm_tensors {
                let mc = Gguf::open_header_only(&p_q35, Device::Cpu).unwrap().model_config().unwrap();
                assert_eq!(mc.config.num_layers, 5);
                assert_eq!(mc.mtp_layers, 1);
            }
            let rec_3l = gdn_recurrent_bytes(3, 2, 4, 32, 8, 4, Dtype::BF16) * (slots + radix);
            let want_dense = (PagedKvPool::estimate_bucketed_bytes(2, slots * per_slot_blk, 2, blk_sz, 64, Dtype::BF16, None, true) + rec_3l) as u64;
            let wrong_periodic_1l = (PagedKvPool::estimate_bucketed_bytes(1, slots * per_slot_blk, 2, blk_sz, 64, Dtype::BF16, None, true)
                + gdn_recurrent_bytes(5, 2, 4, 32, 8, 4, Dtype::BF16) * (slots + radix)) as u64;
            let got_dense = estimate_path_paged_kv_bytes(&p_q35, ctx, slots, &kv_dense, false).unwrap();
            assert_eq!(got_dense, want_dense, "Qwen3.5 nonperiodic mask + MTP dense mismatch (with_ssm={with_ssm_tensors})");
            assert_ne!(got_dense, wrong_periodic_1l);

            let kv_tq4 = KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() };
            let (s_blk, s_sz) = paged_slot_geometry(ctx, Some(KvQuant::SealedTq4));
            let want_sealed = (PagedKvPool::estimate_bucketed_bytes(2, slots * s_blk, 2, s_sz, 64, Dtype::BF16, Some(KvQuant::SealedTq4), true)
                + crate::kvcache::tq4::paged_sealed::seal_tx::raw_estimate(2, 2, 64, false, slots * 2 + radix)
                + rec_3l) as u64;
            let got_sealed = estimate_path_paged_kv_bytes(&p_q35, ctx, slots, &kv_tq4, true).unwrap();
            assert_eq!(got_sealed, want_sealed, "Qwen3.5 nonperiodic mask + MTP sealed mismatch (with_ssm={with_ssm_tensors})");
            let _ = std::fs::remove_file(&p_q35);
        }
    }

    #[test]
    fn estimate_path_paged_kv_bytes_oversized_block_count_is_o1_no_alloc() {
        use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
        use crate::gguf_write::{GgufWriter, TensorSpec};
        use crate::serve::paged::estimate_path_paged_kv_bytes;

        let kv = KvCacheConfig::default();
        // 1. Oversized scalar `block_count` (`u64::MAX / 2` and `1_000_000_000`) on header-only
        //    fallback (no `blk.*.ssm_a` -> `model_config()` fails): must neither panic nor
        //    allocate proportional vectors, using closed-form `layers / interval` and O(1) sizing.
        for (idx, huge_layers) in [1_000_000_000u64, u64::MAX / 2].into_iter().enumerate() {
            let p = std::env::temp_dir().join(format!("rmx-est-huge-scalar-{}-{idx}.gguf", std::process::id()));
            let md = vec![
                ("general.architecture".into(), Value::String("qwen35".into())),
                ("qwen35.block_count".into(), Value::U64(huge_layers)),
                ("qwen35.embedding_length".into(), Value::U32(64)),
                ("qwen35.attention.head_count".into(), Value::U32(4)),
                ("qwen35.attention.head_count_kv".into(), Value::U32(2)),
                ("qwen35.attention.key_length".into(), Value::U32(64)),
                ("qwen35.full_attention_interval".into(), Value::U32(4)),
            ];
            let specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![64, 16] }];
            let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), &md, specs).unwrap();
            w.write_tensor(&vec![0u8; 64 * 16 * 2]).unwrap();
            w.finish().unwrap();
            assert!(Gguf::open_header_only(&p, Device::Cpu).unwrap().model_config().is_err());
            let est = estimate_path_paged_kv_bytes(&p, 512, 2, &kv, false);
            let _ = std::fs::remove_file(&p);
            assert!(est.is_some_and(|b| b > 0), "expected controlled saturating estimate for block_count={huge_layers}");
        }

        // 2. Oversized `block_count` paired with a short `attention.head_count_kv` array: must
        //    reject (`None`) immediately without scanning or allocating `layers` entries.
        let p_short = std::env::temp_dir().join(format!("rmx-est-huge-shortarr-{}.gguf", std::process::id()));
        let md_short = vec![
            ("general.architecture".into(), Value::String("lfm2".into())),
            ("lfm2.block_count".into(), Value::U64(1_000_000_000)),
            ("lfm2.embedding_length".into(), Value::U32(64)),
            ("lfm2.attention.head_count".into(), Value::U32(2)),
            ("lfm2.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![0, 1, 0, 1]))),
        ];
        let specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![64, 16] }];
        let mut ws = GgufWriter::new(std::fs::File::create(&p_short).unwrap(), &md_short, specs).unwrap();
        ws.write_tensor(&vec![0u8; 64 * 16 * 4]).unwrap();
        ws.finish().unwrap();
        assert!(estimate_path_paged_kv_bytes(&p_short, 512, 2, &kv, false).is_none());
        let _ = std::fs::remove_file(&p_short);
    }

    #[test]
    fn paged_radix_swa_seq_only_hits_exact_anchor() {
        let mut pool = PagedKvPool::new(1, 4, 1, 4, 8, Dtype::F32, Device::Cpu).unwrap();
        let mut seq = pool.new_seq();
        let k = Array::from_slice(&[0.1f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        let v = Array::from_slice(&[0.2f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        {
            let mut tx = pool.begin_append(&mut seq, 4).unwrap();
            tx.write_layer(0, &k, &v).unwrap();
            tx.commit().unwrap();
        }
        let sk = Array::from_slice(&[0.3f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        let sv = Array::from_slice(&[0.4f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
        crate::eval(&[&sk, &sv]).unwrap();
        let (sk_bits, sv_bits) = (sk.to_bits().unwrap(), sv.to_bits().unwrap());
        seq.swa = Some(vec![crate::kvcache::SwaRingSlot {
            model_layer: 0,
            window: 4,
            ring: 16,
            hkv: 1,
            head_dim: 8,
            k: Some(sk),
            v: Some(sv),
        }]);

        let lora = AdapterSetKey::default();
        let mut radix = PagedRadixCache::new(2, Some(4));
        radix.insert(vec![10, 20, 30, 40], seq, 1, &lora);

        // Partial prefix (len 2 or 3 < 4) must NOT hit or fork an SWA radix entry.
        assert_eq!(radix.best_prefix_len(&[10, 20, 99, 100], 3, &lora), 0);
        assert!(radix.lookup_fork(&[10, 20, 30, 99], 3, 2, &lora).is_none());
        assert!(radix.weak_prefix(&[10, 20], &lora).is_none());

        // Exact anchor hit (len == 4) forks cleanly with identical SWA ring buffers.
        assert_eq!(radix.best_prefix_len(&[10, 20, 30, 40, 50], 4, &lora), 4);
        assert!(radix.weak_prefix(&[10, 20, 30, 40], &lora).is_some());
        let (matched, forked) = radix.lookup_fork(&[10, 20, 30, 40, 50], 4, 3, &lora).unwrap();
        assert_eq!(matched, 4);
        assert!(forked.has_swa_rings());
        let (fk, fv) = forked.swa_rings()[0].stores().unwrap();
        assert_eq!(fk.to_bits().unwrap(), sk_bits);
        assert_eq!(fv.to_bits().unwrap(), sv_bits);
    }

    #[test]
    fn estimate_path_paged_kv_bytes_gemma4_gguf_safetensors_and_oversized() {
        use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
        use crate::gguf_write::{GgufWriter, TensorSpec};
        use crate::kvcache::pool::swa_ring_layer_bytes;
        use crate::kvcache::{PagedPoolGeometry, paged_swa_ring_rows};
        use crate::serve::paged::{estimate_path_paged_kv_bytes, paged_raw_bytes, paged_slot_geometry};

        // 0. Independent pinned expected row counts for `paged_swa_ring_rows`.
        assert_eq!(paged_swa_ring_rows(512, Some(512)), 1024);
        assert_eq!(paged_swa_ring_rows(512, Some(2048)), 2560);
        assert_eq!(paged_swa_ring_rows(512, None), 1536);

        // 1. Gemma 4 safetensors `config.json` (5:1 SWA/global, `prefill_chunk` 512 vs 2048).
        let dir = std::env::temp_dir().join(format!("rmx-est-gemma4-st-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let st_cfg = r#"{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4",
            "torch_dtype":"bfloat16","text_config":{"model_type":"gemma4_text","hidden_size":128,
            "num_hidden_layers":6,"num_attention_heads":4,"num_key_value_heads":4,
            "num_global_key_value_heads":2,"attention_k_eq_v":true,"head_dim":256,
            "global_head_dim":512,"intermediate_size":256,"vocab_size":64,"sliding_window":512,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                           "sliding_attention","sliding_attention","full_attention"]}}"#;
        std::fs::write(dir.join("config.json"), st_cfg).unwrap();
        let (ctx, slots) = (1024usize, 2usize);
        let radix = slots.saturating_mul(6).clamp(6, 16);
        let (per_slot_blk, blk_sz) = paged_slot_geometry(ctx, None);
        for (chunk, want_ring) in [(512usize, 1024usize), (2048usize, 2560usize)] {
            let kv = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
            let got = estimate_path_paged_kv_bytes(&dir, ctx, slots, &kv, false).unwrap();
            let want_pool = PagedKvPool::estimate_bucketed_bytes(1, slots * per_slot_blk, 2, blk_sz, 512, Dtype::BF16, None, true);
            let want_swa = swa_ring_layer_bytes(5, 4, want_ring, 256, Dtype::BF16) * (slots + radix);
            assert_eq!(got, (want_pool + want_swa) as u64, "Gemma4 safetensors estimate mismatch (chunk={chunk})");
            // Wrapper `model_type` with nested `text_config.model_type = "gemma4_text"` must match identically.
            std::fs::write(dir.join("config.json"), st_cfg.replacen("\"gemma4\"", "\"custom_vlm_wrapper\"", 1)).unwrap();
            assert_eq!(estimate_path_paged_kv_bytes(&dir, ctx, slots, &kv, false).unwrap(), got);
            std::fs::write(dir.join("config.json"), st_cfg).unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);

        // 2. Gemma 4 GGUF (bounded header-only path): exact parity against loaded `LlamaModel`,
        //    plus heterogeneous per-layer SWA `head_count_kv` summing.
        let p_g4 = std::env::temp_dir().join(format!("rmx-est-gemma4-gguf-{}.gguf", std::process::id()));
        let (d, im, h, hd_swa, hd_glo, win, v) = (32usize, 32, 4, 64, 128, 512, 32);
        let is_swa = vec![true, true, true, true, true, false];
        let hkv = vec![2u32, 2, 2, 2, 2, 1];
        let md = vec![
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.context_length".into(), Value::U32(4096)),
            ("gemma4.embedding_length".into(), Value::U32(d as u32)),
            ("gemma4.feed_forward_length".into(), Value::U32(im as u32)),
            ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
            ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
            ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
            ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
            ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
            ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
            ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
            ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
            ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("gemma4.attention.sliding_window".into(), Value::U32(win as u32)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
            ("gemma4.vocab_size".into(), Value::U32(v as u32)),
        ];
        let (mut specs, mut blobs) = (Vec::new(), Vec::new());
        let mut add = |name: String, dims: &[usize]| {
            let n: usize = dims.iter().product();
            blobs.push(vec![0u8; n * 4]);
            specs.push(TensorSpec { name, ty: GgmlType::F32, dims: dims.to_vec() });
        };
        add("token_embd.weight".into(), &[d, v]);
        add("output_norm.weight".into(), &[d]);
        for i in 0..6 {
            let p = |s: &str| format!("blk.{i}.{s}");
            let hd = if is_swa[i] { hd_swa } else { hd_glo };
            let hk = hkv[i] as usize;
            add(p("attn_norm.weight"), &[d]);
            add(p("attn_q.weight"), &[d, h * hd]);
            add(p("attn_k.weight"), &[d, hk * hd]);
            if is_swa[i] { add(p("attn_v.weight"), &[d, hk * hd]); }
            add(p("attn_output.weight"), &[h * hd, d]);
            add(p("attn_q_norm.weight"), &[hd]);
            add(p("attn_k_norm.weight"), &[hd]);
            add(p("post_attention_norm.weight"), &[d]);
            add(p("ffn_norm.weight"), &[d]);
            add(p("ffn_gate.weight"), &[d, im]);
            add(p("ffn_up.weight"), &[d, im]);
            add(p("ffn_down.weight"), &[im, d]);
            add(p("post_ffw_norm.weight"), &[d]);
        }
        let mut w = GgufWriter::new(std::fs::File::create(&p_g4).unwrap(), &md, specs).unwrap();
        for b in &blobs { w.write_tensor(b).unwrap(); }
        w.finish().unwrap();
        let mut g4_model = Gguf::open(&p_g4, Device::Cpu).unwrap().load_model().unwrap();
        let kv_g4 = KvCacheConfig { prefill_chunk: Some(512), ..Default::default() };
        let want_g4 = PagedKvPool::estimate_bucketed_bytes_for_model(&g4_model, slots * per_slot_blk, blk_sz, &kv_g4)
            .saturating_add(paged_raw_bytes(&g4_model, &kv_g4, slots, None)) as u64;
        let got_g4 = estimate_path_paged_kv_bytes(&p_g4, ctx, slots, &kv_g4, false).unwrap();
        assert_eq!(got_g4, want_g4, "Gemma4 GGUF path estimate must match loaded model");
        let _ = std::fs::remove_file(&p_g4);

        // Heterogeneous per-layer SWA `head_count_kv` array: must sum per-layer bucketed SWA rings.
        let p_het = std::env::temp_dir().join(format!("rmx-est-g4-het-{}.gguf", std::process::id()));
        let hkv_het = vec![2u32, 4, 2, 4, 2, 1];
        let md_het = vec![
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.embedding_length".into(), Value::U32(d as u32)),
            ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
            ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv_het.clone()))),
            ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
            ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
            ("gemma4.attention.sliding_window".into(), Value::U32(win as u32)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ];
        let mut wh = GgufWriter::new(
            std::fs::File::create(&p_het).unwrap(),
            &md_het,
            vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, v] }],
        )
        .unwrap();
        wh.write_tensor(&vec![0u8; d * v * 4]).unwrap();
        wh.finish().unwrap();
        for (i, &hk) in hkv_het.iter().enumerate() {
            g4_model.gemma4.as_mut().unwrap().layers[i].num_kv_heads = hk as usize;
        }
        let want_het_swa = PagedPoolGeometry::swa_slot_bytes(&g4_model, &kv_g4);
        let want_het = PagedKvPool::estimate_bucketed_bytes_for_model(&g4_model, slots * per_slot_blk, blk_sz, &kv_g4)
            .saturating_add(want_het_swa * (slots + radix)) as u64;
        let got_het = estimate_path_paged_kv_bytes(&p_het, ctx, slots, &kv_g4, false).unwrap();
        let _ = std::fs::remove_file(&p_het);
        assert_eq!(got_het, want_het, "heterogeneous SWA head_count_kv must sum per-layer rings");
        assert_ne!(got_het, want_g4, "heterogeneous SWA head_count_kv must differ from uniform [2;5]");

        // 3. Oversized scalar AND omitted `head_count_kv` Gemma 4 GGUFs stay O(1) with zero
        //    `block_count`-sized allocation (estimator never invokes `model_config()`).
        for (tag, include_kv_heads) in [("scalar", true), ("omitted", false)] {
            let p_huge = std::env::temp_dir().join(format!("rmx-est-g4-huge-{tag}-{}.gguf", std::process::id()));
            let mut md_huge = vec![
                ("general.architecture".into(), Value::String("gemma4".into())),
                ("gemma4.block_count".into(), Value::U64(1_000_000_000)),
                ("gemma4.embedding_length".into(), Value::U32(64)),
                ("gemma4.attention.head_count".into(), Value::U32(4)),
                ("gemma4.attention.key_length".into(), Value::U32(512)),
                ("gemma4.attention.key_length_swa".into(), Value::U32(256)),
                ("gemma4.attention.sliding_window".into(), Value::U32(512)),
                ("gemma4.attention.sliding_window_pattern".into(), Value::U32(6)),
            ];
            if include_kv_heads {
                md_huge.push(("gemma4.attention.head_count_kv".into(), Value::U32(2)));
            }
            let specs_h = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![64, 16] }];
            let mut wh = GgufWriter::new(std::fs::File::create(&p_huge).unwrap(), &md_huge, specs_h).unwrap();
            wh.write_tensor(&vec![0u8; 64 * 16 * 2]).unwrap();
            wh.finish().unwrap();
            let est = estimate_path_paged_kv_bytes(&p_huge, 512, 2, &kv_g4, false);
            let _ = std::fs::remove_file(&p_huge);
            assert!(est.is_some_and(|b| b > 0), "oversized gemma4 ({tag}) must stay O(1) without model_config()");
        }
    }
}
