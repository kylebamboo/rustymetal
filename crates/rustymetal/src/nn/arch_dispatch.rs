//! Architecture-specific [`LlamaModel`] dispatch helpers (KV slot counts, cache reservation,
//! MoE geometry, logit head post-processing, atomic forward predicates, and specialized decoder
//! `forward_hidden` routing), split out of `nn/model.rs`.

use super::{ArchCapabilities, ArchId, DepthKind, FeedForward, KvCache, KvCacheConfig, Linear, LlamaModel, Mixer, NativeBatchKind};
use crate::{Array, Error, Result};

impl LlamaModel {
    /// Exhaustive compile-time architecture discriminator for this model instance.
    pub fn arch_id(&self) -> ArchId {
        if self.qwen4.is_some() {
            ArchId::Qwen4
        } else if self.llama4.is_some() {
            ArchId::Llama4
        } else if self.inkling2.is_some() {
            ArchId::Inkling2
        } else if self.muse.is_some() {
            ArchId::MuseGlimmer
        } else if self.gemma4.is_some() {
            ArchId::Gemma4
        } else if self.deepseek41.is_some() {
            ArchId::DeepSeek41
        } else if self.deepseek2.is_some() {
            ArchId::DeepSeek2
        } else if self.glm5.is_some() {
            ArchId::Glm5
        } else if self.gpt_oss.is_some() {
            ArchId::GptOss
        } else if let Some(nh) = &self.nemotron_h {
            if nh.config.lfm2.is_some() { ArchId::Lfm2 } else { ArchId::NemotronH }
        } else if self.nemochonk.is_some() {
            ArchId::NemoChonk
        } else if self.nanbeige.is_some() {
            ArchId::Nanbeige
        } else if self.config.hybrid.is_some()
            || self.layers.iter().any(|l| matches!(l.mixer, Mixer::Linear(_)))
        {
            ArchId::Qwen35Hybrid
        } else if self.layers.iter().any(|l| l.attn().is_some_and(|a| a.output_gate)) {
            ArchId::MiniCpm5
        } else {
            ArchId::Standard
        }
    }

    /// Five-axis capability descriptor for this model instance (static [`ArchId::base_caps`]
    /// refined by live per-instance config).
    pub fn arch_caps(&self) -> ArchCapabilities {
        let mut caps = self.arch_id().base_caps();
        let (experts, top_k) = self.moe_geometry();
        caps.ffn.moe_geometry = (experts, top_k);
        caps.ffn.has_moe = experts > 1;
        caps.depth.low_mem_flash &= self.config.head_dim <= crate::flash::MAX_D;

        if let Some(l4) = &self.llama4 {
            if l4.config.attn_chunk_size > 0 { caps.kv.supports_kv_window_and_quant = false; }
            caps.kv.supports_paged_kv &= !matches!(self.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) && (l4.config.attn_chunk_size == 0 || (l4.config.no_rope_layer_step > 0 && self.layers.len() >= l4.config.no_rope_layer_step && self.attn_impl != crate::AttnImpl::Flash));
        }
        if self.muse.as_ref().is_some_and(|mu| mu.config.sliding_window > 0 && mu.config.is_swa.iter().any(|&s| s)) {
            caps.kv.supports_kv_window_and_quant = false;
        }
        if self.config.sliding_window.is_some() || self.config.layer_attn.is_some() {
            caps.kv.supports_context_shift = false;
            if (self.gemma4.is_none() && self.muse.is_none()) || self.config.sliding_window.is_some() { caps.kv.supports_paged_kv = false; }
        }
        if self.config.attn_temp_scale.is_some()
            || matches!(self.config.rope_scaling, crate::rope::Scaling::Dynamic { .. })
        {
            caps.kv.supports_context_shift = false;
        }
        if let Some(g4) = &self.gemma4 && g4.config.has_ple_or_kv_sharing() {
            caps.depth.native_batch_decode = NativeBatchKind::SingleSlotOnly;
            caps.kv.supports_paged_kv = false;
            caps.surgery.supports_imatrix = false;
        } else if self.steer.is_some() || (self.qwen4.is_some() && self.attn_impl == crate::AttnImpl::Flash) {
            caps.depth.native_batch_decode = NativeBatchKind::FallbackPerSlot;
        }
        if self.gemma4.as_ref().is_some_and(|g4| !g4.config.is_swa.iter().any(|&s| !s)) || self.muse.as_ref().is_some_and(|mu| !mu.config.is_swa.iter().any(|&s| !s) || matches!(self.config.rope_scaling, crate::rope::Scaling::Dynamic { .. })) { caps.kv.supports_paged_kv = false; }
        if let Some(nh) = &self.nemotron_h {
            caps.kv.supports_paged_kv &= nh.config.lfm2.is_some() || nh.layers.iter().any(|block| block.attn_ref().is_some());
        }
        if let Some(g5) = &self.glm5 {
            if g5.config.loop_cfg.is_some() {
                caps.depth.depth_kind = DepthKind::LoopedCore;
                caps.surgery.supports_wsp = false;
            } else if g5.config.hc_mult <= 1 {
                caps.depth.depth_kind = DepthKind::UniformStack;
            }
        }
        if let Some(ink) = &self.inkling2
            && ink.config.loop_cfg.is_none()
        {
            caps.depth.depth_kind = DepthKind::UniformStack;
        }
        caps
    }

    /// Active MoE offload rung and offloaded physical layer count (derived directly from live
    /// [`crate::moe::Experts::Offloaded`] handles).
    pub fn moe_offload_info(&self) -> (crate::offload::OffloadRung, usize) {
        let from_ex = |ex: &crate::moe::Experts| match ex {
            crate::moe::Experts::Offloaded(h) => Some((h.store.rung(), h.store.offloaded_layer_count())),
            _ => None,
        };
        for b in &self.layers {
            if let FeedForward::Moe(m) = &b.mlp
                && let Some(info) = from_ex(&m.down)
            {
                return info;
            }
        }
        if let Some(g4) = &self.gemma4 {
            for l in &g4.layers {
                if let Some(m) = &l.moe
                    && let Some(info) = from_ex(&m.down_exps)
                {
                    return info;
                }
            }
        }
        if let Some(ik) = &self.inkling2 {
            for l in &ik.layers {
                if let Some(info) = from_ex(&l.moe.down) {
                    return info;
                }
            }
        }
        if let Some(ds) = &self.deepseek2 {
            for b in &ds.layers {
                if let FeedForward::Moe(m) = &b.mlp
                    && let Some(info) = from_ex(&m.down)
                {
                    return info;
                }
            }
        }
        if let Some(g5) = &self.glm5 {
            for l in &g5.layers {
                if let FeedForward::Moe(m) = &l.mlp
                    && let Some(info) = from_ex(&m.down)
                {
                    return info;
                }
            }
        }
        if let Some(nh) = &self.nemotron_h {
            for b in &nh.layers {
                match &b.mixer {
                    crate::nemotron_h::NhMixer::Moe(m) => {
                        if let Some(info) = from_ex(&m.down) {
                            return info;
                        }
                    }
                    crate::nemotron_h::NhMixer::Ffn(FeedForward::Moe(m)) => {
                        if let Some(info) = from_ex(&m.down) {
                            return info;
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(nc) = &self.nemochonk {
            for b in &nc.layers {
                if let Some(crate::nemochonk::NemoChonkFfn::Moe { moe, .. }) = &b.ffn
                    && let Some(info) = from_ex(&moe.down)
                {
                    return info;
                }
            }
        }
        (crate::offload::OffloadRung::AllResident, 0)
    }

    /// Effective MTP draft depth (`0` on Rung 2/3 offloaded inline heads; external sidecar / CLI overrides kept).
    pub fn effective_mtp_draft_k(&self, explicit_cli: Option<usize>) -> usize {
        let Some(head) = self.mtp_head() else { return 0; };
        if explicit_cli.is_none() && self.nemochonk.as_deref().and_then(|nc| nc.mtp.as_deref()).is_some_and(|h| h.from_sidecar) {
            return head.default_k();
        }
        let (rung, offloaded) = self.moe_offload_info();
        crate::offload::effective_mtp_draft_k(explicit_cli, head.default_k(), rung, offloaded)
    }

    /// Effective structural [`crate::gguf::SamplingArch`] for serve sampling presets.
    pub fn effective_sampling_arch(&self) -> Option<crate::gguf::SamplingArch> {
        if let Some(a) = self.sampling_arch {
            return Some(a);
        }
        if self.qwen4.is_some() {
            return Some(crate::gguf::SamplingArch::Qwen4Exp);
        }
        if self.gemma4.is_some() {
            return Some(crate::gguf::SamplingArch::Gemma4);
        }
        if self.nemochonk.is_some() {
            return Some(crate::gguf::SamplingArch::NemoChonk);
        }
        None
    }

    /// Whether this model was loaded in opt-in `--f32-residual` inference mode.
    pub fn is_f32_residual(&self) -> bool {
        self.f32_residual
    }

    /// Logical KV cache slots (`config.num_layers`, `first_kv_shared` on KV-sharing Gemma 4, or
    /// `cache_slots()` on `inkling2_loop`).
    pub fn cache_layers(&self) -> usize {
        if let Some(g4) = &self.gemma4 {
            g4.topology.cache_layers
        } else if let Some(nb) = &self.nanbeige {
            nb.logical_layers()
        } else if let Some(ink) = &self.inkling2 {
            ink.config.cache_slots()
        } else if self.deepseek41.is_some() {
            self.config.num_layers
        } else if let Some(ds) = &self.deepseek2 {
            ds.layers.len()
        } else if let Some(g5) = &self.glm5 {
            g5.config.cache_slots(g5.layers.len())
        } else if let Some(nh) = &self.nemotron_h {
            nh.layers.len()
        } else if let Some(nc) = &self.nemochonk {
            nc.layers.len()
        } else {
            self.layers.len()
        }
    }

    /// First and last attention layer indices protected as Q8 when TQ4 boundary protection is
    /// active (`(0, 2L-1)` for looped Nanbeige; first/last `NhMixer::Attention` for Nemotron-H/LFM2).
    pub(crate) fn tq4_boundary(&self) -> Option<(usize, usize)> {
        if self.nanbeige.is_some() {
            let n = self.cache_layers();
            return (n > 0).then(|| (0, n - 1));
        }
        if let Some(nh) = &self.nemotron_h {
            let mut idx = nh.layers.iter().enumerate().filter_map(|(i, b)| {
                matches!(b.mixer, crate::nemotron_h::NhMixer::Attention(_)).then_some(i)
            });
            return idx.next().map(|first| (first, idx.next_back().unwrap_or(first)));
        }
        let mut idx = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.mixer, Mixer::Attention(_)).then_some(i));
        idx.next().map(|first| (first, idx.next_back().unwrap_or(first)))
    }

    /// Pre-fix parent TQ4 protected boundary for architectures whose boundary changed (looped
    /// Nanbeige: physical `m.layers` attention endpoints instead of logical `0..cache_layers()`;
    /// Nemotron-H/LFM2: stack endpoints `(0, cache_layers() - 1)` instead of first/last
    /// `NhMixer::Attention`), returning `None` whenever unchanged.
    pub(crate) fn legacy_tq4_boundary(&self) -> Option<(usize, usize)> {
        let cur = self.tq4_boundary()?;
        if self.nanbeige.is_some() && self.layers.len() != self.cache_layers() {
            let mut idx = self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| matches!(l.mixer, Mixer::Attention(_)).then_some(i));
            let old = idx.next().map(|first| (first, idx.next_back().unwrap_or(first)))?;
            return (old != cur).then_some(old);
        }
        if self.nemotron_h.is_some() {
            let n = self.cache_layers();
            let old = (0, n.saturating_sub(1));
            return (n > 0 && old != cur).then_some(old);
        }
        None
    }

    /// Per-cache-slot attention mask for `legacy_tq4_boundary` validation: `true` at logical
    /// cache slots that MUST hold populated K/V planes when `len > 0` (`false` on non-attention
    /// slots such as Nemotron-H/LFM2 Mamba/MLP/MoE blocks).
    pub(crate) fn tq4_attention_slot_mask(&self) -> Vec<bool> {
        let n = self.cache_layers();
        if let Some(nh) = &self.nemotron_h {
            return nh
                .layers
                .iter()
                .map(|b| matches!(b.mixer, crate::nemotron_h::NhMixer::Attention(_)))
                .collect();
        }
        if self.layers.is_empty() {
            return vec![true; n];
        }
        (0..n)
            .map(|i| matches!(self.layers[i % self.layers.len()].mixer, Mixer::Attention(_)))
            .collect()
    }

    /// Whether prefill chunks must keep images whole: every model with image input (an image is
    /// identified by its start id, which a later chunk would not see; Gemma 4 also decodes the
    /// image block non-causally).
    pub fn whole_images_per_forward(&self) -> bool {
        self.media.is_some()
    }

    /// True when this model uses standard uniform GQA `LlamaModel::layers` eligible for zero-copy
    /// `SharedKvTrunk` / Slice 3a Radix-Trunk MMA (excludes `qwen4`/`llama4`/`inkling2`/`nemochonk`/
    /// `gpt_oss`/MLA/Gemma4/hybrid-recurrent caches).
    pub(crate) fn supports_shared_kv_trunk(&self) -> bool {
        self.arch_caps().kv.supports_shared_kv_trunk
    }

    /// An empty cache in the default (full) mode.
    pub fn new_cache(&self) -> KvCache {
        KvCache::init_model_layout(self, KvCacheConfig::default()).0
    }

    /// An empty cache in mode `config` (docs/FP_CONTRACT.md "KV cache modes": every mode other
    /// than the default is a different model).
    pub fn new_cache_with(&self, config: KvCacheConfig) -> Result<KvCache> {
        KvCache::for_model(self, config)
    }

    /// KV memory of this model for a cache in mode `config` whose first call has `prompt`
    /// tokens and which reaches `context` tokens, used as `usage` says ([`crate::kvcache::estimate`];
    /// hybrids: the attention layers' rows plus the linear layers' constant-size states).
    pub fn kv_estimate(
        &self,
        prompt: usize,
        context: usize,
        config: &KvCacheConfig,
        usage: crate::kvcache::KvUse,
    ) -> crate::kvcache::KvEstimate {
        crate::linear::kv_estimate(self, prompt, context, 0, config, usage)
    }

    /// [`LlamaModel::kv_estimate`] for a cache that reserved `reserve` tokens
    /// ([`KvCache::reserve`](crate::kvcache::KvCache::reserve)) before its first call: no growth overlap when
    /// `reserve >= context`. Only the stores sized by the hint count it (the K/V stores and DeepSeek / GLM MLA
    /// latents do; Qwen4's QSA indexer and MTP stores size themselves, so a Qwen4 estimate ignores `reserve` and keeps
    /// its growth overlap), see [`LlamaModel::reserve_kv`].
    pub fn kv_estimate_reserved(
        &self,
        prompt: usize,
        context: usize,
        reserve: usize,
        config: &KvCacheConfig,
        usage: crate::kvcache::KvUse,
    ) -> crate::kvcache::KvEstimate {
        crate::linear::kv_estimate(self, prompt, context, reserve, config, usage)
    }

    /// Reserve `tokens` on `cache` ([`KvCache::reserve`](crate::kvcache::KvCache::reserve)) if this model's stores
    /// honour the hint (not Qwen4, whose indexer / pool stores size themselves); the hint [`LlamaModel::kv_estimate_reserved`]
    /// assumes. Returns the tokens reserved (0: none).
    pub fn reserve_kv(&self, cache: &mut KvCache, tokens: usize) -> usize {
        let tokens = if self.arch_caps().kv.honors_kv_reserve { tokens } else { 0 };
        cache.reserve(tokens);
        tokens
    }

    /// MoE routing geometry `(num_experts, top_k)` across this model's layers, or `(1, 1)` for
    /// dense models.
    pub fn moe_geometry(&self) -> (usize, usize) {
        if let Some(mc) = &self.config.moe
            && mc.num_experts > 0
            && mc.num_experts_per_tok > 0
        {
            return (mc.num_experts, mc.num_experts_per_tok);
        }
        if let Some(g4) = &self.gemma4
            && g4.config.num_experts > 0
            && g4.config.num_experts_per_tok > 0
        {
            return (g4.config.num_experts, g4.config.num_experts_per_tok);
        }
        if let Some(nc) = &self.nemochonk
            && nc.config.has_moe()
        {
            return (nc.config.moe.num_experts.max(1), nc.config.moe.num_experts_per_tok.max(1));
        }
        if let Some(nh) = &self.nemotron_h {
            for blk in &nh.layers {
                match &blk.mixer {
                    crate::nemotron_h::NhMixer::Moe(m) => {
                        return (m.down.num_experts().max(1), m.top_k.max(1));
                    }
                    crate::nemotron_h::NhMixer::Ffn(FeedForward::Moe(m)) => {
                        return (m.down.num_experts().max(1), m.top_k.max(1));
                    }
                    _ => {}
                }
            }
            if nh.config.num_experts > 0 && nh.config.num_experts_per_tok > 0 {
                return (nh.config.num_experts, nh.config.num_experts_per_tok);
            }
        }
        for layer in &self.layers {
            if let FeedForward::Moe(m) = &layer.mlp {
                return (m.down.num_experts().max(1), m.top_k.max(1));
            }
        }
        (1, 1)
    }

    /// Whether unchunked multi-token `forward` must run inside `linear::atomic_call` so recurrent
    /// or multi-tier cache states roll back cleanly on error.
    pub(crate) fn requires_atomic_multi_token_forward(&self) -> bool {
        self.arch_caps().kv.has_recurrent_state
    }

    /// Final post-stack normalisation applied before the output head (identity on Qwen4).
    pub(crate) fn norm_hidden_for_logits(&self, x: &Array) -> Result<Array> {
        if self.qwen4.is_some() { Ok(x.clone()) } else { self.norm.forward(x) }
    }

    pub(crate) fn subspace_checkpoint_digest(&self, dir: &std::path::Path) -> Result<String> {
        crate::wsp::W0Identity::from_safetensors_dir(dir, self).map(|identity| identity.w0_sha256)
    }

    pub(crate) fn try_head_linear(&self) -> Result<&Linear> {
        self.lm_head.as_ref().or_else(|| self.embed.resident_linear())
            .ok_or_else(|| Error::InvalidArgument("host-offloaded embed_tokens requires an independent output projection".into()))
    }

    /// Differentiable post-`lm_head` logit transform (`logit_scale`, `final_logit_softcapping`,
    /// and unpadded vocabulary slice) shared by inference and training loss.
    pub(crate) fn head_post(&self) -> super::activations::HeadPost {
        if let Some(ink) = &self.inkling2 {
            let v_unpad = ink.config.vocab_size_unpadded;
            return super::activations::HeadPost {
                logit_scale: None,
                final_logit_softcap: ink.config.final_logit_softcapping,
                vocab_slice: (v_unpad < self.config.vocab_size).then_some(v_unpad),
            };
        }
        if let Some(mu) = &self.muse {
            return super::activations::HeadPost {
                logit_scale: mu.config.logit_scale,
                final_logit_softcap: mu.config.final_logit_softcapping,
                vocab_slice: None,
            };
        }
        if let Some(g4) = &self.gemma4 {
            return super::activations::HeadPost {
                logit_scale: None,
                final_logit_softcap: g4.config.final_logit_softcapping,
                vocab_slice: None,
            };
        }
        super::activations::HeadPost::default()
    }

    /// Final norm and output projection of hidden rows [N, hidden]: logits [N, vocab]. Every
    /// op is per row, so any subset of rows gives the bits of the full forward's rows.
    pub fn logits_from_hidden(&self, x: &Array) -> Result<Array> {
        let mut h = self.norm_hidden_for_readout(x)?;
        if self.nemochonk.as_ref().is_some_and(|nc| nc.config.unemb_logits_in_fp32)
            && h.dtype() != crate::Dtype::F32
        {
            h = h.try_astype(crate::Dtype::F32)?;
        }
        let mm = if crate::inkling2::wsp_probe::is_active() {
            crate::MatmulImpl::Exact
        } else {
            self.effective_matmul()
        };
        let raw = self.try_head_linear()?.forward_with(&h, mm)?;
        self.head_post().apply(&raw)
    }

    /// Maximum rows materialized in one `[chunk, vocab]` Exact logit-lens chunk (`<= 128`).
    pub const MAX_EXACT_LOGIT_CHUNK_ROWS: usize = 128;

    /// Project hidden rows `[N, hidden]` -> `[chunk, vocab]` in `<= 128`-row Exact-tier chunks,
    /// passing each evaluated chunk `(row_start, chunk_logits)` to `f` and dropping it before
    /// projecting the next so peak logit memory stays `O(128 * vocab)` rather than `O(N * vocab)`
    /// (`docs/FP_CONTRACT_WSP.md` §12.4).
    pub fn for_each_exact_logits_chunk<F>(&self, x: &Array, mut f: F) -> Result<()>
    where
        F: FnMut(usize, Array) -> Result<()>,
    {
        let &[n_rows, _] = x.shape() else {
            return Err(Error::InvalidArgument(format!(
                "exact_logits_from_hidden expects [N, hidden], got {:?}",
                x.shape()
            )));
        };
        let eval_chunk = |chunk: &Array| -> Result<Array> {
            let mut h = self.norm_hidden_for_logits(chunk)?;
            if self.nemochonk.as_ref().is_some_and(|nc| nc.config.unemb_logits_in_fp32)
                && h.dtype() != crate::Dtype::F32
            {
                h = h.try_astype(crate::Dtype::F32)?;
            }
            let raw = self.try_head_linear()?.forward_with(&h, crate::MatmulImpl::Exact)?;
            self.head_post().apply(&raw)
        };
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + Self::MAX_EXACT_LOGIT_CHUNK_ROWS).min(n_rows);
            let sub = if r0 == 0 && r1 == n_rows {
                x.clone()
            } else {
                x.try_slice(0, r0, r1)?.try_contiguous()?
            };
            let out = eval_chunk(&sub)?;
            crate::eval(&[&out])?;
            f(r0, out)?;
            r0 = r1;
        }
        Ok(())
    }

    /// Exact-tier final norm and output projection of hidden rows `[N, hidden]` -> `[N, vocab]`,
    /// always using `MatmulImpl::Exact` regardless of `self.exec_mode` and chunked at `<= 128`
    /// rows (`docs/FP_CONTRACT_WSP.md` §12.4). Prefer [`Self::for_each_exact_logits_chunk`] when
    /// streaming per-row reductions so `[N, vocab]` is never retained simultaneously.
    pub fn exact_logits_from_hidden(&self, x: &Array) -> Result<Array> {
        let &[n_rows, _] = x.shape() else {
            return Err(Error::InvalidArgument(format!(
                "exact_logits_from_hidden expects [N, hidden], got {:?}",
                x.shape()
            )));
        };
        if n_rows == 0 {
            return Err(Error::InvalidArgument(
                "exact_logits_from_hidden requires at least one row".into(),
            ));
        }
        let mut parts = Vec::with_capacity(n_rows.div_ceil(Self::MAX_EXACT_LOGIT_CHUNK_ROWS));
        self.for_each_exact_logits_chunk(x, |_, out| {
            parts.push(out);
            Ok(())
        })?;
        if parts.len() == 1 {
            return Ok(parts.remove(0));
        }
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 0)
    }

    /// Dispatch specialized architecture stacks. Return `Ok(None)` and leave
    /// `cache` available for the generic `self.layers` stack.
    pub(super) fn dispatch_arch_hidden(
        &self,
        tokens: &[u32],
        b: usize,
        cache: &mut Option<&mut KvCache>,
        rope_len: Option<u64>,
        pad_mask: Option<&Array>,
    ) -> Result<Option<Array>> {
        if let Some(q4) = &self.qwen4 {
            if cache.is_none() && crate::checkpoint::enabled(self) {
                return super::qwen4_checkpoint::hidden_qwen4(self, q4, tokens, b, rope_len).map(Some);
            }
            return crate::qwen4::forward_hidden(self, q4, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        if let Some(l4) = &self.llama4 {
            if cache.is_none() && crate::checkpoint::enabled(self) {
                return self.hidden_llama4_checkpointed(l4, tokens, b, rope_len).map(Some);
            }
            return crate::llama4::forward_hidden(self, l4, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        if let Some(ink) = &self.inkling2 {
            if self.steer.is_some() {
                return Err(Error::Unsupported(
                    "residual steering is not yet supported on Inkling 2 models".into(),
                ));
            }
            return crate::inkling2::forward_hidden(self, ink, tokens, b, cache.take()).map(Some);
        }
        if self.nanbeige.is_some() && self.steer.is_some() {
            return Err(Error::Unsupported(
                "residual steering is not supported on looped Nanbeige models".into(),
            ));
        }
        if let Some(mu) = &self.muse {
            return crate::muse::forward_hidden(self, mu, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::forward_hidden(self, g4, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        if let Some(ds) = &self.deepseek2 {
            return crate::deepseek2::forward_hidden(self, ds, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        if let Some(nh) = &self.nemotron_h {
            if cache.is_none() && crate::checkpoint::enabled(self) { return super::extent_forward::hidden_nemotron_h(self, nh, tokens, b).map(Some); }
            return crate::nemotron_h::forward_hidden(self, nh, tokens, b, cache.take(), rope_len).map(Some);
        }
        if let Some(ds) = &self.deepseek41 {
            return ds.forward_hidden(self, tokens, b, cache.take(), pad_mask).map(Some);
        }
        if let Some(nc) = &self.nemochonk {
            return crate::nemochonk::forward_hidden(self, nc, tokens, b, cache.take(), pad_mask).map(Some);
        }
        if let Some(go) = &self.gpt_oss {
            return self.forward_gpt_oss_tapped(go, tokens, b, cache.take(), rope_len, None, false).map(|(x, _)| Some(x));
        }
        if let Some(g5) = &self.glm5 {
            if self.steer.is_some() {
                return Err(Error::Unsupported(format!(
                    "residual steering is not yet supported on {} models",
                    self.hybrid_arch_label()
                )));
            }
            return crate::glm5::model::forward_hidden(self, g5, tokens, b, cache.take(), rope_len)
                .map(Some);
        }
        Ok(None)
    }

    /// Uncached causal hidden states `[T, hidden]` (before final norm) computed directly from
    /// pre-spliced `inputs_embeds` (`[T, hidden]`) using 1D sequential RoPE `0..T` and zero KV cache.
    ///
    /// Bit-identical (`0-ULP`) to [`LlamaModel::hidden_states`] when `embeds` equals the model's
    /// token embedding lookup. Enforces `1 <= T <= max_position_embeddings` unconditionally before
    /// RoPE or attention allocation.
    pub fn hidden_from_embeds(&self, embeds: &Array) -> Result<Array> {
        let c = &self.config;
        if embeds.ndim() != 2 || embeds.shape()[1] != c.hidden_size {
            return Err(Error::InvalidArgument(format!(
                "hidden_from_embeds expects [T, {}], got {:?}",
                c.hidden_size,
                embeds.shape()
            )));
        }
        let t = embeds.shape()[0];
        if t == 0 {
            return Err(Error::InvalidArgument(
                "hidden_from_embeds needs at least one token".into(),
            ));
        }
        if !self.arch_caps().depth.supports_hidden_from_embeds {
            return Err(Error::Unsupported(
                "hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1".into(),
            ));
        }
        let max_pos = self.max_position_embeddings.ok_or_else(|| {
            Error::InvalidArgument(
                "multimodal causal embedding requires positive max_position_embeddings metadata"
                    .into(),
            )
        })?;
        if max_pos == 0 || t > max_pos {
            return Err(Error::InvalidArgument(format!(
                "multimodal sequence length {t} exceeds max_position_embeddings {max_pos}"
            )));
        }
        self.check_active_adapter()?;
        let dt = self.activation_dtype();
        let x = if embeds.dtype() == dt {
            embeds.clone()
        } else {
            embeds.try_astype(dt)?
        }
        .try_reshape(&[1, t, c.hidden_size])?;
        self.hidden_after_embed(x, 1, t, None, None)
    }

    fn hidden_llama4_checkpointed(&self, l4: &crate::llama4::Llama4Extra, tokens: &[u32], b: usize, rope_len: Option<u64>) -> Result<Array> {
        self.check_replay_supported()?;
        let (mut x, env) = crate::llama4::prepare_env(self, l4, tokens, b, None, rope_len)?;
        let (n, every) = (self.layers.len(), self.checkpoint_every.max(1));
        crate::steer::check(&self.steer, n, b)?;
        let mut lo = 0;
        while lo < n {
            let hi = (lo + every).min(n);
            let (x_in, mut xc, mut dummy) = (x.clone(), x, Vec::new());
            for i in lo..hi { xc = crate::llama4::llama4_layer(self, l4, &env, &xc, i, None, &mut dummy, false)?; }
            let env_c = env.clone();
            crate::checkpoint::register_chunk(self, lo, hi, &x_in, &xc, move |snap, xin| {
                let l4c = snap.llama4.as_deref().ok_or_else(|| Error::Internal("checkpoint replay lost Llama 4 extra".into()))?;
                let (mut y, mut dummy) = (xin.clone(), Vec::new());
                for i in lo..hi { y = crate::llama4::llama4_layer(snap, l4c, &env_c, &y, i, None, &mut dummy, false)?; }
                Ok(y)
            })?;
            (x, lo) = (xc, hi);
        }
        x.try_reshape(&[env.b * env.t, self.config.hidden_size])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpt_oss_tapped(
        &self,
        go: &crate::gpt_oss::GptOssExtra,
        tokens: &[u32],
        b: usize,
        cache: Option<&mut KvCache>,
        rope_len: Option<u64>,
        tap: Option<(usize, &[bool])>,
        force_exact: bool,
    ) -> Result<(Array, Vec<Option<Array>>)> {
        let (mut x, env) = crate::gpt_oss::prepare_env(self, go, tokens, b, cache.as_deref(), rope_len)?;
        let n = self.layers.len();
        crate::steer::check(&self.steer, n, b)?;
        let run_layer = |m: &LlamaModel, g: &crate::gpt_oss::GptOssExtra, e: &crate::gpt_oss::GptOssEnv, h: &Array, i: usize, ca: Option<&KvCache>, nk: &mut crate::gpt_oss::GptOssKvBuf, allow_fast: bool| -> Result<Array> {
            use crate::lora::Module as M;
            let ad = m.active_adapter();
            let lo = |md: M| ad.get(i, md);
            let exp_ads = [lo(M::Gate), lo(M::Up), lo(M::Down)];
            crate::gpt_oss::layer_with(
                m, g, e, h, i, ca, nk, allow_fast, exp_ads.map(|o| o.is_some()),
                |base, inp| crate::lora::adapt_all(base, inp, &[lo(M::Q), lo(M::K), lo(M::V)]),
                |lin, inp, mm| crate::lora::linear_adapted(lin, inp, lo(M::O), mm),
                |act, idx| crate::lora::scale_input_gathered(act, idx, exp_ads[2]),
                |slot, ex, inp, idx, bias, mm| {
                    let base = ex.forward_with(inp, idx, mm)?;
                    match exp_ads[slot] {
                        None => crate::gpt_oss::add_expert_bias(&base, bias, idx),
                        Some(l) if l.magnitude().is_some() => crate::gpt_oss::add_expert_bias(&l.apply_gathered(&inp.try_astype(crate::Dtype::F32)?, idx, &base)?, bias, idx),
                        Some(l) => l.apply_gathered(&inp.try_astype(crate::Dtype::F32)?, idx, &crate::gpt_oss::add_expert_bias(&base, bias, idx)?),
                    }
                },
            )
        };
        if tap.is_none() && cache.is_none() && crate::checkpoint::enabled(self) {
            self.check_replay_supported()?;
            let (every, mut lo) = (self.checkpoint_every.max(1), 0);
            while lo < n {
                let hi = (lo + every).min(n);
                let (x_in, mut xc, mut dummy) = (x.clone(), x, Vec::new());
                for i in lo..hi { xc = run_layer(self, go, &env, &xc, i, None, &mut dummy, false)?; }
                let env_c = env.clone();
                crate::checkpoint::register_chunk(self, lo, hi, &x_in, &xc, move |snap, xin| {
                    let goc = snap.gpt_oss.as_deref().ok_or_else(|| Error::Internal("checkpoint replay lost gpt-oss extra".into()))?;
                    let (mut y, mut dummy) = (xin.clone(), Vec::new());
                    for i in lo..hi { y = run_layer(snap, goc, &env_c, &y, i, None, &mut dummy, false)?; }
                    Ok(y)
                })?;
                (x, lo) = (xc, hi);
            }
            return Ok((x.try_reshape(&[env.b * env.t, self.config.hidden_size])?, Vec::new()));
        }
        let mut new_kv = Vec::with_capacity(n);
        let stop_at = tap.map_or(n.saturating_sub(1), |(s, _)| s);
        let mut captured: Vec<Option<Array>> = if tap.is_some() { vec![None; n] } else { Vec::new() };
        if n > 0 {
            for i in 0..=stop_at.min(n - 1) {
                x = run_layer(self, go, &env, &x, i, cache.as_deref(), &mut new_kv, !force_exact)?;
                if let Some((_, mask)) = tap && mask[i] {
                    captured[i] = Some(x.try_reshape(&[env.b * env.t, self.config.hidden_size])?);
                }
            }
        }
        if let Some(ca) = cache { crate::gpt_oss::commit_kv(ca, new_kv, n, env.t); }
        Ok((x.try_reshape(&[env.b * env.t, self.config.hidden_size])?, captured))
    }
}
