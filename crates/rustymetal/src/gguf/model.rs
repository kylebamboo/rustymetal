//! Model loading: `Gguf::load_model` and the Hugging Face names and Q/K row unpermutation.

use super::names::{layer_part, unpermute_raw_rows};
pub use super::names::{hf_name, hf_name_for, unpermute_rows};
use super::repack::{PendingQuant, repack_parallel};
use super::{Gguf, SUPPORTED_QUANT};
use crate::nn::{LlamaModel, Weights};
use crate::offload::{OffloadMode, OffloadOptions, OffloadRung};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;

use super::config::*;

pub(crate) fn inline_ple_table_bytes<'a>(tensors: impl Iterator<Item = &'a super::TensorInfo>) -> u64 {
    tensors.filter(|t| crate::ple_store::is_ple_table_tensor_name(&t.name))
        .fold(0, |bytes, t| bytes.saturating_add(t.nbytes as u64))
}

pub(crate) fn check_ple_placement(device: Device, offload: &OffloadOptions, has_ple: bool, bytes: u64) -> Result<()> {
    if has_ple && bytes > crate::ple_store::MAX_RESIDENT_PLE_BYTES
        && (offload.mode == OffloadMode::None || !crate::filemap::map_weight_files() || device == Device::Cpu)
    {
        return Err(crate::ple_store::resident_ple_error(bytes));
    }
    Ok(())
}

impl Gguf {
    pub(crate) fn nemochonk_kv_estimate(
        &self, device: crate::Device, prompt: usize, context: usize,
        kv: &crate::kvcache::KvCacheConfig, has_mtp: bool, f32_residual: bool,
    ) -> Result<crate::kvcache::KvEstimate> {
        use crate::kvcache::{KvDims, KvUse, estimate};
        let model = self.model_config()?;
        let nc = model.nemochonk.as_ref().ok_or_else(|| Error::Format("missing NemoChonk configuration".into()))?;
        let c = &model.config;
        let dt = if f32_residual { Dtype::F32 } else { self.info("token_embd.weight").and_then(|t| t.ty.dtype()).unwrap_or(Dtype::F32) };
        let dims = KvDims {
            layers: nc.attention_block_count(), heads: c.num_heads, kv_heads: c.num_kv_heads,
            head_dim: c.head_dim, dt, device, attn: crate::AttnImpl::Exact,
        };
        let mut est = estimate(&dims, prompt, context, kv, KvUse::MultiTurn);
        crate::nemochonk::forward::adjust_kv_estimate_cfg(
            &mut est, nc, has_mtp, c, dt, prompt, context, kv, KvUse::MultiTurn,
        );
        Ok(est)
    }

    pub(crate) fn nemochonk_runtime_reserve(&self, mc: &ModelConfig, skip_mtp: bool) -> Option<(crate::kvcache::KvEstimate, u64)> {
        let g = self;
        mc.nemochonk.as_ref().map(|nc| {
        let c = &mc.config;
        let mtp_prefix = format!("blk.{}.", c.num_layers);
        let has_mtp = !skip_mtp
            && mc.mtp_layers > 0
            && g.tensors().iter().any(|t| t.name.starts_with(&mtp_prefix));
        let dims = crate::kvcache::KvDims {
            layers: nc.attention_block_count(),
            heads: c.num_heads,
            kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            dt: Dtype::BF16,
            device: g.device(),
            attn: crate::AttnImpl::Flash,
        };
        let ctx = mc
            .context_length
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(2048)
            .clamp(1, 2048);
        let kv_cfg = crate::kvcache::KvCacheConfig::default();
        let mut est = crate::kvcache::estimate(&dims, 1, ctx, &kv_cfg, crate::kvcache::KvUse::PromptThenDecode);
        crate::nemochonk::forward::adjust_kv_estimate_cfg(
            &mut est, nc, has_mtp, c, Dtype::BF16, 1, ctx, &kv_cfg, crate::kvcache::KvUse::PromptThenDecode,
        );
        let spec_b = crate::nemochonk::forward::spec_steps_bytes(nc, has_mtp, Dtype::BF16) as u64;
        (est, spec_b)
    })
    }

    /// Load the decoder as a [`LlamaModel`] on the file's device. Tensors are mapped from
    /// GGUF reference names (`token_embd`, `blk.N.attn_q`, ...) to the Hugging Face names
    /// [`LlamaModel::from_weights`] expects; unknown tensors are refused. Architectures:
    /// [`Arch`] (dense `llama`/`qwen2`/`qwen3`, MoE `qwen3moe`/`qwen2moe`/`llama4`, Qwen3.5
    /// hybrid `qwen35`/`qwen35moe`, and Qwen4 `qwen4exp`). Activations take the embedding's dtype; any F32/F16/BF16 tensor of
    /// another dtype (e.g. the GGUF reference's F32 norms in an F16 file) is converted to it (exact when
    /// widening, rounded to nearest even when narrowing), except in `qwen35` files, whose 1-D
    /// tensors (the norms stored as w + 1, A, dt_bias) and `ssm_conv1d` keep their stored dtype
    /// (the safetensors path computes them in f32). Tensors of the block-quantised types in
    /// [`SUPPORTED_QUANT`] become GGUF block-quantised layers (a quantised embedding makes
    /// activations f32). `llama` Q/K rows are un-permuted (exact, also for quantised rows).
    /// Other quantised types (Q8_1, Q8_K, integer types) and
    /// RoPE scaling other than the identity and Hadamard-folded weights (`prism.hadamard.*`) are `Error::Unsupported`.
    pub fn load_model(&self) -> Result<LlamaModel> {
        self.load_model_with(GgufLoadOptions::default())
    }

    pub(crate) fn reject_hadamard_folded_weights(&self) -> Result<()> {
        if self.get("prism.hadamard.version").is_some() {
            return Err(Error::Unsupported("GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented".into()));
        }
        Ok(())
    }

    /// Load the decoder with explicit [`GgufLoadOptions`] (e.g. `f32_residual: true`).
    pub fn load_model_with(&self, opts: GgufLoadOptions) -> Result<LlamaModel> {
        self.load_model_with_offload(opts, &OffloadOptions::default())
    }

    /// Load the decoder honoring both [`GgufLoadOptions`] and [`OffloadOptions`] (`--offload`,
    /// `--ple`/`--shard`/`--engram`, `--mem-budget-mib`, `--moe-cache-mib`).
    pub fn load_model_with_offload(&self, opts: GgufLoadOptions, offload: &OffloadOptions) -> Result<LlamaModel> {
        self.load_model_with_offload_and_kv_reserve(opts, offload, None, None)
    }

    /// Like [`Self::load_model_with_offload`], overriding the planner's KV + scratch reservation
    /// and optional effective memory cap (e.g. standalone/router Llama 4 `--paged-kv` admission).
    #[doc(hidden)]
    pub fn load_model_with_offload_and_kv_reserve(
        &self,
        opts: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        budget_override_bytes: Option<u64>,
    ) -> Result<LlamaModel> {
        self.load_model_with_placement(opts, offload, kv_reserve_bytes, budget_override_bytes, None)
    }

    pub(super) fn load_model_with_placement(
        &self,
        opts: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        budget_override_bytes: Option<u64>,
        planned: Option<&crate::moe_store::gguf_load::PlannedMoeOffload>,
    ) -> Result<LlamaModel> {
        if self.mtp_skipped && !opts.skip_mtp {
            return Err(Error::InvalidArgument(
                "gguf: cannot load MTP weights from a Gguf opened with skip_mtp=true (reopen without skip_mtp)".into(),
            ));
        }
        // Hadamard-folded weights (PrismML files: `prism.hadamard.*`) read a rotated input; ignoring the rotation would
        // load a different, broken model
        self.reject_hadamard_folded_weights()?;
        let mc = self.model_config()?;
        let host_embed = self.host_embedding(offload.offload_embed, mc.config.vocab_size, mc.config.hidden_size)?;
        if mc.arch == Arch::DeepSeek41 {
            return self.load_deepseek41_model(&mc, opts, offload, host_embed);
        }
        let ple_overrides = crate::ple_store::resolve_external_overrides(offload, Some(self))?;
        if !offload.engram_shards().is_empty() {
            return Err(Error::InvalidArgument(
                "offload: --engram requires an Engram model; this model has no Engram layers".into(),
            ));
        }
        let has_moe = mc.has_moe_layers();
        let has_ple_or_engram = mc.qwen4.as_ref().is_some_and(|q| q.ple.is_some());
        if !has_ple_or_engram && !ple_overrides.is_empty() {
            return Err(Error::InvalidArgument(
                "offload: --ple requires a PLE model; this model has no PLE layers".into(),
            ));
        }
        if offload.moe_cache_mib > 0 && !has_moe {
            return Err(Error::InvalidArgument("offload: --moe-cache-mib requires MoE layers".into()));
        }
        if offload.mode == OffloadMode::Moe && !has_moe {
            return Err(Error::InvalidArgument("offload: --offload moe requires a MoE model; this model has no MoE layers".into()));
        }
        if offload.mode == OffloadMode::Engram && !has_ple_or_engram {
            return Err(Error::InvalidArgument("offload: --offload engram requires a PLE or Engram table; this model has none".into()));
        }
        let ple_table_bytes: u64 = if !ple_overrides.is_empty() {
            ple_overrides.values().fold(0u64, |a, d| a.saturating_add(d.table_bytes()))
        } else {
            inline_ple_table_bytes(self.tensors().iter())
        };
        check_ple_placement(self.device, offload, has_ple_or_engram, ple_table_bytes)?;
        if planned.is_some_and(|p| p.ple_table_bytes != ple_table_bytes) {
            return Err(Error::Format("offload: PLE table sizes changed after placement".into()));
        }
        if !crate::filemap::map_weight_files() && offload.mode.requires_streaming() {
            return Err(Error::InvalidArgument(format!("--no-mmap cannot be combined with --offload {}", offload.mode.as_str())));
        }
        if self.device == Device::Cpu && offload.mode.requires_streaming() {
            return Err(Error::InvalidArgument(format!("--cpu cannot be combined with --offload {}", offload.mode.as_str())));
        }
        let resolved = crate::moe_store::gguf_load::plan_and_build_gguf_offload(
            self,
            &mc,
            opts.f32_residual,
            opts.skip_mtp,
            offload,
            ple_table_bytes,
            has_ple_or_engram,
            kv_reserve_bytes,
            budget_override_bytes,
            planned,
        )?;
        let planned_rung = resolved.report.rung;
        let free_ram_bytes = resolved.free_ram_bytes;
        let moe_store = resolved.moe_store;
        if planned_rung != OffloadRung::AllResident {
            if !crate::filemap::map_weight_files() {
                return Err(Error::InvalidArgument(format!(
                    "offload: --no-mmap forbids reading the shard during inference, but --offload auto planned {planned_rung}; pass --offload none"
                )));
            }
            if crate::filemap::prefetch_weight_files() {
                eprintln!("offload: --prefetch applies to resident mapped weights only (streamed tables use the bounded hot-row cache)");
            }
        }
        resolved.report.emit_if_rx_stats();
        let llama_divisors = super::names::llama_rope_divisors(self, &mc)?;
        // Llama 4, Gemma 4 and a plain llama file's divisors load their rope_freqs themselves
        let rs_check = if llama_divisors.is_some() || matches!(mc.arch, Arch::Llama4 | Arch::Gemma4) {
            RopeScaling { freq_factors: false, ..mc.rope_scaling.clone() }
        } else if matches!(mc.arch, Arch::Llama | Arch::DeepSeek2 | Arch::Glm5Next | Arch::GptOss | Arch::Qwen3)
            && mc.rope_scaling.kind.as_deref() == Some("yarn")
        {
            // Keep `scale_linear` and `freq_factors` intact so unsupported combined scaling is still rejected.
            RopeScaling {
                scale_linear: mc.rope_scaling.scale_linear,
                freq_factors: mc.rope_scaling.freq_factors,
                ..RopeScaling::default()
            }
        } else {
            mc.rope_scaling.clone()
        };
        if !rs_check.is_identity() {
            return Err(Error::Unsupported(format!("GGUF RoPE scaling {:?}", mc.rope_scaling)));
        }
        let max_pos = mc.context_length.and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0);
        let pooling_type = mc.pooling_type;
        let mut model = if mc.arch.is_inkling2() {
            self.load_inkling2_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::Gemma4 {
            self.load_gemma4_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::DeepSeek2 {
            self.load_deepseek2_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::Glm5Next {
            self.load_glm5_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::KimiLinear {
            self.load_kimi_linear_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::GptOss {
            self.load_gpt_oss_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch.is_nemotron_h() {
            self.load_nemotron_h_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch == Arch::NemoChonk {
            self.load_nemochonk_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else if mc.arch.is_lfm2() {
            self.load_lfm2_model(&mc, opts, moe_store.as_ref(), host_embed)?
        } else {
            self.load_standard_model(mc, opts, moe_store.as_ref(), ple_overrides, resolved.engram_cache_bytes, free_ram_bytes, llama_divisors, host_embed)?
        };
        model.sampling_arch = self
            .get("general.architecture")
            .and_then(super::Value::as_str)
            .and_then(super::SamplingArch::from_arch_tag);
        model.sac_family = self
            .get("general.architecture")
            .and_then(super::Value::as_str)
            .map(crate::nn::SacDecoderFamily::from_tag);
        model.max_position_embeddings = max_pos;
        model.pooling_type = pooling_type;
        if model.qwen4.is_some()
            && self.tensors().iter().all(|t| t.ty.dtype().is_some_and(Dtype::is_float))
            && model.is_dense_float()
        {
            model.set_qwen4_gguf_identity(self, &self.shard_files)?;
        }
        if let Some(store) = &moe_store {
            crate::moe_store::attach_model_lookahead(store, &model);
        }
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_standard_model(
        &self,
        mut mc: ModelConfig,
        opts: GgufLoadOptions,
        moe_store: Option<&std::sync::Arc<crate::moe_store::MoeOffloadStore>>,
        ple_overrides: std::collections::BTreeMap<u16, crate::ple_store::PleTensorDescriptor>,
        engram_cache_bytes: u64,
        free_ram_bytes: u64,
        llama_divisors: Option<Vec<f32>>,
        host_embed: Option<crate::gguf::HostEmbedTable>,
    ) -> Result<LlamaModel> {
        let has_divisors = llama_divisors.is_some();
        if let Some(divisors) = llama_divisors {
            mc.config.rope_scaling = crate::rope::Scaling::FreqDivisors { divisors };
        }
        let c = &mc.config;
        let embd = self.need("token_embd.weight")?;
        // activations: the embedding's dtype; f32 if the embedding is quantised (the GGUF reference's
        // activation dtype) or if --f32-residual is requested
        let act = if opts.f32_residual { Dtype::F32 } else { embd.ty.dtype().unwrap_or(Dtype::F32) };
        let lin = c.hybrid.as_ref().map(|h| h.linear.clone());
        let lin = lin.as_ref();
        let mut arrays = HashMap::new();
        let mut quantised = HashMap::new();
        let mut offloaded_exps: HashMap<String, crate::moe_store::OffloadedExpert> = HashMap::new();
        let mut pending_small_q: Vec<PendingQuant<'_>> = Vec::new();
        // layers whose block-quantised ssm_out keeps the tiled column order (per layer: a file
        // may mix quantised and float ssm_out tensors, and a float one is un-tiled)
        let mut out_tiled = std::collections::HashSet::new();
        for t in self.tensors() {
            if (host_embed.is_some() && t.name == super::keys::EMBED_NAME)
                || (opts.skip_mtp && super::is_mtp_tensor(&t.name, c.num_layers, c.num_layers.saturating_add(mc.mtp_layers)))
            {
                continue;
            }
            if self.is_nvfp4_scale_of(&t.name) {
                continue; // folded into the NVFP4 weight's planes (`tensor_scale`)
            }
            let (layer, part) = layer_part(&t.name);
            if mc.arch == Arch::MiniCpm5Moe && matches!(part, "attn_q" | "attn_gate") && t.name.ends_with(".weight") {
                continue; // joined into `q_proj` by `load_minicpm5_qgate`
            }
            if layer.is_some_and(|i| i >= c.num_layers) && mc.mtp_layers > 0 {
                continue; // multi-token-prediction blocks after the decoder (not run)
            }
            if mc.arch == Arch::Qwen4Exp && super::qwen4::is_qwen4_tensor(&t.name, c.num_layers) {
                continue; // loaded and validated in `load_qwen4_extra`
            }
            if mc.arch == Arch::MuseGlimmer && super::muse::is_muse_tensor(&t.name, c.num_layers) {
                continue; // loaded and validated in `load_muse_extra`
            }
            if mc.arch == Arch::Llama && c.moe.is_some() && super::moe::parse_split_expert(&t.name, c.num_layers).is_some() {
                continue; // stacked into 3-D switch_mlp experts by `load_split_moe_experts`
            }
            if has_divisors && t.name == "rope_freqs.weight" {
                continue; // in `config.rope_scaling` (`Scaling::FreqDivisors`)
            }
            if mc.arch == Arch::Llama4
                && (t.name == "rope_freqs.weight"
                    || layer.is_some_and(|i| i < c.num_layers && t.name == format!("blk.{i}.rope_freqs.weight")))
            {
                continue; // validated and loaded into `Llama4Extra::rope_freqs`
            }
            // the newer converter stacks some Qwen3.5 projections: split them back (whole rows)
            let rows = t.shape().first().copied().unwrap_or(0);
            let pieces: Vec<(&str, usize, usize)> = match lin.and_then(|l| super::hybrid::stacked_parts(part, l)) {
                Some([(a, na), (b, nb)]) if na + nb == rows => vec![(a, 0, na), (b, na, rows)],
                Some(_) => return Err(Error::Format(format!("GGUF tensor {:?} of shape {:?} does not stack the expected projections", t.name, t.shape()))),
                None => vec![(part, 0, rows)],
            };
            let whole = pieces.len() == 1;
            for (part, lo, hi) in pieces {
                let name = if whole { t.name.clone() } else { format!("blk.{}.{part}.weight", layer.unwrap_or(0)) };
                let hf = hf_name_for(mc.arch, &name, c.num_layers).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {name:?} has no counterpart in LlamaModel")))?;
                if whole
                    && let Some(h) = moe_store.as_ref().and_then(|s| crate::moe_store::handle_for_gguf_tensor(s, &name))
                {
                    offloaded_exps.insert(hf, h);
                    continue;
                }
                // Qwen3.5 value heads stored tiled (Hk < Hv): (first row, head size)
                let tiled = lin.and_then(|l| super::hybrid::tiled_rows(part, l).map(|r| (l, r)));
                if t.ty.dtype().is_none() {
                    let format = crate::GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                        Error::Unsupported(format!("GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.name, t.ty.name()))
                    })?;
                    let mut shape = t.shape();
                    if shape.len() != 2 && !(shape.len() == 3 && part.ends_with("_exps")) {
                        return Err(Error::Unsupported(format!("GGUF quantised tensor {:?} of shape {shape:?}", t.name)));
                    }
                    let rb = t.nbytes / rows.max(1); // bytes per leading-axis row
                    let range = (t.name.as_str(), t.offset + lo * rb, t.offset + hi * rb);
                    let raw_slice = self.tensor_slice(range.0, range.1, range.2)?;
                    let mut owned_raw: Option<Vec<u8>> = None;
                    shape[0] = hi - lo;
                    if matches!(mc.arch, Arch::Llama | Arch::Nanbeige) {
                        if t.name.ends_with("attn_q.weight") {
                            owned_raw = Some(unpermute_raw_rows(raw_slice, t.row_bytes(), c.num_heads, c.head_dim)?);
                        } else if t.name.ends_with("attn_k.weight") {
                            owned_raw = Some(unpermute_raw_rows(raw_slice, t.row_bytes(), c.num_kv_heads, c.head_dim)?);
                        }
                    }
                    match tiled {
                        // a quantised out_proj's columns cannot move: its input heads are tiled instead
                        Some(_) if part == "ssm_out" => {
                            out_tiled.insert(layer.unwrap_or(usize::MAX));
                        }
                        Some((l, (start, hd))) => {
                            let src = owned_raw.as_deref().unwrap_or(raw_slice);
                            owned_raw = Some(super::hybrid::untile_raw_rows(src, t.row_bytes(), start, hd, l)?);
                        }
                        None => {}
                    }
                    let raw = owned_raw.as_deref().unwrap_or(raw_slice);
                    let scales = if format == crate::GgufFormat::NVFP4 { Some(self.tensor_scale(&t.name, shape[..shape.len() - 1].iter().product(), shape[0])?) } else { None };
                    // a scale vector follows the file's rows: it cannot follow rows that were un-permuted, un-tiled or sliced
                    // out of a stacked tensor (a scalar is the same everywhere)
                    if scales.as_ref().is_some_and(|s| s.len() > 1) && (owned_raw.is_some() || !whole || tiled.is_some()) {
                        return Err(Error::Unsupported(format!("GGUF tensor {:?}: a per-row NVFP4 scale on a tensor whose rows are reordered or split", t.name)));
                    }
                    // the file's own words (Q4_K): used in place from the mapping, no repack, unless rows were permuted
                    if owned_raw.is_none()
                        && let Some(w) = self.mapped_weight(range.0, range.1, range.2, format, &shape)?
                    {
                        quantised.insert(hf, w);
                        continue;
                    }
                    if raw.len() < (8 << 20) {
                        pending_small_q.push(PendingQuant { hf, fmt: format, shape, raw_slice, owned_raw, scales, release: self.release_target(range.0, range.1, range.2)? });
                    } else {
                        let w = match &scales {
                            Some(s) => crate::GgufWeight::from_blocks_scaled(raw, format, &shape, self.device, s)?,
                            None => crate::GgufWeight::from_blocks(raw, format, &shape, self.device)?,
                        };
                        quantised.insert(hf, w);
                        self.release_tensor_bytes(range.0, range.1, range.2)?;
                    }
                    continue;
                }
                let a = self.array(&t.name)?;
                let mut a = if whole { a } else { a.try_slice(0, lo, hi)? };
                if part == "ffn_gate_inp_shexp" && a.ndim() == 1 {
                    a = a.try_reshape(&[1, a.size()])?; // the GGUF reference's {n_embd}: a [1, D] Linear
                }
                if opts.f32_residual {
                    if a.ndim() <= 1 || part == "ssm_conv1d" {
                        a = a.try_astype(Dtype::F32)?;
                    }
                } else {
                    // Qwen3.5 / Qwen3.5-MoE: 1-D tensors (the norms, stored as w + 1 in f32; A; dt_bias)
                    // and the conv keep their stored dtype, as the safetensors path computes them in f32
                    let keep = ((mc.arch.is_hybrid() || mc.arch == Arch::MuseGlimmer) && (a.ndim() <= 1 || part == "ssm_conv1d"))
                        || (mc.arch == Arch::MiniCpm5Moe && part == "exp_probs_b"); // the routing bias stays f32
                    if !keep {
                        a = a.try_astype(act)?;
                    }
                }
                if matches!(mc.arch, Arch::Llama | Arch::Nanbeige) {
                    if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_q.bias") {
                        a = unpermute_rows(&a, c.num_heads, c.head_dim)?;
                    } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_k.bias") {
                        a = unpermute_rows(&a, c.num_kv_heads, c.head_dim)?;
                    }
                }
                if let Some((l, (start, hd))) = tiled {
                    a = super::hybrid::untile(&a, usize::from(part == "ssm_out"), start, hd, l)?;
                }
                arrays.insert(hf, a);
            }
        }
        for (hf, w) in repack_parallel(pending_small_q, self.device)? {
            quantised.insert(hf, w);
        }
        let minicpm_gates = (mc.arch == Arch::MiniCpm5Moe)
            .then(|| self.load_minicpm5_qgate(c, act, &mut arrays, &mut quantised))
            .transpose()?;
        if mc.arch == Arch::Llama && c.moe.is_some() {
            self.load_split_moe_experts(&mc, act, opts.f32_residual, &mut arrays, &mut quantised)?;
        }
        // When quantised weights have been repacked into their own buffers, detach the small
        // float tensors (norms, routers, biases) from the multi-GB raw GGUF file mapping so
        // dropping `Gguf` unmaps the raw file buffers.
        if (!quantised.is_empty() || mc.qwen4.is_some()) && !arrays.is_empty() {
            // when some weights stay in place the file stays mapped anyway: copy only the small tensors, so a large
            // F16 / F32 embedding or output matrix is not duplicated next to its own file pages
            let in_place = (mc.qwen4.is_some() && quantised.is_empty()) || quantised.values().any(|w| w.distinct_planes().first().and_then(|a| a.storage()).is_some_and(|s| s.is_mapped_file()));
            for a in arrays.values_mut() {
                if !in_place || a.size() * a.dtype().size() < (8 << 20) {
                    *a = a.try_copy()?;
                }
            }
            let refs: Vec<&Array> = arrays.values().collect();
            crate::eval(&refs)?;
        }
        let q4_extra = match &mc.qwen4 {
            Some(q4) => {
                let mtp_layers = if opts.skip_mtp { 0 } else { mc.mtp_layers };
                let extra = self.load_qwen4_extra(
                    c,
                    q4,
                    mtp_layers,
                    act,
                    opts.f32_residual,
                    &ple_overrides,
                    engram_cache_bytes,
                    free_ram_bytes,
                )?;
                let unit = Array::scalar(1.0, self.device)?.try_broadcast_to(&[c.hidden_size])?.try_contiguous()?;
                crate::eval(&[&unit])?;
                arrays.insert("model.norm.weight".into(), unit.clone());
                for i in 0..c.num_layers {
                    arrays.insert(format!("model.layers.{i}.input_layernorm.weight"), unit.clone());
                    arrays.insert(format!("model.layers.{i}.post_attention_layernorm.weight"), unit.clone());
                }
                Some(Box::new(extra))
            }
            None => None,
        };
        let l4_extra = match &mc.llama4 {
            Some(l4) => {
                let read_rf = |name: &str| -> Result<Option<Vec<f32>>> {
                    let Some(rt) = self.info(name) else { return Ok(None) };
                    if rt.ty != super::GgmlType::F32 || rt.shape() != [c.head_dim / 2] {
                        return Err(Error::Format(format!("{name} must be F32 [{}], got {:?} {}", c.head_dim / 2, rt.shape(), rt.ty.name())));
                    }
                    Ok(Some(self.array(name)?.to_vec()?))
                };
                let mut rope_freqs = read_rf("rope_freqs.weight")?;
                for i in 0..c.num_layers {
                    if let Some(v) = read_rf(&format!("blk.{i}.rope_freqs.weight"))? {
                        match &rope_freqs {
                            None => rope_freqs = Some(v),
                            Some(prev) if prev.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits()) => {}
                            Some(_) => {
                                return Err(Error::Unsupported(format!(
                                    "blk.{i}.rope_freqs.weight differs from earlier RoPE frequency factors"
                                )));
                            }
                        }
                    }
                }
                Some(Box::new(crate::llama4::Llama4Extra { config: l4.clone(), rope_freqs }))
            }
            None => None,
        };
        let muse_extra = match &mc.muse {
            Some(mu) => Some(Box::new(self.load_muse_extra(c, mu, act, opts.f32_residual, !quantised.is_empty())?)),
            None => None,
        };
        let mut m = LlamaModel::from_weights_owned(
            mc.config,
            Weights::from_parts_with_offload(arrays, quantised, offloaded_exps)
                .with_host_embed("model.embed_tokens.weight".into(), host_embed),
            self.device,
        )?;
        if let Some(gates) = minicpm_gates {
            for (b, has_gate) in m.layers.iter_mut().zip(gates) {
                if let Some(a) = b.attn_mut() {
                    a.output_gate = has_gate;
                }
            }
        }
        if let Some(nb) = mc.nanbeige {
            m.config.num_layers = nb.logical_layers();
            m.nanbeige = Some(nb);
        }
        m.qwen4 = q4_extra;
        m.llama4 = l4_extra;
        m.muse = muse_extra;
        // Fuse Muse-Glimmer `attn_gate` into each layer's `a.qkv` (`[Q, K, V, AttnGate]`) so
        // pre-attention normed `h` is read once and Q/K/AttnGate share a single GEMM/GEMV.
        if let Some(mu) = m.muse.as_mut() {
            for (blk, ml) in m.layers.iter_mut().zip(&mut mu.layers) {
                if let (crate::nn::Mixer::Attention(a), Some(ag)) = (&mut blk.mixer, ml.attn_gate.take()) {
                    let prev = std::mem::replace(&mut a.qkv, crate::nn::Projections::Separate(Vec::new()));
                    a.qkv = prev.append(ag)?;
                }
            }
        }
        if let Some(l) = lin {
            for (i, b) in m.layers.iter_mut().enumerate() {
                if let crate::nn::Mixer::Linear(g) = &mut b.mixer
                    && out_tiled.contains(&i)
                {
                    g.out_tiled = Some(l.num_k_heads);
                }
            }
        }
        if opts.f32_residual {
            m.f32_residual = true;
            m.embed.set_f32_out();
        }
        Ok(m)
    }
}
