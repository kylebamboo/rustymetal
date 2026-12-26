use super::{
    Attention, Block, Config, Embedding, FeedForward, KvCache, LayerKind, Linear, Mixer, RmsNorm,
    Weights,
};
use crate::json;
use crate::linear::Call;
use crate::steer;
use crate::{Array, AttnMask, Device, Error, Result};
use std::path::Path;

/// Llama-family decoder: Llama, Qwen2 (q/k/v biases), Qwen3 (q/k norms); tied or separate
/// output projection.
pub struct LlamaModel {
    pub config: Config,
    pub embed: Embedding,
    pub layers: Vec<Block>,
    pub norm: RmsNorm,
    /// `None`: tied to the embedding.
    pub lm_head: Option<Linear>,
    pub device: Device,
    /// A LoRA adapter applied by every forward (`None`: the base model).
    pub adapter: Option<crate::lora::LoraAdapter>,
    /// Attention implementation: `Exact` (default) or the opt-in `Flash` (a different
    /// numerical definition; docs/FP_CONTRACT.md, "Flash attention (opt-in)").
    pub attn_impl: crate::AttnImpl,
    /// Dense matmul implementation: `Exact` (default) or opt-in `SplitK`
    /// (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub matmul_impl: crate::MatmulImpl,
    /// Execution precision tier: `Exact` (T2, default for library/training/tests) or `Fast`
    /// (T1 hardware `simdgroup_matrix`, default for production inference CLIs).
    pub exec_mode: crate::ExecMode,
    /// `true` while `LoraAdapter::install_into` swaps `modules_to_save` weights into the model and
    /// has not yet recorded the adapter; a panic in that window leaves it set, meaning the weights
    /// may be half-swapped with nothing recording which (the C ABI then refuses to recover).
    pub install_in_progress: bool,
    pub steer: Option<steer::ResidualSteer>,
    /// Loaded decoder tensor prefix (e.g. `"model."` or `"model.language_model."`).
    pub(crate) decoder_prefix: String,
    /// Loaded untied `lm_head` tensor prefix (e.g. `"lm_head"` or `"language_model.lm_head"`).
    pub(crate) lm_head_prefix: String,
    /// Qwen4 (`qwen4exp`) 4-stream hyper-connections, QSA indexer, and N-gram PLE modules.
    pub qwen4: Option<Box<crate::qwen4::Qwen4Extra>>,
    /// Llama 4 (`llama4` Scout / Maverick) iRoPE schedule and optional `rope_freqs`.
    pub llama4: Option<Box<crate::llama4::Llama4Extra>>,
    /// Inkling 2 (`inkling2` / `inkling2_loop`) looped relative-attention + shortconv decoder.
    pub inkling2: Option<Box<crate::inkling2::Inkling2Extra>>,
    /// Muse-Glimmer (`muse-glimmer`) 4-norm sandwich, 3:1 SWA + RoPE/NoPE, and `attn_gate` decoder.
    pub muse: Option<Box<crate::muse::MuseExtra>>,
    /// Gemma 4 (`gemma4`) heterogeneous 5:1 SWA / global `k_eq_v` GeGLU (dense or parallel MoE) decoder.
    pub gemma4: Option<Box<crate::gemma4::Gemma4Extra>>,
    /// DeepSeek-V2 / V3 / R1 & Kimi K2 native MLA decoder.
    pub deepseek2: Option<Box<crate::deepseek2::DeepSeek2Extra>>,
    pub(crate) deepseek41: Option<Box<crate::deepseek41::DeepSeek41>>,
    /// GLM-5.3 / `Glm5Next` (`glm5next` / `glm5-next`) hybrid 3:1 KDA + DSA + 4-stream mHC decoder.
    pub glm5: Option<Box<crate::glm5::Glm5Extra>>,
    /// gpt-oss (`gpt-oss`) sink attention, alternating SWA / full layers and biased SwiGLU-OAI MoE.
    pub gpt_oss: Option<Box<crate::gpt_oss::GptOssExtra>>,
    /// Nemotron-H (`nemotron_h` / `nemotron_h_moe`) Mamba2 + attention + MoE blocks (`layers` is empty).
    pub nemotron_h: Option<Box<crate::nemotron_h::NemotronHExtra>>,
    /// NemoChonk (`nemochonk`) GDP-3 + Sparse-MQA/DSA + 3-stream wide residual blocks (`layers` is empty).
    pub nemochonk: Option<Box<crate::nemochonk::NemoChonkExtra>>,
    /// Nanbeige (`nanbeige`) looped stack: `layers` holds the physical blocks, run `loops` times.
    pub nanbeige: Option<crate::nanbeige::NanbeigeLoop>,
    /// Opt-in `--f32-residual` GGUF inference mode (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
    pub(crate) f32_residual: bool,
    /// Per-`N`-layer activation checkpointing interval for training forwards (`0` = disabled;
    /// `1`/`N` = recompute every `N` decoder layers in backward, 0-ULP vs `0`,
    /// `docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
    pub checkpoint_every: usize,
    /// Images this model can take as media token ids (`crate::vision::media`; set with a
    /// vision projector, `--mmproj`).
    pub media: Option<std::sync::Arc<crate::vision::media::MediaStore>>,
    /// Structural architecture tag captured at load from GGUF `general.architecture` or HF
    /// `model_type` / `text_config.model_type` (never inferred from alias substrings).
    pub sampling_arch: Option<crate::gguf::SamplingArch>,
    /// Source model directory when loaded from a Hugging Face safetensors directory (`None` for GGUF
    /// and in-memory models; used by `serve` to probe `generation_config.json`).
    pub(crate) source_dir: Option<std::path::PathBuf>,
    /// Training context limit (`max_position_embeddings` or GGUF `{arch}.context_length`), if known.
    pub max_position_embeddings: Option<usize>,
    /// Optional GGUF `{arch}.pooling_type` (`0` = None, `1` = Mean, `2` = Cls, `3` = Last).
    pub pooling_type: Option<u32>,
    /// Deterministic header-only identity for safetensors base checkpoints (`None` for GGUF,
    /// non-Inkling-2 quantized checkpoints, and synthetic in-memory models).
    pub(crate) w0_identity: Option<crate::wsp::W0Identity>,
    /// `true` once any in-place WSP weight edit or `--wsp-patch` has mutated this model.
    pub(crate) wsp_mutated: bool,
    /// Canonical SHA-256 digest of applied WSP `ops[]` (folded into `serve` KV-cache fingerprints).
    pub(crate) wsp_patch_digest: Option<[u8; 32]>,
    /// Monotonic counter incremented on every WSP weight write, rollback write, or rollback failure.
    pub(crate) wsp_edit_epoch: u64,
}

/// The weights [`LlamaModel::from_weights`] builds from: borrowed (kept whole) or owned
/// (each layer's tensors released once the layer is built).
enum WeightSrc<'a> {
    Borrowed(&'a Weights),
    Owned(Box<Weights>),
}

impl WeightSrc<'_> {
    fn get(&self) -> &Weights {
        match self {
            WeightSrc::Borrowed(w) => w,
            WeightSrc::Owned(w) => w,
        }
    }

    fn release_prefix(&mut self, prefix: &str) {
        if let WeightSrc::Owned(w) = self {
            w.release_prefix(prefix);
        }
    }
}

impl LlamaModel {
    /// Deterministic header-only identity for safetensors base checkpoints (`None` for GGUF,
    /// non-Inkling-2 quantized checkpoints, and synthetic in-memory models).
    pub fn w0_identity(&self) -> Option<&crate::wsp::W0Identity> {
        self.w0_identity.as_ref()
    }

    /// Returns `true` if any in-place WSP edit or `--wsp-patch` has mutated this model.
    pub fn wsp_mutated(&self) -> bool {
        self.wsp_mutated
    }

    /// Canonical SHA-256 digest of applied WSP `ops[]`, if any.
    pub fn wsp_patch_digest(&self) -> Option<[u8; 32]> {
        self.wsp_patch_digest
    }

    /// Monotonic counter incremented on every WSP weight write, rollback write, or rollback failure.
    pub fn wsp_edit_epoch(&self) -> u64 {
        self.wsp_edit_epoch
    }

    /// Effective matmul schedule: `MatmulImpl::Fast` when `self.exec_mode == ExecMode::Fast`,
    /// otherwise `self.matmul_impl`.
    pub fn effective_matmul(&self) -> crate::MatmulImpl {
        if self.exec_mode == crate::ExecMode::Fast {
            crate::MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }

    /// Load `config.json` and the safetensors weights of `dir`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<LlamaModel> {
        Self::load_from_dir(dir.as_ref(), None, device)
    }

    /// Load `config.json` from `dir` using an already-opened [`Weights`] handle (allows callers
    /// to inspect [`Weights::released_bytes`] before dropping `w`).
    pub fn load_with_weights(dir: impl AsRef<Path>, w: &Weights, device: Device) -> Result<LlamaModel> {
        Self::load_from_dir(dir.as_ref(), Some(w), device)
    }

    fn load_from_dir(dir: &Path, borrowed: Option<&Weights>, device: Device) -> Result<LlamaModel> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let root = json::parse_bytes(&text)?;
        let text_mt = root.get("text_config").and_then(|t| t.get("model_type")).and_then(json::Json::as_str);
        let model_type = root.get("model_type").and_then(json::Json::as_str);
        let sampling_arch = crate::gguf::SamplingArch::from_hf_config(&root);
        let max_pos = root
            .get("text_config")
            .and_then(|t| t.get("max_position_embeddings"))
            .or_else(|| root.get("max_position_embeddings"))
            .and_then(json::Json::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0);
        let is_mt = |pat: &[&str]| {
            model_type.is_some_and(|m| pat.contains(&m)) || text_mt.is_some_and(|m| pat.contains(&m))
        };
        let mut m = if is_mt(&["gemma4", "gemma4_text"]) {
            match borrowed {
                Some(w) => crate::gemma4::safetensors::load(&root, w, device)?,
                None => crate::gemma4::safetensors::load(&root, &Weights::open_dir(dir, device)?, device)?,
            }
        } else if is_mt(&["inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"]) {
            match borrowed {
                Some(w) => crate::inkling2::safetensors::load(dir, &root, w, device)?,
                None => crate::inkling2::safetensors::load(dir, &root, &Weights::open_dir(dir, device)?, device)?,
            }
        } else {
            let config = Config::from_json(&root)?;
            match borrowed {
                Some(w) => LlamaModel::from_weights(config, w, device)?,
                None => LlamaModel::from_weights_owned(config, Weights::open_dir(dir, device)?, device)?,
            }
        };
        m.sampling_arch = sampling_arch;
        m.source_dir = Some(dir.to_path_buf());
        m.max_position_embeddings = max_pos;
        let is_ink_hf =
            crate::finetune::export::is_inkling2_hf_config(&root) && m.inkling2.is_some();
        if is_ink_hf
            || (!crate::finetune::export::is_quantized_or_mixed_hf_dir(dir)
                && m.config.quantization.is_none())
        {
            m.w0_identity = match borrowed {
                None => Some(crate::wsp::W0Identity::from_safetensors_dir(dir, &m)?),
                Some(_) => crate::wsp::W0Identity::from_safetensors_dir(dir, &m).ok(),
            };
        }
        Ok(m)
    }

    pub fn from_weights(config: Config, w: &Weights, device: Device) -> Result<LlamaModel> {
        Self::build(config, &mut WeightSrc::Borrowed(w), device)
    }

    /// [`LlamaModel::from_weights`] consuming `w`: each decoder layer's tensors are dropped from
    /// `w` as soon as that layer is built, so the stacked q/k/v and gate/up copies of one layer
    /// never coexist with every other layer's unstacked originals (the GGUF loader's peak
    /// memory). The model is the same, bit for bit.
    pub fn from_weights_owned(config: Config, w: Weights, device: Device) -> Result<LlamaModel> {
        Self::build(config, &mut WeightSrc::Owned(Box::new(w)), device)
    }

    fn build(mut config: Config, src: &mut WeightSrc<'_>, device: Device) -> Result<LlamaModel> {
        let w = src.get();
        // locate the decoder: "<prefix>embed_tokens.weight" (e.g. "model." or "language_model.model.")
        let embed_name = w
            .names()
            .filter(|n| n.ends_with("embed_tokens.weight"))
            .min_by_key(|n| n.len())
            .ok_or_else(|| Error::Format("no embed_tokens.weight tensor".into()))?
            .to_string();
        let p = embed_name.trim_end_matches("embed_tokens.weight").to_string();
        let g = config.quantization.as_ref();
        // mlx-lm's conversion (`sanitize`) stores conv weights as [C, K, 1] and has already
        // added 1 to the zero-centred norms: such a checkpoint's norms are applied as stored
        let mlx_layout = config.hybrid.as_ref().is_some_and(|h| {
            let first = h.layer_types.iter().position(|&k| k == LayerKind::Linear);
            first.is_some_and(|i| {
                let cw = w.get(&format!("{p}layers.{i}.linear_attn.conv1d.weight"));
                cw.is_ok_and(|a| a.ndim() == 3 && a.shape()[2] == 1 && h.linear.conv_kernel > 1)
            })
        });
        let zc = !mlx_layout && config.hybrid.as_ref().is_some_and(|h| h.zero_centred_norms);
        let norm = |w: &Weights, name: &str| -> Result<RmsNorm> {
            let raw = w.get(&format!("{name}.weight"))?;
            // zero-centred (Qwen3.5): 1 + w in f32, once
            let (weight, zc_raw) = if zc {
                let w1 = raw.try_astype(crate::Dtype::F32)?.try_binary(&Array::scalar(1.0, device)?, crate::BinaryOp::Add)?;
                crate::eval(&[&w1])?;
                (w1, Some(raw))
            } else {
                (raw, None)
            };
            Ok(RmsNorm { weight, eps: config.rms_norm_eps, zc_raw })
        };
        let lin = |w: &Weights, name: &str| Linear::load(w, name, g);
        let opt_norm = |w: &Weights, name: &str| if w.contains(&format!("{name}.weight")) { norm(w, name).map(Some) } else { Ok(None) };
        let mut layers = vec![];
        for i in 0..config.num_layers {
            let w = src.get();
            let l = format!("{p}layers.{i}");
            let kind = crate::linear::layer_kind(&config, i)?;
            let mixer = match kind {
                LayerKind::Linear => {
                    let hy = config.hybrid.as_ref().ok_or_else(|| Error::Internal("linear layer without a hybrid config".into()))?;
                    let mut gdn = crate::linear::GatedDeltaNet::load(w, &format!("{l}.linear_attn"), &hy.linear, config.rms_norm_eps, g)?;
                    gdn.sigmoid_gate = hy.sigmoid_gate;
                    Mixer::Linear(Box::new(gdn))
                }
                LayerKind::Full => {
                    let output_gate = config.hybrid.as_ref().is_some_and(|h| h.layer_output_gate(i));
                    Mixer::Attention(Attention {
                        qkv: super::mixtral_phi::load_attention_qkv(w, &l, &config, output_gate, g)?,
                        o: lin(w, &format!("{l}.self_attn.o_proj"))?,
                        q_norm: opt_norm(w, &format!("{l}.self_attn.q_norm"))?,
                        k_norm: opt_norm(w, &format!("{l}.self_attn.k_norm"))?,
                        output_gate,
                    })
                }
            };
            layers.push(Block {
                mixer,
                mlp: match &config.moe {
                    Some(mc) if mc.is_sparse(i) => FeedForward::Moe(Box::new(super::mixtral_phi::load_layer_moe(w, &l, &config, mc, g)?)),
                    _ => FeedForward::Dense(super::mixtral_phi::load_dense_mlp(w, &l, &config, g)?),
                },
                input_norm: norm(w, &format!("{l}.input_layernorm"))?,
                post_attn_norm: norm(w, &format!("{l}.post_attention_layernorm"))?,
            });
            src.release_prefix(&format!("{l}."));
        }
        let w = src.get();
        if let Some(mc) = &mut config.moe {
            let widths: Vec<Option<usize>> = layers
                .iter()
                .filter_map(|b| match &b.mlp {
                    FeedForward::Moe(m) => Some(m.shared.as_ref().map(|s| s.mlp.down.in_features())),
                    FeedForward::Dense(_) => None,
                })
                .collect();
            if let Some(&first) = widths.first() {
                if widths.iter().any(|&w| w != first) {
                    return Err(Error::Format("inconsistent MoE shared_expert presence or intermediate size across sparse layers".into()));
                }
                mc.shared_intermediate_size = first;
            }
        }
        // output projection: "<root>lm_head" next to "<root>model." (a whole dotted
        // component), else a top-level "lm_head"
        let root = if p == "model." { Some("") } else { p.strip_suffix(".model.").map(|r| &p[..r.len() + 1]) };
        let head = root.map(|r| format!("{r}lm_head")).into_iter().chain([String::from("lm_head")]).find(|h| w.contains(&format!("{h}.weight")));
        let (lm_head, lm_head_prefix) = match (config.tie_word_embeddings, head) {
            (Some(true), _) | (None, None) => (None, String::from("lm_head")),
            (_, Some(h)) => (Some(lin(w, &h)?), h),
            (Some(false), None) => return Err(Error::Format("tie_word_embeddings is false but there is no lm_head.weight".into())),
        };
        let embed = Embedding(lin(w, embed_name.trim_end_matches(".weight"))?, false);
        if embed.0.out_features() != config.vocab_size || embed.0.in_features() != config.hidden_size {
            return Err(Error::Format(format!(
                "embedding is [{}, {}], config has vocab_size {} and hidden_size {}",
                embed.0.out_features(),
                embed.0.in_features(),
                config.vocab_size,
                config.hidden_size
            )));
        }
        let final_norm = norm(w, &format!("{p}norm"))?;
        Ok(LlamaModel {
            config,
            embed,
            layers,
            norm: final_norm,
            lm_head,
            device,
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: p,
            lm_head_prefix,
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: None,
            gpt_oss: None,
            nemotron_h: None,
            nemochonk: None,
            deepseek41: None,
            nanbeige: None,
            media: None,
            sampling_arch: None,
            source_dir: None,
            max_position_embeddings: None,
            pooling_type: None,
            w0_identity: None,
            wsp_mutated: false,
            wsp_patch_digest: None,
            wsp_edit_epoch: 0,
            f32_residual: false,
            checkpoint_every: 0,
        })
    }

    /// Logits for `tokens` appended after the cached ones: [T, vocab], or [1, vocab] for
    /// the last position only. Builds a lazy graph and extends `cache` with it (the cache's
    /// arrays are evaluated together with the logits). An attached [`LlamaModel::adapter`]
    /// is applied (docs/FP_CONTRACT.md "LoRA").
    ///
    /// When the cache's mode bounds the tokens per call ([`KvCacheConfig::chunk`]), longer
    /// inputs run as consecutive chunks, each evaluated before the next (bounded activation
    /// memory); the rows equal one call's rows (docs/FP_CONTRACT.md "KV cache modes", chunked
    /// prefill). Such a chunked call is atomic: if any chunk fails, the cache is rolled back
    /// to its state before the call (docs/inference.md; `KvEstimate::checkpoint_bytes`).
    ///
    /// A call that runs as one chunk (decode steps, and every call when the mode has no
    /// chunk) is not atomic: it extends `cache` as it builds the lazy graph and the caller's
    /// evaluation computes the new rows. If that evaluation fails, the cache holds the call's
    /// pending rows: evaluate them again or discard the cache. (A hybrid's multi-token call
    /// evaluates here, with its linear states, and is atomic.)
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool) -> Result<Array> {
        if !cache.mtp_capture_enabled() {
            return self.forward_in(tokens, cache, last_only, Call::Own);
        }
        let previous = cache.take_mtp_hidden();
        let out = self.forward_in(tokens, cache, last_only, Call::Own);
        if out.is_err() {
            let _ = cache.take_mtp_hidden();
            if let Some(previous) = previous {
                cache.set_mtp_hidden(previous);
            }
        }
        out
    }

    fn forward_in(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, call: Call) -> Result<Array> {
        let t = tokens.len();
        if let Some(c) = cache.forward_chunk()
            && t > c
            && matches!(call, Call::Own)
        {
            let end = call.rope_len().unwrap_or((cache.len() + t) as u64);
            let mut ck = cache.checkpoint()?;
            let mut chunks = |cache: &mut KvCache| -> Result<Array> {
                let mut rows = vec![];
                let mut captures = vec![];
                let mut bounds = vec![0usize];
                while let Some(&s) = bounds.last().filter(|&&s| s < t) {
                    let e = (s + c).min(t);
                    bounds.push(if self.whole_images_per_forward() { crate::vision::media::whole_image_end(tokens, s, e) } else { e });
                }
                for (s, e) in bounds.iter().zip(&bounds[1..]).map(|(&s, &e)| (s, e)) {
                    let part = &tokens[s..e];
                    cache.begin_chunk(&mut ck, part.len())?;
                    let last = e >= t;
                    let logits = if last || !last_only {
                        Some(self.forward_in(part, cache, last_only, Call::Chunk { rope_end: end })?)
                    } else {
                        self.hidden_with_mtp_capture(part, cache, Some(end))?;
                        None
                    };
                    let mut roots = cache.arrays();
                    roots.extend(logits.iter());
                    if cache.mtp_capture_enabled() {
                        roots.extend(cache.qwen4_last_res_hc.iter());
                    }
                    crate::eval(&roots)?;
                    rows.extend(logits);
                    if cache.mtp_capture_enabled() && let Some(hidden) = cache.take_mtp_hidden() {
                        captures.push(hidden);
                    }
                }
                match captures.as_slice() {
                    [] => {}
                    [only] => cache.set_mtp_hidden(only.clone()),
                    [first, ..] => {
                        let axis = isize::from(first.ndim() >= 3);
                        let refs: Vec<&Array> = captures.iter().collect();
                        cache.set_mtp_hidden(Array::try_concatenate(&refs, axis)?);
                    }
                }
                let refs: Vec<&Array> = rows.iter().collect();
                if refs.len() == 1 { Ok(rows.swap_remove(0)) } else { Array::try_concatenate(&refs, 0) }
            };
            let out = chunks(cache);
            if out.is_err() {
                cache.rollback(ck);
            }
            return out;
        }
        let atomic = (self.deepseek41.is_some() || t > 1 && self.requires_atomic_multi_token_forward())
            && matches!(call, Call::Own);
        if atomic {
            return crate::linear::atomic_call(cache, Some(t), |cache| {
                let x = self.hidden_with_mtp_capture(tokens, cache, call.rope_len())?;
                self.logits_from_hidden(&if last_only { x.try_slice(0, t - 1, t)? } else { x })
            });
        }
        let undo = cache.graph_undo();
        let res = (|| {
            let x = self.hidden_with_mtp_capture(tokens, cache, call.rope_len())?;
            self.logits_from_hidden(&if last_only { x.try_slice(0, t - 1, t)? } else { x })
        })();
        if res.is_err() {
            cache.restore_graph_undo(undo);
        }
        res
    }

    fn hidden_with_mtp_capture(&self, tokens: &[u32], cache: &mut KvCache, rope_len: Option<u64>) -> Result<Array> {
        let x = self.hidden(tokens, 1, Some(cache), rope_len)?;
        if cache.mtp_capture_enabled() && cache.qwen4_last_res_hc.is_none() {
            cache.set_mtp_hidden(self.norm_hidden_for_logits(&x)?);
        }
        Ok(x)
    }

    /// Hidden states [T, hidden] (before the final norm) of `tokens` from position 0,
    /// without a KV cache: the training path. Always uses the default exact attention
    /// (differentiable), whatever [`LlamaModel::attn_impl`] is, over unrounded K/V. So it is
    /// bit-identical to a cached prefill's rows with `AttnImpl::Exact` and the activation dtype's
    /// store (f32 activations: `store_dtype: Some(F32)`, not the bf16 default), not with Flash.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Array> {
        self.hidden(tokens, 1, None, None)
    }

    /// Hidden states [B, T, hidden] of `batch` sequences of T tokens each (`tokens` row-major,
    /// [B·T]), all from position 0, without a KV cache: the batched training path. The causal
    /// mask is the single-sequence one, so with RIGHT padding (each row's real tokens first, then
    /// pad ids) every real row equals the single-sequence forward of that row's real tokens, bit
    /// for bit, except for an FTZ zero-sign corner (docs/FP_CONTRACT.md "LoRA", padded batch).
    pub fn hidden_states_batch(&self, tokens: &[u32], batch: usize) -> Result<Array> {
        self.hidden_states_batch_padded(tokens, batch, None)
    }

    /// Like [`LlamaModel::hidden_states_batch`], threading an optional `[B, T]` `pad_mask`
    /// (`1` = pad, `0` = real) into recurrent mixers such as NemoChonk `GDP-3` so padded slots
    /// freeze recurrent/conv state and emit `+0.0`.
    pub fn hidden_states_batch_padded(
        &self,
        tokens: &[u32],
        batch: usize,
        pad_mask: Option<&Array>,
    ) -> Result<Array> {
        if batch == 0 || !tokens.len().is_multiple_of(batch) {
            return Err(Error::InvalidArgument(format!("{} tokens do not form {batch} equal rows", tokens.len())));
        }
        let t = tokens.len() / batch;
        self.hidden_with_pad(tokens, batch, None, None, pad_mask)?
            .try_reshape(&[batch, t, self.config.hidden_size])
    }

    /// `b` rows of `tokens.len() / b` tokens (row-major); a cache only with `b == 1`. Returns
    fn hidden(&self, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, rope_len: Option<u64>) -> Result<Array> {
        self.hidden_with_pad(tokens, b, cache, rope_len, None)
    }

    fn hidden_with_pad(
        &self,
        tokens: &[u32],
        b: usize,
        mut cache: Option<&mut KvCache>,
        rope_len: Option<u64>,
        pad_mask: Option<&Array>,
    ) -> Result<Array> {
        let c = &self.config;
        if b == 0 || !tokens.len().is_multiple_of(b) || (b > 1 && cache.is_some()) {
            return Err(Error::InvalidArgument(format!("forward of {} tokens as {b} rows (a KV cache needs one row)", tokens.len())));
        }
        let t = tokens.len() / b;
        if t == 0 {
            return Err(Error::InvalidArgument("forward needs at least one token".into()));
        }
        if let Some(cache) = &cache
            && cache.num_layers() != self.cache_layers()
        {
            return Err(Error::InvalidArgument(format!("cache has {} layers, model {}", cache.num_layers(), self.cache_layers())));
        }
        if let Some(cache) = &cache {
            cache.check_deepseek41(self.deepseek41.is_some())?;
            cache.check_dyadic_forward(self.exec_mode == crate::ExecMode::Fast)?;
        }
        self.check_active_adapter()?;
        if let Some(out) = self.dispatch_arch_hidden(tokens, b, &mut cache, rope_len, pad_mask)? {
            return Ok(out);
        }
        let emb = if self.media.is_some() {
            crate::qwen4::mm::embed(self, tokens, self.device)?
        } else {
            self.embed.forward(tokens, self.device)?
        };
        let x = emb.try_reshape(&[b, t, c.hidden_size])?;
        self.hidden_after_embed(x, b, t, cache, rope_len)
    }

    pub(super) fn hidden_after_embed(
        &self,
        mut x: Array,
        b: usize,
        t: usize,
        cache: Option<&mut KvCache>,
        rope_len: Option<u64>,
    ) -> Result<Array> {
        let c = &self.config;
        let n = self.cache_layers();
        let offset = cache.as_deref().map_or(0, KvCache::len);
        let dev = self.device;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = rope_len.unwrap_or((offset + t) as u64);
        let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal { offset: off32, window: self.swa_window()? };
        let q_temp = super::attn_temp_scale_array(c.attn_temp_scale, offset, t, x.dtype(), dev)?;
        steer::check(&self.steer, n, b)?;
        let fast_add_norm_ok = self.exec_mode == crate::ExecMode::Fast
            && dev == Device::Gpu
            && b * t <= crate::array::FAST_NORM_PAIR_MAX_ROWS
            && crate::eval::fast_norm::fast_fusion_caps().1;
        let Some(cache) = cache else {
            let genv = crate::checkpoint::GenericEnv {
                b, t, offset, end: end as usize, cos, sin, scale, mask, q_temp, fast_add_norm_ok,
            };
            if self.nanbeige.is_none() && n == self.layers.len() && crate::checkpoint::enabled(self) {
                return crate::checkpoint::hidden_generic(self, x, &genv, n);
            }
            return crate::checkpoint::hidden_uncached(self, x, &genv, n);
        };
        // new per-layer keys/values, committed to `cache` only if this whole graph is built (a
        // chunked `forward` rolls back its earlier chunks if a later one fails)
        let cap_steps = cache.capture_spec_steps && t > 1;
        let mut new_kv = Vec::with_capacity(n);
        let mut new_lin = Vec::with_capacity(n);
        let mut spec_lin: Vec<Vec<Option<crate::linear::LinearState>>> = if cap_steps {
            (0..t - 1).map(|_| Vec::with_capacity(n)).collect()
        } else {
            Vec::new()
        };
        let mut spec_lazy: Vec<Array> = Vec::new();
        let mut all_lin_lazy = true;
        let add = |a: &Array, b: &Array| a.try_binary(b, crate::BinaryOp::Add);
        let norm_fast_ok = |x: &Array, norm: &RmsNorm| -> bool {
            fast_add_norm_ok
                && norm.weight.shape() == [c.hidden_size]
                && (norm.weight.dtype() == x.dtype() || norm.weight.dtype() == crate::Dtype::F32)
                && norm.weight.device() == dev
        };
        let fast_or_unfused = |x: &Array, y: &Array, norm: &RmsNorm| -> Result<(Array, Array)> {
            if norm_fast_ok(x, norm) && y.dtype() == x.dtype() {
                x.try_fast_add_rms_norm(y, &norm.weight, norm.eps)
            } else {
                let s = add(x, y)?;
                let h = norm.forward(&s)?;
                Ok((s, h))
            }
        };
        for i in 0..n {
            let layer = &self.layers[i % self.layers.len()];
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let a = match &layer.mixer {
                Mixer::Attention(a) => a,
                Mixer::Linear(la) => {
                    let prev = cache.linear_state(i).cloned();
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, st, step_sts, lazy_keep) = la.forward_adapted_spec(&h, prev.as_ref(), &ads, self.effective_matmul(), cap_steps)?;
                    new_kv.push(None);
                    new_lin.push(Some(st));
                    for (dst, sl) in spec_lin.iter_mut().zip(step_sts) {
                        dst.push(Some(sl));
                    }
                    if cap_steps {
                        if !lazy_keep.is_empty() { spec_lazy.extend(lazy_keep); } else { all_lin_lazy = false; }
                    }
                    let (x_next, hn) = fast_or_unfused(&x, &y, &layer.post_attn_norm)?;
                    x = crate::lora::feed_forward_add(self, i, layer, &hn, &x_next)?;
                    x = steer::hook(&self.steer, i, x, offset, end as usize)?;
                    continue;
                }
            };
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, self.effective_matmul())?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
            let (yq, gate) = if a.output_gate {
                let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
            } else {
                (yq.clone(), None)
            };
            let yq = &yq;
            let (q, k, v, pre) = if self.exec_mode == crate::ExecMode::Fast
                && dev == Device::Gpu
                && !a.output_gate
                && !cache.dyadic_step(t)
                && q_temp.is_none()
                && let (Some(qn), Some(kn)) = (&a.q_norm, &a.k_norm)
                && let Some(qkv_out) = yq.try_fast_qkv_rms_norm_rope_if_eligible(
                    true, yk, yv, &qn.weight, &kn.weight, &cos, &sin, c.head_dim, (qn.eps, kn.eps, 0.0), false, false,
                )?
            {
                (qkv_out.0, qkv_out.1, qkv_out.2, None)
            } else {
                let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                    let y = y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
                    match norm { Some(nm) => nm.forward(&y), None => Ok(y) }
                };
                let q = heads(yq, c.num_heads, &a.q_norm)?;
                let temp = |q: Array| match &q_temp { Some(ts) => q.try_binary(ts, crate::BinaryOp::Mul), None => Ok(q) };
                let pre = cache.dyadic_step(t).then(|| temp(q.clone())).transpose()?;
                let q = temp(q.try_rope(&cos, &sin, false)?)?;
                let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                (q, k, heads(yv, c.num_kv_heads, &None)?, pre)
            };
            let (o, kv) = self.attend_swa_pre(cache, i, (&q, &k, &v), pre.as_ref(), scale)?;
            new_kv.push(Some(kv));
            new_lin.push(None);
            for dst in &mut spec_lin { dst.push(None); }
            let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let o = match &gate {
                Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?.try_astype(o.dtype())?, crate::BinaryOp::Mul)?,
                None => o,
            };
            let (x_next, hn) = if norm_fast_ok(&x, &layer.post_attn_norm) {
                let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), self.effective_matmul())?;
                fast_or_unfused(&x, &yo, &layer.post_attn_norm)?
            } else {
                let s = crate::lora::linear_adapted_add(&a.o, &o, &x, lora(M::O), self.effective_matmul())?;
                let h = layer.post_attn_norm.forward(&s)?;
                (s, h)
            };
            x = crate::lora::feed_forward_add(self, i, layer, &hn, &x_next)?;
            x = steer::hook(&self.steer, i, x, offset, end as usize)?;
            if self.nanbeige.is_some_and(|nb| nb.norm_after(i)) {
                x = self.norm.forward(&x)?;
            }
        }
        cache.commit_spec(new_kv, new_lin, t, spec_lin);
        if all_lin_lazy && !spec_lazy.is_empty() {
            cache.set_spec_lazy_keep(spec_lazy);
        }
        x.try_reshape(&[b * t, c.hidden_size])
    }
}
