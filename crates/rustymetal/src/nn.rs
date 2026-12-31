//! Transformer building blocks and a Llama-family decoder (Llama, Qwen2, Qwen3) loaded from
//! a Hugging Face / MLX model directory (`config.json` + `*.safetensors`), dense or
//! MLX-quantised (4/8-bit affine).
//!
//! Every forward is a lazy graph of the bit-exact ops, so a model's logits are identical
//! on the GPU and CPU streams. Activations stay in the weights' dtype (e.g. bf16); the
//! SiLU gate is computed in f32 and rounded once.

pub(crate) mod activations;
pub(crate) mod adapt;
pub mod arch;
mod arch_dispatch;
mod batch_decode;
pub mod depth_probe;
pub mod draft_checkpoint;
pub(crate) mod encoder_wsp;
pub(crate) mod extent_forward;
mod extent_gemma4;
mod extent_qwen4;
mod forward;
mod generate;
mod layers;
mod loop_spans;
mod mixtral_phi;
mod model;
pub(crate) mod moe_access;
pub(crate) mod paged_forward;
mod paged_forward_hybrid;
pub(crate) mod prefixflow;
mod qwen4_checkpoint;
pub(crate) mod probes_mla;
pub(crate) mod probes_nh;
mod swa;
pub mod training_checkpoint;
mod weight_bytes;
mod weights;

pub(crate) use weights::BoundedShardsOutcome;

use crate::json::Json;
use crate::{Error, Result};
pub use crate::kvcache::{KvCache, KvCacheConfig};
pub use arch::{
    ArchCapabilities, ArchId, DenseExpertDtypePolicy, DepthAxis, DepthKind, FfnAxis, FfnLayout,
    KvAxis, KvCacheKind, LoraSupport, NativeBatchKind, SpecAxis, SurgeryAxis,
};
pub use depth_probe::inkling2_loop_depth_nlls;
pub use encoder_wsp::{EncoderWspArch, EncoderWspModel, EncoderWspTargetKind};
pub use layers::{
    Attention, Block, Embedding, FeedForward, Linear, Mixer, Mlp, Projections, RmsNorm,
};
pub use loop_spans::{
    LoopedHeaderInfo, LoopedSpan, NanbeigeRequest, looped_header_from_hf_json, looped_header_from_path,
    looped_layer_spans_from_path, precheck_loop_passes_path,
};
pub use model::LlamaModel;
pub(crate) use training_checkpoint::SacDecoderFamily;
pub use training_checkpoint::{
    ERR_SAC_UNSUPPORTED_MODEL, ERR_SELECTIVE_FROZEN_LM_HEAD, ERR_SELECTIVE_UNSUPPORTED_MODEL,
    SelectiveLayerGeometry, TrainingCheckpointSchedule, deterministic_mask_from_geometries,
};

/// True when a Hugging Face `config.json` matches any `pat` in either `root.model_type` or
/// `root.text_config.model_type` (covering multimodal/wrapper configs around text decoders).
pub(crate) fn is_hf_model_type(root: &Json, pat: &[&str]) -> bool {
    let model_type = root.get("model_type").and_then(Json::as_str);
    let text_mt = root
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(Json::as_str);
    model_type.is_some_and(|m| pat.contains(&m)) || text_mt.is_some_and(|m| pat.contains(&m))
}

/// True when `root` identifies a Gemma 4 safetensors checkpoint (either root or `text_config`).
pub(crate) fn is_gemma4_hf_config(root: &Json) -> bool {
    is_hf_model_type(root, &["gemma4", "gemma4_text"])
}

pub(crate) fn shortest_tensor_name<'a>(names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    names.min_by_key(|name| (name.len(), *name))
}

/// An untied head sits next to the whole `model` path component, with a top-level fallback.
pub(crate) fn output_head_prefix(decoder: &str, has_weight: impl Fn(&str) -> bool) -> Option<String> {
    let root = if decoder == "model." {
        Some("")
    } else {
        decoder.strip_suffix(".model.").map(|r| &decoder[..r.len() + 1])
    };
    root.filter(|r| !r.is_empty())
        .map(|r| format!("{r}lm_head"))
        .into_iter()
        .chain([String::from("lm_head")])
        .find(|h| has_weight(&format!("{h}.weight")))
}
pub use weights::Weights;
use std::collections::HashMap;

pub(crate) fn cfg_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("config.json: {m}"))
}

/// Optional per-layer attention projection geometry override on [`Config`] (used when layers have
/// a separate `self_attn.gate_proj` as in Muse-Glimmer, or heterogeneous per-layer `head_dim`,
/// `num_kv_heads`, or `k_eq_v` without `v_proj` as in Gemma 4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerAttnLayout {
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub has_k_proj: bool,
    pub has_v_proj: bool,
    pub has_attn_gate: bool,
    pub intermediate_size: Option<usize>,
}

/// Decoder hyper-parameters (`config.json`, or its `text_config` for multimodal models).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    /// RoPE frequency scaling (docs/FP_CONTRACT_ROPE.md).
    pub rope_scaling: crate::rope::Scaling,
    /// `None` if config.json does not say: tied exactly when the checkpoint has no
    /// separate output projection (as mlx-lm does).
    pub tie_word_embeddings: Option<bool>,
    /// MLX affine quantisation, if the checkpoint is quantised.
    pub quantization: Option<Quantization>,
    /// Mixture of experts (Qwen3-MoE, Qwen2-MoE), if `num_experts` > 0.
    pub moe: Option<crate::moe::MoeConfig>,
    /// Hybrid linear attention (Qwen3.5), if the config has `layer_types`.
    pub hybrid: Option<HybridConfig>,
    /// Hugging Face names the decoder `model.language_model.` (a `*ForConditionalGeneration`,
    /// e.g. Qwen3-VL or Qwen3.5, also as an MLX conversion or GGUF file) rather than `model.` (a
    /// causal LM): the prefix of PEFT's module paths, so of LoRA adapter files.
    pub language_model_prefix: bool,
    /// Optional per-layer attention layout override (`None`: uniform `head_dim`/`num_kv_heads`,
    /// `v_proj` present, no separate `self_attn.gate_proj`).
    pub layer_attn: Option<Vec<LayerAttnLayout>>,
    /// Optional Mistral3 log-position Q temperature scaling `(scale, floor_scale)`:
    /// multiplies post-RoPE `Q` by `1 + scale * ln(floor(pos / floor_scale) + 1)`.
    pub attn_temp_scale: Option<(f32, usize)>,
    /// Uniform sliding window `W` of every attention layer (Mistral / Mixtral v0.1 and Phi-3
    /// `sliding_window < max_position_embeddings`, GGUF `attention.sliding_window`): query `p`
    /// sees keys `j` with `p - j < W`.
    /// `None`: full causal attention.
    pub sliding_window: Option<usize>,
}

pub use crate::linear::{HybridConfig, LayerKind};

/// MLX `quantization` config: default (group, bits) plus per-module overrides
/// (`"<module>": {group_size, bits}`, or `false` for a module left unquantised).
#[derive(Clone, Debug, PartialEq)]
pub struct Quantization {
    pub group_size: usize,
    pub bits: u32,
    pub overrides: HashMap<String, Option<(usize, u32)>>,
}

impl Quantization {
    fn from_json(q: &Json) -> Result<Quantization> {
        let gb = |o: &Json, what: &str| -> Result<(usize, u32)> {
            let g = o.get("group_size").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
            let b = o.get("bits").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok());
            g.zip(b).ok_or_else(|| cfg_err(format!("quantization{what} needs integer group_size and bits")))
        };
        if let Some(mode) = q.get("mode").and_then(Json::as_str)
            && mode != "affine"
        {
            return Err(Error::Unsupported(format!("quantization mode {mode:?}")));
        }
        let (group_size, bits) = gb(q, "")?;
        let mut overrides = HashMap::new();
        for (k, v) in q.as_object().unwrap_or(&[]) {
            match v {
                Json::Object(_) => {
                    overrides.insert(k.clone(), Some(gb(v, &format!(".{k}"))?));
                }
                Json::Bool(false) => {
                    overrides.insert(k.clone(), None);
                }
                _ => {}
            }
        }
        Ok(Quantization { group_size, bits, overrides })
    }

    /// (group, bits) for `module`, or `None` if it is configured unquantised.
    pub fn for_module(&self, module: &str) -> Option<(usize, u32)> {
        match self.overrides.get(module) {
            Some(o) => *o,
            None => Some((self.group_size, self.bits)),
        }
    }
}

impl Config {
    pub fn from_json(root: &Json) -> Result<Config> {
        let t = &crate::rope::text_config(root)?;
        let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let need = |k: &str| int(k).ok_or_else(|| cfg_err(format!("missing integer {k}")));
        let (hidden_size, num_heads) = (need("hidden_size")?, need("num_attention_heads")?);
        if num_heads == 0 {
            return Err(cfg_err("num_attention_heads is 0"));
        }
        let (rope_theta, rope_scaling) = (crate::rope::theta_from_config(t)?, crate::rope::scaling_from_config(t)?);
        let tie = t.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Json::as_bool);
        let num_layers = need("num_hidden_layers")?;
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let moe = match crate::moe::MoeConfig::from_json(t)? {
            Some(m) => Some(m),
            None => mixtral_phi::mixtral_moe_from_json(t)?,
        };
        let hybrid = crate::linear::hybrid_from_json(t, head_dim, num_layers, moe.is_some())?;
        // ConditionalGeneration: a nested text_config or that architecture; a Qwen3.5 hybrid
        // unless it says it is the text-only CausalLM (every published one is a VL checkpoint)
        let archs = root.get("architectures").and_then(Json::as_array).unwrap_or(&[]);
        let arch = |p: &dyn Fn(&str) -> bool| archs.iter().any(|x| x.as_str().is_some_and(p));
        let causal_35 = matches!(root.get("model_type").and_then(Json::as_str), Some("qwen3_5_text" | "qwen3_5_moe_text"))
            || arch(&|a| matches!(a, "Qwen3_5ForCausalLM" | "Qwen3_5MoeForCausalLM"));
        let language_model_prefix = root.get("text_config").is_some_and(|x| !x.is_null()) || arch(&|a| a.ends_with("ForConditionalGeneration")) || (hybrid.is_some() && !causal_35);
        crate::rope::check_config(t, head_dim, hybrid.as_ref().map(|h| h.rotary_dim), &rope_scaling)?;
        let sliding_window = crate::nn_config_checks::check(t, num_layers)?;
        let quantization = match root.get("quantization").filter(|q| !q.is_null()) {
            Some(q) => Some(Quantization::from_json(q)?),
            None => None,
        };
        let intermediate_size = match (int("intermediate_size"), &moe) {
            (Some(f), _) => f,
            (None, Some(m)) if (0..num_layers).all(|i| m.is_sparse(i)) => m.moe_intermediate_size,
            _ => need("intermediate_size")?,
        };
        Ok(Config {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads: int("num_key_value_heads").unwrap_or(num_heads),
            head_dim,
            intermediate_size,
            vocab_size: need("vocab_size")?,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Json::as_f64).ok_or_else(|| cfg_err("missing rms_norm_eps"))? as f32,
            rope_theta,
            rope_scaling,
            tie_word_embeddings: tie,
            quantization,
            moe,
            hybrid,
            language_model_prefix,
            layer_attn: None,
            attn_temp_scale: None,
            sliding_window,
        })
    }
}

/// Per-position Q temperature scale for Mistral3 (`attention.temperature_scale`):
/// `1.0 + scale * ln(floor(pos / floor_scale) + 1.0)` (matches the GGUF reference's attention-temperature input).
/// Returns `None` when disabled or when all queried positions are `< floor_scale` (all `1.0`).
pub(crate) fn attn_temp_scale_array(
    cfg: Option<(f32, usize)>,
    offset: usize,
    t: usize,
    dtype: crate::Dtype,
    dev: crate::Device,
) -> Result<Option<crate::Array>> {
    let Some((scale, floor_scale)) = cfg else { return Ok(None) };
    if scale == 0.0 || floor_scale == 0 || offset + t <= floor_scale {
        return Ok(None);
    }
    let vals: Vec<f32> = (0..t)
        .map(|i| {
            let bucket = (((offset + i) / floor_scale) as f64) + 1.0;
            (bucket.ln() * (scale as f64) + 1.0) as f32
        })
        .collect();
    let arr = crate::Array::from_slice(&vals, &[1, 1, t, 1], dev)?;
    Ok(Some(if dtype == crate::Dtype::F32 { arr } else { arr.try_astype(dtype)? }))
}

#[cfg(test)]
mod tests {
    use super::attn_temp_scale_array;
    use crate::{Device, Dtype};

    #[test]
    fn mistral3_attn_temp_scale_matches_reference_formula() -> crate::Result<()> {
        // Below floor_scale: returns None (all 1.0, zero overhead).
        assert!(attn_temp_scale_array(Some((0.1, 4096)), 0, 4096, Dtype::F32, Device::Cpu)?.is_none());
        // Straddling floor_scale: pos 4095 -> 1.0, pos 4096 -> 1 + 0.1 * ln(2), pos 8192 -> 1 + 0.1 * ln(3).
        let Some(a) = attn_temp_scale_array(Some((0.1, 4096)), 4095, 3, Dtype::F32, Device::Cpu)? else {
            return Err(crate::Error::Internal("expected Some".into()));
        };
        let v = a.to_vec()?;
        assert_eq!(v[0], 1.0);
        assert!((v[1] - (1.0 + 0.1 * 2.0_f64.ln()) as f32).abs() < 1e-6);
        assert_eq!(v[2], v[1]);
        let Some(b) = attn_temp_scale_array(Some((0.1, 4096)), 8192, 1, Dtype::F32, Device::Cpu)? else {
            return Err(crate::Error::Internal("expected Some".into()));
        };
        assert!((b.to_vec()?[0] - (1.0 + 0.1 * 3.0_f64.ln()) as f32).abs() < 1e-6);
        Ok(())
    }
}

pub(crate) mod probe_types;

impl LlamaModel {
    pub(crate) fn set_qwen4_gguf_identity(
        &mut self, gguf: &crate::gguf::Gguf, shards: &[(std::path::PathBuf, usize)],
    ) -> crate::Result<()> {
        self.w0_identity = Some(crate::wsp::W0Identity::from_qwen4_gguf(gguf, self, shards)?);
        Ok(())
    }

}
