//! Reverse GGUF -> Hugging Face / MLX metadata, quant sidecar, and tensor-layout synthesis.
//!
//! Operates strictly on `&Header` and raw byte slices inside `M2` (zero `mmap`, zero `Array`,
//! zero GPU initialization, `#![deny(unsafe_code)]`, zero upward `M3..M8` imports).

mod arch_cfg;
mod atomic_io;
mod planner;
mod planner_helpers;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_guards;

pub use arch_cfg::{synthesize_generation_config, synthesize_hf_quant_config};
pub(crate) use atomic_io::write_atomic_batch_nofollow;
pub use planner::{
    HfTensorTransform, MAX_MOE_SLAB_DESCRIPTORS, MOE_EXPERT_SLAB_BUDGET_BYTES, MoeExportLayout,
    Nvfp4ScaleSlice, PlannedHfTensor, PlannedNvfp4Scale, SlabRange, plan_gguf_to_hf_tensors,
    plan_moe_expert_slabs, rope_unpermute_heads, slice_nvfp4_expert_scale, unpermute_f32_scale,
    unpermute_raw_rows_and_scale, unpermute_raw_rows_checked, validate_nvfp4_scales,
};

use super::keys::{ARCHITECTURE, EMBED_NAME};
use super::{Arch, GgmlType, Header, Value};
use crate::json::Json;
use crate::{Error, Result};
use arch_cfg::{
    push_deepseek2_config_entries, push_gemma4_config_entries, push_moe_config_entries,
    push_quant_config_entries, synthesize_rope_scaling_json,
};
use std::path::Path;

pub(super) const YARN_DEFAULT_CONTEXT: u64 = 4096;
pub(super) const MISTRAL4_YARN_ORIGINAL: u64 = 8192;
/// Maximum decoder layer count accepted during metadata/layout synthesis (matches `gguf/nemotron_h.rs`).
pub(super) const MAX_SYNTH_LAYERS: usize = 4096;

/// MLX 4-bit floating-point quantization mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MlxFp4Mode {
    Mxfp4,
    Nvfp4,
}

impl MlxFp4Mode {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
        }
    }

    pub(super) fn group_size(self) -> usize {
        match self {
            Self::Mxfp4 => 32,
            Self::Nvfp4 => 16,
        }
    }
}

/// CUDA / Hugging Face `quantization_config.quant_method`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CudaQuantMethod {
    CompressedTensors,
    Awq,
    Gptq,
    Fp8,
}

impl CudaQuantMethod {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::CompressedTensors => "compressed-tensors",
            Self::Awq => "awq",
            Self::Gptq => "gptq",
            Self::Fp8 => "fp8",
        }
    }
}

/// Mutually exclusive target quantization metadata representation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TargetQuantMeta {
    #[default]
    Dense,
    MlxAffine {
        group_size: usize,
        bits: u32,
        unquantized_modules: Vec<String>,
    },
    MlxFp4 {
        mode: MlxFp4Mode,
        unquantized_modules: Vec<String>,
    },
    CudaHf {
        quant_method: CudaQuantMethod,
        group_size: usize,
        bits: u32,
        symmetric: bool,
        ignore: Vec<String>,
    },
    ModelOptNvfp4 {
        exclude_modules: Vec<String>,
    },
}

/// Optional explicit `torch_dtype` override for synthesized `config.json`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TargetDtype {
    F32,
    F16,
    Bf16,
}

impl TargetDtype {
    fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F16 => "float16",
            Self::Bf16 => "bfloat16",
        }
    }
}

/// Options controlling reverse HF/MLX metadata synthesis and directory publication.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HfSynthOptions {
    pub quant: TargetQuantMeta,
    pub torch_dtype: Option<TargetDtype>,
    pub overwrite: bool,
}

/// Synthesized canonical JSON files for an HF/MLX checkpoint directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfSynthMetadata {
    pub config_json: String,
    pub generation_config_json: String,
    pub hf_quant_config_json: Option<String>,
}

pub(super) fn md_err(msg: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF metadata: {msg}"))
}

pub(super) fn header_str<'a>(header: &'a Header, key: &str) -> Result<Option<&'a str>> {
    match header.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| md_err(format!("{key} must be a string, got {}", v.type_name()))),
    }
}

pub(super) fn header_f64(header: &Header, key: &str) -> Result<Option<f64>> {
    match header.get(key) {
        None => Ok(None),
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| md_err(format!("{key} must be a float, got {}", v.type_name())))?;
            if !f.is_finite() {
                return Err(md_err(format!("{key} must be finite, got {f}")));
            }
            Ok(Some(f))
        }
    }
}

pub(super) fn header_bool(header: &Header, key: &str) -> Result<Option<bool>> {
    match header.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| md_err(format!("{key} must be a bool, got {}", v.type_name()))),
    }
}

pub(super) fn json_f64(key: &str, v: f64) -> Result<Json> {
    Json::from_f64(v).ok_or_else(|| md_err(format!("{key} is non-finite ({v})")))
}

pub(super) fn json_i64(v: i64) -> Result<Json> {
    crate::json::parse(&v.to_string()).map_err(Error::from)
}

pub(super) fn has_tensor(header: &Header, name: &str) -> bool {
    header.tensors.iter().any(|t| t.name == name)
}

fn has_glm_moe_dsa_indexer(header: &Header, name: &str) -> bool {
    header.get(&format!("{name}.attention.index_head_count")).is_some()
        || header.get(&format!("{name}.index_head_count")).is_some()
        || header.get(&format!("{name}.attention.indexer_types")).is_some()
        || header.get(&format!("{name}.indexer_types")).is_some()
        || header.tensors.iter().any(|t| {
            t.name.ends_with(".indexer_q.weight")
                || t.name.ends_with(".indexer_k.weight")
                || t.name.ends_with(".indexer_weights.weight")
        })
}

pub(super) fn resolve_admitted_arch(header: &Header) -> Result<(&str, Arch)> {
    let raw_arch = header
        .get(ARCHITECTURE)
        .and_then(Value::as_str)
        .ok_or_else(|| md_err("missing general.architecture"))?;
    if matches!(raw_arch, "glm_moe_dsa" | "deepseek2") && has_glm_moe_dsa_indexer(header, raw_arch) {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported architecture {:?} for HF/MLX metadata synthesis",
            "glm5next"
        )));
    }
    let arch = match raw_arch {
        "llama" | "mistral3" | "ministral3" => Arch::Llama,
        "qwen2" => Arch::Qwen2,
        "qwen3" => Arch::Qwen3,
        "qwen2moe" => Arch::Qwen2Moe,
        "qwen3moe" => Arch::Qwen3Moe,
        "gemma4" => Arch::Gemma4,
        "nanbeige" => Arch::Nanbeige,
        "lfm2" => Arch::Lfm2,
        "lfm2moe" => Arch::Lfm2Moe,
        "deepseek2" | "mistral4" | "kimi_k2" | "glm_moe_dsa" | "glm4_moe_lite" => Arch::DeepSeek2,
        other => {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: unsupported architecture {other:?} for HF/MLX metadata synthesis"
            )));
        }
    };
    Ok((raw_arch, arch))
}

pub(super) fn validate_no_prism_hadamard(header: &Header) -> Result<()> {
    if header.get("prism.hadamard.version").is_some() {
        return Err(Error::Unsupported(
            "gguf hf-synth: Prism Hadamard metadata is unsupported for HF/MLX synthesis".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_no_rope_freqs(header: &Header) -> Result<()> {
    for t in &header.tensors {
        let is_global = matches!(
            t.name.as_str(),
            "rope_freqs.weight" | "rope_factors_long.weight" | "rope_factors_short.weight"
        );
        let is_per_layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(l, tail)| {
                l.parse::<usize>().is_ok_and(|i| l == i.to_string())
                    && matches!(
                        tail,
                        "rope_freqs.weight"
                            | "rope_factors_long.weight"
                            | "rope_factors_short.weight"
                    )
            });
        if is_global || is_per_layer {
            return Err(Error::Unsupported(
                "gguf hf-synth: unsupported non-parametric rope_freqs.weight table".into(),
            ));
        }
    }
    Ok(())
}

fn validate_attention_temperature_scaling(header: &Header, raw_arch: &str) -> Result<()> {
    let k = |s: &str| format!("{raw_arch}.{s}");
    let raw_ts = header_f64(header, &k("attention.temperature_scale"))?;
    let rope_kind = header_str(header, &k("rope.scaling.type"))?;
    let effective_ts = match raw_ts {
        // Explicit zero override disables scaling even on mistral4 + YaRN (`gguf/config.rs:555-558`).
        Some(0.0) => None,
        Some(v) => Some(v),
        None if raw_arch == "mistral4" && rope_kind == Some("yarn") => Some(0.1),
        None => None,
    };
    if let Some(ts) = effective_ts {
        let fl = header
            .get_usize(&k("attention.temperature_length"))?
            .or(header.get_usize(&k("rope.scaling.original_context_length"))?)
            .or_else(|| {
                (raw_arch == "mistral4" && rope_kind == Some("yarn"))
                    .then_some(MISTRAL4_YARN_ORIGINAL as usize)
            });
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported attention temperature scaling ({raw_arch}.attention.temperature_scale = {ts}, floor_scale = {fl:?}): nn::Config::from_json does not represent attn_temp_scale"
        )));
    }
    Ok(())
}

fn infer_torch_dtype(header: &Header, override_dt: Option<TargetDtype>) -> &'static str {
    if let Some(dt) = override_dt {
        return dt.as_str();
    }
    if let Some(emb) = header.tensors.iter().find(|t| t.name == EMBED_NAME) {
        match emb.ty {
            GgmlType::F32 => return "float32",
            GgmlType::F16 => return "float16",
            GgmlType::BF16 => return "bfloat16",
            _ => {}
        }
    }
    match header.get("general.file_type").and_then(Value::as_u64) {
        Some(0) => "float32",
        Some(1) => "float16",
        Some(32) => "bfloat16",
        _ => "bfloat16",
    }
}

fn per_layer_usize(header: &Header, key: &str, layers: usize) -> Result<Option<Vec<usize>>> {
    if layers > MAX_SYNTH_LAYERS {
        return Err(md_err(format!("block_count {layers} exceeds maximum {MAX_SYNTH_LAYERS}")));
    }
    match header.get(key) {
        None => Ok(None),
        Some(Value::Array(a)) => {
            let vals = a
                .to_u64s()
                .ok_or_else(|| md_err(format!("{key} must be a non-negative integer array")))?;
            if vals.len() < layers {
                return Err(md_err(format!("{key} has {} entries, need {layers}", vals.len())));
            }
            vals[..layers]
                .iter()
                .map(|&v| usize::try_from(v).map_err(|_| md_err(format!("{key} overflow"))))
                .collect::<Result<Vec<_>>>()
                .map(Some)
        }
        Some(_) => Ok(header.get_usize(key)?.map(|v| vec![v; layers])),
    }
}

/// Synthesize canonical sorted `config.json` from a GGUF [`Header`] (zero `mmap`, zero GPU).
pub fn synthesize_hf_config(header: &Header, opts: &HfSynthOptions) -> Result<String> {
    let (raw_arch, arch) = resolve_admitted_arch(header)?;
    validate_no_prism_hadamard(header)?;
    validate_no_rope_freqs(header)?;
    validate_attention_temperature_scaling(header, raw_arch)?;

    let k = |s: &str| format!("{raw_arch}.{s}");
    let need_usize = |s: &str| -> Result<usize> {
        header.get_usize(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))))
    };

    let hidden_size = need_usize("embedding_length")?;
    let mtp_layers = header.get_usize(&k("nextn_predict_layers"))?.unwrap_or(0);
    let raw_block_count = need_usize("block_count")?;
    if raw_block_count > MAX_SYNTH_LAYERS {
        return Err(md_err(format!(
            "block_count {raw_block_count} exceeds maximum {MAX_SYNTH_LAYERS}"
        )));
    }
    let num_layers = raw_block_count
        .checked_sub(mtp_layers)
        .filter(|&l| l > 0)
        .ok_or_else(|| md_err("block_count must exceed nextn_predict_layers"))?;

    let lfm2_kv_list = if arch.is_lfm2() {
        Some(
            per_layer_usize(header, &k("attention.head_count_kv"), num_layers)?
                .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count_kv"))))?,
        )
    } else {
        None
    };
    let g4_kv_list = if arch == Arch::Gemma4 {
        Some(
            per_layer_usize(header, &k("attention.head_count_kv"), num_layers)?
                .unwrap_or_else(|| vec![0; num_layers]),
        )
    } else {
        None
    };

    let num_heads = if arch.is_lfm2() {
        let heads = per_layer_usize(header, &k("attention.head_count"), num_layers)?
            .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count"))))?;
        let kv = lfm2_kv_list.as_deref().unwrap_or(&[]);
        let first = (0..num_layers)
            .find(|&i| kv.get(i).copied().unwrap_or(0) > 0)
            .ok_or_else(|| Error::Unsupported(format!("{raw_arch}: no attention layer")))?;
        heads[first]
    } else {
        need_usize("attention.head_count")?
    };
    if num_heads == 0 || hidden_size == 0 {
        return Err(md_err("embedding_length and attention.head_count must be positive"));
    }

    let num_kv_heads = if let Some(kv) = lfm2_kv_list.as_deref() {
        kv.iter().copied().find(|&v| v > 0).unwrap_or(num_heads)
    } else if let Some(kv) = g4_kv_list.as_deref() {
        let first = kv.first().copied().unwrap_or(0);
        if first > 0 { first } else { num_heads }
    } else {
        header.get_usize(&k("attention.head_count_kv"))?.unwrap_or(num_heads)
    };
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(md_err(format!(
            "attention.head_count_kv {num_kv_heads} must be positive and divide head_count {num_heads}"
        )));
    }

    let head_dim = match header.get_usize(&k("attention.key_length"))? {
        Some(0) => return Err(md_err("attention.key_length must be positive")),
        Some(d) => d,
        None if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
        None => {
            return Err(md_err(format!(
                "no attention.key_length and embedding_length {hidden_size} is not a multiple of head_count {num_heads}"
            )));
        }
    };
    if arch != Arch::DeepSeek2
        && let Some(vl) = header.get_usize(&k("attention.value_length"))?
        && vl != head_dim
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported value head size {vl} != key head size {head_dim} on {raw_arch:?}"
        )));
    }
    if arch != Arch::DeepSeek2
        && let Some(rd) = header.get_usize(&k("rope.dimension_count"))?
        && rd != head_dim
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported partial RoPE ({rd} of {head_dim} dimensions) on {raw_arch:?}"
        )));
    }

    let vocab_size = match header.get_usize(&k("vocab_size"))? {
        Some(v) => v,
        None => match header.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some(a) => a.len(),
            None => header
                .tensors
                .iter()
                .find(|t| t.name == EMBED_NAME)
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
        },
    };
    let eps = header_f64(header, &k("attention.layer_norm_rms_epsilon"))?
        .ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))?;
    let rope_theta = header_f64(header, &k("rope.freq_base"))?.unwrap_or(10_000.0);
    let ctx = header.get_usize(&k("context_length"))?.map(|x| x as u64);
    let max_pos = ctx.unwrap_or(if arch == Arch::Llama { 2048 } else { 32_768 });

    let expert_count = header.get_usize(&k("expert_count"))?.unwrap_or(0);
    let is_mixtral = arch == Arch::Llama && expert_count > 0;
    let is_moe = matches!(arch, Arch::Qwen2Moe | Arch::Qwen3Moe | Arch::Lfm2Moe | Arch::DeepSeek2)
        || is_mixtral
        || (arch == Arch::Gemma4 && expert_count > 0);

    let g4_ffn_list = if arch == Arch::Gemma4 {
        let key = k("feed_forward_length");
        let list = match header.get(&key) {
            None => return Err(md_err(format!("missing {key}"))),
            Some(Value::Array(a)) => {
                let raw = a
                    .to_u64s()
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer array")))?;
                if raw.len() != num_layers {
                    return Err(md_err(format!("{key} has {} entries, need {num_layers}", raw.len())));
                }
                raw.iter()
                    .map(|&x| usize::try_from(x).map_err(|_| md_err(format!("{key} overflow"))))
                    .collect::<Result<Vec<_>>>()?
            }
            Some(_) => {
                let f = header.get_usize(&key)?.unwrap_or(0);
                vec![f; num_layers]
            }
        };
        for (i, &w) in list.iter().enumerate() {
            if w == 0 {
                return Err(md_err(format!("{key} entry {i} must be > 0")));
            }
        }
        Some(list)
    } else {
        None
    };
    let ff_opt = if let Some(ref list) = g4_ffn_list {
        list.first().copied()
    } else {
        header.get_usize(&k("feed_forward_length"))?
    };
    let moe_ff_opt = header.get_usize(&k("expert_feed_forward_length"))?;
    let intermediate_size = match (ff_opt, moe_ff_opt) {
        (Some(f), _) => f,
        (None, Some(mf)) if is_moe => mf,
        _ => return Err(md_err(format!("missing {}", k("feed_forward_length")))),
    };

    let qwen_family = matches!(arch, Arch::Qwen2 | Arch::Qwen3 | Arch::Qwen2Moe | Arch::Qwen3Moe);
    let active_swa = if arch == Arch::Gemma4 || qwen_family {
        None
    } else if let Some(sw) = header.get_usize(&k("attention.sliding_window"))?.filter(|&w| w > 0)
        && ctx.is_none_or(|c| (sw as u64) < c)
    {
        if arch != Arch::Llama
            || header.get(&k("attention.sliding_window_pattern")).is_some()
            || u32::try_from(sw).is_err()
        {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: unsupported sliding_window = {sw} on {raw_arch:?}"
            )));
        }
        Some(sw)
    } else {
        None
    };

    let nanbeige_loops = if arch == Arch::Nanbeige {
        match header.get_usize(&k("num_loops"))? {
            Some(0) => return Err(md_err(format!("{} must be >= 1", k("num_loops")))),
            Some(n) => n,
            None => 1,
        }
    } else {
        1
    };

    let (arch_class, model_type): (&'static str, &'static str) = match arch {
        Arch::Llama if is_mixtral => ("MixtralForCausalLM", "mixtral"),
        Arch::Llama if active_swa.is_some() => ("MistralForCausalLM", "mistral"),
        Arch::Llama => match raw_arch {
            "mistral3" => ("LlamaForCausalLM", "mistral3"),
            "ministral3" => ("LlamaForCausalLM", "ministral3"),
            _ => ("LlamaForCausalLM", "llama"),
        },
        Arch::Qwen2 => ("Qwen2ForCausalLM", "qwen2"),
        Arch::Qwen3 => ("Qwen3ForCausalLM", "qwen3"),
        Arch::Qwen2Moe => ("Qwen2MoeForCausalLM", "qwen2_moe"),
        Arch::Qwen3Moe => ("Qwen3MoeForCausalLM", "qwen3_moe"),
        Arch::Gemma4 => ("Gemma4ForCausalLM", "gemma4_text"),
        Arch::Nanbeige => {
            if nanbeige_loops > 1 {
                ("NanbeigeForCausalLM", "nanbeige")
            } else {
                ("LlamaForCausalLM", "nanbeige")
            }
        }
        Arch::Lfm2 => ("Lfm2ForCausalLM", "lfm2"),
        Arch::Lfm2Moe => ("Lfm2MoeForCausalLM", "lfm2moe"),
        Arch::DeepSeek2 => match raw_arch {
            "mistral4" => ("Mistral4ForCausalLM", "mistral4"),
            "kimi_k2" => ("DeepseekV2ForCausalLM", "kimi_k2"),
            "glm_moe_dsa" => ("DeepseekV2ForCausalLM", "glm_moe_dsa"),
            "glm4_moe_lite" => ("DeepseekV2ForCausalLM", "glm4_moe_lite"),
            _ => ("DeepseekV2ForCausalLM", "deepseek2"),
        },
        _ => {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: unsupported architecture {raw_arch:?} for HF/MLX metadata synthesis"
            )));
        }
    };

    let tie_word_embeddings = !has_tensor(header, "output.weight");
    let torch_dtype = infer_torch_dtype(header, opts.torch_dtype);

    let mut entries: Vec<(String, Json)> = vec![
        ("architectures".into(), Json::Array(vec![Json::String(arch_class.into())])),
        ("head_dim".into(), Json::from_u64(head_dim as u64)),
        ("hidden_size".into(), Json::from_u64(hidden_size as u64)),
        ("intermediate_size".into(), Json::from_u64(intermediate_size as u64)),
        ("max_position_embeddings".into(), Json::from_u64(max_pos)),
        ("model_type".into(), Json::String(model_type.into())),
        ("num_attention_heads".into(), Json::from_u64(num_heads as u64)),
        ("num_hidden_layers".into(), Json::from_u64(num_layers as u64)),
        ("num_key_value_heads".into(), Json::from_u64(num_kv_heads as u64)),
        ("rms_norm_eps".into(), json_f64("rms_norm_eps", eps)?),
        ("rope_theta".into(), json_f64("rope_theta", rope_theta)?),
        ("tie_word_embeddings".into(), Json::Bool(tie_word_embeddings)),
        ("torch_dtype".into(), Json::String(torch_dtype.into())),
        ("vocab_size".into(), Json::from_u64(vocab_size as u64)),
    ];

    if arch == Arch::Gemma4 {
        entries.push(("hidden_activation".into(), Json::String("gelu_pytorch_tanh".into())));
    } else {
        entries.push(("hidden_act".into(), Json::String("silu".into())));
    }
    if let Some(bos) = header.get_usize("tokenizer.ggml.bos_token_id")?.filter(|&id| id < vocab_size) {
        entries.push(("bos_token_id".into(), Json::from_u64(bos as u64)));
    }
    if let Some(eos) = header.get_usize("tokenizer.ggml.eos_token_id")?.filter(|&id| id < vocab_size) {
        entries.push(("eos_token_id".into(), Json::from_u64(eos as u64)));
    }
    if let Some(sw) = active_swa {
        entries.push(("sliding_window".into(), Json::from_u64(sw as u64)));
    }
    if let Some(rs) = synthesize_rope_scaling_json(header, raw_arch, arch, ctx)? {
        entries.push(("rope_scaling".into(), rs));
    }
    if arch == Arch::Nanbeige {
        if nanbeige_loops > 1 {
            entries.push(("num_loops".into(), Json::from_u64(nanbeige_loops as u64)));
        }
        if let Some(skip) = header_bool(header, &k("skip_loop_final_norm"))? {
            entries.push(("skip_loop_final_norm".into(), Json::Bool(skip)));
        }
    }
    if arch.is_lfm2() {
        let l_cache = need_usize("shortconv.l_cache")?;
        if l_cache < 2 {
            return Err(md_err(format!("{} must be at least 2", k("shortconv.l_cache"))));
        }
        entries.push(("conv_L_cache".into(), Json::from_u64(l_cache as u64)));
        let lt: Vec<Json> = lfm2_kv_list
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|&hkv| Json::String(if hkv == 0 { "conv" } else { "full_attention" }.into()))
            .collect();
        entries.push(("layer_types".into(), Json::Array(lt)));
    }
    if arch == Arch::Gemma4 {
        push_gemma4_config_entries(
            &mut entries,
            header,
            raw_arch,
            num_layers,
            head_dim,
            rope_theta,
            vocab_size,
            g4_kv_list.as_deref().unwrap_or(&[]),
            g4_ffn_list.as_deref().unwrap_or(&[]),
        )?;
    }
    if arch == Arch::DeepSeek2 {
        push_deepseek2_config_entries(&mut entries, header, raw_arch, head_dim)?;
    }
    if is_moe {
        push_moe_config_entries(&mut entries, header, raw_arch, arch, num_layers, ff_opt)?;
    }
    push_quant_config_entries(&mut entries, &opts.quant, header, arch, num_layers)?;

    Ok(Json::Object(entries).to_canonical_sorted_string())
}

/// Synthesize all metadata artifacts (`config.json`, `generation_config.json`, and optional
/// `hf_quant_config.json`) in memory from a GGUF [`Header`].
pub fn synthesize_hf_metadata(header: &Header, opts: &HfSynthOptions) -> Result<HfSynthMetadata> {
    let config_json = synthesize_hf_config(header, opts)?;
    let generation_config_json = synthesize_generation_config(header)?;
    let hf_quant_config_json = synthesize_hf_quant_config(&opts.quant)?;
    Ok(HfSynthMetadata { config_json, generation_config_json, hf_quant_config_json })
}

/// Synthesize and atomically publish HF/MLX metadata artifacts into `dir`, enforcing sidecar
/// exclusivity (`hf_quant_config.json` forbidden when not [`TargetQuantMeta::ModelOptNvfp4`]).
pub fn write_hf_metadata_dir(
    dir: &Path,
    header: &Header,
    opts: &HfSynthOptions,
) -> Result<HfSynthMetadata> {
    let meta = synthesize_hf_metadata(header, opts)?;
    let mut files: Vec<(&str, &[u8])> = vec![
        ("config.json", meta.config_json.as_bytes()),
        ("generation_config.json", meta.generation_config_json.as_bytes()),
    ];
    let forbidden: &[&str] = if let Some(ref qcfg) = meta.hf_quant_config_json {
        files.push(("hf_quant_config.json", qcfg.as_bytes()));
        &[]
    } else {
        &["hf_quant_config.json"]
    };
    write_atomic_batch_nofollow(dir, &files, forbidden, opts.overwrite)?;
    Ok(meta)
}

#[cfg(test)]
#[test]
fn roundtrip_killer() {
    tests::run_roundtrip_killer();
}

#[cfg(test)]
#[test]
fn refuses_arch() {
    tests::run_refuses_arch();
}

#[cfg(test)]
#[test]
fn refuses_rope_shape() {
    tests::run_refuses_rope_shape();
}

#[cfg(test)]
#[test]
fn refuses_bad_scale() {
    tests::run_refuses_bad_scale();
}

#[cfg(test)]
#[test]
fn refuses_rope_freqs() {
    tests::run_refuses_rope_freqs();
}
