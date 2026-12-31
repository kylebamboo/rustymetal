//! Bounded header-only training topology inspection and SHA-256 model sampling for Slice T3
//! (pre-mapping `--checkpoint-layers` / `--autotune` / `--preflight-only --resume` and Mode-A
//! profile cache keys). Strictly regular-file bounded reads — zero `mmap`, zero GPU allocation.

use crate::preflight::autotune::gguf_headers::{
    parse_gguf_split_shard1_parts, validate_gguf_split_meta,
};
use crate::preflight::autotune::headers::{
    discover_safetensors_shards, read_regular_bounded_optional,
};
use crate::gguf::{Value as GgufValue, keys::{ARCHITECTURE, EMBED_NAME}};
use crate::json::Json;
use crate::lora::TrainingMemorySpec;
use crate::nn::SelectiveLayerGeometry;
use crate::safetensors::hf_files::CONFIG_FILE;
use crate::sha256::Sha256;
use crate::{Error, Result};
use kernels::metal::sys::fs::{open_read_nonblock, read_exact_at};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

mod head_vocab;
pub use head_vocab::{gguf_train_head_vocab, inspect_hf_train_head_vocab};
use head_vocab::{gguf_vocab_len, hf_vocab_size};

const MAX_META_JSON_BYTES: usize = 16 << 20;
const SAMPLE_BYTES: usize = 4096;
/// Hard cap on layer counts accepted from untrusted HF/GGUF headers before per-layer allocation
/// (matches `gguf/nemotron_h.rs` & `serve/paged/estimate.rs`).
pub const MAX_TRAIN_HEADER_LAYERS: usize = 4096;

fn parse_bounded_layer_count(source: &str, raw: Option<u64>) -> Result<usize> {
    match raw {
        None => Ok(0),
        Some(n) if n <= MAX_TRAIN_HEADER_LAYERS as u64 => Ok(n as usize),
        Some(n) => Err(Error::Format(format!("{source} {n} exceeds maximum supported {MAX_TRAIN_HEADER_LAYERS}"))),
    }
}

/// Pre-mapping training topology facts extracted from bounded model headers only (zero `mmap`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainHeaderTopology {
    pub model_arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_intermediate_size: usize,
    pub hc_count: usize,
    pub selective_supported: bool,
    pub sac_supported: bool,
    pub memory_spec: Option<TrainingMemorySpec>,
}

impl TrainHeaderTopology {
    fn unsupported(
        model_arch: String, num_layers: usize, hidden_size: usize, vocab_size: usize,
        max_intermediate_size: usize, hc_count: usize,
    ) -> Self {
        Self {
            model_arch, num_layers, hidden_size, vocab_size, max_intermediate_size, hc_count,
            selective_supported: false, sac_supported: false, memory_spec: None,
        }
    }
}

fn json_usize(obj: &Json, key: &str) -> Option<usize> {
    obj.get(key).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok())
}

fn gguf_val<'a>(md: &'a [(String, GgufValue)], key: &str) -> Option<&'a GgufValue> {
    md.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn gguf_str<'a>(md: &'a [(String, GgufValue)], key: &str) -> Option<&'a str> {
    gguf_val(md, key).and_then(|v| v.as_str())
}

fn gguf_usize(md: &[(String, GgufValue)], key: &str) -> Option<usize> {
    gguf_val(md, key).and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok())
}

fn gguf_max_usize(md: &[(String, GgufValue)], key: &str) -> usize {
    match gguf_val(md, key) {
        Some(v) if v.as_array().is_some() => v
            .as_array()
            .and_then(|a| a.to_u64s())
            .and_then(|us| us.into_iter().max())
            .and_then(|u| usize::try_from(u).ok())
            .unwrap_or(0),
        Some(v) => v.as_u64().and_then(|u| usize::try_from(u).ok()).unwrap_or(0),
        None => 0,
    }
}

fn gguf_bool(md: &[(String, GgufValue)], key: &str) -> Option<bool> {
    gguf_val(md, key).and_then(|v| match v {
        GgufValue::Bool(b) => Some(*b),
        _ => None,
    })
}

fn gguf_activation_dtype_bytes(tensors: &[crate::gguf::TensorInfo]) -> usize {
    tensors
        .iter()
        .find(|t| t.name == EMBED_NAME)
        .and_then(|t| t.ty.dtype())
        .unwrap_or(crate::Dtype::F32)
        .size()
        .max(1)
}

fn hf_text_config(cfg: &Json) -> &Json {
    cfg.get("text_config").filter(|v| v.as_object().is_some()).unwrap_or(cfg)
}

fn hf_model_arch(cfg: &Json, text: &Json) -> String {
    let root_mt = cfg.get("model_type").and_then(Json::as_str).unwrap_or("");
    text.get("model_type").and_then(Json::as_str).unwrap_or(root_mt).to_ascii_lowercase()
}

fn parse_hf_train_topology(dir: &Path, cfg_root: &Json, offload_active: bool) -> Result<TrainHeaderTopology> {
    let text = hf_text_config(cfg_root);
    let mt = hf_model_arch(cfg_root, text);
    let raw_layers = text
        .get("num_hidden_layers")
        .and_then(Json::as_u64)
        .or_else(|| cfg_root.get("num_hidden_layers").and_then(Json::as_u64));
    let num_layers = parse_bounded_layer_count("config.json: num_hidden_layers", raw_layers)?;
    let hidden_size = json_usize(text, "hidden_size").or_else(|| json_usize(cfg_root, "hidden_size")).unwrap_or(0);
    let vocab_size = hf_vocab_size(cfg_root, text);
    let max_intermediate_size = json_usize(text, "intermediate_size")
        .or_else(|| json_usize(cfg_root, "intermediate_size"))
        .unwrap_or(0)
        .max(
            json_usize(text, "moe_intermediate_size")
                .or_else(|| json_usize(text, "expert_intermediate_size"))
                .unwrap_or(0),
        );
    let act_dt = match text
        .get("torch_dtype")
        .or_else(|| cfg_root.get("torch_dtype"))
        .and_then(Json::as_str)
    {
        Some("float32" | "f32") => 4,
        _ => 2,
    };

    if num_layers == 0 || hidden_size == 0 || offload_active {
        return Ok(TrainHeaderTopology::unsupported(mt, num_layers, hidden_size, vocab_size, max_intermediate_size, 1));
    }

    if matches!(mt.as_str(), "llama" | "qwen2" | "qwen3") {
        let has_moe = json_usize(text, "num_experts").is_some_and(|n| n > 0)
            || json_usize(text, "num_local_experts").is_some_and(|n| n > 0)
            || json_usize(text, "n_routed_experts").is_some_and(|n| n > 0)
            || json_usize(text, "num_experts_per_tok").is_some_and(|n| n > 0)
            || text.get("enable_moe_block").and_then(Json::as_bool).unwrap_or(false);
        let has_hybrid = text.get("hybrid_override_pattern").is_some()
            || text.get("layer_types").and_then(Json::as_array).is_some_and(|arr| {
                arr.iter().any(|v| v.as_str().is_some_and(|s| s.contains("linear") || s.contains("mamba") || s.contains("conv")))
            });
        let has_gate = text.get("attn_output_gate").and_then(Json::as_bool).unwrap_or(false)
            || text.get("attn_temp_scale").is_some()
            || json_usize(text, "hidden_size_per_layer_input").is_some_and(|n| n > 0);
        if has_moe || has_hybrid || has_gate {
            return Ok(TrainHeaderTopology::unsupported(mt, num_layers, hidden_size, vocab_size, max_intermediate_size, 1));
        }
        let num_heads = json_usize(text, "num_attention_heads").unwrap_or(1).max(1);
        let num_kv_heads = json_usize(text, "num_key_value_heads").unwrap_or(num_heads).max(1);
        let head_dim = json_usize(text, "head_dim").unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let intermediate = json_usize(text, "intermediate_size").unwrap_or(hidden_size.saturating_mul(4));
        let swa_w = json_usize(text, "sliding_window").unwrap_or(0);
        let layers = (0..num_layers)
            .map(|i| SelectiveLayerGeometry {
                physical_idx: i, is_swa: swa_w > 0, head_dim, num_heads, num_kv_heads,
                sliding_window: swa_w, dense_intermediate: intermediate, moe_intermediate: 0, moe_top_k: 0,
            })
            .collect();
        let (eff_act_dt, sac_root_widths) =
            super::sac_roots::resolve_hf_sac_root_widths(dir, num_layers, act_dt)?;
        return Ok(TrainHeaderTopology {
            model_arch: mt, num_layers, hidden_size, vocab_size, max_intermediate_size: intermediate,
            hc_count: 1, selective_supported: true, sac_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size, vocab_size, activation_dtype_bytes: eff_act_dt, layers, sac_root_widths,
            }),
        });
    }

    if matches!(mt.as_str(), "gemma4" | "gemma4_text") {
        let d_ple = json_usize(text, "hidden_size_per_layer_input").unwrap_or(0);
        let shared_kv = json_usize(text, "num_kv_shared_layers").unwrap_or(0);
        if d_ple > 0 || shared_kv > 0 {
            return Ok(TrainHeaderTopology::unsupported(mt, num_layers, hidden_size, vocab_size, max_intermediate_size, 1));
        }
        let num_heads = json_usize(text, "num_attention_heads").unwrap_or(1).max(1);
        let swa_kv = json_usize(text, "num_key_value_heads").unwrap_or(num_heads).max(1);
        let attention_k_eq_v = text
            .get("attention_k_eq_v")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let num_global_kv = json_usize(text, "num_global_key_value_heads").filter(|&n| n > 0);
        let glo_kv = if attention_k_eq_v {
            num_global_kv.unwrap_or(swa_kv)
        } else {
            swa_kv
        };
        let swa_hd = json_usize(text, "head_dim").unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let glo_hd = json_usize(text, "global_head_dim")
            .or_else(|| json_usize(cfg_root, "global_head_dim"))
            .unwrap_or(512);
        let swa_w = json_usize(text, "sliding_window").unwrap_or(512);
        let dense_inter = json_usize(text, "intermediate_size").unwrap_or(hidden_size.saturating_mul(4));
        let has_moe = text
            .get("enable_moe_block")
            .and_then(Json::as_bool)
            .unwrap_or(false)
            || json_usize(text, "num_experts").is_some_and(|n| n > 0);
        let moe_inter = if has_moe {
            json_usize(text, "moe_intermediate_size")
                .or_else(|| json_usize(text, "expert_intermediate_size"))
                .unwrap_or(0)
        } else {
            0
        };
        let moe_top_k = if has_moe {
            json_usize(text, "top_k_experts")
                .or_else(|| json_usize(text, "num_experts_per_tok"))
                .unwrap_or(0)
        } else {
            0
        };
        // Mirror `gemma4/safetensors.rs:209-237`: default 5:1 sliding:full, last layer always full_attention.
        let mut is_swa_vec: Vec<bool> = match text.get("layer_types").filter(|v| !v.is_null()) {
            None => (0..num_layers)
                .map(|i| !((i + 1).is_multiple_of(6)))
                .collect(),
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| Error::Format("config.json: layer_types is not an array".into()))?;
                if arr.len() != num_layers {
                    return Err(Error::Format(format!(
                        "config.json: layer_types has {} entries, need {num_layers}",
                        arr.len()
                    )));
                }
                let mut out = Vec::with_capacity(num_layers);
                for x in arr {
                    let lt = x
                        .as_str()
                        .ok_or_else(|| Error::Format("config.json: layer_types entry is not a string".into()))?;
                    if lt != "sliding_attention" && lt != "full_attention" {
                        return Err(Error::Unsupported(format!(
                            "Gemma 4 layer_types entry {lt:?} is not supported"
                        )));
                    }
                    out.push(lt == "sliding_attention");
                }
                out
            }
        };
        if let Some(last) = is_swa_vec.last_mut() {
            *last = false;
        }
        if is_swa_vec.iter().any(|&s| s) && swa_w == 0 {
            return Err(Error::Format(
                "config.json: sliding_window must be >= 1 when sliding_attention layers are active".into(),
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for (i, &is_swa) in is_swa_vec.iter().enumerate() {
            layers.push(SelectiveLayerGeometry {
                physical_idx: i,
                is_swa,
                head_dim: if is_swa { swa_hd } else { glo_hd },
                num_heads,
                num_kv_heads: if is_swa { swa_kv } else { glo_kv },
                sliding_window: if is_swa { swa_w } else { 0 },
                dense_intermediate: dense_inter,
                moe_intermediate: moe_inter,
                moe_top_k,
            });
        }
        return Ok(TrainHeaderTopology {
            model_arch: mt, num_layers, hidden_size, vocab_size,
            max_intermediate_size: dense_inter.max(moe_inter), hc_count: 1,
            selective_supported: true, sac_supported: false,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size, vocab_size, activation_dtype_bytes: act_dt, layers, sac_root_widths: Vec::new(),
            }),
        });
    }

    Ok(TrainHeaderTopology::unsupported(mt, num_layers, hidden_size, vocab_size, max_intermediate_size, 1))
}

fn parse_gguf_train_topology(path: &Path, offload_active: bool) -> Result<TrainHeaderTopology> {
    let h = crate::gguf::parse_header_from_file(path)?;
    let md = &h.metadata;
    let arch = gguf_str(md, ARCHITECTURE)
        .unwrap_or("")
        .to_ascii_lowercase();
    let num_layers = parse_bounded_layer_count(
        &format!("GGUF metadata: {arch}.block_count"),
        gguf_val(md, &format!("{arch}.block_count")).and_then(|v| v.as_u64()),
    )?;
    let hidden_size = gguf_usize(md, &format!("{arch}.embedding_length")).unwrap_or(0);
    let vocab_size = gguf_vocab_len(md, &arch);
    let max_intermediate_size = gguf_max_usize(md, &format!("{arch}.feed_forward_length"))
        .max(gguf_max_usize(md, &format!("{arch}.expert_feed_forward_length")));
    let hc_count = if arch == "qwen4exp" {
        gguf_usize(md, &format!("{arch}.hyper_connection.count")).unwrap_or(1)
    } else {
        1
    };
    if num_layers == 0 || hidden_size == 0 || offload_active {
        return Ok(TrainHeaderTopology::unsupported(arch, num_layers, hidden_size, vocab_size, max_intermediate_size, hc_count));
    }

    if matches!(arch.as_str(), "llama" | "qwen2" | "qwen3") {
        let split_count = validate_gguf_split_meta(path, md, h.tensors.is_empty())?;
        let split_header = if split_count > 1 {
            crate::gguf::read_split_tensor_header(path).ok()
        } else {
            None
        };
        let tensors = split_header
            .as_ref()
            .map_or(h.tensors.as_slice(), |header| header.tensors.as_slice());
        let has_moe = gguf_usize(md, &format!("{arch}.expert_count")).is_some_and(|n| n > 0);
        let has_gate = gguf_bool(md, &format!("{arch}.attention.output_gate")).unwrap_or(false)
            || gguf_val(md, &format!("{arch}.attention.temperature_scale")).is_some();
        let has_hybrid = gguf_usize(md, &format!("{arch}.ssm.conv_kernel")).is_some()
            || gguf_usize(md, &format!("{arch}.full_attention_interval")).is_some();
        let has_bad_tensor = tensors.iter().any(|t| {
            let n = t.name.as_str();
            n.contains("ffn_gate_inp") || n.contains("_exps.") || n.contains(".experts.")
                || n.contains("ssm_") || n.contains("linear_attn")
                || n.contains("attn_gate") || n.contains("attn_q_gate")
                || n.contains("per_layer_")
        });
        if has_moe || has_gate || has_hybrid || has_bad_tensor {
            return Ok(TrainHeaderTopology::unsupported(arch, num_layers, hidden_size, vocab_size, max_intermediate_size, hc_count));
        }
        let act_dt = gguf_activation_dtype_bytes(tensors);
        let num_heads = gguf_usize(md, &format!("{arch}.attention.head_count")).unwrap_or(1).max(1);
        let num_kv_heads = gguf_usize(md, &format!("{arch}.attention.head_count_kv")).unwrap_or(num_heads).max(1);
        let head_dim = gguf_usize(md, &format!("{arch}.attention.key_length")).unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let intermediate = gguf_usize(md, &format!("{arch}.feed_forward_length")).unwrap_or(hidden_size.saturating_mul(4));
        let swa_w = gguf_usize(md, &format!("{arch}.attention.sliding_window")).unwrap_or(0);
        let layers = (0..num_layers)
            .map(|i| SelectiveLayerGeometry {
                physical_idx: i, is_swa: swa_w > 0, head_dim, num_heads, num_kv_heads,
                sliding_window: swa_w, dense_intermediate: intermediate, moe_intermediate: 0, moe_top_k: 0,
            })
            .collect();
        let sac_root_widths =
            super::sac_roots::resolve_gguf_sac_root_widths(num_layers, act_dt);
        return Ok(TrainHeaderTopology {
            model_arch: arch, num_layers, hidden_size, vocab_size, max_intermediate_size: intermediate,
            hc_count, selective_supported: true, sac_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size, vocab_size, activation_dtype_bytes: act_dt, layers, sac_root_widths,
            }),
        });
    }

    if arch == "gemma4" {
        let act_dt = gguf_activation_dtype_bytes(&h.tensors);
        let d_ple = gguf_usize(md, "gemma4.embedding_length_per_layer_input").unwrap_or(0);
        let shared_kv = gguf_usize(md, "gemma4.attention.shared_kv_layers").unwrap_or(0);
        if d_ple > 0 || shared_kv > 0 {
            return Ok(TrainHeaderTopology::unsupported(arch, num_layers, hidden_size, vocab_size, max_intermediate_size, hc_count));
        }
        let num_heads = gguf_usize(md, "gemma4.attention.head_count").unwrap_or(1).max(1);
        let glo_hd = gguf_usize(md, "gemma4.attention.key_length")
            .unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let swa_hd = gguf_usize(md, "gemma4.attention.key_length_swa").unwrap_or(glo_hd);
        let swa_w = gguf_usize(md, "gemma4.attention.sliding_window").unwrap_or(0);

        // Mirror `gguf/gemma4.rs:52-81`: per-layer integer array or scalar `gemma4.feed_forward_length`.
        let dense_inter_per_layer: Vec<usize> = match gguf_val(md, "gemma4.feed_forward_length") {
            None => vec![hidden_size.saturating_mul(4); num_layers],
            Some(v) if v.as_array().is_some() => {
                let raw = v
                    .as_array()
                    .and_then(|a| a.to_u64s())
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.feed_forward_length must be a non-negative integer array".into()))?;
                if raw.len() != num_layers {
                    return Err(Error::Format(format!(
                        "GGUF metadata: gemma4.feed_forward_length has {} entries, need {num_layers}",
                        raw.len()
                    )));
                }
                raw.iter()
                    .map(|&x| {
                        usize::try_from(x)
                            .ok()
                            .filter(|&w| w > 0)
                            .ok_or_else(|| Error::Format("GGUF metadata: gemma4.feed_forward_length entry must be positive".into()))
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(v) => {
                let f = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .filter(|&w| w > 0)
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.feed_forward_length must be a positive integer".into()))?;
                vec![f; num_layers]
            }
        };

        // Mirror `gguf/gemma4.rs:213-226`: `expert_count` / `expert_used_count` / uniform `expert_feed_forward_length`.
        let num_experts = gguf_usize(md, "gemma4.expert_count").unwrap_or(0);
        let (moe_top_k, moe_inter) = if num_experts > 0 {
            let k_used = gguf_usize(md, "gemma4.expert_used_count").unwrap_or(0);
            let eff = match gguf_val(md, "gemma4.expert_feed_forward_length") {
                None => 0,
                Some(v) if v.as_array().is_some() => {
                    let raw = v
                        .as_array()
                        .and_then(|a| a.to_u64s())
                        .ok_or_else(|| Error::Format("GGUF metadata: gemma4.expert_feed_forward_length must be a non-negative integer array".into()))?;
                    if raw.len() != num_layers {
                        return Err(Error::Format(format!(
                            "GGUF metadata: gemma4.expert_feed_forward_length has {} entries, need {num_layers}",
                            raw.len()
                        )));
                    }
                    let first = raw[0];
                    if !raw.iter().all(|&x| x == first) {
                        return Err(Error::Format(
                            "GGUF metadata: gemma4.expert_feed_forward_length array must be uniform".into(),
                        ));
                    }
                    usize::try_from(first).map_err(|_| {
                        Error::Format("GGUF metadata: gemma4.expert_feed_forward_length overflow".into())
                    })?
                }
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.expert_feed_forward_length must be a non-negative integer".into()))?,
            };
            (k_used, eff)
        } else {
            (0, 0)
        };

        // Mirror `gguf/gemma4.rs:162-184`: boolean array, scalar integer period, or default period 6.
        let is_swa_vec: Vec<bool> = match gguf_val(md, "gemma4.attention.sliding_window_pattern") {
            Some(v) if v.as_array().is_some() => {
                if let Some(bs) = v.as_array().and_then(|a| a.as_bools()) {
                    if bs.len() < num_layers {
                        return Err(Error::Format(format!(
                            "GGUF metadata: gemma4.attention.sliding_window_pattern has {} entries, need {num_layers}",
                            bs.len()
                        )));
                    }
                    bs[..num_layers].to_vec()
                } else if let Some(us) = v.as_array().and_then(|a| a.to_u64s()) {
                    if us.len() < num_layers {
                        return Err(Error::Format(format!(
                            "GGUF metadata: gemma4.attention.sliding_window_pattern has {} entries, need {num_layers}",
                            us.len()
                        )));
                    }
                    us[..num_layers].iter().map(|&u| u != 0).collect()
                } else {
                    return Err(Error::Format(
                        "GGUF metadata: gemma4.attention.sliding_window_pattern must be a boolean array or integer period".into(),
                    ));
                }
            }
            Some(v) => {
                let p = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.attention.sliding_window_pattern must be a boolean array or non-negative integer".into()))?;
                reference::muse::swa_pattern_from_period(num_layers, p)
            }
            None => reference::muse::swa_pattern_from_period(num_layers, 6),
        };
        if is_swa_vec.iter().any(|&s| s) && swa_w == 0 {
            return Err(Error::Format(
                "GGUF metadata: gemma4.attention.sliding_window must be >= 1 when SWA layers are active".into(),
            ));
        }

        // Mirror `gguf/gemma4.rs:83-113`: scalar or any non-negative integer array `head_count_kv`.
        let kv_per_layer: Vec<usize> = match gguf_val(md, "gemma4.attention.head_count_kv") {
            None => vec![num_heads; num_layers],
            Some(v) if v.as_array().is_some() => {
                let raw = v
                    .as_array()
                    .and_then(|a| a.to_u64s())
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.attention.head_count_kv must be a non-negative integer array".into()))?;
                if raw.len() < num_layers {
                    return Err(Error::Format(format!(
                        "GGUF metadata: gemma4.attention.head_count_kv has {} entries, need {num_layers}",
                        raw.len()
                    )));
                }
                raw[..num_layers]
                    .iter()
                    .map(|&x| {
                        usize::try_from(x)
                            .ok()
                            .filter(|&k| k > 0)
                            .ok_or_else(|| Error::Format("GGUF metadata: gemma4.attention.head_count_kv entry must be positive".into()))
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(v) => {
                let hkv = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .filter(|&k| k > 0)
                    .ok_or_else(|| Error::Format("GGUF metadata: gemma4.attention.head_count_kv must be a positive integer or array".into()))?;
                vec![hkv; num_layers]
            }
        };

        let max_dense = dense_inter_per_layer.iter().copied().max().unwrap_or(0);
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let is_swa = is_swa_vec[i];
            layers.push(SelectiveLayerGeometry {
                physical_idx: i,
                is_swa,
                head_dim: if is_swa { swa_hd } else { glo_hd },
                num_heads,
                num_kv_heads: kv_per_layer[i],
                sliding_window: if is_swa { swa_w } else { 0 },
                dense_intermediate: dense_inter_per_layer[i],
                moe_intermediate: moe_inter,
                moe_top_k,
            });
        }
        return Ok(TrainHeaderTopology {
            model_arch: arch, num_layers, hidden_size, vocab_size,
            max_intermediate_size: max_dense.max(moe_inter), hc_count,
            selective_supported: true, sac_supported: false,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size, vocab_size, activation_dtype_bytes: act_dt, layers, sac_root_widths: Vec::new(),
            }),
        });
    }

    Ok(TrainHeaderTopology::unsupported(arch, num_layers, hidden_size, vocab_size, max_intermediate_size, hc_count))
}

/// Inspect model topology using bounded header-only reads (zero `mmap`, zero GPU allocation).
pub fn inspect_train_header(path: &Path, offload_active: bool) -> Result<TrainHeaderTopology> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        return parse_gguf_train_topology(path, offload_active);
    }
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    parse_hf_train_topology(dir, &read_hf_train_config(dir)?, offload_active)
}

fn read_hf_train_config(path: &Path) -> Result<Json> {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let cfg_path = dir.join(CONFIG_FILE);
    let bytes = read_regular_bounded_optional(&cfg_path, MAX_META_JSON_BYTES)?.ok_or_else(|| {
        Error::Io(format!("{}: missing config.json", cfg_path.display()))
    })?;
    crate::json::parse_bytes(&bytes)
        .map_err(|e| Error::Format(format!("{}: invalid JSON: {e}", cfg_path.display())))
}

fn open_regular_nonblock(path: &Path) -> Result<File> {
    let file = open_read_nonblock(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let fmd = file.metadata().map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if !fmd.is_file() {
        return Err(Error::InvalidArgument(format!("{} is not a regular file", path.display())));
    }
    Ok(file)
}

#[allow(clippy::too_many_arguments)]
fn hash_file_prefix_and_4k_samples(
    h: &mut Sha256,
    file: &mut File,
    path: &Path,
    file_len: u64,
    header_len: u64,
    max_prefix_read: u64,
    first_sample: Option<(u64, usize)>,
    last_sample: Option<(u64, usize)>,
) -> Result<()> {
    h.update_u64_le(file_len);
    h.update_u64_le(header_len);
    file.seek(SeekFrom::Start(0))
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let mut rem = header_len.min(max_prefix_read);
    let mut buf = [0u8; 8192];
    while rem > 0 {
        let take = rem.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..take])
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        h.update(&buf[..take]);
        rem -= take as u64;
    }
    for sample in [first_sample, last_sample] {
        match sample {
            Some((off, len)) => {
                let take = len.min(SAMPLE_BYTES);
                h.update(&[1u8]);
                h.update_u64_le(off);
                h.update_u64_le(take as u64);
                let mut sbuf = vec![0u8; take];
                read_exact_at(file, &mut sbuf, off)
                    .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
                h.update(&sbuf);
            }
            None => h.update(&[0u8]),
        }
    }
    Ok(())
}

/// Deterministic SHA-256 over bounded model headers and 4 KiB outermost tensor samples
/// (zero full-file weight scan, zero `mmap`). Used in Mode-A training profile keys.
pub fn hash_model_header_and_samples_sha256(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.train-model-header-sample.v1");
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        h.update_len_prefixed(b"GGUF");
        let mut f0 = open_regular_nonblock(path)?;
        let (head0, len0) = crate::gguf::parse_header_from_open_file(&mut f0, path)?;
        let split_count = validate_gguf_split_meta(path, &head0.metadata, head0.tensors.is_empty())?;
        h.update_u64_le(split_count as u64);
        type SampleBounds = (Option<(u64, usize)>, Option<(u64, usize)>);
        let sample_bounds = |head: &crate::gguf::Header| -> SampleBounds {
            let mut first = None;
            let mut last = None;
            for t in &head.tensors {
                if t.nbytes > 0 {
                    let off = (head.data_start as u64).saturating_add(t.offset as u64);
                    if first.is_none() {
                        first = Some((off, t.nbytes));
                    }
                    last = Some((off, t.nbytes));
                }
            }
            (first, last)
        };
        let (f_s, l_s) = sample_bounds(&head0);
        let gguf_cap = crate::gguf::MAX_GGUF_HEADER_BYTES as u64;
        hash_file_prefix_and_4k_samples(&mut h, &mut f0, path, len0, head0.data_start as u64, gguf_cap, f_s, l_s)?;
        if split_count > 1 {
            let (dir, stem, ext) = parse_gguf_split_shard1_parts(path, split_count)?;
            for idx in 2..=split_count {
                let sib = dir.join(format!("{stem}-{idx:05}-of-{split_count:05}.{ext}"));
                let mut fs = open_regular_nonblock(&sib)?;
                let (hs, lens) = crate::gguf::parse_header_from_open_file(&mut fs, &sib)?;
                let (fs1, ls1) = sample_bounds(&hs);
                hash_file_prefix_and_4k_samples(&mut h, &mut fs, &sib, lens, hs.data_start as u64, gguf_cap, fs1, ls1)?;
            }
        }
        return Ok(h.finalize_hex());
    }

    h.update_len_prefixed(b"SafeTensors");
    let is_dir = path.is_dir();
    let dir = if is_dir { path } else { path.parent().unwrap_or_else(|| Path::new(".")) };
    let cfg_bytes = read_regular_bounded_optional(&dir.join(CONFIG_FILE), MAX_META_JSON_BYTES)?
        .ok_or_else(|| Error::Format(format!("{}: missing config.json", dir.display())))?;
    h.update_len_prefixed(&cfg_bytes);
    let shards = if is_dir { discover_safetensors_shards(dir)? } else { vec![path.to_path_buf()] };
    h.update_u64_le(shards.len() as u64);
    for shard in &shards {
        let mut f = open_regular_nonblock(shard)?;
        let len = f.metadata().map_err(|e| Error::Io(format!("{}: {e}", shard.display())))?.len();
        let (data_start, tensors, _) = crate::safetensors::parse_header_from_fd(&mut f, shard)?;
        let mut first = None;
        let mut last = None;
        for t in &tensors {
            if t.end > t.begin {
                let off = (data_start as u64).saturating_add(t.begin as u64);
                let nbytes = t.end - t.begin;
                if first.is_none() {
                    first = Some((off, nbytes));
                }
                last = Some((off, nbytes));
            }
        }
        hash_file_prefix_and_4k_samples(&mut h, &mut f, shard, len, data_start as u64, data_start as u64, first, last)?;
    }
    Ok(h.finalize_hex())
}
