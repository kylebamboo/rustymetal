//! Bounded header-only training topology inspection and SHA-256 model sampling for Slice T3
//! (pre-mapping `--checkpoint-layers` / `--autotune` / `--preflight-only --resume` and Mode-A
//! profile cache keys). Strictly regular-file bounded reads — zero `mmap`, zero GPU allocation.

use crate::preflight::autotune::gguf_headers::{
    parse_gguf_split_shard1_parts, validate_gguf_split_meta,
};
use crate::preflight::autotune::headers::{
    discover_safetensors_shards, read_regular_bounded_optional,
};
use crate::gguf::{ArrayValue, Value as GgufValue};
use crate::json::Json;
use crate::lora::TrainingMemorySpec;
use crate::nn::SelectiveLayerGeometry;
use crate::sha256::Sha256;
use crate::{Error, Result};
use kernels::metal::sys::{O_NOFOLLOW, O_NONBLOCK};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

const MAX_META_JSON_BYTES: usize = 16 << 20;
const SAMPLE_BYTES: usize = 4096;

/// Pre-mapping training topology facts extracted from bounded model headers only (zero `mmap`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainHeaderTopology {
    pub model_arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub selective_supported: bool,
    pub memory_spec: Option<TrainingMemorySpec>,
}

fn json_usize(obj: &Json, key: &str) -> Option<usize> {
    obj.get(key)
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn gguf_str<'a>(md: &'a [(String, GgufValue)], key: &str) -> Option<&'a str> {
    md.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str())
}

fn gguf_usize(md: &[(String, GgufValue)], key: &str) -> Option<usize> {
    md.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
}

fn gguf_bool(md: &[(String, GgufValue)], key: &str) -> Option<bool> {
    md.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
        GgufValue::Bool(b) => Some(*b),
        _ => None,
    })
}

fn gguf_vocab_len(md: &[(String, GgufValue)], arch: &str) -> usize {
    if let Some(n) = gguf_usize(md, &format!("{arch}.vocab_size")) {
        return n;
    }
    md.iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .and_then(|(_, v)| match v {
            GgufValue::Array(ArrayValue::String(vs)) => Some(vs.len()),
            _ => None,
        })
        .unwrap_or(0)
}

fn parse_hf_train_topology(cfg_root: &Json, offload_active: bool) -> Result<TrainHeaderTopology> {
    let text = cfg_root
        .get("text_config")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(cfg_root);
    let root_mt = cfg_root
        .get("model_type")
        .and_then(Json::as_str)
        .unwrap_or("");
    let mt = text
        .get("model_type")
        .and_then(Json::as_str)
        .unwrap_or(root_mt)
        .to_ascii_lowercase();
    let num_layers = json_usize(text, "num_hidden_layers")
        .or_else(|| json_usize(cfg_root, "num_hidden_layers"))
        .unwrap_or(0);
    let hidden_size = json_usize(text, "hidden_size")
        .or_else(|| json_usize(cfg_root, "hidden_size"))
        .unwrap_or(0);
    let vocab_size = json_usize(text, "vocab_size")
        .or_else(|| json_usize(cfg_root, "vocab_size"))
        .unwrap_or(0);
    let act_dt = match text
        .get("torch_dtype")
        .or_else(|| cfg_root.get("torch_dtype"))
        .and_then(Json::as_str)
    {
        Some("float32" | "f32") => 4,
        _ => 2,
    };

    if num_layers == 0 || hidden_size == 0 || offload_active {
        return Ok(TrainHeaderTopology {
            model_arch: mt,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: false,
            memory_spec: None,
        });
    }

    if matches!(mt.as_str(), "llama" | "qwen2" | "qwen3") {
        let has_moe = json_usize(text, "num_experts").is_some_and(|n| n > 0)
            || json_usize(text, "num_local_experts").is_some_and(|n| n > 0)
            || json_usize(text, "n_routed_experts").is_some_and(|n| n > 0);
        let has_hybrid = text.get("hybrid_override_pattern").is_some()
            || text
                .get("layer_types")
                .and_then(Json::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|v| {
                        v.as_str()
                            .is_some_and(|s| s.contains("linear") || s.contains("mamba") || s.contains("conv"))
                    })
                });
        let has_gate = text
            .get("attn_output_gate")
            .and_then(Json::as_bool)
            .unwrap_or(false)
            || text.get("attn_temp_scale").is_some();
        if has_moe || has_hybrid || has_gate {
            return Ok(TrainHeaderTopology {
                model_arch: mt,
                num_layers,
                hidden_size,
                vocab_size,
                selective_supported: false,
                memory_spec: None,
            });
        }
        let num_heads = json_usize(text, "num_attention_heads").unwrap_or(1).max(1);
        let num_kv_heads = json_usize(text, "num_key_value_heads").unwrap_or(num_heads).max(1);
        let head_dim = json_usize(text, "head_dim").unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let intermediate = json_usize(text, "intermediate_size").unwrap_or(hidden_size.saturating_mul(4));
        let swa_w = json_usize(text, "sliding_window").unwrap_or(0);
        let layers = (0..num_layers)
            .map(|i| SelectiveLayerGeometry {
                physical_idx: i,
                is_swa: swa_w > 0,
                head_dim,
                num_heads,
                num_kv_heads,
                sliding_window: swa_w,
                dense_intermediate: intermediate,
                moe_intermediate: 0,
                moe_top_k: 0,
            })
            .collect();
        return Ok(TrainHeaderTopology {
            model_arch: mt,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size,
                vocab_size,
                activation_dtype_bytes: act_dt,
                layers,
            }),
        });
    }

    if matches!(mt.as_str(), "gemma4" | "gemma4_text") {
        let d_ple = json_usize(text, "hidden_size_per_layer_input").unwrap_or(0);
        let shared_kv = json_usize(text, "num_kv_shared_layers").unwrap_or(0);
        if d_ple > 0 || shared_kv > 0 {
            return Ok(TrainHeaderTopology {
                model_arch: mt,
                num_layers,
                hidden_size,
                vocab_size,
                selective_supported: false,
                memory_spec: None,
            });
        }
        let num_heads = json_usize(text, "num_attention_heads").unwrap_or(1).max(1);
        let swa_kv = json_usize(text, "num_key_value_heads").unwrap_or(num_heads).max(1);
        let glo_kv = json_usize(text, "num_global_key_value_heads").unwrap_or(swa_kv).max(1);
        let swa_hd = json_usize(text, "head_dim").unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let glo_hd = json_usize(text, "global_head_dim").unwrap_or(swa_hd);
        let swa_w = json_usize(text, "sliding_window").unwrap_or(0);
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
        let layer_types = text.get("layer_types").and_then(Json::as_array);
        let pattern = json_usize(text, "sliding_window_pattern").unwrap_or(6).max(1);
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let is_swa = if let Some(arr) = layer_types {
                arr.get(i)
                    .and_then(Json::as_str)
                    .is_some_and(|s| s == "sliding_attention")
                    && swa_w > 0
            } else {
                swa_w > 0 && !((i + 1).is_multiple_of(pattern))
            };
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
            model_arch: mt,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size,
                vocab_size,
                activation_dtype_bytes: act_dt,
                layers,
            }),
        });
    }

    Ok(TrainHeaderTopology {
        model_arch: mt,
        num_layers,
        hidden_size,
        vocab_size,
        selective_supported: false,
        memory_spec: None,
    })
}

fn parse_gguf_train_topology(path: &Path, offload_active: bool) -> Result<TrainHeaderTopology> {
    let h = crate::gguf::parse_header_from_file(path)?;
    let md = &h.metadata;
    let arch = gguf_str(md, "general.architecture")
        .unwrap_or("")
        .to_ascii_lowercase();
    let num_layers = gguf_usize(md, &format!("{arch}.block_count")).unwrap_or(0);
    let hidden_size = gguf_usize(md, &format!("{arch}.embedding_length")).unwrap_or(0);
    let vocab_size = gguf_vocab_len(md, &arch);
    if num_layers == 0 || hidden_size == 0 || offload_active {
        return Ok(TrainHeaderTopology {
            model_arch: arch,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: false,
            memory_spec: None,
        });
    }

    if matches!(arch.as_str(), "llama" | "qwen2" | "qwen3") {
        let has_moe = gguf_usize(md, &format!("{arch}.expert_count")).is_some_and(|n| n > 0);
        let has_gate = gguf_bool(md, &format!("{arch}.attention.output_gate")).unwrap_or(false);
        let has_hybrid = gguf_usize(md, &format!("{arch}.ssm.conv_kernel")).is_some()
            || gguf_usize(md, &format!("{arch}.full_attention_interval")).is_some();
        if has_moe || has_gate || has_hybrid {
            return Ok(TrainHeaderTopology {
                model_arch: arch,
                num_layers,
                hidden_size,
                vocab_size,
                selective_supported: false,
                memory_spec: None,
            });
        }
        let num_heads = gguf_usize(md, &format!("{arch}.attention.head_count")).unwrap_or(1).max(1);
        let num_kv_heads = gguf_usize(md, &format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_heads)
            .max(1);
        let head_dim = gguf_usize(md, &format!("{arch}.attention.key_length"))
            .unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let intermediate = gguf_usize(md, &format!("{arch}.feed_forward_length"))
            .unwrap_or(hidden_size.saturating_mul(4));
        let swa_w = gguf_usize(md, &format!("{arch}.attention.sliding_window")).unwrap_or(0);
        let layers = (0..num_layers)
            .map(|i| SelectiveLayerGeometry {
                physical_idx: i,
                is_swa: swa_w > 0,
                head_dim,
                num_heads,
                num_kv_heads,
                sliding_window: swa_w,
                dense_intermediate: intermediate,
                moe_intermediate: 0,
                moe_top_k: 0,
            })
            .collect();
        return Ok(TrainHeaderTopology {
            model_arch: arch,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size,
                vocab_size,
                activation_dtype_bytes: 2,
                layers,
            }),
        });
    }

    if arch == "gemma4" {
        let d_ple = gguf_usize(md, "gemma4.embedding_length_per_layer_input").unwrap_or(0);
        let shared_kv = gguf_usize(md, "gemma4.attention.shared_kv_layers").unwrap_or(0);
        if d_ple > 0 || shared_kv > 0 {
            return Ok(TrainHeaderTopology {
                model_arch: arch,
                num_layers,
                hidden_size,
                vocab_size,
                selective_supported: false,
                memory_spec: None,
            });
        }
        let num_heads = gguf_usize(md, "gemma4.attention.head_count").unwrap_or(1).max(1);
        let swa_kv_default = gguf_usize(md, "gemma4.attention.head_count_kv")
            .unwrap_or(num_heads)
            .max(1);
        let swa_hd = gguf_usize(md, "gemma4.attention.key_length_swa")
            .or_else(|| gguf_usize(md, "gemma4.attention.key_length"))
            .unwrap_or_else(|| (hidden_size / num_heads).max(1));
        let glo_hd = gguf_usize(md, "gemma4.attention.key_length")
            .unwrap_or(swa_hd);
        let swa_w = gguf_usize(md, "gemma4.attention.sliding_window").unwrap_or(0);
        let dense_inter = gguf_usize(md, "gemma4.feed_forward_length")
            .unwrap_or(hidden_size.saturating_mul(4));
        let moe_inter = gguf_usize(md, "gemma4.expert_feed_forward_length").unwrap_or(0);
        let moe_top_k = gguf_usize(md, "gemma4.expert_used_count").unwrap_or(0);
        let swa_pattern = md.iter().find(|(k, _)| k == "gemma4.attention.sliding_window_pattern");
        let kv_per_layer = md.iter().find(|(k, _)| k == "gemma4.attention.head_count_kv");
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let is_swa = match swa_pattern.map(|(_, v)| v) {
                Some(GgufValue::Array(ArrayValue::Bool(bs))) => bs.get(i).copied().unwrap_or(false) && swa_w > 0,
                Some(GgufValue::Array(ArrayValue::U32(us))) => us.get(i).copied().unwrap_or(0) != 0 && swa_w > 0,
                _ => swa_w > 0 && !((i + 1).is_multiple_of(6)),
            };
            let n_kv = match kv_per_layer.map(|(_, v)| v) {
                Some(GgufValue::Array(ArrayValue::U32(us))) => {
                    us.get(i).copied().map(|v| v as usize).unwrap_or(swa_kv_default).max(1)
                }
                _ => swa_kv_default,
            };
            layers.push(SelectiveLayerGeometry {
                physical_idx: i,
                is_swa,
                head_dim: if is_swa { swa_hd } else { glo_hd },
                num_heads,
                num_kv_heads: n_kv,
                sliding_window: if is_swa { swa_w } else { 0 },
                dense_intermediate: dense_inter,
                moe_intermediate: moe_inter,
                moe_top_k,
            });
        }
        return Ok(TrainHeaderTopology {
            model_arch: arch,
            num_layers,
            hidden_size,
            vocab_size,
            selective_supported: true,
            memory_spec: Some(TrainingMemorySpec {
                hidden_size,
                vocab_size,
                activation_dtype_bytes: 2,
                layers,
            }),
        });
    }

    Ok(TrainHeaderTopology {
        model_arch: arch,
        num_layers,
        hidden_size,
        vocab_size,
        selective_supported: false,
        memory_spec: None,
    })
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
    let cfg_path = dir.join("config.json");
    let bytes = read_regular_bounded_optional(&cfg_path, MAX_META_JSON_BYTES)?.ok_or_else(|| {
        Error::Io(format!("{}: missing config.json", cfg_path.display()))
    })?;
    let cfg = crate::json::parse_bytes(&bytes)
        .map_err(|e| Error::Format(format!("{}: invalid JSON: {e}", cfg_path.display())))?;
    parse_hf_train_topology(&cfg, offload_active)
}

fn open_regular_nonblock(path: &Path) -> Result<File> {
    let md = std::fs::symlink_metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err(Error::InvalidArgument(format!("{} is not a regular file", path.display())));
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let fmd = file.metadata().map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if !fmd.is_file() {
        return Err(Error::InvalidArgument(format!("{} is not a regular file", path.display())));
    }
    Ok(file)
}

fn hash_file_prefix_and_4k_samples(
    h: &mut Sha256,
    file: &mut File,
    path: &Path,
    file_len: u64,
    header_len: u64,
    first_sample: Option<(u64, usize)>,
    last_sample: Option<(u64, usize)>,
) -> Result<()> {
    h.update_u64_le(file_len);
    h.update_u64_le(header_len);
    file.seek(SeekFrom::Start(0))
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let mut rem = header_len;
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
                file.read_exact_at(&mut sbuf, off)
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
        hash_file_prefix_and_4k_samples(&mut h, &mut f0, path, len0, head0.data_start as u64, f_s, l_s)?;
        if split_count > 1 {
            let (dir, stem, ext) = parse_gguf_split_shard1_parts(path, split_count)?;
            for idx in 2..=split_count {
                let sib = dir.join(format!("{stem}-{idx:05}-of-{split_count:05}.{ext}"));
                let mut fs = open_regular_nonblock(&sib)?;
                let (hs, lens) = crate::gguf::parse_header_from_open_file(&mut fs, &sib)?;
                let (fs1, ls1) = sample_bounds(&hs);
                hash_file_prefix_and_4k_samples(&mut h, &mut fs, &sib, lens, hs.data_start as u64, fs1, ls1)?;
            }
        }
        return Ok(h.finalize_hex());
    }

    h.update_len_prefixed(b"SafeTensors");
    let is_dir = path.is_dir();
    let dir = if is_dir { path } else { path.parent().unwrap_or_else(|| Path::new(".")) };
    let cfg_bytes = read_regular_bounded_optional(&dir.join("config.json"), MAX_META_JSON_BYTES)?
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
        hash_file_prefix_and_4k_samples(&mut h, &mut f, shard, len, data_start as u64, first, last)?;
    }
    Ok(h.finalize_hex())
}
