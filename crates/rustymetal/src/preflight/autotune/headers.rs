//! Header-only safetensors and GGUF metadata parsing helpers for [`super::ModelByteInventory`].
//!
//! Strictly plain `std::fs::File` bounded reads (zero `mmap`, zero runtime GPU probes).

use super::{ModelByteInventory, RegionWeightBytes};
use crate::gguf::{GgmlType, Header as GgufHeader, Value as GgufValue};
use crate::json::Json;
use crate::preflight::{is_skipped_multimodal_safetensor, split_gguf, tensor_repacked_bytes};
use crate::{Error, Result};
use std::collections::{BTreeSet, HashSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Maximum JSON metadata file size (`config.json`, `model.safetensors.index.json`) read by
/// header-only inventory (`16 MiB`).
const MAX_META_JSON_BYTES: usize = 16 << 20;

/// Detect the architecture string of `path` using header-only file reads (zero `mmap`).
pub fn detect_model_arch(path: &Path) -> Option<String> {
    if path.is_dir() {
        let cfg = path.join("config.json");
        let bytes = read_regular_bounded(&cfg, MAX_META_JSON_BYTES).ok()?;
        let root = crate::json::parse_bytes(&bytes).ok()?;
        return extract_hf_model_type(&root);
    }
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let h = crate::gguf::parse_header_from_file(path).ok()?;
        return gguf_str(&h.metadata, "general.architecture").map(str::to_string);
    }
    None
}

pub(super) fn inventory_from_safetensors_dir(dir: &Path) -> Result<ModelByteInventory> {
    let cfg_path = dir.join("config.json");
    let cfg = match read_regular_bounded_optional(&cfg_path, MAX_META_JSON_BYTES)? {
        Some(bytes) => Some(crate::json::parse_bytes(&bytes).map_err(|e| {
            Error::Format(format!("{}: invalid JSON: {e:?}", cfg_path.display()))
        })?),
        None => None,
    };
    let shard_paths = discover_safetensors_shards(dir)?;
    inventory_from_safetensors_files(cfg.as_ref(), &shard_paths)
}

pub(super) fn inventory_from_safetensors_files(
    cfg: Option<&Json>,
    shard_paths: &[PathBuf],
) -> Result<ModelByteInventory> {
    let meta = parse_hf_config(cfg);
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut inv = ModelByteInventory {
        model_arch: meta.arch.clone(),
        num_layers: meta.logical_layers,
        num_hybrid_layers: meta.num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: meta.hybrid_state_bytes_per_slot_snapshot,
        f16_kv_bytes_per_token: meta.f16_kv_bpt,
        tq4_kv_bytes_per_token: if meta.is_mla { None } else { Some(meta.tq4_kv_bpt) },
        has_mtp: meta.has_mtp_cfg,
        is_mla: meta.is_mla,
        ..ModelByteInventory::default()
    };

    let mut pre = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut looped = RegionWeightBytes {
        cycles: meta.loop_cycles.max(1),
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut post = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut mtp = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut saw_lm_head = false;
    let mut saw_mtp_tensor = false;

    for shard in shard_paths {
        let (_, tensors, _) = crate::safetensors::parse_header_from_file(shard)?;
        for t in tensors {
            if !seen_names.insert(t.name.clone()) {
                continue;
            }
            let nbytes = t.end.saturating_sub(t.begin) as u64;
            if is_skipped_multimodal_safetensor(&t.name) {
                continue;
            }
            if crate::safetensors::is_host_only_ple_safetensor(&t.name) {
                inv.host_only_ple_bytes = inv.host_only_ple_bytes.saturating_add(nbytes);
                continue;
            }
            inv.resident_weight_bytes = inv.resident_weight_bytes.saturating_add(nbytes);

            if is_hf_embed(&t.name) {
                inv.embed_bytes = inv.embed_bytes.saturating_add(nbytes);
            } else if is_hf_lm_head(&t.name) {
                saw_lm_head = true;
                inv.lm_head_read_bytes = inv.lm_head_read_bytes.saturating_add(nbytes);
            } else if is_hf_mtp(&t.name, meta.phys_layers) {
                saw_mtp_tensor = true;
                add_tensor_to_region(&mut mtp, nbytes, is_hf_routed_expert(&t.name));
            } else {
                let is_routed = is_hf_routed_expert(&t.name);
                let target = match (meta.loop_range, extract_layer_index(&t.name)) {
                    (Some((ls, _)), Some(l)) if l < ls => &mut pre,
                    (Some((_, le)), Some(l)) if l < le => &mut looped,
                    (Some(_), Some(_)) => &mut post,
                    _ => &mut looped,
                };
                add_tensor_to_region(target, nbytes, is_routed);
            }
        }
    }

    if !saw_lm_head && inv.embed_bytes > 0 && meta.tie_embeddings.unwrap_or(true) {
        inv.tied_embeddings = true;
        inv.lm_head_read_bytes = inv.embed_bytes;
    }
    inv.has_mtp = inv.has_mtp || saw_mtp_tensor;
    if pre.resident_bytes() > 0 {
        inv.regions.push(pre);
    }
    if looped.resident_bytes() > 0 || inv.regions.is_empty() {
        inv.regions.push(looped);
    }
    if post.resident_bytes() > 0 {
        inv.regions.push(post);
    }
    if saw_mtp_tensor {
        inv.mtp_region = Some(mtp);
    }
    Ok(inv)
}

pub(super) fn inventory_from_gguf(path: &Path) -> Result<ModelByteInventory> {
    let h0 = crate::gguf::parse_header_from_file(path)?;
    let meta = parse_gguf_meta(&h0);
    let mut all_tensors = h0.tensors;

    let split_count = gguf_u64(&h0.metadata, "split.count").unwrap_or(1) as usize;
    if split_count > 1 {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if let Some((prefix, _)) = split_gguf(fname) {
            for idx in 2..=split_count {
                let sib = path.with_file_name(format!("{prefix}-{idx:05}-of-{split_count:05}.gguf"));
                match crate::gguf::parse_header_from_file(&sib) {
                    Ok(hs) => all_tensors.extend(hs.tensors),
                    Err(Error::Io(_)) if !sib.exists() => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }

    let nvfp4_bases: HashSet<String> = all_tensors
        .iter()
        .filter(|t| t.ty == GgmlType::NVFP4)
        .filter_map(|t| t.name.strip_suffix(".weight").map(str::to_string))
        .collect();

    let mut inv = ModelByteInventory {
        model_arch: meta.arch.clone(),
        num_layers: meta.logical_layers,
        num_hybrid_layers: meta.num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: meta.hybrid_state_bytes_per_slot_snapshot,
        f16_kv_bytes_per_token: meta.f16_kv_bpt,
        tq4_kv_bytes_per_token: if meta.is_mla { None } else { Some(meta.tq4_kv_bpt) },
        has_mtp: meta.has_mtp_cfg,
        is_mla: meta.is_mla,
        ..ModelByteInventory::default()
    };

    let mut pre = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut looped = RegionWeightBytes {
        cycles: meta.loop_cycles.max(1),
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut post = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut mtp = RegionWeightBytes {
        cycles: 1,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let mut seen: HashSet<String> = HashSet::new();
    let mut saw_output = false;
    let mut saw_mtp_tensor = false;

    for t in &all_tensors {
        if !seen.insert(t.name.clone()) {
            continue;
        }
        if is_gguf_ple_tensor(&t.name) {
            if t.name == "per_layer_token_embd.weight" {
                inv.host_only_ple_bytes = inv.host_only_ple_bytes.saturating_add(t.nbytes as u64);
            }
            continue;
        }
        if let Some(base) = t.name.strip_suffix(".input_scale").or_else(|| t.name.strip_suffix(".scale"))
            && nvfp4_bases.contains(base)
        {
            continue;
        }
        let nbytes = tensor_repacked_bytes(t);
        inv.resident_weight_bytes = inv.resident_weight_bytes.saturating_add(nbytes);

        if t.name == "token_embd.weight" {
            inv.embed_bytes = inv.embed_bytes.saturating_add(nbytes);
        } else if t.name == "output.weight" {
            saw_output = true;
            inv.lm_head_read_bytes = inv.lm_head_read_bytes.saturating_add(nbytes);
        } else if is_gguf_mtp(&t.name, meta.phys_layers) {
            saw_mtp_tensor = true;
            add_tensor_to_region(&mut mtp, nbytes, is_gguf_routed_expert(&t.name));
        } else {
            let is_routed = is_gguf_routed_expert(&t.name);
            let target = match (meta.loop_range, extract_gguf_blk_index(&t.name)) {
                (Some((ls, _)), Some(l)) if l < ls => &mut pre,
                (Some((_, le)), Some(l)) if l < le => &mut looped,
                (Some(_), Some(_)) => &mut post,
                _ => &mut looped,
            };
            add_tensor_to_region(target, nbytes, is_routed);
        }
    }

    if !saw_output && inv.embed_bytes > 0 {
        inv.tied_embeddings = true;
        inv.lm_head_read_bytes = inv.embed_bytes;
    }
    inv.has_mtp = inv.has_mtp || saw_mtp_tensor;
    if pre.resident_bytes() > 0 {
        inv.regions.push(pre);
    }
    if looped.resident_bytes() > 0 || inv.regions.is_empty() {
        inv.regions.push(looped);
    }
    if post.resident_bytes() > 0 {
        inv.regions.push(post);
    }
    if saw_mtp_tensor {
        inv.mtp_region = Some(mtp);
    }
    Ok(inv)
}

fn read_regular_bounded_optional(path: &Path, limit: usize) -> Result<Option<Vec<u8>>> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(e)),
    };
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Format(format!("{}: expected a regular file", path.display())));
    }
    if meta.len() > limit as u64 {
        return Err(Error::Format(format!(
            "{}: file size {} exceeds {limit} byte limit",
            path.display(),
            meta.len()
        )));
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(limit));
    f.take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() > limit {
        return Err(Error::Format(format!(
            "{}: file size {} exceeds {limit} byte limit",
            path.display(),
            bytes.len()
        )));
    }
    Ok(Some(bytes))
}

fn read_regular_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    read_regular_bounded_optional(path, limit)?
        .ok_or_else(|| Error::Io(format!("{}: file not found", path.display())))
}

fn discover_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = dir.join("model.safetensors.index.json");
    if let Some(bytes) = read_regular_bounded_optional(&index_path, MAX_META_JSON_BYTES)? {
        let json = crate::json::parse_bytes(&bytes)
            .map_err(|e| Error::Format(format!("{}: invalid JSON: {e:?}", index_path.display())))?;
        if let Some(map) = json.get("weight_map").and_then(Json::as_object) {
            let mut names = BTreeSet::new();
            for (_, v) in map {
                if let Some(s) = v.as_str() {
                    if s.is_empty() || s.contains('/') || s.contains('\\') || s.contains("..") {
                        return Err(Error::Format(format!(
                            "{}: invalid shard filename {s:?}",
                            index_path.display()
                        )));
                    }
                    names.insert(s.to_string());
                }
            }
            if !names.is_empty() {
                return Ok(names.into_iter().map(|s| dir.join(s)).collect());
            }
        }
    }
    let rd = std::fs::read_dir(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let mut shards: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(Error::Io(format!("{}: no safetensors shards found", dir.display())));
    }
    Ok(shards)
}

#[derive(Default)]
struct ParsedArchMeta {
    arch: String,
    phys_layers: usize,
    logical_layers: usize,
    loop_range: Option<(usize, usize)>,
    loop_cycles: usize,
    n_experts: usize,
    top_k: usize,
    tie_embeddings: Option<bool>,
    num_hybrid_layers: usize,
    hybrid_state_bytes_per_slot_snapshot: u64,
    f16_kv_bpt: u64,
    tq4_kv_bpt: u64,
    has_mtp_cfg: bool,
    is_mla: bool,
}

fn extract_hf_model_type(root: &Json) -> Option<String> {
    root.get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(Json::as_str)
        .or_else(|| root.get("model_type").and_then(Json::as_str))
        .map(str::to_string)
}

fn parse_hf_config(cfg: Option<&Json>) -> ParsedArchMeta {
    let Some(root) = cfg else {
        return ParsedArchMeta { loop_cycles: 1, ..Default::default() };
    };
    let text = root.get("text_config").unwrap_or(root);
    let get_u64 = |k: &str| text.get(k).or_else(|| root.get(k)).and_then(Json::as_u64);
    let arch = extract_hf_model_type(root).unwrap_or_else(|| "unknown".into());
    let phys_layers = get_u64("num_hidden_layers").unwrap_or(0) as usize;
    let loop_start = get_u64("loop_start")
        .or_else(|| get_u64("loop_start_layer"))
        .map(|v| v as usize);
    let loop_end = get_u64("loop_end")
        .or_else(|| get_u64("loop_end_layer"))
        .map(|v| v as usize);
    let loop_cycles = get_u64("loop_cycles")
        .or_else(|| get_u64("num_loops"))
        .unwrap_or(1)
        .max(1) as usize;
    let loop_range = match (loop_start, loop_end) {
        (Some(ls), Some(le)) if ls < le && le <= phys_layers && loop_cycles > 1 => Some((ls, le)),
        _ => None,
    };
    let logical_layers = if let Some((ls, le)) = loop_range {
        phys_layers + (le - ls) * (loop_cycles - 1)
    } else {
        phys_layers.saturating_mul(loop_cycles)
    };
    let n_experts = get_u64("num_local_experts")
        .or_else(|| get_u64("n_routed_experts"))
        .or_else(|| get_u64("num_experts"))
        .unwrap_or(0) as usize;
    let top_k = get_u64("num_experts_per_tok")
        .or_else(|| get_u64("num_selected_experts"))
        .unwrap_or(0) as usize;
    let tie_embeddings = text
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(Json::as_bool);
    let has_mtp_cfg = get_u64("num_nextn_predict_layers").unwrap_or(0) > 0;
    let is_mla = get_u64("kv_lora_rank").is_some();

    let (num_hybrid_layers, attn_layers) = match text.get("layer_types").and_then(Json::as_array) {
        Some(arr) if !arr.is_empty() => {
            let hyb = arr
                .iter()
                .filter(|v| {
                    v.as_str().is_some_and(|s| {
                        s.contains("linear") || s.contains("mamba") || s.contains("ssm") || s.contains("conv")
                    })
                })
                .count();
            (hyb, arr.len().saturating_sub(hyb))
        }
        _ => (0, logical_layers),
    };
    let hidden = get_u64("hidden_size").unwrap_or(0);
    let heads = get_u64("num_attention_heads").unwrap_or(0);
    let kv_heads = get_u64("num_key_value_heads").unwrap_or(heads);
    let head_dim = get_u64("head_dim").unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0));
    let (f16_kv_bpt, tq4_kv_bpt) = if is_mla {
        let rank = get_u64("kv_lora_rank").unwrap_or(512);
        let rope = get_u64("qk_rope_head_dim").unwrap_or(64);
        let elems = (attn_layers as u64).saturating_mul(rank.saturating_add(rope));
        (elems.saturating_mul(2), 0)
    } else {
        let elems = (attn_layers as u64)
            .saturating_mul(kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(2);
        (elems.saturating_mul(2), elems.saturating_mul(34) / 64)
    };
    let hybrid_state_per_layer = if num_hybrid_layers > 0 {
        let hv = get_u64("linear_num_value_heads").unwrap_or(kv_heads.max(1));
        let dk = get_u64("linear_key_head_dim").unwrap_or(head_dim.max(64));
        let dv = get_u64("linear_value_head_dim").unwrap_or(dk);
        hv.saturating_mul(dk).saturating_mul(dv).saturating_mul(4)
    } else {
        0
    };
    ParsedArchMeta {
        arch,
        phys_layers,
        logical_layers,
        loop_range,
        loop_cycles,
        n_experts,
        top_k,
        tie_embeddings,
        num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: (num_hybrid_layers as u64).saturating_mul(hybrid_state_per_layer),
        f16_kv_bpt,
        tq4_kv_bpt,
        has_mtp_cfg,
        is_mla,
    }
}

fn gguf_str<'a>(md: &'a [(String, GgufValue)], key: &str) -> Option<&'a str> {
    md.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str())
}

fn gguf_u64(md: &[(String, GgufValue)], key: &str) -> Option<u64> {
    md.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_u64())
}

fn parse_gguf_meta(h: &GgufHeader) -> ParsedArchMeta {
    let arch = gguf_str(&h.metadata, "general.architecture")
        .unwrap_or("unknown")
        .to_string();
    let get = |k: &str| {
        h.metadata
            .iter()
            .find(|(mk, _)| mk == &format!("{arch}.{k}"))
            .map(|(_, v)| v)
    };
    let int = |k: &str| get(k).and_then(GgufValue::as_u64);
    let phys_layers = int("block_count").unwrap_or(0) as usize;
    let loop_start = int("loop_start").map(|v| v as usize);
    let loop_end = int("loop_end").map(|v| v as usize);
    let loop_cycles = int("loop_cycles")
        .or_else(|| int("num_loops"))
        .unwrap_or(1)
        .max(1) as usize;
    let loop_range = match (loop_start, loop_end) {
        (Some(ls), Some(le)) if ls < le && le <= phys_layers && loop_cycles > 1 => Some((ls, le)),
        _ => None,
    };
    let logical_layers = if let Some((ls, le)) = loop_range {
        phys_layers + (le - ls) * (loop_cycles - 1)
    } else {
        phys_layers.saturating_mul(loop_cycles)
    };
    let n_experts = int("expert_count").unwrap_or(0) as usize;
    let top_k = int("expert_used_count").unwrap_or(0) as usize;
    let has_mtp_cfg = int("nextn_predict_layers").unwrap_or(0) > 0;
    let is_mla = int("attention.kv_lora_rank").is_some();

    let (kv_heads_total, num_hybrid_layers) = match get("attention.head_count_kv") {
        Some(v) if v.as_array().is_some() => {
            let vals = v.as_array().and_then(|a| a.to_u64s()).unwrap_or_default();
            let hyb = vals.iter().filter(|&&x| x == 0).count();
            let sum: u64 = vals.iter().sum();
            (sum.saturating_mul(loop_cycles as u64), hyb)
        }
        Some(v) => {
            let hk = v.as_u64().unwrap_or(0);
            (hk.saturating_mul(logical_layers as u64), 0)
        }
        None => {
            let h_cnt = int("attention.head_count").unwrap_or(0);
            (h_cnt.saturating_mul(logical_layers as u64), 0)
        }
    };
    let heads = int("attention.head_count").unwrap_or(0);
    let key_len = int("attention.key_length")
        .or_else(|| int("embedding_length").map(|d| d / heads.max(1)))
        .unwrap_or(0);
    let val_len = int("attention.value_length").unwrap_or(key_len);
    let (f16_kv_bpt, tq4_kv_bpt) = if let Some(rank) = int("attention.kv_lora_rank") {
        let rope = int("rope.dimension_count").unwrap_or(64);
        let cached = logical_layers.saturating_sub(num_hybrid_layers) as u64;
        let elems = cached.saturating_mul(rank.saturating_add(rope));
        (elems.saturating_mul(2), 0)
    } else {
        let elems = kv_heads_total.saturating_mul(key_len.saturating_add(val_len));
        (elems.saturating_mul(2), elems.saturating_mul(34) / 64)
    };
    let hybrid_state_per_layer = if num_hybrid_layers > 0 {
        let d_state = int("ssm.state_size").unwrap_or(128);
        let d_inner = int("ssm.inner_size")
            .or_else(|| int("embedding_length"))
            .unwrap_or(2048);
        d_state.saturating_mul(d_inner).saturating_mul(4)
    } else {
        0
    };
    ParsedArchMeta {
        arch,
        phys_layers,
        logical_layers,
        loop_range,
        loop_cycles,
        n_experts,
        top_k,
        tie_embeddings: None,
        num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: (num_hybrid_layers as u64).saturating_mul(hybrid_state_per_layer),
        f16_kv_bpt,
        tq4_kv_bpt,
        has_mtp_cfg,
        is_mla,
    }
}

fn add_tensor_to_region(r: &mut RegionWeightBytes, nbytes: u64, is_routed: bool) {
    if is_routed {
        r.routed_expert_pool_bytes = r.routed_expert_pool_bytes.saturating_add(nbytes);
    } else {
        r.dense_bytes = r.dense_bytes.saturating_add(nbytes);
    }
}

fn is_hf_embed(name: &str) -> bool {
    matches!(
        name,
        "model.embed_tokens.weight"
            | "embed_tokens.weight"
            | "language_model.model.embed_tokens.weight"
            | "transformer.wte.weight"
    )
}

fn is_hf_lm_head(name: &str) -> bool {
    matches!(name, "lm_head.weight" | "language_model.lm_head.weight")
}

fn is_hf_routed_expert(name: &str) -> bool {
    if name.contains("shared_expert") {
        return false;
    }
    name.contains(".experts.") || name.contains(".experts_")
}

fn is_hf_mtp(name: &str, phys_layers: usize) -> bool {
    if name.starts_with("mtp.") || name.starts_with("model.mtp.") {
        return true;
    }
    phys_layers > 0 && extract_layer_index(name).is_some_and(|l| l >= phys_layers)
}

fn extract_layer_index(name: &str) -> Option<usize> {
    let idx = name.find("layers.")?;
    let rest = &name[idx + "layers.".len()..];
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

fn is_gguf_ple_tensor(name: &str) -> bool {
    name == "per_layer_token_embd" || name.starts_with("per_layer_token_embd.")
}

fn is_gguf_routed_expert(name: &str) -> bool {
    if name.contains("_shexp.") || name.contains("shared_expert") {
        return false;
    }
    name.contains("_exps.") || name.contains(".experts.")
}

fn is_gguf_mtp(name: &str, phys_layers: usize) -> bool {
    if name.starts_with("mtp.") || name.starts_with("nextn.") {
        return true;
    }
    phys_layers > 0 && extract_gguf_blk_index(name).is_some_and(|l| l >= phys_layers)
}

fn extract_gguf_blk_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}
