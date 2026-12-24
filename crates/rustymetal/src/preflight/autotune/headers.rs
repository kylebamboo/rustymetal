//! Header-only safetensors metadata parsing and shared inventory helpers for
//! [`super::ModelByteInventory`].
//!
//! Strictly plain `std::fs::File` bounded reads (zero `mmap`, zero runtime GPU probes,
//! non-blocking `O_NONBLOCK` open on Unix before `meta.is_file()` so writer-less FIFOs fail
//! immediately without hanging).

use super::{ModelByteInventory, RegionWeightBytes, gguf_headers};
use crate::json::Json;
use crate::preflight::is_skipped_multimodal_safetensor;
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
        let bytes = read_regular_bounded_optional(&cfg, MAX_META_JSON_BYTES).ok()??;
        let root = crate::json::parse_bytes(&bytes).ok()?;
        return extract_hf_model_type(&root);
    }
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return gguf_headers::detect_gguf_arch(path);
    }
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        let cfg = path.parent()?.join("config.json");
        let bytes = read_regular_bounded_optional(&cfg, MAX_META_JSON_BYTES).ok()??;
        let root = crate::json::parse_bytes(&bytes).ok()?;
        return extract_hf_model_type(&root);
    }
    None
}

pub(super) fn inventory_from_safetensors_dir(dir: &Path) -> Result<ModelByteInventory> {
    let cfg_path = dir.join("config.json");
    let cfg = read_required_hf_config(&cfg_path)?;
    let shard_paths = discover_safetensors_shards(dir)?;
    inventory_from_safetensors_files(&cfg, &shard_paths, dir)
}

pub(super) fn inventory_from_safetensors_file(path: &Path) -> Result<ModelByteInventory> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let cfg_path = parent.join("config.json");
    let cfg = read_required_hf_config(&cfg_path)?;
    inventory_from_safetensors_files(&cfg, &[path.to_path_buf()], path)
}

fn read_required_hf_config(cfg_path: &Path) -> Result<Json> {
    let bytes = read_regular_bounded_optional(cfg_path, MAX_META_JSON_BYTES)?.ok_or_else(|| {
        Error::Format(format!(
            "{}: missing config.json required for header-only model inventory",
            cfg_path.display()
        ))
    })?;
    crate::json::parse_bytes(&bytes)
        .map_err(|e| Error::Format(format!("{}: invalid JSON: {e:?}", cfg_path.display())))
}

fn inventory_from_safetensors_files(
    cfg: &Json,
    shard_paths: &[PathBuf],
    source: &Path,
) -> Result<ModelByteInventory> {
    let meta = parse_hf_config(cfg, source)?;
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
    let mut lm_head_file_bytes = 0u64;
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
                lm_head_file_bytes = lm_head_file_bytes.saturating_add(nbytes);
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

    if inv.embed_bytes > 0 && meta.tie_embeddings == Some(true) {
        inv.tied_embeddings = true;
        if saw_lm_head {
            inv.resident_weight_bytes = inv.resident_weight_bytes.saturating_sub(lm_head_file_bytes);
        } else {
            inv.lm_head_read_bytes = inv.embed_bytes;
        }
    } else if !saw_lm_head && inv.embed_bytes > 0 && meta.tie_embeddings.is_none() {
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
    validate_kv_geometry(&inv, source)?;
    Ok(inv)
}

pub(super) fn validate_kv_geometry(inv: &ModelByteInventory, source: &Path) -> Result<()> {
    if inv.num_layers == 0 {
        return Err(Error::Format(format!(
            "{}: missing layer count in model metadata",
            source.display()
        )));
    }
    if inv.num_hybrid_layers < inv.num_layers && inv.f16_kv_bytes_per_token == 0 {
        return Err(Error::Format(format!(
            "{}: missing KV cache geometry in model metadata",
            source.display()
        )));
    }
    Ok(())
}

fn read_regular_bounded_optional(path: &Path, limit: usize) -> Result<Option<Vec<u8>>> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let f = match crate::filemap::open_file_nonblocking(path) {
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
pub(super) struct ParsedArchMeta {
    pub(super) arch: String,
    pub(super) phys_layers: usize,
    pub(super) logical_layers: usize,
    pub(super) loop_range: Option<(usize, usize)>,
    pub(super) loop_cycles: usize,
    pub(super) n_experts: usize,
    pub(super) top_k: usize,
    pub(super) tie_embeddings: Option<bool>,
    pub(super) num_hybrid_layers: usize,
    pub(super) hybrid_state_bytes_per_slot_snapshot: u64,
    pub(super) f16_kv_bpt: u64,
    pub(super) tq4_kv_bpt: u64,
    pub(super) has_mtp_cfg: bool,
    pub(super) is_mla: bool,
}

fn extract_hf_model_type(root: &Json) -> Option<String> {
    root.get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(Json::as_str)
        .or_else(|| root.get("model_type").and_then(Json::as_str))
        .map(str::to_string)
}

pub(super) fn checked_logical_layers(
    phys_layers: usize,
    loop_range: Option<(usize, usize)>,
    loop_cycles: usize,
    source: &Path,
) -> Result<usize> {
    let overflow = || {
        Error::Format(format!(
            "{}: logical layer count overflow (phys_layers={phys_layers}, loop_cycles={loop_cycles})",
            source.display()
        ))
    };
    if let Some((ls, le)) = loop_range {
        let extra = le
            .checked_sub(ls)
            .and_then(|span| loop_cycles.checked_sub(1).and_then(|c| span.checked_mul(c)))
            .ok_or_else(overflow)?;
        phys_layers.checked_add(extra).ok_or_else(overflow)
    } else {
        phys_layers.checked_mul(loop_cycles).ok_or_else(overflow)
    }
}

fn parse_hf_config(root: &Json, source: &Path) -> Result<ParsedArchMeta> {
    let text = root.get("text_config").unwrap_or(root);
    let get_u64 = |k: &str| text.get(k).or_else(|| root.get(k)).and_then(Json::as_u64);
    let to_usize = |k: &str, v: u64| -> Result<usize> {
        usize::try_from(v)
            .map_err(|_| Error::Format(format!("{}: {k}={v} overflows usize", source.display())))
    };
    let arch = extract_hf_model_type(root).unwrap_or_else(|| "unknown".into());
    let phys_layers = to_usize("num_hidden_layers", get_u64("num_hidden_layers").unwrap_or(0))?;
    let loop_start = match get_u64("loop_start").or_else(|| get_u64("loop_start_layer")) {
        Some(v) => Some(to_usize("loop_start", v)?),
        None => None,
    };
    let loop_end = match get_u64("loop_end").or_else(|| get_u64("loop_end_layer")) {
        Some(v) => Some(to_usize("loop_end", v)?),
        None => None,
    };
    let loop_cycles = to_usize(
        "loop_cycles",
        get_u64("loop_cycles").or_else(|| get_u64("num_loops")).unwrap_or(1).max(1),
    )?;
    let loop_range = match (loop_start, loop_end) {
        (Some(ls), Some(le)) if ls < le && le <= phys_layers && loop_cycles > 1 => Some((ls, le)),
        _ => None,
    };
    let logical_layers = checked_logical_layers(phys_layers, loop_range, loop_cycles, source)?;
    let n_experts = to_usize(
        "num_experts",
        get_u64("num_local_experts")
            .or_else(|| get_u64("n_routed_experts"))
            .or_else(|| get_u64("num_experts"))
            .unwrap_or(0),
    )?;
    let top_k = to_usize(
        "num_experts_per_tok",
        get_u64("num_experts_per_tok")
            .or_else(|| get_u64("num_selected_experts"))
            .unwrap_or(0),
    )?;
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
    Ok(ParsedArchMeta {
        arch,
        phys_layers,
        logical_layers,
        loop_range,
        loop_cycles,
        n_experts,
        top_k,
        tie_embeddings,
        num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: (num_hybrid_layers as u64)
            .saturating_mul(hybrid_state_per_layer),
        f16_kv_bpt,
        tq4_kv_bpt,
        has_mtp_cfg,
        is_mla,
    })
}

pub(super) fn add_tensor_to_region(r: &mut RegionWeightBytes, nbytes: u64, is_routed: bool) {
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
    name.contains(".experts.") || name.contains(".experts_") || name.contains(".switch_mlp.")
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
