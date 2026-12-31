//! Header-only safetensors metadata parsing and shared inventory helpers for
//! [`super::ModelByteInventory`].
//!
//! Strictly plain `std::fs::File` bounded reads (zero `mmap`, zero runtime GPU probes,
//! non-blocking `O_NONBLOCK` open on Unix before `meta.is_file()` so writer-less FIFOs fail
//! immediately without hanging).

use super::{ArchTuneCaps, ModelByteInventory, RegionWeightBytes, gguf_headers, model_kv_quant_cap};
use super::caps::{
    default_glm5_kda_layers, glm5_kda_layer, hf_swa_geometry, is_glm_loop,
    kda_snapshot_bytes, layer_visits, observed_swa_period,
};
use crate::gguf::HeaderArch;
use crate::json::Json;
use crate::preflight::is_skipped_multimodal_safetensor;
use crate::safetensors::hf_files::{CONFIG_FILE, INDEX_FILE};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Maximum JSON metadata file size (`config.json`, `model.safetensors.index.json`) read by
/// header-only inventory (`16 MiB`).
const MAX_META_JSON_BYTES: usize = 16 << 20;

/// Detect the architecture string of `path` using header-only file reads (zero `mmap`).
pub fn detect_model_arch(path: &Path) -> Option<String> {
    if path.is_dir() {
        let cfg = path.join(CONFIG_FILE);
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
        let cfg = path.parent()?.join(CONFIG_FILE);
        let bytes = read_regular_bounded_optional(&cfg, MAX_META_JSON_BYTES).ok()??;
        let root = crate::json::parse_bytes(&bytes).ok()?;
        return extract_hf_model_type(&root);
    }
    None
}

pub(super) fn inventory_from_safetensors_dir(dir: &Path) -> Result<ModelByteInventory> {
    let cfg_path = dir.join(CONFIG_FILE);
    let cfg = read_required_hf_config(&cfg_path)?;
    let shard_paths = discover_safetensors_shards(dir)?;
    inventory_from_safetensors_files(&cfg, &shard_paths, dir)
}

pub(super) fn inventory_from_safetensors_file(path: &Path) -> Result<ModelByteInventory> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let cfg_path = parent.join(CONFIG_FILE);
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
    let mut weight_classes = BTreeMap::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut inv = ModelByteInventory {
        model_arch: meta.arch.clone(),
        arch_caps: meta.caps.clone(),
        num_layers: meta.logical_layers,
        num_hybrid_layers: meta.num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: meta.hybrid_state_bytes_per_slot_snapshot,
        f16_kv_bytes_per_token: meta.global_f16_kv_bpt
            .saturating_add(meta.swa_f16_kv_bpt).saturating_add(meta.dsa_index_bpt),
        global_f16_kv_bpt: meta.global_f16_kv_bpt,
        swa_f16_kv_bpt: meta.swa_f16_kv_bpt,
        dsa_index_bpt: meta.dsa_index_bpt,
        dsa_top_k: meta.dsa_top_k,
        tq4_kv_bytes_per_token: (!meta.is_mla).then_some(meta.tq4_kv_bpt),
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
                count_weight_class(&mut weight_classes, t.dtype.to_ascii_lowercase(), nbytes);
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
    meta.finish_inventory(&mut inv, &weight_classes);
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

pub(crate) fn read_regular_bounded_optional(path: &Path, limit: usize) -> Result<Option<Vec<u8>>> {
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

pub(crate) fn discover_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = dir.join(INDEX_FILE);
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
pub(in crate::preflight) struct ParsedArchMeta {
    pub(in crate::preflight) arch: String,
    pub(in crate::preflight) caps: ArchTuneCaps,
    pub(in crate::preflight) subkind: String,
    pub(in crate::preflight) hidden: u64,
    pub(in crate::preflight) phys_layers: usize,
    pub(in crate::preflight) logical_layers: usize,
    pub(in crate::preflight) loop_range: Option<(usize, usize)>,
    pub(in crate::preflight) loop_cycles: usize,
    pub(in crate::preflight) n_experts: usize,
    pub(in crate::preflight) top_k: usize,
    pub(in crate::preflight) tie_embeddings: Option<bool>,
    pub(in crate::preflight) num_hybrid_layers: usize,
    pub(in crate::preflight) hybrid_state_bytes_per_slot_snapshot: u64,
    pub(in crate::preflight) global_f16_kv_bpt: u64,
    pub(in crate::preflight) swa_f16_kv_bpt: u64,
    pub(in crate::preflight) dsa_index_bpt: u64,
    pub(in crate::preflight) dsa_top_k: Option<usize>,
    pub(in crate::preflight) tq4_kv_bpt: u64,
    pub(in crate::preflight) has_mtp_cfg: bool,
    pub(in crate::preflight) is_mla: bool,
}

impl ParsedArchMeta {
    pub(in crate::preflight) fn finish_inventory(&self, inv: &mut ModelByteInventory, weights: &BTreeMap<String, u64>) {
        let arch_id = HeaderArch::from_tag(&self.arch);
        let arch = match arch_id {
            HeaderArch::GEMMA4 => "gemma4",
            HeaderArch::MUSE => {
                let name = crate::gguf::Arch::MuseGlimmer.name();
                name.split_once('-').map_or(name, |(family, _)| family)
            }
            HeaderArch::NEMO_CHONK => "nemochonk",
            HeaderArch::GLM5 if self.arch != "kimi-linear" && !self.arch.starts_with("glm_loop") => "glm5",
            _ => &self.arch,
        };
        let weight_class = weights.iter().max_by_key(|(_, bytes)| *bytes)
            .map_or("unknown", |(name, _)| name.as_str());
        let caps = &mut inv.arch_caps;
        caps.is_moe = self.n_experts > 0;
        caps.default_mtp_k = if inv.has_mtp { 3 } else { 0 };
        caps.topology_key = format!(
            "{arch}:{}:{}L-{}d-{}kv-{}hd:{weight_class}",
            self.subkind, self.logical_layers, self.hidden, caps.min_kv_heads, caps.max_head_dim,
        );
    }
}

pub(super) fn count_weight_class(weights: &mut BTreeMap<String, u64>, name: String, bytes: u64) {
    let total = weights.entry(name).or_default();
    *total = total.saturating_add(bytes);
}

pub(super) fn topology_subkind(
    arch: HeaderArch, ple_or_shared: bool, period: Option<usize>, hybrid: (usize, usize), experts: (usize, usize),
) -> String {
    let (n, k) = experts;
    let routed = if n > 0 { format!("moe{n}x{k}") } else { "dense".into() };
    let swa = |prefix: &str| match period {
        Some(p) if p > 1 => format!("{prefix}-swa{}to1", p - 1),
        Some(0) => format!("{prefix}-swa"),
        Some(1) | None => prefix.to_string(),
        _ => prefix.to_string(),
    };
    match arch {
        HeaderArch::GEMMA4 if ple_or_shared => "ple-kvshare".into(),
        HeaderArch::GEMMA4 if n > 0 => swa(&format!("par{routed}")),
        HeaderArch::GEMMA4 | HeaderArch::MUSE => swa(&routed),
        HeaderArch::NEMO_CHONK => format!("gdp3-{routed}"),
        HeaderArch::GLM5 => {
            let (kda_layers, hc_mult) = hybrid;
            let mixer = if kda_layers > 0 { "kda-mla" } else { "mla" };
            format!("{mixer}-mhc{hc_mult}-{routed}")
        }
        _ => routed,
    }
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

pub(in crate::preflight) fn extract_hf_model_type(root: &Json) -> Option<String> {
    root.get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(Json::as_str)
        .or_else(|| root.get("model_type").and_then(Json::as_str))
        .map(str::to_string)
}

pub(in crate::preflight) fn parse_hf_config(root: &Json, source: &Path) -> Result<ParsedArchMeta> {
    let text = root.get("text_config").unwrap_or(root);
    let get_u64 = |k: &str| text.get(k).or_else(|| root.get(k)).and_then(Json::as_u64);
    let to_usize = |k: &str, v: u64| -> Result<usize> {
        usize::try_from(v)
            .map_err(|_| Error::Format(format!("{}: {k}={v} overflows usize", source.display())))
    };
    let arch = extract_hf_model_type(root).unwrap_or_else(|| "unknown".into());
    let phys_layers = to_usize("num_hidden_layers", get_u64("num_hidden_layers").unwrap_or(0))?;
    let id = HeaderArch::from_tag(&arch);
    let ink_loop = |key| (id == HeaderArch::INKLING2)
        .then(|| text.get("loop_config")?.get(key)?.as_u64()).flatten();
    let glm5 = id == HeaderArch::GLM5 && arch != "kimi-linear";
    let looped = is_glm_loop(&arch);
    let start = get_u64("loop_start").or_else(|| get_u64("loop_start_layer"))
        .or_else(|| looped.then(|| get_u64("loop_region_start")).flatten())
        .or_else(|| ink_loop("core_start"));
    let end = get_u64("loop_end").or_else(|| get_u64("loop_end_layer"))
        .or_else(|| looped.then(|| get_u64("loop_region_end")).flatten())
        .or_else(|| ink_loop("core_end"));
    let cycles = get_u64("loop_cycles").or_else(|| get_u64("num_loops"))
        .or_else(|| looped.then(|| get_u64("num_loop_cycles")).flatten())
        .or_else(|| ink_loop("num_passes"));
    let has_glm_loop = looped || (glm5 && (start.is_some() || end.is_some() || cycles.is_some()
        || get_u64("loop_swa_window").is_some()));
    let loop_start = start.or_else(|| has_glm_loop.then_some(if phys_layers == 78 { 26 } else { 0 }))
        .map(|v| to_usize("loop_start", v)).transpose()?;
    let loop_end = end.or_else(|| has_glm_loop.then_some(if phys_layers == 78 { 54 } else { 0 }))
        .map(|v| to_usize("loop_end", v)).transpose()?;
    let loop_cycles = to_usize("loop_cycles", cycles.unwrap_or(if has_glm_loop { 2 } else { 1 }).max(1))?;
    let loop_range = match (loop_start, loop_end) {
        (Some(ls), Some(le)) if ls < le && le <= phys_layers && loop_cycles > 1 => Some((ls, le)),
        _ => None,
    };
    let loop_cycles = if has_glm_loop && loop_range.is_none() { 1 } else { loop_cycles };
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
    let is_mla = glm5 || get_u64("kv_lora_rank").is_some();
    let layer_types = text.get("layer_types").and_then(Json::as_array);
    let (mut num_hybrid_layers, mut attn_layers) = match layer_types {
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
    let global_head_dim = if id == HeaderArch::GEMMA4 { get_u64("global_head_dim").unwrap_or(512) } else { head_dim };
    let mut caps = ArchTuneCaps::for_arch(id, false);
    caps.min_kv_heads = if is_mla { 1 } else { kv_heads as usize };
    caps.max_head_dim = head_dim as usize;
    let mut period = None;
    let mut gemma_elems = None;
    let mut dsa_index_bpt = 0;
    let mut dsa_top_k = None;
    let mut ple_or_shared = false;
    if id == HeaderArch::GEMMA4 {
        let shared = get_u64("num_kv_shared_layers").unwrap_or(0) as usize;
        let cache_layers = phys_layers.checked_sub(shared).filter(|&n| n > 0)
            .ok_or_else(|| Error::Format("Gemma 4 shared KV layers must leave at least one donor layer".into()))?;
        let global_dim = global_head_dim;
        let global_kv = if text.get("attention_k_eq_v").and_then(Json::as_bool) == Some(true) {
            get_u64("num_global_key_value_heads").filter(|&n| n > 0).unwrap_or(kv_heads)
        } else {
            kv_heads
        };
        ple_or_shared = shared > 0 || get_u64("hidden_size_per_layer_input").unwrap_or(0) > 0;
        caps.supports_batched_decode = !ple_or_shared;
        let window = get_u64("sliding_window").unwrap_or(512) as usize;
        caps.swa_layer_count = if let Some(types) = layer_types {
            if types.len() != phys_layers {
                return Err(Error::Format(format!("Gemma 4 layer_types has {} entries, need {phys_layers}", types.len())));
            }
            let swa = |(i, v): (usize, &Json)| i + 1 < phys_layers && v.as_str() == Some("sliding_attention");
            period = observed_swa_period(types.iter().enumerate().map(swa));
            types.iter().enumerate().take(cache_layers).filter(|&layer| swa(layer)).count()
        } else {
            period = Some(6);
            let last_full = cache_layers == phys_layers && !phys_layers.is_multiple_of(6);
            cache_layers - cache_layers / 6 - usize::from(last_full)
        };
        caps.swa_window = (caps.swa_layer_count > 0 && window > 0).then_some(window);
        caps.global_layer_count = cache_layers - caps.swa_layer_count;
        caps.min_kv_heads = if caps.swa_layer_count == 0 { global_kv }
            else if caps.global_layer_count == 0 { kv_heads } else { kv_heads.min(global_kv) } as usize;
        caps.max_head_dim = if caps.swa_layer_count == 0 { global_dim }
            else if caps.global_layer_count == 0 { head_dim } else { head_dim.max(global_dim) } as usize;
        num_hybrid_layers = 0;
        let swa = (caps.swa_layer_count as u64).saturating_mul(kv_heads).saturating_mul(head_dim);
        let global = (caps.global_layer_count as u64).saturating_mul(global_kv).saturating_mul(global_dim);
        gemma_elems = Some((global.saturating_mul(2), swa.saturating_mul(2)));
    } else {
        if glm5 {
            let interval = get_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
            caps.full_attention_interval = Some(interval);
            caps.index_kpool = Some(get_u64("index_kpool").unwrap_or(if has_glm_loop { 1 } else { 4 }) as usize);
            caps.index_topk = Some(get_u64("index_topk").unwrap_or(2048) as usize);
            caps.hc_mult = Some(get_u64("hc_mult").or_else(|| get_u64("mhc.stream_count"))
                .unwrap_or(if looped { 1 } else { 4 }) as usize);
            let visits = |i| layer_visits(i, loop_range, loop_cycles);
            let (physical_kda, logical_kda) = match layer_types.filter(|v| !v.is_empty()) {
                Some(types) => {
                    if types.len() != phys_layers {
                        return Err(Error::Format(format!("{arch}.layer_types length {} != num_hidden_layers {phys_layers}", types.len())));
                    }
                    types.iter().enumerate().try_fold((0, 0), |(physical, logical), (i, kind)| -> Result<_> {
                        let kind = kind.as_str().ok_or_else(|| Error::Format(format!("{arch}.layer_types must be a string array")))?;
                        Ok(if glm5_kda_layer(kind)? { (physical + 1, logical + visits(i)) } else { (physical, logical) })
                    })?
                }
                None if looped => (0, 0),
                None => (
                    default_glm5_kda_layers(phys_layers, interval, None, 1),
                    default_glm5_kda_layers(phys_layers, interval, loop_range, loop_cycles),
                ),
            };
            num_hybrid_layers = logical_kda;
            attn_layers = logical_layers - num_hybrid_layers;
            caps.swa_layer_count = (logical_layers - phys_layers) - (logical_kda - physical_kda);
            caps.swa_window = (caps.swa_layer_count > 0).then(|| {
                get_u64("loop_swa_window").or_else(|| get_u64("sliding_window")).unwrap_or(128) as usize
            });
            if get_u64("index_n_heads").or_else(|| get_u64("index_head_count")).or_else(|| get_u64("index_num_heads")).unwrap_or(0) > 0 {
                let dim = get_u64("index_head_dim").unwrap_or(if looped { 128 } else { 64 });
                let index_layers = text.get("indexer_types").and_then(Json::as_array)
                    .map_or(attn_layers - caps.swa_layer_count, |types| {
                        types.iter().filter(|kind| kind.as_str() == Some("full")).count()
                    });
                dsa_index_bpt = (index_layers as u64).saturating_mul(dim).saturating_mul(4);
                dsa_top_k = caps.index_topk;
            }
            caps.max_head_dim = get_u64("kv_lora_rank").unwrap_or(512)
                .saturating_add(get_u64("qk_rope_head_dim").unwrap_or(64)) as usize;
        }
        caps.global_layer_count = attn_layers - caps.swa_layer_count;
    }
    let uniform_swa = matches!(arch.as_str(), "mistral" | "mixtral" | "phi3")
        && layer_types.is_none()
        && text.get("use_sliding_window").and_then(Json::as_bool).is_none()
        && get_u64("sliding_window").is_some_and(|w| {
            w > 0 && get_u64("max_position_embeddings").is_none_or(|ctx| w < ctx)
        });
    if uniform_swa {
        caps.swa_window = get_u64("sliding_window").map(|w| w as usize);
        caps.swa_layer_count = attn_layers;
        caps.global_layer_count = 0;
        period = Some(0);
    }
    if matches!(id, HeaderArch::MUSE | HeaderArch::INKLING2)
        && let Some(window) = get_u64("sliding_window_size").or_else(|| get_u64("sliding_window")).filter(|&w| w > 0)
    {
        let (swa_layers, pattern_period) = hf_swa_geometry(text, id, phys_layers, loop_range, loop_cycles);
        period = pattern_period;
        caps.swa_layer_count = swa_layers.min(attn_layers);
        caps.global_layer_count = attn_layers - caps.swa_layer_count;
        caps.swa_window = (caps.swa_layer_count > 0).then_some(window as usize);
    }
    caps.kv_quant_cap = model_kv_quant_cap(
        id, &caps, uniform_swa,
        id == HeaderArch::LLAMA4 && get_u64("attention_chunk_size").unwrap_or(8192) > 0,
        global_head_dim as usize,
    );
    let subkind = topology_subkind(id, ple_or_shared, period, (num_hybrid_layers, caps.hc_mult.unwrap_or(1)), (n_experts, top_k));
    let (global, swa) = if let Some(elems) = gemma_elems {
        elems
    } else {
        let row = if is_mla {
            get_u64("kv_lora_rank").unwrap_or(512).saturating_add(get_u64("qk_rope_head_dim").unwrap_or(64))
        } else {
            kv_heads.saturating_mul(head_dim).saturating_mul(2)
        };
        ((caps.global_layer_count as u64).saturating_mul(row), (caps.swa_layer_count as u64).saturating_mul(row))
    };
    let hybrid_state_per_layer = if num_hybrid_layers == 0 {
        0
    } else if glm5 {
        let hv = get_u64("kda_num_v_heads").or_else(|| get_u64("linear_num_value_heads")).unwrap_or(heads);
        let hk = get_u64("kda_num_k_heads").or_else(|| get_u64("linear_num_key_heads")).unwrap_or(hv);
        let dk = get_u64("kda_head_k_dim").or_else(|| get_u64("linear_key_head_dim")).unwrap_or(128);
        let dv = get_u64("kda_head_v_dim").or_else(|| get_u64("linear_value_head_dim")).unwrap_or(dk);
        let conv = get_u64("kda_conv_kernel").or_else(|| get_u64("linear_conv_kernel_dim")).unwrap_or(4);
        kda_snapshot_bytes(hk, hv, dk, dv, conv)
    } else {
        let hv = get_u64("linear_num_value_heads").unwrap_or(kv_heads.max(1));
        let dk = get_u64("linear_key_head_dim").unwrap_or(head_dim.max(64));
        let dv = get_u64("linear_value_head_dim").unwrap_or(dk);
        hv.saturating_mul(dk).saturating_mul(dv).saturating_mul(4)
    };
    Ok(ParsedArchMeta {
        arch,
        caps,
        subkind,
        hidden,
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
        global_f16_kv_bpt: global.saturating_mul(2),
        swa_f16_kv_bpt: swa.saturating_mul(2),
        dsa_index_bpt,
        dsa_top_k,
        tq4_kv_bpt: if is_mla { 0 } else { global.saturating_add(swa).saturating_mul(34) / 64 },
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

pub(in crate::preflight) fn is_hf_embed(name: &str) -> bool {
    matches!(
        name,
        "model.embed_tokens.weight"
            | "embed_tokens.weight"
            | "language_model.model.embed_tokens.weight"
            | "transformer.wte.weight"
    )
}

pub(in crate::preflight) fn is_hf_lm_head(name: &str) -> bool {
    matches!(name, "lm_head.weight" | "language_model.lm_head.weight")
}

pub(in crate::preflight) fn is_hf_routed_expert(name: &str) -> bool {
    if name.contains("shared_expert") {
        return false;
    }
    name.contains(".experts.") || name.contains(".experts_") || name.contains(".switch_mlp.")
}

pub(in crate::preflight) fn is_hf_mtp(name: &str, phys_layers: usize) -> bool {
    if name.starts_with("mtp.") || name.starts_with("model.mtp.") {
        return true;
    }
    phys_layers > 0 && extract_layer_index(name).is_some_and(|l| l >= phys_layers)
}

pub(in crate::preflight) fn extract_layer_index(name: &str) -> Option<usize> {
    let idx = name.find("layers.")?;
    let rest = &name[idx + "layers.".len()..];
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

/// Sidecar checkpoints may reuse the target token embedding table. Bill only draft tensors.
pub(super) fn draft_head_header(path: &Path) -> Result<(usize, RegionWeightBytes, u64)> {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or_else(|| Path::new(".")) };
    let cfg = read_required_hf_config(&dir.join(CONFIG_FILE))?;
    let required = |key: &str| {
        cfg.get(key).and_then(Json::as_u64).filter(|&n| n > 0)
            .ok_or_else(|| Error::Format(format!("draft_head/config.json: {key} must be a positive integer")))
    };
    let shortlist = required("shortlist_k")?;
    let layers = required("num_hidden_layers")?;
    let heads = required("num_key_value_heads")?;
    let dim = required("head_dim")?;
    let kv_bytes = layers.saturating_mul(heads).saturating_mul(dim).saturating_mul(4 * 1024);
    if kv_bytes >= 8 << 20 {
        return Err(Error::Format("draft head 1024-token KV ring must be smaller than 8 MiB".into()));
    }
    let gguf = if path.is_dir() {
        let mut files = Vec::new();
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", dir.display()));
        for entry in std::fs::read_dir(dir).map_err(io)? {
            let file = entry.map_err(io)?.path();
            if file.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
                files.push(file);
            }
        }
        match files.as_slice() {
            [file] => Some(file.clone()),
            [] => None,
            _ => return Err(Error::Format("draft head directory has multiple GGUF files; specify the GGUF file".into())),
        }
    } else {
        path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")).then(|| path.to_path_buf())
    };
    let mut region = RegionWeightBytes { cycles: 1, ..RegionWeightBytes::default() };
    if let Some(file) = gguf {
        for tensor in crate::gguf::parse_header_from_file(&file)?.tensors {
            if tensor.name != "token_embd.weight" {
                region.dense_bytes = region.dense_bytes.saturating_add(crate::preflight::tensor_repacked_bytes(&tensor));
            }
        }
    } else {
        let files = if path.is_dir() { discover_safetensors_shards(dir)? } else { vec![path.to_path_buf()] };
        let mut seen = HashSet::new();
        for file in files {
            let (_, tensors, _) = crate::safetensors::parse_header_from_file(&file)?;
            for tensor in tensors {
                if !is_hf_embed(&tensor.name) && seen.insert(tensor.name) {
                    region.dense_bytes = region.dense_bytes.saturating_add(tensor.end.saturating_sub(tensor.begin) as u64);
                }
            }
        }
    }
    if region.dense_bytes == 0 {
        return Err(Error::Format("draft head has no private weight tensors".into()));
    }
    Ok((shortlist as usize, region, kv_bytes))
}
