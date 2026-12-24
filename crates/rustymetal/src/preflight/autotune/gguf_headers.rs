//! Header-only GGUF inventory and split-shard validation helpers for [`super::ModelByteInventory`].
//!
//! Strictly plain `std::fs::File` bounded reads via `gguf::parse_header_from_file` (zero `mmap`,
//! zero runtime GPU probes, non-blocking `O_NONBLOCK` open on Unix).

use super::headers::{
    ParsedArchMeta, add_tensor_to_region, checked_logical_layers, validate_kv_geometry,
};
use super::{ModelByteInventory, RegionWeightBytes};
use crate::gguf::{GgmlType, Header as GgufHeader, Value as GgufValue};
use crate::preflight::tensor_repacked_bytes;
use crate::{Error, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Hard upper bound on GGUF split shard count (`split.count <= 1024`).
const MAX_GGUF_SPLIT_SHARDS: usize = 1024;

pub(super) fn detect_gguf_arch(path: &Path) -> Option<String> {
    let h = crate::gguf::parse_header_from_file(path).ok()?;
    gguf_str(&h.metadata, "general.architecture").map(str::to_string)
}

pub(super) fn inventory_from_gguf(path: &Path) -> Result<ModelByteInventory> {
    let h0 = crate::gguf::parse_header_from_file(path)?;
    let meta = parse_gguf_meta(&h0, path)?;
    let mut all_tensors = h0.tensors;

    let split_count = validate_gguf_split_meta(path, &h0.metadata, all_tensors.is_empty())?;
    if split_count > 1 {
        let (dir, stem, ext) = parse_gguf_split_shard1_parts(path, split_count)?;
        for idx in 2..=split_count {
            let sib = dir.join(format!("{stem}-{idx:05}-of-{split_count:05}.{ext}"));
            let hs = crate::gguf::parse_header_from_file(&sib)?;
            all_tensors.extend(hs.tensors);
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
        if crate::ple_store::is_ple_table_tensor_name(&t.name) {
            if t.name.ends_with(".weight") {
                inv.host_only_ple_bytes = inv.host_only_ple_bytes.saturating_add(t.nbytes as u64);
            }
            continue;
        }
        if let Some(base) = t
            .name
            .strip_suffix(".input_scale")
            .or_else(|| t.name.strip_suffix(".scale"))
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
    validate_kv_geometry(&inv, path)?;
    Ok(inv)
}

fn gguf_str<'a>(md: &'a [(String, GgufValue)], key: &str) -> Option<&'a str> {
    md.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str())
}

fn gguf_u64_key(md: &[(String, GgufValue)], key: &str) -> Result<Option<u64>> {
    match md.iter().find(|(k, _)| k == key) {
        None => Ok(None),
        Some((_, v)) => v.as_u64().map(Some).ok_or_else(|| {
            Error::Format(format!(
                "GGUF metadata: {key} must be a non-negative integer, got {}",
                v.type_name()
            ))
        }),
    }
}

fn split_gguf_ci(fname: &str) -> Option<(&str, &str, usize)> {
    let (base, ext) = fname.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let idx = base.rfind("-of-")?;
    let total: usize = base[idx + 4..].parse().ok()?;
    let head = &base[..idx];
    let dash = head.rfind('-')?;
    let first: usize = head[dash + 1..].parse().ok()?;
    (first == 1 && total > 0 && dash > 0).then_some((&head[..dash], ext, total))
}

fn validate_gguf_split_meta(
    path: &Path,
    md: &[(String, GgufValue)],
    shard0_empty: bool,
) -> Result<usize> {
    let split_no = gguf_u64_key(md, "split.no")?;
    let mut split_count = match gguf_u64_key(md, "split.count")? {
        None => None,
        Some(0) => return Err(Error::Format("GGUF metadata: split.count must be positive".into())),
        Some(c) if c > MAX_GGUF_SPLIT_SHARDS as u64 => {
            return Err(Error::Format(format!(
                "GGUF metadata: split.count {c} exceeds {MAX_GGUF_SPLIT_SHARDS} shard limit"
            )));
        }
        Some(c) => Some(c as usize),
    };
    if let Some(no) = split_no.filter(|&n| n > 0) {
        return Err(Error::Format(format!(
            "GGUF split shard {} (split.no={no}): open shard 1 instead",
            u128::from(no) + 1
        )));
    }
    if let Some(c) = split_count {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some((_, _, fname_total)) = split_gguf_ci(fname)
            && fname_total != c
        {
            return Err(Error::Format(format!(
                "GGUF split.count ({c}) mismatches filename shard total ({fname_total}): {}",
                path.display()
            )));
        }
    }
    if split_count.is_none() && shard0_empty {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some((stem, ext, total)) = split_gguf_ci(fname)
            && total > 1
        {
            if total > MAX_GGUF_SPLIT_SHARDS {
                return Err(Error::Format(format!(
                    "GGUF split filename total {total} exceeds {MAX_GGUF_SPLIT_SHARDS} shard limit"
                )));
            }
            let dir = path.parent().unwrap_or_else(|| Path::new(""));
            let sib2 = dir.join(format!("{stem}-00002-of-{total:05}.{ext}"));
            if sib2.is_file() {
                split_count = Some(total);
            }
        }
    }
    Ok(split_count.unwrap_or(1))
}

fn parse_gguf_split_shard1_parts(path: &Path, count: usize) -> Result<(PathBuf, String, String)> {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Format(format!("non-UTF-8 GGUF filename: {}", path.display())))?;
    let Some((stem, ext, fname_total)) = split_gguf_ci(fname) else {
        return Err(Error::Format(format!(
            "GGUF split.count is {count}, expected shard 1 filename ending with -00001-of-{count:05}.gguf: {}",
            path.display()
        )));
    };
    if fname_total != count {
        return Err(Error::Format(format!(
            "GGUF split.count ({count}) mismatches filename shard total ({fname_total}): {}",
            path.display()
        )));
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
    Ok((dir, stem.to_string(), ext.to_string()))
}

fn parse_gguf_meta(h: &GgufHeader, source: &Path) -> Result<ParsedArchMeta> {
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
    let to_usize = |k: &str, v: u64| -> Result<usize> {
        usize::try_from(v)
            .map_err(|_| Error::Format(format!("{}: {k}={v} overflows usize", source.display())))
    };
    let phys_layers = to_usize("block_count", int("block_count").unwrap_or(0))?;
    let loop_start = match int("loop_start") {
        Some(v) => Some(to_usize("loop_start", v)?),
        None => None,
    };
    let loop_end = match int("loop_end") {
        Some(v) => Some(to_usize("loop_end", v)?),
        None => None,
    };
    let loop_cycles = to_usize(
        "loop_cycles",
        int("loop_cycles").or_else(|| int("num_loops")).unwrap_or(1).max(1),
    )?;
    let loop_range = match (loop_start, loop_end) {
        (Some(ls), Some(le)) if ls < le && le <= phys_layers && loop_cycles > 1 => Some((ls, le)),
        _ => None,
    };
    let logical_layers = checked_logical_layers(phys_layers, loop_range, loop_cycles, source)?;
    let n_experts = to_usize("expert_count", int("expert_count").unwrap_or(0))?;
    let top_k = to_usize("expert_used_count", int("expert_used_count").unwrap_or(0))?;
    let has_mtp_cfg = int("nextn_predict_layers").unwrap_or(0) > 0;
    let is_mla = int("attention.kv_lora_rank").is_some();

    let (kv_heads_total, num_hybrid_layers) = match get("attention.head_count_kv") {
        Some(v) if v.as_array().is_some() => {
            let vals = v.as_array().and_then(|a| a.to_u64s()).unwrap_or_default();
            let hyb = vals.iter().filter(|&&x| x == 0).count();
            let sum = vals
                .iter()
                .try_fold(0u64, |acc, &x| acc.checked_add(x))
                .ok_or_else(|| {
                    Error::Format(format!(
                        "{}: GGUF attention.head_count_kv sum overflow",
                        source.display()
                    ))
                })?;
            let scaled = sum.checked_mul(loop_cycles as u64).ok_or_else(|| {
                Error::Format(format!(
                    "{}: GGUF head_count_kv * loop_cycles overflow",
                    source.display()
                ))
            })?;
            (scaled, hyb)
        }
        Some(v) => {
            let hk = v.as_u64().unwrap_or(0);
            let total = hk.checked_mul(logical_layers as u64).ok_or_else(|| {
                Error::Format(format!("{}: GGUF head_count_kv * layers overflow", source.display()))
            })?;
            (total, 0)
        }
        None => {
            let h_cnt = int("attention.head_count").unwrap_or(0);
            let total = h_cnt.checked_mul(logical_layers as u64).ok_or_else(|| {
                Error::Format(format!("{}: GGUF head_count * layers overflow", source.display()))
            })?;
            (total, 0)
        }
    };
    let heads = int("attention.head_count").unwrap_or(0);
    let key_len = int("attention.key_length")
        .or_else(|| int("embedding_length").and_then(|d| d.checked_div(heads)))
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
    Ok(ParsedArchMeta {
        arch,
        phys_layers,
        logical_layers,
        loop_range,
        loop_cycles,
        n_experts,
        top_k,
        tie_embeddings: None,
        num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: (num_hybrid_layers as u64)
            .saturating_mul(hybrid_state_per_layer),
        f16_kv_bpt,
        tq4_kv_bpt,
        has_mtp_cfg,
        is_mla,
    })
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
