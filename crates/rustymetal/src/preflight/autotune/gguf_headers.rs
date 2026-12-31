//! Header-only GGUF inventory and split-shard validation helpers for [`super::ModelByteInventory`].
//!
//! Strictly plain `std::fs::File` bounded reads via `gguf::parse_header_from_file` (zero `mmap`,
//! zero runtime GPU probes, non-blocking `O_NONBLOCK` open on Unix).

use super::headers::{
    ParsedArchMeta, add_tensor_to_region, checked_logical_layers, count_weight_class,
    topology_subkind,
    validate_kv_geometry,
};
use super::caps::{
    default_glm5_kda_layers, glm5_kda_layer, is_glm_loop, kda_snapshot_bytes,
    layer_visits, observed_swa_period, periodic_swa_layers,
};
use super::{ArchTuneCaps, ModelByteInventory, RegionWeightBytes, model_kv_quant_cap};
use crate::gguf::HeaderArch;
use crate::gguf::keys::{ARCHITECTURE, EMBED_NAME};
use crate::gguf::{
    Arch, ArrayValue, GgmlType, GgufPrimaryHeader, Header as GgufHeader, Value as GgufValue,
};
use crate::preflight::tensor_repacked_bytes;
use crate::{Error, Result};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// Hard upper bound on GGUF split shard count (`split.count <= 1024`).
const MAX_GGUF_SPLIT_SHARDS: usize = 1024;

pub(super) fn detect_gguf_arch(path: &Path) -> Option<String> {
    let h = crate::gguf::parse_header_from_file(path).ok()?;
    gguf_str(&h.metadata, ARCHITECTURE).map(str::to_string)
}

pub(super) fn inventory_from_gguf(path: &Path) -> Result<ModelByteInventory> {
    let primary = GgufPrimaryHeader::read(path)?;
    let header = primary.header();
    // Report inventory metadata errors before the opener starts discovering sibling shards.
    validate_gguf_split_meta(path, &header.metadata, header.tensors.is_empty())?;
    let plan = primary.into_open_plan(&Default::default())?;
    inventory_from_gguf_plan(&plan)
}

pub(super) fn inventory_from_gguf_plan(plan: &crate::gguf::GgufHeaderPlan) -> Result<ModelByteInventory> {
    let path = plan.path();
    let header = plan.header();
    let meta = parse_gguf_meta(header, path)?;
    let all_tensors = &header.tensors;
    let nvfp4_bases: HashSet<String> = all_tensors
        .iter()
        .filter(|t| t.ty == GgmlType::NVFP4)
        .filter_map(|t| t.name.strip_suffix(".weight").map(str::to_string))
        .collect();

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
    let mut weight_classes = BTreeMap::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut saw_output = false;
    let mut saw_mtp_tensor = false;

    for t in all_tensors {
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

        if t.name == EMBED_NAME {
            inv.embed_bytes = inv.embed_bytes.saturating_add(nbytes);
        } else if t.name == "output.weight" {
            saw_output = true;
            inv.lm_head_read_bytes = inv.lm_head_read_bytes.saturating_add(nbytes);
        } else if plan.is_mtp(&t.name) {
            saw_mtp_tensor = true;
            add_tensor_to_region(&mut mtp, nbytes, is_gguf_routed_expert(&t.name));
        } else {
            count_weight_class(&mut weight_classes, format!("{:?}", t.ty).to_ascii_lowercase(), nbytes);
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
    meta.finish_inventory(&mut inv, &weight_classes);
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

pub(crate) fn validate_gguf_split_meta(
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

pub(crate) fn parse_gguf_split_shard1_parts(path: &Path, count: usize) -> Result<(PathBuf, String, String)> {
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

pub(in crate::preflight) fn parse_gguf_meta(h: &GgufHeader, source: &Path) -> Result<ParsedArchMeta> {
    let arch = gguf_str(&h.metadata, ARCHITECTURE)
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
    let id = HeaderArch::from_tag(&arch);
    let blocks = to_usize("block_count", int("block_count").unwrap_or(0))?;
    let mtp_layers = to_usize("nextn_predict_layers", int("nextn_predict_layers").unwrap_or(0))?;
    let phys_layers = blocks.checked_sub(mtp_layers).ok_or_else(|| {
        Error::Format(format!("{}: block_count must exceed nextn_predict_layers", source.display()))
    })?;
    let glm5 = id == HeaderArch::GLM5 && arch != "kimi-linear";
    let looped = is_glm_loop(&arch);
    let start = int("loop_start").or_else(|| int("loop.start"));
    let end = int("loop_end").or_else(|| int("loop.end"));
    let cycles = int("loop_cycles").or_else(|| int("num_loops")).or_else(|| int("loop.count"));
    let has_glm_loop = looped || (glm5 && (start.is_some() || end.is_some() || cycles.is_some()
        || get("loop_swa_window").is_some()));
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
    let visits = |i| layer_visits(i, loop_range, loop_cycles);
    let n_experts = to_usize("expert_count", int("expert_count").unwrap_or(0))?;
    let top_k = to_usize("expert_used_count", int("expert_used_count").or_else(|| {
        get("expert_used_count")?.as_array()?.to_u64s()?.into_iter().find(|&x| x > 0)
    }).unwrap_or(0))?;
    let has_mtp_cfg = mtp_layers > 0;
    let is_mla = int("attention.kv_lora_rank").is_some() || id == HeaderArch::GLM5;
    let hidden = int("embedding_length").unwrap_or(0);
    let heads = int("attention.head_count").unwrap_or(0);
    let key_len = int("attention.key_length")
        .or_else(|| hidden.checked_div(heads)).unwrap_or(0);
    let val_len = int("attention.value_length").unwrap_or(key_len);
    let shared_kv = if id == HeaderArch::GEMMA4 {
        to_usize("attention.shared_kv_layers", int("attention.shared_kv_layers").unwrap_or(0))?
    } else {
        0
    };
    let cache_layers = phys_layers.checked_sub(shared_kv).filter(|&n| n > 0).ok_or_else(|| {
        Error::Format(format!("{}: missing layer count in model metadata or no donor KV layers", source.display()))
    })?;
    let ple_or_shared = shared_kv > 0 || int("embedding_length_per_layer_input").unwrap_or(0) > 0
        || h.tensors.iter().any(|t| crate::ple_store::is_ple_table_tensor_name(&t.name));

    let kv_meta = get("attention.head_count_kv");
    let per_layer = kv_meta.and_then(GgufValue::as_array).map(|a| {
        a.to_u64s().filter(|v| v.len() >= cache_layers).ok_or_else(|| {
            Error::Format(format!("{}: invalid GGUF attention.head_count_kv array", source.display()))
        })
    }).transpose()?;
    let scalar_kv = kv_meta.and_then(GgufValue::as_u64).unwrap_or(heads);
    let pattern = get("attention.sliding_window_pattern");
    let pattern_array = pattern.and_then(GgufValue::as_array).map(|a| {
        a.as_bools().filter(|v| v.len() >= cache_layers).ok_or_else(|| {
            Error::Format(format!("{}: invalid GGUF attention.sliding_window_pattern array", source.display()))
        })
    }).transpose()?;
    let window = int("attention.sliding_window").unwrap_or(0);
    let uniform_swa = window > 0
        && int("context_length").is_none_or(|ctx| window < ctx)
        && matches!(Arch::check_supported(&arch), Ok(Arch::Llama | Arch::Phi3));
    let has_swa = uniform_swa || (window > 0 && matches!(
        id, HeaderArch::LLAMA4 | HeaderArch::GEMMA4 | HeaderArch::INKLING2 | HeaderArch::MUSE | HeaderArch::GPT_OSS
    ));
    let pattern_period = pattern.and_then(GgufValue::as_u64).unwrap_or(match id {
        HeaderArch::GEMMA4 => 6,
        HeaderArch::MUSE => 4,
        HeaderArch::GPT_OSS => 2,
        _ => 0,
    }) as usize;
    // Muse and Gemma 4 use a zero period for an all-global schedule, like period one.
    let pattern_period = if pattern_period == 0 && matches!(id, HeaderArch::MUSE | HeaderArch::GEMMA4) {
        1
    } else {
        pattern_period
    };
    let is_swa = |i: usize| has_swa && pattern_array.as_ref().map_or_else(
        || pattern_period == 0 || i % pattern_period != pattern_period - 1,
        |v| v[i],
    );
    let mut swa_layers = 0usize;
    let mut swa_heads = 0u64;
    let mut kv_heads_total = 0u64;
    let mut min_kv_heads = None;
    let mut num_hybrid_layers = 0;
    if let Some(counts) = per_layer.as_ref() {
        for (i, &count) in counts.iter().take(cache_layers).enumerate() {
            let visits = visits(i);
            if count == 0 {
                if id == HeaderArch::GEMMA4 {
                    return Err(Error::Format(format!("Gemma 4 donor layer {i} has zero KV heads")));
                }
                num_hybrid_layers += visits;
                continue;
            }
            let heads = count.checked_mul(visits as u64)
                .and_then(|n| kv_heads_total.checked_add(n).map(|total| (n, total)))
                .ok_or_else(|| Error::Format(format!("{}: GGUF attention.head_count_kv sum overflow", source.display())))?;
            kv_heads_total = heads.1;
            min_kv_heads = Some(min_kv_heads.map_or(count, |n: u64| n.min(count)));
            if is_swa(i) {
                swa_heads += heads.0;
                swa_layers += visits;
            }
        }
    } else {
        let attention_layers = logical_layers - shared_kv;
        swa_layers = if !has_swa {
            0
        } else if let Some(pattern) = &pattern_array {
            pattern.iter().take(cache_layers).enumerate().filter(|&(_, &swa)| swa)
                .map(|(i, _)| visits(i)).sum()
        } else {
            let donor_range = loop_range.map(|(start, end)| (start.min(cache_layers), end.min(cache_layers)));
            periodic_swa_layers(cache_layers, pattern_period, donor_range, loop_cycles)
        };
        kv_heads_total = scalar_kv.checked_mul(attention_layers as u64).ok_or_else(|| {
            Error::Format(format!("{}: GGUF head_count_kv * layers overflow", source.display()))
        })?;
        swa_heads = scalar_kv * swa_layers as u64;
        min_kv_heads = Some(scalar_kv);
    }
    let mut caps = ArchTuneCaps::for_arch(id, true);
    let mut swa_window = window as usize;
    if glm5 {
        let interval = int("full_attention_interval").unwrap_or(4).max(1) as usize;
        caps.full_attention_interval = Some(interval);
        caps.index_kpool = Some(int("attention.index_kpool").or_else(|| int("index_kpool")).unwrap_or(if has_glm_loop { 1 } else { 4 }) as usize);
        caps.index_topk = Some(int("attention.index_topk").or_else(|| int("attention.indexer.top_k")).or_else(|| int("index_topk")).unwrap_or(2048) as usize);
        caps.hc_mult = Some(int("hc_mult").or_else(|| int("mhc.stream_count"))
            .or_else(|| int("hyper_connection.count")).unwrap_or(if looped { 1 } else { 4 }) as usize);
        let physical_kda = match get("layer_types") {
            Some(value) => {
                let kinds = gguf_glm5_kda_schedule(&arch, value, phys_layers)?;
                num_hybrid_layers = kinds.iter().enumerate().filter(|&(_, &kda)| kda)
                    .map(|(i, _)| visits(i)).sum();
                kinds.into_iter().filter(|&kda| kda).count()
            }
            None if looped => {
                num_hybrid_layers = 0;
                0
            }
            None => {
                num_hybrid_layers = default_glm5_kda_layers(phys_layers, interval, loop_range, loop_cycles);
                default_glm5_kda_layers(phys_layers, interval, None, 1)
            }
        };
        if has_glm_loop {
            swa_layers = (logical_layers - phys_layers) - (num_hybrid_layers - physical_kda);
            swa_window = int("loop_swa_window").or_else(|| int("attention.sliding_window")).unwrap_or(128) as usize;
        }
    }
    let cached = logical_layers - shared_kv - num_hybrid_layers;
    caps.global_layer_count = cached - swa_layers;
    caps.swa_layer_count = swa_layers;
    caps.swa_window = (swa_layers > 0).then_some(swa_window);
    caps.min_kv_heads = if is_mla { 1 } else { min_kv_heads.unwrap_or(0) as usize };
    let swa_dim = int("attention.key_length_swa").unwrap_or(key_len);
    caps.max_head_dim = if is_mla {
        int("attention.kv_lora_rank").unwrap_or(512)
            .saturating_add(int("rope.dimension_count").unwrap_or(64)) as usize
    } else if swa_layers == 0 {
        key_len as usize
    } else if caps.global_layer_count == 0 {
        swa_dim as usize
    } else {
        key_len.max(swa_dim) as usize
    };
    caps.supports_batched_decode = match id {
        HeaderArch::GEMMA4 => !ple_or_shared,
        HeaderArch::MUSE | HeaderArch::NEMO_CHONK => false,
        _ => caps.supports_batched_decode,
    };
    caps.kv_quant_cap = model_kv_quant_cap(
        id, &caps, uniform_swa, int("attention.sliding_window").unwrap_or(8192) > 0, key_len as usize,
    );
    let period = has_swa.then(|| pattern_array.as_ref().map_or(Some(pattern_period), |v| {
        observed_swa_period(v.iter().take(phys_layers).copied())
    })).flatten();
    let subkind = topology_subkind(id, ple_or_shared, period, (num_hybrid_layers, caps.hc_mult.unwrap_or(1)), (n_experts, top_k));
    let (global, swa) = if is_mla {
        let row = caps.max_head_dim as u64;
        ((caps.global_layer_count as u64).saturating_mul(row), (swa_layers as u64).saturating_mul(row))
    } else {
        let global = (kv_heads_total - swa_heads).saturating_mul(key_len.saturating_add(val_len));
        let swa_value = int("attention.value_length_swa").unwrap_or(swa_dim);
        (global, swa_heads.saturating_mul(swa_dim.saturating_add(swa_value)))
    };
    let (index_dim, dsa_top_k) = if id == HeaderArch::NEMO_CHONK {
        (int("attention.indexer.key_length").unwrap_or(128), Some(int("attention.indexer.top_k").unwrap_or(2048) as usize))
    } else if glm5 && int("attention.index_head_count").or_else(|| int("index_head_count")).unwrap_or(0) > 0 {
        let dim = int("attention.index_head_dim").or_else(|| int("index_head_dim"))
            .unwrap_or(if is_glm_loop(&arch) { 128 } else { 64 });
        (dim, caps.index_topk)
    } else {
        (0, None)
    };
    let mut index_layers = caps.global_layer_count;
    if glm5
        && let Some(ArrayValue::String(types)) = get("attention.indexer_types")
            .or_else(|| get("indexer_types")).and_then(GgufValue::as_array)
    {
        index_layers = types.iter().filter(|kind| kind.as_str() == "full").count();
    }
    let dsa_index_bpt = (index_layers as u64).saturating_mul(index_dim).saturating_mul(4);
    let d_state = int("ssm.state_size").unwrap_or(128);
    let d_inner = int("ssm.inner_size").or_else(|| int("embedding_length")).unwrap_or(2048);
    let hybrid_state_per_layer = if glm5 {
        let hv = int("kda.num_v_heads").or_else(|| int("ssm.time_step_rank")).unwrap_or(heads);
        let hk = int("kda.num_k_heads").or_else(|| int("ssm.group_count")).unwrap_or(hv);
        let dk = int("kda.head_k_dim").unwrap_or(d_state);
        let dv = int("kda.head_v_dim").or_else(|| int("ssm.inner_size").map(|v| v / hv.max(1))).unwrap_or(dk);
        let conv = int("kda.conv_kernel").or_else(|| int("ssm.conv_kernel")).unwrap_or(4);
        kda_snapshot_bytes(hk, hv, dk, dv, conv)
    } else if id == HeaderArch::NEMO_CHONK {
        let groups = int("ssm.group_count").unwrap_or(0);
        let heads = int("ssm.time_step_rank").unwrap_or(groups);
        let dv = d_inner.checked_div(heads).unwrap_or(0);
        let state = heads.saturating_mul(dv).saturating_mul(d_state).saturating_mul(4);
        let channels = heads.saturating_mul(d_state.saturating_add(3u64.saturating_mul(d_state.saturating_add(dv))));
        let conv = int("ssm.conv_kernel").unwrap_or(4).saturating_sub(1).saturating_mul(channels).saturating_mul(2);
        state.saturating_add(conv)
    } else {
        d_state.saturating_mul(d_inner).saturating_mul(4)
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
        tie_embeddings: None,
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

fn gguf_glm5_kda_schedule(arch: &str, value: &GgufValue, layers: usize) -> Result<Vec<bool>> {
    let key = format!("{arch}.layer_types");
    let kinds = match value.as_array() {
        Some(ArrayValue::String(values)) => values.iter().map(|v| glm5_kda_layer(v)).collect::<Result<Vec<_>>>()?,
        Some(ArrayValue::U32(values)) => values.iter().map(|&v| v == 0).collect(),
        _ => return Err(Error::Format(format!("{key} must be a string or u32 array"))),
    };
    if kinds.len() != layers {
        return Err(Error::Format(format!("{key} length {} != block_count {layers}", kinds.len())));
    }
    Ok(kinds)
}

pub(in crate::preflight) fn is_gguf_routed_expert(name: &str) -> bool {
    if name.contains("_shexp.") || name.contains("shared_expert") {
        return false;
    }
    name.contains("_exps.") || name.contains(".experts.")
}



pub(in crate::preflight) fn extract_gguf_blk_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

impl ModelByteInventory {
    /// Estimated device weight residency after host embedding and bundled-MTP placement.
    pub fn effective_resident_bytes(&self, offload_embed: bool, skip_mtp: bool) -> u64 {
        self.resident_weight_bytes.saturating_sub(self.excluded_bytes(offload_embed, skip_mtp))
    }

    /// Estimated non-streamable device weight bytes after placement.
    pub fn effective_spine_bytes(&self, offload_embed: bool, skip_mtp: bool) -> u64 {
        self.spine_resident_bytes().saturating_sub(self.excluded_bytes(offload_embed, skip_mtp))
    }

    fn excluded_bytes(&self, offload_embed: bool, skip_mtp: bool) -> u64 {
        let embed = if offload_embed && !self.tied_embeddings { self.embed_bytes } else { 0 };
        let mtp = if skip_mtp { self.mtp_region.as_ref().map_or(0, RegionWeightBytes::resident_bytes) } else { 0 };
        embed.saturating_add(mtp)
    }
}
