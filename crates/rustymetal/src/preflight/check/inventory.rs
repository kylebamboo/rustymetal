//! Checked header-only weight inventory, Sushi padding/host-only classification, inline MTP
//! attribution (§6), and companion scale validation (§2) for `preflight::check`.

use super::sushi::SushiShardKind;
use crate::gguf::{GgmlType, Header as GgufHeader, Nvfp4ScaleError, TensorInfo as GgufTensor, check_nvfp4_scale_header, nvfp4_scale_base};
use crate::json::Json;
use crate::preflight::autotune::gguf_headers::{extract_gguf_blk_index, is_gguf_routed_expert};
use crate::preflight::autotune::headers::{
    ParsedArchMeta, extract_layer_index, is_hf_embed, is_hf_lm_head, is_hf_mtp, is_hf_routed_expert,
};
use crate::preflight::autotune::{ModelByteInventory, RegionWeightBytes};
use crate::preflight::{is_skipped_multimodal_safetensor, tensor_repacked_bytes};
use crate::safetensors::TensorInfo as StTensor;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Typed header-level failure during inventory or companion scale validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum InventoryError {
    Header(String),
    MissingScale { tensor: String, expected: String },
}

/// Weight-dtype summary collected alongside [`ModelByteInventory`] for emulation/headroom checks.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WeightDtypeFacts {
    pub(crate) has_fp4_weights: bool,
    pub(crate) has_fp8_weights: bool,
    pub(crate) is_unquantized_weights: bool,
}

/// One validated safetensors tensor carrying its originating shard classification.
#[derive(Clone, Debug)]
pub(crate) struct ShardedStTensor {
    pub(crate) info: StTensor,
    pub(crate) shard_kind: SushiShardKind,
}

/// True ONLY for Sushi alignment gap tensors: dtype `"U8"` and name `__pad__.<nonempty stem>.<decimal>`.
pub(crate) fn is_sushi_u8_padding(name: &str, dtype: &str) -> bool {
    if dtype != "U8" {
        return false;
    }
    let Some(rest) = name.strip_prefix("__pad__.") else {
        return false;
    };
    let Some((stem, idx)) = rest.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty() && !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit())
}

/// True for dedicated host-only PLE / Engram embedding tensors in safetensors checkpoints (§5).
pub(crate) fn is_host_only_safetensor(name: &str, shard_kind: SushiShardKind) -> bool {
    if shard_kind == SushiShardKind::HostOnly {
        return true;
    }
    if crate::safetensors::is_host_only_ple_safetensor(name) {
        return true;
    }
    let rel = name
        .strip_prefix("language_model.model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name);
    let Some(after_layers) = rel.strip_prefix("layers.") else {
        return false;
    };
    let Some((layer_str, tail)) = after_layers.split_once('.') else {
        return false;
    };
    if layer_str.is_empty() || layer_str.parse::<usize>().is_err() {
        return false;
    }
    matches!(
        tail,
        "engram.embed.weight"
            | "engram.embed.scale"
            | "engram.embed.scales"
            | "engram.embed.biases"
    ) || tail.starts_with("engram_layer.multi_head_embedding.")
}

/// True for GGUF inline MTP / NextN tensors (§6).
pub(crate) fn is_gguf_inline_mtp(name: &str, phys_layers: usize) -> bool {
    if name.starts_with("nextn.") {
        return true;
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
        && let Ok(idx) = idx_str.parse::<usize>()
    {
        if suffix.starts_with("nextn.") || suffix.starts_with("mtp.") {
            return true;
        }
        if phys_layers > 0 && idx >= phys_layers {
            return true;
        }
    }
    false
}

/// True for safetensors inline MTP tensors (§6): Sushi `mtp-*` shard, `mtp.0..2`/`model.mtp.*`,
/// or `model.layers.<n>.*` with `n >= phys_layers`.
pub(crate) fn is_safetensors_inline_mtp(
    name: &str,
    shard_kind: SushiShardKind,
    phys_layers: usize,
) -> bool {
    shard_kind == SushiShardKind::Mtp || is_hf_mtp(name, phys_layers)
}

fn checked_add_region(
    r: &mut RegionWeightBytes,
    nbytes: u64,
    is_routed: bool,
) -> core::result::Result<(), InventoryError> {
    let slot = if is_routed {
        &mut r.routed_expert_pool_bytes
    } else {
        &mut r.dense_bytes
    };
    *slot = slot
        .checked_add(nbytes)
        .ok_or_else(|| InventoryError::Header("region weight byte count overflows u64".into()))?;
    r.dense_bytes
        .checked_add(r.routed_expert_pool_bytes)
        .ok_or_else(|| InventoryError::Header("region total byte count overflows u64".into()))?;
    Ok(())
}

fn checked_add_u64(acc: &mut u64, n: u64, label: &str) -> core::result::Result<(), InventoryError> {
    *acc = acc
        .checked_add(n)
        .ok_or_else(|| InventoryError::Header(format!("{label} byte count overflows u64")))?;
    Ok(())
}

/// Validate GGUF NVFP4 companion scales and assemble a checked [`ModelByteInventory`].
pub(in crate::preflight) fn build_gguf_inventory(
    header: &GgufHeader,
    meta: &ParsedArchMeta,
    arch: &str,
) -> core::result::Result<(ModelByteInventory, WeightDtypeFacts), InventoryError> {
    let by_name: HashMap<&str, &GgufTensor> = header
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    let mut nvfp4_bases = HashSet::new();
    for t in &header.tensors {
        if t.ty == GgmlType::NVFP4 {
            let scale = t
                .name
                .strip_suffix(".weight")
                .and_then(|b| by_name.get(format!("{b}.scale").as_str()).copied());
            match check_nvfp4_scale_header(t, scale, arch) {
                Ok(()) => {
                    if let Some(b) = t.name.strip_suffix(".weight") {
                        nvfp4_bases.insert(b.to_string());
                    }
                }
                Err(Nvfp4ScaleError::MissingScale { tensor, expected_scale }) => {
                    return Err(InventoryError::MissingScale { tensor, expected: expected_scale });
                }
                Err(Nvfp4ScaleError::LoaderRefused { tensor, arch }) => {
                    return Err(InventoryError::Header(format!(
                        "NVFP4 tensor {tensor:?} on arch {arch:?} is refused by loader (re-convert with --tensor-type {tensor}=q8_0)"
                    )));
                }
                Err(Nvfp4ScaleError::InvalidScale { tensor, detail }) => {
                    return Err(InventoryError::Header(format!(
                        "invalid NVFP4 scale for {tensor:?}: {detail} (re-convert the model)"
                    )));
                }
            }
        }
    }

    let mut inv = ModelByteInventory {
        model_arch: meta.arch.clone(),
        arch_caps: meta.caps.clone(),
        num_layers: meta.logical_layers,
        num_hybrid_layers: meta.num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: meta.hybrid_state_bytes_per_slot_snapshot,
        f16_kv_bytes_per_token: meta
            .global_f16_kv_bpt
            .saturating_add(meta.swa_f16_kv_bpt)
            .saturating_add(meta.dsa_index_bpt),
        global_f16_kv_bpt: meta.global_f16_kv_bpt,
        swa_f16_kv_bpt: meta.swa_f16_kv_bpt,
        dsa_index_bpt: meta.dsa_index_bpt,
        dsa_top_k: meta.dsa_top_k,
        tq4_kv_bytes_per_token: (!meta.is_mla).then_some(meta.tq4_kv_bpt),
        has_mtp: meta.has_mtp_cfg,
        is_mla: meta.is_mla,
        ..ModelByteInventory::default()
    };

    let mk_region = |cycles: usize| RegionWeightBytes {
        cycles,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let (mut pre, mut looped, mut post, mut mtp) =
        (mk_region(1), mk_region(meta.loop_cycles.max(1)), mk_region(1), mk_region(1));
    let mut weight_classes = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut saw_output = false;
    let mut saw_mtp_tensor = false;
    let mut dtypes = WeightDtypeFacts { is_unquantized_weights: true, ..Default::default() };

    for t in &header.tensors {
        if !seen.insert(t.name.as_str()) {
            continue;
        }
        if crate::ple_store::is_ple_table_tensor_name(&t.name) {
            if t.name.ends_with(".weight") {
                checked_add_u64(&mut inv.host_only_ple_bytes, t.nbytes as u64, "host_only_ple")?;
            }
            continue;
        }
        if nvfp4_scale_base(&t.name).is_some_and(|b| nvfp4_bases.contains(b)) {
            continue;
        }
        if matches!(t.ty, GgmlType::NVFP4 | GgmlType::MXFP4) {
            dtypes.has_fp4_weights = true;
            dtypes.is_unquantized_weights = false;
        } else if !matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) && t.dims.len() >= 2 {
            dtypes.is_unquantized_weights = false;
        }

        let nbytes = tensor_repacked_bytes(t);
        checked_add_u64(&mut inv.resident_weight_bytes, nbytes, "resident_weight")?;

        if t.name == crate::gguf::keys::EMBED_NAME {
            checked_add_u64(&mut inv.embed_bytes, nbytes, "embed")?;
        } else if t.name == "output.weight" {
            saw_output = true;
            checked_add_u64(&mut inv.lm_head_read_bytes, nbytes, "lm_head")?;
        } else if is_gguf_inline_mtp(&t.name, meta.phys_layers) {
            saw_mtp_tensor = true;
            checked_add_region(&mut mtp, nbytes, is_gguf_routed_expert(&t.name))?;
        } else {
            let e = weight_classes.entry(format!("{:?}", t.ty).to_ascii_lowercase()).or_insert(0u64);
            *e = e.saturating_add(nbytes);
            let is_routed = is_gguf_routed_expert(&t.name);
            let target = match (meta.loop_range, extract_gguf_blk_index(&t.name)) {
                (Some((ls, _)), Some(l)) if l < ls => &mut pre,
                (Some((_, le)), Some(l)) if l < le => &mut looped,
                (Some(_), Some(_)) => &mut post,
                _ => &mut looped,
            };
            checked_add_region(target, nbytes, is_routed)?;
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
    Ok((inv, dtypes))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HfQuantFamily {
    None,
    Fp8,
    Fp4,
    AffineOrPacked,
}

fn find_quant_obj(obj: &Json) -> Option<&Json> {
    obj.get("quantization_config")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("quantization").filter(|v| !v.is_null()))
}

fn detect_hf_quant_family(cfg: &Json) -> HfQuantFamily {
    let Some(q) = find_quant_obj(cfg).or_else(|| cfg.get("text_config").and_then(find_quant_obj))
    else {
        return HfQuantFamily::None;
    };
    let tags: Vec<String> = ["quant_method", "quant_algo", "mode"]
        .into_iter()
        .filter_map(|k| q.get(k).and_then(Json::as_str))
        .map(str::to_ascii_lowercase)
        .collect();
    if tags.iter().any(|t| t.contains("fp4") || t == "mxfp4" || t == "nvfp4") {
        HfQuantFamily::Fp4
    } else if tags.iter().any(|t| t.contains("fp8") || t == "mxfp8") {
        HfQuantFamily::Fp8
    } else if !tags.is_empty() || q.get("bits").is_some() || q.get("group_size").is_some() {
        HfQuantFamily::AffineOrPacked
    } else {
        HfQuantFamily::None
    }
}

fn is_quantized_weight_for_family(dtype: &str, family: HfQuantFamily) -> bool {
    match family {
        HfQuantFamily::None => false,
        HfQuantFamily::Fp8 => matches!(dtype, "F8_E4M3" | "F8_E5M2"),
        HfQuantFamily::Fp4 => matches!(dtype, "U8" | "F8_E4M3" | "F8_E5M2"),
        HfQuantFamily::AffineOrPacked => {
            matches!(dtype, "U8" | "I8" | "U16" | "I16" | "U32" | "I32" | "F8_E4M3" | "F8_E5M2")
        }
    }
}

fn is_quantized_st_weight_dtype(dtype: &str) -> bool {
    matches!(dtype, "F8_E4M3" | "F8_E5M2" | "U8" | "I8" | "U32" | "I32" | "U16" | "I16")
}

fn is_companion_scale_name(name: &str) -> bool {
    name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_inv")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".scales")
        || name.ends_with(".scale")
        || name.ends_with("_scale")
        || name.ends_with("_scales")
        || name.ends_with("_scale_inv")
        || name.ends_with("_amax")
        || name.ends_with(".biases")
        || name.ends_with(".qzeros")
        || name.ends_with(".g_idx")
        || name.ends_with(".input_scale")
        || name.ends_with(".activation_scale")
}

fn is_valid_hf_scale_dtype(dtype: &str) -> bool {
    matches!(dtype, "F32" | "F16" | "BF16" | "F8_E8M0" | "F8_E4M3" | "U8")
}

fn has_valid_hf_companion(
    weight: &StTensor,
    by_name: &HashMap<&str, &StTensor>,
    family: HfQuantFamily,
) -> bool {
    let has_valid = |name: &str| {
        by_name
            .get(name)
            .is_some_and(|sc| is_valid_hf_scale_dtype(sc.dtype.as_str()))
    };
    if let Some(base) = weight.name.strip_suffix(".weight") {
        match family {
            HfQuantFamily::Fp8 => [
                format!("{base}.weight_scale"),
                format!("{base}.weight_scale_inv"),
                format!("{base}.scales"),
                format!("{base}.weight_amax"),
                format!("{base}.amax"),
                format!("{base}.scale"),
            ]
            .iter()
            .any(|c| has_valid(c)),
            HfQuantFamily::Fp4 => {
                // Two-level NVFP4 requires BOTH `.weight_scale` (block scale, e.g. F8_E4M3) and
                // `.weight_scale_2` (per-tensor scale, e.g. F32); MXFP4 uses `.scales` / `.scale`.
                let two_level = has_valid(&format!("{base}.weight_scale"))
                    && has_valid(&format!("{base}.weight_scale_2"));
                two_level
                    || has_valid(&format!("{base}.scales"))
                    || has_valid(&format!("{base}.scale"))
            }
            HfQuantFamily::AffineOrPacked => [
                format!("{base}.scales"),
                format!("{base}.weight_scale"),
                format!("{base}.weight_scale_inv"),
                format!("{base}.scale"),
                format!("{base}_amax"),
            ]
            .iter()
            .any(|c| has_valid(c)),
            HfQuantFamily::None => false,
        }
    } else if let Some(base) = weight.name.strip_suffix(".qweight") {
        has_valid(&format!("{base}.scales")) || has_valid(&format!("{base}.weight_scale"))
    } else {
        // Fused expert tensors without `.weight` suffix (e.g., `...experts.gate_up_proj`).
        let base = weight.name.as_str();
        if family == HfQuantFamily::Fp4 {
            let two_level = has_valid(&format!("{base}_weight_scale"))
                && has_valid(&format!("{base}_weight_scale_2"));
            two_level
                || has_valid(&format!("{base}_scales"))
                || has_valid(&format!("{base}_scale"))
                || has_valid(&format!("{base}.scales"))
        } else {
            [
                format!("{base}_scale"),
                format!("{base}_scales"),
                format!("{base}_scale_inv"),
                format!("{base}.scales"),
                format!("{base}_amax"),
            ]
            .iter()
            .any(|c| has_valid(c))
        }
    }
}

/// Validate safetensors companion scales (excluding filtered Sushi `U8 __pad__` gap tensors),
/// apply Sushi host-only PLE/Engram and §6 inline MTP billing, and build [`ModelByteInventory`].
pub(in crate::preflight) fn build_safetensors_inventory(
    cfg: &Json,
    meta: &ParsedArchMeta,
    raw_tensors: &[ShardedStTensor],
) -> core::result::Result<(ModelByteInventory, WeightDtypeFacts), InventoryError> {
    let quant_family = detect_hf_quant_family(cfg);

    // Filter out ONLY exact `U8 __pad__.<stem>.<decimal>` gap tensors before companion checks & billing.
    let mut filtered: Vec<&ShardedStTensor> = Vec::with_capacity(raw_tensors.len());
    let mut seen_names = HashSet::new();
    for st in raw_tensors {
        if is_sushi_u8_padding(&st.info.name, &st.info.dtype) {
            continue;
        }
        if !seen_names.insert(st.info.name.as_str()) {
            return Err(InventoryError::Header(format!(
                "duplicate tensor {:?} across safetensors shards",
                st.info.name
            )));
        }
        filtered.push(st);
    }

    // Companion scale check across all shards (including host-only Engram/PLE scales, excluding padding).
    let by_name: HashMap<&str, &StTensor> = filtered
        .iter()
        .map(|s| (s.info.name.as_str(), &s.info))
        .collect();
    if quant_family != HfQuantFamily::None {
        for st in &filtered {
            let t = &st.info;
            if is_skipped_multimodal_safetensor(&t.name) || is_companion_scale_name(&t.name) {
                continue;
            }
            if t.shape.len() < 2 || !is_quantized_weight_for_family(&t.dtype, quant_family) {
                continue;
            }
            // Match `.weight`, `.qweight`, or fused expert projections.
            let is_weight_like = t.name.ends_with(".weight")
                || t.name.ends_with(".qweight")
                || t.name.contains(".experts.");
            if !is_weight_like {
                continue;
            }
            if !has_valid_hf_companion(t, &by_name, quant_family) {
                return Err(InventoryError::MissingScale {
                    tensor: t.name.clone(),
                    expected: format!("{}.scales/.weight_scale", t.name.trim_end_matches(".weight")),
                });
            }
        }
    }

    let mut inv = ModelByteInventory {
        model_arch: meta.arch.clone(),
        arch_caps: meta.caps.clone(),
        num_layers: meta.logical_layers,
        num_hybrid_layers: meta.num_hybrid_layers,
        hybrid_state_bytes_per_slot_snapshot: meta.hybrid_state_bytes_per_slot_snapshot,
        f16_kv_bytes_per_token: meta
            .global_f16_kv_bpt
            .saturating_add(meta.swa_f16_kv_bpt)
            .saturating_add(meta.dsa_index_bpt),
        global_f16_kv_bpt: meta.global_f16_kv_bpt,
        swa_f16_kv_bpt: meta.swa_f16_kv_bpt,
        dsa_index_bpt: meta.dsa_index_bpt,
        dsa_top_k: meta.dsa_top_k,
        tq4_kv_bytes_per_token: (!meta.is_mla).then_some(meta.tq4_kv_bpt),
        has_mtp: meta.has_mtp_cfg,
        is_mla: meta.is_mla,
        ..ModelByteInventory::default()
    };

    let mk_region = |cycles: usize| RegionWeightBytes {
        cycles,
        n_experts: meta.n_experts,
        top_k: meta.top_k,
        ..Default::default()
    };
    let (mut pre, mut looped, mut post, mut mtp) =
        (mk_region(1), mk_region(meta.loop_cycles.max(1)), mk_region(1), mk_region(1));
    let mut weight_classes = BTreeMap::new();
    let mut saw_lm_head = false;
    let mut lm_head_file_bytes = 0u64;
    let mut saw_mtp_tensor = false;
    let mut dtypes = WeightDtypeFacts {
        has_fp4_weights: quant_family == HfQuantFamily::Fp4,
        has_fp8_weights: quant_family == HfQuantFamily::Fp8,
        is_unquantized_weights: quant_family == HfQuantFamily::None,
    };

    for st in &filtered {
        let t = &st.info;
        let nbytes = t
            .end
            .checked_sub(t.begin)
            .ok_or_else(|| InventoryError::Header(format!("invalid offsets on {:?}", t.name)))?
            as u64;
        if is_skipped_multimodal_safetensor(&t.name) {
            continue;
        }
        if is_host_only_safetensor(&t.name, st.shard_kind) {
            checked_add_u64(&mut inv.host_only_ple_bytes, nbytes, "host_only_ple")?;
            continue;
        }
        if !is_companion_scale_name(&t.name) && matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E5M2") {
            dtypes.has_fp8_weights = true;
            dtypes.is_unquantized_weights = false;
        } else if !is_companion_scale_name(&t.name)
            && is_quantized_st_weight_dtype(&t.dtype)
            && t.shape.len() >= 2
        {
            dtypes.is_unquantized_weights = false;
        }

        checked_add_u64(&mut inv.resident_weight_bytes, nbytes, "resident_weight")?;

        if is_hf_embed(&t.name) {
            checked_add_u64(&mut inv.embed_bytes, nbytes, "embed")?;
        } else if is_hf_lm_head(&t.name) {
            saw_lm_head = true;
            checked_add_u64(&mut lm_head_file_bytes, nbytes, "lm_head_file")?;
            checked_add_u64(&mut inv.lm_head_read_bytes, nbytes, "lm_head")?;
        } else if is_safetensors_inline_mtp(&t.name, st.shard_kind, meta.phys_layers) {
            saw_mtp_tensor = true;
            checked_add_region(&mut mtp, nbytes, is_hf_routed_expert(&t.name))?;
        } else {
            let e = weight_classes.entry(t.dtype.to_ascii_lowercase()).or_insert(0u64);
            *e = e.saturating_add(nbytes);
            let is_routed = is_hf_routed_expert(&t.name);
            let target = match (meta.loop_range, extract_layer_index(&t.name)) {
                (Some((ls, _)), Some(l)) if l < ls => &mut pre,
                (Some((_, le)), Some(l)) if l < le => &mut looped,
                (Some(_), Some(_)) => &mut post,
                _ => &mut looped,
            };
            checked_add_region(target, nbytes, is_routed)?;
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
    Ok((inv, dtypes))
}
