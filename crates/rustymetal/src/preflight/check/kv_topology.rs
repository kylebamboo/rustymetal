//! Header-derived KV topology and inline MTP auxiliary residency extraction for GGUF and
//! HuggingFace checkpoints.

use super::kv::{CheckKvTopology, KvGroupKind, KvLayerGroup};
use crate::gguf::{Arch, Header as GgufHeader, HeaderArch, Value as GgufValue};
use crate::json::Json;
use crate::preflight::autotune::headers::ParsedArchMeta;
use reference::dtype::Dtype;
use std::collections::BTreeMap;

/// Matches `preflight::autotune::caps::layer_visits`, including full-stack repeats when
/// `loop_range` is `None`.
fn layer_visits(i: usize, loop_range: Option<(usize, usize)>, loop_cycles: usize) -> usize {
    let cycles = loop_cycles.max(1);
    match loop_range {
        Some((ls, le)) if i < ls || i >= le => 1,
        _ => cycles,
    }
}

fn push_or_merge_group(groups: &mut Vec<KvLayerGroup>, template: KvLayerGroup, add: usize) -> usize {
    if let Some((idx, existing)) = groups.iter_mut().enumerate().find(|(_, g)| {
        g.kv_heads == template.kv_heads
            && g.k_dim == template.k_dim
            && g.v_dim == template.v_dim
            && g.kind == template.kind
            && g.shared_k_eq_v == template.shared_k_eq_v
            && g.index_dim == template.index_dim
            && g.index_kpool == template.index_kpool
    }) {
        existing.count = existing.count.saturating_add(add);
        idx
    } else {
        let mut g = template;
        g.count = add;
        groups.push(g);
        groups.len() - 1
    }
}

/// First and last attention group indices in logical execution order.
///
/// Whether `loop_range` repeats an interior span or repeats the full stack (`None`), every cycle
/// visits the same ordered physical slice, so one `O(n)` scan of physical layers always yields the
/// exact logical first and last attention slots regardless of `loop_cycles`.
fn logical_first_last_group(layer_group: &[Option<usize>]) -> (Option<usize>, Option<usize>) {
    let mut first = None;
    let mut last = None;
    for gi in layer_group.iter().copied().flatten() {
        if first.is_none() {
            first = Some(gi);
        }
        last = Some(gi);
    }
    (first, last)
}

fn parse_blk_kv_tensor(name: &str) -> Option<(usize, bool)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_s, suffix) = rest.split_once('.')?;
    let is_v = match suffix {
        "attn_k.weight" => false,
        "attn_v.weight" => true,
        _ => return None,
    };
    if idx_s.is_empty() || (idx_s.len() > 1 && idx_s.starts_with('0')) {
        return None;
    }
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, is_v))
}

/// Infer Gemma 4 global donor `K == V` backing strictly from donor tensor evidence
/// (`gguf/gemma4.rs:533-568`) in `O(|h.tensors|)` time, never looping over untrusted `cache_layers`.
fn infer_gemma4_gguf_global_k_eq_v(
    h: &GgufHeader,
    cache_layers: usize,
    has_swa: bool,
    pattern_array: Option<&[bool]>,
    pattern_period: usize,
    is_swa: &dyn Fn(usize) -> bool,
) -> core::result::Result<bool, String> {
    let expected_global_donors = if !has_swa {
        cache_layers
    } else if let Some(pat) = pattern_array {
        pat.iter().take(cache_layers).filter(|&&swa| !swa).count()
    } else {
        cache_layers.checked_div(pattern_period).unwrap_or(0)
    };

    let mut per_layer: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
    for t in &h.tensors {
        let Some((idx, is_v)) = parse_blk_kv_tensor(&t.name) else { continue };
        if idx >= cache_layers {
            continue;
        }
        let entry = per_layer.entry(idx).or_insert((false, false));
        if is_v {
            entry.1 = true;
        } else {
            entry.0 = true;
        }
    }

    let mut seen_global_donors = 0usize;
    let mut global_donor_has_v: Option<bool> = None;
    for (idx, (has_k, has_v)) in per_layer {
        if is_swa(idx) {
            if has_k && !has_v {
                return Err(format!(
                    "Gemma 4 SWA donor layer {idx} is missing required blk.{idx}.attn_v.weight"
                ));
            }
            continue;
        }
        seen_global_donors += 1;
        match global_donor_has_v {
            None => global_donor_has_v = Some(has_v),
            Some(prev) if prev == has_v => {}
            Some(_) => {
                return Err(format!(
                    "Gemma 4 GGUF has inconsistent attn_v.weight across global donor layers (layer {idx})"
                ));
            }
        }
    }
    if seen_global_donors < expected_global_donors {
        return Err(
            "Gemma 4 global donor layer lacks attn_k/attn_v tensor evidence to determine K=V sharing"
                .into(),
        );
    }
    Ok(global_donor_has_v == Some(false))
}

pub(in crate::preflight) fn build_gguf_kv_topology(
    h: &GgufHeader,
    meta: &ParsedArchMeta,
    arch: &str,
) -> CheckKvTopology {
    let get = |k: &str| h.get(&format!("{arch}.{k}"));
    let get_u64 = |k: &str| get(k).and_then(GgufValue::as_u64);
    let id = HeaderArch::from_tag(arch);
    let is_csa2 = arch == "deepseek41";
    let hidden = get_u64("embedding_length").unwrap_or(0) as usize;
    let heads = get_u64("attention.head_count").unwrap_or(0) as usize;
    let key_dim = get_u64("attention.key_length")
        .map(|v| v as usize)
        .unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0));
    let val_dim = get_u64("attention.value_length").map(|v| v as usize).unwrap_or(key_dim);
    let swa_k = get_u64("attention.key_length_swa").map(|v| v as usize).unwrap_or(key_dim);
    let swa_v = get_u64("attention.value_length_swa").map(|v| v as usize).unwrap_or(swa_k);

    let shared_kv = if id == HeaderArch::GEMMA4 {
        get_u64("attention.shared_kv_layers").unwrap_or(0) as usize
    } else {
        0
    };
    let cache_layers = meta.phys_layers.saturating_sub(shared_kv);

    let pattern = get("attention.sliding_window_pattern");
    let pattern_array = pattern
        .and_then(GgufValue::as_array)
        .and_then(|a| a.as_bools())
        .filter(|v| v.len() >= cache_layers);
    let window = get_u64("attention.sliding_window").unwrap_or(0);
    let uniform_swa_flag = window > 0
        && get_u64("context_length").is_none_or(|ctx| window < ctx)
        && matches!(Arch::check_supported(arch), Ok(Arch::Llama | Arch::Phi3));
    let has_swa = uniform_swa_flag
        || (window > 0
            && matches!(
                id,
                HeaderArch::LLAMA4
                    | HeaderArch::GEMMA4
                    | HeaderArch::INKLING2
                    | HeaderArch::MUSE
                    | HeaderArch::GPT_OSS
            ));
    let raw_period = pattern.and_then(GgufValue::as_u64).unwrap_or(match id {
        HeaderArch::GEMMA4 => 6,
        HeaderArch::MUSE => 4,
        HeaderArch::GPT_OSS => 2,
        _ => 0,
    }) as usize;
    let pattern_period = if raw_period == 0 && matches!(id, HeaderArch::MUSE | HeaderArch::GEMMA4) {
        1
    } else {
        raw_period
    };
    let is_swa = |i: usize| -> bool {
        has_swa
            && pattern_array.as_ref().map_or_else(
                || pattern_period == 0 || i % pattern_period != pattern_period - 1,
                |v| v[i],
            )
    };

    let mut layout_unknown: Option<String> = None;
    let shared_k_eq_v = if id == HeaderArch::GEMMA4 && !meta.is_mla {
        match infer_gemma4_gguf_global_k_eq_v(
            h,
            cache_layers,
            has_swa,
            pattern_array,
            pattern_period,
            &is_swa,
        ) {
            Ok(keqv) => keqv,
            Err(reason) => {
                layout_unknown = Some(reason);
                false
            }
        }
    } else {
        false
    };

    let index_dim = if meta.dsa_index_bpt > 0 && meta.caps.global_layer_count > 0 {
        (meta.dsa_index_bpt / 4 / meta.caps.global_layer_count as u64) as usize
    } else {
        0
    };

    let mut groups = Vec::new();
    let mut first_attn_group = None;
    let mut last_attn_group = None;

    if meta.is_mla {
        let latent = meta.caps.max_head_dim;
        if meta.caps.global_layer_count > 0 && latent > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.global_layer_count,
                kv_heads: 1,
                k_dim: latent,
                v_dim: 0,
                kind: KvGroupKind::Mla { latent_dim: latent },
                shared_k_eq_v: true,
                index_dim,
                index_kpool: meta.caps.index_kpool,
            });
        }
        if meta.caps.swa_layer_count > 0 && latent > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.swa_layer_count,
                kv_heads: 1,
                k_dim: latent,
                v_dim: 0,
                kind: KvGroupKind::Mla { latent_dim: latent },
                shared_k_eq_v: true,
                index_dim: 0,
                index_kpool: None,
            });
        }
    } else if layout_unknown.is_none() {
        let kv_meta = get("attention.head_count_kv");
        let per_layer = kv_meta
            .and_then(GgufValue::as_array)
            .and_then(|a| a.to_u64s())
            .filter(|v| v.len() >= cache_layers);
        let swa_kind = KvGroupKind::Swa {
            window: meta.caps.swa_window.unwrap_or(512),
            ring: meta.caps.swa_storage_is_ring,
        };

        if let Some(counts) = per_layer {
            let mut layer_group: Vec<Option<usize>> = vec![None; cache_layers];
            for (i, &cnt) in counts.iter().take(cache_layers).enumerate() {
                let kv_h = match usize::try_from(cnt) {
                    Ok(0) => continue,
                    Ok(v) => v,
                    Err(_) => {
                        layout_unknown = Some("GGUF attention.head_count_kv overflows usize".into());
                        break;
                    }
                };
                let visits = layer_visits(i, meta.loop_range, meta.loop_cycles);
                let swa = is_swa(i);
                let (k_d, v_d) = if swa { (swa_k, swa_v) } else { (key_dim, val_dim) };
                if k_d == 0 || (!shared_k_eq_v && v_d == 0) {
                    continue;
                }
                let tmpl = KvLayerGroup {
                    count: 0,
                    kv_heads: kv_h,
                    k_dim: k_d,
                    v_dim: v_d,
                    kind: if swa { swa_kind } else { KvGroupKind::Global },
                    shared_k_eq_v: !swa && shared_k_eq_v,
                    index_dim: if swa { 0 } else { index_dim },
                    index_kpool: if swa { None } else { meta.caps.index_kpool },
                };
                let gi = push_or_merge_group(&mut groups, tmpl, visits);
                layer_group[i] = Some(gi);
            }
            if layout_unknown.is_none() {
                (first_attn_group, last_attn_group) = logical_first_last_group(&layer_group);
            }
        } else {
            let scalar_kv = kv_meta
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .unwrap_or(heads);
            let mut global_idx = None;
            let mut swa_idx = None;
            if meta.caps.global_layer_count > 0 && scalar_kv > 0 && key_dim > 0 {
                global_idx = Some(groups.len());
                groups.push(KvLayerGroup {
                    count: meta.caps.global_layer_count,
                    kv_heads: scalar_kv,
                    k_dim: key_dim,
                    v_dim: val_dim,
                    kind: KvGroupKind::Global,
                    shared_k_eq_v,
                    index_dim,
                    index_kpool: meta.caps.index_kpool,
                });
            }
            if meta.caps.swa_layer_count > 0 && scalar_kv > 0 && swa_k > 0 {
                swa_idx = Some(groups.len());
                groups.push(KvLayerGroup {
                    count: meta.caps.swa_layer_count,
                    kv_heads: scalar_kv,
                    k_dim: swa_k,
                    v_dim: swa_v,
                    kind: swa_kind,
                    shared_k_eq_v: false,
                    index_dim: 0,
                    index_kpool: None,
                });
            }
            if cache_layers > 0 && !groups.is_empty() {
                first_attn_group = if is_swa(0) { swa_idx.or(global_idx) } else { global_idx.or(swa_idx) };
                last_attn_group = if is_swa(cache_layers - 1) {
                    swa_idx.or(global_idx)
                } else {
                    global_idx.or(swa_idx)
                };
            }
        }
    }

    let uniform_swa = meta.caps.swa_layer_count > 0 && meta.caps.global_layer_count == 0;
    CheckKvTopology {
        groups,
        store_dtype: Dtype::BF16,
        kv_quant_cap: meta.caps.kv_quant_cap,
        is_mla: meta.is_mla,
        is_csa2,
        hybrid_state_bytes_per_slot: meta.hybrid_state_bytes_per_slot_snapshot,
        uniform_swa,
        first_attn_group,
        last_attn_group,
        layout_unknown,
    }
}

pub(in crate::preflight) fn build_hf_kv_topology(
    cfg: &Json,
    meta: &ParsedArchMeta,
    arch: Option<&str>,
) -> CheckKvTopology {
    let text = cfg.get("text_config").unwrap_or(cfg);
    let get_u64 = |k: &str| text.get(k).or_else(|| cfg.get(k)).and_then(Json::as_u64);
    let id = HeaderArch::from_tag(arch.unwrap_or(""));
    let is_csa2 = arch == Some("deepseek41");
    let hidden = get_u64("hidden_size").unwrap_or(0) as usize;
    let heads = get_u64("num_attention_heads").unwrap_or(0) as usize;
    let kv_heads = get_u64("num_key_value_heads").map(|v| v as usize).unwrap_or(heads);
    let head_dim = get_u64("head_dim")
        .map(|v| v as usize)
        .unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0));
    let global_dim = if id == HeaderArch::GEMMA4 {
        get_u64("global_head_dim").unwrap_or(512) as usize
    } else {
        head_dim
    };
    let shared_k_eq_v = text.get("attention_k_eq_v").and_then(Json::as_bool) == Some(true);
    let global_kv = if id == HeaderArch::GEMMA4 && shared_k_eq_v {
        get_u64("num_global_key_value_heads")
            .filter(|&n| n > 0)
            .map(|n| n as usize)
            .unwrap_or(kv_heads)
    } else {
        kv_heads
    };
    let store_dtype = match text
        .get("torch_dtype")
        .or_else(|| cfg.get("torch_dtype"))
        .and_then(Json::as_str)
    {
        Some("float16" | "f16") => Dtype::F16,
        _ => Dtype::BF16,
    };
    let index_dim = if meta.dsa_index_bpt > 0 && meta.caps.global_layer_count > 0 {
        (meta.dsa_index_bpt / 4 / meta.caps.global_layer_count as u64) as usize
    } else {
        0
    };
    let mut groups = Vec::new();
    let mut first_attn_group = None;
    let mut last_attn_group = None;

    if meta.is_mla {
        let latent = meta.caps.max_head_dim;
        if meta.caps.global_layer_count > 0 && latent > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.global_layer_count,
                kv_heads: 1,
                k_dim: latent,
                v_dim: 0,
                kind: KvGroupKind::Mla { latent_dim: latent },
                shared_k_eq_v: true,
                index_dim,
                index_kpool: meta.caps.index_kpool,
            });
        }
        if meta.caps.swa_layer_count > 0 && latent > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.swa_layer_count,
                kv_heads: 1,
                k_dim: latent,
                v_dim: 0,
                kind: KvGroupKind::Mla { latent_dim: latent },
                shared_k_eq_v: true,
                index_dim: 0,
                index_kpool: None,
            });
        }
    } else {
        let mut global_idx = None;
        let mut swa_idx = None;
        if meta.caps.global_layer_count > 0 && global_kv > 0 && global_dim > 0 {
            global_idx = Some(groups.len());
            groups.push(KvLayerGroup {
                count: meta.caps.global_layer_count,
                kv_heads: global_kv,
                k_dim: global_dim,
                v_dim: global_dim,
                kind: KvGroupKind::Global,
                shared_k_eq_v,
                index_dim,
                index_kpool: meta.caps.index_kpool,
            });
        }
        if meta.caps.swa_layer_count > 0 && kv_heads > 0 && head_dim > 0 {
            swa_idx = Some(groups.len());
            groups.push(KvLayerGroup {
                count: meta.caps.swa_layer_count,
                kv_heads,
                k_dim: head_dim,
                v_dim: head_dim,
                kind: KvGroupKind::Swa {
                    window: meta.caps.swa_window.unwrap_or(512),
                    ring: meta.caps.swa_storage_is_ring,
                },
                shared_k_eq_v: false,
                index_dim: 0,
                index_kpool: None,
            });
        }
        if let Some(types) = text.get("layer_types").and_then(Json::as_array) {
            let shared = if id == HeaderArch::GEMMA4 {
                get_u64("num_kv_shared_layers").unwrap_or(0) as usize
            } else {
                0
            };
            let take_n = types.len().saturating_sub(shared);
            for (i, v) in types.iter().take(take_n).enumerate() {
                let Some(s) = v.as_str() else { continue };
                if s.contains("linear") || s.contains("mamba") || s.contains("ssm") || s.contains("conv") {
                    continue;
                }
                let is_swa = s == "sliding_attention" && (id != HeaderArch::GEMMA4 || i + 1 < types.len());
                let gi = if is_swa { swa_idx.or(global_idx) } else { global_idx.or(swa_idx) };
                if first_attn_group.is_none() {
                    first_attn_group = gi;
                }
                last_attn_group = gi;
            }
        } else if !groups.is_empty() {
            first_attn_group = swa_idx.or(global_idx);
            last_attn_group = global_idx.or(swa_idx);
        }
    }
    let uniform_swa = meta.caps.swa_layer_count > 0 && meta.caps.global_layer_count == 0;
    CheckKvTopology {
        groups,
        store_dtype,
        kv_quant_cap: meta.caps.kv_quant_cap,
        is_mla: meta.is_mla,
        is_csa2,
        hybrid_state_bytes_per_slot: meta.hybrid_state_bytes_per_slot_snapshot,
        uniform_swa,
        first_attn_group,
        last_attn_group,
        layout_unknown: None,
    }
}
