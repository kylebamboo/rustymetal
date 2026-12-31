//! Header-derived KV topology extraction for GGUF and HuggingFace checkpoints.

use super::kv::{CheckKvTopology, KvGroupKind, KvLayerGroup};
use crate::gguf::{Header as GgufHeader, HeaderArch};
use crate::json::Json;
use crate::preflight::autotune::headers::ParsedArchMeta;
use reference::dtype::Dtype;

pub(in crate::preflight) fn build_gguf_kv_topology(
    h: &GgufHeader,
    meta: &ParsedArchMeta,
    arch: &str,
) -> CheckKvTopology {
    let get = |k: &str| h.get(&format!("{arch}.{k}")).and_then(crate::gguf::Value::as_u64);
    let id = HeaderArch::from_tag(arch);
    let is_csa2 = arch == "deepseek41";
    let hidden = get("embedding_length").unwrap_or(0) as usize;
    let heads = get("attention.head_count").unwrap_or(0) as usize;
    let kv_heads = meta.caps.min_kv_heads;
    let key_dim = get("attention.key_length")
        .map(|v| v as usize)
        .unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0));
    let val_dim = get("attention.value_length").map(|v| v as usize).unwrap_or(key_dim);
    let swa_k = get("attention.key_length_swa").map(|v| v as usize).unwrap_or(key_dim);
    let swa_v = get("attention.value_length_swa").map(|v| v as usize).unwrap_or(swa_k);
    let shared_k_eq_v = id == HeaderArch::GEMMA4 && get("attention.shared_kv_layers").unwrap_or(0) > 0;
    let index_dim = if meta.dsa_index_bpt > 0 && meta.caps.global_layer_count > 0 {
        (meta.dsa_index_bpt / 4 / meta.caps.global_layer_count as u64) as usize
    } else {
        0
    };
    let mut groups = Vec::new();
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
        if meta.caps.global_layer_count > 0 && kv_heads > 0 && key_dim > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.global_layer_count,
                kv_heads,
                k_dim: key_dim,
                v_dim: val_dim,
                kind: KvGroupKind::Global,
                shared_k_eq_v,
                index_dim,
                index_kpool: meta.caps.index_kpool,
            });
        }
        if meta.caps.swa_layer_count > 0 && kv_heads > 0 && swa_k > 0 {
            groups.push(KvLayerGroup {
                count: meta.caps.swa_layer_count,
                kv_heads,
                k_dim: swa_k,
                v_dim: swa_v,
                kind: KvGroupKind::Swa {
                    window: meta.caps.swa_window.unwrap_or(512),
                    ring: meta.caps.swa_storage_is_ring,
                },
                shared_k_eq_v: false,
                index_dim: 0,
                index_kpool: None,
            });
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
        if meta.caps.global_layer_count > 0 && global_kv > 0 && global_dim > 0 {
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
    }
}
