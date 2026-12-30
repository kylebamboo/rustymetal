//! Bounded Gemma 4 KV geometry helpers (O(1) / header-bounded, zero `block_count`-sized
//! allocations) extracted from `serve/loader.rs` to stay under file caps.

use crate::gguf::{Header, Value};
use crate::json::Json;
use crate::kvcache::KvCacheConfig;
use std::path::Path;
use crate::nn::is_gemma4_hf_config;

pub(super) fn gemma4_safetensors_kv_elems_per_token(root: &Json) -> Option<u64> {
    if !is_gemma4_hf_config(root) {
        return None;
    }
    let t = crate::rope::text_config(root).ok()?;
    let int = |k: &str| t.get(k).and_then(Json::as_u64);
    let num_layers = usize::try_from(int("num_hidden_layers")?).ok()?;
    let shared = usize::try_from(int("num_kv_shared_layers").unwrap_or(0)).ok()?;
    let donors = num_layers.saturating_sub(shared);
    let heads = int("num_attention_heads")?;
    let hkv_base = int("num_key_value_heads").unwrap_or(heads);
    let k_eq_v = t.get("attention_k_eq_v").and_then(Json::as_bool).unwrap_or(false);
    let hkv_glo = int("num_global_key_value_heads").filter(|&n| n > 0).unwrap_or(hkv_base);
    let hd_swa = int("head_dim").or_else(|| int("hidden_size").map(|d| d / heads.max(1)))?;
    let hd_glo = int("global_head_dim")
        .or_else(|| root.get("global_head_dim").and_then(Json::as_u64))
        .unwrap_or(512);
    let (n_glo, n_swa) = match t.get("layer_types").and_then(Json::as_array) {
        Some(arr) if arr.len() == num_layers => {
            let mut glo = 0usize;
            let mut swa = 0usize;
            for (i, v) in arr.iter().take(donors).enumerate() {
                let is_last = i + 1 == num_layers;
                let is_swa = !is_last && v.as_str() == Some("sliding_attention");
                if is_swa { swa += 1; } else { glo += 1; }
            }
            (glo as u64, swa as u64)
        }
        _ => {
            let glo = (donors / 6)
                .saturating_add(usize::from(donors == num_layers && num_layers > 0 && !num_layers.is_multiple_of(6)));
            (glo as u64, donors.saturating_sub(glo) as u64)
        }
    };
    let glo_hkv = if k_eq_v { hkv_glo } else { hkv_base };
    let swa_elems = n_swa.saturating_mul(hkv_base).saturating_mul(hd_swa).saturating_mul(2);
    let glo_elems = n_glo.saturating_mul(glo_hkv).saturating_mul(hd_glo).saturating_mul(2);
    Some(swa_elems.saturating_add(glo_elems))
}

/// Bounded Gemma 4 GGUF per-token K+V elements from a plain-read [`Header`]: strictly O(1)
/// zero-alloc for scalar/omitted metadata, and validates header array lengths `>= n_layers`
/// before any indexing (never allocates `vec![...; n_layers]`).
pub(super) fn gemma4_gguf_kv_elems(
    h: &Header,
    layers: u64,
    heads: u64,
    key_len: u64,
    value_len: u64,
) -> Option<u64> {
    let get = |k: &str| h.metadata.iter().find(|(mk, _)| mk == k).map(|(_, v)| v);
    let int = |k: &str| get(&format!("gemma4.{k}")).and_then(Value::as_u64);
    let n_layers = usize::try_from(layers).ok()?;
    let shared = usize::try_from(int("attention.shared_kv_layers").unwrap_or(0)).ok()?;
    let donors = n_layers.saturating_sub(shared);
    let key_swa = int("attention.key_length_swa").unwrap_or(key_len);
    let val_swa = int("attention.value_length_swa").unwrap_or(key_swa);
    let kv_dim_swa = key_swa.saturating_add(val_swa);
    let kv_dim_glo = key_len.saturating_add(value_len);

    enum HkvSpec {
        Scalar(u64),
        Array(Vec<u64>),
    }
    let hkv = match get("gemma4.attention.head_count_kv") {
        None => HkvSpec::Scalar(heads),
        Some(v) => match (v.as_u64(), v.as_array()) {
            (Some(n), _) => HkvSpec::Scalar(n),
            (None, Some(a)) => {
                let vals = a.to_u64s()?;
                if vals.len() < n_layers {
                    return None;
                }
                HkvSpec::Array(vals)
            }
            (None, None) => return None,
        },
    };
    let hkv_at = |i: usize| match &hkv {
        HkvSpec::Scalar(n) => *n,
        HkvSpec::Array(v) => v[i],
    };

    match get("gemma4.attention.sliding_window_pattern") {
        Some(Value::Array(arr)) => {
            let b = arr.as_bools()?;
            if b.len() < n_layers {
                return None;
            }
            let mut elems = 0u64;
            for (i, &is_s) in b[..donors].iter().enumerate() {
                let kv_dim = if is_s { kv_dim_swa } else { kv_dim_glo };
                elems = elems.saturating_add(hkv_at(i).saturating_mul(kv_dim));
            }
            Some(elems)
        }
        pat => {
            let p = match pat {
                Some(v) => usize::try_from(v.as_u64()?).ok()?,
                None => 6,
            };
            if p <= 1 {
                match &hkv {
                    HkvSpec::Scalar(n) => Some((donors as u64).saturating_mul(*n).saturating_mul(kv_dim_glo)),
                    HkvSpec::Array(v) => Some(v[..donors].iter().fold(0u64, |acc, &n| acc.saturating_add(n.saturating_mul(kv_dim_glo)))),
                }
            } else {
                match &hkv {
                    HkvSpec::Scalar(n) => {
                        let n_glo = (donors / p) as u64;
                        let n_swa = (donors.saturating_sub(donors / p)) as u64;
                        Some(
                            n_swa
                                .saturating_mul(*n)
                                .saturating_mul(kv_dim_swa)
                                .saturating_add(n_glo.saturating_mul(*n).saturating_mul(kv_dim_glo)),
                        )
                    }
                    HkvSpec::Array(v) => {
                        let mut elems = 0u64;
                        for (i, &n) in v[..donors].iter().enumerate() {
                            let kv_dim = if (i % p) + 1 < p { kv_dim_swa } else { kv_dim_glo };
                            elems = elems.saturating_add(n.saturating_mul(kv_dim));
                        }
                        Some(elems)
                    }
                }
            }
        }
    }
}

/// Sum of an integer GGUF array (negative entries count as 0).
pub(super) fn array_sum(a: &crate::gguf::ArrayValue) -> Option<u64> {
    use crate::gguf::ArrayValue as A;
    let s: u64 = match a {
        A::U8(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U16(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U32(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U64(v) => v.iter().sum(),
        A::I8(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I16(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I32(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I64(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        _ => return None,
    };
    Some(s)
}

pub(in crate::serve) fn contiguous_kv_bytes(
    path: &Path, header: Option<&crate::gguf::GgufHeaderPlan>,
    inventory: Option<&crate::preflight::autotune::ModelByteInventory>,
    cfg: &crate::serve::ServeConfig, slots: usize, kv: &KvCacheConfig,
) -> u64 {
    use crate::kvcache::KvQuant;
    use crate::preflight::autotune::{KvChoice, KvQuantCap};
    let ctx = cfg.ctx_size;
    let chunk = kv.prefill_chunk.unwrap_or(cfg.prefill_chunk);
    let Some(inv) = inventory else {
        return super::estimate_path_kv_bytes_with_header(path, ctx, slots, kv, header.map(|h| h.header()));
    };
    let quant = match kv.quant {
        Some(KvQuant::Auto) => None,
        Some(KvQuant::Tq4) if kv.window.is_none() && kv.store_dtype != Some(crate::Dtype::F32)
            && matches!(inv.arch_caps.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) => Some(KvQuant::SealedTq4),
        q => q,
    };
    let ctx = kv.window.map_or(ctx, |w| ctx.min(w.saturating_add(kv.sinks)));
    if let Some((k, v)) = quant.and_then(KvQuant::sealed_widths) {
        return inv.sealed_kv_residency_bytes(ctx, chunk, k as u64 + v as u64).saturating_mul(slots as u64);
    }
    if quant.is_none() && inv.arch_caps.swa_storage_is_ring {
        let bytes = inv.kv_residency_bytes(ctx, slots, KvChoice::F16, chunk);
        return if kv.store_dtype == Some(crate::Dtype::F32) { bytes.saturating_mul(2) } else { bytes };
    }
    let bytes = super::estimate_path_kv_bytes_with_header(path, ctx, slots, kv, header.map(|h| h.header()));
    if inv.arch_caps.swa_storage_is_ring && inv.swa_f16_kv_bpt > 0 {
        // Quantized caches retain the SWA ring's shorter backing. Derive its share from
        // the header's dense geometry, using the same backing ratios as the tuner.
        let dense_flat = inv.f16_kv_bytes_per_token.saturating_mul(ctx as u64).saturating_mul(slots as u64);
        let dense_ring = inv.kv_residency_bytes(ctx, slots, KvChoice::F16, chunk);
        if dense_ring < dense_flat {
            return (u128::from(bytes) * u128::from(dense_ring) / u128::from(dense_flat)) as u64;
        }
    }
    bytes
}

impl crate::serve::ServeConfig {
    pub(super) fn bind_admitted_auto_kv(&mut self, quant: Option<crate::kvcache::KvQuant>, slots: usize, chunk: usize) -> crate::Result<()> {
        if self.explicit_tune_overrides.contains(crate::serve::config::ExplicitServeOverrides::KV_QUANT)
            && self.kv_config.quant.is_none() && quant.is_some()
        {
            return Err(crate::Error::Unsupported(
                "serve: calibration rejected the admitted sealed KV mode; reload to admit dense KV".into(),
            ));
        }
        self.kv_config.quant = quant;
        self.slots = self.slots.min(slots);
        self.prefill_chunk = self.prefill_chunk.min(chunk);
        self.kv_config.prefill_chunk = self.kv_config.prefill_chunk.map(|n| n.min(chunk));
        Ok(())
    }
}
