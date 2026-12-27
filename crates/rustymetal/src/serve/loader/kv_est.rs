//! Safetensors Gemma 4 KV geometry helper extracted from `serve/loader.rs` to stay under file caps.

use crate::json::Json;

pub(super) fn gemma4_safetensors_kv_elems_per_token(root: &Json) -> Option<u64> {
    let mt = root
        .get("model_type")
        .and_then(Json::as_str)
        .or_else(|| root.get("text_config").and_then(|t| t.get("model_type")).and_then(Json::as_str))?;
    if mt != "gemma4" && mt != "gemma4_text" {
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
    let mut is_swa: Vec<bool> = match t.get("layer_types").and_then(Json::as_array) {
        Some(arr) if arr.len() == num_layers => arr.iter().map(|v| v.as_str() == Some("sliding_attention")).collect(),
        _ => (0..num_layers).map(|i| (i + 1) % 6 != 0).collect(),
    };
    if let Some(last) = is_swa.last_mut() {
        *last = false;
    }
    let mut elems = 0u64;
    for &swa in &is_swa[..donors] {
        let (hkv, hd) = if swa { (hkv_base, hd_swa) } else { (if k_eq_v { hkv_glo } else { hkv_base }, hd_glo) };
        elems = elems.saturating_add(hkv.saturating_mul(hd).saturating_mul(2));
    }
    Some(elems)
}
