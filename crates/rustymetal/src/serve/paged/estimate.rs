//! Pre-load bucketed byte estimation and bounded header-only Gemma 4 validation for
//! `rustymetal serve --paged-kv` from safetensors `config.json` or GGUF headers (plain reads,
//! zero `mmap`, zero Metal init, zero weight allocation), including compacted attention/global
//! layers plus per-slot recurrent (`Qwen3.5`, `LFM2`) and bounded SWA ring (`Gemma4`) storage.

use super::configured_pool_blocks;
use super::estimate_llama4::{estimate_llama4_gguf_paged_bytes, inspect_llama4_paged_header};
use crate::gguf::{Header, Value};
use crate::json::Json;
use crate::kvcache::pool::{
    ERR_GEMMA4_DENSE_ONLY, ERR_GEMMA4_PLE_OR_KV_SHARING, check_nemotron_h_paged_mode, gdn_recurrent_bytes,
    shortconv_recurrent_bytes, swa_ring_layer_bytes,
};
use crate::kvcache::tq4::paged_sealed;
use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, KvQuant, PagedKvPool, paged_swa_ring_rows};
use crate::nn::{Config, is_gemma4_hf_config};
use crate::{AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;

/// Upper bound on GGUF `block_count` before calling allocating `Gguf::model_config()` for
/// non-Gemma4 architectures; larger headers stay on the O(1) zero-alloc fallback path.
const MAX_MODEL_CONFIG_LAYERS: u64 = 4096;

/// Pinned refusal string for 2-bit value quantisation on shared `K=V` global planes.
pub(crate) const ERR_V2B_SHARED_KEQV: &str =
    "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes";

/// Shared bounded Gemma 4 paged-KV eligibility check (identical precedence across header-only
/// pre-load, router config admission, loader, and loaded public `serve` entry points):
/// 1. Gemma 4 PLE / KV-sharing (`E2B` / `E4B`)
/// 2. 2-bit value quantisation (`tq-k4v2` / `tq-k3v2`) on shared `K=V` global layers
/// 3. Explicit non-dense / sparse global KV (`Auto` resolves to dense on Gemma 4).
pub(crate) fn check_gemma4_paged_kv_rules(
    has_ple_or_kv_sharing: bool,
    shared_k_eq_v: bool,
    kv: &KvCacheConfig,
) -> Result<()> {
    if has_ple_or_kv_sharing {
        return Err(Error::Unsupported(ERR_GEMMA4_PLE_OR_KV_SHARING.into()));
    }
    if shared_k_eq_v && matches!(kv.quant, Some(KvQuant::TqK4V2 | KvQuant::TqK3V2)) {
        return Err(Error::Unsupported(ERR_V2B_SHARED_KEQV.into()));
    }
    if kv.dyadic_sparse.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_GEMMA4_DENSE_ONLY.into()));
    }
    Ok(())
}

pub(super) fn hdr_get<'a>(h: &'a Header, key: &str) -> Option<&'a Value> {
    h.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn hdr_has_tensor(h: &Header, name: &str) -> bool {
    h.tensors.iter().any(|t| t.name == name)
}

pub(super) fn hdr_emb_dt(h: &Header, path: &Path) -> Dtype {
    let from_hdr = |hdr: &Header| {
        hdr.tensors.iter().find(|t| t.name == "token_embd.weight").map(|t| match t.ty {
            crate::gguf::GgmlType::F16 => Dtype::F16,
            crate::gguf::GgmlType::BF16 => Dtype::BF16,
            _ => Dtype::F32,
        })
    };
    if let Some(dt) = from_hdr(h) {
        return dt;
    }
    for sib in crate::gguf::split_sibling_paths(path, h) {
        if let Ok(sh) = crate::gguf::parse_header_from_file(&sib)
            && let Some(dt) = from_hdr(&sh)
        {
            return dt;
        }
    }
    Dtype::F32
}

/// First global donor layer index in a Gemma 4 GGUF header (bounded O(1) for scalar/omitted
/// `sliding_window_pattern`, or bounded scan of the header bool array).
fn gemma4_hdr_first_global_donor(h: &Header, layers: usize, donors: usize, window: usize) -> Option<usize> {
    if donors == 0 {
        return None;
    }
    match hdr_get(h, "gemma4.attention.sliding_window_pattern") {
        Some(Value::Array(arr)) => {
            let b = arr.as_bools()?;
            if b.len() < layers {
                return None;
            }
            b[..donors].iter().position(|&is_s| !(is_s && window > 0))
        }
        Some(v) => {
            let p = usize::try_from(v.as_u64()?).ok()?;
            if p <= 1 || window == 0 { Some(0) } else { (donors >= p).then_some(p - 1) }
        }
        None => {
            if window == 0 { Some(0) } else { (donors >= 6).then_some(5) }
        }
    }
}

/// Bounded header-only inspection for Gemma 4 safetensors `config.json` or GGUF headers (plain
/// `File` reads, bounded 64 MiB, zero `mmap`, zero Metal init, never calls `model_config()`).
/// Returns `Some((has_ple_or_kv_sharing, shared_k_eq_v))` when `path` identifies a Gemma 4 model,
/// or `None` for non-Gemma4 / unreadable / missing paths.
fn inspect_gemma4_paged_header(path: &Path) -> Option<(bool, bool)> {
    if path.is_dir() {
        let bytes = std::fs::read(path.join("config.json")).ok()?;
        let root = crate::json::parse_bytes(&bytes).ok()?;
        if !is_gemma4_hf_config(&root) {
            return None;
        }
        let t = crate::rope::text_config(&root).ok()?;
        let int = |k: &str| t.get(k).and_then(Json::as_u64);
        let has_ple_or_kv_sharing = int("hidden_size_per_layer_input").unwrap_or(0) > 0
            || int("num_kv_shared_layers").unwrap_or(0) > 0;
        let shared_k_eq_v = t.get("attention_k_eq_v").and_then(Json::as_bool).unwrap_or(false);
        return Some((has_ple_or_kv_sharing, shared_k_eq_v));
    }
    let h = crate::gguf::parse_header_from_file(path).ok()?;
    if hdr_get(&h, "general.architecture").and_then(Value::as_str) != Some("gemma4") {
        return None;
    }
    let int = |k: &str| hdr_get(&h, &format!("gemma4.{k}")).and_then(Value::as_u64);
    let mut has_ple_or_kv_sharing = int("embedding_length_per_layer_input").unwrap_or(0) > 0
        || int("attention.shared_kv_layers").unwrap_or(0) > 0
        || hdr_has_tensor(&h, "per_layer_token_embd.weight");
    // Early return BEFORE opening any sibling shards so split PLE targets with missing/offloaded
    // PLE shards refuse immediately without touching sibling files.
    if has_ple_or_kv_sharing {
        return Some((true, false));
    }
    let mtp = int("nextn_predict_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let layers = int("block_count")
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .unwrap_or(0);
    let shared = int("attention.shared_kv_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let donors = layers.saturating_sub(shared);
    let window = int("attention.sliding_window").and_then(|x| usize::try_from(x).ok()).unwrap_or(512);
    let first_glo = gemma4_hdr_first_global_donor(&h, layers, donors, window);
    let k_name = first_glo.map(|i| format!("blk.{i}.attn_k.weight"));
    let v_name = first_glo.map(|i| format!("blk.{i}.attn_v.weight"));
    let mut has_k = k_name.as_deref().is_some_and(|n| hdr_has_tensor(&h, n));
    let mut has_v = v_name.as_deref().is_some_and(|n| hdr_has_tensor(&h, n));
    for sib in crate::gguf::split_sibling_paths(path, &h) {
        let Ok(sh) = crate::gguf::parse_header_from_file(&sib) else {
            continue;
        };
        if hdr_has_tensor(&sh, "per_layer_token_embd.weight") {
            has_ple_or_kv_sharing = true;
            break;
        }
        if !has_k && k_name.as_deref().is_some_and(|n| hdr_has_tensor(&sh, n)) {
            has_k = true;
        }
        if !has_v && v_name.as_deref().is_some_and(|n| hdr_has_tensor(&sh, n)) {
            has_v = true;
        }
    }
    let shared_k_eq_v = if has_v {
        false
    } else if has_k {
        true
    } else {
        hdr_get(&h, "gemma4.attention.k_eq_v")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    Some((has_ple_or_kv_sharing, shared_k_eq_v))
}

/// Resolve `--kv-quant auto` to dense (`None`) when `path` is a Gemma 4 model under `--paged-kv`
/// so generic `validate_paged_kv_config` accepts it while preserving non-Gemma4 `Auto` refusal.
#[doc(hidden)]
pub fn resolve_path_paged_kv_auto(path: &Path, cfg: &mut super::ServeConfig) {
    if cfg.paged_kv
        && cfg.kv_config.quant == Some(KvQuant::Auto)
        && (inspect_gemma4_paged_header(path).is_some()
            || super::muse::is_muse_paged_header(path)
            || inspect_llama4_paged_header(path).ok().flatten().is_some())
    {
        cfg.kv_config.quant = None;
    }
}

/// Bounded header-only pre-load validator for Gemma 4 `--paged-kv` compatibility (plain-read
/// GGUF header or safetensors `config.json`, zero `mmap`, zero Metal init, zero weight load).
/// Invoked BEFORE weight loading and BEFORE generic `validate_paged_kv_config` so Gemma 4
/// PLE/KV-sharing, shared-K=V V2b, and dense-only refusals fire with locked precedence.
pub fn validate_path_paged_kv_gemma4(path: &Path, cfg: &super::ServeConfig) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((has_ple_or_kv_sharing, shared_k_eq_v)) = inspect_gemma4_paged_header(path) else {
        return Ok(());
    };
    check_gemma4_paged_kv_rules(has_ple_or_kv_sharing, shared_k_eq_v, &cfg.kv_config)
}

/// Single-inspection pre-load validator + `--kv-quant auto -> dense` normalizer for Gemma 4
/// `--paged-kv` paths (avoids inspecting headers twice across CLI and `--models-config` startup).
#[doc(hidden)]
pub fn validate_and_resolve_path_paged_kv_gemma4(path: &Path, cfg: &mut super::ServeConfig) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((has_ple_or_kv_sharing, shared_k_eq_v)) = inspect_gemma4_paged_header(path) else {
        return Ok(());
    };
    check_gemma4_paged_kv_rules(has_ple_or_kv_sharing, shared_k_eq_v, &cfg.kv_config)?;
    if cfg.kv_config.quant == Some(KvQuant::Auto) {
        cfg.kv_config.quant = None;
    }
    Ok(())
}

/// Header-only Nemotron-H paged eligibility before generic quantized-mode checks.
#[doc(hidden)]
pub fn validate_path_paged_kv_nemotron_h(
    path: &Path, cfg: &super::ServeConfig, mode: ExecMode, has_draft: bool, low_mem: bool, has_mmproj: bool,
) -> Result<()> {
    if !cfg.paged_kv || !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
        return Ok(());
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(());
    };
    if let Some(arch @ ("nemotron_h" | "nemotron_h_moe")) =
        hdr_get(&h, "general.architecture").and_then(Value::as_str)
    {
        super::validate_paged_kv_embeddings(cfg)?;
        super::validate_paged_kv_global_flags(cfg, has_draft, low_mem, has_mmproj)?;
        let info = crate::gguf::validate_primary_header(path, &h)
            .and_then(|()| crate::gguf::nemotron_h_paged_header(&h, arch))
            .map_err(|err| match err {
            Error::Format(msg) => Error::InvalidArgument(msg),
            other => other,
        })?;
        check_nemotron_h_paged_mode(info.attention_layers > 0, mode, &cfg.kv_config)?;
    }
    Ok(())
}

fn fmt_g4(msg: &str) -> Error {
    Error::Format(format!("Gemma 4 paged KV geometry: {msg}"))
}

/// Extract `(n_glo, hkv_glo, hd_glo, swa_per_slot)` for a Gemma 4 safetensors `config.json`.
/// Uses O(1) arithmetic when `layer_types` is absent (no allocation proportional to `num_layers`).
fn gemma4_safetensors_paged_dims(
    root: &Json,
    kv_cfg: &KvCacheConfig,
    dt: Dtype,
) -> Result<(usize, usize, usize, usize)> {
    let t = crate::rope::text_config(root)?;
    let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let num_layers = int("num_hidden_layers").filter(|&l| l > 0).ok_or_else(|| fmt_g4("invalid num_hidden_layers"))?;
    let shared = int("num_kv_shared_layers").unwrap_or(0);
    let donors = num_layers.saturating_sub(shared);
    let heads = int("num_attention_heads").filter(|&h| h > 0).ok_or_else(|| fmt_g4("invalid num_attention_heads"))?;
    let hkv_swa = int("num_key_value_heads").unwrap_or(heads);
    let k_eq_v = t.get("attention_k_eq_v").and_then(Json::as_bool).unwrap_or(false);
    let hkv_glo = if k_eq_v {
        int("num_global_key_value_heads").filter(|&n| n > 0).unwrap_or(hkv_swa)
    } else {
        hkv_swa
    };
    let hd_swa = int("head_dim")
        .or_else(|| int("hidden_size").map(|d| d / heads.max(1)))
        .filter(|&d| d > 0)
        .ok_or_else(|| fmt_g4("missing head_dim"))?;
    let hd_glo = int("global_head_dim")
        .or_else(|| root.get("global_head_dim").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()))
        .unwrap_or(512);
    let window = int("sliding_window").unwrap_or(512);
    let (n_glo, n_swa) = match t.get("layer_types").and_then(Json::as_array) {
        Some(arr) if arr.len() == num_layers => {
            let mut glo = 0usize;
            let mut swa = 0usize;
            for (i, v) in arr.iter().take(donors).enumerate() {
                let is_last = i + 1 == num_layers;
                let is_swa = !is_last && v.as_str() == Some("sliding_attention");
                if is_swa { swa += 1; } else { glo += 1; }
            }
            (glo, swa)
        }
        Some(_) => return Err(fmt_g4("layer_types length does not match num_hidden_layers")),
        None => {
            let glo = (donors / 6)
                .saturating_add(usize::from(donors == num_layers && num_layers > 0 && !num_layers.is_multiple_of(6)));
            (glo, donors.saturating_sub(glo))
        }
    };
    let swa_per_slot = if window > 0 {
        let ring = paged_swa_ring_rows(window, kv_cfg.prefill_chunk);
        swa_ring_layer_bytes(n_swa, hkv_swa, ring, hd_swa, dt)
    } else {
        0
    };
    Ok((n_glo, hkv_glo, hd_glo, swa_per_slot))
}

enum PerLayer {
    Scalar(usize),
    Array(Vec<usize>),
}

impl PerLayer {
    fn get(&self, i: usize) -> usize {
        match self {
            Self::Scalar(x) => *x,
            Self::Array(v) => v[i],
        }
    }
}

fn parse_per_layer_hdr(h: &Header, arch: &str, key: &str, layers: usize) -> Option<PerLayer> {
    let v = hdr_get(h, &format!("{arch}.{key}"))?;
    if let Some(x) = v.as_u64() {
        return Some(PerLayer::Scalar(usize::try_from(x).ok()?));
    }
    let vals = v.as_array()?.to_u64s()?;
    let out: Option<Vec<usize>> = (vals.len() >= layers)
        .then(|| vals[..layers].iter().map(|&x| usize::try_from(x).ok()).collect())?;
    Some(PerLayer::Array(out?))
}

/// Bounded Gemma 4 GGUF paged-KV dimension extraction from a plain-read [`Header`] (never calls
/// allocating `model_config()`): keeps `PerLayer::Scalar` / omitted `head_count_kv` O(1)
/// zero-alloc and sums per-layer bucketed SWA ring bytes when `head_count_kv` is a per-layer array.
fn gemma4_gguf_header_paged_dims(
    h: &Header,
    kv_cfg: &KvCacheConfig,
    dt: Dtype,
) -> Result<(usize, usize, usize, usize)> {
    let int = |k: &str| hdr_get(h, &format!("gemma4.{k}")).and_then(Value::as_u64);
    let mtp = int("nextn_predict_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let layers = int("block_count")
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .filter(|&l| l > 0)
        .ok_or_else(|| fmt_g4("missing or invalid gemma4.block_count"))?;
    let heads_meta = parse_per_layer_hdr(h, "gemma4", "attention.head_count", layers)
        .ok_or_else(|| fmt_g4("invalid or truncated gemma4.attention.head_count"))?;
    let kv_meta = match hdr_get(h, "gemma4.attention.head_count_kv") {
        Some(_) => Some(
            parse_per_layer_hdr(h, "gemma4", "attention.head_count_kv", layers)
                .ok_or_else(|| fmt_g4("invalid or truncated gemma4.attention.head_count_kv"))?,
        ),
        None => None,
    };
    let kv_ref = kv_meta.as_ref().unwrap_or(&heads_meta);
    let shared = int("attention.shared_kv_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let donors = layers.saturating_sub(shared);
    let window = int("attention.sliding_window").and_then(|x| usize::try_from(x).ok()).unwrap_or(512);
    let heads = heads_meta.get(0);
    let hd_glo = int("attention.key_length")
        .or_else(|| int("embedding_length").map(|d| d / heads.max(1) as u64))
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&d| d > 0)
        .ok_or_else(|| fmt_g4("missing gemma4.attention.key_length"))?;
    let hd_swa = int("attention.key_length_swa").and_then(|x| usize::try_from(x).ok()).unwrap_or(hd_glo);
    let ring = if window > 0 { paged_swa_ring_rows(window, kv_cfg.prefill_chunk) } else { 0 };
    let (mut n_glo, mut hkv_glo, mut swa_per_slot) = (0usize, None::<usize>, 0usize);
    match hdr_get(h, "gemma4.attention.sliding_window_pattern") {
        Some(Value::Array(arr)) => {
            let b = arr.as_bools().ok_or_else(|| fmt_g4("sliding_window_pattern must be bool array or u64"))?;
            if b.len() < layers {
                return Err(fmt_g4("sliding_window_pattern shorter than block_count"));
            }
            for (i, &is_s) in b[..donors].iter().enumerate() {
                if is_s && window > 0 {
                    swa_per_slot = swa_per_slot.saturating_add(swa_ring_layer_bytes(1, kv_ref.get(i), ring, hd_swa, dt));
                } else {
                    n_glo += 1;
                    hkv_glo.get_or_insert(kv_ref.get(i));
                }
            }
        }
        pat => {
            let p = match pat {
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| fmt_g4("invalid gemma4.attention.sliding_window_pattern"))?,
                None => 6,
            };
            if p <= 1 || window == 0 {
                n_glo = donors;
                hkv_glo = (donors > 0).then(|| kv_ref.get(0));
            } else {
                match kv_ref {
                    PerLayer::Scalar(hkv) => {
                        n_glo = donors / p;
                        let n_swa = donors.saturating_sub(n_glo);
                        hkv_glo = Some(*hkv);
                        swa_per_slot = swa_ring_layer_bytes(n_swa, *hkv, ring, hd_swa, dt);
                    }
                    PerLayer::Array(vals) => {
                        for (i, &hkv_i) in vals[..donors].iter().enumerate() {
                            if (i % p) + 1 < p {
                                swa_per_slot = swa_per_slot.saturating_add(swa_ring_layer_bytes(1, hkv_i, ring, hd_swa, dt));
                            } else {
                                n_glo += 1;
                                hkv_glo.get_or_insert(hkv_i);
                            }
                        }
                    }
                }
            }
        }
    }
    let hkv_glo = hkv_glo.unwrap_or_else(|| kv_ref.get(0)).max(1);
    Ok((n_glo, hkv_glo, hd_glo, swa_per_slot))
}

#[allow(clippy::too_many_arguments)]
fn estimate_pool_bytes(
    layers: usize,
    heads: usize,
    dim: usize,
    dtype: Dtype,
    per_slot_extra: usize,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    fast_gpu: bool,
    radix_cap: Option<usize>,
) -> u64 {
    let quant = if fast_gpu && kv_cfg.quant == Some(KvQuant::Tq4) { Some(KvQuant::SealedTq4) } else { kv_cfg.quant };
    let sealed = quant.is_some_and(KvQuant::is_sealed);
    let num_blocks = configured_pool_blocks(slots, ctx_size, sealed);
    let block = if sealed { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let extra = per_slot_extra.saturating_mul(slots.saturating_add(radix));
    if layers == 0 {
        return extra as u64;
    }
    let bytes = PagedKvPool::estimate_bucketed_bytes(
        layers, num_blocks, heads, block, dim, dtype, quant, kv_cfg.tq4_protect_boundaries,
    );
    let sparse = kv_cfg.dyadic_sparse.is_some();
    let total = if sealed {
        let raw = slots.saturating_mul(2).saturating_add(radix);
        let bytes = bytes.saturating_add(paged_sealed::seal_tx::raw_estimate(layers, heads, dim, sparse, raw));
        if sparse {
            bytes.saturating_add(paged_sealed::seal_tx::sparse_pool_estimate(layers, num_blocks, heads, dim))
        } else {
            bytes
        }
    } else {
        bytes
    };
    total.saturating_add(extra) as u64
}

fn normalize_gemma4_kv(kv_cfg: &KvCacheConfig) -> KvCacheConfig {
    let mut kv = *kv_cfg;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    kv
}

/// Checked pre-load bucketed byte estimate for a paged pool from a safetensors directory or GGUF
/// header (plain reads for Gemma 4 / Llama 4, zero weight allocation). Returns `Err(Error::Format)`
/// for malformed Gemma 4 / Llama 4 geometry (so router admission refuses cleanly instead of
/// falling back), `Ok(None)` when a non-Gemma4 header lacks enough geometry, or `Ok(Some(bytes))`.
pub(crate) fn estimate_path_paged_kv_bytes_checked(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    fast_gpu: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    let (exec_mode, device) = if fast_gpu { (ExecMode::Fast, Device::Gpu) } else { (ExecMode::Exact, Device::Cpu) };
    estimate_path_paged_kv_bytes_with_mode(
        path, ctx_size, slots, kv_cfg, exec_mode, device, None, false, serve_prefill_chunk, radix_cap,
    )
}

/// Like [`estimate_path_paged_kv_bytes_checked`], passing explicit `(exec_mode, device, explicit_attn, f32_residual)`
/// so Llama 4 `C == 0` explicit `--attn flash` omits Exact global gather & score workspace and
/// `--f32-residual` resolves `act_dt = F32` identically across header and loaded ledgers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_path_paged_kv_bytes_with_mode(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    exec_mode: ExecMode,
    device: Device,
    explicit_attn: Option<AttnImpl>,
    f32_residual: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    let fast_gpu = exec_mode == ExecMode::Fast && device == Device::Gpu;
    if path.is_dir()
        && let Ok(bytes) = std::fs::read(path.join("config.json"))
        && let Ok(j) = crate::json::parse_bytes(&bytes)
    {
        let act_dt = match j
            .get("torch_dtype")
            .and_then(Json::as_str)
            .or_else(|| j.get("text_config").and_then(|t| t.get("torch_dtype")).and_then(Json::as_str))
        {
            Some("float16") => Dtype::F16,
            Some("float32") => Dtype::F32,
            _ => Dtype::BF16,
        };
        if is_gemma4_hf_config(&j) {
            let g4_kv = normalize_gemma4_kv(kv_cfg);
            let dt = g4_kv.store_dt(act_dt);
            let (n_glo, hkv_glo, hd_glo, swa_per_slot) = gemma4_safetensors_paged_dims(&j, &g4_kv, dt)?;
            return Ok(Some(estimate_pool_bytes(n_glo, hkv_glo, hd_glo, dt, swa_per_slot, ctx_size, slots, &g4_kv, fast_gpu, radix_cap)));
        }
        let dt = kv_cfg.store_dt(act_dt);
        if let Ok(c) = Config::from_json(&j) {
            let (attn_layers, rec_per_slot) = match &c.hybrid {
                Some(h) => {
                    let attn = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Full).count();
                    let lin = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Linear).count();
                    let la = &h.linear;
                    let rec = gdn_recurrent_bytes(lin, la.num_k_heads, la.num_v_heads, la.k_head_dim, la.v_head_dim, la.conv_kernel, act_dt);
                    (attn, rec)
                }
                None => (c.num_layers, 0),
            };
            return Ok(Some(estimate_pool_bytes(attn_layers, c.num_kv_heads, c.head_dim, dt, rec_per_slot, ctx_size, slots, kv_cfg, fast_gpu, radix_cap)));
        }
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    let arch = hdr_get(&h, "general.architecture").and_then(Value::as_str);
    if arch == Some("gemma4") {
        let g4_kv = normalize_gemma4_kv(kv_cfg);
        let dt = g4_kv.store_dt(hdr_emb_dt(&h, path));
        let (n_glo, hkv_glo, hd_glo, swa_per_slot) = gemma4_gguf_header_paged_dims(&h, &g4_kv, dt)?;
        return Ok(Some(estimate_pool_bytes(n_glo, hkv_glo, hd_glo, dt, swa_per_slot, ctx_size, slots, &g4_kv, fast_gpu, radix_cap)));
    }
    if arch == Some("muse-glimmer") {
        return super::muse::estimate_muse_header_paged_bytes(
            &h, path, ctx_size, slots, kv_cfg, f32_residual, exec_mode, explicit_attn, serve_prefill_chunk, radix_cap,
        );
    }
    if arch == Some("llama4") {
        return Ok(Some(estimate_llama4_gguf_paged_bytes(
            &h,
            path,
            ctx_size,
            slots,
            kv_cfg,
            exec_mode,
            explicit_attn,
            f32_residual,
            serve_prefill_chunk,
            radix_cap,
        )?));
    }
    if let Some(arch @ ("nemotron_h" | "nemotron_h_moe")) = arch {
        crate::gguf::validate_primary_header(path, &h)?;
        let info = crate::gguf::nemotron_h_paged_header(&h, arch)?;
        let mode = if fast_gpu { ExecMode::Fast } else { ExecMode::Exact };
        check_nemotron_h_paged_mode(info.attention_layers > 0, mode, kv_cfg)?;
        let dt = kv_cfg.store_dt(Dtype::F32);
        let chunk = kv_cfg.prefill_chunk.unwrap_or_default().max(serve_prefill_chunk).max(1);
        let mamba = crate::mamba2::MambaPagedBytes::for_layers(
            std::iter::repeat_n(&info.mamba, info.mamba_layers), chunk,
        )?;
        let overflow = || Error::Format("Nemotron-H paged memory budget overflows".into());
        let blocks = slots.max(1).checked_mul(ctx_size.div_ceil(KV_BLOCK_SIZE).max(1))
            .ok_or_else(overflow)?;
        if u32::try_from(blocks).is_err() || u32::try_from(ctx_size).is_err() {
            return Err(overflow());
        }
        let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
        let bytes = estimate_pool_bytes(
            info.attention_layers, info.kv_heads, info.head_dim, dt, 0, ctx_size, slots, kv_cfg, false, radix_cap,
        );
        if bytes == u64::MAX {
            return Err(overflow());
        }
        return bytes.checked_add(mamba.budget(slots, radix)? as u64).map(Some).ok_or_else(overflow);
    }
    let block_count_ok = arch
        .and_then(|a| hdr_get(&h, &format!("{a}.block_count")))
        .and_then(Value::as_u64)
        .is_some_and(|n| n <= MAX_MODEL_CONFIG_LAYERS);
    if block_count_ok
        && let Ok(g) = crate::gguf::Gguf::open_header_only(path, Device::Cpu)
        && let Ok(mc) = g.model_config()
    {
        let act_dt = if mc.arch.is_lfm2() { Dtype::F32 } else { hdr_emb_dt(&h, path) };
        let dt = kv_cfg.store_dt(act_dt);
        let (attn_layers, rec_per_slot) = if let Some(nh) = &mc.nemotron_h
            && let Some(lfm2) = &nh.lfm2
        {
            (nh.attn_layer_count(), shortconv_recurrent_bytes(nh.conv_layer_count(), lfm2.conv_kernel, mc.config.hidden_size))
        } else if let Some(h) = &mc.config.hybrid {
            let attn = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Full).count();
            let lin = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Linear).count();
            let la = &h.linear;
            let rec = gdn_recurrent_bytes(lin, la.num_k_heads, la.num_v_heads, la.k_head_dim, la.v_head_dim, la.conv_kernel, act_dt);
            (attn, rec)
        } else {
            (mc.config.num_layers, 0)
        };
        return Ok(Some(estimate_pool_bytes(attn_layers, mc.config.num_kv_heads, mc.config.head_dim, dt, rec_per_slot, ctx_size, slots, kv_cfg, fast_gpu, radix_cap)));
    }
    let Some(arch) = arch else {
        return Ok(None);
    };
    let get = |k: &str| hdr_get(&h, &format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(Value::as_u64);
    let mtp = int("nextn_predict_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let Some(layers) = int("block_count").and_then(|x| usize::try_from(x).ok()).and_then(|l| l.checked_sub(mtp)).filter(|&l| l > 0) else {
        return Ok(None);
    };
    let Some(heads_meta) = parse_per_layer_hdr(&h, arch, "attention.head_count", layers) else {
        return Ok(None);
    };
    let kv_meta = match get("attention.head_count_kv") {
        Some(_) => match parse_per_layer_hdr(&h, arch, "attention.head_count_kv", layers) {
            Some(m) => Some(m),
            None => return Ok(None),
        },
        None => None,
    };
    let kv_ref = kv_meta.as_ref().unwrap_or(&heads_meta);
    let first_attn = match kv_ref {
        PerLayer::Scalar(kh) => (*kh > 0).then_some(0),
        PerLayer::Array(v) => v.iter().position(|&kh| kh > 0),
    };
    let heads = first_attn.map(|i| heads_meta.get(i)).unwrap_or_else(|| heads_meta.get(0));
    let kv_heads = first_attn.map(|i| kv_ref.get(i)).unwrap_or(heads);
    let attn_layers = if matches!(arch, "qwen35" | "qwen35moe") {
        match get("attention.recurrent_layers").and_then(Value::as_array) {
            Some(crate::gguf::ArrayValue::Bool(b)) if b.len() >= layers => b[..layers].iter().filter(|&&r| !r).count(),
            _ => {
                let interval = int("full_attention_interval").and_then(|x| usize::try_from(x).ok()).unwrap_or(4).max(1);
                layers / interval
            }
        }
    } else if let PerLayer::Array(v) = kv_ref {
        v.iter().filter(|&&kh| kh > 0).count()
    } else {
        layers
    };
    let emb_dim = int("embedding_length").and_then(|x| usize::try_from(x).ok());
    let Some(head_dim) = int("attention.key_length")
        .or_else(|| int("embedding_length").map(|d| d / heads.max(1) as u64))
        .and_then(|x| usize::try_from(x).ok())
    else {
        return Ok(None);
    };
    let act_dt = if matches!(arch, "lfm2" | "lfm2moe") { Dtype::F32 } else { hdr_emb_dt(&h, path) };
    let rec_per_slot = if matches!(arch, "lfm2" | "lfm2moe") {
        let convs = layers.saturating_sub(attn_layers);
        let k = int("shortconv.l_cache").and_then(|x| usize::try_from(x).ok()).unwrap_or(3);
        shortconv_recurrent_bytes(convs, k, emb_dim.unwrap_or(heads.saturating_mul(head_dim)))
    } else if matches!(arch, "qwen35" | "qwen35moe") {
        let lin = layers.saturating_sub(attn_layers);
        let u = |k: &str| int(k).and_then(|x| usize::try_from(x).ok());
        match (u("ssm.conv_kernel"), u("ssm.state_size"), u("ssm.group_count"), u("ssm.time_step_rank"), u("ssm.inner_size")) {
            (Some(k), Some(dk), Some(hk), Some(hv), Some(inner)) if hv > 0 => {
                gdn_recurrent_bytes(lin, hk, hv, dk, inner / hv, k, act_dt)
            }
            _ => 0,
        }
    } else {
        0
    };
    Ok(Some(estimate_pool_bytes(attn_layers, kv_heads, head_dim, kv_cfg.store_dt(act_dt), rec_per_slot, ctx_size, slots, kv_cfg, fast_gpu, radix_cap)))
}

/// Convenience wrapper over [`estimate_path_paged_kv_bytes_checked`] returning `Option<u64>`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn estimate_path_paged_kv_bytes(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    fast_gpu: bool,
) -> Option<u64> {
    estimate_path_paged_kv_bytes_checked(path, ctx_size, slots, kv_cfg, fast_gpu, 0, None)
        .ok()
        .flatten()
}
