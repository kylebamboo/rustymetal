//! Bounded header-only validation, pre-load bucketed byte estimation, and loaded-model precheck
//! for Muse-Glimmer (`general.architecture = "muse-glimmer"`) under `rustymetal serve --paged-kv`.
//!
//! Plain `File` reads only (zero `mmap`, zero Metal init, zero weight allocation); stays O(1) on
//! scalar or omitted `sliding_window_pattern` even for huge `block_count` values.

use super::estimate::{hdr_emb_dt, hdr_get};
use crate::gguf::{Header, Value};
use crate::kvcache::pool::geom::{
    ERR_LOCAL_KV_BUDGET_OVERFLOW, ERR_MUSE_DENSE_ONLY, ERR_MUSE_LLAMA4_DYNAMIC_ROPE,
    ERR_MUSE_NO_GLOBAL_NOPE, muse_paged_exact_global_workspace_bytes_checked,
    muse_paged_local_bytes_checked,
};
use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, KvQuant, PagedKvPool};
use crate::nn::LlamaModel;
use crate::{AttnImpl, Dtype, Error, ExecMode, Result};
use std::path::Path;

fn fmt_muse(msg: &str) -> Error {
    Error::Format(format!("Muse-Glimmer paged KV geometry: {msg}"))
}

/// Shared Muse-Glimmer paged-KV rule check (identical precedence across header-only pre-load,
/// router config admission, loader, and loaded public `serve` entry points):
/// 1. Dynamic RoPE scaling refusal
/// 2. All-SWA (no global NoPE layer) refusal
/// 3. Explicit non-dense / sparse global KV refusal (`Auto` resolves to dense).
pub(crate) fn check_muse_paged_kv_rules(
    is_dynamic_rope: bool,
    has_global_nope: bool,
    kv: &KvCacheConfig,
) -> Result<()> {
    if is_dynamic_rope {
        return Err(Error::Unsupported(ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
    }
    if !has_global_nope {
        return Err(Error::Unsupported(ERR_MUSE_NO_GLOBAL_NOPE.into()));
    }
    if kv.dyadic_sparse.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_MUSE_DENSE_ONLY.into()));
    }
    Ok(())
}

/// Model-aware Muse-Glimmer paged-KV precheck that runs BEFORE generic `validate_paged_kv_config`.
pub(crate) fn precheck_loaded_muse_paged_kv(
    model: &LlamaModel,
    cfg: &super::ServeConfig,
) -> Result<Option<KvCacheConfig>> {
    if !cfg.paged_kv {
        return Ok(None);
    }
    let Some(mu) = &model.muse else {
        return Ok(None);
    };
    let is_dynamic_rope = matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
    let has_global_nope = mu.config.is_swa.iter().any(|&s| !s);
    check_muse_paged_kv_rules(is_dynamic_rope, has_global_nope, &cfg.kv_config)?;
    let mut kv = cfg.kv_config;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    Ok(Some(kv))
}

/// Checked local SWA + active Exact staging/scratch byte budget for a loaded Muse-Glimmer model.
pub(crate) fn muse_paged_raw_bytes_checked(
    model: &LlamaModel,
    kv: &KvCacheConfig,
    ctx_size: usize,
    slots: usize,
    radix_cap: Option<usize>,
) -> Result<Option<usize>> {
    let Some(mu) = &model.muse else {
        return Ok(None);
    };
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let n_swa = mu.config.is_swa.iter().filter(|&&s| s).count();
    let n_glo = mu.config.is_swa.len().saturating_sub(n_swa);
    let act_dt = model.activation_dtype();
    let store_dt = kv.store_dt(act_dt);
    let local = muse_paged_local_bytes_checked(
        n_swa,
        model.config.num_heads,
        model.config.num_kv_heads,
        model.config.head_dim,
        mu.config.sliding_window,
        kv.prefill_chunk,
        store_dt,
        act_dt,
        slots,
        radix,
    )?;
    let exact_global = if model.exec_mode == ExecMode::Exact && model.attn_impl == AttnImpl::Exact {
        muse_paged_exact_global_workspace_bytes_checked(
            n_glo,
            model.config.num_heads,
            model.config.num_kv_heads,
            model.config.head_dim,
            ctx_size,
            kv.prefill_chunk,
            store_dt,
            act_dt,
            slots,
        )?
    } else {
        0
    };
    local
        .checked_add(exact_global)
        .ok_or_else(|| Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into()))
        .map(Some)
}

/// Parse `(n_glo, n_swa)` from `muse-glimmer.attention.sliding_window_pattern` matching
/// `src/gguf/muse.rs:29-48` and `reference::muse::swa_pattern_from_period` in O(1) for
/// scalar/omitted patterns.
fn parse_muse_header_pattern(h: &Header, layers: usize) -> Result<(usize, usize)> {
    match hdr_get(h, "muse-glimmer.attention.sliding_window_pattern") {
        Some(Value::Array(arr)) => {
            let b = arr.as_bools().ok_or_else(|| {
                fmt_muse("muse-glimmer.attention.sliding_window_pattern must be a boolean array or integer period")
            })?;
            if b.len() < layers {
                return Err(fmt_muse(
                    "muse-glimmer.attention.sliding_window_pattern shorter than block_count",
                ));
            }
            let n_swa = b[..layers].iter().filter(|&&s| s).count();
            Ok((layers - n_swa, n_swa))
        }
        Some(v) => {
            let p = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or_else(|| {
                fmt_muse("muse-glimmer.attention.sliding_window_pattern must be a boolean array or non-negative integer")
            })?;
            if p <= 1 {
                Ok((layers, 0))
            } else {
                let n_glo = layers / p;
                Ok((n_glo, layers - n_glo))
            }
        }
        None => {
            let n_glo = layers / 4;
            Ok((n_glo, layers - n_glo))
        }
    }
}

struct MuseHeaderDims {
    n_glo: usize,
    n_swa: usize,
    heads: usize,
    hkv: usize,
    head_dim: usize,
    window: usize,
    is_dynamic_rope: bool,
}

fn parse_muse_header_dims(h: &Header) -> Result<MuseHeaderDims> {
    let int = |k: &str| hdr_get(h, &format!("muse-glimmer.{k}")).and_then(Value::as_u64);
    let mtp = int("nextn_predict_layers")
        .and_then(|x| usize::try_from(x).ok())
        .unwrap_or(0);
    let layers = int("block_count")
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .filter(|&l| l > 0)
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.block_count"))?;
    let window = int("attention.sliding_window")
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.sliding_window"))?;
    let (n_glo, n_swa) = parse_muse_header_pattern(h, layers)?;
    if n_swa > 0 && window == 0 {
        return Err(fmt_muse(
            "muse-glimmer.attention.sliding_window must be >= 1 when SWA layers are active",
        ));
    }
    let heads = int("attention.head_count")
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&x| x > 0)
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.head_count"))?;
    let hkv = match hdr_get(h, "muse-glimmer.attention.head_count_kv") {
        None => heads,
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0)
            .ok_or_else(|| fmt_muse("invalid muse-glimmer.attention.head_count_kv"))?,
    };
    if hkv > heads || !heads.is_multiple_of(hkv) {
        return Err(fmt_muse(&format!(
            "muse-glimmer.attention.head_count_kv {hkv} must be <= and divide head_count {heads}"
        )));
    }
    let head_dim = match hdr_get(h, "muse-glimmer.attention.key_length") {
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| fmt_muse("invalid muse-glimmer.attention.key_length"))?,
        None => {
            let hidden = int("embedding_length")
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&d| d > 0)
                .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.key_length"))?;
            if !hidden.is_multiple_of(heads) {
                return Err(fmt_muse(&format!(
                    "muse-glimmer.embedding_length {hidden} is not divisible by head_count {heads}"
                )));
            }
            hidden / heads
        }
    };
    let is_dynamic_rope = match hdr_get(h, "muse-glimmer.rope.scaling.type") {
        None => false,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| fmt_muse("muse-glimmer.rope.scaling.type must be a string"))?;
            s == "dynamic"
        }
    };
    Ok(MuseHeaderDims { n_glo, n_swa, heads, hkv, head_dim, window, is_dynamic_rope })
}

struct MuseHeaderInfo {
    dims: MuseHeaderDims,
    act_dt: Dtype,
}

/// Inspect a `muse-glimmer` GGUF header without reading weights (`Ok(None)` for non-Muse or
/// unreadable/missing paths), sharing full geometry validation with `parse_muse_header_dims`.
fn inspect_muse_paged_header(path: &Path, f32_residual: bool) -> Result<Option<MuseHeaderInfo>> {
    if path.is_dir() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    if hdr_get(&h, "general.architecture").and_then(Value::as_str) != Some("muse-glimmer") {
        return Ok(None);
    }
    let dims = parse_muse_header_dims(&h)?;
    let act_dt = if f32_residual { Dtype::F32 } else { hdr_emb_dt(&h, path) };
    Ok(Some(MuseHeaderInfo { dims, act_dt }))
}

fn check_muse_header_attn_and_kv(
    dims: &MuseHeaderDims,
    act_dt: Dtype,
    explicit_attn: Option<crate::AttnImpl>,
    kv: &KvCacheConfig,
) -> Result<()> {
    if explicit_attn == Some(crate::AttnImpl::Flash) && dims.head_dim > crate::flash::MAX_D {
        return Err(Error::Unsupported(format!(
            "paged_kv: --attn flash requires head_dim <= 512 (got {})",
            dims.head_dim
        )));
    }
    let mut norm = *kv;
    if norm.quant == Some(KvQuant::Auto) {
        norm.quant = None;
    }
    norm.validate(PagedKvPool::validation_dim(dims.head_dim, norm.quant))?;
    norm.check_activation(act_dt)?;
    Ok(())
}

/// True when `path` is a readable `muse-glimmer` GGUF file.
pub(crate) fn is_muse_paged_header(path: &Path) -> bool {
    !path.is_dir()
        && crate::gguf::parse_header_from_file(path)
            .ok()
            .and_then(|h| hdr_get(&h, "general.architecture").and_then(Value::as_str).map(|s| s == "muse-glimmer"))
            .unwrap_or(false)
}

/// Bounded header-only pre-load validator for Muse-Glimmer `--paged-kv` compatibility.
pub fn validate_path_paged_kv_muse(path: &Path, cfg: &super::ServeConfig) -> Result<()> {
    validate_path_paged_kv_muse_with(path, cfg, None, false)
}

/// Bounded header-only pre-load validator for Muse-Glimmer `--paged-kv` compatibility, including
/// header-decidable explicit `--attn flash` (`head_dim <= 512`) and `--kv-dtype` vs `act_dt`.
#[doc(hidden)]
pub fn validate_path_paged_kv_muse_with(
    path: &Path,
    cfg: &super::ServeConfig,
    explicit_attn: Option<crate::AttnImpl>,
    f32_residual: bool,
) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some(info) = inspect_muse_paged_header(path, f32_residual)? else {
        return Ok(());
    };
    super::validate_paged_kv_embeddings(cfg)?;
    super::validate_paged_kv_global_flags(cfg, false, false, false)?;
    check_muse_paged_kv_rules(info.dims.is_dynamic_rope, info.dims.n_glo > 0, &cfg.kv_config)?;
    check_muse_header_attn_and_kv(&info.dims, info.act_dt, explicit_attn, &cfg.kv_config)
}

/// Single-inspection pre-load validator + `--kv-quant auto -> dense` normalizer for Muse-Glimmer
/// `--paged-kv` paths.
#[doc(hidden)]
pub fn validate_and_resolve_path_paged_kv_muse(
    path: &Path,
    cfg: &mut super::ServeConfig,
    explicit_attn: Option<crate::AttnImpl>,
    f32_residual: bool,
) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some(info) = inspect_muse_paged_header(path, f32_residual)? else {
        return Ok(());
    };
    super::validate_paged_kv_embeddings(cfg)?;
    super::validate_paged_kv_global_flags(cfg, false, false, false)?;
    check_muse_paged_kv_rules(info.dims.is_dynamic_rope, info.dims.n_glo > 0, &cfg.kv_config)?;
    check_muse_header_attn_and_kv(&info.dims, info.act_dt, explicit_attn, &cfg.kv_config)?;
    if cfg.kv_config.quant == Some(KvQuant::Auto) {
        cfg.kv_config.quant = None;
    }
    Ok(())
}

/// Header-only checked paged KV byte estimator for an already-parsed `muse-glimmer` [`Header`].
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_muse_header_paged_bytes(
    h: &Header,
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    f32_residual: bool,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    let dims = parse_muse_header_dims(h)?;
    check_muse_paged_kv_rules(dims.is_dynamic_rope, dims.n_glo > 0, kv_cfg)?;
    let mut kv = *kv_cfg;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    let ov = || Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into());
    let act_dt = if f32_residual { Dtype::F32 } else { hdr_emb_dt(h, path) };
    kv.validate(PagedKvPool::validation_dim(dims.head_dim, kv.quant))?;
    kv.check_activation(act_dt)?;
    let store_dt = kv.store_dt(act_dt);
    let eff_chunk = kv
        .prefill_chunk
        .filter(|&c| c > 0)
        .or((serve_prefill_chunk > 0).then_some(serve_prefill_chunk));
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));

    // Checked global NoPE pool bytes (exact parity with `PagedKvPool::estimate_bucketed_bytes`).
    let per_slot_blocks = ctx_size.div_ceil(KV_BLOCK_SIZE).max(1);
    let num_blocks = slots.max(1).checked_mul(per_slot_blocks).ok_or_else(ov)?;
    let blk_rows = num_blocks
        .checked_mul(dims.hkv)
        .and_then(|v| v.checked_mul(KV_BLOCK_SIZE))
        .ok_or_else(ov)?;
    let raw_side = blk_rows
        .checked_mul(dims.head_dim)
        .and_then(|v| v.checked_mul(store_dt.size()))
        .ok_or_else(ov)?;
    let dense_side = crate::alloc::bucket(raw_side);
    if dense_side < raw_side || dense_side == usize::MAX {
        return Err(ov());
    }
    let _planes_check = dense_side
        .checked_mul(2)
        .and_then(|l| dims.n_glo.checked_mul(l))
        .ok_or_else(ov)?;
    let global_bytes = PagedKvPool::estimate_bucketed_bytes(
        dims.n_glo, num_blocks, dims.hkv, KV_BLOCK_SIZE, dims.head_dim, store_dt, None, false,
    );
    if global_bytes == usize::MAX {
        return Err(ov());
    }

    let local_bytes = muse_paged_local_bytes_checked(
        dims.n_swa,
        dims.heads,
        dims.hkv,
        dims.head_dim,
        dims.window,
        eff_chunk,
        store_dt,
        act_dt,
        slots,
        radix,
    )?;

    let exact_global_ws = if exec_mode == ExecMode::Exact && explicit_attn != Some(AttnImpl::Flash) {
        muse_paged_exact_global_workspace_bytes_checked(
            dims.n_glo,
            dims.heads,
            dims.hkv,
            dims.head_dim,
            ctx_size,
            eff_chunk,
            store_dt,
            act_dt,
            slots,
        )?
    } else {
        0
    };

    let total = global_bytes
        .checked_add(local_bytes)
        .and_then(|v| v.checked_add(exact_global_ws))
        .ok_or_else(ov)?;
    Ok(Some(total as u64))
}

/// Checked header-only paged KV byte estimator for a `muse-glimmer` path, honoring `f32_residual`,
/// `exec_mode`, and `explicit_attn`. Returns `Ok(None)` when `path` is not a readable
/// `muse-glimmer` GGUF file.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_path_paged_kv_bytes_muse_checked(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    f32_residual: bool,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    if path.is_dir() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    if hdr_get(&h, "general.architecture").and_then(Value::as_str) != Some("muse-glimmer") {
        return Ok(None);
    }
    estimate_muse_header_paged_bytes(
        &h,
        path,
        ctx_size,
        slots,
        kv_cfg,
        f32_residual,
        exec_mode,
        explicit_attn,
        serve_prefill_chunk,
        radix_cap,
    )
}

#[cfg(test)]
#[path = "muse_tests.rs"]
mod tests;
