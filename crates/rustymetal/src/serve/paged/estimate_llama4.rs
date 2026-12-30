//! Bounded O(1) header-only Llama 4 validation and paged-KV budget estimation
//! (`serve --paged-kv`, zero `mmap`, zero Metal init, zero `block_count`-sized allocations).

use super::estimate::{hdr_emb_dt, hdr_get};
use crate::gguf::{Header, Value};
use crate::kvcache::pool::{
    ERR_DYNAMIC_ROPE_MUSE_LLAMA4, ERR_LLAMA4_DENSE_ONLY, ERR_LLAMA4_FLASH_IROPE,
    ERR_LLAMA4_NO_GLOBAL_NOPE, ERR_LOCAL_KV_BUDGET_OVERFLOW, irope_chunk_layer_bytes_checked,
    irope_effective_rows, llama4_uses_exact_global_gather, llama4_workspace_bytes_checked,
};
use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, KvQuant, PagedKvPool};
use crate::nn::LlamaModel;
use crate::{AttnImpl, Error, ExecMode, Result};
use std::path::Path;

fn fmt_l4(msg: &str) -> Error {
    Error::Format(format!("Llama 4 paged KV geometry: {msg}"))
}

fn overflow_local_kv() -> Error {
    Error::Format(ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
}

/// Shared bounded Llama 4 paged-KV eligibility check (identical precedence across header-only
/// pre-load, router config admission, loader, and loaded public `serve` entry points).
pub(crate) fn check_llama4_paged_kv_rules(
    chunk_size: usize,
    has_global_nope: bool,
    dynamic_rope: bool,
    explicit_flash: bool,
    kv: &KvCacheConfig,
) -> Result<()> {
    if kv.dyadic_sparse.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_LLAMA4_DENSE_ONLY.into()));
    }
    if chunk_size > 0 && explicit_flash {
        return Err(Error::Unsupported(ERR_LLAMA4_FLASH_IROPE.into()));
    }
    if dynamic_rope {
        return Err(Error::Unsupported(ERR_DYNAMIC_ROPE_MUSE_LLAMA4.into()));
    }
    if chunk_size > 0 && !has_global_nope {
        return Err(Error::Unsupported(ERR_LLAMA4_NO_GLOBAL_NOPE.into()));
    }
    Ok(())
}

/// Loaded-model Llama 4 precheck + `Auto -> None` normalization for `serve/paged.rs`.
pub(crate) fn precheck_loaded_llama4(
    model: &LlamaModel,
    cfg: &super::ServeConfig,
) -> Result<Option<KvCacheConfig>> {
    let Some(l4) = &model.llama4 else {
        return Ok(None);
    };
    let c = l4.config.attn_chunk_size;
    let has_global_nope = c == 0
        || (l4.config.no_rope_layer_step > 0 && model.layers.len() >= l4.config.no_rope_layer_step);
    let dynamic_rope = matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
    check_llama4_paged_kv_rules(
        c,
        has_global_nope,
        dynamic_rope,
        model.attn_impl == AttnImpl::Flash,
        &cfg.kv_config,
    )?;
    let mut kv = cfg.kv_config;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    Ok(Some(kv))
}

pub(super) struct Llama4PagedHeader {
    pub(super) chunk_size: usize,
    pub(super) n_glo: usize,
    pub(super) n_irope: usize,
    pub(super) heads: usize,
    pub(super) hkv: usize,
    pub(super) head_dim: usize,
    pub(super) dynamic_rope: bool,
}

fn parse_llama4_paged_header(h: &Header) -> Result<Option<Llama4PagedHeader>> {
    if hdr_get(h, "general.architecture").and_then(Value::as_str) != Some("llama4") {
        return Ok(None);
    }
    let mtp = match hdr_get(h, "llama4.nextn_predict_layers") {
        None => 0usize,
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| fmt_l4("invalid llama4.nextn_predict_layers"))?,
    };
    let layers = hdr_get(h, "llama4.block_count")
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .filter(|&l| l > 0)
        .ok_or_else(|| fmt_l4("missing or invalid llama4.block_count"))?;
    let (step, chunk_size) = match hdr_get(h, "llama4.attention.sliding_window") {
        None => (4usize, 8192usize),
        Some(v) => {
            let w = v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| fmt_l4("invalid llama4.attention.sliding_window"))?;
            if w == 0 {
                (0, 0)
            } else {
                if u32::try_from(w).is_err() {
                    return Err(fmt_l4("llama4.attention.sliding_window exceeds u32"));
                }
                (4, w)
            }
        }
    };
    let heads = hdr_get(h, "llama4.attention.head_count")
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&x| x > 0)
        .ok_or_else(|| fmt_l4("missing or invalid llama4.attention.head_count"))?;
    let hkv = match hdr_get(h, "llama4.attention.head_count_kv") {
        None => heads,
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0)
            .ok_or_else(|| fmt_l4("invalid llama4.attention.head_count_kv"))?,
    };
    if !heads.is_multiple_of(hkv) {
        return Err(fmt_l4(&format!(
            "attention.head_count_kv {hkv} must divide attention.head_count {heads}"
        )));
    }
    let head_dim = match hdr_get(h, "llama4.attention.key_length") {
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0)
            .ok_or_else(|| fmt_l4("invalid llama4.attention.key_length"))?,
        None => {
            let emb = hdr_get(h, "llama4.embedding_length")
                .and_then(Value::as_u64)
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x > 0)
                .ok_or_else(|| fmt_l4("missing llama4.attention.key_length"))?;
            if !emb.is_multiple_of(heads) {
                return Err(fmt_l4(&format!(
                    "embedding_length {emb} is not a multiple of attention.head_count {heads}"
                )));
            }
            emb / heads
        }
    };
    if let Some(v) = hdr_get(h, "llama4.attention.value_length") {
        let vl = v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0)
            .ok_or_else(|| fmt_l4("invalid llama4.attention.value_length"))?;
        if vl != head_dim {
            return Err(fmt_l4(&format!(
                "attention.value_length {vl} != attention.key_length {head_dim}"
            )));
        }
    }
    let dynamic_rope = match hdr_get(h, "llama4.rope.scaling.type") {
        None => false,
        Some(v) => match v.as_str() {
            Some("dynamic") => true,
            Some(_) => false,
            None => return Err(fmt_l4("llama4.rope.scaling.type must be a string")),
        },
    };
    let n_glo = if chunk_size == 0 {
        layers
    } else {
        layers.checked_div(step).unwrap_or(0)
    };
    let n_irope = layers.saturating_sub(n_glo);
    Ok(Some(Llama4PagedHeader {
        chunk_size,
        n_glo,
        n_irope,
        heads,
        hkv,
        head_dim,
        dynamic_rope,
    }))
}

pub(super) fn inspect_llama4_paged_header(path: &Path) -> Result<Option<Llama4PagedHeader>> {
    if !path.is_file() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    parse_llama4_paged_header(&h)
}

fn inspect_llama4_header_and_info(path: &Path) -> Result<Option<(Header, Llama4PagedHeader)>> {
    if !path.is_file() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    let Some(info) = parse_llama4_paged_header(&h)? else {
        return Ok(None);
    };
    Ok(Some((h, info)))
}

/// Bounded header-only pre-load validator for Llama 4 `--paged-kv` compatibility (plain-read
/// GGUF header, zero `mmap`, zero Metal init, O(1) in `block_count`).
pub fn validate_path_paged_kv_llama4(
    path: &Path,
    cfg: &super::ServeConfig,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    f32_residual: bool,
) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((h, info)) = inspect_llama4_header_and_info(path)? else {
        return Ok(());
    };
    check_llama4_paged_kv_rules(
        info.chunk_size,
        info.n_glo > 0,
        info.dynamic_rope,
        explicit_attn == Some(AttnImpl::Flash),
        &cfg.kv_config,
    )?;
    let _ = estimate_llama4_header_paged_bytes(
        &h,
        &info,
        path,
        cfg.ctx_size,
        cfg.slots,
        &cfg.kv_config,
        exec_mode,
        explicit_attn,
        f32_residual,
        cfg.prefill_chunk,
        super::super::profile::effective_radix_cap(cfg.profile),
    )?;
    Ok(())
}

/// Single-inspection pre-load validator + `--kv-quant auto -> dense` normalizer for Llama 4
/// `--paged-kv` paths.
#[doc(hidden)]
pub fn validate_and_resolve_path_paged_kv_llama4(
    path: &Path,
    cfg: &mut super::ServeConfig,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    f32_residual: bool,
) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((h, info)) = inspect_llama4_header_and_info(path)? else {
        return Ok(());
    };
    check_llama4_paged_kv_rules(
        info.chunk_size,
        info.n_glo > 0,
        info.dynamic_rope,
        explicit_attn == Some(AttnImpl::Flash),
        &cfg.kv_config,
    )?;
    let _ = estimate_llama4_header_paged_bytes(
        &h,
        &info,
        path,
        cfg.ctx_size,
        cfg.slots,
        &cfg.kv_config,
        exec_mode,
        explicit_attn,
        f32_residual,
        cfg.prefill_chunk,
        super::super::profile::effective_radix_cap(cfg.profile),
    )?;
    if cfg.kv_config.quant == Some(KvQuant::Auto) {
        cfg.kv_config.quant = None;
    }
    Ok(())
}

/// O(1) checked Llama 4 GGUF paged-KV budget estimator (global NoPE pool + `(slots + radix)`
/// context-capped open iRoPE chunks + one-time widening, Exact local scratch, and Exact global
/// gather workspace). Never calls allocating `model_config()`.
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_llama4_gguf_paged_bytes(
    h: &Header,
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    f32_residual: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<u64> {
    let info = parse_llama4_paged_header(h)?
        .ok_or_else(|| fmt_l4("expected llama4 architecture"))?;
    check_llama4_paged_kv_rules(
        info.chunk_size,
        info.n_glo > 0,
        info.dynamic_rope,
        explicit_attn == Some(AttnImpl::Flash),
        kv_cfg,
    )?;
    estimate_llama4_header_paged_bytes(
        h,
        &info,
        path,
        ctx_size,
        slots,
        kv_cfg,
        exec_mode,
        explicit_attn,
        f32_residual,
        serve_prefill_chunk,
        radix_cap,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_llama4_header_paged_bytes(
    h: &Header,
    info: &Llama4PagedHeader,
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
    f32_residual: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<u64> {
    let mut l4_kv = *kv_cfg;
    if l4_kv.quant == Some(KvQuant::Auto) {
        l4_kv.quant = None;
    }
    if l4_kv.prefill_chunk.is_none() && serve_prefill_chunk > 0 {
        l4_kv.prefill_chunk = Some(serve_prefill_chunk);
    }
    let act_dt = if f32_residual { crate::Dtype::F32 } else { hdr_emb_dt(h, path) };
    let store_dt = l4_kv.store_dt(act_dt);
    let blocks = slots
        .max(1)
        .checked_mul(ctx_size.div_ceil(KV_BLOCK_SIZE).max(1))
        .ok_or_else(overflow_local_kv)?;
    let raw_plane = blocks
        .checked_mul(info.hkv)
        .and_then(|x| x.checked_mul(KV_BLOCK_SIZE))
        .and_then(|x| x.checked_mul(info.head_dim))
        .and_then(|x| x.checked_mul(store_dt.size()))
        .ok_or_else(overflow_local_kv)?;
    if raw_plane > (usize::MAX >> 1) {
        return Err(overflow_local_kv());
    }
    let side = crate::alloc::bucket(raw_plane);
    if side < raw_plane || side.checked_mul(2).and_then(|x| x.checked_mul(info.n_glo)).is_none() {
        return Err(overflow_local_kv());
    }
    let global_bytes = if info.n_glo == 0 {
        0u64
    } else {
        PagedKvPool::estimate_bucketed_bytes(
            info.n_glo,
            blocks,
            info.hkv,
            KV_BLOCK_SIZE,
            info.head_dim,
            store_dt,
            None,
            false,
        ) as u64
    };
    let ctx_cap = (ctx_size > 0).then_some(ctx_size);
    let eff_c = irope_effective_rows(info.chunk_size, ctx_cap);
    let irope_per_slot = irope_chunk_layer_bytes_checked(
        info.n_irope,
        info.hkv,
        eff_c,
        info.head_dim,
        store_dt,
    )
    .ok_or_else(overflow_local_kv)?;
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let total_slots = slots.checked_add(radix).ok_or_else(overflow_local_kv)?;
    let irope_total = irope_per_slot.checked_mul(total_slots).ok_or_else(overflow_local_kv)?;
    let l4_scratch = llama4_workspace_bytes_checked(
        info.n_glo,
        info.heads,
        info.hkv,
        info.chunk_size,
        info.head_dim,
        slots,
        l4_kv.prefill_chunk,
        act_dt,
        store_dt,
        ctx_cap,
        llama4_uses_exact_global_gather(exec_mode, explicit_attn),
    )
    .ok_or_else(overflow_local_kv)?;
    let local_total = irope_total.checked_add(l4_scratch).ok_or_else(overflow_local_kv)?;
    global_bytes.checked_add(local_total as u64).ok_or_else(overflow_local_kv)
}
