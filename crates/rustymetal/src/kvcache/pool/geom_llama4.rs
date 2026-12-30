//! Llama 4 dense global NoPE + chunked iRoPE paged-KV eligibility and checked workspace budgeting.

use super::irope::irope_rows_at;
use crate::kvcache::{KvCacheConfig, KvQuant};
use crate::nn::LlamaModel;
use crate::{AttnImpl, Dtype, Error, ExecMode, Result};

/// Pinned refusal string for non-dense or sparse Llama 4 paged global KV.
pub(crate) const ERR_LLAMA4_DENSE_ONLY: &str =
    "--paged-kv: Llama 4 paged KV supports dense unquantised global KV only";
/// Pinned refusal string for `AttnImpl::Flash` on chunked iRoPE Llama 4.
pub(crate) const ERR_LLAMA4_FLASH_IROPE: &str =
    "Llama 4 chunked iRoPE does not support AttnImpl::Flash";
/// Pinned refusal string when chunked iRoPE Llama 4 has zero global NoPE layers.
pub(crate) const ERR_LLAMA4_NO_GLOBAL_NOPE: &str =
    "--paged-kv: Llama 4 requires at least one global NoPE layer";

/// Shared loaded-model Llama 4 paged-KV eligibility check (called by `kv_load` and `PagedPoolGeometry`).
pub(crate) fn check_llama4_paged_kv_model(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<()> {
    let Some(l4) = &model.llama4 else {
        return Ok(());
    };
    if cfg.dyadic_sparse.is_some() || cfg.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_LLAMA4_DENSE_ONLY.into()));
    }
    if l4.config.attn_chunk_size > 0 && model.attn_impl == AttnImpl::Flash {
        return Err(Error::Unsupported(ERR_LLAMA4_FLASH_IROPE.into()));
    }
    if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
        return Err(Error::Unsupported(super::geom::ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
    }
    if l4.config.attn_chunk_size > 0
        && (l4.config.no_rope_layer_step == 0 || model.layers.len() < l4.config.no_rope_layer_step)
    {
        return Err(Error::Unsupported(ERR_LLAMA4_NO_GLOBAL_NOPE.into()));
    }
    Ok(())
}

/// Whether Llama 4 multi-token global/pooled paged attention uses the Exact gather +
/// `AttnImpl::Exact` path (and therefore reserves Exact global gather + score workspace).
pub(crate) fn llama4_uses_exact_global_gather(
    exec_mode: ExecMode,
    explicit_attn: Option<AttnImpl>,
) -> bool {
    exec_mode == ExecMode::Exact && explicit_attn != Some(AttnImpl::Flash)
}

fn checked_bucket(raw: usize) -> Option<usize> {
    if raw > (usize::MAX >> 1) {
        return None;
    }
    let b = crate::alloc::bucket(raw);
    (b >= raw && b != usize::MAX).then_some(b)
}

/// Effective open-chunk row count for Llama 4 local iRoPE budgeting:
/// `irope_rows_at(ctx.min(chunk_size), chunk_size)` when `ctx_size` is `Some(ctx > 0)`,
/// or full `chunk_size` when uncapped (`None` / `Some(0)`).
pub(crate) fn irope_effective_rows(chunk_size: usize, ctx_size: Option<usize>) -> usize {
    if chunk_size == 0 {
        return 0;
    }
    match ctx_size.filter(|&ctx| ctx > 0) {
        Some(ctx) => irope_rows_at(ctx.min(chunk_size), chunk_size),
        None => chunk_size,
    }
}

/// Checked per-slot disjoint chunked iRoPE open-chunk bytes for `irope_layers` layers:
/// `irope_layers * 2 * bucket(hkv * rows * head_dim * store_dt.size())`.
pub(crate) fn irope_chunk_layer_bytes_checked(
    irope_layers: usize,
    hkv: usize,
    rows: usize,
    head_dim: usize,
    store_dt: Dtype,
) -> Option<usize> {
    if irope_layers == 0 || rows == 0 {
        return Some(0);
    }
    let raw_side = hkv
        .checked_mul(rows)?
        .checked_mul(head_dim)?
        .checked_mul(store_dt.size())?;
    let side = checked_bucket(raw_side)?;
    let per_layer = side.checked_mul(2)?;
    irope_layers.checked_mul(per_layer)
}

/// Checked Llama 4 transient workspace bytes:
/// - local iRoPE widening (`store_dt != act_dt`, capped at `eff_c`),
/// - multi-slot block-rounded Exact global gather materialization intermediates
///   (`slots.max(1) * 4 * bucket(hkv * ctx_rounded * head_dim * store_dt)`) when
///   `exact_global_gather && n_glo > 0 && ctx > 0`, and
/// - shared Exact attention score scratch (`attention_scratch_bound` over
///   `max_tk = eff_c.max(ctx)` when `exact_global_gather && n_glo > 0 && ctx > 0`, else `eff_c`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn llama4_workspace_bytes_checked(
    n_glo: usize,
    heads: usize,
    hkv: usize,
    chunk_size: usize,
    head_dim: usize,
    slots: usize,
    prefill_chunk: Option<usize>,
    act_dt: Dtype,
    store_dt: Dtype,
    ctx_size: Option<usize>,
    exact_global_gather: bool,
) -> Option<usize> {
    let eff_c = irope_effective_rows(chunk_size, ctx_size);
    let widen = if eff_c > 0 && store_dt != act_dt {
        let raw_side = hkv
            .checked_mul(eff_c)?
            .checked_mul(head_dim)?
            .checked_mul(act_dt.size())?;
        checked_bucket(raw_side)?.checked_mul(2)?
    } else {
        0
    };
    let active_ctx = ctx_size.filter(|&c| c > 0);
    let global_active = exact_global_gather && n_glo > 0 && active_ctx.is_some();
    let gather_planes = if let Some(ctx) = active_ctx.filter(|_| global_active) {
        let ctx_rounded = ctx.div_ceil(super::KV_BLOCK_SIZE).checked_mul(super::KV_BLOCK_SIZE)?;
        let raw_plane = hkv
            .checked_mul(ctx_rounded)?
            .checked_mul(head_dim)?
            .checked_mul(store_dt.size())?;
        let plane = checked_bucket(raw_plane)?;
        slots.max(1).checked_mul(4)?.checked_mul(plane)?
    } else {
        0
    };
    let max_tk = if let Some(ctx) = active_ctx.filter(|_| global_active) {
        eff_c.max(ctx)
    } else {
        eff_c
    };
    let exact_scratch = if max_tk > 0 {
        let tq_raw = prefill_chunk.filter(|&c| c > 0).unwrap_or(1024);
        let tq = active_ctx.map_or(tq_raw, |ctx| tq_raw.min(ctx));
        let row = heads.checked_mul(max_tk)?.checked_mul(act_dt.size())?;
        if row > (usize::MAX >> 1) {
            return None;
        }
        let prefill_scratch =
            crate::eval::attention_scratch_bound(heads, tq, max_tk, act_dt.size(), usize::MAX);
        let short_node =
            crate::eval::attention_scratch_bound(heads, tq.min(4), max_tk, act_dt.size(), usize::MAX);
        if prefill_scratch == usize::MAX || short_node == usize::MAX {
            return None;
        }
        let s = slots.max(1);
        if s == 1 {
            prefill_scratch.max(short_node)
        } else {
            let mixed = prefill_scratch.checked_add((s - 1).checked_mul(short_node)?)?;
            let all_short = s.checked_mul(short_node)?;
            mixed.max(all_short)
        }
    } else {
        0
    };
    widen.checked_add(gather_planes)?.checked_add(exact_scratch)
}
