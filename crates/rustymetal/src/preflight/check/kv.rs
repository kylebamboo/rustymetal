//! Allocation-free, layout-aware, checked integer KV memory math for `preflight::check`.
//!
//! Shares exact row, plane, growth-step, SWA-ring, shared-K=V, MLA, and sealed-KV formulas with
//! `kvcache::{store,estimate,tq4::sealed}` via `reference::kvcache::Quant`, `reference::tq4::*`,
//! and `kernels::metal::PAGE_SIZE` without adding a `preflight -> kvcache` architecture edge.

use crate::preflight::autotune::{KvQuantCap, ModelByteInventory};
use kernels::metal::PAGE_SIZE;
use reference::dtype::Dtype;
use reference::kvcache::Quant;
use reference::tq4::{BLOCK, CodeWidth, SEAL_ROWS, SINK_ROWS, TAIL_ROWS, check_head_dim};

const KV_MIN_CAPACITY: usize = 256;
const KV_GROWTH_STEP: usize = 4096;

/// Kind of KV cache backing for a compact layer group.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum KvGroupKind {
    /// Full-context global attention (GQA/MHA/MQA).
    Global,
    /// Sliding-window attention; `ring = true` bounds backing rows to `swa_ring_rows`.
    Swa { window: usize, ring: bool },
    /// Multi-head latent attention (`kv_lora_rank + qk_rope_head_dim` single backing plane).
    Mla { latent_dim: usize },
}

/// Compact homogeneous layer group so malicious huge layer counts never cause proportional allocs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct KvLayerGroup {
    pub(crate) count: usize,
    pub(crate) kv_heads: usize,
    pub(crate) k_dim: usize,
    pub(crate) v_dim: usize,
    pub(crate) kind: KvGroupKind,
    /// True when K and V share one backing plane (`attention_k_eq_v = true`).
    pub(crate) shared_k_eq_v: bool,
    /// Optional DSA indexer key dim (`4 B / dim` F32 index plane).
    pub(crate) index_dim: usize,
    /// Optional DSA indexer KPool compression ratio.
    pub(crate) index_kpool: Option<usize>,
}

/// Header-derived KV topology for checked residency computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckKvTopology {
    pub(crate) groups: Vec<KvLayerGroup>,
    pub(crate) store_dtype: Dtype,
    pub(crate) kv_quant_cap: KvQuantCap,
    pub(crate) is_mla: bool,
    pub(crate) is_csa2: bool,
    pub(crate) hybrid_state_bytes_per_slot: u64,
    pub(crate) uniform_swa: bool,
}

impl Default for CheckKvTopology {
    fn default() -> Self {
        Self {
            groups: Vec::new(),
            store_dtype: Dtype::BF16,
            kv_quant_cap: KvQuantCap::default(),
            is_mla: false,
            is_csa2: false,
            hybrid_state_bytes_per_slot: 0,
            uniform_swa: false,
        }
    }
}

/// Result of checking KV quant compatibility and computing checked residency bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KvEvalOutcome {
    /// Validated mode with exact checked KV bytes (including hybrid recurrent state).
    Computed {
        resolved_mode: String,
        kv_bytes: u64,
        /// Unquantized (`none`) bytes when known, for `E_UNQUANT_HEADROOM_AVAILABLE` checks.
        unquant_kv_bytes: Option<u64>,
    },
    /// Required geometry, context, or auto-policy budget facts are unavailable (`kv_bytes: null`).
    Unavailable {
        resolved_mode: Option<String>,
        reason: String,
    },
    /// Proven arch/layout/head-dim incompatibility (`BLOCKED` / `E_KV_UNSUPPORTED`).
    Unsupported { reason: String },
}

/// Canonical CLI name for an optional `reference::kvcache::Quant`.
pub(crate) fn canonical_kv_quant_name(q: Option<Quant>) -> &'static str {
    match q {
        None => "none",
        Some(Quant::Auto) => "auto",
        Some(Quant::Q8) => "q8",
        Some(Quant::Q4) => "q4",
        Some(Quant::Tq4 | Quant::SealedTq4) => "tq4",
        Some(Quant::TqK8V4) => "tq-k8v4",
        Some(Quant::TqK4V2) => "tq-k4v2",
        Some(Quant::TqK3V2) => "tq-k3v2",
        Some(Quant::Affine { .. }) => "affine",
    }
}

/// Page-round `bytes` up to `PAGE_SIZE` using checked integer arithmetic (matches `alloc::bucket`).
pub(crate) fn page_round_u64(bytes: u64) -> Option<u64> {
    let page = PAGE_SIZE as u64;
    let clamped = bytes.max(1);
    let rem = clamped % page;
    if rem == 0 {
        Some(clamped)
    } else {
        clamped.checked_add(page - rem)
    }
}

/// Storage rows reserved at `ctx` matching `KvCacheConfig::rows_at` with checked overflow handling.
pub(crate) fn checked_rows_at(ctx: usize) -> Option<u64> {
    if ctx == 0 {
        return Some(0);
    }
    if ctx <= KV_GROWTH_STEP {
        Some(ctx.next_power_of_two().max(KV_MIN_CAPACITY) as u64)
    } else {
        let blocks = (ctx as u64).checked_add(KV_GROWTH_STEP as u64 - 1)? / (KV_GROWTH_STEP as u64);
        blocks.checked_mul(KV_GROWTH_STEP as u64)
    }
}

/// SWA ring physical rows matching `kvcache::estimate::swa_ring_rows` with checked arithmetic.
pub(crate) fn checked_swa_ring_rows(window: usize, prefill_chunk: usize) -> Option<u64> {
    let slack = (prefill_chunk.max(1024)) as u64;
    let raw = (window as u64).checked_add(slack)?.checked_add(63)?;
    Some(raw & !63u64)
}

fn checked_row_bytes_for_side(
    quant: Option<Quant>,
    is_v: bool,
    dim: usize,
    store_dt: Dtype,
) -> Option<(u64, u64)> {
    match quant {
        None | Some(Quant::Auto) => {
            let main = (dim as u64).checked_mul(store_dt.size() as u64)?;
            Some((main, 0))
        }
        Some(Quant::Tq4) => {
            let qs = ((dim / 8) as u64).checked_mul(4)?;
            let meta = ((dim / 64) as u64).checked_mul(2)?;
            Some((qs, meta))
        }
        Some(Quant::TqK8V4) if is_v => {
            let qs = ((dim / 8) as u64).checked_mul(4)?;
            let meta = ((dim / 64) as u64).checked_mul(2)?;
            Some((qs, meta))
        }
        Some(Quant::TqK8V4) => {
            let main = (Quant::Q8.row_words(dim, store_dt) as u64).checked_mul(4)?;
            Some((main, 0))
        }
        Some(q) => {
            let main = (q.row_words(dim, store_dt) as u64).checked_mul(4)?;
            Some((main, 0))
        }
    }
}

fn checked_sealed_group_bytes(
    g: &KvLayerGroup,
    ctx: usize,
    widths: [CodeWidth; 2],
) -> Option<u64> {
    let filled = ctx.saturating_sub(SINK_ROWS) / SEAL_ROWS * SEAL_ROWS;
    let sealed_rows = if filled == 0 {
        SEAL_ROWS as u64
    } else {
        checked_rows_at(filled)?
    };
    let heads = g.kv_heads as u64;
    let layer_plane = |rows: u64, row_bytes: u64| -> Option<u64> {
        page_round_u64(heads.checked_mul(rows)?.checked_mul(row_bytes)?)
    };
    let k_dense = (g.k_dim as u64).checked_mul(2)?;
    let v_dense = (g.v_dim as u64).checked_mul(2)?;

    let mut per_layer = 0u64;
    let sides: [(usize, u64, CodeWidth); 2] = [
        (g.k_dim, k_dense, widths[0]),
        (g.v_dim, v_dense, widths[1]),
    ];
    let n_sides = if g.shared_k_eq_v { 1 } else { 2 };
    for &(dim, dense_row, bits) in &sides[..n_sides] {
        let sinks = layer_plane(SINK_ROWS as u64, dense_row)?;
        let tail = layer_plane(TAIL_ROWS as u64, dense_row)?;
        let qs_row = ((dim as u64).checked_mul(bits as u64)?) / 8;
        let meta_row = ((dim / BLOCK) as u64).checked_mul(2)?;
        let qs = layer_plane(sealed_rows, qs_row)?;
        let meta = layer_plane(sealed_rows, meta_row)?;
        let blk_mean = layer_plane(sealed_rows / (SEAL_ROWS as u64), dense_row)?;
        per_layer = per_layer
            .checked_add(sinks)?
            .checked_add(tail)?
            .checked_add(qs)?
            .checked_add(meta)?
            .checked_add(blk_mean)?;
    }
    per_layer.checked_mul(g.count as u64)
}

fn checked_index_group_bytes(g: &KvLayerGroup, ctx: usize) -> Option<u64> {
    if g.index_dim == 0 || g.count == 0 {
        return Some(0);
    }
    let rows = match g.index_kpool {
        Some(1) if ctx > 0 => (ctx.checked_next_power_of_two()?.max(64)) as u64,
        Some(kpool) if kpool > 1 => (ctx as u64).checked_add((ctx / kpool) as u64)?,
        _ => checked_rows_at(ctx)?,
    };
    let row_bytes = (g.index_dim as u64).checked_mul(4)?;
    let per_layer = page_round_u64(rows.checked_mul(row_bytes)?)?;
    per_layer.checked_mul(g.count as u64)
}

/// Checked total KV residency (including hybrid recurrent state) for one concrete quant mode.
pub(crate) fn checked_kv_residency_bytes(
    topo: &CheckKvTopology,
    ctx: usize,
    slots: usize,
    prefill_chunk: usize,
    quant: Option<Quant>,
) -> Option<u64> {
    let mut per_slot = topo.hybrid_state_bytes_per_slot;
    let full_rows = checked_rows_at(ctx)?;

    for g in &topo.groups {
        if g.count == 0 {
            continue;
        }
        let index_b = checked_index_group_bytes(g, ctx)?;
        per_slot = per_slot.checked_add(index_b)?;

        match g.kind {
            KvGroupKind::Mla { latent_dim } => {
                // MLA stores one latent+rope plane per layer (BF16/F16/store_dtype).
                let row_b = (latent_dim as u64).checked_mul(topo.store_dtype.size() as u64)?;
                let plane = page_round_u64(full_rows.checked_mul(row_b)?)?;
                per_slot = per_slot.checked_add(plane.checked_mul(g.count as u64)?)?;
            }
            KvGroupKind::Swa { window, ring } => {
                let rows = if ring {
                    full_rows.min(checked_swa_ring_rows(window, prefill_chunk)?)
                } else {
                    full_rows
                };
                // SWA layers remain unquantized when sealed global quant is active.
                let eff_q = if quant.is_some_and(Quant::is_sealed) { None } else { quant };
                let group_b = checked_gqa_group_bytes(g, rows, eff_q, topo.store_dtype)?;
                per_slot = per_slot.checked_add(group_b)?;
            }
            KvGroupKind::Global => {
                let group_b = if let Some((k, v)) = quant.and_then(Quant::sealed_widths) {
                    checked_sealed_group_bytes(g, ctx, [k, v])?
                } else {
                    checked_gqa_group_bytes(g, full_rows, quant, topo.store_dtype)?
                };
                per_slot = per_slot.checked_add(group_b)?;
            }
        }
    }

    per_slot.checked_mul(slots as u64)
}

fn checked_gqa_group_bytes(
    g: &KvLayerGroup,
    rows: u64,
    quant: Option<Quant>,
    store_dt: Dtype,
) -> Option<u64> {
    let heads = g.kv_heads as u64;
    let side_bytes = |is_v: bool, dim: usize| -> Option<u64> {
        let (main_rb, meta_rb) = checked_row_bytes_for_side(quant, is_v, dim, store_dt)?;
        let main_b = page_round_u64(heads.checked_mul(rows)?.checked_mul(main_rb)?)?;
        if meta_rb == 0 {
            Some(main_b)
        } else {
            let meta_b = page_round_u64(heads.checked_mul(rows)?.checked_mul(meta_rb)?)?;
            main_b.checked_add(meta_b)
        }
    };
    let k_b = side_bytes(false, g.k_dim)?;
    let per_layer = if g.shared_k_eq_v {
        k_b
    } else {
        k_b.checked_add(side_bytes(true, g.v_dim)?)?
    };
    per_layer.checked_mul(g.count as u64)
}

/// Request and budget inputs for [`evaluate_kv`].
pub(crate) struct KvEvalInput {
    pub(crate) requested: Option<Quant>,
    pub(crate) ctx_tokens: Option<usize>,
    pub(crate) slots: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) usable_bytes: Option<u64>,
    pub(crate) weight_and_scratch_bytes: Option<u64>,
}

/// Validate KV quant compatibility against architecture/layout rules and compute checked KV bytes.
pub(crate) fn evaluate_kv(
    topo: &CheckKvTopology,
    inv: &ModelByteInventory,
    input: &KvEvalInput,
) -> KvEvalOutcome {
    let requested = input.requested;
    let ctx_tokens = input.ctx_tokens;
    let slots = input.slots;
    let prefill_chunk = input.prefill_chunk;
    let usable_bytes = input.usable_bytes;
    let weight_and_scratch_bytes = input.weight_and_scratch_bytes;
    // 1. Check proven architecture / layout incompatibility BEFORE missing-context checks.
    if let Some(q) = requested
        && let Some(reason) = check_kv_compatibility(topo, q)
    {
        return KvEvalOutcome::Unsupported { reason };
    }

    // 2. Ensure context & geometry are available.
    let Some(ctx) = ctx_tokens else {
        let resolved = match requested {
            Some(Quant::Auto) => None,
            other => Some(canonical_kv_quant_name(other).to_string()),
        };
        return KvEvalOutcome::Unavailable {
            resolved_mode: resolved,
            reason: "context length is unknown; KV cache bytes cannot be estimated".into(),
        };
    };
    if topo.groups.is_empty() && topo.hybrid_state_bytes_per_slot == 0 {
        return KvEvalOutcome::Unavailable {
            resolved_mode: match requested {
                Some(Quant::Auto) => None,
                other => Some(canonical_kv_quant_name(other).to_string()),
            },
            reason: "checkpoint metadata lacks attention KV head geometry".into(),
        };
    }

    // 3. Resolve effective quant mode (including `auto` policy without probing/allocating).
    let unquant = checked_kv_residency_bytes(topo, ctx, slots, prefill_chunk, None);
    let effective = match requested {
        Some(Quant::Auto) => {
            if topo.is_mla || !matches!(topo.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) {
                None
            } else {
                let (Some(usable), Some(fixed), Some(dense_b)) =
                    (usable_bytes, weight_and_scratch_bytes, unquant)
                else {
                    return KvEvalOutcome::Unavailable {
                        resolved_mode: None,
                        reason: "auto KV policy requires verified usable VRAM budget".into(),
                    };
                };
                let pool = usable.saturating_sub(fixed);
                let dense_ok = crate::preflight::autotune::auto_kv_prefers_dense(
                    inv, ctx, slots, dense_b, pool,
                );
                if dense_ok {
                    None
                } else if checked_kv_residency_bytes(
                    topo,
                    ctx,
                    slots,
                    prefill_chunk,
                    Some(Quant::TqK4V2),
                )
                .is_some_and(|b| b <= pool)
                {
                    Some(Quant::TqK4V2)
                } else if checked_kv_residency_bytes(
                    topo,
                    ctx,
                    slots,
                    prefill_chunk,
                    Some(Quant::TqK3V2),
                )
                .is_some_and(|b| b <= pool)
                {
                    Some(Quant::TqK3V2)
                } else {
                    None
                }
            }
        }
        Some(Quant::Tq4) if matches!(topo.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) => {
            Some(Quant::SealedTq4)
        }
        other => other,
    };

    let Some(kv_bytes) = checked_kv_residency_bytes(topo, ctx, slots, prefill_chunk, effective) else {
        return KvEvalOutcome::Unavailable {
            resolved_mode: Some(canonical_kv_quant_name(effective).to_string()),
            reason: "KV cache residency calculation overflowed 64-bit integer range".into(),
        };
    };

    KvEvalOutcome::Computed {
        resolved_mode: canonical_kv_quant_name(effective).to_string(),
        kv_bytes,
        unquant_kv_bytes: unquant,
    }
}

fn check_kv_compatibility(topo: &CheckKvTopology, q: Quant) -> Option<String> {
    if q == Quant::Auto {
        return None;
    }
    if topo.is_csa2 {
        return Some("CSA2 sparse attention refuses --kv-quant cache overrides".into());
    }
    if topo.is_mla {
        return Some(format!(
            "--kv-quant {} is unsupported on compressed MLA latent caches (use none)",
            canonical_kv_quant_name(Some(q))
        ));
    }
    if topo.uniform_swa && (q.is_tq4() || q.is_sealed()) {
        return Some(format!(
            "--kv-quant {} is unsupported on uniform sliding-window architectures",
            canonical_kv_quant_name(Some(q))
        ));
    }
    match q {
        Quant::TqK4V2 | Quant::TqK3V2 | Quant::SealedTq4 => {
            if !matches!(topo.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) {
                return Some(format!(
                    "--kv-quant {} requires a sealed-KV compatible architecture and global head_dim",
                    canonical_kv_quant_name(Some(q))
                ));
            }
        }
        Quant::Tq4 | Quant::TqK8V4 => {
            if !topo.kv_quant_cap.supports_tq4() {
                return Some(format!(
                    "--kv-quant {} is unsupported for this model architecture or head_dim",
                    canonical_kv_quant_name(Some(q))
                ));
            }
            if topo.groups.iter().any(|g| {
                matches!(g.kind, KvGroupKind::Global)
                    && (check_head_dim(g.k_dim).is_err() || check_head_dim(g.v_dim).is_err())
            }) {
                return Some(format!(
                    "--kv-quant {} requires attention head_dim divisible by 64",
                    canonical_kv_quant_name(Some(q))
                ));
            }
        }
        Quant::Affine { .. } => {
            if matches!(topo.kv_quant_cap, KvQuantCap::None) {
                return Some(format!(
                    "--kv-quant {} is unsupported for this model architecture",
                    canonical_kv_quant_name(Some(q))
                ));
            }
            for g in &topo.groups {
                if let Err(msg) = q.check(g.k_dim) {
                    return Some(format!(
                        "--kv-quant {} incompatible with head_dim {}: {msg}",
                        canonical_kv_quant_name(Some(q)),
                        g.k_dim
                    ));
                }
                if !g.shared_k_eq_v
                    && let Err(msg) = q.check(g.v_dim)
                {
                    return Some(format!(
                        "--kv-quant {} incompatible with value head_dim {}: {msg}",
                        canonical_kv_quant_name(Some(q)),
                        g.v_dim
                    ));
                }
            }
        }
        Quant::Auto => {}
    }
    None
}
