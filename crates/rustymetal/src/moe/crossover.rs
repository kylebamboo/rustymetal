//! Zero-sync dual-bucket MoE `QMV <-> QMM` crossover (`moe_route_partition_t1.metal`, `ExecMode::Fast`).
//!
//! Static deterministic crossover driven by `T1Thresholds::t1_moe_mm_min_rows` (tuned offline by
//! `rustymetal tune` / `tune_profile.json` and reset by `--no-tune-profile`; no runtime GPU probe):
//! - Default `m_cross = 4` on `Apple10` (`caps.metal4_tensor && !RUSTYMETAL_NO_M5_TENSOR=1`).
//! - Default `m_cross = 8` on `Apple7..Apple9`.
//! - Explicit `t1.t1_moe_mm_min_rows` override whenever customized away from `T1Thresholds::DEFAULT`.

use super::{MOE_BUCKET_SRAM_MAX_E, MoeBucket, gx_bytes};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::fast_m5_moe::{try_encode_moe_heavy_act_gpu, try_encode_moe_heavy_gpu};
use crate::eval::fast_m5_tensor::is_apple10_m5_default_active;
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, GpuCaps, MatmulParams, THREADGROUP};
use reference::gguf::GgufFormat;
use std::sync::Arc;

pub(crate) const M_CROSS_APPLE10_DEFAULT: usize = 4;
pub(crate) const M_CROSS_APPLE7_9_DEFAULT: usize = 8;

/// Static deterministic per-expert crossover `m_cross`:
/// cold tail (`0 < m_exp < m_cross` -> QMV) vs hot heavy (`m_exp >= m_cross` -> tiled QMM / M5 `matmul2d`).
#[inline]
pub(crate) fn resolve_m_cross(caps: GpuCaps, t1: crate::T1Thresholds) -> usize {
    if t1.t1_moe_mm_min_rows != crate::T1Thresholds::DEFAULT.t1_moe_mm_min_rows {
        t1.t1_moe_mm_min_rows
    } else if is_apple10_m5_default_active(caps) {
        M_CROSS_APPLE10_DEFAULT
    } else {
        M_CROSS_APPLE7_9_DEFAULT
    }
}

/// Whether `prim` uses zero-sync dual-bucket GPU partitioning (`t1_moe_route_partition[_sram]`).
#[inline]
pub(crate) fn is_dual_bucket_prim(prim: Prim, k: usize, caps: GpuCaps) -> bool {
    caps.simdgroup_f16_f32
        && k > 0
        && k.is_multiple_of(32)
        && matches!(
            prim,
            Prim::FastGatherGgufMatmul(fmt)
                | Prim::FastGatherGgufClampedRelu2 { fmt, .. }
                | Prim::FastGatherGgufAct { fmt, .. }
                if supports_t1_fused_gguf(fmt)
        )
}

/// Scratch layout for one shared dual-bucket `t1_moe_route_partition[_sram]` buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct DualBucketLayout {
    pub m_cross: usize,
    pub max_heavy: usize,
    pub max_tail: usize,
    pub tail_off_w: usize,
    pub ind_off_w: usize,
    pub work_off_w: usize,
    pub bytes: usize,
}

#[inline]
const fn align4(w: usize) -> Option<usize> {
    match w.checked_add(3) {
        Some(v) => Some(v & !3usize),
        None => None,
    }
}

/// Compute checked scratch layout for `t1_moe_route_partition[_sram]`.
pub(crate) fn dual_bucket_layout(
    rows: usize,
    e: usize,
    bm_heavy: usize,
    m_cross: usize,
) -> Result<DualBucketLayout> {
    let ovf = || Error::Unsupported(format!("dual-bucket MoE over {rows} rows and {e} experts: layout overflow"));
    if rows >= (1usize << 31) {
        return Err(ovf());
    }
    let max_heavy = rows.div_ceil(bm_heavy).checked_add(e).and_then(|v| v.checked_add(1)).ok_or_else(ovf)?;
    let max_tail = rows.min(e.saturating_add(1)).max(1);
    if max_heavy > 65535 || max_tail > 65535 {
        return Err(Error::Unsupported(format!("gather_matmul over {rows} rows and {e} experts: too many tiles")));
    }
    let h_words = 1usize
        .checked_add(max_heavy.checked_mul(3).ok_or_else(ovf)?)
        .and_then(|v| v.checked_add(rows))
        .ok_or_else(ovf)?;
    let tail_off_w = align4(h_words).ok_or_else(ovf)?;
    let t_words = 1usize
        .checked_add(max_tail.checked_mul(3).ok_or_else(ovf)?)
        .and_then(|v| v.checked_add(rows))
        .ok_or_else(ovf)?;
    let ind_off_w = align4(tail_off_w.checked_add(t_words).ok_or_else(ovf)?).ok_or_else(ovf)?;
    let work_off_w = align4(ind_off_w.checked_add(24).ok_or_else(ovf)?).ok_or_else(ovf)?;
    let work_words = if e <= MOE_BUCKET_SRAM_MAX_E {
        0usize
    } else {
        e.checked_add(1)
            .and_then(|nb| nb.checked_mul(1 + THREADGROUP / 32))
            .ok_or_else(ovf)?
    };
    let total_words = work_off_w.checked_add(work_words).ok_or_else(ovf)?;
    if u32::try_from(total_words).is_err() {
        return Err(ovf());
    }
    let bytes = total_words.checked_mul(4).ok_or_else(ovf)?;
    Ok(DualBucketLayout { m_cross, max_heavy, max_tail, tail_off_w, ind_off_w, work_off_w, bytes })
}

#[inline]
const fn partition_kernel(e: usize) -> &'static str {
    if e <= MOE_BUCKET_SRAM_MAX_E { "t1_moe_route_partition_sram" } else { "t1_moe_route_partition" }
}

fn partition_params_bytes(
    rows: usize,
    e: usize,
    idx_off: u32,
    bm_heavy: usize,
    l: DualBucketLayout,
) -> [u8; 40] {
    let vals: [u32; 10] = [
        rows as u32,
        e as u32,
        idx_off,
        bm_heavy as u32,
        l.m_cross as u32,
        l.max_heavy as u32,
        l.max_tail as u32,
        l.tail_off_w as u32,
        l.ind_off_w as u32,
        l.work_off_w as u32,
    ];
    let mut out = [0u8; 40];
    for (i, v) in vals.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

struct ResolvedDual<'a> {
    sc: &'a Storage,
    layout: DualBucketLayout,
    gx: [u32; 4],
    built: usize,
}

fn resolve_dual<'a>(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    idx_buf: &Storage,
    bucket: MoeBucket<'a>,
    p: &GatherParams,
    bm_heavy: usize,
) -> Result<Option<ResolvedDual<'a>>> {
    let rows = (p.t as usize) * (p.kk as usize);
    let e = p.e as usize;
    match bucket {
        MoeBucket::DualBuild { sc, layout, gx } => {
            enc.set_pipeline(&*ctx.pipeline(partition_kernel(e))?);
            enc.set_buffer(0, idx_buf.buffer(), 0);
            enc.set_buffer(1, sc.buffer(), 0);
            enc.set_bytes(2, &partition_params_bytes(rows, e, p.idx_off, bm_heavy, layout));
            enc.set_bytes(3, &gx_bytes(gx));
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            Ok(Some(ResolvedDual { sc, layout, gx, built: 1 }))
        }
        MoeBucket::DualReuse { sc, layout, gx } => Ok(Some(ResolvedDual { sc, layout, gx, built: 0 })),
        _ => Ok(None),
    }
}

#[inline]
fn dispatch_indirect_slot(
    enc: &crate::eval::NodeEncoder<'_>,
    sc: &Storage,
    ind_base: usize,
    gx: [u32; 4],
    want_gx: usize,
    max_items: usize,
    tg_threads: usize,
) {
    if let Some(slot) = gx.iter().position(|&g| g as usize == want_gx && g > 0) {
        enc.dispatch_threadgroups_indirect(sc.buffer(), ind_base + slot * 12, MTLSize::x(tg_threads));
    } else {
        enc.dispatch_threadgroups(MTLSize::new(want_gx, max_items, 1), MTLSize::x(tg_threads));
    }
}

/// Encode dual-bucket `Prim::FastGatherGgufMatmul(fmt)` / `Prim::FastGatherGgufClampedRelu2`:
/// partition (if Build) -> tail indirect QMV -> heavy indirect QMM / M5 `matmul2d`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_dual_matmul(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: GgufFormat,
    dt: Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    bm_heavy: usize,
) -> Result<Option<usize>> {
    let Some(ResolvedDual { sc, layout, gx, built }) = resolve_dual(ctx, enc, &ins[1], bucket, p, bm_heavy)? else {
        return Ok(None);
    };
    let tail_ind_off = layout.ind_off_w * 4;
    let heavy_ind_off = (layout.ind_off_w + 12) * 4;

    // 1. Tail bucket (`0 < m_exp < m_cross`): coalesced bucketed QMV (`BN = 8`, 128T)
    p.max_items = layout.max_tail as u32;
    let qmv_name = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&qmv_name)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[0].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(7, sc.buffer(), layout.tail_off_w * 4);
    dispatch_indirect_slot(enc, sc, tail_ind_off, gx, n.div_ceil(8), layout.max_tail, 128);

    // 2. Heavy bucket (`m_exp >= m_cross`): Apple10 M5 `matmul2d` or tiled `mm16`/`mm32`/`mm64`
    p.max_items = layout.max_heavy as u32;
    if !try_encode_moe_heavy_gpu(ctx, enc, fmt, dt, inputs, ins, out, sc, heavy_ind_off, gx, p, n, layout.max_heavy)? {
        let (variant, mm_bn, tg_threads) = match bm_heavy {
            MatmulParams::T1_MOE_MM16_BM => ("mm16", MatmulParams::T1_MOE_MM16_BN, 128usize),
            MatmulParams::SMALL_TILE_M => ("mm32", MatmulParams::SMALL_TILE_N, 128usize),
            _ => ("mm64", MatmulParams::T1_MM64_BN, MatmulParams::T1_MM64_THREADS),
        };
        let mm_name = format!("t1_moe_gguf_{variant}_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&mm_name)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 2..4 {
            enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(4, out.buffer(), 0);
        enc.set_bytes(5, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        dispatch_indirect_slot(enc, sc, heavy_ind_off, gx, n.div_ceil(mm_bn), layout.max_heavy, tg_threads);
    }
    Ok(Some(built + 2))
}

/// Encode dual-bucket `Prim::FastGatherGgufAct { fmt, is_geglu }`:
/// partition (if Build) -> tail indirect QMV act -> heavy indirect `mm16_act` / M5 `matmul2d_act`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_dual_act(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: GgufFormat,
    is_geglu: bool,
    dt: Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
) -> Result<Option<usize>> {
    let bm = MatmulParams::T1_MOE_MM16_BM;
    let Some(ResolvedDual { sc, layout, gx, built }) = resolve_dual(ctx, enc, &ins[1], bucket, p, bm)? else {
        return Ok(None);
    };
    p.aux = u32::from(is_geglu);
    let tail_ind_off = layout.ind_off_w * 4;
    let heavy_ind_off = (layout.ind_off_w + 12) * 4;

    // 1. Tail bucket (`0 < m_exp < m_cross`): coalesced bucketed QMV act (`BN = 8`, 128T)
    p.max_items = layout.max_tail as u32;
    let qmv_name = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&qmv_name)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, sc.buffer(), layout.tail_off_w * 4);
    enc.set_buffer(8, ins[0].buffer(), 0);
    enc.set_buffer(9, ins[0].buffer(), 0);
    dispatch_indirect_slot(enc, sc, tail_ind_off, gx, n.div_ceil(8), layout.max_tail, 128);

    // 2. Heavy bucket (`m_exp >= m_cross`): Apple10 M5 `matmul2d_act` or `t1_moe_gguf_mm16_act`
    p.max_items = layout.max_heavy as u32;
    if !try_encode_moe_heavy_act_gpu(ctx, enc, fmt, dt, inputs, ins, out, sc, heavy_ind_off, gx, p, n, layout.max_heavy)? {
        let mm_name = format!("t1_moe_gguf_mm16_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&mm_name)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        dispatch_indirect_slot(
            enc, sc, heavy_ind_off, gx, n.div_ceil(MatmulParams::T1_MOE_MM16_ACT_BN), layout.max_heavy, 128,
        );
    }
    Ok(Some(built + 2))
}
