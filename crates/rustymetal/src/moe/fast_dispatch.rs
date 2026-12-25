//! Tier T1 batched MoE `simdgroup_matrix` dispatch (`ExecMode::Fast`).
//! Consumes the existing deterministic `moe_bucket` tile list (`sc`) for `Prim::FastGatherMatmul`
//! and `Prim::FastGatherGgufMatmul`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

pub(crate) use super::fast_route::{
    encode_combine_sigmoid_add_gpu, encode_combine_sigmoid_gpu, encode_route_softmax_gpu,
    encode_route_v3_topk_gpu, route_fast, try_fast_moe_combine_sigmoid,
    try_fast_moe_combine_sigmoid_add, try_fast_moe_route_v3_topk,
};
pub(super) use super::fast_route::{can_fast_route_v3_sigmoid, lazy_v3_weights};

#[inline]
pub(super) fn use_fast_bucketed_moe(rows: usize, e: usize) -> bool {
    super::bucketed(rows, e, crate::active_t1_thresholds().t1_moe_mm_min_rows)
}

/// Dispatch a bucketed T1 MoE kernel using GPU indirect args `{want_gx, n_active_items, 1}` when
/// `want_gx` matches one of the 4 slots written by `moe_bucket` (zero empty TGs, zero CPU sync),
/// falling back to a host-sized `max_items` grid otherwise.
pub(super) fn dispatch_bucketed(
    enc: &crate::eval::NodeEncoder<'_>,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    want_gx: usize,
    max_items: usize,
    tg_threads: usize,
) {
    if let Some(slot) = gx.iter().position(|&g| g as usize == want_gx && g > 0) {
        enc.dispatch_threadgroups_indirect(sc.buffer(), ind_off + slot * 12, MTLSize::x(tg_threads));
    } else {
        enc.dispatch_threadgroups(MTLSize::new(want_gx, max_items, 1), MTLSize::x(tg_threads));
    }
}

/// Try to encode a bucketed T1 MoE matmul (`Prim::FastGatherMatmul` or `Prim::FastGatherGgufMatmul`)
/// using coalesced bucketed QMV (`t1_moe_gguf_bucket_qmv_*`) or hardware `simdgroup_matrix`
/// (`128T` `16x64` `mm16`, `128T` `32x64` `mm32`, or `256T` `64x64` `mm64`).
/// Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to the T2 bucketed kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_bucketed(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    p: &mut GatherParams,
    n: usize,
    max_items: usize,
    bm: usize,
) -> Result<bool> {
    if p.k == 0 {
        return Ok(false);
    }
    match prim {
        Prim::FastGatherGgufMatmul(fmt) | Prim::FastGatherGgufClampedRelu2 { fmt, .. }
            if supports_t1_fused_gguf(fmt) =>
        {
            let rows = (p.t as usize) * (p.kk as usize);
            let sparse_qmv = (rows <= (p.e as usize).saturating_mul(super::FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT)
                || (matches!(prim, Prim::FastGatherGgufClampedRelu2 { .. }) && !ctx.caps.simdgroup_f16_f32))
                && (p.k as usize).is_multiple_of(32);
            if sparse_qmv {
                let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), node.dtype().name());
                enc.set_pipeline(&*ctx.pipeline(&kname)?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 2..4 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(3, ins[0].buffer(), 0);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(7, sc.buffer(), 0);
                dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
                return Ok(true);
            }
            if !ctx.caps.simdgroup_f16_f32 {
                return Ok(false);
            }
            let (variant, mm_bn, tg_threads) = match bm {
                MatmulParams::T1_MOE_MM16_BM => ("mm16", MatmulParams::T1_MOE_MM16_BN, 128usize),
                MatmulParams::SMALL_TILE_M => ("mm32", MatmulParams::SMALL_TILE_N, 128usize),
                _ => ("mm64", MatmulParams::T1_MM64_BN, MatmulParams::T1_MM64_THREADS),
            };
            let kname = format!("t1_moe_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 2..4 {
                enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(mm_bn), max_items, tg_threads);
            Ok(true)
        }
        Prim::FastGatherMatmul if ctx.caps.simdgroup_f16_f32 => {
            let (variant, mm_bn, tg_threads) = if bm != MatmulParams::TILE_M {
                ("mm32", MatmulParams::SMALL_TILE_N, 128usize)
            } else {
                ("mm64", MatmulParams::T1_MM64_BN, MatmulParams::T1_MM64_THREADS)
            };
            let w = &inputs[2];
            let ws = w.strides();
            (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
            let tag = crate::eval::matmul::dtype_tag(inputs[0].dtype(), node.dtype());
            let kname = format!("t1_moe_dense_{variant}_{tag}");
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(mm_bn), max_items, tg_threads);
            Ok(true)
        }
        _ => Ok(false),
    }
}

const SPECIALIZED_QMV_EXCLUSIVE_ROWS: usize = 32;

/// Static eligibility predicate for the pair-interleaved Q4_0 MoE decode kernels
/// (`t1_moe_gguf_q40_qmv_nr{2,4}_sg{2,4}_<dt>`, `t1_moe_gguf_q40_act_nr2_sg4_<dt>`, `msl/fast/moe_q40_t1.metal`):
/// `fmt == Q4_0`, unbucketed `rows < 32`, `K % 32 == 0`, non-OAI (`aux <= 1`), and 16-byte-aligned
/// contiguous activation rows (`vec<T, 4>` loads). Falls back deterministically to generic
/// `t1_moe_gguf_qmv[_act]` otherwise.
fn use_moe_q40_il(fmt: reference::gguf::GgufFormat, p: &GatherParams, k: usize, rows: usize) -> bool {
    fmt == reference::gguf::GgufFormat::Q4_0
        && rows < SPECIALIZED_QMV_EXCLUSIVE_ROWS
        && k.is_multiple_of(32)
        && p.aux <= 1
        && p.x_cs == 1
        && p.x_off % 4 == 0
        && (p.t <= 1 || p.x_ts % 4 == 0)
        && (p.kk <= 1 || p.x_js % 4 == 0)
}

/// Profile-label predicate mirroring [`use_moe_q40_il`] for `Prim::FastGatherGgufMatmul(Q4_0)` and
/// `Prim::FastGatherGgufAct { fmt: Q4_0, .. }`.
pub(crate) fn is_moe_q40_decode(x: &Array, w: &Array) -> bool {
    if x.ndim() != 3 || w.ndim() < 1 {
        return false;
    }
    let (t, kk, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let rows = t * kk;
    let e = w.shape()[0];
    let st = x.strides();
    !use_fast_bucketed_moe(rows, e)
        && rows < SPECIALIZED_QMV_EXCLUSIVE_ROWS
        && k > 0
        && k.is_multiple_of(32)
        && st[2] == 1
        && x.offset().is_multiple_of(4)
        && (t <= 1 || st[0] % 4 == 0)
        && (kk <= 1 || st[1] % 4 == 0)
}

/// Static eligibility predicate for the 8-lanes-per-super-block Q4_K MoE decode kernels
/// (`t1_moe_gguf_q4k_qmv_nr{2,4}_sg2_<dt>`, `t1_moe_gguf_q4k_act_nr4_sg2_<dt>`, `msl/fast/moe_q4k_t1.metal`):
/// `fmt == Q4K`, unbucketed (`rows < 32` and `!use_fast_bucketed_moe`), `K % 256 == 0`,
/// non-OAI (`aux <= 1`), 16-byte-aligned contiguous activation rows (`vec<T, 4>` loads),
/// and 16-byte-aligned `QS` byte offsets (`uint4` loads; super-block size is 144 B, `144 % 16 == 0`).
/// Falls back deterministically to generic `t1_moe_gguf_qmv[_act]` otherwise.
fn use_moe_q4k_il(
    fmt: reference::gguf::GgufFormat,
    p: &GatherParams,
    k: usize,
    rows: usize,
    qs_off_bytes: usize,
) -> bool {
    fmt == reference::gguf::GgufFormat::Q4K
        && !use_fast_bucketed_moe(rows, p.e as usize)
        && rows < SPECIALIZED_QMV_EXCLUSIVE_ROWS
        && k > 0
        && k.is_multiple_of(256)
        && p.aux <= 1
        && p.x_cs == 1
        && p.x_off % 4 == 0
        && (p.t <= 1 || p.x_ts % 4 == 0)
        && (p.kk <= 1 || p.x_js % 4 == 0)
        && qs_off_bytes.is_multiple_of(16)
}

/// Profile-label predicate mirroring [`use_moe_q4k_il`] for `Prim::FastGatherGgufMatmul(Q4K)`,
/// `Prim::FastGatherGgufMatmulBias(Q4K)`, and `Prim::FastGatherGgufAct { fmt: Q4K, .. }`.
pub(crate) fn is_moe_q4k_decode(x: &Array, w: &Array, u: Option<&Array>) -> bool {
    if x.ndim() != 3 || w.ndim() < 1 {
        return false;
    }
    let (t, kk, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let rows = t * kk;
    let e = w.shape()[0];
    let st = x.strides();
    let w_off_ok = (w.offset() * w.dtype().size()).is_multiple_of(16);
    let u_off_ok = u.is_none_or(|ua| (ua.offset() * ua.dtype().size()).is_multiple_of(16));
    !use_fast_bucketed_moe(rows, e)
        && rows < SPECIALIZED_QMV_EXCLUSIVE_ROWS
        && k > 0
        && k.is_multiple_of(256)
        && st[2] == 1
        && x.offset().is_multiple_of(4)
        && (t <= 1 || st[0] % 4 == 0)
        && (kk <= 1 || st[1] % 4 == 0)
        && w_off_ok
        && u_off_ok
}

/// Deterministic schedule rule for `t1_moe_gguf_q40_qmv` (`msl/fast/moe_q40_t1.metal`):
/// - `n >= 2048 && k <= 1024`: `NR = 4, NSG = 2` (64 threads, 8 cols/TG) to amortise `x` loads
///   and `simd_sum` across 4 rows on short-K wide-N projections (e.g. Gemma 4 `down_exps`
///   `[128, 2816, 704]`, `kk = 8`, F32 cold-ring M3 Ultra `bench_muse_decode`: `29.1 us min /
///   30.2 us med` = 306 / 296 GB/s vs `nr2_sg4` `30.7 us / 32.1 us` = 291 / 278 GB/s, -5.9%);
/// - `n >= 2048 && k > 1024`: `NR = 2, NSG = 4` (128 threads, 8 cols/TG; deep-K `[32, 2816, 2048]`
///   F32 cold-ring M3 Ultra: `40.0 us` vs `nr4_sg2` `41.1 us`);
/// - `n < 2048`: `NR = 2, NSG = 2` (64 threads, 4 cols/TG).
///
/// All three compute 0-ULP identical per-SG `simd_sum`s.
#[inline]
pub(crate) fn moe_q40_qmv_schedule(n: usize, k: usize, dt: crate::Dtype) -> (String, usize, usize) {
    if n >= 2048 && k <= 1024 {
        (format!("t1_moe_gguf_q40_qmv_nr4_sg2_{}", dt.name()), 8usize, 64usize)
    } else if n >= 2048 {
        (format!("t1_moe_gguf_q40_qmv_nr2_sg4_{}", dt.name()), 8usize, 128usize)
    } else {
        (format!("t1_moe_gguf_q40_qmv_nr2_sg2_{}", dt.name()), 4usize, 64usize)
    }
}

/// Deterministic schedule rule for `t1_moe_gguf_q4k_qmv` (`msl/fast/moe_q4k_t1.metal`):
/// `NR = 4, NSG = 2` (64 threads, 8 cols/TG) for `n >= 2048` (e.g. GLM-4.7-Flash `down_exps`
/// `N = 2048`) to amortise `x[8]` loads/sums across 4 rows, and `NR = 2, NSG = 2` (64 threads,
/// 4 cols/TG) for narrower outputs. Measured on M3 Ultra (`v050-perf-q4k-and-moe-q56k`); both
/// compute 0-ULP identical per-SG `simd_sum`s.
#[inline]
pub(crate) fn moe_q4k_qmv_schedule(n: usize, dt: crate::Dtype) -> (String, usize, usize) {
    if n >= 2048 {
        (format!("t1_moe_gguf_q4k_qmv_nr4_sg2_{}", dt.name()), 8usize, 64usize)
    } else {
        (format!("t1_moe_gguf_q4k_qmv_nr2_sg2_{}", dt.name()), 4usize, 64usize)
    }
}

/// Encode `Prim::FastGatherGgufMatmul(fmt)` decode rows (unbucketed rows)
/// with `t1_moe_gguf_q40_qmv` (interleaved Q4_0), `t1_moe_gguf_q4k_qmv` (coalesced Q4_K), or
/// generic `t1_moe_gguf_qmv` (`0` SRAM, `0` TG barriers).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_qmv(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    p: &GatherParams,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<bool> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(false);
    }
    let qs_off_bytes = inputs[2].offset() * inputs[2].dtype().size();
    let (kname, cols, tg_threads) = if use_moe_q40_il(fmt, p, k, rows) {
        moe_q40_qmv_schedule(n, k, dt)
    } else if use_moe_q4k_il(fmt, p, k, rows, qs_off_bytes) {
        moe_q4k_qmv_schedule(n, dt)
    } else {
        (format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name()), 8usize, 128usize)
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[0].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tg_threads));
    Ok(true)
}

/// Resolve or build the `bm`-row `moe_bucket` scratch for bucketed T1 kernels.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_bucket<'a>(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    idx_buf: &Storage,
    bucket: super::MoeBucket<'a>,
    p: &mut GatherParams,
    rows: usize,
    e: usize,
    bm: usize,
    what: &str,
) -> Result<(&'a Storage, usize, [u32; 4], usize, usize)> {
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!("{what} over {rows} rows and {e} experts: too many tiles")));
    }
    p.max_items = max_items as u32;
    let (sc, ind_off, gx, built) = match bucket {
        super::MoeBucket::Build { sc, ind_off, gx } => {
            enc.set_pipeline(&*ctx.pipeline(super::moe_bucket_kernel(e))?);
            enc.set_buffer(0, idx_buf.buffer(), 0);
            enc.set_buffer(1, sc.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.set_value(3, bm as u32);
            enc.set_bytes(4, &super::gx_bytes(gx));
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            (sc, ind_off, gx, 1usize)
        }
        super::MoeBucket::Reuse { sc, ind_off, gx } => (sc, ind_off, gx, 0usize),
        super::MoeBucket::None => {
            return Err(Error::Internal(format!("bucketed {what} without moe_bucket scratch")));
        }
    };
    Ok((sc, ind_off, gx, max_items, built))
}

/// Deterministic schedule selector for `Prim::FastGatherGgufAct` (`docs/fp-contract/moe.md`).
/// Routes unbucketed rows to direct QMV. Bucketed runs dispatch
/// `t1_moe_gguf_mm16_act` iff `rows > E * 4 && has_simdgroup_f16`, else `t1_moe_gguf_bucket_qmv_act`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FastActSchedule {
    DirectQmv,
    BucketQmv,
    Mm16Act,
}

#[inline]
pub(crate) fn fast_act_schedule(rows: usize, e: usize, has_simdgroup_f16: bool) -> FastActSchedule {
    if !use_fast_bucketed_moe(rows, e) {
        FastActSchedule::DirectQmv
    } else if rows > e.saturating_mul(super::FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT) && has_simdgroup_f16 {
        FastActSchedule::Mm16Act
    } else {
        FastActSchedule::BucketQmv
    }
}

/// Encode `Prim::FastGatherGgufAct { fmt, is_geglu }` per [`fast_act_schedule`]:
/// `Mm16Act` (`t1_moe_gguf_mm16_act`), `BucketQmv` (`t1_moe_gguf_bucket_qmv_act`), or
/// `DirectQmv` (unbucketed `t1_moe_gguf_{q40,q4k,qmv}_act`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_act(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    is_geglu: bool,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<Option<usize>> {
    if k == 0 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(None);
    }
    p.aux = u32::from(is_geglu);
    match fast_act_schedule(rows, e, ctx.caps.simdgroup_f16_f32) {
        FastActSchedule::Mm16Act => {
            let (sc, ind_off, gx, max_items, built) = resolve_bucket(
                ctx,
                enc,
                &ins[1],
                bucket,
                p,
                rows,
                e,
                MatmulParams::T1_MOE_MM16_BM,
                "gather_gguf_act",
            )?;
            let kname = format!("t1_moe_gguf_mm16_act_{}_{}", fmt.name(), dt.name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
                enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(5, out.buffer(), 0);
            enc.set_bytes(6, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(
                enc,
                sc,
                ind_off,
                gx,
                n.div_ceil(MatmulParams::T1_MOE_MM16_ACT_BN),
                max_items,
                128,
            );
            return Ok(Some(built + 1));
        }
        FastActSchedule::BucketQmv => {
            let (sc, ind_off, gx, max_items, built) = resolve_bucket(
                ctx,
                enc,
                &ins[1],
                bucket,
                p,
                rows,
                e,
                MatmulParams::T1_MOE_MM16_BM,
                "gather_gguf_act",
            )?;
            let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
                enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(5, out.buffer(), 0);
            enc.set_bytes(6, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            enc.set_buffer(8, ins[0].buffer(), 0);
            enc.set_buffer(9, ins[0].buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
            return Ok(Some(built + 1));
        }
        FastActSchedule::DirectQmv => {}
    }
    let g_off_bytes = inputs[2].offset() * inputs[2].dtype().size();
    let u_off_bytes = inputs[4].offset() * inputs[4].dtype().size();
    if use_moe_q40_il(fmt, p, k, rows) {
        let kname = format!("t1_moe_gguf_q40_act_nr2_sg4_{}", dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, ins[1].buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
        return Ok(Some(1));
    }
    if use_moe_q4k_il(fmt, p, k, rows, g_off_bytes | u_off_bytes) {
        // Measured on M3 Ultra (`v050-perf-q4k-and-moe-q56k`, GLM-4.7-Flash N=1536 K=2048 topk=4):
        // `(4, 2)` (64 threads, 8 cols/TG) reuses `x[8]` across 8 gate+up rows with 0 register spills
        // (+52.4% over `(2, 4)`, 429 vs 281 GB/s med).
        let kname = format!("t1_moe_gguf_q4k_act_nr4_sg2_{}", dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, ins[1].buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(64));
        return Ok(Some(1));
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[0].buffer(), 0);
    enc.set_buffer(9, ins[0].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(Some(1))
}

/// Encode `Prim::FastGatherGgufSwiGluOai` (fused gate + gate_bias + up + up_bias + clamped
/// `swiglu_oai`) using `t1_moe_gguf_bucket_qmv_act` or `t1_moe_gguf_qmv_act` with `aux = 2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_oai(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    alpha_bits: u32,
    limit_bits: u32,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufSwiGluOai requires T1 GGUF QMV support".into()));
    }
    p.aux = 2;
    p.w_ns = i64::from(alpha_bits);
    p.w_ks = i64::from(limit_bits);
    let gb_off = inputs[6].offset() * inputs[6].dtype().size();
    let ub_off = inputs[7].offset() * inputs[7].dtype().size();
    if use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) = resolve_bucket(
            ctx,
            enc,
            &ins[1],
            bucket,
            p,
            rows,
            e,
            MatmulParams::SMALL_TILE_M,
            "gather_gguf_swiglu_oai",
        )?;
        let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        enc.set_buffer(8, ins[6].buffer(), gb_off);
        enc.set_buffer(9, ins[7].buffer(), ub_off);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[6].buffer(), gb_off);
    enc.set_buffer(9, ins[7].buffer(), ub_off);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastGatherGgufMatmulBias` (fused gathered GGUF matvec + expert bias) using
/// `t1_moe_gguf_bucket_qmv` or `t1_moe_gguf_qmv` with `aux = 1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_qmv_bias(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufMatmulBias requires T1 GGUF QMV support".into()));
    }
    p.aux = 1;
    let b_off = inputs[4].offset() * inputs[4].dtype().size();
    if use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) = resolve_bucket(
            ctx,
            enc,
            &ins[1],
            bucket,
            p,
            rows,
            e,
            MatmulParams::SMALL_TILE_M,
            "gather_gguf_matmul_bias",
        )?;
        let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 2..4 {
            enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, ins[4].buffer(), b_off);
        enc.set_buffer(4, out.buffer(), 0);
        enc.set_bytes(5, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let qs_off_bytes = inputs[2].offset() * inputs[2].dtype().size();
    let (kname, cols, tg_threads) = if use_moe_q40_il(fmt, p, k, rows) {
        moe_q40_qmv_schedule(n, k, dt)
    } else if use_moe_q4k_il(fmt, p, k, rows, qs_off_bytes) {
        moe_q4k_qmv_schedule(n, dt)
    } else {
        (format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name()), 8usize, 128usize)
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[4].buffer(), b_off);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tg_threads));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::array::Prim;
    use crate::{Array, Device, Error};
    use reference::gguf::GgufFormat;

    #[test]
    fn is_moe_q40_decode_matches_use_moe_q40_il_and_qmv_refusal_strings() {
        let w = Array::from_slice(&[0.0f32; 8], &[8, 1, 1], Device::Cpu).unwrap();
        let check = |x: &Array, want: bool| {
            let (t, kk, k, st) = (x.shape()[0], x.shape()[1], x.shape()[2], x.strides());
            let p = kernels::GatherParams {
                x_ts: st[0] as i64, x_js: st[1] as i64, x_cs: st[2] as i64, x_off: x.offset() as i64,
                t: t as u32, kk: kk as u32, k: k as u32, e: 8, ..Default::default()
            };
            let il = !super::super::use_fast_bucketed_moe(t * kk, 8)
                && k > 0 && super::use_moe_q40_il(GgufFormat::Q4_0, &p, k, t * kk);
            assert_eq!(super::is_moe_q40_decode(x, &w), want);
            assert_eq!(il, want);
        };
        check(&Array::from_slice(&[0.0f32; 512], &[1, 8, 64], Device::Cpu).unwrap(), true);
        check(&Array::from_slice(&[0.0f32; 1024], &[4, 4, 64], Device::Cpu).unwrap(), true);
        check(&Array::from_slice(&[0.0f32; 2048], &[4, 8, 64], Device::Cpu).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 130], &[1, 2, 65], Device::Cpu).unwrap().try_slice(2, 1, 65).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 192], &[1, 4, 48], Device::Cpu).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 512], &[1, 64, 8], Device::Cpu).unwrap().try_transpose(&[0, 2, 1]).unwrap(), false);
        assert!(!super::is_moe_q40_decode(&Array::from_slice(&[0.0f32; 64], &[1, 64], Device::Cpu).unwrap(), &w));
        let xg = Array::from_slice(&[0.0f32; 64], &[1, 1, 64], Device::Gpu).unwrap();
        let ig = Array::from_indices(&[0u32], &[1, 1], Device::Gpu).unwrap();
        let qg = Array::from_indices(&[0u32; 16], &[1, 1, 16], Device::Gpu).unwrap();
        let bg = Array::from_slice(&[0.0f32], &[1, 1], Device::Gpu).unwrap();
        let oai = Array::op(
            Prim::FastGatherGgufSwiGluOai { fmt: GgufFormat::TQ2_0, alpha_bits: 1.0f32.to_bits(), limit_bits: 7.0f32.to_bits() },
            crate::Dtype::F32, vec![1, 1, 1], Device::Gpu,
            vec![xg.clone(), ig.clone(), qg.clone(), qg.clone(), qg.clone(), qg.clone(), bg.clone(), bg.clone()],
        ).unwrap();
        assert!(matches!(oai.to_vec(), Err(Error::Unsupported(m)) if m == "FastGatherGgufSwiGluOai requires T1 GGUF QMV support"));
        let mb = Array::op(Prim::FastGatherGgufMatmulBias(GgufFormat::TQ2_0), crate::Dtype::F32, vec![1, 1, 1], Device::Gpu, vec![xg, ig, qg.clone(), qg, bg]).unwrap();
        assert!(matches!(mb.to_vec(), Err(Error::Unsupported(m)) if m == "FastGatherGgufMatmulBias requires T1 GGUF QMV support"));
    }

    #[test]
    fn is_moe_q4k_decode_matches_use_moe_q4k_il_across_all_guards() {
        let w = Array::from_indices(&[0u32; 8 * 36], &[8, 1, 36], Device::Cpu).unwrap();
        let check = |x: &Array, qs_off_bytes: usize, aux: u32, want: bool| {
            let (t, kk, k, st) = (x.shape()[0], x.shape()[1], x.shape()[2], x.strides());
            let p = kernels::GatherParams {
                x_ts: st[0] as i64, x_js: st[1] as i64, x_cs: st[2] as i64, x_off: x.offset() as i64,
                t: t as u32, kk: kk as u32, k: k as u32, e: 8, aux, ..Default::default()
            };
            let il = super::use_moe_q4k_il(GgufFormat::Q4K, &p, k, t * kk, qs_off_bytes);
            assert_eq!(il, want);
            if qs_off_bytes == 0 && aux <= 1 {
                assert_eq!(super::is_moe_q4k_decode(x, &w, None), want);
                assert_eq!(super::is_moe_q4k_decode(x, &w, Some(&w)), want);
            }
        };
        check(&Array::from_slice(&vec![0.0f32; 8 * 256], &[1, 8, 256], Device::Cpu).unwrap(), 0, 0, true);
        check(&Array::from_slice(&vec![0.0f32; 16 * 512], &[4, 4, 512], Device::Cpu).unwrap(), 16, 1, true);
        check(&Array::from_slice(&vec![0.0f32; 32 * 256], &[4, 8, 256], Device::Cpu).unwrap(), 0, 0, false); // rows == 32
        check(&Array::from_slice(&vec![0.0f32; 4 * 128], &[1, 4, 128], Device::Cpu).unwrap(), 0, 0, false); // k % 256 != 0
        check(&Array::from_slice(&vec![0.0f32; 2 * 257], &[1, 2, 257], Device::Cpu).unwrap().try_slice(2, 1, 257).unwrap(), 0, 0, false); // x_off % 4 != 0
        check(&Array::from_slice(&vec![0.0f32; 2 * 257], &[1, 2, 257], Device::Cpu).unwrap().try_slice(2, 0, 256).unwrap(), 0, 0, false); // x_off == 0, x_js % 4 != 0
        check(&Array::from_slice(&vec![0.0f32; 2 * 257], &[2, 1, 257], Device::Cpu).unwrap().try_slice(2, 0, 256).unwrap(), 0, 0, false); // x_off == 0, x_ts % 4 != 0
        check(&Array::from_slice(&vec![0.0f32; 256 * 8], &[1, 256, 8], Device::Cpu).unwrap().try_transpose(&[0, 2, 1]).unwrap(), 0, 0, false); // x_cs != 1
        check(&Array::from_slice(&vec![0.0f32; 8 * 256], &[1, 8, 256], Device::Cpu).unwrap(), 0, 2, false); // aux == 2 (OAI)
        check(&Array::from_slice(&vec![0.0f32; 8 * 256], &[1, 8, 256], Device::Cpu).unwrap(), 4, 0, false); // qs_off_bytes % 16 != 0 (4B only)
        check(&Array::from_slice(&vec![0.0f32; 8 * 256], &[1, 8, 256], Device::Cpu).unwrap(), 8, 0, false); // qs_off_bytes % 16 != 0 (8B only)
        let x_ok = Array::from_slice(&vec![0.0f32; 8 * 256], &[1, 8, 256], Device::Cpu).unwrap();
        let w_4b = w.try_slice(2, 1, 36).unwrap(); // offset 1 u32 = 4 bytes (% 16 != 0)
        assert!(!super::is_moe_q4k_decode(&x_ok, &w_4b, None));
        assert!(!super::is_moe_q4k_decode(&x_ok, &w, Some(&w_4b)));
        let p0 = kernels::GatherParams { x_cs: 1, t: 1, kk: 4, k: 256, e: 8, ..Default::default() };
        assert!(!super::use_moe_q4k_il(GgufFormat::Q8_0, &p0, 256, 4, 0));
        assert!(!super::is_moe_q4k_decode(&Array::from_slice(&[0.0f32; 256], &[1, 256], Device::Cpu).unwrap(), &w, None));
    }

    #[test]
    fn moe_q40_qmv_schedule_selects_nr4_sg2_for_short_k_and_nr2_sg4_for_deep_k() {
        for (dt, tag) in [(crate::Dtype::F32, "f32"), (crate::Dtype::F16, "f16"), (crate::Dtype::BF16, "bf16")] {
            assert_eq!(
                super::moe_q40_qmv_schedule(2047, 704, dt),
                (format!("t1_moe_gguf_q40_qmv_nr2_sg2_{tag}"), 4, 64)
            );
            assert_eq!(
                super::moe_q40_qmv_schedule(2048, 1024, dt),
                (format!("t1_moe_gguf_q40_qmv_nr4_sg2_{tag}"), 8, 64)
            );
            assert_eq!(
                super::moe_q40_qmv_schedule(2816, 704, dt),
                (format!("t1_moe_gguf_q40_qmv_nr4_sg2_{tag}"), 8, 64)
            );
            assert_eq!(
                super::moe_q40_qmv_schedule(2048, 1056, dt),
                (format!("t1_moe_gguf_q40_qmv_nr2_sg4_{tag}"), 8, 128)
            );
            assert_eq!(
                super::moe_q40_qmv_schedule(2816, 2816, dt),
                (format!("t1_moe_gguf_q40_qmv_nr2_sg4_{tag}"), 8, 128)
            );
        }
        assert_eq!(super::super::moe_bucket_kernel(0), "moe_bucket_sram");
        assert_eq!(super::super::moe_bucket_kernel(512), "moe_bucket_sram");
        assert_eq!(super::super::moe_bucket_kernel(513), "moe_bucket");
    }

    #[test]
    fn moe_q4k_qmv_schedule_selects_nr4_sg2_at_n_ge_2048() {
        for (dt, tag) in [(crate::Dtype::F32, "f32"), (crate::Dtype::F16, "f16"), (crate::Dtype::BF16, "bf16")] {
            assert_eq!(
                super::moe_q4k_qmv_schedule(2047, dt),
                (format!("t1_moe_gguf_q4k_qmv_nr2_sg2_{tag}"), 4, 64)
            );
            assert_eq!(
                super::moe_q4k_qmv_schedule(2048, dt),
                (format!("t1_moe_gguf_q4k_qmv_nr4_sg2_{tag}"), 8, 64)
            );
            assert_eq!(
                super::moe_q4k_qmv_schedule(4096, dt),
                (format!("t1_moe_gguf_q4k_qmv_nr4_sg2_{tag}"), 8, 64)
            );
        }
    }
}
