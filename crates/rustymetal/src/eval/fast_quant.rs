//! Tier T1 fused GGUF `simdgroup_matrix` GEMM dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::Result;
use kernels::MatmulParams;
use kernels::metal::MTLSize;
use reference::gguf::GgufFormat;
use std::sync::Arc;

/// Minimum collapsed row count (`M`) for fused T1 `simdgroup_matrix` GGUF GEMM.
/// Below `8` rows (single-token decode and small MTP drafts), the streaming `gguf_qmatvec`
/// kernels are memory-bandwidth bound and faster.
#[cfg(test)] pub(crate) const T1_GGUF_MIN_M: u32 = super::params::T1_GEMM_MIN_M;

/// Formats backed by fused `t1_gguf_mm{32,64}_<fmt>_<dt>` shaders in `gguf_mm_t1.metal`.
pub(crate) const fn supports_t1_fused_gguf(fmt: GgufFormat) -> bool {
    use GgufFormat as F;
    matches!(
        fmt,
        F::Q8_0 | F::Q4K | F::Q6K | F::Q4_0 | F::Q4_1 | F::Q5_0 | F::Q5_1 | F::Q2K | F::Q3K | F::Q5K
            | F::IQ4NL | F::IQ4XS | F::IQ2XXS | F::IQ2XS | F::IQ2S | F::IQ3XXS | F::IQ3S
            | F::MXFP4 | F::NVFP4 | F::Q1_0 | F::Q2_0 | F::PTQ1_0
    )
}

struct T1GgufParams {
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_bs: i64,
    a_rs: i64,
    a_cs: i64,
    a_off: i64,
}

impl T1GgufParams {
    fn to_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.m.to_ne_bytes());
        out[4..8].copy_from_slice(&self.n.to_ne_bytes());
        out[8..12].copy_from_slice(&self.k.to_ne_bytes());
        out[12..16].copy_from_slice(&self.batch.to_ne_bytes());
        out[16..24].copy_from_slice(&self.a_bs.to_ne_bytes());
        out[24..32].copy_from_slice(&self.a_rs.to_ne_bytes());
        out[32..40].copy_from_slice(&self.a_cs.to_ne_bytes());
        out[40..48].copy_from_slice(&self.a_off.to_ne_bytes());
        out
    }
}

/// A format's single-token decode kernels over interleaved rows (`t1_gguf_<tag>_{qmv,act}`): the kernel-name
/// tag and the schedule (rows per simdgroup, simdgroups per threadgroup) for an `n x k` weight (`act`: the fused
/// gate/up kernel). The schedule lives with the tag so a format cannot name kernels it has no pipelines for.
struct IlKernel {
    tag: &'static str,
    /// K must be a multiple of this (the super-block / block the kernel's lanes walk)
    k_unit: usize,
    schedule: fn(n: usize, k: usize, act: bool) -> (usize, usize),
}

fn il_kernel(fmt: GgufFormat) -> Option<IlKernel> {
    match fmt {
        GgufFormat::Q4K => Some(IlKernel { tag: "q4k", k_unit: 256, schedule: q4k_schedule }),
        GgufFormat::Q5K => Some(IlKernel { tag: "q5k", k_unit: 256, schedule: q5k_schedule }),
        GgufFormat::Q6K => Some(IlKernel { tag: "q6k", k_unit: 256, schedule: q6k_schedule }),
        GgufFormat::Q4_0 => Some(IlKernel { tag: "q40", k_unit: 32, schedule: q40_schedule }),
        GgufFormat::Q8_0 => Some(IlKernel { tag: "q80", k_unit: 32, schedule: q80_schedule }),
        GgufFormat::NVFP4 => Some(IlKernel { tag: "nvfp4", k_unit: 64, schedule: nvfp4_schedule }),
        _ => None,
    }
}

/// Whether the activation rows of a single-token interleaved-format matvec are contiguous and 16-byte
/// aligned element-wise (the `t1_gguf_q4k_*` / `_q5k_*` / `_q6k_*` kernels read them as `vec<T, 4>`).
fn il_x_ok(gp: &T1GgufParams) -> bool {
    gp.a_cs == 1 && gp.a_off % 4 == 0 && (gp.batch <= 1 || gp.a_bs % 4 == 0)
}

/// Rows per simdgroup and simdgroups per threadgroup of the `t1_gguf_q4k_{qmv,act}` kernels for an
/// `n x k` weight (`act`: the fused gate/up kernel). Measured on an M3 Ultra (80 GPU cores, paired
/// cold-ring A/B in `v050-perf-q4k-and-moe-q56k` over Qwen3-8B and Muse Glimmer 1.5 decode shapes):
/// - `act`: `(4, 2)` reuses `x[8]` across 8 gate+up rows with 0 spills (+36.2% over `(2, 2)` on
///   Qwen3-8B `[24576, 4096]`, 583 vs 428 GB/s med).
/// - `n < 4096`: `(2, 2)` keeps enough threadgroups for narrow outputs.
/// - `k >= 16384`: `(6, 1)` for deep-K projections (e.g. Muse `down 6656x19968`).
/// - `4096 <= n < 6144`: `(4, 2)` avoids `(6, 2)`'s 342-TG wave-quantization cliff on 80 cores
///   (+20.1% on Qwen3-8B `down [4096, 12288]`, +11.9% on `o [4096, 4096]`).
/// - `n >= 6144`: `(6, 2)` maximizes `x[8]` reuse (`qkv 6144x4096`, `lm_head 151936x4096` at 717 GB/s).
fn q4k_schedule(n: usize, k: usize, act: bool) -> (usize, usize) {
    if act {
        (4, 2)
    } else if n < 4096 {
        (2, 2)
    } else if k >= 16384 {
        (6, 1)
    } else if n < 6144 {
        (4, 2)
    } else {
        (6, 2)
    }
}

/// Schedule of the `t1_gguf_q5k_{qmv,act}` kernels: 2 x 2 measured best on the Muse and Qwen3 shapes
/// (4 rows per simdgroup: -10%).
fn q5k_schedule(_n: usize, _k: usize, _act: bool) -> (usize, usize) {
    (2, 2)
}

/// Schedule of the `t1_gguf_q6k_{qmv,act}` kernels (measured like [`q4k_schedule`]). On the Muse 1.5 and
/// Qwen3-8B shapes 3 or 4 rows per simdgroup lose 8 to 25% (the 8-lane super-block groups already hold many
/// live registers); 2 x 2 is best for the plain matvec and 2 x 4 for the fused gate/up.
fn q6k_schedule(_n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act { (2, 4) } else { (2, 2) }
}

/// Schedule of the `t1_gguf_q40_{qmv,act}` kernels (lane per 32-element block; see docs/QUANT_LAYOUT.md for the sweep).
/// Measured on M3 Ultra (`v050-perf-moe-pp512-and-q40-nr4`, cold-ring interleaved A/B on Gemma 4
/// `lm_head` `[262144, 2816]`): `(3, 4)` (12 cols/TG, 21,846 TGs vs 65,536 for `(2, 2)`) reaches
/// 764 GB/s F32 (543.7 us vs 593.6 us, -8.4%) and 770 GB/s BF16 (539.4 us vs 547.1 us), beating
/// `(2, 4)`, `(4, 2)`, and `(4, 4)` with 0-ULP bit-for-bit parity and 0 register spills.
fn q40_schedule(n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act {
        (2, 4)
    } else if n >= 65536 {
        (3, 4)
    } else {
        (2, 2)
    }
}

/// Schedule of `t1_gguf_q80_{qmv,qmv_add,act}` (`gguf_q80_t1.metal`, 32-weight blocks, 0 spills):
/// `act -> (2, 4)`, `n >= 65536 -> (3, 4)`, `n >= 4096 -> (4, 2)`, else `(2, 2)`.
fn q80_schedule(n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act { (2, 4) } else if n >= 65536 { (3, 4) } else if n >= 4096 { (4, 2) } else { (2, 2) }
}

/// Schedule of `t1_gguf_nvfp4_{qmv,qmv_add,act}` (`gguf_nvfp4_t1.metal`, 64-weight blocks / 32-weight
/// half-blocks over compact `U32 [N, 1 + K/64]` `META`, 0 spills):
/// `act -> (2, 4)`, `n >= 65536 -> (3, 4)`, `n >= 4096 -> (4, 2)`, else `(2, 2)`.
fn nvfp4_schedule(n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act { (2, 4) } else if n >= 65536 { (3, 4) } else if n >= 4096 { (4, 2) } else { (2, 2) }
}

/// Try to encode `Prim::FastGgufMatmul(fmt)` with a T1 QMV (`p.m < T1_GGUF_MIN_M`) or fused
/// `simdgroup_matrix` GEMM (`p.m >= T1_GGUF_MIN_M`, requiring `simdgroup_f16_f32`) kernel.
/// Returns `Ok(dispatches)` (`> 0`) if encoded, or `Ok(0)` to fall back to the T2 path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    p: &MatmulParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (use_gemm, mm64_min_m) = super::params::gguf_gemm_thresholds(p.m);
    if !supports_t1_fused_gguf(fmt) || p.m == 0 || p.k == 0 || (use_gemm && !ctx.caps.simdgroup_f16_f32) {
        return Ok(0);
    }
    let gp = T1GgufParams {
        m: p.m,
        n: p.n,
        k: p.k,
        batch: p.batch,
        a_bs: p.a_bs,
        a_rs: p.a_rs,
        a_cs: p.a_cs,
        a_off: p.a_off,
    };
    if !use_gemm {
        if !p.k.is_multiple_of(32) {
            return Ok(0);
        }
        if let Some(il) = il_kernel(fmt).filter(|il| p.m == 1 && p.k.is_multiple_of(il.k_unit as u32) && il_x_ok(&gp)) {
            let (nr, nsg) = (il.schedule)(p.n as usize, p.k as usize, false);
            let kname = format!("t1_gguf_{}_qmv_nr{nr}_sg{nsg}_{}", il.tag, node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &gp.to_bytes());
            enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(nr * nsg), 1, p.batch as usize), MTLSize::x(32 * nsg));
            return Ok(1);
        }
        let mtag = if p.m == 1 {
            "m1"
        } else if p.m <= 4 {
            "m4"
        } else {
            "m7"
        };
        let kname = format!("t1_gguf_qmv_{mtag}_{}_{}", fmt.name(), node.dtype().name());
        let pso = ctx.pipeline(&kname)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        let grid = MTLSize::new((p.n as usize).div_ceil(8), 1, p.batch as usize);
        enc.dispatch_threadgroups(grid, MTLSize::x(128));
        return Ok(1);
    }
    // Narrow-N / large-K GEMMs with fewer than 64 64x64 tiles (< 16,384 threads; e.g. Qwen4's
    // hyper-connection `[512, 8192] @ [260, 8192]^T` = 40 tiles) take the split-K path too, with up to
    // 16 splits (an `N = 1` gate; `N = 260` gets 4): the split count aims at 1024 threadgroups of 16 x 32
    // tiles. That kernel re-reads the weights once per 16 rows, which `bench_gguf_mm 64|128|256 mid`
    // measured as harmless or better up to N = 1920 (Q8_0, K = 4096 / 8192: M = 64 1.4x to 6x faster than
    // the 64x64 GEMM, M = 128 1.35x to 4x, M = 256 equal).
    let few_tiles = p.m > 32 && p.m <= 1024 && p.k >= 4096 && (p.n as usize).div_ceil(MatmulParams::T1_MM64_BN) * (p.m as usize).div_ceil(MatmulParams::TILE_M) * (p.batch as usize) < 64;
    if (p.m <= 32 || few_tiles) && p.k >= 1024 && p.k.is_multiple_of(256) {
        let m_tiles = (p.m as usize).div_ceil(16);
        let base_tgs = (p.n as usize).div_ceil(32) * m_tiles * (p.batch as usize);
        let n_sb = (p.k as usize) / 256;
        let out_elems = (p.batch as usize) * (p.m as usize) * (p.n as usize);
        if (few_tiles || base_tgs < 128) && out_elems > 0 && out_elems <= u32::MAX as usize {
            let want = (if few_tiles { 1024usize } else { 256 }).div_ceil(base_tgs.max(1));
            let mut split_shift = 0u32;
            while (1usize << (split_shift + 1)) <= want
                && (1usize << (split_shift + 1)) <= 16
                && (1usize << (split_shift + 1)) <= n_sb
                && (1usize << (split_shift + 1))
                    .saturating_mul(out_elems)
                    .saturating_mul(4)
                    <= 4 * 1024 * 1024
            {
                split_shift += 1;
            }
            if split_shift >= 1 {
                let splits = 1usize << split_shift;
                let partials = Arc::new(Storage::alloc(splits * out_elems * 4)?);
                let kname = format!("t1_gguf_mm16_sk_{}_{}", fmt.name(), node.dtype().name());
                let pso = ctx.pipeline(&kname)?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 1..3 {
                    enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(3, partials.buffer(), 0);
                enc.set_bytes(4, &gp.to_bytes());
                enc.set_value(5, split_shift);
                let grid = MTLSize::new(
                    (p.n as usize).div_ceil(32),
                    m_tiles,
                    (p.batch as usize) * splits,
                );
                enc.dispatch_threadgroups(grid, MTLSize::x(128));

                let rname = format!("t1_gguf_sk_reduce_{}", node.dtype().name());
                let rpso = ctx.pipeline(&rname)?;
                enc.set_pipeline(&rpso);
                enc.set_buffer(0, partials.buffer(), 0);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_value(2, out_elems as u32);
                enc.set_value(3, splits as u32);
                enc.dispatch_threads(MTLSize::x(out_elems), MTLSize::x(256));
                scratch.push(partials);
                return Ok(2);
            }
        }
    }
    let (bm, bn, tg_threads, variant) = if p.m <= 16 {
        (16usize, 32usize, 128usize, "mm16")
    } else if p.m < mm64_min_m {
        (32usize, 64usize, 128usize, "mm32")
    } else {
        (MatmulParams::TILE_M, MatmulParams::T1_MM64_BN, MatmulParams::T1_GGUF_MM64_THREADS, "mm64")
    };
    let kname = format!("t1_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gp.to_bytes());
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(bn),
        (p.m as usize).div_ceil(bm),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
    Ok(1)
}

/// Deterministic schedule selector for `Prim::FastGgufAct` (`eval/fast_quant.rs`):
/// - `rows == 0` -> `None`
/// - `1..=4` -> `Qmv` (no `simdgroup_f16_f32` required; `grid.z = rows <= 4`)
/// - `5..=31` with `simdgroup_f16_f32` -> `Mm16` (`BM=16, BN=16`, avoids 50-73% `BM=64` padding)
/// - `>= 32` with `simdgroup_f16_f32` -> `Mm64` (`BM=64, BN=32`, `BK=32, NSG=4`, `10,240 B` SRAM)
/// - `> 4` without `simdgroup_f16_f32` -> `None` (prevents Metal `grid.z <= 65535` overflow in `qmv_act`)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FastGgufActSchedule {
    Qmv,
    Mm16,
    Mm64,
}

#[inline]
pub(crate) fn fast_gguf_act_schedule(rows: usize, has_simdgroup_f16: bool) -> Option<FastGgufActSchedule> {
    if rows == 0 {
        None
    } else if rows <= super::params::T1_GGUF_ACT_QMV_MAX_ROWS {
        Some(FastGgufActSchedule::Qmv)
    } else if !has_simdgroup_f16 {
        None
    } else if rows < super::params::t1_gguf_act_mm64_min_rows() {
        Some(FastGgufActSchedule::Mm16)
    } else {
        Some(FastGgufActSchedule::Mm64)
    }
}

/// Whether `Prim::FastGgufAct` is supported for `rows` on the current GPU context (`rows in 1..=4`
/// always; `rows > 4` gated on `simdgroup_f16_f32` and `u32` range).
pub(crate) fn fast_gguf_act_rows_supported(rows: usize) -> Result<bool> {
    if rows == 0 || u32::try_from(rows).is_err() {
        return Ok(false);
    }
    if rows <= super::params::T1_GGUF_ACT_QMV_MAX_ROWS {
        return Ok(true);
    }
    Ok(crate::context()?.caps.simdgroup_f16_f32)
}

/// Encode `Prim::FastGgufAct { fmt, is_geglu }` (`[rows, K] @ [2*N, K]^T` + SwiGLU|GeGLU,
/// contiguous row-major `x`) via `t1_gguf_qmv_act` (`1..=4`), `t1_gguf_mm16_act` (`5..=31`),
/// or `t1_gguf_mm64_act` (`>= 32`), gating `rows > 4` on `simdgroup_f16_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_act_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    is_geglu: bool,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let x = &inputs[0];
    let n = node.shape()[node.ndim() - 1];
    let k = x.shape()[x.ndim() - 1];
    let batch: usize = x.shape()[..x.ndim() - 1].iter().product();
    match fast_gguf_act_schedule(batch, ctx.caps.simdgroup_f16_f32) {
        Some(sched @ (FastGgufActSchedule::Mm16 | FastGgufActSchedule::Mm64)) => {
            let (variant, bm, bn, tg_threads) = if sched == FastGgufActSchedule::Mm64 {
                ("mm64_act", MatmulParams::TILE_M, MatmulParams::T1_GGUF_MM64_ACT_BN, MatmulParams::T1_GGUF_MM64_THREADS)
            } else {
                ("mm16_act", 16usize, 16usize, 128usize)
            };
            let gp = T1GgufParams {
                m: batch as u32,
                n: n as u32,
                k: k as u32,
                batch: u32::from(is_geglu),
                a_bs: 0,
                a_rs: k as i64,
                a_cs: 1,
                a_off: x.offset() as i64,
            };
            let kname = format!("t1_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
            let pso = ctx.pipeline(&kname)?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &gp.to_bytes());
            let grid = MTLSize::new(n.div_ceil(bn), batch.div_ceil(bm), 1);
            enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
            return Ok(1);
        }
        Some(FastGgufActSchedule::Qmv) => {}
        None => {
            return Err(kernels::metal::Error::Unsupported(
                "FastGgufAct with rows > 4 requires simdgroup_f16_f32".into(),
            ));
        }
    }
    // `try_fast_gguf_act` guarantees `x` is row-major (`try_contiguous()`), so rows are spaced
    // by `k` elements regardless of size-1 dimension strides (e.g., transposed `[2, 1, K]`).
    let a_bs = k as i64;
    let a_cs = 1i64;
    let gp = T1GgufParams {
        m: u32::from(is_geglu),
        n: n as u32,
        k: k as u32,
        batch: batch as u32,
        a_bs,
        a_rs: 0,
        a_cs,
        a_off: x.offset() as i64,
    };
    if let Some(il) = il_kernel(fmt).filter(|il| k.is_multiple_of(il.k_unit) && il_x_ok(&gp)) {
        let (nr, nsg) = (il.schedule)(n, k, true);
        let kname = format!("t1_gguf_{}_act_nr{nr}_sg{nsg}_{}", il.tag, node.dtype().name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(nr * nsg), 1, batch), MTLSize::x(32 * nsg));
        return Ok(1);
    }
    let kname = format!("t1_gguf_qmv_act_{}_{}", fmt.name(), node.dtype().name());
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gp.to_bytes());
    let grid = MTLSize::new(n.div_ceil(8), 1, batch);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastGgufMatmulAdd(fmt)` (`rows == 1`, `K % 32 == 0`, immutable `RES [[buffer(5)]]`)
/// using the exact same `il_kernel` vs `t1_gguf_qmv_m1` selection as `try_encode_gpu` for strict
/// `0-ULP` fused == unfused Fast parity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_matmul_add_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let x = &inputs[0];
    let res = &inputs[3];
    let nd = x.ndim();
    let k = x.shape()[nd - 1];
    let n = node.shape()[node.ndim() - 1];
    if n == 0 || k == 0 {
        return Ok(0);
    }
    let gp = T1GgufParams {
        m: 1,
        n: n as u32,
        k: k as u32,
        batch: 1,
        a_bs: 0,
        a_rs: 0,
        a_cs: x.strides()[nd - 1] as i64,
        a_off: x.offset() as i64,
    };
    if let Some(il) = il_kernel(fmt).filter(|il| k.is_multiple_of(il.k_unit) && il_x_ok(&gp)) {
        let (nr, nsg) = (il.schedule)(n, k, false);
        let kname = format!("t1_gguf_{}_qmv_add_nr{nr}_sg{nsg}_{}", il.tag, node.dtype().name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        enc.set_buffer(5, ins[3].buffer(), res.offset() * res.dtype().size());
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(nr * nsg), 1, 1), MTLSize::x(32 * nsg));
        return Ok(1);
    }
    let kname = format!("t1_gguf_qmv_m1_add_{}_{}", fmt.name(), node.dtype().name());
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gp.to_bytes());
    enc.set_buffer(5, ins[3].buffer(), res.offset() * res.dtype().size());
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), 1, 1), MTLSize::x(128));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::array::Prim;
    use crate::{Array, Device, Dtype, GgufWeight};
    use kernels::MatmulParams;
    use reference::gguf::GgufFormat;

    #[test]
    fn q40_schedule_locks_static_rules() {
        assert_eq!(super::q40_schedule(2112, 2816, true), (2, 4));
        assert_eq!(super::q40_schedule(65536, 2816, true), (2, 4));
        assert_eq!(super::q40_schedule(2816, 2816, false), (2, 2));
        assert_eq!(super::q40_schedule(65535, 2816, false), (2, 2));
        assert_eq!(super::q40_schedule(65536, 2816, false), (3, 4));
        assert_eq!(super::q40_schedule(151936, 4096, false), (3, 4));
        assert_eq!(super::q40_schedule(202048, 6656, false), (3, 4));
        assert_eq!(super::q40_schedule(262144, 2816, false), (3, 4));
        for sched in [super::q80_schedule, super::nvfp4_schedule] {
            assert_eq!(sched(12288, 4096, true), (2, 4));
            assert_eq!(sched(2048, 4096, false), (2, 2));
            assert_eq!(sched(4095, 4096, false), (2, 2));
            assert_eq!(sched(4096, 4096, false), (4, 2));
            assert_eq!(sched(65535, 4096, false), (4, 2));
            assert_eq!(sched(65536, 4096, false), (3, 4));
            assert_eq!(sched(151936, 4096, false), (3, 4));
        }
    }

    #[test]
    fn q4k_schedule_locks_static_rules() {
        assert_eq!(super::q4k_schedule(12288, 4096, true), (4, 2));
        assert_eq!(super::q4k_schedule(1536, 2048, true), (4, 2));
        assert_eq!(super::q4k_schedule(2048, 4096, false), (2, 2));
        assert_eq!(super::q4k_schedule(4095, 4096, false), (2, 2));
        assert_eq!(super::q4k_schedule(4096, 4096, false), (4, 2));
        assert_eq!(super::q4k_schedule(4096, 12288, false), (4, 2));
        assert_eq!(super::q4k_schedule(6143, 4096, false), (4, 2));
        assert_eq!(super::q4k_schedule(6144, 4096, false), (6, 2));
        assert_eq!(super::q4k_schedule(151936, 4096, false), (6, 2));
        assert_eq!(super::q4k_schedule(4096, 16384, false), (6, 1));
        assert_eq!(super::q4k_schedule(6656, 19968, false), (6, 1));
    }

    #[test]
    fn fast_gguf_matmul_add_refuses_cpu_invalid_builder_and_autodiff_with_verbatim_strings() {
        let (n, k) = (8usize, 32usize);
        let raw = vec![0u8; n * GgufFormat::Q4_0.block_bytes()];
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Cpu).unwrap();

        // Direct Prim on CPU refuses with verbatim string.
        let x_cpu = Array::from_slice(&vec![1.0f32; k], &[1, k], Device::Cpu).unwrap();
        let r_cpu = Array::from_slice(&vec![0.5f32; n], &[1, n], Device::Cpu).unwrap();
        let (qs_c, mt_c) = wc.planes();
        let cpu_node = Array::op(
            Prim::FastGgufMatmulAdd(GgufFormat::Q4_0),
            Dtype::F32,
            vec![1, n],
            Device::Cpu,
            vec![x_cpu.clone(), qs_c.clone(), mt_c.clone(), r_cpu.clone()],
        )
        .unwrap();
        match cpu_node.to_vec() {
            Err(crate::Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastGgufMatmulAdd is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        // Direct builder refuses invalid shape, dtype, device, and format with verbatim string.
        const WANT: &str = "fast_gguf_matmul_add: shape/dtype/device unsupported";
        let x_gpu = Array::from_slice(&vec![1.0f32; k], &[1, k], Device::Gpu).unwrap();
        let r_gpu = Array::from_slice(&vec![0.5f32; n], &[1, n], Device::Gpu).unwrap();
        let x_m2 = Array::from_slice(&vec![1.0f32; 2 * k], &[2, k], Device::Gpu).unwrap();
        let r_m2 = Array::from_slice(&vec![0.5f32; 2 * n], &[2, n], Device::Gpu).unwrap();
        let r_bad_shape = Array::from_slice(&vec![0.5f32; n + 1], &[1, n + 1], Device::Gpu).unwrap();
        let r_f16 = r_gpu.try_astype(Dtype::F16).unwrap();
        let x_u32 = Array::from_indices(&vec![1u32; k], &[1, k], Device::Gpu).unwrap();
        let raw_tq = vec![0u8; n * GgufFormat::TQ2_0.block_bytes()];
        let w_tq = GgufWeight::from_blocks(&raw_tq, GgufFormat::TQ2_0, &[n, 256], Device::Gpu).unwrap();
        let x_256 = Array::from_slice(&vec![1.0f32; 256], &[1, 256], Device::Gpu).unwrap();
        for err in [
            x_cpu.try_fast_gguf_matmul_add(&wc, &r_cpu).unwrap_err(),
            x_gpu.try_fast_gguf_matmul_add(&wg, &r_cpu).unwrap_err(),
            x_m2.try_fast_gguf_matmul_add(&wg, &r_m2).unwrap_err(),
            x_gpu.try_fast_gguf_matmul_add(&wg, &r_bad_shape).unwrap_err(),
            x_gpu.try_fast_gguf_matmul_add(&wg, &r_f16).unwrap_err(),
            x_u32.try_fast_gguf_matmul_add(&wg, &r_gpu).unwrap_err(),
            x_256.try_fast_gguf_matmul_add(&w_tq, &r_gpu).unwrap_err(),
        ] {
            match err {
                crate::Error::InvalidArgument(msg) => assert_eq!(msg, WANT),
                other => panic!("expected verbatim InvalidArgument({WANT:?}), got {other:?}"),
            }
        }

        // Autodiff refuses with verbatim T2 string.
        let err_ad = crate::grad::value_and_grad(
            |p| p[0].try_fast_gguf_matmul_add(&wg, &r_gpu)?.try_sum_axes(&[0, 1], false),
            std::slice::from_ref(&x_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_ad, crate::Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected autodiff error: {err_ad:?}"
        );
    }

    #[test]
    fn bucket_spec_qmv_prims_and_sparse_gguf_are_independent_of_simdgroup_cap() {
        let mk_inputs = |rows: usize, e: usize, n: usize, k: usize| {
            let x = Array::from_slice(&vec![0.0f32; rows * k], &[rows, 1, k], Device::Cpu).unwrap();
            let idx = Array::from_indices(&vec![0u32; rows], &[rows, 1], Device::Cpu).unwrap();
            let w = Array::from_slice(&vec![0.0f32; e * n], &[e, n, 1], Device::Cpu).unwrap();
            let out = Array::from_slice(&vec![0.0f32; rows * n], &[rows, 1, n], Device::Cpu).unwrap();
            (out, vec![x, idx, w])
        };
        let qmv_prims = [
            Prim::FastGatherGgufAct { fmt: GgufFormat::Q4_0, is_geglu: false },
            Prim::FastGatherGgufSwiGluOai {
                fmt: GgufFormat::Q4_0,
                alpha_bits: 1.0f32.to_bits(),
                limit_bits: 7.0f32.to_bits(),
            },
            Prim::FastGatherGgufMatmulBias(GgufFormat::Q4_0),
        ];
        for p in qmv_prims {
            for cap in [false, true] {
                let (out, ins) = mk_inputs(8, 8, 32, 64);
                assert!(crate::moe::bucket_spec(p, &out, &ins, cap).unwrap().is_none());
                let (out_mtp, ins_mtp) = mk_inputs(32, 256, 32, 64);
                assert!(crate::moe::bucket_spec(p, &out_mtp, &ins_mtp, cap).unwrap().is_none());
                let (out_b, ins_b) = mk_inputs(32, 8, 32, 64);
                let spec = crate::moe::bucket_spec(p, &out_b, &ins_b, cap).unwrap().unwrap();
                let want_bm = if matches!(p, Prim::FastGatherGgufAct { .. }) {
                    MatmulParams::T1_MOE_MM16_BM
                } else {
                    MatmulParams::SMALL_TILE_M
                };
                assert_eq!(spec.bm, want_bm);
            }
        }
        // Unsupported format falls back without bucket scratch for QMV-only prims.
        let (out_u, ins_u) = mk_inputs(32, 8, 32, 256);
        for cap in [false, true] {
            assert!(
                crate::moe::bucket_spec(
                    Prim::FastGatherGgufAct { fmt: GgufFormat::TQ2_0, is_geglu: false },
                    &out_u,
                    &ins_u,
                    cap,
                )
                .unwrap()
                .is_none()
            );
        }

        // FastGatherGgufMatmul(Q4_0): unbucketed & sparse MTP -> None; sparse bucketed (rows <= e*4) -> Some
        // regardless of cap; non-sparse at rows == 32 (e = 4) -> Some only with cap; non-sparse rows = 64 -> Some.
        let gg = Prim::FastGatherGgufMatmul(GgufFormat::Q4_0);
        for cap in [false, true] {
            let (out1, ins1) = mk_inputs(8, 8, 32, 64);
            assert!(crate::moe::bucket_spec(gg, &out1, &ins1, cap).unwrap().is_none());
            let (out2, ins2) = mk_inputs(40, 256, 32, 64);
            assert!(crate::moe::bucket_spec(gg, &out2, &ins2, cap).unwrap().is_none());
            let (out3, ins3) = mk_inputs(32, 8, 96, 160);
            let spec = crate::moe::bucket_spec(gg, &out3, &ins3, cap).unwrap().unwrap();
            assert_eq!(spec.bm, MatmulParams::T1_MOE_MM16_BM);
            assert_eq!(spec.gx, [12, 20, 2, 3]); // mm16 (BN=64): [96/8, 160/8, ceil(96/64), ceil(160/64)]
            assert!(crate::moe::use_fast_gguf_bucketed(GgufFormat::Q4_0, 32, 8, 160, cap));
            let (out5, ins5) = mk_inputs(64, 4, 96, 160);
            assert!(crate::moe::bucket_spec(gg, &out5, &ins5, cap).unwrap().is_some());
            // Large bucket (`rows > e * 256` -> `mm64`, `BN = T1_MM64_BN = 64`): `gx[2..4]` holds `div_ceil(64)`.
            let (out_big, ins_big) = mk_inputs(520, 2, 96, 160);
            let spec_big = crate::moe::bucket_spec(gg, &out_big, &ins_big, cap).unwrap().unwrap();
            assert_eq!(spec_big.bm, MatmulParams::TILE_M);
            assert_eq!(spec_big.gx, [12, 20, 2, 3]); // [96/8, 160/8, ceil(96/64), ceil(160/64)]
        }
        let (out_ns32, ins_ns32) = mk_inputs(32, 4, 32, 64);
        assert!(crate::moe::bucket_spec(gg, &out_ns32, &ins_ns32, true).unwrap().is_some());
        assert!(crate::moe::bucket_spec(gg, &out_ns32, &ins_ns32, false).unwrap().is_none());
        assert!(!crate::moe::use_fast_gguf_bucketed(GgufFormat::Q4_0, 32, 4, 64, false));

        // FastGatherMatmul (dense simdgroup_matrix, KEEP): cap-dependent at rows == 32, bucketed at rows > 32.
        assert!(crate::moe::bucket_spec(Prim::FastGatherMatmul, &out_ns32, &ins_ns32, true).unwrap().is_some());
        assert!(crate::moe::bucket_spec(Prim::FastGatherMatmul, &out_ns32, &ins_ns32, false).unwrap().is_none());
        let (out_d64, ins_d64) = mk_inputs(64, 4, 32, 64);
        assert!(crate::moe::bucket_spec(Prim::FastGatherMatmul, &out_d64, &ins_d64, false).unwrap().is_some());
    }

    #[test]
    fn fast_gguf_qmv_and_mm_determinism_tolerances_and_t2_fallback() {
        let _t1 = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::eval::t1_thresholds::reset_active_t1_thresholds();
        let mut rng = reference::rng::Rng::new(0x9a17);
        let (n, k) = (16usize, 64usize);
        let n_blocks = n * (k / 32);
        let mut raw = Vec::with_capacity(n_blocks * GgufFormat::Q4_0.block_bytes());
        for b in 0..n_blocks {
            // f16 scale = 0.125 (0x3000 LE) + 16 nibble bytes
            raw.extend_from_slice(&0x3000u16.to_le_bytes());
            for j in 0..16 {
                let lo = ((b + j * 3) % 15 + 1) as u8;
                let hi = ((b * 5 + j) % 15 + 1) as u8;
                raw.push(lo | (hi << 4));
            }
        }
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Cpu).unwrap();

        for m in [1usize, 4, 7, 16] {
            let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
            for (dt, qmv_tol, mm_tol) in [
                (Dtype::F32, 2e-5f32, 1e-2f32),
                (Dtype::F16, 2e-3f32, 1e-2f32),
                (Dtype::BF16, 1.6e-2f32, 3e-2f32),
            ] {
                let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
                let y1 = xg.try_fast_gguf_matmul(&wg).unwrap();
                let y2 = xg.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "M={m} {dt:?} to_bits determinism");
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = xc.try_gguf_matmul(&wc).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = if (m as u32) < super::T1_GGUF_MIN_M { qmv_tol } else { mm_tol };
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    let lim = tol * b.abs().max(1.0);
                    assert!((a - b).abs() <= lim, "M={m} {dt:?} [{i}]: {a} vs {b} (lim {lim})");
                }
            }
        }

        // Unsupported T1 format (TQ2_0) returns Ok(0) from fast_quant::try_encode_gpu -> 0-ULP T2 fallback.
        let (nt, kt) = (8usize, 256usize);
        let mut raw_tq = Vec::with_capacity(nt * GgufFormat::TQ2_0.block_bytes());
        for b in 0..nt {
            for j in 0..64 {
                raw_tq.push(((b + j) & 0x55) as u8);
            }
            raw_tq.extend_from_slice(&0x3400u16.to_le_bytes()); // f16 0.25
        }
        let w_tqg = GgufWeight::from_blocks(&raw_tq, GgufFormat::TQ2_0, &[nt, kt], Device::Gpu).unwrap();
        let w_tqc = GgufWeight::from_blocks(&raw_tq, GgufFormat::TQ2_0, &[nt, kt], Device::Cpu).unwrap();
        for m in [1usize, 16] {
            let xv: Vec<f32> = (0..m * kt).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let xg = Array::from_slice(&xv, &[m, kt], Device::Gpu).unwrap();
            let xc = Array::from_slice(&xv, &[m, kt], Device::Cpu).unwrap();
            assert_eq!(
                xg.try_fast_gguf_matmul(&w_tqg).unwrap().to_bits().unwrap(),
                xc.try_gguf_matmul(&w_tqc).unwrap().to_bits().unwrap(),
                "TQ2_0 M={m} must fall back 0-ULP to Exact T2"
            );
        }
    }
}
