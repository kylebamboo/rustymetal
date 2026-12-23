//! Tier T1 fast dense GEMM dispatch (`ExecMode::Fast`, hardware `simdgroup_matrix`).

use crate::alloc::Storage;
use crate::array::Array;
use crate::eval::{NodeEncoder, matmul, matmul_params};
use kernels::MatmulParams;
use kernels::metal::{MTLSize, Result};
use std::sync::Arc;

#[repr(C)]
#[derive(Copy, Clone)]
struct T1DenseParams {
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_bs: i64,
    a_rs: i64,
    a_cs: i64,
    a_off: i64,
    b_bs: i64,
    b_rs: i64,
    b_cs: i64,
    b_off: i64,
}

impl T1DenseParams {
    fn from_matmul(p: &MatmulParams) -> Self {
        Self {
            m: p.m,
            n: p.n,
            k: p.k,
            batch: p.batch,
            a_bs: p.a_bs,
            a_rs: p.a_rs,
            a_cs: p.a_cs,
            a_off: p.a_off,
            b_bs: p.b_bs,
            b_rs: p.b_rs,
            b_cs: p.b_cs,
            b_off: p.b_off,
        }
    }

    fn to_bytes(self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.m.to_ne_bytes());
        out[4..8].copy_from_slice(&self.n.to_ne_bytes());
        out[8..12].copy_from_slice(&self.k.to_ne_bytes());
        out[12..16].copy_from_slice(&self.batch.to_ne_bytes());
        out[16..24].copy_from_slice(&self.a_bs.to_ne_bytes());
        out[24..32].copy_from_slice(&self.a_rs.to_ne_bytes());
        out[32..40].copy_from_slice(&self.a_cs.to_ne_bytes());
        out[40..48].copy_from_slice(&self.a_off.to_ne_bytes());
        out[48..56].copy_from_slice(&self.b_bs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.b_rs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.b_cs.to_ne_bytes());
        out[72..80].copy_from_slice(&self.b_off.to_ne_bytes());
        out
    }
}

/// Parameters of the `t1_dense_mv_*` decode matvec kernels (`dense_mv_t1.metal`).
fn mv_bytes(p: &MatmulParams) -> [u8; 64] {
    let mut out = [0u8; 64];
    out[0..4].copy_from_slice(&p.n.to_ne_bytes());
    out[4..8].copy_from_slice(&p.k.to_ne_bytes());
    out[8..12].copy_from_slice(&p.batch.to_ne_bytes());
    for (i, v) in [p.a_bs, p.a_off, p.b_bs, p.b_rs, p.b_cs, p.b_off].into_iter().enumerate() {
        out[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_ne_bytes());
    }
    out
}

/// Decode matvec kernel geometry selected by [`decode_matvec`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DecodeMvKind {
    /// 128-col/TG (`NSG = 8`, 256 threads), N-contiguous B (`t1_dense_mv_nc_*`).
    Nc128,
    /// 64-col/TG (`NSG = 4`, 128 threads), N-contiguous B (`t1_dense_mv_nc64_*`), 0-ULP identical 8-way K split.
    Nc64,
    /// 4-col/TG (`NSG = 4`, 128 threads), K-contiguous B (`t1_dense_mv_kc_*`).
    Kc,
}

/// Minimum 128-col threadgroups (`ceil(N / 128) * batch`) for `t1_dense_mv_nc` (`NSG = 8`, 256 threads).
/// Below this floor, dispatch 64-col/TG `t1_dense_mv_nc64` (`NSG = 4`, 128 threads, 0-ULP identical 8-way
/// K split) to double GPU occupancy on wide chips (M3 Ultra 80 cores, GLM-4.7-Flash MLA `H = 20`:
/// `W_uv` `N = 256` goes 40 -> 80 TGs, `W_uk` `N = 512` goes 80 -> 160 TGs).
pub(crate) const MV_NC_64_MAX_TGS128: usize = 160;

/// Which decode matvec a node runs, if any: `Nc128` / `Nc64` (N-contiguous B, `t1_dense_mv_nc*`) or
/// `Kc` (K-contiguous B with at most [`MV_KC_MAX_N`] columns, `t1_dense_mv_kc_*`); `M == 1`,
/// f16 / bf16 / f32 operands (plus mixed `F32 x F16/BF16 -> F32` for N-contiguous B) and
/// vector-aligned strides. Anything else keeps the exact-chain matvec (or widens mixed weights).
pub(crate) fn decode_matvec(
    p: &MatmulParams,
    a_dt: crate::Dtype,
    b_dt: crate::Dtype,
    out_dt: crate::Dtype,
) -> Option<(DecodeMvKind, &'static str)> {
    let (mixed_w16, tag) = if a_dt == b_dt {
        let dt_ok = matches!(a_dt, crate::Dtype::F16 | crate::Dtype::BF16 | crate::Dtype::F32)
            && (out_dt == a_dt || out_dt == crate::Dtype::F32);
        if !dt_ok {
            return None;
        }
        (false, matmul::dtype_tag(a_dt, out_dt))
    } else if a_dt == crate::Dtype::F32 && out_dt == crate::Dtype::F32 {
        match b_dt {
            crate::Dtype::F16 => (true, "f32_w16"),
            crate::Dtype::BF16 => (true, "f32_wbf16"),
            _ => return None,
        }
    } else {
        return None;
    };
    let aligned4 = |v: i64| v >= 0 && v % 4 == 0;
    if p.m != 1
        || p.n == 0
        || p.k == 0
        || p.batch == 0
        || p.a_cs != 1
        || ![p.a_bs, p.a_off, p.b_bs, p.b_off].into_iter().all(aligned4)
    {
        return None;
    }
    if p.b_cs == 1 && p.b_rs != 1 && p.n.is_multiple_of(4) && aligned4(p.b_rs) {
        let tgs128 = (p.n as usize).div_ceil(128).saturating_mul(p.batch as usize);
        let kind = if tgs128 < MV_NC_64_MAX_TGS128 { DecodeMvKind::Nc64 } else { DecodeMvKind::Nc128 };
        Some((kind, tag))
    } else if !mixed_w16 && p.b_rs == 1 && p.b_cs != 1 && p.n <= MV_KC_MAX_N && p.k.is_multiple_of(8) && aligned4(p.b_cs) {
        Some((DecodeMvKind::Kc, tag))
    } else {
        None
    }
}

/// Widen a 16-bit weight view `B` to contiguous `F32` scratch when a mixed `F32 x F16/BF16`
/// `Prim::FastMatmul` is ineligible for `t1_dense_mv_nc*` (e.g. `M > 1` prefill, odd `N`,
/// K-contiguous `B`, or unaligned offsets/strides).
fn widen_b_to_f32(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    b_dt: crate::Dtype,
    p: &MatmulParams,
    b_in: &Arc<Storage>,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<(MatmulParams, Arc<Storage>, usize)> {
    if p.k == 0 || p.n == 0 || p.batch == 0 {
        return Ok((*p, Arc::clone(b_in), 0));
    }
    let bcast_batch = p.b_bs == 0;
    let cast_batch = if bcast_batch { 1usize } else { p.batch as usize };
    let elems = cast_batch
        .checked_mul(p.k as usize)
        .and_then(|v| v.checked_mul(p.n as usize))
        .ok_or_else(|| kernels::metal::Error::Unsupported("mixed matmul weight size overflows".into()))?;
    let elems_u32 = u32::try_from(elems)
        .map_err(|_| kernels::metal::Error::Unsupported("mixed matmul weight size beyond 2^32-1".into()))?;
    let bytes = elems
        .checked_mul(4)
        .ok_or_else(|| kernels::metal::Error::Unsupported("mixed matmul weight byte size overflows".into()))?;
    let out_buf = Arc::new(Storage::alloc(bytes)?);
    let mut a_strides = [0i64; kernels::MAX_DIMS];
    let mut shape = [1u32; kernels::MAX_DIMS];
    let ndim = if bcast_batch {
        shape[0] = p.k;
        shape[1] = p.n;
        a_strides[0] = p.b_rs;
        a_strides[1] = p.b_cs;
        2u32
    } else {
        shape[0] = p.batch;
        shape[1] = p.k;
        shape[2] = p.n;
        a_strides[0] = p.b_bs;
        a_strides[1] = p.b_rs;
        a_strides[2] = p.b_cs;
        3u32
    };
    let layout = kernels::Layout1 {
        a_strides,
        shape,
        a_off: p.b_off,
        ndim,
        n: elems_u32,
    };
    let pso = ctx.pipeline(&format!("cast_strided_{}_f32", b_dt.name()))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, b_in.buffer(), 0);
    enc.set_buffer(1, out_buf.buffer(), 0);
    enc.set_bytes(2, &layout.to_bytes());
    enc.dispatch_threads(MTLSize::x(elems), MTLSize::x(kernels::THREADGROUP));
    scratch.push(Arc::clone(&out_buf));
    let kn = i64::from(p.k) * i64::from(p.n);
    let p_out = MatmulParams {
        b_bs: if bcast_batch { 0 } else { kn },
        b_rs: i64::from(p.n),
        b_cs: 1,
        b_off: 0,
        ..*p
    };
    Ok((p_out, out_buf, 1))
}

/// Widest output for which the K-contiguous decode matvec replaces the exact one (the exact `matvec1n` covers
/// up to 640 columns with too few threadgroups; wide layers already stream at memory bandwidth there).
const MV_KC_MAX_N: u32 = 640;

/// Ultra-narrow `N` + large `K` Split-K crossover for `M in 4..=8`: when `t1_dense_mv_kc_mr` (`BN = 8`)
/// would launch fewer than `MV_MR_SPLITK_MAX_TGS` threadgroups across `N` and `batch` (`N <= 248` at
/// `batch = 1`) and `K >= MV_MR_SPLITK_MIN_K`, yield to `t1_dense_mm16_sk` so Split-K keeps wide GPUs
/// occupied. Above that floor (M3 Ultra F32 `1a655e88`, K-contiguous `W.t()`): `N=256 K=2048` runs in
/// 2.9 / 3.5 / 3.6 us (`M=2/4/8` vs 7.0 / 6.9 / 12.7 us exact), `N=1024 K=2048` in 11.0 / 12.0 us
/// (`M=4/8` vs 14.9 / 32.5 us), `N=4096 K=4096` in 87.4 / 106.9 us (`M=4/8` vs 122.7 / 208.2 us);
/// `M in 2..=3` stays on `t1_dense_mv_kc_m4` even at narrow `N` (`N=8 K=65536` M=2: 7.2 vs 26.8 us).
pub(crate) const MV_MR_SPLITK_MAX_TGS: usize = 32;
pub(crate) const MV_MR_SPLITK_MIN_K: u32 = 2048;

/// Which multi-row K-contiguous decode GEMV (`t1_dense_mv_kc_m4_*` for `M in 2..=4`,
/// `t1_dense_mv_kc_m8_*` for `M in 5..=8`) a node runs, if any. Dispatched before `allow_sk_m4` /
/// `t1_dense_mm16`; keeps `t1_dense_mm16_sk` only when `M >= 4`, `ceil(N / 8) * batch < 32`, and `K >= 2048`.
pub(crate) fn decode_matvec_mr(p: &MatmulParams, in_dt: crate::Dtype, out_dt: crate::Dtype) -> Option<&'static str> {
    let dt_ok = matches!(in_dt, crate::Dtype::F16 | crate::Dtype::BF16 | crate::Dtype::F32)
        && (out_dt == in_dt || out_dt == crate::Dtype::F32);
    let aligned4 = |v: i64| v >= 0 && v % 4 == 0;
    if !dt_ok
        || !(2..=8).contains(&p.m)
        || p.n == 0
        || p.k == 0
        || p.batch == 0
        || p.b_rs != 1
        || p.b_cs == 1
        || p.a_cs != 1
        || !p.k.is_multiple_of(8)
        || ![p.a_bs, p.a_rs, p.a_off, p.b_bs, p.b_cs, p.b_off].into_iter().all(aligned4)
    {
        return None;
    }
    if p.m >= 4
        && (p.n as usize).div_ceil(8).saturating_mul(p.batch as usize) < MV_MR_SPLITK_MAX_TGS
        && p.k >= MV_MR_SPLITK_MIN_K
    {
        return None;
    }
    Some(if p.m <= 4 { "m4" } else { "m8" })
}

/// Encode `Prim::FastMatmul` on GPU: uses `t1_dense_mv_*` for `M == 1` decode, `t1_dense_mv_kc_{m4,m8}_*`
/// for K-contiguous `M in 2..=8` (yielding to Split-K on ultra-narrow `N` + large `K`), and
/// `t1_dense_mm{64,32,16}_*` (`simdgroup_matrix` 8x8) when hardware supports `Apple7+` and `M >= 8`,
/// falling back to T2 `matvec` for ineligible small-`M` shapes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let p = matmul_params(&inputs[0], &inputs[1])?;
    let a_dt = inputs[0].dtype();
    let b_dt = inputs[1].dtype();
    let out_dt = node.dtype();
    if let Some((kind, mv_tag)) = decode_matvec(&p, a_dt, b_dt, out_dt) {
        let prefix = match kind {
            DecodeMvKind::Nc128 => "t1_dense_mv_nc",
            DecodeMvKind::Nc64 => "t1_dense_mv_nc64",
            DecodeMvKind::Kc => "t1_dense_mv_kc",
        };
        let pso = ctx.pipeline(&format!("{prefix}_{mv_tag}"))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &mv_bytes(&p));
        let batch = p.batch as usize;
        match kind {
            DecodeMvKind::Nc128 => {
                enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(128), batch, 1), MTLSize::x(256));
            }
            DecodeMvKind::Nc64 => {
                enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(64), batch, 1), MTLSize::x(128));
            }
            DecodeMvKind::Kc => {
                enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(4), batch, 1), MTLSize::x(128));
            }
        }
        return Ok(1);
    }
    let mut dispatches = 0usize;
    let (p, b_storage) = if a_dt != b_dt {
        if a_dt != crate::Dtype::F32 || !matches!(b_dt, crate::Dtype::F16 | crate::Dtype::BF16) || out_dt != crate::Dtype::F32 {
            return Err(kernels::metal::Error::Internal(format!(
                "unsupported mixed FastMatmul dtypes ({a_dt:?}, {b_dt:?}) -> {out_dt:?}"
            )));
        }
        let (p_w, b_w, cast_d) = widen_b_to_f32(ctx, enc, b_dt, &p, &ins[1], scratch)?;
        dispatches += cast_d;
        if p_w.m == 1 {
            // Ineligible M == 1 mixed shape falls back directly to exact T2 `matmul`.
            let (pso, narrow) = matmul::plain_pipeline(ctx, &p_w, "f32")?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, b_w.buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &p_w.to_bytes());
            matmul::dispatch_plain(enc, &p_w, narrow, pso.max_total_threads_per_threadgroup())?;
            return Ok(dispatches + 1);
        }
        (p_w, b_w)
    } else {
        (p, Arc::clone(&ins[1]))
    };
    let tag = matmul::dtype_tag(a_dt, out_dt);
    if let Some(mr) = decode_matvec_mr(&p, a_dt, out_dt) {
        let pso = ctx.pipeline(&format!("t1_dense_mv_kc_{mr}_{tag}"))?;
        let dp = T1DenseParams::from_matmul(&p);
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, b_storage.buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &dp.to_bytes());
        enc.dispatch_threadgroups(
            MTLSize::new((p.n as usize).div_ceil(8), 1, p.batch as usize),
            MTLSize::x(128),
        );
        return Ok(dispatches + 1);
    }
    let allow_sk_m4 = p.m >= 4 && p.m <= 32 && p.k >= 512;
    if !ctx.caps.simdgroup_f16_f32 || (!super::params::use_t1_gemm(p.m) && !allow_sk_m4) || p.k == 0 {
        let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, b_storage.buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &p.to_bytes());
        matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup())?;
        return Ok(dispatches + 1);
    }

    let dp = T1DenseParams::from_matmul(&p);

    // Narrow-N prefill GEMMs with fewer than 64 64x64 tiles (< 16,384 threads; Qwen4's
    // `[512, 2048] @ [2048, 1 | 256]` router and shared-expert gate fill only 8 to 32 256-thread
    // tiles across 80+ cores) take the split-K kernel too, with at least two K splits.
    let few_tiles = p.m > 32 && p.m <= 1024 && p.k >= 1024 && (p.n as usize).div_ceil(MatmulParams::T1_MM64_BN) * (p.m as usize).div_ceil(MatmulParams::TILE_M) * (p.batch as usize) < 64;
    if (p.m <= 32 || few_tiles) && p.k >= 512 {
        let m_tiles = (p.m as usize).div_ceil(16);
        let base_tgs = (p.n as usize).div_ceil(8) * m_tiles * (p.batch as usize);
        let n_k32 = (p.k as usize).div_ceil(32);
        let out_elems = (p.batch as usize) * (p.m as usize) * (p.n as usize);
        if (few_tiles || base_tgs < 128) && out_elems > 0 && out_elems <= u32::MAX as usize {
            let want = 256usize.div_ceil(base_tgs.max(1)).max(if few_tiles { 2 } else { 1 });
            let mut split_shift = 0u32;
            while (1usize << (split_shift + 1)) <= want
                && (1usize << (split_shift + 1)) <= 16
                && (1usize << (split_shift + 1)) <= n_k32 / 2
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
                let in_tag = a_dt.name();
                let out_tag = out_dt.name();
                let kname = format!("t1_dense_mm16_sk_{in_tag}");
                let pso = ctx.pipeline(&kname)?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, b_storage.buffer(), 0);
                enc.set_buffer(2, partials.buffer(), 0);
                enc.set_bytes(3, &dp.to_bytes());
                enc.set_value(4, split_shift);
                let grid = MTLSize::new(
                    (p.n as usize).div_ceil(8),
                    m_tiles,
                    (p.batch as usize) * splits,
                );
                enc.dispatch_threadgroups(grid, MTLSize::x(64));

                let rname = format!("t1_dense_sk_reduce_{out_tag}");
                let rpso = ctx.pipeline(&rname)?;
                enc.set_pipeline(&rpso);
                enc.set_buffer(0, partials.buffer(), 0);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_value(2, out_elems as u32);
                enc.set_value(3, splits as u32);
                enc.dispatch_threads(MTLSize::x(out_elems), MTLSize::x(256));
                scratch.push(partials);
                return Ok(dispatches + 2);
            }
        }
    }

    if !super::params::use_t1_gemm(p.m) {
        let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, b_storage.buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &p.to_bytes());
        matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup())?;
        return Ok(dispatches + 1);
    }

    let (bm, bn, tg_threads, kname) = if p.m <= 16 {
        (16usize, 8usize, 64usize, format!("t1_dense_mm16_{tag}"))
    } else if !super::params::use_t1_gemm_mm64(p.m) {
        (32usize, 64usize, 128usize, format!("t1_dense_mm32_{tag}"))
    } else {
        (MatmulParams::TILE_M, MatmulParams::T1_MM64_BN, MatmulParams::T1_MM64_THREADS, format!("t1_dense_mm64_{tag}"))
    };
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_buffer(1, b_storage.buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &dp.to_bytes());
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(bn),
        (p.m as usize).div_ceil(bm),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
    Ok(dispatches + 1)
}
