//! Shared fused T1 pre-mix and Sinkhorn/post-mix kernels.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::linear::fused_t1::read_bits;
use crate::{Dtype, Error, Result};
use kernels::THREADGROUP;
use kernels::metal::MTLSize;
use reference::ops::{add, div, mul, sub};
use std::sync::Arc;

/// Maximum stream count supported by the fused T1 mHC kernels (`T1_MHC_MAX_N` in `mhc_t1.metal`).
pub const T1_MHC_MAX_STREAMS: usize = 16;

fn mhc_params_bytes(bt: usize, n: usize, c: usize, iters: u32, eps_bits: u32) -> Result<[u8; 24]> {
    let bt32 = u32::try_from(bt).map_err(|_| Error::Unsupported("FastMhc bt overflow".into()))?;
    let n32 = u32::try_from(n).map_err(|_| Error::Unsupported("FastMhc n overflow".into()))?;
    let c32 = u32::try_from(c).map_err(|_| Error::Unsupported("FastMhc c overflow".into()))?;
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&bt32.to_ne_bytes());
    out[4..8].copy_from_slice(&n32.to_ne_bytes());
    out[8..12].copy_from_slice(&c32.to_ne_bytes());
    out[12..16].copy_from_slice(&iters.to_ne_bytes());
    out[16..20].copy_from_slice(&eps_bits.to_ne_bytes());
    Ok(out)
}

/// Mode-aware mHC pre-sublayer stream aggregation: dispatches `Prim::FastMhcPreMix` when `fast`
/// is true (and `n <= 16` on GPU), else exact T2 [`super::mhc_pre_mix`].
pub fn mhc_pre_mix_mode(x_streams: &Array, h_pre: &Array, fast: bool) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_pre_mix_mode: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    if b == 0 || t == 0 || c == 0 || n == 0 {
        return Err(Error::InvalidArgument(
            "mhc_pre_mix_mode: dimensions must be > 0".into(),
        ));
    }
    if !fast || n > T1_MHC_MAX_STREAMS || !x_streams.dtype().is_float() {
        return super::mhc_pre_mix(x_streams, h_pre);
    }
    let dt = x_streams.dtype();
    let dev = x_streams.device();
    let hp32 = h_pre
        .try_reshape(&[b, t, n])?
        .try_astype(Dtype::F32)?
        .try_contiguous()?;
    let x_c = x_streams.try_contiguous()?;
    Array::op(Prim::FastMhcPreMix, dt, vec![b, t, c], dev, vec![x_c, hp32])
}

/// Mode-aware fused Sinkhorn-Knopp + post-sublayer mHC residual update: dispatches
/// `Prim::FastMhcSinkhornPost` (1 Metal launch) when `fast` is true and `n <= 16`, else exact T2
/// `sinkhorn_knopp` + `mhc_post_mix`.
pub fn mhc_sinkhorn_post_mix_mode(
    x_streams: &Array,
    sub_out: &Array,
    h_res_logits: &Array,
    h_post: &Array,
    iters: usize,
    fast: bool,
) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_sinkhorn_post_mix_mode: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    if b == 0 || t == 0 || c == 0 || n == 0 {
        return Err(Error::InvalidArgument(
            "mhc_sinkhorn_post_mix_mode: dimensions must be > 0".into(),
        ));
    }
    if !fast || n > T1_MHC_MAX_STREAMS || !x_streams.dtype().is_float() {
        let h_res = super::sinkhorn_knopp(h_res_logits, iters)?;
        return super::mhc_post_mix(x_streams, sub_out, &h_res, h_post);
    }
    fused_sinkhorn_post(
        x_streams,
        sub_out,
        h_res_logits,
        h_post,
        iters,
        super::MHC_DEFAULT_EPS,
        false,
    )
}

pub(crate) fn mhc_dsv4_t1(
    x_streams: &Array,
    sub_out: &Array,
    logits: &Array,
    h_post: &Array,
    iters: usize,
    eps: f32,
) -> Result<Array> {
    super::validate_sinkhorn_dsv4(logits, iters, eps)?;
    fused_sinkhorn_post(x_streams, sub_out, logits, h_post, iters, eps, true)
}

fn fused_sinkhorn_post(
    x_streams: &Array,
    sub_out: &Array,
    h_res_logits: &Array,
    h_post: &Array,
    iters: usize,
    eps: f32,
    dsv4: bool,
) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::Internal("FastMhcSinkhornPost x_streams not 4-D".into()));
    };
    if n > T1_MHC_MAX_STREAMS {
        return Err(Error::Unsupported("FastMhcSinkhornPost requires at most 16 streams".into()));
    }
    let dt = x_streams.dtype();
    let dev = x_streams.device();
    let iters32 = u32::try_from(iters).map_err(|_| Error::Unsupported("mHC iters overflow".into()))?;
    let x_c = x_streams.try_contiguous()?;
    let sub_c = sub_out.try_reshape(&[b, t, c])?.try_astype(dt)?.try_contiguous()?;
    let hres_c = h_res_logits
        .try_reshape(&[b, t, n, n])?
        .try_astype(Dtype::F32)?
        .try_contiguous()?;
    let hpost_c = h_post
        .try_reshape(&[b, t, n])?
        .try_astype(Dtype::F32)?
        .try_contiguous()?;
    Array::op(
        Prim::FastMhcSinkhornPost {
            iters: iters32,
            eps_bits: eps.to_bits(),
            dsv4,
        },
        dt,
        vec![b, t, n, c],
        dev,
        vec![x_c, sub_c, hres_c, hpost_c],
    )
}

pub(crate) fn encode_mhc_pre_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcPreMix x_streams not 4-D".into()));
    };
    let bt = b * t;
    let p = mhc_params_bytes(bt, n, c, 0, 0)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_mhc_pre_mix_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * Dtype::F32.size());
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p);
    enc.dispatch_threadgroups(MTLSize::new(c.div_ceil(THREADGROUP), bt, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_mhc_pre_cpu(node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcPreMix x_streams not 4-D".into()));
    };
    let bt = b * t;
    let x_b = read_bits(&ins[0], &inputs[0])?;
    let hp_b = read_bits(&ins[1], &inputs[1])?;
    let (x_o, hp_o) = (inputs[0].offset(), inputs[1].offset());
    let mut out = vec![0u32; bt * c];
    for tok in 0..bt {
        for col in 0..c {
            let mut acc = 0.0f32;
            for s in 0..n {
                let w = f32::from_bits(hp_b[hp_o + tok * n + s]);
                let xv = dt.load(x_b[x_o + (tok * n + s) * c + col]);
                acc = reference::ops::add(acc, reference::ops::mul(w, xv));
            }
            out[tok * c + col] = dt.store(acc);
        }
    }
    Ok(out)
}

pub(crate) fn encode_mhc_sinkhorn_post_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (iters, eps_bits, dsv4): (u32, u32, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcSinkhornPost x_streams not 4-D".into()));
    };
    let bt = b * t;
    let p = mhc_params_bytes(bt, n, c, iters, eps_bits)?;
    let variant = if dsv4 { "dsv4" } else { "sinkhorn_post" };
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_mhc_{variant}_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * dt.size());
    enc.set_buffer(2, ins[2].buffer(), inputs[2].offset() * Dtype::F32.size());
    enc.set_buffer(3, ins[3].buffer(), inputs[3].offset() * Dtype::F32.size());
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p);
    enc.dispatch_threadgroups(MTLSize::new(c.div_ceil(THREADGROUP), bt, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_mhc_sinkhorn_post_cpu(
    (iters, eps_bits, dsv4): (u32, u32, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcSinkhornPost x_streams not 4-D".into()));
    };
    let bt = b * t;
    let x_b = read_bits(&ins[0], &inputs[0])?;
    let sub_b = read_bits(&ins[1], &inputs[1])?;
    let logits_b = read_bits(&ins[2], &inputs[2])?;
    let hp_b = read_bits(&ins[3], &inputs[3])?;
    let (x_o, sub_o, l_o, hp_o) = (
        inputs[0].offset(),
        inputs[1].offset(),
        inputs[2].offset(),
        inputs[3].offset(),
    );
    let mut out = vec![0u32; bt * n * c];
    let mut hres = vec![0.0f32; n * n];
    let eps = f32::from_bits(eps_bits);
    for tok in 0..bt {
        let lb = l_o + tok * n * n;
        let logits = &logits_b[lb..lb + n * n];
        if logits
            .iter()
            .any(|&x| f32::from_bits(x).is_nan() || x == f32::INFINITY.to_bits())
            || logits
                .chunks_exact(n)
                .any(|r| r.iter().all(|&x| x == f32::NEG_INFINITY.to_bits()))
        {
            out[tok * n * c..(tok + 1) * n * c].fill(dt.store(f32::NAN));
            continue;
        }
        for (row, raw) in hres.chunks_exact_mut(n).zip(logits.chunks_exact(n)) {
            let mx = raw
                .iter()
                .copied()
                .map(f32::from_bits)
                .fold(f32::NEG_INFINITY, f32::max);
            for (weight, &logit) in row.iter_mut().zip(raw) {
                *weight = reference::math::exp_f32(sub(f32::from_bits(logit), mx));
            }
            if dsv4 {
                let sum = row.iter().copied().fold(0.0, add);
                for weight in row {
                    *weight = add(div(*weight, sum), eps);
                }
            }
        }
        for it in 0..iters {
            if !dsv4 || it > 0 {
                for row in hres.chunks_exact_mut(n) {
                    let sum = add(row.iter().copied().fold(0.0, add), eps);
                    for weight in row {
                        *weight = div(*weight, sum);
                    }
                }
            }
            for k in 0..n {
                let sum = add(hres[k..].iter().step_by(n).copied().fold(0.0, add), eps);
                for weight in hres[k..].iter_mut().step_by(n) {
                    *weight = div(*weight, sum);
                }
            }
        }
        for col in 0..c {
            let sv = dt.load(sub_b[sub_o + tok * c + col]);
            for s in 0..n {
                let mut acc = mul(f32::from_bits(hp_b[hp_o + tok * n + s]), sv);
                for k in 0..n {
                    let mix = if dsv4 { hres[k * n + s] } else { hres[s * n + k] };
                    acc = add(acc, mul(mix, dt.load(x_b[x_o + (tok * n + k) * c + col])));
                }
                out[(tok * n + s) * c + col] = dt.store(acc);
            }
        }
    }
    Ok(out)
}
