//! Tier T1 single-token (`T == 1`) LFM2 / LFM2-MoE gated short-convolution decode dispatch
//! (`Prim::FastLfm2ShortConv`, `msl/fast/shortconv_t1.metal` `t1_lfm2_shortconv_decode`,
//! `docs/FP_CONTRACT_LFM2.md` §5.1). Distinct from Inkling 2's `Prim::FastShortConv`.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Build a single `Prim::FastLfm2ShortConv` node computing both `y [B, 1, D]` and the updated
/// persistent conv window `next [B, K - 1, D]` in one `[B * K, D]` `F32` GPU dispatch, returning
/// zero-copy row-major `(y, next)` slices.
pub(crate) fn try_fast_lfm2_shortconv(
    proj: &Array,
    past: &Array,
    conv_w: &Array,
    b: usize,
    k: usize,
    d: usize,
) -> Result<(Array, Array)> {
    let ok = b > 0
        && d > 0
        && k >= 2
        && proj.dtype() == Dtype::F32
        && past.dtype() == Dtype::F32
        && conv_w.dtype() == Dtype::F32
        && proj.shape() == [b, 1, 3 * d]
        && past.shape() == [b, k - 1, d]
        && conv_w.shape() == [d, k]
        && past.device() == proj.device()
        && conv_w.device() == proj.device();
    if !ok {
        return Err(invalid(format!(
            "fast_lfm2_shortconv: proj {:?} {:?}, past {:?} {:?}, conv_w {:?} {:?}",
            proj.shape(),
            proj.dtype(),
            past.shape(),
            past.dtype(),
            conv_w.shape(),
            conv_w.dtype()
        )));
    }
    let b32 = u32::try_from(b).map_err(|_| invalid("fast_lfm2_shortconv batch exceeds u32".into()))?;
    let k32 = u32::try_from(k).map_err(|_| invalid("fast_lfm2_shortconv kernel exceeds u32".into()))?;
    let bk = b.checked_mul(k).ok_or_else(|| invalid("fast_lfm2_shortconv B*K overflow".into()))?;
    let total = bk.checked_mul(d).ok_or_else(|| invalid("fast_lfm2_shortconv B*K*D overflow".into()))?;
    u32::try_from(total).map_err(|_| invalid("fast_lfm2_shortconv B*K*D exceeds u32".into()))?;
    let packed = Array::op(
        Prim::FastLfm2ShortConv { b: b32, k: k32 },
        Dtype::F32,
        vec![bk, d],
        proj.device(),
        vec![proj.try_contiguous()?, past.try_contiguous()?, conv_w.try_contiguous()?],
    )?;
    let y = packed.try_slice(0, 0, b)?.try_reshape(&[b, 1, d])?;
    let next = packed.try_slice(0, b, bk)?.try_reshape(&[b, k - 1, d])?;
    Ok((y, next))
}

/// Encode `Prim::FastLfm2ShortConv` on GPU via `t1_lfm2_shortconv_decode`.
pub(crate) fn encode_lfm2_shortconv_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (b, k): (u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[bk, d] = node.shape() else {
        return Err(Error::Internal("FastLfm2ShortConv requires 2-D packed output [B*K, D]".into()));
    };
    if bk == 0 || d == 0 || b == 0 {
        return Ok(0);
    }
    let bd = (b as usize)
        .checked_mul(d)
        .ok_or_else(|| Error::Unsupported("FastLfm2ShortConv B*D overflow".into()))?;
    let d32 = u32::try_from(d).map_err(|_| Error::Unsupported("FastLfm2ShortConv D exceeds u32".into()))?;
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&b.to_ne_bytes());
    p[4..8].copy_from_slice(&d32.to_ne_bytes());
    p[8..12].copy_from_slice(&k.to_ne_bytes());
    p[12..16].copy_from_slice(&0u32.to_ne_bytes());
    let pso = ctx.pipeline("t1_lfm2_shortconv_decode")?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(3) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p);
    enc.dispatch_threads(MTLSize::x(bd), MTLSize::x(kernels::THREADGROUP));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::try_fast_lfm2_shortconv;
    use crate::{Array, Device, Error};

    #[test]
    fn fast_lfm2_shortconv_refuses_cpu_and_autodiff_with_verbatim_strings() {
        let proj_cpu = Array::from_slice(&[1.0f32; 12], &[1, 1, 12], Device::Cpu).unwrap();
        let past_cpu = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let w_cpu = Array::from_slice(&[0.25f32; 12], &[4, 3], Device::Cpu).unwrap();
        let (y_cpu, _) = try_fast_lfm2_shortconv(&proj_cpu, &past_cpu, &w_cpu, 1, 3, 4).unwrap();
        match y_cpu.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastLfm2ShortConv is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        let proj_gpu = Array::from_slice(&[1.0f32; 12], &[1, 1, 12], Device::Gpu).unwrap();
        let past_gpu = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let w_gpu = Array::from_slice(&[0.25f32; 12], &[4, 3], Device::Gpu).unwrap();
        let err = crate::grad::value_and_grad(
            |p| {
                let (y, _) = try_fast_lfm2_shortconv(&p[0], &past_gpu, &w_gpu, 1, 3, 4)?;
                y.try_sum_axes(&[0, 1, 2], false)
            },
            std::slice::from_ref(&proj_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected autodiff error: {err:?}"
        );
    }
}
