//! Tier T1 LFM2 / LFM2-MoE gated short-convolution dispatch for both single-token decode (`T == 1`,
//! `t1_lfm2_shortconv_decode`) and multi-token prefill (`T >= 2`, `t1_lfm2_shortconv_prefill`)
//! (`Prim::FastLfm2ShortConv`, `msl/fast/shortconv_t1.metal`, `docs/FP_CONTRACT_LFM2.md` §5.1).
//! Distinct from Inkling 2's `Prim::FastShortConv`.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Build a single `Prim::FastLfm2ShortConv` node computing both `y [B, T, D]` and the updated
/// persistent conv window `next [B, K - 1, D]` in one `[B * (T + K - 1), D]` `F32` GPU dispatch,
/// returning zero-copy row-major `(y, next)` slices.
pub(crate) fn try_fast_lfm2_shortconv(
    proj: &Array,
    past: &Array,
    conv_w: &Array,
    b: usize,
    k: usize,
    d: usize,
) -> Result<(Array, Array)> {
    let t = proj.shape().get(1).copied().unwrap_or(0);
    let ok = b > 0
        && t > 0
        && d > 0
        && k >= 2
        && proj.dtype() == Dtype::F32
        && past.dtype() == Dtype::F32
        && conv_w.dtype() == Dtype::F32
        && d.checked_mul(3).is_some_and(|d3| proj.shape() == [b, t, d3])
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
    let t32 = u32::try_from(t).map_err(|_| invalid("fast_lfm2_shortconv seq len exceeds u32".into()))?;
    let k32 = u32::try_from(k).map_err(|_| invalid("fast_lfm2_shortconv kernel exceeds u32".into()))?;
    let t_plus_km1 = t
        .checked_add(k - 1)
        .ok_or_else(|| invalid("fast_lfm2_shortconv T+K-1 overflow".into()))?;
    let total_rows = b
        .checked_mul(t_plus_km1)
        .ok_or_else(|| invalid("fast_lfm2_shortconv B*(T+K-1) overflow".into()))?;
    let total = total_rows
        .checked_mul(d)
        .ok_or_else(|| invalid("fast_lfm2_shortconv B*(T+K-1)*D overflow".into()))?;
    u32::try_from(total).map_err(|_| invalid("fast_lfm2_shortconv B*(T+K-1)*D exceeds u32".into()))?;
    let bt = b
        .checked_mul(t)
        .ok_or_else(|| invalid("fast_lfm2_shortconv B*T overflow".into()))?;
    let packed = Array::op(
        Prim::FastLfm2ShortConv { b: b32, t: t32, k: k32 },
        Dtype::F32,
        vec![total_rows, d],
        proj.device(),
        vec![proj.try_contiguous()?, past.try_contiguous()?, conv_w.try_contiguous()?],
    )?;
    let y = packed.try_slice(0, 0, bt)?.try_reshape(&[b, t, d])?;
    let next = packed.try_slice(0, bt, total_rows)?.try_reshape(&[b, k - 1, d])?;
    Ok((y, next))
}

/// Encode `Prim::FastLfm2ShortConv` on GPU via `t1_lfm2_shortconv_decode` (`t == 1`) or
/// `t1_lfm2_shortconv_prefill` (`t >= 2`).
pub(crate) fn encode_lfm2_shortconv_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (b, t, k): (u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[total_rows, d] = node.shape() else {
        return Err(Error::Internal(
            "FastLfm2ShortConv requires 2-D packed output [B*(T+K-1), D]".into(),
        ));
    };
    if k < 2 || inputs.len() < 3 || ins.len() < 3 {
        return Err(Error::Internal(
            "FastLfm2ShortConv requires k >= 2 and 3 input buffers".into(),
        ));
    }
    if total_rows == 0 || d == 0 || b == 0 || t == 0 {
        return Ok(0);
    }
    let d32 = u32::try_from(d).map_err(|_| Error::Unsupported("FastLfm2ShortConv D exceeds u32".into()))?;
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&b.to_ne_bytes());
    p[4..8].copy_from_slice(&d32.to_ne_bytes());
    p[8..12].copy_from_slice(&k.to_ne_bytes());
    p[12..16].copy_from_slice(&t.to_ne_bytes());
    if t == 1 {
        let bd = (b as usize)
            .checked_mul(d)
            .ok_or_else(|| Error::Unsupported("FastLfm2ShortConv B*D overflow".into()))?;
        let pso = ctx.pipeline("t1_lfm2_shortconv_decode")?;
        enc.set_pipeline(&pso);
        for (j, input) in inputs.iter().enumerate().take(3) {
            enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &p);
        enc.dispatch_threads(MTLSize::x(bd), MTLSize::x(kernels::THREADGROUP));
    } else {
        let pso = ctx.pipeline("t1_lfm2_shortconv_prefill")?;
        enc.set_pipeline(&pso);
        for (j, input) in inputs.iter().enumerate().take(3) {
            enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &p);
        enc.dispatch_threadgroups(
            MTLSize::new(d.div_ceil(32), (t as usize).div_ceil(64), b as usize),
            MTLSize::new(32, 8, 1),
        );
    }
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::try_fast_lfm2_shortconv;
    use crate::{Array, Device, Error};

    #[test]
    fn fast_lfm2_shortconv_refuses_cpu_and_autodiff_with_verbatim_strings() {
        for t in [1usize, 4] {
            let proj_cpu = Array::from_slice(&vec![1.0f32; t * 12], &[1, t, 12], Device::Cpu).unwrap();
            let past_cpu = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
            let w_cpu = Array::from_slice(&[0.25f32; 12], &[4, 3], Device::Cpu).unwrap();
            let (y_cpu, _) = try_fast_lfm2_shortconv(&proj_cpu, &past_cpu, &w_cpu, 1, 3, 4).unwrap();
            match y_cpu.to_vec() {
                Err(Error::Unsupported(msg)) => {
                    assert_eq!(msg, "FastLfm2ShortConv is GPU-only (ExecMode::Fast)");
                }
                other => panic!("T={t}: expected verbatim CPU Unsupported error, got {other:?}"),
            }

            let proj_gpu = Array::from_slice(&vec![1.0f32; t * 12], &[1, t, 12], Device::Gpu).unwrap();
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
                "T={t}: unexpected autodiff error: {err:?}"
            );
        }
    }

    #[test]
    fn fast_lfm2_shortconv_rejects_invalid_shapes_dtypes_and_k() {
        let proj = Array::from_slice(&[1.0f32; 24], &[1, 2, 12], Device::Gpu).unwrap();
        let past = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let w = Array::from_slice(&[0.25f32; 12], &[4, 3], Device::Gpu).unwrap();

        // K < 2 rejected
        let past_k1 = Array::from_slice(&[0.5f32; 0], &[1, 0, 4], Device::Gpu).unwrap();
        let w_k1 = Array::from_slice(&[0.25f32; 4], &[4, 1], Device::Gpu).unwrap();
        assert!(matches!(
            try_fast_lfm2_shortconv(&proj, &past_k1, &w_k1, 1, 1, 4),
            Err(Error::InvalidArgument(_))
        ));

        // Non-F32 proj rejected at direct primitive builder
        let proj_bf16 = proj.try_astype(crate::Dtype::BF16).unwrap();
        assert!(matches!(
            try_fast_lfm2_shortconv(&proj_bf16, &past, &w, 1, 3, 4),
            Err(Error::InvalidArgument(_))
        ));

        // Wrong past shape rejected
        let past_bad = Array::from_slice(&[0.5f32; 4], &[1, 1, 4], Device::Gpu).unwrap();
        assert!(matches!(
            try_fast_lfm2_shortconv(&proj, &past_bad, &w, 1, 3, 4),
            Err(Error::InvalidArgument(_))
        ));

        // Device mismatch rejected
        let past_cpu = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        assert!(matches!(
            try_fast_lfm2_shortconv(&proj, &past_cpu, &w, 1, 3, 4),
            Err(Error::InvalidArgument(_))
        ));
    }
}
