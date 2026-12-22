//! Tier T1 fused MLA latent KV preparation (`Prim::FastMlaKvPrep`, `t1_mla_kv_prep_<dt>_<wt>`,
//! `msl/fast/norm_t1.metal`): fuses `kv_a_norm(kv_raw[..., :d_c])`, `RoPE(kv_raw[..., d_c:])`,
//! and channel concatenation into `z_new [B, 1, T, d_c + d_r]`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Static eligibility check for `Prim::FastMlaKvPrep` in `deepseek2.rs`.
pub(crate) fn can_fast_mla_kv_prep(
    kv_raw: &Array,
    w_norm: &Array,
    cos: &Array,
    sin: &Array,
    d_c: usize,
    d_r: usize,
    fast: bool,
) -> bool {
    if !fast
        || kv_raw.device() != Device::Gpu
        || !crate::eval::fast_norm::fast_fusion_enabled()
    {
        return false;
    }
    let &[b, t, dim] = kv_raw.shape() else { return false };
    let dt = kv_raw.dtype();
    let wt = w_norm.dtype();
    let Some(rows) = b.checked_mul(t) else { return false };
    let Some(total) = rows.checked_mul(dim) else { return false };
    b > 0
        && t > 0
        && d_c > 0
        && d_r > 0
        && d_r.is_multiple_of(2)
        && dim == d_c + d_r
        && dt.is_float()
        && w_norm.shape() == [d_c]
        && (wt == dt || wt == Dtype::F32)
        && w_norm.device() == Device::Gpu
        && cos.shape() == [t, d_r / 2]
        && sin.shape() == [t, d_r / 2]
        && cos.dtype() == Dtype::F32
        && sin.dtype() == Dtype::F32
        && cos.device() == Device::Gpu
        && sin.device() == Device::Gpu
        && u32::try_from(total).is_ok()
}

impl Array {
    /// Tier T1 fused MLA latent KV preparation (`ExecMode::Fast`, GPU-only):
    /// `self` is `kv_raw [B, T, d_c + d_r]`; returns `z_new [B, 1, T, d_c + d_r]` =
    /// `[rms_norm(kv_raw[..., :d_c], w_norm, eps) || rope(kv_raw[..., d_c:], cos, sin, traditional)]`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_mla_kv_prep(
        &self,
        w_norm: &Array,
        cos: &Array,
        sin: &Array,
        d_c: usize,
        d_r: usize,
        eps: f32,
        traditional: bool,
    ) -> Result<Array> {
        let &[b, t, dim] = self.shape() else {
            return Err(Error::InvalidArgument(format!(
                "fast_mla_kv_prep: expected kv_raw [B, T, d_c + d_r], got {:?}",
                self.shape()
            )));
        };
        let dt = self.dtype();
        let wt = w_norm.dtype();
        let dev = self.device();
        let total = b.checked_mul(t).and_then(|r| r.checked_mul(dim));
        let ok = b > 0
            && t > 0
            && d_c > 0
            && d_r > 0
            && d_r.is_multiple_of(2)
            && dim == d_c + d_r
            && dt.is_float()
            && w_norm.shape() == [d_c]
            && (wt == dt || wt == Dtype::F32)
            && w_norm.device() == dev
            && cos.shape() == [t, d_r / 2]
            && sin.shape() == [t, d_r / 2]
            && cos.dtype() == Dtype::F32
            && sin.dtype() == Dtype::F32
            && cos.device() == dev
            && sin.device() == dev
            && total.is_some_and(|tot| u32::try_from(tot).is_ok());
        if !ok {
            return Err(Error::InvalidArgument(format!(
                "fast_mla_kv_prep: kv_raw {:?} {:?}, w {:?} {:?}, cos {:?}, sin {:?}, d_c={d_c}, d_r={d_r}",
                self.shape(),
                dt,
                w_norm.shape(),
                wt,
                cos.shape(),
                sin.shape()
            )));
        }
        Array::op(
            Prim::FastMlaKvPrep {
                d_c: d_c as u32,
                d_r: d_r as u32,
                eps_bits: eps.to_bits(),
                traditional,
            },
            dt,
            vec![b, 1, t, dim],
            dev,
            vec![
                self.try_contiguous()?,
                w_norm.try_contiguous()?,
                cos.try_contiguous()?,
                sin.try_contiguous()?,
            ],
        )
    }
}

/// Encode `Prim::FastMlaKvPrep` on GPU via `t1_mla_kv_prep_<dt>_<wt>`.
pub(crate) fn encode_fast_mla_kv_prep_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    (d_c, d_r, eps_bits, traditional): (u32, u32, u32, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[b, t, _dim] = inputs[0].shape() else {
        return Err(Error::Internal("FastMlaKvPrep requires rank-3 kv_raw".into()));
    };
    let rows = b * t;
    if rows == 0 {
        return Ok(0);
    }
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(t as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&d_c.to_ne_bytes());
    p[12..16].copy_from_slice(&d_r.to_ne_bytes());
    p[16..20].copy_from_slice(&eps_bits.to_ne_bytes());
    p[20..24].copy_from_slice(&u32::from(traditional).to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_mla_kv_prep_{}_{}",
        node.dtype().name(),
        inputs[1].dtype().name()
    ))?;
    if pso.max_total_threads_per_threadgroup() < 256 {
        return Err(Error::Internal(
            "FastMlaKvPrep pipeline requires at least 256 threads per threadgroup".into(),
        ));
    }
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(4) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(256));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::{Array, Device, Error};

    #[test]
    fn fast_mla_kv_prep_refuses_cpu_invalid_args_and_autodiff_with_verbatim_strings() {
        let kv_cpu = Array::from_slice(&[1.0f32; 12], &[1, 1, 12], Device::Cpu).unwrap();
        let w_cpu = Array::from_slice(&[1.0f32; 8], &[8], Device::Cpu).unwrap();
        let cos_cpu = Array::from_slice(&[1.0f32; 2], &[1, 2], Device::Cpu).unwrap();
        let sin_cpu = Array::from_slice(&[0.0f32; 2], &[1, 2], Device::Cpu).unwrap();
        let node = kv_cpu.try_fast_mla_kv_prep(&w_cpu, &cos_cpu, &sin_cpu, 8, 4, 1e-6, true).unwrap();
        match node.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMlaKvPrep is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        // Invalid args (odd d_r, bad dim).
        assert!(matches!(
            kv_cpu.try_fast_mla_kv_prep(&w_cpu, &cos_cpu, &sin_cpu, 9, 3, 1e-6, true),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            kv_cpu.try_fast_mla_kv_prep(&w_cpu, &cos_cpu, &sin_cpu, 8, 2, 1e-6, true),
            Err(Error::InvalidArgument(_))
        ));

        let kv_gpu = Array::from_slice(&[1.0f32; 12], &[1, 1, 12], Device::Gpu).unwrap();
        let w_gpu = Array::from_slice(&[1.0f32; 8], &[8], Device::Gpu).unwrap();
        let cos_gpu = Array::from_slice(&[1.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        let sin_gpu = Array::from_slice(&[0.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        let err_ad = crate::grad::value_and_grad(
            |p| {
                p[0]
                    .try_fast_mla_kv_prep(&w_gpu, &cos_gpu, &sin_gpu, 8, 4, 1e-6, true)?
                    .try_sum_axes(&[0, 1, 2, 3], false)
            },
            std::slice::from_ref(&kv_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_ad, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected autodiff error: {err_ad:?}"
        );
    }
}
