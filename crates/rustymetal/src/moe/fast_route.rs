//! Fast-tier fused `route_v3` sigmoid top-k routing and combine dispatch (`ExecMode::Fast`,
//! `msl/fast/moe_route_t1.metal`, `docs/FP_CONTRACT_LFM2.md` §5.2).

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Static eligibility predicate for fused Fast-tier `route_v3` sigmoid top-k + combine
/// (`Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid`, `msl/fast/moe_route_t1.metal`,
/// `docs/FP_CONTRACT_LFM2.md` §5.2):
/// `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && n_group == 1 && sigmoid_routing && E <= 512 && top_k <= 16`.
pub(super) fn can_fast_route_v3_sigmoid(
    logits: &Array,
    top_k: usize,
    cfg: &super::V3RoutingConfig,
    exp_probs_b: Option<&Array>,
    dt: crate::Dtype,
    mm: crate::MatmulImpl,
    d: usize,
) -> bool {
    if mm != crate::MatmulImpl::Fast
        || logits.device() != crate::Device::Gpu
        || !crate::eval::fast_norm::fast_fusion_enabled()
        || cfg.n_group != 1
        || !cfg.sigmoid_routing
        || d == 0
    {
        return false;
    }
    let &[t, e] = logits.shape() else { return false };
    t > 0
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && dt.is_float()
        && (logits.dtype() == dt || logits.dtype() == crate::Dtype::F32)
        && exp_probs_b.is_none_or(|b| {
            b.dtype() == crate::Dtype::F32
                && (b.shape() == [e] || b.shape() == [1, e])
                && b.device() == logits.device()
        })
        && t.checked_mul(top_k)
            .and_then(|tk| tk.checked_mul(d))
            .is_some_and(|sz| u32::try_from(sz).is_ok())
}

fn prep_logits_rows(logits: &Array) -> Result<Array> {
    if logits.strides()[1] == 1
        && logits.strides()[0] >= 0
        && u32::try_from(logits.strides()[0]).is_ok()
    {
        Ok(logits.clone())
    } else {
        logits.try_contiguous()
    }
}

/// Build `Prim::FastMoeRouteV3TopK` (`U32 [T, top_k]`, ascending expert IDs).
pub(crate) fn try_fast_moe_route_v3_topk(
    logits: &Array,
    top_k: usize,
    exp_probs_b: Option<&Array>,
) -> Result<Array> {
    let &[t, e] = logits.shape() else {
        return Err(crate::array::invalid(format!(
            "fast_moe_route_v3_topk: expected [T, E], got {:?}",
            logits.shape()
        )));
    };
    let ok = t > 0
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && logits.dtype().is_float()
        && exp_probs_b.is_none_or(|b| {
            b.dtype() == crate::Dtype::F32
                && (b.shape() == [e] || b.shape() == [1, e])
                && b.device() == logits.device()
        });
    if !ok {
        return Err(crate::array::invalid(format!(
            "fast_moe_route_v3_topk: logits {:?} {:?}, top_k {top_k}",
            logits.shape(),
            logits.dtype()
        )));
    }
    let mut ins = vec![prep_logits_rows(logits)?];
    if let Some(bias) = exp_probs_b {
        ins.push(bias.try_contiguous()?);
    }
    Array::op(
        Prim::FastMoeRouteV3TopK { k: top_k as u32 },
        crate::Dtype::U32,
        vec![t, top_k],
        logits.device(),
        ins,
    )
}

/// Build `Prim::FastMoeCombineSigmoid` (`[T, D]`, zero intermediate `w` buffer).
pub(crate) fn try_fast_moe_combine_sigmoid(
    y: &Array,
    logits: &Array,
    idx: &Array,
    norm: bool,
    scale: f32,
) -> Result<Array> {
    let (&[t, top_k, d], &[lt, e]) = (y.shape(), logits.shape()) else {
        return Err(crate::array::invalid(format!(
            "fast_moe_combine_sigmoid: expected y [T, k, D] and logits [T, E], got {:?} and {:?}",
            y.shape(),
            logits.shape()
        )));
    };
    let ok = t > 0
        && d > 0
        && lt == t
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && y.dtype().is_float()
        && (logits.dtype() == y.dtype() || logits.dtype() == crate::Dtype::F32)
        && logits.device() == y.device()
        && idx.shape() == [t, top_k]
        && idx.dtype() == crate::Dtype::U32
        && idx.device() == y.device()
        && t.checked_mul(top_k)
            .and_then(|tk| tk.checked_mul(d))
            .is_some_and(|sz| u32::try_from(sz).is_ok());
    if !ok {
        return Err(crate::array::invalid(format!(
            "fast_moe_combine_sigmoid: y {:?} {:?}, logits {:?} {:?}, idx {:?} {:?}",
            y.shape(),
            y.dtype(),
            logits.shape(),
            logits.dtype(),
            idx.shape(),
            idx.dtype()
        )));
    }
    Array::op(
        Prim::FastMoeCombineSigmoid { norm, scale_bits: scale.to_bits() },
        y.dtype(),
        vec![t, d],
        y.device(),
        vec![y.try_contiguous()?, prep_logits_rows(logits)?, idx.try_contiguous()?],
    )
}

/// Lazy `MoeTrace.weights` graph built only when a caller explicitly requests `forward_traced_*`.
pub(super) fn lazy_v3_weights(
    logits: &Array,
    idx: &Array,
    norm: bool,
    scale: f32,
    dt: crate::Dtype,
) -> Result<Array> {
    let dev = logits.device();
    let probs = super::sigmoid(&logits.try_astype(crate::Dtype::F32)?, crate::Dtype::F32)?;
    let mut w = probs.try_gather_last(idx)?;
    if norm {
        let eps = Array::from_slice(&[1e-20f32], &[1], dev)?;
        let denom = w.try_sum_axes(&[-1], true)?.try_binary(&eps, crate::BinaryOp::Add)?;
        w = w.try_binary(&denom, crate::BinaryOp::Div)?;
    }
    if scale != 1.0 {
        let sc = Array::from_slice(&[scale], &[1], dev)?;
        w = w.try_binary(&sc, crate::BinaryOp::Mul)?;
    }
    w.try_astype(dt)
}

/// Encode `Prim::FastMoeRouteV3TopK` on GPU via `t1_moe_route_v3_topk_<lt>`.
pub(crate) fn encode_route_v3_topk_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    k: u32,
    _node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let logits = &inputs[0];
    let &[t, e] = logits.shape() else {
        return Err(Error::Internal("FastMoeRouteV3TopK requires 2-D logits".into()));
    };
    if t == 0 || k == 0 {
        return Ok(0);
    }
    let l_stride = if t <= 1 { e } else { logits.strides()[0] as usize };
    let has_bias = inputs.len() >= 2;
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(e as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&k.to_ne_bytes());
    p[12..16].copy_from_slice(&(l_stride as u32).to_ne_bytes());
    p[16..20].copy_from_slice(&u32::from(has_bias).to_ne_bytes());
    let pso = ctx.pipeline(&format!("t1_moe_route_v3_topk_{}", logits.dtype().name()))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), logits.offset() * logits.dtype().size());
    if has_bias {
        enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * inputs[1].dtype().size());
    } else {
        enc.set_buffer(1, ins[0].buffer(), 0);
    }
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p);
    enc.dispatch_threadgroups(MTLSize::x(t.div_ceil(4)), MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastMoeCombineSigmoid` on GPU via `t1_moe_combine_sigmoid_<lt>_<dt>`.
pub(crate) fn encode_combine_sigmoid_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    (norm, scale_bits): (bool, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (y, logits, idx) = (&inputs[0], &inputs[1], &inputs[2]);
    let (&[t, top_k, d], &[_, e]) = (y.shape(), logits.shape()) else {
        return Err(Error::Internal("FastMoeCombineSigmoid invalid input shapes".into()));
    };
    if t == 0 || d == 0 {
        return Ok(0);
    }
    let l_stride = if t <= 1 { e } else { logits.strides()[0] as usize };
    let has_scale = f32::from_bits(scale_bits) != 1.0f32;
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
    p[12..16].copy_from_slice(&(e as u32).to_ne_bytes());
    p[16..20].copy_from_slice(&(l_stride as u32).to_ne_bytes());
    p[20..24].copy_from_slice(&u32::from(norm).to_ne_bytes());
    p[24..28].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
    p[28..32].copy_from_slice(&scale_bits.to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_moe_combine_sigmoid_{}_{}",
        logits.dtype().name(),
        node.dtype().name()
    ))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), y.offset() * y.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), logits.offset() * logits.dtype().size());
    enc.set_buffer(2, ins[2].buffer(), idx.offset() * idx.dtype().size());
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(256), t, 1), MTLSize::x(256));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{try_fast_moe_combine_sigmoid, try_fast_moe_route_v3_topk};
    use crate::{Array, Device, Error};

    #[test]
    fn fast_moe_v3_prims_refuse_cpu_and_autodiff_with_verbatim_strings() {
        let logits_cpu = Array::from_slice(&[0.1f32, 0.4, -0.2, 0.8], &[1, 4], Device::Cpu).unwrap();
        let bias_cpu = Array::from_slice(&[0.0f32; 4], &[4], Device::Cpu).unwrap();
        let idx_node = try_fast_moe_route_v3_topk(&logits_cpu, 2, Some(&bias_cpu)).unwrap();
        match idx_node.to_bits() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMoeRouteV3TopK is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        let y_cpu = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let idx_cpu = Array::from_indices(&[1u32, 3], &[1, 2], Device::Cpu).unwrap();
        let comb_cpu = try_fast_moe_combine_sigmoid(&y_cpu, &logits_cpu, &idx_cpu, true, 1.0).unwrap();
        match comb_cpu.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        let logits_gpu = Array::from_slice(&[0.1f32, 0.4, -0.2, 0.8], &[1, 4], Device::Gpu).unwrap();
        let y_gpu = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let idx_gpu = Array::from_indices(&[1u32, 3], &[1, 2], Device::Gpu).unwrap();
        let err_comb = crate::grad::value_and_grad(
            |p| {
                try_fast_moe_combine_sigmoid(&p[0], &logits_gpu, &idx_gpu, true, 1.0)?
                    .try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&y_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_comb, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected combine autodiff error: {err_comb:?}"
        );

        let err_route = crate::grad::value_and_grad(
            |p| {
                let idx = try_fast_moe_route_v3_topk(&p[0], 2, None)?;
                p[0].try_gather_last(&idx)?.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&logits_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_route, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected route autodiff error: {err_route:?}"
        );
    }
}
