//! Exact DeepSeek V4.1 router and expert activation.

use super::{V3RoutingConfig, route_v3::route_scored};
use crate::{Array, BinaryOp, Dtype, Result};

pub(crate) fn sqrtsoftplus(logits: &Array) -> Result<Array> {
    let x = logits.try_astype(Dtype::F32)?;
    let one = Array::scalar(1.0, x.device())?;
    let log = one
        .try_binary(&x.try_abs()?.try_neg()?.try_exp()?, BinaryOp::Add)?
        .try_log()?;
    x.try_relu()?.try_binary(&log, BinaryOp::Add)?.try_sqrt()
}

pub(crate) fn route(
    logits: &Array,
    k: usize,
    normalize: bool,
    cfg: &V3RoutingConfig,
    bias: &Array,
    dt: Dtype,
) -> Result<(Array, Array)> {
    route_scored(&sqrtsoftplus(logits)?, k, normalize && k > 1, cfg, Some(bias), dt)
}

pub(crate) fn swiglu(gate: &Array, up: &Array, limit: f32) -> Result<Array> {
    if limit <= 1e-6 {
        return Array::try_swiglu(gate, up);
    }
    let dtype = gate.dtype();
    let dev = gate.device();
    let hi = Array::scalar(limit, dev)?;
    let lo = Array::scalar(-limit, dev)?;
    let g = gate.try_astype(Dtype::F32)?.try_minimum(&hi)?;
    let u = up.try_astype(Dtype::F32)?.try_minimum(&hi)?.try_maximum(&lo)?;
    let denom = Array::scalar(1.0, dev)?.try_binary(&g.try_neg()?.try_exp()?, BinaryOp::Add)?;
    g.try_binary(&denom, BinaryOp::Div)?
        .try_binary(&u, BinaryOp::Mul)?
        .try_astype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use reference::elementwise::{BinaryOp as RefBinary, binary_f32};
    use reference::math::{exp_f32, log_f32};
    use reference::ops::{add, div, mul, sqrt};

    #[test]
    fn deepseek41_sqrtsoftplus_and_swiglu_clamp_match_scalar_reference() -> Result<()> {
        let logits = [-120.0f32, -10.0, -0.0, 0.5, 10.0, 100.0];
        let up = [-15.0f32, 18.0, 0.5, 3.0, -100.0, 50.0];
        let score_bits = logits.map(|x| {
            let positive = binary_f32(RefBinary::Maximum, x, 0.0);
            sqrt(add(positive, log_f32(add(1.0, exp_f32(-x.abs()))))).to_bits()
        });
        let clamp_bits: Vec<u32> = logits
            .into_iter()
            .zip(up)
            .map(|(g, u)| {
                let g = g.min(10.0);
                let u = u.clamp(-10.0, 10.0);
                mul(div(g, add(1.0, exp_f32(-g))), u).to_bits()
            })
            .collect();
        for dev in [Device::Cpu, Device::Gpu] {
            let x = Array::from_slice(&logits, &[1, 6], dev)?;
            let u = Array::from_slice(&up, &[1, 6], dev)?;
            assert_eq!(sqrtsoftplus(&x)?.to_bits()?, score_bits);
            assert_eq!(swiglu(&x, &u, 10.0)?.to_bits()?, clamp_bits);
            let unclamped = Array::try_swiglu(&x, &u)?;
            assert_eq!(swiglu(&x, &u, 1e-6)?.to_bits()?, unclamped.to_bits()?);
        }
        Ok(())
    }

    #[test]
    fn deepseek41_router_bias_selects_but_does_not_weight_and_k_one_is_unnormalized() -> Result<()> {
        for dev in [Device::Cpu, Device::Gpu] {
            let x = Array::from_slice(&[-2.0, 0.0, 2.0, 4.0], &[1, 4], dev)?;
            let b = Array::from_slice(&[6.0, 5.0, 0.0, 0.0], &[4], dev)?;
            let cfg = V3RoutingConfig {
                n_group: 2,
                topk_group: 1,
                ..Default::default()
            };
            let raw = sqrtsoftplus(&x)?.to_vec()?;
            let (ids, w) = route(&x, 2, true, &cfg, &b, Dtype::F32)?;
            let sum = add(add(raw[0], raw[1]), 1e-20);
            assert_eq!(ids.to_bits()?, [0, 1]);
            assert_eq!(w.to_bits()?, [div(raw[0], sum).to_bits(), div(raw[1], sum).to_bits()]);
            let (ids, w) = route(&x, 1, true, &cfg, &b, Dtype::F32)?;
            assert_eq!(ids.to_bits()?, [0]);
            assert_eq!(w.to_bits()?, [raw[0].to_bits()]);
        }
        Ok(())
    }
}
