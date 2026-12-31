//! Detached GS-CISPO sequence weights and the unified scalar-graph cotangent.

use super::{RlConfig, finite, nonfinite};
use crate::{Array, BinaryOp, CompareOp, Device, Result};
use reference::{math::exp_f32, ops, reduce::sum_row_f32};

pub(super) fn loss_and_head_seeds(
    config: &RlConfig,
    device: Device,
    lengths: &[usize],
    behavior: &[f32],
    policy: &[f32],
    advantage: &[f32],
    reference: Option<&[f32]>,
) -> Result<(f32, Vec<f32>)> {
    let n = policy.len();
    let low = ops::sub(1.0, config.gspo_eps_low);
    let high = ops::add(1.0, config.gspo_eps_high);
    let inv_n = ops::div(1.0, n as f32);
    let mut weighted = Vec::with_capacity(n);
    let mut offset = 0;
    for &count in lengths {
        let end = offset + count;
        let differences = policy[offset..end]
            .iter()
            .zip(&behavior[offset..end])
            .map(|(&p, &q)| finite(ops::sub(p, q)))
            .collect::<Result<Vec<_>>>()?;
        let mean = finite(ops::div(sum_row_f32(&differences), count as f32))?;
        let weight = exp_f32(mean).max(low).min(high);
        for &value in &advantage[offset..end] {
            weighted.push(finite(ops::mul(weight, value))?);
        }
        offset = end;
    }
    let policy = Array::from_slice(policy, &[n], device)?;
    let weighted = Array::from_slice(&weighted, &[n], device)?;
    let inv = Array::scalar(inv_n, device)?;
    let reference = reference
        .map(|values| Array::from_slice(values, &[n], device))
        .transpose()?;
    let (outputs, grads) = crate::grad::vjp(
        |inputs| {
            let p = weighted.try_binary(&inputs[0], BinaryOp::Mul)?.try_neg()?;
            let terms = match &reference {
                Some(reference) => {
                    let x = reference.try_binary(&inputs[0], BinaryOp::Sub)?;
                    let kl = k3(&x)?;
                    let beta = Array::scalar(config.beta_kl, device)?;
                    p.try_binary(&beta.try_binary(&kl, BinaryOp::Mul)?, BinaryOp::Add)?
                }
                None => p,
            };
            Ok(vec![terms.try_sum(-1)?.try_binary(&inv, BinaryOp::Mul)?])
        },
        &[policy],
        &[Array::scalar(1.0, device)?],
    )?;
    let loss = outputs.first().ok_or_else(nonfinite)?;
    let g_nll = grads.first().ok_or_else(nonfinite)?.try_neg()?;
    crate::eval(&[loss, &g_nll])?;
    let loss = finite(crate::lora::scalar_value(loss)?)?;
    let seeds = g_nll.to_vec()?;
    if seeds.iter().any(|x| !x.is_finite()) {
        return Err(nonfinite());
    }
    Ok((loss, seeds))
}

fn k3(x: &Array) -> Result<Array> {
    let scalar = |value: f32| Array::scalar(value, x.device());
    let zero = scalar(0.0)?;
    let one = scalar(1.0)?;
    let small = x.try_abs()?.try_compare(&scalar(0.125)?, CompareOp::Le)?;
    let poly_x = Array::try_where(&small, x, &zero)?;
    let exp_x = Array::try_where(&small, &zero, x)?;
    let mut poly = scalar(ops::div(1.0, 40320.0))?;
    for factorial in [5040.0, 720.0, 120.0, 24.0, 6.0, 2.0] {
        poly = poly
            .try_binary(&poly_x, BinaryOp::Mul)?
            .try_binary(&scalar(ops::div(1.0, factorial))?, BinaryOp::Add)?;
    }
    let approx = poly_x
        .try_binary(&poly_x, BinaryOp::Mul)?
        .try_binary(&poly, BinaryOp::Mul)?;
    let direct = exp_x
        .try_exp()?
        .try_binary(&one, BinaryOp::Sub)?
        .try_binary(&exp_x, BinaryOp::Sub)?;
    Array::try_where(&small, &approx, &direct)
}

#[doc(hidden)]
pub mod test_support;
