//! Independent T2 scalar oracle for the training integration test.

use super::{k3, loss_and_head_seeds};
use crate::dpo::rl::RlConfig;
use crate::{Array, Device, Error, Result};
use reference::{math::exp_f32, ops, reduce::sum_row_f32};

pub fn check(device: Device) -> Result<Vec<u32>> {
    let small = 2.0_f32.powi(-12);
    let edge = 0.125_f32;
    let below = f32::from_bits(edge.to_bits() - 1);
    let above = f32::from_bits(edge.to_bits() + 1);
    let values = [
        -edge, -below, -above, -small, 0.0, small, below, edge, above, -90.0, 9.0,
    ];
    let x = Array::from_slice(&values, &[values.len()], device)?;
    let y = k3(&x)?.to_bits()?;
    let series = |x: f32| {
        if x.abs() > 0.125 {
            return ops::sub(ops::sub(exp_f32(x), 1.0), x);
        }
        let mut p = ops::div(1.0, 40_320.0);
        for n in [5040.0, 720.0, 120.0, 24.0, 6.0, 2.0] {
            p = ops::add(ops::mul(p, x), ops::div(1.0, n));
        }
        ops::mul(ops::mul(x, x), p)
    };
    let expected: Vec<_> = values.into_iter().map(series).map(f32::to_bits).collect();
    if y != expected {
        return Err(Error::Internal(
            "k3 differs from the T2 scalar oracle".into(),
        ));
    }
    let cfg = RlConfig {
        gspo_eps_low: 0.25,
        gspo_eps_high: 0.5,
        ..RlConfig::default()
    };
    let lengths = [1, 2];
    let behavior = [-3.0, -3.0, -2.0];
    let policy = [-1.0, -5.0, -5.0];
    let advantage = [0.5, 0.25, -0.5];
    let weights = [1.5, 0.75, 0.75];
    let (loss, seeds) =
        loss_and_head_seeds(&cfg, device, &lengths, &behavior, &policy, &advantage, None)?;
    let a: Vec<_> = weights
        .into_iter()
        .zip(advantage)
        .map(|(w, a)| ops::mul(w, a))
        .collect();
    let terms: Vec<_> = a
        .iter()
        .zip(policy)
        .map(|(&a, p)| -ops::mul(a, p))
        .collect();
    let inv_n = ops::div(1.0, 3.0);
    let expected_loss = ops::mul(sum_row_f32(&terms), inv_n);
    let expected_seeds: Vec<_> = a.iter().map(|&a| ops::mul(inv_n, a).to_bits()).collect();
    if loss.to_bits() != expected_loss.to_bits()
        || seeds.iter().map(|value| value.to_bits()).ne(expected_seeds)
    {
        return Err(Error::Internal(
            "GS-CISPO clip or cotangent differs from the T2 scalar oracle".into(),
        ));
    }
    let cfg = RlConfig {
        beta_kl: 0.125,
        ..cfg
    };
    let reference = [-1.0 + small, -5.0 + above, -5.0 - edge];
    let (loss_kl, seeds_kl) = loss_and_head_seeds(
        &cfg,
        device,
        &lengths,
        &behavior,
        &policy,
        &advantage,
        Some(&reference),
    )?;
    let mut combined = Vec::new();
    for ((p, r), term) in policy.into_iter().zip(reference).zip(terms) {
        let kl = series(ops::sub(r, p));
        combined.push(ops::add(term, ops::mul(cfg.beta_kl, kl)));
    }
    if loss_kl.to_bits() != ops::mul(sum_row_f32(&combined), inv_n).to_bits() {
        return Err(Error::Internal(
            "GS-CISPO k3 loss differs from the T2 scalar oracle".into(),
        ));
    }
    if loss_and_head_seeds(
        &cfg,
        device,
        &lengths,
        &behavior,
        &policy,
        &advantage,
        Some(&[99.0; 3]),
    )
    .is_ok()
    {
        return Err(Error::Internal("GS-CISPO accepted overflowing k3".into()));
    }
    let mut bits = y;
    bits.extend([loss.to_bits(), loss_kl.to_bits()]);
    bits.extend(seeds.into_iter().chain(seeds_kl).map(f32::to_bits));
    Ok(bits)
}
