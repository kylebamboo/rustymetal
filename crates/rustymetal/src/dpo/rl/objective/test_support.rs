//! Independent T2 scalar oracles for the training integration test.

mod replay;

use super::{k3, loss_and_head_seeds};
use crate::dpo::rl::{RewardRequest, RewardResponse, RlConfig, advantage};
use crate::{Array, Device, Error, Result};
use reference::{math::exp_f32, ops, reduce::sum_row_f32};

pub use replay::{check_exact_mismatch, check_tempered_head, score_sampled_actions};

const FACTORIALS: [f32; 7] = [40_320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0];

fn series(x: f32) -> f32 {
    if x.abs() > 0.125 {
        return ops::sub(ops::sub(exp_f32(x), 1.0), x);
    }
    let mut p = 0.0;
    for n in FACTORIALS {
        p = ops::add(ops::mul(p, x), ops::div(1.0, n));
    }
    ops::mul(ops::mul(x, x), p)
}

/// Reverse the rounded scalar graph. Horner's x edges are accumulated from the last
/// multiply to the first, followed by the two edges of x*x.
fn series_pullback(x: f32, seed: f32) -> f32 {
    if x.abs() > 0.125 {
        return ops::add(-seed, ops::mul(seed, exp_f32(x)));
    }
    let mut coefficients = [0.0; FACTORIALS.len()];
    for (i, n) in FACTORIALS.into_iter().enumerate() {
        let prev = if i == 0 { 0.0 } else { coefficients[i - 1] };
        coefficients[i] = ops::add(ops::mul(prev, x), ops::div(1.0, n));
    }
    let mut dp = ops::mul(seed, ops::mul(x, x));
    let mut dx = 0.0;
    for p in coefficients[..6].iter().rev() {
        dx = ops::add(dx, ops::mul(dp, *p));
        dp = ops::mul(dp, x);
    }
    let square_edge = ops::mul(ops::mul(seed, coefficients[6]), x);
    ops::add(ops::add(dx, square_edge), square_edge)
}

fn frozen_loss(policy: &[f32], weighted: &[f32], reference: Option<&[f32]>, beta: f32) -> f32 {
    let mut terms = Vec::new();
    for (i, (&p, &a)) in policy.iter().zip(weighted).enumerate() {
        let term = -ops::mul(a, p);
        terms.push(reference.map_or(term, |r| {
            ops::add(term, ops::mul(beta, series(ops::sub(r[i], p))))
        }));
    }
    ops::mul(sum_row_f32(&terms), ops::div(1.0, policy.len() as f32))
}

pub fn check(device: Device) -> Result<Vec<u32>> {
    let small = 2.0_f32.powi(-12);
    let edge = 0.125_f32;
    let below = f32::from_bits(edge.to_bits() - 1);
    let above = f32::from_bits(edge.to_bits() + 1);
    let values = [
        -edge, -below, -above, -small, 0.0, small, below, edge, above, -90.0, 9.0,
    ];
    let x = Array::from_slice(&values, &[values.len()], device)?;
    let mut bits = k3(&x)?.to_bits()?;
    let expected: Vec<_> = values.into_iter().map(series).map(f32::to_bits).collect();
    if bits != expected {
        return Err(Error::Internal(
            "k3 differs from the T2 scalar oracle".into(),
        ));
    }

    let cfg = RlConfig {
        gspo_eps_low: 0.25,
        gspo_eps_high: 0.5,
        ..RlConfig::default()
    };
    let lengths = [1, 2, 2];
    let behavior = [-3.0, -3.0, -2.0, -5.0, -3.0];
    let policy = [-1.0, -5.0, -5.0, -4.0, -4.0];
    let advantage = [0.5, 0.25, -0.5, 0.375, -0.625];
    // Ratios are [2], [-2,-3], [+1,-1]. The two mixed actions share weight 1.0.
    let weights = [1.5, 0.75, 0.75, 1.0, 1.0];
    let weighted = std::array::from_fn::<_, 5, _>(|i| ops::mul(weights[i], advantage[i]));
    let (loss, seeds) =
        loss_and_head_seeds(&cfg, device, &lengths, &behavior, &policy, &advantage, None)?;
    let inv_n = ops::div(1.0, policy.len() as f32);
    let expected = weighted.map(|a| ops::mul(inv_n, a).to_bits());
    if loss.to_bits() != frozen_loss(&policy, &weighted, None, 0.0).to_bits()
        || seeds.iter().map(|value| value.to_bits()).ne(expected)
    {
        return Err(Error::Internal(
            "GS-CISPO clip or cotangent differs from the T2 scalar oracle".into(),
        ));
    }

    let cfg = RlConfig {
        beta_kl: 0.125,
        ..cfg
    };
    let reference = [-1.0 + small, -4.75, -5.0625, -3.9375, -4.25];
    let (loss_kl, seeds_kl) = loss_and_head_seeds(
        &cfg,
        device,
        &lengths,
        &behavior,
        &policy,
        &advantage,
        Some(&reference),
    )?;
    let expected_kl = std::array::from_fn::<_, 5, _>(|i| {
        let x = ops::sub(reference[i], policy[i]);
        let dkl = series_pullback(x, ops::mul(inv_n, cfg.beta_kl));
        (-ops::add(-dkl, ops::mul(-inv_n, weighted[i]))).to_bits()
    });
    if loss_kl.to_bits() != frozen_loss(&policy, &weighted, Some(&reference), cfg.beta_kl).to_bits()
        || seeds_kl.iter().map(|seed| seed.to_bits()).ne(expected_kl)
    {
        return Err(Error::Internal(format!(
            "GS-CISPO k3 loss or cotangent differs from the T2 scalar oracle: got {:?}, expected {expected_kl:?}",
            seeds_kl
                .iter()
                .map(|seed| seed.to_bits())
                .collect::<Vec<_>>()
        )));
    }

    // Keep the detached weights and reference fixed for this directional slope.
    let h = 1.0 / 1024.0;
    let direction = [0.5, -1.0, 0.25, 1.0, -0.5];
    let eval = |s| {
        let shifted =
            std::array::from_fn::<_, 5, _>(|i| ops::add(policy[i], ops::mul(s, direction[i])));
        frozen_loss(&shifted, &weighted, Some(&reference), cfg.beta_kl)
    };
    let slope = ops::div(ops::sub(eval(h), eval(-h)), ops::add(h, h));
    let analytic = sum_row_f32(&std::array::from_fn::<_, 5, _>(|i| {
        ops::mul(-seeds_kl[i], direction[i])
    }));
    if ops::sub(analytic, slope).abs() > ops::mul(h, slope.abs().max(1.0)) {
        return Err(Error::Internal(format!(
            "GS-CISPO directional slope {analytic} differs from central difference {slope}"
        )));
    }
    if loss_and_head_seeds(
        &cfg,
        device,
        &lengths,
        &behavior,
        &policy,
        &advantage,
        Some(&[99.0; 5]),
    )
    .is_ok()
    {
        return Err(Error::Internal("GS-CISPO accepted overflowing k3".into()));
    }
    bits.extend([loss.to_bits(), loss_kl.to_bits()]);
    bits.extend(seeds.into_iter().chain(seeds_kl).map(f32::to_bits));
    Ok(bits)
}

pub fn packed_advantages(
    config: &RlConfig,
    request: &RewardRequest,
    mut response: RewardResponse,
) -> Result<Option<Vec<f32>>> {
    response.validate(request, &config.component_weights)?;
    advantage::advantages(config, request, &response)
}

/// Independent follow-up objective using the supplied behavior logps as the frozen baseline.
pub fn followup_loss(
    config: &RlConfig,
    lengths: &[usize],
    behavior: &[f32],
    policy: &[f32],
    advantages: &[f32],
    reference: &[f32],
) -> (f32, bool) {
    let mut weighted = Vec::new();
    let mut offset = 0;
    let mut clipped = false;
    for &n in lengths {
        let end = offset + n;
        let differences = (offset..end)
            .map(|i| ops::sub(policy[i], behavior[i]))
            .collect::<Vec<_>>();
        let ratio = exp_f32(ops::div(sum_row_f32(&differences), n as f32));
        let weight = ratio.clamp(
            ops::sub(1.0, config.gspo_eps_low),
            ops::add(1.0, config.gspo_eps_high),
        );
        clipped |= weight != ratio;
        weighted.extend(advantages[offset..end].iter().map(|&a| ops::mul(weight, a)));
        offset = end;
    }
    (
        frozen_loss(policy, &weighted, Some(reference), config.beta_kl),
        clipped,
    )
}
