use super::*;
use crate::grad::vjp;
use crate::{Device, Dtype};

fn exact_spec() -> VfdpoRolloutSpec {
    VfdpoRolloutSpec {
        alpha_bits: 0.25_f32.to_bits(),
        per_step: 2,
        max_tokens: 3,
        temp_bits: 0.75_f32.to_bits(),
        schedule: RolloutSchedule::Exact,
        stop_ids: vec![0],
        seed: 17,
        fast_schedule_id: None,
    }
}

#[test]
fn vfdpo_exact_killer_direct_gather_and_stale_logp() -> Result<()> {
    let spec = exact_spec();
    let mut expected = None;
    for dev in [Device::Cpu, Device::Gpu] {
        let large = 16_777_216.0_f32;
        let row = Array::from_slice(&[large; 2], &[1, 2], dev)?
            .try_astype(Dtype::BF16)?
            .try_astype(Dtype::F32)?;
        let sampled =
            crate::lora::sample_shifted_row(&row, spec.temperature(), spec.seed, 2, 1, 0)?;
        let score = score_online_row(&row, sampled.0, spec.temperature())?;
        let unit = score_online_row(&row, sampled.0, 1.0)?;
        let z = scalar_value(&score.selected)?;
        let lse = scalar_value(&unit.lse)?;
        let unit_logp = scalar_value(&unit.logp)?;
        let logp = scalar_value(&score.logp)?;
        assert_eq!(z.to_bits(), large.to_bits());
        assert_eq!(lse.to_bits(), large.to_bits());
        assert_ne!(ops::add(unit_logp, lse).to_bits(), z.to_bits());
        let metrics = drift(&spec, [(sampled.1, logp)].into_iter(), 1.0)?;
        assert_eq!(
            (
                metrics.kl_t1_t2_est.to_bits(),
                metrics.p99_abs_logp_drift.to_bits()
            ),
            (0, 0)
        );

        let row = Array::from_slice(&[1.0, -1.0], &[1, 2], dev)?;
        let (token, q) =
            crate::lora::sample_shifted_row(&row, spec.temperature(), spec.seed, 2, 1, 1)?;
        let unit_logp = scalar_value(&score_online_row(&row, token, 1.0)?.logp)?;
        assert!(
            matches!(drift(&spec, [(q, unit_logp)].into_iter(), 1.0), Err(Error::InvalidArgument(s))
            if s == "dpo-train: Exact rollout log-probability parity failed")
        );
        assert!(
            matches!(drift(&spec, [(q, f32::NAN)].into_iter(), 1.0), Err(Error::InvalidArgument(s))
            if s == "dpo-train: non-finite or empty vfDPO rollout")
        );
        let bits = (
            sampled.0,
            z.to_bits(),
            lse.to_bits(),
            logp.to_bits(),
            token,
            q.to_bits(),
        );
        if let Some(expected) = expected {
            assert_eq!(bits, expected);
        }
        expected = Some(bits);
    }
    Ok(())
}

#[test]
fn vfdpo_exact_killer_terminal_and_frozen_bootstrap_slope() -> Result<()> {
    let rows = |z, next| {
        vec![
            vec![
                LearnerRow {
                    selected: z,
                    lse: 1.0,
                    logp: -1.0,
                },
                LearnerRow {
                    selected: 3.0,
                    lse: next,
                    logp: -1.0,
                },
            ],
            vec![LearnerRow {
                selected: 2.0,
                lse: 99.0,
                logp: -1.0,
            }],
        ]
    };
    let (beta, alpha) = (0.5, 0.25);
    let inv_n = ops::div(1.0, 3.0);
    let refs = [-2.0, -1.0, -3.0];
    let (loss, seeds) = bellman(beta, alpha, inv_n, &rows(1.0, 0.5), &refs)?;
    let residuals = [1.25, 2.0, 2.5_f32];
    let squares = residuals.map(|e| ops::mul(e, e));
    assert_eq!(
        loss.to_bits(),
        ops::mul(alpha, ops::mul(sum_row_f32(&squares), inv_n)).to_bits()
    );
    let expected = residuals.map(|e| {
        let ge = ops::mul(ops::mul(alpha, inv_n), e);
        ops::mul(ops::add(ge, ge), beta).to_bits()
    });
    assert_eq!(
        seeds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected
    );
    let h = 1.0 / 1024.0;
    let (plus, _) = bellman(beta, alpha, inv_n, &rows(ops::add(1.0, h), 0.5), &refs)?;
    let (minus, _) = bellman(beta, alpha, inv_n, &rows(ops::sub(1.0, h), 0.5), &refs)?;
    let slope = ops::div(ops::sub(plus, minus), ops::mul(2.0, h));
    assert!((slope - seeds[0]).abs() <= h * slope.abs().max(1.0));

    let dev = Device::Cpu;
    let current = Array::from_slice(&[1.0, -1.0], &[1, 2], dev)?;
    let successor_shift = Array::scalar(0.5, dev)?;
    let seed = Array::scalar(seeds[0], dev)?;
    let (_outputs, grads) = vjp(
        |p| {
            let shifted = p[0].try_binary(&p[1], BinaryOp::Add)?;
            // The online learner consumes successor LSE as a host scalar before replay.
            let _unused_successor = score_online_row(&shifted, 0, 1.0)?.lse;
            Ok(vec![selected_logit(&p[0], 0)?])
        },
        &[current, successor_shift],
        &[seed],
    )?;
    assert_eq!(grads[0].to_bits()?, [expected[0], 0]);
    assert_eq!(grads[1].to_bits()?, [0]);
    Ok(())
}
