//! Scripted fixtures for the train_suite killer, sharing the production projection and replay seams.

use super::{bellman, drift, learner, online_grads};
use crate::dpo::vfdpo::rollout::emit_slot;
use crate::dpo::{RolloutSchedule, VfdpoRolloutSpec};
use crate::random::{Key, categorical};
use crate::{Array, Device, Dtype, Error, Result};
use reference::ops;
use std::cell::Cell;

thread_local! {
    static SAMPLE_TEMPERATURE: Cell<Option<f32>> = const { Cell::new(None) };
}

pub(in crate::dpo::vfdpo) fn sample_temperature(temperature: f32) -> f32 {
    SAMPLE_TEMPERATURE.with(|cell| cell.get().unwrap_or(temperature))
}

/// Run an Exact trainer step with the sampler deliberately using a different temperature.
pub fn with_mismatched_sample_temperature<T>(temperature: f32, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<f32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SAMPLE_TEMPERATURE.set(self.0);
        }
    }
    let _restore = Restore(SAMPLE_TEMPERATURE.replace(Some(temperature)));
    f()
}

/// Capture emitted token IDs and log-probability bits from the production rollout.
#[cfg(target_os = "macos")]
pub fn emitted_token_logp_bits(
    model: &mut crate::nn::LlamaModel,
    spec: &VfdpoRolloutSpec,
    prompts: &[&[u32]],
) -> Result<Vec<Vec<(u32, u32)>>> {
    let trajectories = crate::dpo::vfdpo::rollout::emit(model, spec, prompts, 0, |_, _| false)?;
    Ok(trajectories
        .iter()
        .map(|slot| {
            slot.rows()
                .map(|(_, token, logp)| (token, logp.to_bits()))
                .collect()
        })
        .collect())
}

fn exact_spec() -> VfdpoRolloutSpec {
    VfdpoRolloutSpec {
        alpha_bits: 0.25_f32.to_bits(),
        per_step: 2,
        max_tokens: 2,
        temp_bits: 0.75_f32.to_bits(),
        schedule: RolloutSchedule::Exact,
        stop_ids: Vec::new(),
        seed: 17,
        fast_schedule_id: None,
    }
}

fn large_row(device: Device) -> Result<()> {
    let spec = VfdpoRolloutSpec {
        max_tokens: 1,
        seed: 16,
        ..exact_spec()
    };
    let large = 16_777_216.0_f32;
    let row = Array::from_slice(&[large; 2], &[1, 2], device)?
        .try_astype(Dtype::BF16)?
        .try_astype(Dtype::F32)?;
    let scaled = Array::from_slice(&[ops::div(large, spec.temperature()); 2], &[1, 2], device)?;
    let zeros = Array::from_slice(&[0.0; 2], &[1, 2], device)?;
    let key = Key::new(spec.seed)
        .fold_in(0x56464450)
        .fold_in(2)
        .fold_in(1)
        .fold_in(0);
    // For this key, adding Gumbels to the unshifted logits rounds to a tie.
    // Shifting first preserves the ordering and selects ID 1.
    assert_eq!(categorical(&zeros, key)?.to_bits()?, [1]);
    assert_eq!(categorical(&scaled, key)?.to_bits()?, [0]);
    let trajectory = emit_slot(
        &spec,
        spec.temperature(),
        &[0],
        2,
        1,
        &mut |_, _| false,
        &mut |_, _| Ok(row.clone()),
    )?;
    let (prefix, token, logp_q) = trajectory
        .rows()
        .next()
        .ok_or_else(|| Error::Internal("missing scripted large-logit emission".into()))?;
    assert_eq!((prefix, token), (&[0][..], 1));

    let scored = learner(&[trajectory], spec.temperature(), |_| Ok(row.clone()))?;
    let scored = &scored[0][0];
    let unit = crate::lora::score_online_row(&row, token, 1.0)?;
    let unit_logp = crate::lora::scalar_value(&unit.logp)?;
    assert_eq!(scored.selected.to_bits(), large.to_bits());
    assert_eq!(scored.lse.to_bits(), large.to_bits());
    assert_ne!(ops::add(unit_logp, scored.lse).to_bits(), large.to_bits());
    let expected_logp = ops::sub(0.0, reference::math::log_f32(2.0));
    assert_eq!(logp_q.to_bits(), expected_logp.to_bits());
    assert_eq!(unit_logp.to_bits(), expected_logp.to_bits());
    let metrics = drift(&spec, [(logp_q, scored.logp)].into_iter(), 1.0)?;
    assert_eq!(
        (
            metrics.kl_t1_t2_est.to_bits(),
            metrics.p99_abs_logp_drift.to_bits()
        ),
        (0, 0)
    );
    assert!(matches!(
        drift(&spec, [(logp_q, f32::NAN)].into_iter(), 1.0),
        Err(Error::InvalidArgument(s)) if s == "dpo-train: non-finite or empty vfDPO rollout"
    ));
    Ok(())
}

fn frozen_bootstrap_replay(device: Device) -> Result<()> {
    let spec = exact_spec();
    let current = Array::from_slice(&[1.0, 1.0], &[1, 2], device)?;
    let successor = Array::from_slice(&[-0.5, -0.5], &[1, 2], device)?;
    let project = |prefix: &[u32]| {
        Ok(if prefix.len() == 1 {
            current.clone()
        } else {
            successor.clone()
        })
    };
    let trajectory = emit_slot(
        &spec,
        spec.temperature(),
        &[0],
        0,
        0,
        &mut |_, _| false,
        &mut |prefix, _| project(prefix),
    )?;
    let token = trajectory
        .rows()
        .next()
        .map(|(_, token, _)| token as usize)
        .ok_or_else(|| Error::Internal("missing scripted bootstrap emission".into()))?;
    assert_eq!(trajectory.len(), 2);

    let trajectories = [trajectory];
    let mut rows = learner(&trajectories, spec.temperature(), project)?;
    let (beta, alpha, inv_n) = (0.5, spec.alpha(), 0.5);
    let refs = [-2.0, -0.5];
    let bootstrap = rows[0][1].lse;
    let residual = ops::sub(1.5, ops::mul(beta, bootstrap));
    let ge = ops::mul(ops::mul(alpha, inv_n), residual);
    let expected_seed = ops::mul(ops::add(ge, ge), beta);
    let (loss, seeds) = bellman(beta, alpha, inv_n, &rows, &refs)?;
    assert_eq!(
        loss.to_bits(),
        ops::mul(alpha, ops::mul(ops::mul(residual, residual), inv_n)).to_bits()
    );
    assert_eq!(
        [seeds[0].to_bits(), seeds[1].to_bits()],
        [expected_seed.to_bits(), 0]
    );
    let grads = online_grads(
        &[current.clone(), successor.clone()],
        device,
        &trajectories,
        seeds,
        project,
    )?;
    let mut expected = [0; 2];
    expected[token] = expected_seed.to_bits();
    assert_eq!(grads[0].to_bits()?, expected);
    assert_eq!(grads[1].to_bits()?, [0, 0]);

    let h = 1.0 / 1024.0;
    rows[0][0].selected = ops::add(1.0, h);
    let (plus, _) = bellman(beta, alpha, inv_n, &rows, &refs)?;
    rows[0][0].selected = ops::sub(1.0, h);
    let (minus, _) = bellman(beta, alpha, inv_n, &rows, &refs)?;
    let slope = ops::div(ops::sub(plus, minus), ops::mul(2.0, h));
    let replay = grads[0].to_vec()?[token];
    assert!((slope - replay).abs() <= h * slope.abs().max(1.0));
    Ok(())
}

/// Check large-logit categorical order, selected-logit gather and frozen replay on one device.
pub fn check_scripted_rows(device: Device) -> Result<()> {
    large_row(device)?;
    frozen_bootstrap_replay(device)
}
