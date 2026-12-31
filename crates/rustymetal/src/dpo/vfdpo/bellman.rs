//! Detached value targets and one-prefix-at-a-time policy VJPs.

use super::rollout::{Trajectory, emit};
use super::{RolloutSchedule, VfdpoRolloutSpec, VfdpoStepMetrics, exact_logits, invalid_rollout};
use crate::dpo::loss::DetachedRefGuard;
use crate::grad::{vjp, without_tracing};
use crate::lora::{Trainable, scalar_value, score_online_row, selected_logit};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Device, Error, Result};
use reference::{ops, reduce::sum_row_f32};

struct LearnerRow {
    selected: f32,
    lse: f32,
    logp: f32,
}

pub(in crate::dpo) struct OnlineUpdate {
    pub loss: f32,
    pub grads: Vec<Array>,
    pub metrics: VfdpoStepMetrics,
}

fn finite(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid_rollout())
    }
}

fn learner(
    trajectories: &[Trajectory],
    t: f32,
    project: impl Fn(&[u32]) -> Result<Array>,
) -> Result<Vec<Vec<LearnerRow>>> {
    trajectories
        .iter()
        .map(|trajectory| {
            trajectory
                .rows()
                .map(|(prefix, token, _)| {
                    let row = score_online_row(&project(prefix)?, token, t)?;
                    crate::eval(&[&row.selected, &row.lse, &row.logp, &row.max_abs])?;
                    finite(scalar_value(&row.max_abs)?)?;
                    Ok(LearnerRow {
                        selected: finite(scalar_value(&row.selected)?)?,
                        lse: finite(scalar_value(&row.lse)?)?,
                        logp: finite(scalar_value(&row.logp)?)?,
                    })
                })
                .collect()
        })
        .collect()
}

fn reference_logps(model: &mut LlamaModel, trajectories: &[Trajectory]) -> Result<Vec<f32>> {
    let _clear_override = crate::lora::clear_adapter_override();
    let guard = DetachedRefGuard::enter_online(model)?;
    trajectories
        .iter()
        .flat_map(Trajectory::rows)
        .map(|(prefix, token, _)| {
            let row = score_online_row(&exact_logits(guard.model, prefix)?, token, 1.0)?;
            crate::eval(&[&row.logp, &row.max_abs])?;
            finite(scalar_value(&row.max_abs)?)?;
            finite(scalar_value(&row.logp)?)
        })
        .collect()
}

fn drift(
    spec: &VfdpoRolloutSpec,
    logps: impl Iterator<Item = (f32, f32)>,
    inv_n: f32,
) -> Result<VfdpoStepMetrics> {
    let exact = spec.schedule == RolloutSchedule::Exact;
    let parity =
        || Error::InvalidArgument("dpo-train: Exact rollout log-probability parity failed".into());
    let mut differences = Vec::new();
    for (logp_q, logp_init) in logps {
        let d = finite(ops::sub(logp_q, logp_init))?;
        if exact && logp_q.to_bits() != logp_init.to_bits() {
            return Err(parity());
        }
        differences.push(d);
    }
    let n = differences.len();
    if n == 0 {
        return Err(invalid_rollout());
    }
    let mean = finite(ops::mul(sum_row_f32(&differences), inv_n))?;
    for d in &mut differences {
        *d = d.abs();
    }
    differences.sort_unstable_by(f32::total_cmp);
    let p99 = differences[n - n / 100 - 1];
    if exact && (mean.to_bits() != 0 || p99.to_bits() != 0) {
        return Err(parity());
    }
    Ok(VfdpoStepMetrics {
        kl_t1_t2_est: mean,
        p99_abs_logp_drift: p99,
        n,
        temperature: spec.temperature(),
        schedule: spec.schedule,
    })
}

fn bellman(
    beta: f32,
    alpha: f32,
    inv_n: f32,
    rows: &[Vec<LearnerRow>],
    refs: &[f32],
) -> Result<(f32, Vec<f32>)> {
    let mut penalty = Vec::with_capacity(refs.len());
    let mut seeds = Vec::with_capacity(refs.len());
    let g = ops::mul(alpha, inv_n);
    let mut refs = refs.iter().copied();
    for slot in rows {
        for (h, row) in slot.iter().enumerate() {
            let q = finite(ops::mul(beta, row.selected))?;
            let r = finite(ops::mul(beta, refs.next().ok_or_else(invalid_rollout)?))?;
            let v = finite(slot.get(h + 1).map_or(0.0, |next| ops::mul(beta, next.lse)))?;
            let e = finite(ops::sub(ops::sub(q, r), v))?;
            penalty.push(finite(ops::mul(e, e))?);
            let ge = ops::mul(g, e);
            seeds.push(finite(ops::mul(ops::add(ge, ge), beta))?);
        }
    }
    let online = finite(ops::mul(sum_row_f32(&penalty), inv_n))?;
    Ok((finite(ops::mul(alpha, online))?, seeds))
}

fn online_grads(
    leaves: &[Array],
    device: Device,
    trajectories: &[Trajectory],
    seeds: Vec<f32>,
    project: impl Fn(&[u32]) -> Result<Array>,
) -> Result<Vec<Array>> {
    let mut total: Option<Vec<Array>> = None;
    for ((prefix, token, _), seed) in trajectories.iter().flat_map(Trajectory::rows).zip(seeds) {
        let seed = Array::scalar(seed, device)?;
        let (_, grads) = vjp(
            |_| Ok(vec![selected_logit(&project(prefix)?, token)?]),
            leaves,
            &[seed],
        )?;
        let next = if let Some(prev) = total {
            prev.iter()
                .zip(grads)
                .map(|(a, b)| a.try_binary(&b, BinaryOp::Add))
                .collect::<Result<Vec<_>>>()?
        } else {
            grads
        };
        crate::eval(&next.iter().rev().collect::<Vec<_>>())?;
        total = Some(next);
    }
    total.ok_or_else(invalid_rollout)
}

pub(in crate::dpo) fn online_update(
    model: &mut LlamaModel,
    trainable: &Trainable,
    spec: &VfdpoRolloutSpec,
    beta: f32,
    prompts: &[&[u32]],
    step: u32,
    should_cancel: impl FnMut(u32, u32) -> bool,
) -> Result<OnlineUpdate> {
    let _dropout_off = crate::lora::dropout_eval_guard();
    let _clear_override = crate::lora::clear_adapter_override();
    let trajectories = emit(model, spec, prompts, step, should_cancel)?;
    if trajectories.len() != spec.per_step as usize
        || trajectories.iter().any(|slot| !slot.is_complete(spec))
    {
        return Err(invalid_rollout());
    }
    let n = trajectories.iter().map(Trajectory::len).sum::<usize>();
    let inv_n = ops::div(1.0, n as f32);
    let learner = without_tracing(|| learner(&trajectories, spec.temperature(), |prefix| exact_logits(model, prefix)))?;
    let logps = trajectories
        .iter()
        .flat_map(Trajectory::rows)
        .zip(learner.iter().flatten())
        .map(|((_, _, logp_q), row)| (logp_q, row.logp));
    let metrics = drift(spec, logps, inv_n)?;
    let refs = without_tracing(|| reference_logps(model, &trajectories))?;
    let (loss, seeds) = bellman(beta, spec.alpha(), inv_n, &learner, &refs)?;
    let grads = online_grads(
        &trainable.leaves, model.device, &trajectories, seeds, |prefix| exact_logits(model, prefix),
    )?;
    Ok(OnlineUpdate {
        loss,
        grads,
        metrics,
    })
}

pub mod test_support;
