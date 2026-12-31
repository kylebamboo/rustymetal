//! Transactional cohort training over a plain, installed adapter.

#[cfg(test)]
mod prime_tests;

use super::advantage::advantages;
use super::objective::loss_and_head_seeds;
use super::reward::check_interrupt;
use super::rollout::{self, EmittedGroup, RolloutInput, RolloutObservers, Slot, unsupported};
use super::{RewardProvider, RlConfig, RlPrompt, canonical_zero, finite, invalid};
use crate::dpo::loss::DetachedRefGuard;
use crate::lora::{self, scalar_value};
use crate::nn::LlamaModel;
use crate::optim::{AdamW, LrSchedule, grad_norm};
use crate::tokenizer::Tokenizer;
use crate::{Array, Result};
use reference::{ops, reduce::sum_row_f32};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub struct RlStepStats {
    pub completed_steps: u32,
    pub next_example_idx: usize,
    pub n: usize,
    pub temperature: f32,
    pub schedule: crate::dpo::RolloutSchedule,
    pub kl_t1_t2_est: f32,
    pub p99_abs_logp_drift: f32,
    pub attempts: u32,
    pub discards: u32,
    pub loss: Vec<f32>,
    pub grad_norm: Vec<f32>,
}

pub struct RlTrainer {
    pub(super) optimizer: AdamW,
    pub(super) config: RlConfig,
    pub(super) next_example_idx: usize,
    pub(super) loraplus_ratio: f32,
    pub(super) prm: Option<super::prime::FrozenPrm>,
    pub(super) prm_identity: Option<crate::lora::checkpoint::PrmIdentity>,
}

impl RlTrainer {
    pub fn new(
        model: &LlamaModel,
        mut config: RlConfig,
        lr: f32,
        loraplus_ratio: f32,
    ) -> Result<Self> {
        config.validate()?;
        config.gspo_eps_low = canonical_zero(config.gspo_eps_low);
        config.gspo_eps_high = canonical_zero(config.gspo_eps_high);
        config.beta_kl = canonical_zero(config.beta_kl);
        config.overlong_penalty = canonical_zero(config.overlong_penalty);
        config
            .component_weights
            .values_mut()
            .for_each(|w| *w = canonical_zero(*w));
        rollout::check_model(model, &config)?;
        let adapter = model.adapter.as_ref().ok_or_else(unsupported)?;
        let mut optimizer = AdamW::new(&adapter.params(), lr, 0.0)?;
        optimizer.set_lr_mults(adapter.param_lr_mults(loraplus_ratio)?)?;
        Ok(Self {
            optimizer,
            config,
            next_example_idx: 0,
            loraplus_ratio,
            prm: None,
            prm_identity: None,
        })
    }

    /// Attach a verified frozen PRM before the first cohort or after loading a PRIME checkpoint.
    pub fn set_prm(&mut self, prm: super::prime::FrozenPrm) -> Result<()> {
        if self.completed_steps() > 0 && self.prm_identity.is_none() {
            return Err(super::prime::PrimeError::ResumeEnable.into());
        }
        if self.prm_identity.as_ref().is_some_and(|identity| identity != prm.identity()) {
            return Err(super::prime::PrimeError::ResumeIdentity.into());
        }
        self.prm_identity = Some(prm.identity().clone());
        self.prm = Some(prm);
        Ok(())
    }

    pub fn config(&self) -> &RlConfig {
        &self.config
    }

    pub fn completed_steps(&self) -> u32 {
        self.optimizer.steps()
    }

    pub fn next_example_idx(&self) -> usize {
        self.next_example_idx
    }

    /// Complete one accepted group of updates and atomically publish all optimizer state.
    pub fn step_cohort(
        &mut self,
        model: &mut LlamaModel,
        tokenizer: &Tokenizer,
        prompts: &[RlPrompt],
        judge: &mut dyn RewardProvider,
        observers: Option<&dyn RolloutObservers>,
        schedule: &LrSchedule,
    ) -> Result<RlStepStats> {
        let context = rollout::check_model(model, &self.config)?;
        if self.prm.is_some() && (model.wsp_mutated() || model.wsp_patch_digest().is_some()) {
            return Err(unsupported());
        }
        if self.prm.is_none() && self.prm_identity.is_some() {
            return Err(super::prime::PrimeError::ResumeAdapter.into());
        }
        if prompts.is_empty() {
            return Err(invalid("empty prompt dataset"));
        }
        let start = self.completed_steps();
        let completed_steps = start
            .checked_add(self.config.updates_per_cohort)
            .ok_or_else(|| invalid("GS-CISPO requires whole rollout-cohort checkpoints"))?;
        if completed_steps as usize > schedule.total_steps {
            return Err(invalid(
                "GS-CISPO requires whole rollout-cohort checkpoints",
            ));
        }
        let _dropout = lora::dropout_eval_guard();
        let _active = lora::clear_adapter_override();
        let mut cursor = self.next_example_idx;
        let mut admitted = None;
        for attempt in 0..self.config.max_group_attempts {
            let row = cursor % prompts.len();
            let prompt = &prompts[row];
            if prompt.tokens.is_empty()
                || prompt
                    .tokens
                    .len()
                    .saturating_add(self.config.rollout_max_tokens as usize)
                    > context
            {
                return Err(invalid(format_args!(
                    "--rollout-max-tokens exceeds model context with prompt at row {}",
                    row + 1
                )));
            }
            cursor = cursor
                .checked_add(1)
                .ok_or_else(|| invalid("GS-CISPO requires whole rollout-cohort checkpoints"))?;
            let emitted = rollout::emit(
                model,
                &self.config,
                RolloutInput {
                    prompt,
                    tokenizer,
                    observers,
                    step: start,
                    attempt,
                },
            )?;
            let mut response = judge.score(&emitted.request, &self.config)?;
            response.validate(&emitted.request, &self.config.component_weights)?;
            if let Some(advantage) = advantages(&self.config, &emitted.request, &response)? {
                admitted = Some((emitted, advantage, attempt + 1));
                break;
            }
        }
        let admitted =
            admitted.ok_or_else(|| invalid("insufficient nonconstant rollout groups"))?;
        self.commit_cohort(model, admitted, cursor, completed_steps, schedule)
    }

    pub(super) fn commit_cohort(
        &mut self,
        model: &mut LlamaModel,
        admitted: (EmittedGroup, Vec<f32>, u32),
        cursor: usize,
        completed_steps: u32,
        schedule: &LrSchedule,
    ) -> Result<RlStepStats> {
        let (emitted, advantage, attempts) = admitted;
        let mut update = self.prepare(model, emitted, advantage, schedule)?;
        check_interrupt()?;
        model
            .adapter
            .as_mut()
            .ok_or_else(unsupported)?
            .set_params(update.params)?;
        self.optimizer = update.optimizer;
        self.next_example_idx = cursor;
        update.stats.completed_steps = completed_steps;
        update.stats.next_example_idx = cursor;
        update.stats.attempts = attempts;
        update.stats.discards = attempts - 1;
        Ok(update.stats)
    }

    fn prepare(
        &self,
        model: &mut LlamaModel,
        emitted: EmittedGroup,
        mut advantage: Vec<f32>,
        schedule: &LrSchedule,
    ) -> Result<PreparedCohort> {
        let t = self.config.rollout_temp;
        let slots = &emitted.slots;
        let lengths: Vec<_> = slots.iter().map(Slot::len).collect();
        let behavior: Vec<_> = slots
            .iter()
            .flat_map(Slot::rows)
            .map(|(_, _, logp)| logp)
            .collect();
        let n = behavior.len();
        if n == 0 || n >= 1 << 24 || lengths.contains(&0) || advantage.len() != n {
            return Err(unsupported());
        }
        if let Some(prm) = &self.prm {
            prm.add_rewards(model, slots, &mut advantage)?;
        }
        let mut policy = rollout::score(model, slots, t)?;
        let (kl, p99) = drift(self.config.schedule, &behavior, &policy)?;
        let reference = if self.config.beta_kl > 0.0 {
            let guard = DetachedRefGuard::enter_online(model)?;
            Some(rollout::score(guard.model, slots, t)?)
        } else {
            None
        };
        let mut stats = RlStepStats {
            completed_steps: 0,
            next_example_idx: 0,
            n,
            temperature: t,
            schedule: self.config.schedule,
            kl_t1_t2_est: kl,
            p99_abs_logp_drift: p99,
            attempts: 0,
            discards: 0,
            loss: Vec::new(),
            grad_norm: Vec::new(),
        };

        let mut candidate = Arc::new(model.adapter.as_ref().ok_or_else(unsupported)?.clone());
        let mut optimizer = self.optimizer.clone();
        for update in 0..self.config.updates_per_cohort {
            check_interrupt()?;
            let next_params = {
                let _candidate = lora::override_adapter(Some(Arc::clone(&candidate)));
                if update > 0 {
                    policy = rollout::score(model, slots, t)?;
                }
                let (loss, seeds) = loss_and_head_seeds(
                    &self.config,
                    model.device,
                    &lengths,
                    &behavior,
                    &policy,
                    &advantage,
                    reference.as_deref(),
                )?;
                #[cfg(test)]
                prime_tests::record_update(&policy, &advantage, &seeds);
                let params = candidate.params();
                let grads = rollout::gradients(model, &params, slots, &seeds, t)?;
                let norm = grad_norm(&grads)?;
                optimizer.lr = schedule.lr_at(optimizer.steps() as usize);
                let updated = optimizer.step(&params, &grads)?;
                validate_update(&optimizer, &updated, &norm)?;
                stats.loss.push(loss);
                stats.grad_norm.push(finite(scalar_value(&norm)?)?);
                updated
            };
            let mut adapter = Arc::unwrap_or_clone(candidate);
            adapter.set_params(next_params)?;
            candidate = Arc::new(adapter);
        }
        Ok(PreparedCohort {
            params: candidate.params(),
            optimizer,
            stats,
        })
    }
}

struct PreparedCohort {
    params: Vec<Array>,
    optimizer: AdamW,
    stats: RlStepStats,
}

fn validate_update(optimizer: &AdamW, params: &[Array], norm: &Array) -> Result<()> {
    let (m, v) = optimizer.moments();
    let maxes = params
        .iter()
        .chain(m)
        .chain(v)
        .map(|array| array.try_abs()?.try_reshape(&[array.size()])?.try_max(-1))
        .collect::<Result<Vec<_>>>()?;
    let mut roots: Vec<_> = maxes.iter().collect();
    roots.push(norm);
    crate::eval(&roots)?;
    for value in roots {
        finite(scalar_value(value)?)?;
    }
    Ok(())
}

fn drift(
    schedule: crate::dpo::RolloutSchedule,
    behavior: &[f32],
    policy: &[f32],
) -> Result<(f32, f32)> {
    let exact = schedule == crate::dpo::RolloutSchedule::Exact;
    let parity = || invalid("Exact rollout log-probability parity failed");
    let mut differences = Vec::with_capacity(behavior.len());
    for (&q, &p) in behavior.iter().zip(policy) {
        if exact && q.to_bits() != p.to_bits() {
            return Err(parity());
        }
        differences.push(finite(ops::sub(q, p))?);
    }
    let n = differences.len();
    let mean = finite(ops::mul(sum_row_f32(&differences), ops::div(1.0, n as f32)))?;
    differences.iter_mut().for_each(|x| *x = x.abs());
    differences.sort_unstable_by(f32::total_cmp);
    let p99 = differences[n - n / 100 - 1];
    if exact && (mean.to_bits() != 0 || p99.to_bits() != 0) {
        return Err(parity());
    }
    Ok((mean, p99))
}
