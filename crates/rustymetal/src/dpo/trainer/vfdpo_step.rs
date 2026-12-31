//! Run the online branch and join it to an evaluated offline update.

use super::{DpoTrainer, PreferenceBatch, RewardStats};
use crate::dpo::vfdpo::{UNSUPPORTED, check_model, online_update};
use crate::dpo::{DpoStepStats, VfdpoRolloutSpec};
use crate::lora::Trainable;
use crate::lora::checkpoint::ERR_PREFERENCE_OBJECTIVE_MISMATCH;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, Result};

impl DpoTrainer {
    /// Configure the online branch with the resolved, canonical rollout settings.
    pub fn with_vfdpo_spec(mut self, model: &LlamaModel, spec: VfdpoRolloutSpec) -> Result<Self> {
        self.no_pending()?;
        if !self.config.kind.requires_ref_cache() {
            return Err(Error::InvalidArgument(
                "dpo-train: rollout settings require --loss vfdpo".into(),
            ));
        }
        if self.vfdpo_spec.as_ref().is_some_and(|saved| saved != &spec) {
            return Err(Error::InvalidArgument(
                ERR_PREFERENCE_OBJECTIVE_MISMATCH.into(),
            ));
        }
        spec.validate().map_err(|err| match err {
            Error::Format(_) => Error::InvalidArgument(format!("dpo-train: {UNSUPPORTED}")),
            other => other,
        })?;
        check_model(model, &spec)?;
        spec.checked_fast_thresholds(model.device)?;
        self.vfdpo_spec = Some(spec);
        Ok(self)
    }

    /// Run an indexed batch with cancellation checked before each online emission.
    /// On cancellation the adapter, optimizer and committed counters are untouched.
    pub fn step_batch_indexed_with_rollout_cancel(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        indices: &[usize],
        mut should_cancel: impl FnMut(u32, u32) -> bool,
    ) -> Result<DpoStepStats> {
        self.step_batch_with_rollout(model, batch, Some(indices), None, &mut should_cancel)
    }

    pub(super) fn rollout_prompts<'a>(
        &self,
        batch: &'a PreferenceBatch,
        already: usize,
    ) -> Vec<&'a [u32]> {
        let n = self
            .vfdpo_spec
            .as_ref()
            .map_or(0, |spec| spec.per_step as usize);
        (0..batch.len().min(n.saturating_sub(already)))
            .map(|i| batch.prompt_slice(i))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_with_rollout(
        &mut self,
        model: &mut LlamaModel,
        trainable: &Trainable,
        offline_loss: Array,
        offline_grads: Vec<Array>,
        rewards: RewardStats,
        prompts: &[&[u32]],
        should_cancel: &mut dyn FnMut(u32, u32) -> bool,
    ) -> Result<DpoStepStats> {
        if !self.config.kind.requires_ref_cache() {
            return self.update(model, trainable, &offline_loss, &offline_grads, rewards);
        }
        let spec = self
            .vfdpo_spec
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument(format!("dpo-train: {UNSUPPORTED}")))?;
        let mut roots: Vec<_> = offline_grads.iter().rev().collect();
        roots.push(&offline_loss);
        crate::eval(&roots)?;
        let online = online_update(
            model,
            trainable,
            spec,
            self.config.beta,
            prompts,
            self.dropout_step,
            should_cancel,
        )?;
        let loss =
            offline_loss.try_binary(&Array::scalar(online.loss, model.device)?, BinaryOp::Add)?;
        let grads = offline_grads
            .iter()
            .zip(&online.grads)
            .map(|(off, on)| off.try_binary(on, BinaryOp::Add))
            .collect::<Result<Vec<_>>>()?;
        let mut stats = self.update(model, trainable, &loss, &grads, rewards)?;
        stats.vfdpo = Some(online.metrics);
        Ok(stats)
    }
}
