//! 4-file atomic checkpoint save/resume for [`DpoTrainer`], reusing `crate::lora::checkpoint`
//! (`adapter_model.safetensors`, `adapter_config.json`, `optimizer_state.safetensors`,
//! `trainer_state.json`) for 0-ULP cooperative yield-resume parity.

use super::{DpoConfig, DpoTrainer, PreferenceLossKind};
use crate::lora::checkpoint::{
    ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective, ResumeExpectations, SaveReason,
    TrainerCheckpointMeta, TrainerState, load_with_objective, save_trainer_checkpoint_parts,
};
use crate::nn::LlamaModel;
use crate::optim::LrSchedule;
use crate::{Error, Result};
use std::path::Path;

/// State returned by [`DpoTrainer::from_checkpoint`] after installing the restored adapter.
pub struct LoadedDpoCheckpoint {
    pub trainer: DpoTrainer,
    pub schedule: LrSchedule,
    pub completed_steps: usize,
    pub next_example_idx: usize,
    pub dataset_len: usize,
    pub batch: usize,
    pub accum: usize,
    pub peft_experts: bool,
    pub raw_mode: bool,
    pub loraplus_lr_ratio: f32,
    pub state: TrainerState,
}

impl DpoTrainer {
    /// Save a streaming 4-file atomic trainer checkpoint into `dir` (`0-ULP` resumable).
    pub fn save_checkpoint(
        &self,
        dir: impl AsRef<Path>,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
    ) -> Result<()> {
        self.save_checkpoint_with_reason(dir, model, meta, None)
    }

    /// Save a streaming atomic trainer checkpoint into `dir` with an explicit [`SaveReason`].
    pub fn save_checkpoint_with_reason(
        &self,
        dir: impl AsRef<Path>,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
        save_reason: Option<SaveReason>,
    ) -> Result<()> {
        self.save_checkpoint_with_objective(dir, model, meta, save_reason, None)
    }

    /// Save the consumed objective alongside the optimizer and adapter in one v1 checkpoint.
    pub fn save_checkpoint_with_objective(
        &self,
        dir: impl AsRef<Path>,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
        save_reason: Option<SaveReason>,
        objective: Option<&PreferenceObjective>,
    ) -> Result<()> {
        check_objective(self.config, objective)?;
        if let Some(reference) = objective.and_then(PreferenceObjective::reference_kind)
            && (reference.uses_cache() != self.has_ref_cache()
                || self.restored_ref_route.is_some_and(|route| route != reference))
        {
            return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
        }
        if let Some(PreferenceObjective::Vfdpo { rollout, .. }) = objective {
            if self.vfdpo_spec.as_ref() != Some(rollout) {
                return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
            }
            super::vfdpo::check_model(model, rollout)?;
        }
        self.ensure_no_pending()?;
        save_trainer_checkpoint_parts(
            dir.as_ref(),
            model,
            self.optimizer(),
            self.loraplus_lr_ratio(),
            self.dropout_step(),
            self.ema(),
            meta,
            save_reason,
            objective,
            None,
            None::<fn(&[&Path]) -> Result<()>>,
        )
    }

    /// Restore a [`DpoTrainer`] and its adapter into `model` from a 4-file checkpoint in `dir`.
    pub fn from_checkpoint(
        dir: impl AsRef<Path>,
        model: &mut LlamaModel,
        config: DpoConfig,
        expect: &ResumeExpectations,
    ) -> Result<LoadedDpoCheckpoint> {
        Self::from_checkpoint_with_objective(dir, model, config, expect, None)
    }

    /// Restore after verifying the actual manifest still matches the previously admitted objective.
    pub fn from_checkpoint_with_objective(
        dir: impl AsRef<Path>,
        model: &mut LlamaModel,
        config: DpoConfig,
        expect: &ResumeExpectations,
        objective: Option<&PreferenceObjective>,
    ) -> Result<LoadedDpoCheckpoint> {
        super::trainer::check_nb_adapter(model)?;
        check_objective(config, objective)?;
        config.validate()?;
        let mut dpo_expect = expect.clone();
        dpo_expect.reject_routed_experts = true;
        dpo_expect.require_frozen_lm_head_for_selective = true;
        let loaded = load_with_objective(dir.as_ref(), model, &dpo_expect, objective)?;
        let (opt, loraplus_lr_ratio, dropout_step, ema) = loaded.trainer.into_parts();
        let route = loaded.state.preference_objective.as_ref().and_then(PreferenceObjective::reference_kind);
        let mut trainer = DpoTrainer::from_restored(opt, config, loraplus_lr_ratio, dropout_step, ema, route);
        if let Some(PreferenceObjective::Vfdpo { rollout, .. }) = &loaded.state.preference_objective {
            trainer.vfdpo_spec = Some(rollout.clone());
        }
        Ok(LoadedDpoCheckpoint {
            trainer,
            schedule: loaded.schedule,
            completed_steps: loaded.completed_steps,
            next_example_idx: loaded.next_example_idx,
            dataset_len: loaded.dataset_len,
            batch: loaded.batch,
            accum: loaded.accum,
            peft_experts: loaded.peft_experts,
            raw_mode: loaded.raw_mode,
            loraplus_lr_ratio: loaded.loraplus_lr_ratio,
            state: loaded.state,
        })
    }
}


fn check_objective(config: DpoConfig, objective: Option<&PreferenceObjective>) -> Result<()> {
    let matches = match (config.kind, objective) {
        (PreferenceLossKind::ApoDown, Some(PreferenceObjective::ApoDown { beta_bits, .. })) =>
            config.beta.to_bits() == *beta_bits,
        (PreferenceLossKind::TokenWeighted, Some(PreferenceObjective::TokenWeighted { beta_bits, gamma_bits, .. })) =>
            config.beta.to_bits() == *beta_bits && config.gamma.to_bits() == *gamma_bits,
        (PreferenceLossKind::Cdpo, Some(PreferenceObjective::Cdpo { beta_bits, label_smoothing_bits, .. }))
        | (PreferenceLossKind::Vfdpo, Some(PreferenceObjective::Vfdpo { beta_bits, label_smoothing_bits, .. })) =>
            config.beta.to_bits() == *beta_bits && config.label_smoothing.to_bits() == *label_smoothing_bits,
        (PreferenceLossKind::Dpo | PreferenceLossKind::Simpo | PreferenceLossKind::Orpo, None) => true,
        _ => false,
    };
    if !matches {
        return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
    }
    Ok(())
}
