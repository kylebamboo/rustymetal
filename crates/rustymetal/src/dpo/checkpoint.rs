//! 4-file atomic checkpoint save/resume for [`DpoTrainer`], reusing `crate::lora::checkpoint`
//! (`adapter_model.safetensors`, `adapter_config.json`, `optimizer_state.safetensors`,
//! `trainer_state.json`) for 0-ULP cooperative yield-resume parity.

use super::{DpoConfig, DpoTrainer};
use crate::lora::LoraTrainer;
use crate::lora::checkpoint::{
    ResumeExpectations, SaveReason, TrainerCheckpointMeta, TrainerState,
    save_trainer_checkpoint_parts,
};
use crate::nn::LlamaModel;
use crate::optim::LrSchedule;
use crate::Result;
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
        self.ensure_no_pending()?;
        save_trainer_checkpoint_parts(
            dir.as_ref(),
            model,
            &self.opt,
            self.loraplus_lr_ratio(),
            self.dropout_step(),
            self.ema(),
            meta,
            save_reason,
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
        config.validate()?;
        let mut dpo_expect = expect.clone();
        dpo_expect.reject_routed_experts = true;
        dpo_expect.require_frozen_lm_head_for_selective = true;
        let loaded = LoraTrainer::from_checkpoint(dir, model, &dpo_expect)?;
        let (opt, loraplus_lr_ratio, dropout_step, ema) = loaded.trainer.into_parts();
        let trainer = DpoTrainer::from_restored(opt, config, loraplus_lr_ratio, dropout_step, ema);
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
