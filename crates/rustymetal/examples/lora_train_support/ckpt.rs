//! Checkpoint save orchestration for `lora-train` (final/yield `<out>/` saves and crash-safe
//! periodic `<out>/checkpoints/step-DDDDDD/` snapshots).

use super::loop_guard::{LOOP_DEPTH_REF_FILE, LoopDepthGuard};
use super::memory_trace::TrainingMemoryTrace;
use rustymetal::lora::LoraTrainer;
use rustymetal::lora::checkpoint::{
    LatestCheckpoint, PeriodicCheckpointConfig, PeriodicSaveResult, SaveReason,
    TrainerCheckpointMeta, save_peft_atomic, save_periodic_checkpoint, unlink_stale_sidecars,
    write_latest_checkpoint,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::LrSchedule;
use rustymetal::{Error, Result};
use std::path::Path;

pub(super) struct LoraCheckpointCtx<'a> {
    pub(super) out: &'a Path,
    pub(super) save_trainer_state: bool,
    pub(super) init_adapter: bool,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
    pub(super) digests: Option<&'a (String, String, String)>,
    pub(super) uses_external_data: bool,
    pub(super) raw_mode: bool,
    pub(super) no_append_eos: bool,
    pub(super) peft_experts: bool,
    pub(super) batch: usize,
    pub(super) accum: usize,
    pub(super) dataset_len: usize,
    pub(super) schedule: LrSchedule,
}

impl LoraCheckpointCtx<'_> {
    fn build_meta(&self, cur_next: usize) -> Result<TrainerCheckpointMeta> {
        let (bm_sha, tok_sha, ds_sha) = self
            .digests
            .ok_or_else(|| Error::Internal("missing checkpoint digests".into()))?;
        Ok(TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: self.uses_external_data,
            raw_mode: self.raw_mode,
            no_append_eos: self.no_append_eos,
            peft_experts: self.peft_experts,
            batch: self.batch,
            accum: self.accum,
            next_example_idx: cur_next,
            dataset_len: self.dataset_len,
            schedule: self.schedule,
        })
    }

    pub(super) fn save_to_out(
        &self,
        trainer: &LoraTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        reason: SaveReason,
        memory: &TrainingMemoryTrace,
    ) -> Result<()> {
        memory.training("checkpoint_save", completed, None);
        if self.save_trainer_state {
            let meta = self.build_meta(cur_next)?;
            trainer.save_checkpoint_with_reason(self.out, model, &meta, Some(reason))?;
            if self.periodic_cfg.is_enabled() {
                write_latest_checkpoint(
                    self.out,
                    &LatestCheckpoint {
                        completed_steps: completed as u64,
                        total_steps: self.schedule.total_steps as u64,
                        path: ".".to_string(),
                        save_reason: reason,
                    },
                )?;
            }
        } else if let Some(a) = &model.adapter {
            save_peft_atomic(self.out, a, self.peft_experts)?;
            if self.init_adapter {
                unlink_stale_sidecars(self.out)?;
            }
        }
        memory.training("checkpoint_saved", completed, None);
        Ok(())
    }

    pub(super) fn save_periodic(
        &self,
        trainer: &LoraTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        depth_guard: Option<&LoopDepthGuard>,
        memory: &TrainingMemoryTrace,
    ) -> Result<PeriodicSaveResult> {
        memory.training("checkpoint_save", completed, None);
        let meta = self.build_meta(cur_next)?;
        let extra: &[&str] = if depth_guard.is_some() { &[LOOP_DEPTH_REF_FILE] } else { &[] };
        let res = save_periodic_checkpoint(
            self.out,
            completed as u64,
            self.schedule.total_steps as u64,
            self.periodic_cfg.keep_last_checkpoints,
            extra,
            |staged_dir| {
                trainer.save_checkpoint_with_reason(staged_dir, model, &meta, Some(SaveReason::PeriodicStep))?;
                if let Some(guard) = depth_guard {
                    guard.persist_baseline_to(staged_dir)?;
                }
                Ok(())
            },
        )?;
        memory.training("checkpoint_saved", completed, None);
        eprintln!(
            "periodic checkpoint saved to {} ({completed}/{})",
            res.step_dir.display(),
            self.schedule.total_steps
        );
        Ok(res)
    }
}
