//! Checkpoint save orchestration for `lora-train` (final/yield `<out>/` saves and crash-safe
//! periodic `<out>/checkpoints/step-DDDDDD/` snapshots).

use super::loop_guard::{LOOP_DEPTH_REF_FILE, LoopDepthGuard};
use super::memory_trace::TrainingMemoryTrace;
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, LatestCheckpoint, PeriodicCheckpointConfig,
    PeriodicSaveResult, SaveReason, SavedTrainPlan, TrainerCheckpointMeta,
    save_peft_atomic_and_unlink_stale, save_periodic_checkpoint, verify_ema_export_dir_present,
    write_latest_checkpoint,
};
use rustymetal::lora::telemetry::{
    CheckpointWriteEvent, TrainingTelemetrySession, checkpoint_written_bytes,
};
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, LoraTrainer, OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::LrSchedule;
use rustymetal::{Error, Result};
use std::path::Path;
use std::time::Instant;

pub(super) struct LoraCheckpointCtx<'a> {
    pub(super) out: &'a Path,
    pub(super) save_trainer_state: bool,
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
    pub(super) active_plan: SavedTrainPlan,
    pub(super) nb_outputs: Option<&'a super::nb_outputs::BankOutputs>,
}

impl LoraCheckpointCtx<'_> {
    pub(super) fn check_bank_outputs(&self) -> Result<()> {
        if let Some(outputs) = self.nb_outputs {
            outputs.check()?;
        }
        Ok(())
    }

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
            train_plan: Some(self.active_plan.clone()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn save_to_out(
        &self,
        trainer: &LoraTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        reason: SaveReason,
        memory: &TrainingMemoryTrace,
        telemetry: &mut TrainingTelemetrySession,
    ) -> Result<()> {
        self.check_bank_outputs()?;
        memory.training("checkpoint_save", completed, None);
        let t_save = Instant::now();
        let wrote = if self.save_trainer_state {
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
            true
        } else if let Some(a) = &model.adapter {
            save_peft_atomic_and_unlink_stale(self.out, a, self.peft_experts)?;
            true
        } else {
            false
        };
        let write_ms = t_save.elapsed().as_secs_f64() * 1e3;
        memory.training("checkpoint_saved", completed, None);
        if wrote {
            let mut files: Vec<&str> = if self.save_trainer_state {
                vec![WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE]
            } else {
                vec![WEIGHTS_FILE, CONFIG_FILE]
            };
            if self.save_trainer_state && trainer.ema().is_some() {
                files.push(EMA_STATE_FILE);
            }
            if self.save_trainer_state && model.adapter.as_ref().is_some_and(|a| a.nb_basis_sha256().is_some()) {
                files.push(rustymetal::lora::NB_LORA_STATE_FILE);
            }
            let latest = (self.save_trainer_state && self.periodic_cfg.is_enabled())
                .then(|| self.out.join(CHECKPOINTS_DIR).join(LATEST_CHECKPOINT_FILE));
            let mut bytes_written = checkpoint_written_bytes(self.out, &files, latest.as_deref());
            if self.save_trainer_state && trainer.ema().is_some_and(|e| e.updates() > 0) {
                bytes_written = bytes_written.saturating_add(checkpoint_written_bytes(
                    &self.out.join(EMA_EXPORT_DIR),
                    &[WEIGHTS_FILE, CONFIG_FILE],
                    None,
                ));
            }
            telemetry.record_checkpoint_write(&CheckpointWriteEvent {
                opt_step: completed as u64,
                reason,
                write_ms,
                bytes_written,
                path: self.out.display().to_string(),
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn save_periodic(
        &self,
        trainer: &LoraTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        depth_guard: Option<&LoopDepthGuard>,
        memory: &TrainingMemoryTrace,
        telemetry: &mut TrainingTelemetrySession,
    ) -> Result<PeriodicSaveResult> {
        self.check_bank_outputs()?;
        memory.training("checkpoint_save", completed, None);
        let t_save = Instant::now();
        let meta = self.build_meta(cur_next)?;
        let mut extra: Vec<&str> = Vec::new();
        if depth_guard.is_some() {
            extra.push(LOOP_DEPTH_REF_FILE);
        }
        if trainer.ema().is_some() {
            extra.push(EMA_STATE_FILE);
        }
        if model.adapter.as_ref().is_some_and(|ad| ad.nb_basis_sha256().is_some()) {
            extra.push(rustymetal::lora::NB_LORA_STATE_FILE);
        }
        let ema_exported = trainer.ema().is_some_and(|e| e.updates() > 0);
        let res = save_periodic_checkpoint(
            self.out,
            completed as u64,
            self.schedule.total_steps as u64,
            self.periodic_cfg.keep_last_checkpoints,
            &extra,
            |staged_dir| {
                trainer.save_checkpoint_with_reason(staged_dir, model, &meta, Some(SaveReason::PeriodicStep))?;
                if ema_exported {
                    verify_ema_export_dir_present(staged_dir)?;
                }
                if let Some(guard) = depth_guard {
                    guard.persist_baseline_to(staged_dir)?;
                }
                Ok(())
            },
        )?;
        let write_ms = t_save.elapsed().as_secs_f64() * 1e3;
        memory.training("checkpoint_saved", completed, None);
        let mut files = vec![WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE];
        files.extend_from_slice(&extra);
        let latest = self.out.join(CHECKPOINTS_DIR).join(LATEST_CHECKPOINT_FILE);
        let mut bytes_written = checkpoint_written_bytes(&res.step_dir, &files, Some(&latest));
        if ema_exported {
            bytes_written = bytes_written.saturating_add(checkpoint_written_bytes(
                &res.step_dir.join(EMA_EXPORT_DIR),
                &[WEIGHTS_FILE, CONFIG_FILE],
                None,
            ));
        }
        telemetry.record_checkpoint_write(&CheckpointWriteEvent {
            opt_step: completed as u64,
            reason: SaveReason::PeriodicStep,
            write_ms,
            bytes_written,
            path: res.step_dir.display().to_string(),
        })?;
        eprintln!(
            "periodic checkpoint saved to {} ({completed}/{})",
            res.step_dir.display(),
            self.schedule.total_steps
        );
        Ok(res)
    }
}
