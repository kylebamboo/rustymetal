//! Checkpoint save orchestration and `dpo_ref_meta.json` helpers for `dpo-train`.

use rustymetal::dpo::ref_cache::{NONE_SHA256, PI_REF_BASE, PI_REF_INIT_ADAPTER};
use rustymetal::dpo::{DpoTrainer, RefPolicyMode};
use rustymetal::json::{self, Json};
use rustymetal::lora::checkpoint::{
    PreferenceObjective,
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, LatestCheckpoint, MAX_JSON_BYTES,
    PeriodicCheckpointConfig, PeriodicSaveResult, SaveReason, SavedTrainPlan,
    TrainerCheckpointMeta, save_peft_atomic_and_unlink_stale, save_periodic_checkpoint,
    verify_ema_export_dir_present, write_atomic_file_checked, write_latest_checkpoint,
};
use rustymetal::lora::telemetry::{
    CheckpointWriteEvent, TrainingTelemetrySession, checkpoint_written_bytes,
};
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE,
    WEIGHTS_FILE,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::LrSchedule;
use rustymetal::{Error, Result};
use std::path::Path;
use std::time::Instant;

pub(super) const DPO_REF_META_FILE: &str = "dpo_ref_meta.json";

pub(super) fn save_dpo_ref_meta_atomic(dir: &Path, pi_ref: &str, init_adapter_sha256: &str) -> Result<()> {
    let body = format!(
        "{{\"pi_ref\":{},\"init_adapter_sha256\":{}}}\n",
        json::json_quote(pi_ref),
        json::json_quote(init_adapter_sha256),
    );
    write_atomic_file_checked(dir, DPO_REF_META_FILE, body.as_bytes())
}

pub(super) fn load_dpo_ref_meta(
    dir: &Path,
    no_ref_cache: bool,
    rewrite_ref_logprobs: bool,
) -> Result<Option<(RefPolicyMode, String)>> {
    let path = dir.join(DPO_REF_META_FILE);
    match std::fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::InvalidArgument(format!("dpo-train: failed to read {}: {e}", path.display()))),
    }
    let raw = rustymetal::wsp::read_bounded_file(&path, MAX_JSON_BYTES as u64)
        .map_err(|e| Error::InvalidArgument(format!("dpo-train: failed to read {}: {e}", path.display())))?;
    let j = json::parse_bytes(&raw)
        .map_err(|e| Error::InvalidArgument(format!("dpo-train: malformed {}: {e}", path.display())))?;
    let pi_ref = j.get("pi_ref").and_then(Json::as_str).ok_or_else(|| {
        Error::InvalidArgument(format!("dpo-train: malformed {}: missing string \"pi_ref\"", path.display()))
    })?;
    let init_sha = j.get("init_adapter_sha256").and_then(Json::as_str).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "dpo-train: malformed {}: missing string \"init_adapter_sha256\"",
            path.display()
        ))
    })?;
    let mode = match pi_ref {
        PI_REF_INIT_ADAPTER => {
            if init_sha.is_empty() || init_sha == NONE_SHA256 {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: malformed {}: pi_ref={PI_REF_INIT_ADAPTER:?} requires non-empty init_adapter_sha256",
                    path.display()
                )));
            }
            RefPolicyMode::AttachedInitAdapter
        }
        PI_REF_BASE => RefPolicyMode::BaseDetached,
        other => {
            return Err(Error::InvalidArgument(format!(
                "dpo-train: unknown pi_ref {other:?} in {}",
                path.display()
            )));
        }
    };
    if mode == RefPolicyMode::AttachedInitAdapter {
        for (enabled, flag) in [
            (no_ref_cache, "--no-ref-cache"),
            (rewrite_ref_logprobs, "--rewrite-ref-logprobs"),
        ] {
            if enabled {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: {flag} cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter"
                )));
            }
        }
    }
    Ok(Some((mode, init_sha.to_string())))
}


pub(super) struct DpoCheckpointCtx<'a> {
    pub(super) out: &'a Path,
    pub(super) save_trainer_state: bool,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
    pub(super) digests: Option<&'a (String, String, String)>,
    pub(super) objective: Option<&'a PreferenceObjective>,
    pub(super) ref_meta_to_save: Option<&'a (String, String)>,
    pub(super) uses_external_data: bool,
    pub(super) raw_mode: bool,
    pub(super) peft_experts: bool,
    pub(super) batch: usize,
    pub(super) accum: usize,
    pub(super) dataset_len: usize,
    pub(super) schedule: LrSchedule,
    pub(super) active_plan: SavedTrainPlan,
}

impl DpoCheckpointCtx<'_> {
    fn save_ckpt_into(
        &self,
        trainer: &DpoTrainer,
        model: &LlamaModel,
        cur_next: usize,
        dir: &Path,
        reason: SaveReason,
    ) -> Result<()> {
        let (bm_sha, tok_sha, ds_sha) = self
            .digests
            .ok_or_else(|| Error::Internal("missing checkpoint digests".into()))?;
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: self.uses_external_data,
            raw_mode: self.raw_mode,
            no_append_eos: false,
            peft_experts: self.peft_experts,
            batch: self.batch,
            accum: self.accum,
            next_example_idx: cur_next,
            dataset_len: self.dataset_len,
            schedule: self.schedule,
            train_plan: Some(self.active_plan.clone()),
        };
        trainer.save_checkpoint_with_objective(dir, model, &meta, Some(reason), self.objective)?;
        if let Some((pi_ref, init_sha)) = self.ref_meta_to_save {
            save_dpo_ref_meta_atomic(dir, pi_ref, init_sha)?;
        }
        Ok(())
    }

    pub(super) fn save_to_out(
        &self,
        trainer: &DpoTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        reason: SaveReason,
        telemetry: &mut TrainingTelemetrySession,
    ) -> Result<()> {
        let t_save = Instant::now();
        let wrote = if self.save_trainer_state {
            self.save_ckpt_into(trainer, model, cur_next, self.out, reason)?;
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
        if wrote {
            let mut files: Vec<&str> = if self.save_trainer_state {
                vec![WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE]
            } else {
                vec![WEIGHTS_FILE, CONFIG_FILE]
            };
            if self.save_trainer_state && trainer.ema().is_some() {
                files.push(EMA_STATE_FILE);
            }
            if self.save_trainer_state && self.ref_meta_to_save.is_some() {
                files.push(DPO_REF_META_FILE);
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

    pub(super) fn save_periodic(
        &self,
        trainer: &DpoTrainer,
        model: &LlamaModel,
        cur_next: usize,
        completed: usize,
        telemetry: &mut TrainingTelemetrySession,
    ) -> Result<PeriodicSaveResult> {
        let t_save = Instant::now();
        let mut extra: Vec<&str> = Vec::new();
        if self.ref_meta_to_save.is_some() {
            extra.push(DPO_REF_META_FILE);
        }
        if trainer.ema().is_some() {
            extra.push(EMA_STATE_FILE);
        }
        let ema_exported = trainer.ema().is_some_and(|e| e.updates() > 0);
        let res = save_periodic_checkpoint(
            self.out,
            completed as u64,
            self.schedule.total_steps as u64,
            self.periodic_cfg.keep_last_checkpoints,
            &extra,
            |staged_dir| {
                self.save_ckpt_into(trainer, model, cur_next, staged_dir, SaveReason::PeriodicStep)?;
                if ema_exported {
                    verify_ema_export_dir_present(staged_dir)?;
                }
                Ok(())
            },
        )?;
        let write_ms = t_save.elapsed().as_secs_f64() * 1e3;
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
