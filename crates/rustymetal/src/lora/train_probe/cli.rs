//! Shared Slice T3 CLI parsing, pre-mapping validation, detached `--preflight-only --resume`,
//! and adapter/kernel flag formatting for `lora-train` and `dpo-train` (`approved-spec.md` §§1–4).

use crate::json::{self, Json};
use crate::lora::checkpoint::{
    ERR_LORA_PREFERENCE_RESUME, ERR_RESUME_NEEDS_SAVED_PLAN, ERR_RESUME_PLAN_MISMATCH,
    ERR_RESUME_SAC_NEEDS_SAVED_PLAN, MAX_JSON_BYTES, SavedTrainPlan, TrainerState,
    is_ema_schema_error, peek_trainer_state_for_resume, verify_ema_state_file,
};
use crate::lora::telemetry::TelemetryCliConfig;
use crate::lora::{
    CONFIG_FILE, LoraConfig, err_resume_invalid_ema,
    modules_to_save_includes_lm_head,
};
use crate::nn::{
    ERR_SAC_UNSUPPORTED_MODEL, ERR_SELECTIVE_FROZEN_LM_HEAD, ERR_SELECTIVE_UNSUPPORTED_MODEL,
};
use super::headers::{TrainHeaderTopology, inspect_train_header};
use crate::preflight::autotune::parse_byte_size;
use crate::{Error, Result};
pub use super::detached::{
    detached_fresh_ema_need, detached_null_basis_need, detached_resume_need,
    resolve_detached_checkpoint_schedule,
    run_detached_fresh_ema_preflight, run_detached_fresh_plan_preflight,
    run_detached_resume_preflight, run_detached_resume_preflight_with_base_weights,
};
use kernels::metal::sys::fs::{open_nofollow, open_read_nonblock};
use std::io::Read;
use std::path::Path;

/// Exact CLI refusal suffix when `--sac` receives an attached or separated value.
pub const ERR_SAC_NO_VALUE: &str = "--sac does not take a value";

/// Exact CLI refusal suffix when `--sac` (explicit or inherited on `--resume`) is combined with
/// conflicting checkpoint or autotune flags.
pub const ERR_SAC_CONFLICT: &str =
    "--sac cannot be combined with --checkpoint-every, --checkpoint-layers, --grad-checkpoint, --autotune, or --recalibrate";

/// Parsed Slice T3 training-plan, Mode-A autotune, and op-level SAC CLI flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainPlanCliConfig {
    pub checkpoint_layers: Option<usize>,
    pub sac: bool,
    pub autotune: bool,
    pub mem_budget_bytes: Option<u64>,
    pub recalibrate: bool,
    pub no_autotune: bool,
}

impl TrainPlanCliConfig {
    pub fn probe_enabled(&self) -> bool {
        self.autotune || self.recalibrate
    }

    /// Parse `--sac` as a bare boolean flag, rejecting attached (`--sac=...`) and separated
    /// boolean (`--sac true` / `--sac false`) values while keeping a following model path positional.
    pub fn parse_sac(
        &mut self,
        cmd: &str,
        inline_val: Option<&str>,
        next_peek: Option<&str>,
    ) -> Result<()> {
        if inline_val.is_some()
            || next_peek.is_some_and(|s| s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("false"))
        {
            return Err(Error::InvalidArgument(format!("{cmd}: {ERR_SAC_NO_VALUE}")));
        }
        self.sac = true;
        Ok(())
    }

    /// Parse `--checkpoint-layers` value (non-negative integer fitting `usize`).
    pub fn parse_checkpoint_layers(
        cmd: &str,
        inline_val: Option<&str>,
        next_arg: impl FnOnce() -> Option<String>,
    ) -> Result<usize> {
        let raw = TelemetryCliConfig::take_cli_value(inline_val, next_arg);
        let parsed = raw
            .as_deref()
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<usize>().ok());
        parsed.ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{cmd}: --checkpoint-layers expects a non-negative integer"
            ))
        })
    }

    /// Parse `--mem-budget` value (binary `K`/`M`/`G`/`T`, checked `>= 1M`).
    pub fn parse_mem_budget(
        cmd: &str,
        inline_val: Option<&str>,
        next_arg: impl FnOnce() -> Option<String>,
    ) -> Result<u64> {
        let raw = TelemetryCliConfig::take_cli_value(inline_val, next_arg);
        let parsed = raw
            .as_deref()
            .and_then(parse_byte_size)
            .filter(|&b| b >= (1u64 << 20));
        parsed.ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{cmd}: --mem-budget expects a byte size >= 1M (e.g. 512M, 48G)"
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_non_sac_probe_flags(
        &self,
        cmd: &str,
        checkpoint_every: Option<usize>,
        grad_checkpoint: bool,
        cpu: bool,
        resume: bool,
        preflight_only: bool,
        skip_preflight: bool,
        batch_opt: Option<usize>,
    ) -> Result<()> {
        if checkpoint_every.is_some() || self.checkpoint_layers.is_some() || grad_checkpoint {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune cannot be combined with --checkpoint-every, --checkpoint-layers or --grad-checkpoint"
            )));
        }
        if cpu || !cfg!(target_os = "macos") {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune requires the Metal GPU backend"
            )));
        }
        if resume {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune cannot be combined with --resume"
            )));
        }
        if preflight_only {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune cannot be combined with --preflight-only"
            )));
        }
        if skip_preflight {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune cannot be combined with --skip-preflight"
            )));
        }
        if let Some(b) = batch_opt
            && !(1..=4).contains(&b)
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune requires --batch in 1..=4"
            )));
        }
        Ok(())
    }

    /// Stage 1: pure CLI flag syntax & conflict validation (zero disk/model/cache I/O).
    /// When `resume` is true, resume-plan-dependent probe and `--preflight-only --checkpoint-layers`
    /// checks are evaluated from the single verified manifest snapshot in [`Self::precheck_resume_state`].
    #[allow(clippy::too_many_arguments)]
    pub fn validate_cli_flags(
        &self,
        cmd: &str,
        is_dpo: bool,
        checkpoint_every: Option<usize>,
        grad_checkpoint: bool,
        cpu: bool,
        resume: bool,
        init_adapter: bool,
        preflight_only: bool,
        skip_preflight: bool,
        batch_opt: Option<usize>,
        train_lm_head: bool,
        extra_saved: &[String],
    ) -> Result<()> {
        if self.sac
            && (checkpoint_every.is_some()
                || self.checkpoint_layers.is_some()
                || grad_checkpoint
                || self.autotune
                || self.recalibrate)
        {
            return Err(Error::InvalidArgument(format!("{cmd}: {ERR_SAC_CONFLICT}")));
        }
        if self.checkpoint_layers.is_some() {
            if checkpoint_every.is_some() || grad_checkpoint {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --checkpoint-layers cannot be combined with --checkpoint-every or --grad-checkpoint"
                )));
            }
            if preflight_only && !resume {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --checkpoint-layers cannot be combined with --preflight-only"
                )));
            }
        }
        if self.autotune && self.no_autotune {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --autotune cannot be combined with --no-autotune"
            )));
        }
        if self.recalibrate && self.no_autotune {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --recalibrate cannot be combined with --no-autotune"
            )));
        }
        if self.mem_budget_bytes.is_some() && !self.probe_enabled() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --mem-budget requires --autotune or --recalibrate"
            )));
        }
        if self.probe_enabled() && !resume {
            self.validate_non_sac_probe_flags(
                cmd,
                checkpoint_every,
                grad_checkpoint,
                cpu,
                false,
                preflight_only,
                skip_preflight,
                batch_opt,
            )?;
        }
        if is_dpo
            && !resume
            && !init_adapter
            && (self.checkpoint_layers.is_some_and(|n| n > 0) || self.probe_enabled())
            && (train_lm_head || modules_to_save_includes_lm_head(extra_saved))
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {ERR_SELECTIVE_FROZEN_LM_HEAD}"
            )));
        }
        Ok(())
    }

    /// Verify bounded resume metadata and its identity before mapping model weights.
    pub fn peek_resume_state(cmd: &str, resume_dir: &Path, metadata_only: bool) -> Result<TrainerState> {
        peek_trainer_state_for_resume(cmd, resume_dir, metadata_only).map_err(|e| {
            if is_ema_schema_error(&e) {
                Error::InvalidArgument(format!("{cmd}: {}", err_resume_invalid_ema(resume_dir)))
            } else {
                e
            }
        })
    }

    /// Stage 2: single verified manifest snapshot `--resume` peek, CLI-vs-saved `train_plan`
    /// assertions, and resume-dependent probe / preflight conflict checks (BEFORE opening model
    /// weights, ZERO training-cache syscalls). Callers pin the returned `state.checkpoint_id` into
    /// restore (`ResumeExpectations::expected_checkpoint_id`).
    #[allow(clippy::too_many_arguments)]
    pub fn precheck_resume_state(
        &self,
        cmd: &str,
        is_dpo: bool,
        resume_dir: &Path,
        cpu: bool,
        preflight_only: bool,
        skip_preflight: bool,
        has_data_flag: bool,
        batch_opt: Option<usize>,
        accum_opt: Option<usize>,
        checkpoint_every: Option<usize>,
        grad_checkpoint: bool,
    ) -> Result<TrainerState> {
        let state = match Self::peek_resume_state(cmd, resume_dir, preflight_only) {
            Ok(st) => st,
            Err(e) => {
                if self.checkpoint_layers.is_some() && preflight_only {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: --checkpoint-layers cannot be combined with --preflight-only"
                    )));
                }
                if self.probe_enabled() {
                    self.validate_non_sac_probe_flags(
                        cmd,
                        checkpoint_every,
                        grad_checkpoint,
                        cpu,
                        true,
                        preflight_only,
                        skip_preflight,
                        batch_opt,
                    )?;
                }
                return Err(e);
            }
        };
        if state.ema.is_some() && verify_ema_state_file(resume_dir, &state).is_err() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {}",
                err_resume_invalid_ema(resume_dir)
            )));
        }
        let is_saved_sac = matches!(state.train_plan, Some(SavedTrainPlan::Sac));
        if !is_saved_sac {
            if self.checkpoint_layers.is_some() && preflight_only {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --checkpoint-layers cannot be combined with --preflight-only"
                )));
            }
            if self.probe_enabled() {
                self.validate_non_sac_probe_flags(
                    cmd,
                    checkpoint_every,
                    grad_checkpoint,
                    cpu,
                    true,
                    preflight_only,
                    skip_preflight,
                    batch_opt,
                )?;
            }
        }
        if !is_dpo && state.preference_objective.is_some() {
            return Err(Error::InvalidArgument(ERR_LORA_PREFERENCE_RESUME.into()));
        }
        match &state.train_plan {
            None => {
                if self.sac {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_SAC_NEEDS_SAVED_PLAN}"
                    )));
                }
                if self.checkpoint_layers.is_some() {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_NEEDS_SAVED_PLAN}"
                    )));
                }
            }
            Some(saved_plan) => {
                if let Some(b) = batch_opt
                    && b != state.batch
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                    )));
                }
                if let Some(a) = accum_opt
                    && a != state.accum
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                    )));
                }
                if self.sac && !matches!(saved_plan, SavedTrainPlan::Sac) {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                    )));
                }
                if let Some(exp_every) = checkpoint_every
                    && !matches!(saved_plan, SavedTrainPlan::Interval { checkpoint_every: n } if *n == exp_every)
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                    )));
                }
                if grad_checkpoint
                    && !matches!(saved_plan, SavedTrainPlan::Interval { checkpoint_every: 1 })
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                    )));
                }
                if let Some(exp_layers) = self.checkpoint_layers {
                    match saved_plan {
                        SavedTrainPlan::Mask { ckpt_mask } => {
                            let count = ckpt_mask.iter().filter(|&&b| b).count();
                            if count != exp_layers {
                                return Err(Error::InvalidArgument(format!(
                                    "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                                )));
                            }
                        }
                        SavedTrainPlan::Interval { .. } | SavedTrainPlan::Sac => {
                            return Err(Error::InvalidArgument(format!(
                                "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                            )));
                        }
                    }
                }
                if matches!(saved_plan, SavedTrainPlan::Sac) && self.probe_enabled() {
                    return Err(Error::InvalidArgument(format!("{cmd}: {ERR_SAC_CONFLICT}")));
                }
                if is_dpo
                    && matches!(saved_plan, SavedTrainPlan::Mask { ckpt_mask } if ckpt_mask.iter().any(|&b| b))
                    && adapter_dir_trains_lm_head(resume_dir)
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_SELECTIVE_FROZEN_LM_HEAD}"
                    )));
                }
            }
        }
        if state.uses_external_data && !has_data_flag {
            return Err(Error::InvalidArgument(format!(
                "--resume: checkpoint in {} requires --data <file>",
                resume_dir.display()
            )));
        }
        Ok(state)
    }

    /// Stage 3: bounded header-only pre-mapping model topology and init-adapter checks (ZERO `mmap`).
    pub fn precheck_model_and_init_adapter(
        &self,
        cmd: &str,
        is_dpo: bool,
        model_path: &Path,
        offload_active: bool,
        init_adapter: Option<&Path>,
        resumed_plan: Option<&SavedTrainPlan>,
    ) -> Result<Option<TrainHeaderTopology>> {
        let needs_sac = self.sac || matches!(resumed_plan, Some(SavedTrainPlan::Sac));
        if needs_sac {
            let topo = inspect_train_header(model_path, offload_active)?;
            if !topo.sac_supported {
                return Err(Error::Unsupported(format!(
                    "{cmd}: {ERR_SAC_UNSUPPORTED_MODEL}"
                )));
            }
            return Ok(Some(topo));
        }
        if is_dpo
            && (self.checkpoint_layers.is_some_and(|n| n > 0) || self.probe_enabled())
            && let Some(idir) = init_adapter
            && adapter_dir_trains_lm_head_follow(idir)
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {ERR_SELECTIVE_FROZEN_LM_HEAD}"
            )));
        }
        let needs_selective = self.checkpoint_layers.is_some()
            || self.probe_enabled()
            || matches!(resumed_plan, Some(SavedTrainPlan::Mask { .. }));
        if !needs_selective {
            return Ok(None);
        }
        let topo = inspect_train_header(model_path, offload_active)?;
        if !topo.selective_supported {
            return Err(Error::Unsupported(format!(
                "{cmd}: {ERR_SELECTIVE_UNSUPPORTED_MODEL}"
            )));
        }
        if let Some(n) = self.checkpoint_layers
            && n > topo.num_layers
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --checkpoint-layers exceeds the model layer count"
            )));
        }
        if let Some(SavedTrainPlan::Mask { ckpt_mask }) = resumed_plan
            && ckpt_mask.len() != topo.num_layers
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: saved train_plan ckpt_mask length {} does not match model layer count {}",
                ckpt_mask.len(),
                topo.num_layers
            )));
        }
        Ok(Some(topo))
    }
}

fn read_bounded_regular_optional(path: &Path, cap: usize) -> Option<Vec<u8>> {
    let md = std::fs::symlink_metadata(path).ok()?;
    if md.file_type().is_symlink() || !md.is_file() || md.len() > cap as u64 {
        return None;
    }
    let file = open_nofollow(path).ok()?;
    let fmd = file.metadata().ok()?;
    if !fmd.is_file() || fmd.len() > cap as u64 {
        return None;
    }
    let mut buf = Vec::with_capacity(usize::try_from(fmd.len()).unwrap_or(0));
    file.take((cap as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    (buf.len() <= cap).then_some(buf)
}

fn read_bounded_follow_optional(path: &Path, cap: usize) -> Option<Vec<u8>> {
    let file = open_read_nonblock(path).ok()?;
    let fmd = file.metadata().ok()?;
    if !fmd.is_file() || fmd.len() > cap as u64 {
        return None;
    }
    let mut buf = Vec::with_capacity(usize::try_from(fmd.len()).unwrap_or(0));
    file.take((cap as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    (buf.len() <= cap).then_some(buf)
}

fn parse_adapter_trains_lm_head(raw: &[u8]) -> bool {
    let Ok(parsed) = json::parse_bytes(raw) else {
        return false;
    };
    let Some(arr) = parsed.get("modules_to_save").and_then(Json::as_array) else {
        return false;
    };
    let entries: Vec<String> = arr
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    modules_to_save_includes_lm_head(&entries)
}

/// Inspect bounded `adapter_config.json` in `dir` (`O_NOFOLLOW`, for `--resume` checkpoint dirs)
/// to detect whether `modules_to_save` targets `lm_head` before mapping weights.
pub fn adapter_dir_trains_lm_head(dir: &Path) -> bool {
    read_bounded_regular_optional(&dir.join(CONFIG_FILE), MAX_JSON_BYTES)
        .is_some_and(|raw| parse_adapter_trains_lm_head(&raw))
}

/// Symlink-following variant of [`adapter_dir_trains_lm_head`] for read-only `--init-adapter`
/// directories (supporting HuggingFace Hub symlinked snapshots while rejecting FIFOs/sockets/dirs).
fn adapter_dir_trains_lm_head_follow(dir: &Path) -> bool {
    read_bounded_follow_optional(&dir.join(CONFIG_FILE), MAX_JSON_BYTES)
        .is_some_and(|raw| parse_adapter_trains_lm_head(&raw))
}

/// Canonical adapter + kernel flags string included in Mode-A profile keys.
pub fn format_adapter_kernel_flags(
    cfg: &LoraConfig,
    is_ia3: bool,
    low_mem: bool,
    has_loop_aux: bool,
) -> String {
    format!(
        "ia3={}:r={}:a={:016x}:dora={}:dskip={}:rs={}:drop={:016x}:tgts={:?}:mts={:?}:lm={}:aux={}",
        u8::from(is_ia3),
        cfg.r,
        cfg.alpha.to_bits(),
        u8::from(cfg.use_dora),
        u8::from(cfg.dora_skip_normed),
        u8::from(cfg.use_rslora),
        cfg.dropout.to_bits(),
        cfg.target_modules,
        cfg.modules_to_save,
        u8::from(low_mem),
        u8::from(has_loop_aux),
    )
}
