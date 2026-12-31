//! Shared Slice T3 CLI parsing, pre-mapping validation, detached `--preflight-only --resume`,
//! and adapter/kernel flag formatting for `lora-train` and `dpo-train` (`approved-spec.md` §§1–4).

use crate::json::{self, Json};
use crate::lora::checkpoint::{
    ERR_RESUME_NEEDS_SAVED_PLAN, ERR_RESUME_PLAN_MISMATCH, MAX_JSON_BYTES, SavedTrainPlan,
    TrainerState, peek_trainer_state, peek_trainer_state_metadata,
};
use crate::lora::telemetry::TelemetryCliConfig;
use crate::lora::{
    CONFIG_FILE, DpoMemoryMode, LoraConfig, ScheduleTrainShape, chunked_logit_bytes,
    estimate_exact_activations_and_logits, modules_to_save_includes_lm_head,
};
use crate::nn::{
    ERR_SELECTIVE_FROZEN_LM_HEAD, ERR_SELECTIVE_UNSUPPORTED_MODEL, TrainingCheckpointSchedule,
};
use super::headers::{TrainHeaderTopology, inspect_train_header};
use crate::preflight::autotune::parse_byte_size;
use crate::preflight::{Facts, Need, estimate_weight_bytes, run_with_facts, weight_multiplier};
use crate::{Error, Result};
use kernels::metal::sys::fs::open_nofollow;
use std::io::Read;
use std::path::Path;

/// Parsed Slice T3 training-plan & Mode-A autotune CLI flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainPlanCliConfig {
    pub checkpoint_layers: Option<usize>,
    pub autotune: bool,
    pub mem_budget_bytes: Option<u64>,
    pub recalibrate: bool,
    pub no_autotune: bool,
}

impl TrainPlanCliConfig {
    pub fn probe_enabled(&self) -> bool {
        self.autotune || self.recalibrate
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

    /// Stage 1: pure CLI flag syntax & conflict validation (zero filesystem/model/cache I/O).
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
        if self.checkpoint_layers.is_some() {
            if checkpoint_every.is_some() || grad_checkpoint {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --checkpoint-layers cannot be combined with --checkpoint-every or --grad-checkpoint"
                )));
            }
            if preflight_only {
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
        if self.probe_enabled() {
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

    /// Stage 2: pre-mapping `--resume` peek & CLI-vs-saved `train_plan` validation (BEFORE opening
    /// model weights, ZERO training-cache syscalls).
    #[allow(clippy::too_many_arguments)]
    pub fn precheck_resume_state(
        &self,
        cmd: &str,
        is_dpo: bool,
        resume_dir: &Path,
        preflight_only: bool,
        has_data_flag: bool,
        batch_opt: Option<usize>,
        accum_opt: Option<usize>,
        checkpoint_every: Option<usize>,
        grad_checkpoint: bool,
    ) -> Result<TrainerState> {
        let state = if preflight_only {
            peek_trainer_state_metadata(resume_dir)?
        } else {
            peek_trainer_state(resume_dir, false)?
        };
        if state.uses_external_data && !has_data_flag {
            return Err(Error::InvalidArgument(format!(
                "--resume: checkpoint in {} requires --data <file>",
                resume_dir.display()
            )));
        }
        match &state.train_plan {
            None => {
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
                        SavedTrainPlan::Interval { .. } => {
                            return Err(Error::InvalidArgument(format!(
                                "{cmd}: {ERR_RESUME_PLAN_MISMATCH}"
                            )));
                        }
                    }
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
        if is_dpo
            && (self.checkpoint_layers.is_some_and(|n| n > 0) || self.probe_enabled())
            && let Some(idir) = init_adapter
            && adapter_dir_trains_lm_head(idir)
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

/// Inspect bounded `adapter_config.json` in `dir` to detect whether `modules_to_save` targets
/// `lm_head` before mapping weights.
pub fn adapter_dir_trains_lm_head(dir: &Path) -> bool {
    let Some(raw) = read_bounded_regular_optional(&dir.join(CONFIG_FILE), MAX_JSON_BYTES) else {
        return false;
    };
    let Ok(parsed) = json::parse_bytes(&raw) else {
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

/// Compute the detached pre-mapping Phase B [`Need`] strictly from bounded `trainer_state.json`
/// and bounded model headers (ZERO weight mapping, ZERO optimizer/adapter tensor loads, ZERO DPO
/// ref I/O, ZERO training-cache syscalls). Propagates header errors and refuses unavailable
/// activation geometry rather than billing zero bytes.
#[allow(clippy::too_many_arguments)]
pub fn detached_resume_need(
    model_path: &Path,
    offload_active: bool,
    state: &TrainerState,
    legacy_checkpoint_every: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
) -> Result<Need> {
    let base_weight_bytes = estimate_weight_bytes(model_path)?.saturating_mul(weight_multiplier());
    let total_trainable: u64 = state
        .params
        .iter()
        .map(|p| p.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64)))
        .fold(0u64, u64::saturating_add);
    let trainable_state_bytes = total_trainable.saturating_mul(20);
    let retained_grad_bytes = total_trainable.saturating_mul(4);

    let schedule = match &state.train_plan {
        Some(plan) => plan.to_schedule(),
        None => TrainingCheckpointSchedule::Interval(legacy_checkpoint_every),
    };
    let topo = inspect_train_header(model_path, offload_active)?;
    let (cw, rw) = (widths.0.max(1), widths.1.max(1));
    let activation_bytes = if let Some(spec) = topo.memory_spec.as_ref() {
        let shape = if is_dpo {
            let dpo = if schedule.is_active() {
                DpoMemoryMode::Sequential {
                    chosen_seq_len: cw,
                    rejected_seq_len: rw,
                    retained_grad_bytes,
                    needs_online_ref,
                }
            } else {
                DpoMemoryMode::Joint {
                    chosen_seq_len: cw,
                    rejected_seq_len: rw,
                }
            };
            ScheduleTrainShape {
                seq_len: cw.max(rw),
                batch: state.batch,
                dpo,
            }
        } else {
            ScheduleTrainShape {
                seq_len: cw,
                batch: state.batch,
                dpo: DpoMemoryMode::None,
            }
        };
        let (act, logits) = estimate_exact_activations_and_logits(spec, &schedule, shape);
        act.saturating_add(logits)
    } else {
        let ck = match schedule {
            TrainingCheckpointSchedule::Interval(n) => n,
            TrainingCheckpointSchedule::Mask(_) => {
                return Err(Error::Unsupported(ERR_SELECTIVE_UNSUPPORTED_MODEL.into()));
            }
        };
        if topo.model_arch == "qwen4exp" && ck == 0 {
            return Err(Error::InvalidArgument(
                "lora-train: Qwen4 requires a positive checkpoint interval (--grad-checkpoint or --checkpoint-every N)".into(),
            ));
        }
        if topo.num_layers == 0
            || topo.hidden_size == 0
            || topo.vocab_size == 0
            || topo.max_intermediate_size == 0
        {
            return Err(Error::Unsupported(format!(
                "detached --preflight-only --resume: unavailable activation geometry for model architecture {:?}",
                topo.model_arch
            )));
        }
        let seq_len = cw.max(rw);
        let s = |x: usize| u64::try_from(x).unwrap_or(u64::MAX);
        let layers_live = if ck == 0 {
            topo.num_layers
        } else {
            ck.min(topo.num_layers)
        };
        let tokens = s(state.batch).saturating_mul(s(seq_len));
        let per_layer = tokens.saturating_mul(4).saturating_mul(
            s(topo.hidden_size)
                .saturating_mul(32)
                .saturating_add(s(topo.max_intermediate_size).saturating_mul(12)),
        );
        let boundary = s(topo.num_layers)
            .saturating_mul(tokens)
            .saturating_mul(s(topo.hidden_size))
            .saturating_mul(s(topo.hc_count.max(1)))
            .saturating_mul(4);
        let attn_mask = s(topo.num_layers)
            .saturating_mul(s(state.batch))
            .saturating_mul(s(seq_len))
            .saturating_mul(s(seq_len))
            .saturating_mul(4);
        let dpo_mult = if is_dpo { 2u64 } else { 1u64 };
        let act = s(layers_live)
            .saturating_mul(per_layer)
            .saturating_add(boundary)
            .saturating_add(attn_mask)
            .saturating_mul(dpo_mult);
        act.saturating_add(chunked_logit_bytes(topo.vocab_size))
    };

    let need = Need {
        base_weight_bytes,
        trainable_state_bytes,
        activation_bytes,
        pool_bytes: crate::alloc::max_cached_bytes() as u64,
    };
    if topo.model_arch == "qwen4exp" && need.total() > (84u64 << 30) {
        return Err(Error::Unsupported(format!(
            "lora-train: Qwen4 estimated training peak {:.2} GiB exceeds 84.00 GiB",
            need.total() as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(need)
}

/// Detached pre-mapping `--preflight-only --resume` estimation: computes mask-aware Phase B
/// memory need strictly from bounded `trainer_state.json` + bounded model headers (ZERO weight
/// mapping, ZERO optimizer/adapter tensor loads, ZERO DPO ref I/O, ZERO training-cache syscalls).
#[allow(clippy::too_many_arguments)]
pub fn run_detached_resume_preflight(
    model_path: &Path,
    offload_active: bool,
    state: &TrainerState,
    legacy_checkpoint_every: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let need = detached_resume_need(
        model_path,
        offload_active,
        state,
        legacy_checkpoint_every,
        is_dpo,
        needs_online_ref,
        widths,
    )?;
    run_with_facts(&need, facts, skip_preflight, true)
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
