//! Streaming 4-file atomic LoRA trainer checkpoints (`adapter_model.safetensors`,
//! `adapter_config.json`, `optimizer_state.safetensors`, `trainer_state.json`) for 0-ULP
//! exact `--resume` (`docs/FP_CONTRACT_LORA_RESUME.md`).

mod ema_export;
mod ema_io;
mod ema_provenance;
mod ema_schema;
mod fs;
mod identity;
mod load;
mod nb_state;
mod optim_io;
mod periodic;
mod preference_objective;
mod riemannion_schema;
mod schema;
pub use riemannion_schema::RiemannionState;
mod train_plan;

pub use ema_export::verify_ema_export_dir_present;
pub use nb_state::{DPO_NB_RESUME, NB_RESUME_BANK_REQUIRED, NB_RESUME_LEGACY, NbCheckpointState, read_nb_peft_headers, verify_nb_checkpoint};
pub use ema_schema::{EMA_PAYLOAD_DOMAIN, EMA_STATE_FORMAT, EMA_STATE_VERSION, EmaCheckpointState};
pub(crate) use ema_io::verify_ema_state_file;
pub(crate) use ema_schema::is_ema_schema_error;
pub(crate) use fs::{open_safe_regular_file as open_bounded_checkpoint_file, read_capped_regular_file as read_bounded_checkpoint_file};
pub use fs::{
    MAX_JSON_BYTES, save_peft_atomic, save_peft_atomic_and_unlink_stale, unlink_stale_sidecars,
    write_atomic_file_checked,
};
pub use load::load_trainer_checkpoint;
pub(crate) use load::load_with_objective;
pub use preference_objective::{ERR_LORA_PREFERENCE_RESUME, ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective, PreferenceReferenceKind};
pub use periodic::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, LATEST_CHECKPOINT_FORMAT, LATEST_CHECKPOINT_VERSION,
    LatestCheckpoint, PeriodicCheckpointConfig, PeriodicSaveResult, parse_canonical_step_dir,
    periodic_parent_root, prune_old_checkpoints, read_latest_checkpoint, save_periodic_checkpoint,
    save_periodic_checkpoint_with_hook, step_dir_name, write_latest_checkpoint,
};
pub use schema::{
    AdamWState, LrScheduleState, OPTIMIZER_KIND_ADAMW, OPTIMIZER_STATE_FORMAT, OPTIMIZER_STATE_VERSION,
    ParamManifestEntry, SaveReason, TRAINER_STATE_FORMAT, TRAINER_STATE_VERSION, TrainerState,
    dataset_sha256, in_memory_model_sha256, model_arch_fingerprint,
};
pub use train_plan::{
    ERR_RESUME_NEEDS_SAVED_PLAN, ERR_RESUME_PLAN_MISMATCH, ERR_RESUME_SAC_NEEDS_SAVED_PLAN,
    SavedTrainPlan,
};

use super::{
    CONFIG_FILE, EMA_STATE_FILE, EmaState, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE,
    WEIGHTS_FILE, expected_ema_updates,
};
use crate::json;
use crate::nn::LlamaModel;
use crate::optim::{
    AdamW, LrSchedule, LrScheduleKind, OptimizerKind, TrainerOptimizer,
    RIEMANNION_BETA, RIEMANNION_MATH_VERSION, RIEMANNION_NS_STEPS,
};
use crate::{Array, Dtype, Error, Result};
use ema_export::{PlannedEmaRetirement, StagedEmaExport};
use ema_provenance::probe_prior_ema_export_status;
use ema_schema::{
    EMA_META_KEY_CHECKPOINT_ID, EMA_META_KEY_COMPLETED_STEPS, EMA_META_KEY_FORMAT,
    EMA_META_KEY_PARAM_COUNT, EMA_META_KEY_UPDATES, EMA_META_KEY_VERSION,
};
use fs::{
    StagedGuard, check_required_file, check_required_files, ensure_safe_existing_dir, ensure_safe_output_dir,
    read_capped_regular_file, rename_one_staged, sync_dir, verify_staged_files_ready,
};
pub(crate) use preference_objective::{APO_DOWN, TOKEN_WEIGHTED};
use identity::{compute_checkpoint_id, verify_checkpoint_id};
use schema::{dtype_str, model_wsp_patch_digest, short16};
use std::path::Path;

/// Metadata supplied when saving a full 4-file LoRA trainer checkpoint.
#[derive(Clone, Debug)]
pub struct TrainerCheckpointMeta {
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub dataset_sha256: String,
    pub uses_external_data: bool,
    pub raw_mode: bool,
    pub no_append_eos: bool,
    pub peft_experts: bool,
    pub batch: usize,
    pub accum: usize,
    pub next_example_idx: usize,
    pub dataset_len: usize,
    pub schedule: LrSchedule,
    /// Optional consumed-only activation checkpointing plan (`None` = legacy v1 omission;
    /// `Some` = validated against `model.(checkpoint_every, checkpoint_mask)` and bound into `checkpoint_id`).
    pub train_plan: Option<SavedTrainPlan>,
}

/// Expectations verified fail-closed when resuming from a checkpoint directory.
/// `None` optional fields inherit from `trainer_state.json`; `Some(v)` fields are verified
/// bit-exact (`f32::to_bits()` for floats) and fail closed on any mismatch.
#[derive(Clone, Debug)]
pub struct ResumeExpectations {
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub dataset_sha256: String,
    pub dataset_len: usize,
    pub raw_mode: Option<bool>,
    pub no_append_eos: Option<bool>,
    pub peft_experts: Option<bool>,
    pub batch: Option<usize>,
    pub accum: Option<usize>,
    pub total_steps: Option<usize>,
    pub lr_schedule_kind: Option<LrScheduleKind>,
    pub max_lr: Option<f32>,
    pub min_lr: Option<f32>,
    pub warmup_steps: Option<usize>,
    pub loraplus_lr_ratio: Option<f32>,
    pub weight_decay: Option<f32>,
    pub optimizer_kind: Option<OptimizerKind>,
    pub seed: Option<u64>,
    /// When `false` (CLI `--resume`), refuses checkpoints with `completed_steps == total_steps`.
    pub allow_completed: bool,
    /// Optional CLI command prefix (`"lora-train"` / `"dpo-train"`) for exact CLI mismatch errors.
    pub cli_cmd: Option<&'static str>,
    /// Explicit CLI `--checkpoint-every N` assertion.
    pub expected_checkpoint_every: Option<usize>,
    /// Explicit CLI `--grad-checkpoint` (`Interval(1)`) assertion (validated independently).
    pub expected_grad_checkpoint: bool,
    /// Explicit CLI `--checkpoint-layers N` assertion.
    pub expected_checkpoint_layers: Option<usize>,
    /// Explicit CLI `--sac` assertion.
    pub expected_sac: bool,
    /// Reject routed-experts adapters before mutating `model` (set by `DpoTrainer::from_checkpoint`).
    pub reject_routed_experts: bool,
    /// Refuse positive selective checkpoint masks when the adapter trains `lm_head` (DPO).
    pub require_frozen_lm_head_for_selective: bool,
    /// Explicit CLI `--ema-decay` bits assertion on resume (`None` = inherit).
    pub ema_decay_bits: Option<u32>,
    /// Explicit CLI `--ema-start-step` assertion on resume (`None` = inherit).
    pub ema_start_step: Option<u64>,
    /// Optional pre-mapping peeked `checkpoint_id` pinned across peek -> restore to refuse
    /// concurrent generation replacement before mutating `model`.
    pub expected_checkpoint_id: Option<String>,
    /// NB sidecar binding pinned across header admission and detached restore.
    pub expected_nb_lora: Option<NbCheckpointState>,
    /// Optional pre-mapping resolved EMA selection (`Some(None)` = EMA absent,
    /// `Some(Some((decay_bits, start_step)))` = EMA active) pinned across peek -> restore.
    pub expected_ema: Option<Option<(u32, u64)>>,
}

impl ResumeExpectations {
    /// Default expectations matching only the mandatory model, tokenizer, and dataset digests
    /// (all optional hyperparameters inherit from `trainer_state.json`).
    pub fn new(base_model_sha256: String, tokenizer_sha256: String, dataset_sha256: String, dataset_len: usize) -> Self {
        ResumeExpectations {
            base_model_sha256,
            tokenizer_sha256,
            dataset_sha256,
            dataset_len,
            raw_mode: None,
            no_append_eos: None,
            peft_experts: None,
            batch: None,
            accum: None,
            total_steps: None,
            lr_schedule_kind: None,
            max_lr: None,
            min_lr: None,
            warmup_steps: None,
            loraplus_lr_ratio: None,
            weight_decay: None,
            optimizer_kind: None,
            seed: None,
            allow_completed: false,
            cli_cmd: None,
            expected_checkpoint_every: None,
            expected_grad_checkpoint: false,
            expected_checkpoint_layers: None,
            expected_sac: false,
            reject_routed_experts: false,
            require_frozen_lm_head_for_selective: false,
            ema_decay_bits: None,
            ema_start_step: None,
            expected_checkpoint_id: None,
            expected_nb_lora: None,
            expected_ema: None,
        }
    }
}

/// State returned by [`load_trainer_checkpoint`] after installing the restored adapter into `model`.
pub struct LoadedTrainerCheckpoint {
    pub trainer: LoraTrainer,
    pub schedule: LrSchedule,
    pub completed_steps: usize,
    pub next_example_idx: usize,
    pub epoch: usize,
    pub dataset_len: usize,
    pub batch: usize,
    pub accum: usize,
    pub peft_experts: bool,
    pub raw_mode: bool,
    pub no_append_eos: bool,
    pub loraplus_lr_ratio: f32,
    pub seed: u64,
    pub state: TrainerState,
}

pub(super) fn torn_err(dir: &Path, file: &str, expected: &str, actual: &str) -> Error {
    Error::Format(format!(
        "lora checkpoint: torn at '{}': '{file}' sha256 mismatch ({}!={})",
        dir.display(),
        short16(expected),
        short16(actual)
    ))
}

pub(super) fn drift_err(field: &str, exp: impl std::fmt::Display, act: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("lora resume: {field} mismatch (ckpt {exp}, cur {act})"))
}

pub(super) fn param_err(what: &str, k: usize, detail: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("lora resume: {what} mismatch at {k} ({detail})"))
}

/// Safely inspect `dir/trainer_state.json` (checking directory safety, presence of all 4 files,
/// 16 MiB cap, strict RFC 8259 schema, and step bounds) before loading tensors or tokenizing data.
pub fn peek_trainer_state(dir: &Path, allow_completed: bool) -> Result<TrainerState> {
    peek_trainer_state_with_presence(dir, allow_completed).map(|(state, _)| state)
}

impl TrainerState {
    /// Verify that this parsed manifest matches its stored v1 checkpoint ID.
    pub fn verify_checkpoint_id(&self) -> Result<()> {
        verify_checkpoint_id(self)
    }
}

/// Read bounded, validated trainer metadata for memory estimates, including completed runs.
/// Only `trainer_state.json` is required.
pub fn peek_trainer_state_metadata(dir: &Path) -> Result<TrainerState> {
    ensure_safe_existing_dir(dir)?;
    let (state, _) = read_trainer_state(dir, true)?;
    verify_checkpoint_id(&state)?;
    Ok(state)
}

pub(super) fn peek_trainer_state_with_presence(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    let result = read_trainer_state_for_load(dir, allow_completed)?;
    verify_checkpoint_id(&result.0)?;
    Ok(result)
}

pub(super) use riemannion_schema::peek_trainer_state_for_cli;

pub(super) fn peek_trainer_step_window(dir: &Path) -> Result<(usize, usize)> {
    ensure_safe_existing_dir(dir)?;
    let (state, _) = read_trainer_state(dir, true)?;
    Ok((state.completed_steps as usize, state.lr_schedule.total_steps))
}

pub(super) fn read_trainer_state_for_load(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    ensure_safe_existing_dir(dir)?;
    let result = read_trainer_state(dir, allow_completed)?;
    check_required_files(dir)?;
    Ok(result)
}

pub(super) fn check_trainer_state_not_completed(
    dir: &Path,
    state: &TrainerState,
    allow_completed: bool,
) -> Result<()> {
    let step_done = state.completed_steps as usize;
    let total_steps = state.lr_schedule.total_steps;
    if !allow_completed && step_done == total_steps {
        return Err(Error::InvalidArgument(format!(
            "--resume: {} already completed {step_done}/{total_steps} steps (use --init-adapter {})",
            dir.display(),
            dir.display()
        )));
    }
    Ok(())
}

fn read_trainer_state(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    let result = read_trainer_state_unbound(dir, allow_completed)?;
    result.0.verify_optimizer_tag(true)?;
    Ok(result)
}

fn read_trainer_state_unbound(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    check_required_file(dir, TRAINER_STATE_FILE)?;
    let state_path = dir.join(TRAINER_STATE_FILE);
    let bytes = read_capped_regular_file(&state_path, MAX_JSON_BYTES)?;
    let parsed = json::parse_bytes(&bytes)?;
    let (state, wsp_patch_digest_present) = TrainerState::from_json_with_presence(&parsed)?;
    let step_done = state.completed_steps as usize;
    let total_steps = state.lr_schedule.total_steps;
    if step_done > total_steps {
        return Err(Error::Format(format!(
            "--resume: corrupt trainer_state.json in {}: step_done ({step_done}) > total_steps ({total_steps})",
            dir.display()
        )));
    }
    check_trainer_state_not_completed(dir, &state, allow_completed)?;
    Ok((state, wsp_patch_digest_present))
}

/// Save a PEFT-compatible 4-file (or 5-file with EMA) atomic trainer checkpoint.
pub fn save_trainer_checkpoint(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
) -> Result<()> {
    trainer.ensure_no_pending()?;
    save_trainer_checkpoint_parts(
        dir,
        model,
        trainer.optimizer(),
        trainer.loraplus_lr_ratio(),
        trainer.dropout_step(),
        trainer.ema(),
        meta,
        None,
        None,
        None::<fn(&[&Path]) -> Result<()>>,
    )
}

/// Save an atomic trainer checkpoint recording an optional [`SaveReason`] in `trainer_state.json`.
pub fn save_trainer_checkpoint_with_reason(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
    save_reason: Option<SaveReason>,
) -> Result<()> {
    trainer.ensure_no_pending()?;
    save_trainer_checkpoint_parts(
        dir,
        model,
        trainer.optimizer(),
        trainer.loraplus_lr_ratio(),
        trainer.dropout_step(),
        trainer.ema(),
        meta,
        save_reason,
        None,
        None::<fn(&[&Path]) -> Result<()>>,
    )
}

/// Test hook exposing staged partial paths right before the atomic rename phase so tests can
/// verify pre-commit swap refusal without modifying `dir`.
#[doc(hidden)]
pub fn save_trainer_checkpoint_with_precommit_hook<F>(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
    hook: F,
) -> Result<()>
where
    F: FnOnce(&[&Path]) -> Result<()>,
{
    trainer.ensure_no_pending()?;
    save_trainer_checkpoint_parts(
        dir,
        model,
        trainer.optimizer(),
        trainer.loraplus_lr_ratio(),
        trainer.dropout_step(),
        trainer.ema(),
        meta,
        None,
        None,
        Some(hook),
    )
}

/// Shared zero-clone save entry point used by both [`LoraTrainer`] and [`crate::dpo::DpoTrainer`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_trainer_checkpoint_parts<F>(
    dir: &Path,
    model: &LlamaModel,
    opt: &TrainerOptimizer,
    loraplus_lr_ratio: f32,
    dropout_step: u32,
    ema_opt: Option<&EmaState>,
    meta: &TrainerCheckpointMeta,
    save_reason: Option<SaveReason>,
    objective: Option<&PreferenceObjective>,
    precommit_hook: Option<F>,
) -> Result<()>
where
    F: FnOnce(&[&Path]) -> Result<()>,
{
    if let Some(record) = objective {
        record.validate()?;
    }
    let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to checkpoint".into()))?;
    ad.check_model(model)?;
    if ad.nb_basis_sha256().is_some()
        && let Some(reason) = nb_state::incompatible_extension(ema_opt.is_some(), objective.is_some())
    {
        return Err(Error::InvalidArgument(reason.into()));
    }
    if let Some(plan) = &meta.train_plan {
        plan.validate_matches_model(model)?;
    }
    let wsp_patch_digest = model_wsp_patch_digest(
        model,
        "lora checkpoint: refusing to save from a WSP-mutated model without a canonical wsp_patch_digest",
    )?;
    if meta.batch == 0 || meta.accum == 0 || meta.dataset_len == 0 {
        return Err(Error::InvalidArgument("lora checkpoint: batch, accum, and dataset_len must be >= 1".into()));
    }
    let completed_steps = opt.steps();
    if completed_steps != dropout_step {
        return Err(Error::InvalidArgument(format!("lora checkpoint: {} steps ({completed_steps}) != dropout_step ({dropout_step})", if opt.kind() == OptimizerKind::AdamW { "AdamW" } else { "Riemannion" })));
    }
    let expected_next = (completed_steps as usize)
        .checked_mul(meta.batch)
        .and_then(|v| v.checked_mul(meta.accum))
        .ok_or_else(|| Error::InvalidArgument("lora checkpoint: next_example_idx overflows usize".into()))?;
    if meta.next_example_idx != expected_next {
        return Err(Error::InvalidArgument(format!(
            "lora checkpoint: next_example_idx ({}) != completed_steps * batch * accum ({expected_next})",
            meta.next_example_idx
        )));
    }
    let LrSchedule { kind, max_lr, min_lr, warmup_steps, total_steps } = meta.schedule;
    LrSchedule::new(kind, max_lr, min_lr, warmup_steps, total_steps)?;
    if (completed_steps as usize) > total_steps {
        return Err(Error::InvalidArgument(format!(
            "lora checkpoint: completed_steps ({completed_steps}) > lr_schedule.total_steps ({total_steps})"
        )));
    }
    let params = ad.params();
    let param_names = ad.param_names();
    let saved_dtypes = ad.param_saved_storage_dtypes();
    let m_arrs = opt.momentum();
    let v_arrs = if let Some(o) = opt.adamw() {
        AdamW::validate_hyperparameters(o.lr, o.b1, o.b2, o.eps, o.weight_decay, "lora checkpoint")?;
        Some(o.moments().1)
    } else {
        None
    };
    if let Some(o) = opt.riemannion() {
        o.config().validate(o.lr)?;
        super::riemannion_elig::validate_riemannion_adapter(model, ad, loraplus_lr_ratio, false)?;
        crate::optim::Riemannion::validate_full_rank_pairs(&params)?;
    }
    if params.len() != param_names.len() || params.len() != m_arrs.len() || v_arrs.is_some_and(|v| params.len() != v.len()) {
        return Err(Error::InvalidArgument("lora checkpoint: adapter params and optimizer moments mismatch".into()));
    }
    for moment in std::iter::once(m_arrs).chain(v_arrs) {
        for (k, (p, m)) in params.iter().zip(moment).enumerate() {
            if m.dtype() != Dtype::F32 {
                return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moments at {k} must have dtype F32")));
            }
            if m.shape() != p.shape() {
                return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moment shape does not match parameter {k}")));
            }
            if m.device() != p.device() {
                return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moment device does not match parameter {k}")));
            }
        }
    }

    // Prevalidate EMA state and stream non-circular ema_payload_sha256 before touching `dir`.
    let ema_ckpt_state = if let Some(ema) = ema_opt {
        let cfg = ema.config();
        if cfg.start_step() == 0 || cfg.start_step() > total_steps as u64 {
            return Err(Error::InvalidArgument(format!(
                "lora checkpoint: ema start_step ({}) out of range 1..={total_steps}",
                cfg.start_step()
            )));
        }
        let expected_updates = expected_ema_updates(u64::from(completed_steps), cfg.start_step())
            .ok_or_else(|| Error::InvalidArgument("lora checkpoint: ema update count overflows".into()))?;
        if ema.updates() != expected_updates {
            return Err(Error::InvalidArgument(format!(
                "lora checkpoint: ema updates ({}) != expected {expected_updates}",
                ema.updates()
            )));
        }
        let shadows = ema.shadows();
        if shadows.len() != params.len() {
            return Err(Error::InvalidArgument("lora checkpoint: EMA shadow count does not match adapter params".into()));
        }
        for (k, (s, p)) in shadows.iter().zip(&params).enumerate() {
            if s.dtype() != Dtype::F32 || s.shape() != p.shape() || s.device() != p.device() {
                return Err(Error::InvalidArgument(format!("lora checkpoint: EMA shadow {k} does not match parameter")));
            }
        }
        let ema_payload_sha256 = ema_io::compute_ema_payload_sha256(&param_names, shadows)?;
        Some(EmaCheckpointState {
            decay_bits: cfg.decay_bits(),
            ema_payload_sha256,
            start_step: cfg.start_step(),
            updates: ema.updates(),
        })
    } else {
        None
    };

    let manifest: Vec<ParamManifestEntry> = param_names
        .iter()
        .zip(&params)
        .zip(&saved_dtypes)
        .map(|((name, p), &sdt)| ParamManifestEntry {
            name: name.clone(),
            shape: p.shape().to_vec(),
            dtype: dtype_str(p.dtype()).to_string(),
            saved_storage_dtype: sdt.map(|d| dtype_str(d).to_string()),
        })
        .collect();

    let lr_mults_vec = ad.param_lr_mults_for_model(model, loraplus_lr_ratio)?;
    let wd_mults_vec = ad.param_wd_mults();
    let lr_mults_bits: Vec<_> = lr_mults_vec.iter().map(|c| c.to_bits()).collect();
    let wd_mults_bits: Vec<_> = wd_mults_vec.iter().map(|c| c.to_bits()).collect();
    let adamw_state = opt.adamw().map(|o| AdamWState {
        b1_bits: o.b1.to_bits(),
        b2_bits: o.b2.to_bits(),
        eps_bits: o.eps.to_bits(),
        weight_decay_bits: o.weight_decay.to_bits(),
        loraplus_lr_ratio_bits: loraplus_lr_ratio.to_bits(),
        lr_mults_bits: lr_mults_bits.clone(),
        wd_mults_bits: wd_mults_bits.clone(),
    });
    let riemannion_state = opt.riemannion().map(|o| RiemannionState {
        math_version: RIEMANNION_MATH_VERSION,
        beta_bits: RIEMANNION_BETA.to_bits(),
        ns_steps: RIEMANNION_NS_STEPS,
        weight_decay_bits: o.config().weight_decay.to_bits(),
        grad_clip_bits: o.config().grad_clip.map(f32::to_bits),
        lr_mults_bits,
        wd_mults_bits,
    });
    let lr_sched_state = LrScheduleState::from_schedule(meta.schedule);
    let peft_type = if ad.is_ia3() { "IA3".to_string() } else { "LORA".to_string() };
    let dropout_bits = ad.config.dropout.to_bits();
    let arch_fp = model_arch_fingerprint(model);

    // Scope 1: Validate & materialize live PEFT tensors/config BEFORE creating `dir`, then ensure
    // `dir`, probe/pre-validate EMA retirement, stage live PEFT files, and drop projected PEFT
    // tensors before staging optimizer/EMA.
    let (prior_ema, planned_retirement, staged_model, adapter_model_sha256, staged_cfg, adapter_config_sha256) = {
        let (peft_tensors, cfg_text) = ad.peft_tensors_and_config(meta.peft_experts)?;
        ensure_safe_output_dir(dir)?;
        let prior_ema = probe_prior_ema_export_status(dir)?;
        let planned_retirement = match ema_opt {
            None => PlannedEmaRetirement::plan(&prior_ema, true, true),
            Some(ema) if ema.updates() == 0 => PlannedEmaRetirement::plan(&prior_ema, false, true),
            Some(_) => PlannedEmaRetirement::plan(&prior_ema, false, false),
        };
        planned_retirement.verify_ready(dir)?;
        let mut sm = StagedGuard::create(dir, WEIGHTS_FILE)?;
        let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        let m_sha = sm.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
        let mut sc = StagedGuard::create(dir, CONFIG_FILE)?;
        let c_sha = sc.write_bytes_and_sync(cfg_text.as_bytes())?;
        (prior_ema, planned_retirement, sm, m_sha, sc, c_sha)
    };

    let mut state = TrainerState {
        checkpoint_id: String::new(),
        adapter_model_sha256,
        adapter_config_sha256,
        optimizer_state_sha256: String::new(),
        base_model_sha256: meta.base_model_sha256.clone(),
        wsp_patch_digest,
        tokenizer_sha256: meta.tokenizer_sha256.clone(),
        model_arch_fingerprint: arch_fp,
        peft_type,
        peft_experts: meta.peft_experts,
        seed: ad.config.seed,
        dropout_bits,
        completed_steps,
        dropout_step,
        next_example_idx: meta.next_example_idx,
        dataset_len: meta.dataset_len,
        epoch: meta.next_example_idx / meta.dataset_len,
        dataset_sha256: meta.dataset_sha256.clone(),
        uses_external_data: meta.uses_external_data,
        raw_mode: meta.raw_mode,
        no_append_eos: meta.no_append_eos,
        batch: meta.batch,
        accum: meta.accum,
        lr_schedule: lr_sched_state,
        optimizer_kind: opt.kind().as_str().into(),
        save_reason,
        train_plan: meta.train_plan.clone(),
        ema: ema_ckpt_state,
        preference_objective: objective.cloned(),
        nb_lora: ad.nb_basis_sha256().map(|basis| NbCheckpointState {
            basis_sha256: basis.to_owned(),
            // The sidecar stores checkpoint_id, which binds only the basis digest.
            state_sha256: String::new(),
        }),
        adamw: adamw_state,
        riemannion: riemannion_state,
        params: manifest,
    };
    state.checkpoint_id = compute_checkpoint_id(&state);

    // Scope 2: Stage optimizer_state.safetensors.
    let steps_str = completed_steps.to_string();
    let count_str = param_names.len().to_string();
    let staged_opt = {
        let m_names: Vec<_> = param_names.iter().map(|name| format!("m.{name}")).collect();
        let v_names: Vec<_> = v_arrs.into_iter().flat_map(|_| param_names.iter().map(|name| format!("v.{name}"))).collect();
        let mut opt_refs = Vec::with_capacity(m_names.len() + v_names.len());
        for (k, m) in m_arrs.iter().enumerate() {
            opt_refs.push((m_names[k].as_str(), m));
            if let Some(v) = v_arrs {
                opt_refs.push((v_names[k].as_str(), &v[k]));
            }
        }
        let mut opt_meta = vec![
            ("format", OPTIMIZER_STATE_FORMAT),
            ("version", OPTIMIZER_STATE_VERSION),
            ("checkpoint_id", state.checkpoint_id.as_str()),
            ("completed_steps", steps_str.as_str()),
            ("param_count", count_str.as_str()),
        ];
        if state.riemannion.is_some() {
            opt_meta.push(("optimizer_kind", OptimizerKind::Riemannion.as_str()));
        }
        let mut so = StagedGuard::create(dir, OPTIMIZER_STATE_FILE)?;
        state.optimizer_state_sha256 = so.write_safetensors_and_sync(&opt_refs, &opt_meta)?;
        so
    };

    // Scope 3: Stage optional 5th sidecar (ema_state.safetensors) and optional <dir>/ema/ PEFT export.
    let mut staged_ema_opt = None;
    let mut staged_ema_export = None;
    if let (Some(ema), Some(ema_meta)) = (ema_opt, &state.ema) {
        let updates_str = ema_meta.updates.to_string();
        let ema_names: Vec<String> = param_names.iter().map(|n| format!("e.{n}")).collect();
        let ema_refs: Vec<(&str, &Array)> = ema_names
            .iter()
            .zip(ema.shadows())
            .map(|(n, a)| (n.as_str(), a))
            .collect();
        let sidecar_meta = [
            (EMA_META_KEY_FORMAT, EMA_STATE_FORMAT),
            (EMA_META_KEY_VERSION, EMA_STATE_VERSION),
            (EMA_META_KEY_CHECKPOINT_ID, state.checkpoint_id.as_str()),
            (EMA_META_KEY_COMPLETED_STEPS, steps_str.as_str()),
            (EMA_META_KEY_UPDATES, updates_str.as_str()),
            (EMA_META_KEY_PARAM_COUNT, count_str.as_str()),
        ];
        let mut se = StagedGuard::create(dir, EMA_STATE_FILE)?;
        let _ = se.write_safetensors_and_sync(&ema_refs, &sidecar_meta)?;
        staged_ema_opt = Some(se);
        if ema.updates() > 0 {
            staged_ema_export = Some(StagedEmaExport::stage(
                dir,
                &prior_ema,
                ad,
                ema.shadows(),
                meta.peft_experts,
            )?);
        }
    }

    let staged_nb = if let Some(nb) = &mut state.nb_lora {
        let (stage, digest) =
            nb_state::stage(dir, &state.checkpoint_id, &nb.basis_sha256, &param_names, &params)?;
        nb.state_sha256 = digest;
        Some(stage)
    } else {
        None
    };

    // Stage 4: trainer_state.json (barrier)
    let state_text = state.to_json();
    let mut staged_state = StagedGuard::create(dir, TRAINER_STATE_FILE)?;
    let _ = staged_state.write_bytes_and_sync(state_text.as_bytes())?;

    if let Some(hook) = precommit_hook {
        let mut paths = vec![
            staged_model.partial_path(),
            staged_cfg.partial_path(),
            staged_opt.partial_path(),
        ];
        if let Some(ref se) = staged_ema_opt {
            paths.push(se.partial_path());
        }
        if let Some(ref nb) = staged_nb { paths.push(nb.partial_path()); }
        paths.push(staged_state.partial_path());
        if let Some(ref exp) = staged_ema_export {
            paths.extend(exp.staged_paths());
        }
        hook(&paths)?;
    }

    // Pre-validate ALL staged top-level files, staged `<dir>/ema/` child identities/destinations,
    // and obsolete EMA retirement targets strictly BEFORE the first live rename.
    let mut staged_top = vec![staged_model, staged_cfg, staged_opt];
    if let Some(se) = staged_ema_opt {
        staged_top.push(se);
    }
    staged_top.extend(staged_nb);
    staged_top.push(staged_state);
    verify_staged_files_ready(dir, &mut staged_top)?;
    if let Some(ref mut ema_export) = staged_ema_export {
        ema_export.verify_ready()?;
    }
    planned_retirement.verify_ready(dir)?;
    if state.nb_lora.is_none() {
        fs::ensure_safe_target_file(&dir.join(crate::lora::NB_LORA_STATE_FILE))?;
    }

    // Commit in order:
    // adapter_model -> adapter_config -> optimizer_state -> [ema_state -> <dir>/ema/ | retirement] -> trainer_state (barrier) -> dir.sync_all().
    let last_idx = staged_top.len() - 1;
    for s in &mut staged_top[..last_idx] {
        rename_one_staged(s)?;
    }
    if let Some(ema_export) = staged_ema_export {
        ema_export.commit()?;
    }
    planned_retirement.execute(dir)?;
    if state.nb_lora.is_none() {
        fs::remove_nb_sidecar(dir)?;
    }
    rename_one_staged(&mut staged_top[last_idx])?;
    sync_dir(dir)?;
    Ok(())
}

impl LoraTrainer {
    /// Save a streaming 4-file atomic trainer checkpoint into `dir`.
    pub fn save_checkpoint(
        &self,
        dir: impl AsRef<Path>,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
    ) -> Result<()> {
        save_trainer_checkpoint(dir.as_ref(), model, self, meta)
    }

    /// Save a streaming 4-file atomic trainer checkpoint into `dir` with an explicit [`SaveReason`].
    pub fn save_checkpoint_with_reason(
        &self,
        dir: impl AsRef<Path>,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
        save_reason: Option<SaveReason>,
    ) -> Result<()> {
        save_trainer_checkpoint_with_reason(dir.as_ref(), model, self, meta, save_reason)
    }

    /// Restore a [`LoraTrainer`] and its adapter into `model` from a 4-file checkpoint in `dir`.
    pub fn from_checkpoint(
        dir: impl AsRef<Path>,
        model: &mut LlamaModel,
        expect: &ResumeExpectations,
    ) -> Result<LoadedTrainerCheckpoint> {
        load_trainer_checkpoint(dir.as_ref(), model, expect)
    }

    /// Restore the exact masters and frozen basis of an NB-LoRA checkpoint.
    pub fn from_null_basis_checkpoint(
        dir: impl AsRef<Path>,
        model: &mut LlamaModel,
        expect: &ResumeExpectations,
        basis: &crate::lora::null_basis::NullBasisSpec,
    ) -> Result<LoadedTrainerCheckpoint> {
        load::load_trainer_checkpoint_inner(dir.as_ref(), model, expect, Some(basis), None)
    }
}
