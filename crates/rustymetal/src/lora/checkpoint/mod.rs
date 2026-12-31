//! Streaming 4-file atomic LoRA trainer checkpoints (`adapter_model.safetensors`,
//! `adapter_config.json`, `optimizer_state.safetensors`, `trainer_state.json`) for 0-ULP
//! exact `--resume` (`docs/FP_CONTRACT_LORA_RESUME.md`).

mod fs;
mod load;
mod optim_io;
mod periodic;
mod schema;
mod train_plan;

pub use fs::{MAX_JSON_BYTES, save_peft_atomic, unlink_stale_sidecars, write_atomic_file_checked};
pub use load::load_trainer_checkpoint;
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
pub use train_plan::{ERR_RESUME_NEEDS_SAVED_PLAN, ERR_RESUME_PLAN_MISMATCH, SavedTrainPlan};

use super::{CONFIG_FILE, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::json;
use crate::nn::LlamaModel;
use crate::optim::{AdamW, LrSchedule, LrScheduleKind};
use crate::{Array, Dtype, Error, Result};
use fs::{
    StagedGuard, check_required_files, commit_staged_files, ensure_safe_existing_dir,
    ensure_safe_output_dir, read_capped_regular_file,
};
use schema::{compute_checkpoint_id, dtype_str, model_wsp_patch_digest, short16};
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
    /// Reject routed-experts adapters before mutating `model` (set by `DpoTrainer::from_checkpoint`).
    pub reject_routed_experts: bool,
    /// Refuse positive selective checkpoint masks when the adapter trains `lm_head` (DPO).
    pub require_frozen_lm_head_for_selective: bool,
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
            seed: None,
            allow_completed: false,
            cli_cmd: None,
            expected_checkpoint_every: None,
            expected_grad_checkpoint: false,
            expected_checkpoint_layers: None,
            reject_routed_experts: false,
            require_frozen_lm_head_for_selective: false,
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

/// Read bounded, validated trainer metadata for memory estimates, including completed runs.
/// Only `trainer_state.json` is required.
pub fn peek_trainer_state_metadata(dir: &Path) -> Result<TrainerState> {
    ensure_safe_existing_dir(dir)?;
    read_trainer_state(dir, true).map(|(state, _)| state)
}

pub(super) fn peek_trainer_state_with_presence(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    ensure_safe_existing_dir(dir)?;
    check_required_files(dir)?;
    read_trainer_state(dir, allow_completed)
}

fn read_trainer_state(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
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
    if !allow_completed && step_done == total_steps {
        return Err(Error::InvalidArgument(format!(
            "--resume: {} already completed {step_done}/{total_steps} steps (use --init-adapter {})",
            dir.display(),
            dir.display()
        )));
    }
    Ok((state, wsp_patch_digest_present))
}

/// Save a PEFT-compatible 4-file atomic trainer checkpoint (`adapter_model.safetensors`,
/// `adapter_config.json`, `optimizer_state.safetensors`, `trainer_state.json`).
pub fn save_trainer_checkpoint(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
) -> Result<()> {
    save_trainer_checkpoint_inner(dir, model, trainer, meta, None, None::<fn(&[&Path]) -> Result<()>>)
}

/// Save a 4-file atomic trainer checkpoint recording an optional [`SaveReason`] in `trainer_state.json`.
pub fn save_trainer_checkpoint_with_reason(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
    save_reason: Option<SaveReason>,
) -> Result<()> {
    save_trainer_checkpoint_inner(dir, model, trainer, meta, save_reason, None::<fn(&[&Path]) -> Result<()>>)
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
    save_trainer_checkpoint_inner(dir, model, trainer, meta, None, Some(hook))
}

fn save_trainer_checkpoint_inner<F>(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
    save_reason: Option<SaveReason>,
    precommit_hook: Option<F>,
) -> Result<()>
where
    F: FnOnce(&[&Path]) -> Result<()>,
{
    trainer.ensure_no_pending()?;
    let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to checkpoint".into()))?;
    ad.check_model(model)?;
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
    let opt = trainer.opt();
    let completed_steps = opt.steps();
    let dropout_step = trainer.dropout_step();
    if completed_steps != dropout_step {
        return Err(Error::InvalidArgument(format!("lora checkpoint: AdamW steps ({completed_steps}) != dropout_step ({dropout_step})")));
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
    AdamW::validate_hyperparameters(opt.lr, opt.b1, opt.b2, opt.eps, opt.weight_decay, "lora checkpoint")?;
    let params = ad.params();
    let param_names = ad.param_names();
    let saved_dtypes = ad.param_saved_storage_dtypes();
    let (m_arrs, v_arrs) = opt.moments();
    if params.len() != param_names.len() || params.len() != m_arrs.len() || params.len() != v_arrs.len() {
        return Err(Error::InvalidArgument("lora checkpoint: adapter params and optimizer moments mismatch".into()));
    }
    for (k, (p, (m, v))) in params.iter().zip(m_arrs.iter().zip(v_arrs)).enumerate() {
        if m.dtype() != Dtype::F32 || v.dtype() != Dtype::F32 {
            return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moments at {k} must have dtype F32")));
        }
        if m.shape() != p.shape() || v.shape() != p.shape() {
            return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moment shape does not match parameter {k}")));
        }
        if m.device() != p.device() || v.device() != p.device() {
            return Err(Error::InvalidArgument(format!("lora checkpoint: optimizer moment device does not match parameter {k}")));
        }
    }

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

    let lr_mults_vec = ad.param_lr_mults_for_model(model, trainer.loraplus_lr_ratio())?;
    let wd_mults_vec = ad.param_wd_mults();
    let adamw_state = AdamWState {
        b1_bits: opt.b1.to_bits(),
        b2_bits: opt.b2.to_bits(),
        eps_bits: opt.eps.to_bits(),
        weight_decay_bits: opt.weight_decay.to_bits(),
        loraplus_lr_ratio_bits: trainer.loraplus_lr_ratio().to_bits(),
        lr_mults_bits: lr_mults_vec.iter().map(|&c| c.to_bits()).collect(),
        wd_mults_bits: wd_mults_vec.iter().map(|&c| c.to_bits()).collect(),
    };
    let lr_sched_state = LrScheduleState::from_schedule(meta.schedule);
    let peft_type = if ad.is_ia3() { "IA3".to_string() } else { "LORA".to_string() };
    let dropout_bits = ad.config.dropout.to_bits();
    let arch_fp = model_arch_fingerprint(model);
    let (peft_tensors, cfg_text) = ad.peft_tensors_and_config(meta.peft_experts)?;
    ensure_safe_output_dir(dir)?;

    // Stage 1: adapter_model.safetensors
    let mut staged_model = StagedGuard::create(dir, WEIGHTS_FILE)?;
    let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    let adapter_model_sha256 = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;

    // Stage 2: adapter_config.json
    let mut staged_cfg = StagedGuard::create(dir, CONFIG_FILE)?;
    let adapter_config_sha256 = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;

    // Deterministic checkpoint_id (ensures save->load->save yields identical optimizer_state.safetensors bytes).
    let checkpoint_id = compute_checkpoint_id(
        &adapter_model_sha256,
        &adapter_config_sha256,
        &meta.base_model_sha256,
        &meta.tokenizer_sha256,
        &arch_fp,
        &peft_type,
        meta.peft_experts,
        ad.config.seed,
        dropout_bits,
        completed_steps,
        dropout_step,
        meta.next_example_idx,
        meta.dataset_len,
        &meta.dataset_sha256,
        meta.uses_external_data,
        meta.raw_mode,
        meta.no_append_eos,
        meta.batch,
        meta.accum,
        &lr_sched_state,
        &adamw_state,
        &manifest,
        wsp_patch_digest.as_deref(),
        meta.train_plan.as_ref(),
    );

    // Stage 3: optimizer_state.safetensors
    let mut opt_owned_names: Vec<String> = Vec::with_capacity(param_names.len() * 2);
    for name in &param_names {
        opt_owned_names.push(format!("m.{name}"));
        opt_owned_names.push(format!("v.{name}"));
    }
    let mut opt_refs: Vec<(&str, &Array)> = Vec::with_capacity(param_names.len() * 2);
    for (k, (mk, vk)) in m_arrs.iter().zip(v_arrs).enumerate() {
        opt_refs.push((opt_owned_names[2 * k].as_str(), mk));
        opt_refs.push((opt_owned_names[2 * k + 1].as_str(), vk));
    }
    let steps_str = completed_steps.to_string();
    let count_str = param_names.len().to_string();
    let opt_meta = [
        ("format", OPTIMIZER_STATE_FORMAT),
        ("version", OPTIMIZER_STATE_VERSION),
        ("checkpoint_id", checkpoint_id.as_str()),
        ("completed_steps", steps_str.as_str()),
        ("param_count", count_str.as_str()),
    ];
    let mut staged_opt = StagedGuard::create(dir, OPTIMIZER_STATE_FILE)?;
    let optimizer_state_sha256 = staged_opt.write_safetensors_and_sync(&opt_refs, &opt_meta)?;

    // Stage 4: trainer_state.json (barrier)
    let state = TrainerState {
        checkpoint_id,
        adapter_model_sha256,
        adapter_config_sha256,
        optimizer_state_sha256,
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
        optimizer_kind: OPTIMIZER_KIND_ADAMW.to_string(),
        save_reason,
        train_plan: meta.train_plan.clone(),
        adamw: adamw_state,
        params: manifest,
    };
    let state_text = state.to_json();
    let mut staged_state = StagedGuard::create(dir, TRAINER_STATE_FILE)?;
    let _ = staged_state.write_bytes_and_sync(state_text.as_bytes())?;

    if let Some(hook) = precommit_hook {
        let paths = [
            staged_model.partial_path(),
            staged_cfg.partial_path(),
            staged_opt.partial_path(),
            staged_state.partial_path(),
        ];
        hook(&paths)?;
    }

    // Commit in order: adapter_model -> adapter_config -> optimizer_state -> trainer_state (barrier) -> dir.sync_all().
    commit_staged_files(dir, vec![staged_model, staged_cfg, staged_opt, staged_state])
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
}
