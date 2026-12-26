//! Streaming 4-file atomic LoRA trainer checkpoints (`adapter_model.safetensors`,
//! `adapter_config.json`, `optimizer_state.safetensors`, `trainer_state.json`) for 0-ULP
//! exact `--resume` (`docs/FP_CONTRACT_LORA_RESUME.md`).

mod fs;
mod optim_io;
mod schema;

pub use fs::{MAX_JSON_BYTES, unlink_stale_sidecars};
pub use schema::{
    AdamWState, LrScheduleState, OPTIMIZER_STATE_FORMAT, OPTIMIZER_STATE_VERSION, ParamManifestEntry,
    TRAINER_STATE_FORMAT, TRAINER_STATE_VERSION, TrainerState, dataset_sha256, in_memory_model_sha256,
    model_arch_fingerprint,
};

use super::{CONFIG_FILE, LoraAdapter, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::json;
use crate::nn::LlamaModel;
use crate::optim::{AdamW, LrSchedule, LrScheduleKind};
use crate::{Array, Dtype, Error, Result};
use fs::{
    StagedGuard, commit_staged_files, ensure_safe_existing_dir, ensure_safe_output_dir, hash_safe_regular_file,
    read_capped_regular_file,
};
use schema::{compute_checkpoint_id, dtype_str, model_wsp_patch_digest, short16, verify_resume_wsp_patch_digest};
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

fn torn_err(dir: &Path, file: &str, expected: &str, actual: &str) -> Error {
    Error::Format(format!(
        "lora checkpoint: torn at '{}': '{file}' sha256 mismatch ({}!={})",
        dir.display(),
        short16(expected),
        short16(actual)
    ))
}

fn drift_err(field: &str, exp: impl std::fmt::Display, act: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("lora resume: {field} mismatch (ckpt {exp}, cur {act})"))
}

fn param_err(what: &str, k: usize, detail: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("lora resume: {what} mismatch at {k} ({detail})"))
}

fn check_required_files(dir: &Path) -> Result<()> {
    for file in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE] {
        let p = dir.join(file);
        match std::fs::symlink_metadata(&p) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    return Err(Error::InvalidArgument(format!(
                        "lora checkpoint: REFUSED: unsafe file or symlink at '{}'",
                        p.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::Io(format!(
                    "--resume: missing {file} in {} (use --init-adapter {} for fresh AdamW)",
                    dir.display(),
                    dir.display()
                )));
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", p.display()))),
        }
    }
    Ok(())
}

/// Safely inspect `dir/trainer_state.json` (checking directory safety, presence of all 4 files,
/// 16 MiB cap, strict RFC 8259 schema, and step bounds) before loading tensors or tokenizing data.
pub fn peek_trainer_state(dir: &Path, allow_completed: bool) -> Result<TrainerState> {
    peek_trainer_state_with_presence(dir, allow_completed).map(|(state, _)| state)
}

fn peek_trainer_state_with_presence(dir: &Path, allow_completed: bool) -> Result<(TrainerState, bool)> {
    ensure_safe_existing_dir(dir)?;
    check_required_files(dir)?;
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
    save_trainer_checkpoint_inner(dir, model, trainer, meta, None::<fn(&[&Path]) -> Result<()>>)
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
    save_trainer_checkpoint_inner(dir, model, trainer, meta, Some(hook))
}

fn save_trainer_checkpoint_inner<F>(
    dir: &Path,
    model: &LlamaModel,
    trainer: &LoraTrainer,
    meta: &TrainerCheckpointMeta,
    precommit_hook: Option<F>,
) -> Result<()>
where
    F: FnOnce(&[&Path]) -> Result<()>,
{
    trainer.ensure_no_pending()?;
    let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to checkpoint".into()))?;
    ad.check_model(model)?;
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

/// Verify and load a 4-file LoRA trainer checkpoint into `model`, returning the restored
/// [`LoraTrainer`], [`LrSchedule`], cursor, and metadata. On any failure, `model` and
/// `model.adapter` are left untouched.
pub fn load_trainer_checkpoint(
    dir: &Path,
    model: &mut LlamaModel,
    expect: &ResumeExpectations,
) -> Result<LoadedTrainerCheckpoint> {
    let (state, wsp_patch_digest_present) = peek_trainer_state_with_presence(dir, expect.allow_completed)?;

    // 1. Validate base model, WSP overlay provenance, tokenizer, architecture, dataset, and cursor invariants.
    if state.base_model_sha256 != expect.base_model_sha256 {
        return Err(Error::InvalidArgument(format!(
            "lora resume: base model mismatch ({}!={}); use --init-adapter",
            short16(&state.base_model_sha256),
            short16(&expect.base_model_sha256)
        )));
    }
    let warn_legacy_wsp =
        verify_resume_wsp_patch_digest(model, state.wsp_patch_digest.as_deref(), wsp_patch_digest_present)?;
    if state.tokenizer_sha256 != expect.tokenizer_sha256 {
        return Err(drift_err("tokenizer_sha256", short16(&state.tokenizer_sha256), short16(&expect.tokenizer_sha256)));
    }
    let cur_arch = model_arch_fingerprint(model);
    if state.model_arch_fingerprint != cur_arch {
        return Err(drift_err("model_arch_fingerprint", &state.model_arch_fingerprint, &cur_arch));
    }
    if state.dataset_sha256 != expect.dataset_sha256 {
        return Err(drift_err("dataset_sha256", short16(&state.dataset_sha256), short16(&expect.dataset_sha256)));
    }
    if state.dataset_len != expect.dataset_len {
        return Err(drift_err("dataset_len", state.dataset_len, expect.dataset_len));
    }
    if state.completed_steps != state.dropout_step {
        return Err(Error::Format(format!(
            "trainer_state.json: completed_steps ({}) != dropout_step ({})",
            state.completed_steps, state.dropout_step
        )));
    }
    let expected_next = (state.completed_steps as usize)
        .checked_mul(state.batch)
        .and_then(|v| v.checked_mul(state.accum))
        .ok_or_else(|| Error::Format("trainer_state.json: next_example_idx overflows usize".into()))?;
    if state.next_example_idx != expected_next {
        return Err(Error::Format(format!(
            "trainer_state.json: next_example_idx ({}) != completed_steps * batch * accum ({expected_next})",
            state.next_example_idx
        )));
    }
    let expected_epoch = state.next_example_idx / state.dataset_len;
    if state.epoch != expected_epoch {
        return Err(Error::Format(format!(
            "trainer_state.json: epoch ({}) != next_example_idx / dataset_len ({expected_epoch})",
            state.epoch
        )));
    }

    // 2. Verify optional CLI-supplied hyperparameters bit-exact.
    if let Some(v) = expect.raw_mode && v != state.raw_mode {
        return Err(drift_err("raw_mode", state.raw_mode, v));
    }
    if let Some(v) = expect.no_append_eos && v != state.no_append_eos {
        return Err(drift_err("no_append_eos", state.no_append_eos, v));
    }
    if let Some(v) = expect.peft_experts && v != state.peft_experts {
        return Err(drift_err("peft_experts", state.peft_experts, v));
    }
    if let Some(v) = expect.batch && v != state.batch {
        return Err(drift_err("batch", state.batch, v));
    }
    if let Some(v) = expect.accum && v != state.accum {
        return Err(drift_err("accum", state.accum, v));
    }
    if let Some(v) = expect.total_steps && v != state.lr_schedule.total_steps {
        return Err(drift_err("total_steps", state.lr_schedule.total_steps, v));
    }
    if let Some(v) = expect.lr_schedule_kind && v != state.lr_schedule.kind {
        return Err(drift_err("lr_schedule.kind", state.lr_schedule.kind.as_str(), v.as_str()));
    }
    if let Some(v) = expect.max_lr && v.to_bits() != state.lr_schedule.max_lr_bits {
        return Err(drift_err("lr_schedule.max_lr", f32::from_bits(state.lr_schedule.max_lr_bits), v));
    }
    if let Some(v) = expect.min_lr && v.to_bits() != state.lr_schedule.min_lr_bits {
        return Err(drift_err("lr_schedule.min_lr", f32::from_bits(state.lr_schedule.min_lr_bits), v));
    }
    if let Some(v) = expect.warmup_steps && v != state.lr_schedule.warmup_steps {
        return Err(drift_err("lr_schedule.warmup_steps", state.lr_schedule.warmup_steps, v));
    }
    if let Some(v) = expect.loraplus_lr_ratio && v.to_bits() != state.adamw.loraplus_lr_ratio_bits {
        return Err(drift_err("loraplus_lr_ratio", f32::from_bits(state.adamw.loraplus_lr_ratio_bits), v));
    }
    if let Some(v) = expect.weight_decay && v.to_bits() != state.adamw.weight_decay_bits {
        return Err(drift_err("weight_decay", f32::from_bits(state.adamw.weight_decay_bits), v));
    }
    if let Some(v) = expect.seed && v != state.seed {
        return Err(drift_err("seed", state.seed, v));
    }

    // 3. Verify sibling SHA-256 digests (adapter_config.json & adapter_model.safetensors).
    let cfg_path = dir.join(CONFIG_FILE);
    let cfg_bytes = read_capped_regular_file(&cfg_path, MAX_JSON_BYTES)?;
    let actual_cfg_sha = crate::sha256::sha256_hex(&cfg_bytes);
    if actual_cfg_sha != state.adapter_config_sha256 {
        return Err(torn_err(dir, CONFIG_FILE, &state.adapter_config_sha256, &actual_cfg_sha));
    }
    let weights_path = dir.join(WEIGHTS_FILE);
    let actual_weights_sha = hash_safe_regular_file(&weights_path)?;
    if actual_weights_sha != state.adapter_model_sha256 {
        return Err(torn_err(dir, WEIGHTS_FILE, &state.adapter_model_sha256, &actual_weights_sha));
    }

    // 4. Load adapter read-only (does not mutate `model`), restore `seed`, and validate manifest.
    let mut adapter = LoraAdapter::load_inner(dir, model, true)?;
    super::routed::check_training_mode(model, &adapter.config)?;
    adapter.set_seed(state.seed);

    let actual_peft_type = if adapter.is_ia3() { "IA3" } else { "LORA" };
    if state.peft_type != actual_peft_type {
        return Err(drift_err("peft_type", &state.peft_type, actual_peft_type));
    }
    if state.dropout_bits != adapter.config.dropout.to_bits() {
        return Err(drift_err(
            "dropout_bits",
            format!("0x{:016x}", state.dropout_bits),
            format!("0x{:016x}", adapter.config.dropout.to_bits()),
        ));
    }

    let params = adapter.params();
    let param_names = adapter.param_names();
    let saved_dtypes = adapter.param_saved_storage_dtypes();
    if state.params.len() != params.len() {
        return Err(param_err(
            "param",
            state.params.len().min(params.len()),
            format!("checkpoint has {} params, adapter has {}", state.params.len(), params.len()),
        ));
    }
    let mut param_shapes = Vec::with_capacity(params.len());
    for (k, (((spec, name), arr), &sdt)) in state
        .params
        .iter()
        .zip(&param_names)
        .zip(&params)
        .zip(&saved_dtypes)
        .enumerate()
    {
        if spec.name != *name {
            return Err(param_err("param", k, format!("name {:?} != {:?}", spec.name, name)));
        }
        if spec.shape != arr.shape() {
            return Err(param_err("param", k, format!("shape {:?} != {:?}", spec.shape, arr.shape())));
        }
        if spec.dtype != dtype_str(arr.dtype()) || arr.dtype() != Dtype::F32 {
            return Err(param_err("param", k, format!("dtype {} != {:?}", spec.dtype, arr.dtype())));
        }
        let want_sdt = sdt.map(dtype_str);
        if spec.saved_storage_dtype.as_deref() != want_sdt {
            return Err(param_err(
                "param",
                k,
                format!("saved_storage_dtype {:?} != {:?}", spec.saved_storage_dtype, want_sdt),
            ));
        }
        // Ensure loaded adapter parameters contain no NaN/Inf.
        for (i, b) in arr.to_bits()?.into_iter().enumerate() {
            let v = f32::from_bits(b);
            if !v.is_finite() {
                return Err(Error::Format(format!("{WEIGHTS_FILE}: '{name}' invalid {v} at {i}")));
            }
        }
        param_shapes.push(arr.shape().to_vec());
    }

    // 5. Re-derive and bit-assert lr_mults / wd_mults.
    let loraplus_ratio = f32::from_bits(state.adamw.loraplus_lr_ratio_bits);
    let cur_lr_mults = adapter.param_lr_mults_for_model(model, loraplus_ratio)?;
    if state.adamw.lr_mults_bits.len() != cur_lr_mults.len() {
        return Err(param_err(
            "lr_mults",
            state.adamw.lr_mults_bits.len().min(cur_lr_mults.len()),
            format!("len {} != {}", state.adamw.lr_mults_bits.len(), cur_lr_mults.len()),
        ));
    }
    for (k, (&eb, &cur)) in state.adamw.lr_mults_bits.iter().zip(&cur_lr_mults).enumerate() {
        if eb != cur.to_bits() {
            return Err(param_err("lr_mults", k, format!("0x{eb:08x} != 0x{:08x}", cur.to_bits())));
        }
    }
    let cur_wd_mults = adapter.param_wd_mults();
    if state.adamw.wd_mults_bits.len() != cur_wd_mults.len() {
        return Err(param_err(
            "wd_mults",
            state.adamw.wd_mults_bits.len().min(cur_wd_mults.len()),
            format!("len {} != {}", state.adamw.wd_mults_bits.len(), cur_wd_mults.len()),
        ));
    }
    for (k, (&eb, &cur)) in state.adamw.wd_mults_bits.iter().zip(&cur_wd_mults).enumerate() {
        if eb != cur.to_bits() {
            return Err(param_err("wd_mults", k, format!("0x{eb:08x} != 0x{:08x}", cur.to_bits())));
        }
    }

    // 6. Verify deterministic checkpoint_id matches all state fields, then load & validate
    //    optimizer_state.safetensors (owned F32 arrays, zero mmap).
    let expected_ckpt_id = compute_checkpoint_id(
        &state.adapter_model_sha256,
        &state.adapter_config_sha256,
        &state.base_model_sha256,
        &state.tokenizer_sha256,
        &state.model_arch_fingerprint,
        &state.peft_type,
        state.peft_experts,
        state.seed,
        state.dropout_bits,
        state.completed_steps,
        state.dropout_step,
        state.next_example_idx,
        state.dataset_len,
        &state.dataset_sha256,
        state.uses_external_data,
        state.raw_mode,
        state.no_append_eos,
        state.batch,
        state.accum,
        &state.lr_schedule,
        &state.adamw,
        &state.params,
        state.wsp_patch_digest.as_deref(),
    );
    if expected_ckpt_id != state.checkpoint_id {
        return Err(Error::Format(format!(
            "trainer_state.json: checkpoint_id mismatch ({} != {})",
            short16(&state.checkpoint_id),
            short16(&expected_ckpt_id)
        )));
    }
    let (m_arrs, v_arrs) = optim_io::load_optimizer_state(
        dir,
        &state.optimizer_state_sha256,
        &state.checkpoint_id,
        state.completed_steps,
        &param_names,
        &param_shapes,
        model.device,
    )?;

    let schedule = state.lr_schedule.to_schedule()?;
    let opt_lr_mults = if cur_lr_mults.iter().all(|&c| c == 1.0) { None } else { Some(cur_lr_mults) };
    let opt = AdamW::from_state(
        state.completed_steps,
        m_arrs,
        v_arrs,
        schedule.max_lr,
        f32::from_bits(state.adamw.b1_bits),
        f32::from_bits(state.adamw.b2_bits),
        f32::from_bits(state.adamw.eps_bits),
        f32::from_bits(state.adamw.weight_decay_bits),
        opt_lr_mults,
        Some(cur_wd_mults),
    )?;
    let trainer = LoraTrainer::from_restored(opt, loraplus_ratio, state.dropout_step);

    // 7. All checks passed: install adapter into `model` (sets `modules_to_save` cleanly and keeps
    //    `s.original` pristine for `--save-merged`).
    adapter.install_into(model)?;
    if warn_legacy_wsp {
        eprintln!(
            "warning: lora resume: legacy checkpoint has no wsp_patch_digest; prior WSP overlay cannot be verified"
        );
    }

    let completed_steps = state.completed_steps as usize;
    let next_example_idx = state.next_example_idx;
    let epoch = state.epoch;
    let dataset_len = state.dataset_len;
    let batch = state.batch;
    let accum = state.accum;
    let peft_experts = state.peft_experts;
    let raw_mode = state.raw_mode;
    let no_append_eos = state.no_append_eos;
    let seed = state.seed;

    Ok(LoadedTrainerCheckpoint {
        trainer,
        schedule,
        completed_steps,
        next_example_idx,
        epoch,
        dataset_len,
        batch,
        accum,
        peft_experts,
        raw_mode,
        no_append_eos,
        loraplus_lr_ratio: loraplus_ratio,
        seed,
        state,
    })
}

/// Streaming, zero-`unsafe`, `O_NOFOLLOW` atomic 2-file PEFT save (`adapter_model.safetensors`
/// -> `adapter_config.json` -> `dir.sync_all()`), safe for `--init-adapter DIR --out DIR`.
pub fn save_peft_atomic(dir: &Path, adapter: &LoraAdapter, peft_experts: bool) -> Result<()> {
    ensure_safe_output_dir(dir)?;
    let (peft_tensors, cfg_text) = adapter.peft_tensors_and_config(peft_experts)?;
    let mut staged_model = StagedGuard::create(dir, WEIGHTS_FILE)?;
    let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    let _ = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
    let mut staged_cfg = StagedGuard::create(dir, CONFIG_FILE)?;
    let _ = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;
    commit_staged_files(dir, vec![staged_model, staged_cfg])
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

    /// Restore a [`LoraTrainer`] and its adapter into `model` from a 4-file checkpoint in `dir`.
    pub fn from_checkpoint(
        dir: impl AsRef<Path>,
        model: &mut LlamaModel,
        expect: &ResumeExpectations,
    ) -> Result<LoadedTrainerCheckpoint> {
        load_trainer_checkpoint(dir.as_ref(), model, expect)
    }
}
