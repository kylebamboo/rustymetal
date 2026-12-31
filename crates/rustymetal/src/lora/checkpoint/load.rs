//! Transactional 4-file LoRA trainer checkpoint restoration (`load_trainer_checkpoint`).
//!
//! All metadata, digest, `checkpoint_id`, `train_plan`, architecture, DPO head, and optimizer
//! state checks execute strictly BEFORE mutating `model`; adapter weights and `(checkpoint_every,
//! checkpoint_mask)` are installed atomically at the commit point.

use super::ema_io;
use super::ema_schema::is_ema_schema_error;
use super::{ERR_LORA_PREFERENCE_RESUME, ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective};
use super::fs::{MAX_JSON_BYTES, hash_safe_regular_file, read_capped_regular_file};
use super::schema::{dtype_str, short16, verify_resume_wsp_patch_digest};
use super::train_plan::{
    ERR_RESUME_NEEDS_SAVED_PLAN, ERR_RESUME_PLAN_MISMATCH, ERR_RESUME_SAC_NEEDS_SAVED_PLAN,
    SavedTrainPlan,
};
use super::{
    LoadedTrainerCheckpoint, ResumeExpectations, SaveReason, TrainerCheckpointMeta, TrainerState, drift_err,
    optim_io, param_err, read_trainer_state_for_load, save_trainer_checkpoint,
    save_trainer_checkpoint_with_reason, torn_err,
};
use crate::lora::{
    CONFIG_FILE, ERR_EMA_RESUME_MISMATCH, ERR_EMA_RESUME_WITHOUT_EMA,
    ERR_EMA_START_STEP_REQUIRES_DECAY, LoraAdapter, LoraTrainer, WEIGHTS_FILE,
    err_resume_invalid_ema,
};
use crate::nn::{ERR_SELECTIVE_FROZEN_LM_HEAD, LlamaModel};
use crate::optim::{AdamW, Riemannion, TrainerOptimizer};
use crate::{Dtype, Error, Result};
use std::path::Path;

fn cli_msg(cmd: Option<&str>, suffix: &str) -> String {
    match cmd {
        Some(c) => format!("{c}: {suffix}"),
        None => suffix.to_string(),
    }
}

impl ResumeExpectations {
    /// Check the current file digests before mapping model weights. Directory model digests also
    /// bind the tokenizer, so check the tokenizer first to identify tokenizer-only drift.
    pub fn check_model_digests(&self, state: &TrainerState) -> Result<()> {
        self.check_tokenizer_digest(state)?;
        self.check_base_digest(state)
    }

    fn check_base_digest(&self, state: &TrainerState) -> Result<()> {
        if state.base_model_sha256 != self.base_model_sha256 {
            return Err(Error::InvalidArgument(format!(
                "lora resume: base model mismatch ({}!={}); use --init-adapter",
                short16(&state.base_model_sha256),
                short16(&self.base_model_sha256)
            )));
        }
        Ok(())
    }

    fn check_tokenizer_digest(&self, state: &TrainerState) -> Result<()> {
        if state.tokenizer_sha256 != self.tokenizer_sha256 {
            return Err(drift_err(
                "tokenizer_sha256",
                short16(&state.tokenizer_sha256),
                short16(&self.tokenizer_sha256),
            ));
        }
        Ok(())
    }
}

/// Verify and load a 4-file LoRA trainer checkpoint into `model`, returning the restored
/// [`LoraTrainer`], [`crate::optim::LrSchedule`], cursor, and metadata. On any failure, `model`
/// and `model.adapter` are left completely untouched.
pub fn load_trainer_checkpoint(
    dir: &Path,
    model: &mut LlamaModel,
    expect: &ResumeExpectations,
) -> Result<LoadedTrainerCheckpoint> {
    load_trainer_checkpoint_inner(dir, model, expect, None, None, None)
}

pub(crate) fn load_with_objective(
    dir: &Path,
    model: &mut LlamaModel,
    expect: &ResumeExpectations,
    objective: Option<&PreferenceObjective>,
) -> Result<LoadedTrainerCheckpoint> {
    load_trainer_checkpoint_inner(dir, model, expect, None, Some(objective), None)
}

pub(crate) fn load_with_rl_objective(
    dir: &Path,
    model: &mut LlamaModel,
    expect: &ResumeExpectations,
    objective: &super::RlObjective,
) -> Result<LoadedTrainerCheckpoint> {
    load_trainer_checkpoint_inner(dir, model, expect, None, None, Some(objective))
}

fn load_trainer_checkpoint_inner(
    dir: &Path,
    model: &mut LlamaModel,
    expect: &ResumeExpectations,
    basis: Option<&crate::lora::null_basis::NullBasisSpec>,
    preference: Option<Option<&PreferenceObjective>>,
    rl: Option<&super::RlObjective>,
) -> Result<LoadedTrainerCheckpoint> {
    // Allow completed metadata through to the pinned generation/EMA checks so a completed
    // concurrent replacement cannot mask `<cmd>: --resume: invalid EMA state in <dir>` behind
    // an ordinary `"already completed"` diagnostic.
    let (state, wsp_patch_digest_present) = read_trainer_state_for_load(dir, true)
        .map_err(|e| {
            if expect.cli_cmd.is_some() && is_ema_schema_error(&e) {
                Error::InvalidArgument(cli_msg(expect.cli_cmd, &err_resume_invalid_ema(dir)))
            } else {
                e
            }
        })?;

    if state.rl_objective.as_ref() != rl {
        if let Some((saved, requested)) = state.rl_objective.as_ref().zip(rl)
            && saved.config() == requested.config()
            && saved.argv_sha256() == requested.argv_sha256()
        {
            use crate::dpo::rl::prime::PrimeError;
            return Err(match (saved.prm(), requested.prm()) {
                (Some(_), None) => PrimeError::ResumeAdapter,
                (None, Some(_)) => PrimeError::ResumeEnable,
                _ => PrimeError::ResumeIdentity,
            }.into());
        }
        let cmd = expect.cli_cmd.unwrap_or(if rl.is_some() { "rl-train" } else { "lora resume" });
        return Err(Error::InvalidArgument(cli_msg(Some(cmd), super::ERR_RL_OBJECTIVE_MISMATCH)));
    }
    if preference.is_some() && state.nb_lora.is_some() {
        return Err(Error::Unsupported(super::DPO_NB_RESUME.into()));
    }
    super::nb_state::check_basis(&state, basis)?;
    if let Some(expected) = &expect.expected_nb_lora
        && state.nb_lora.as_ref() != Some(expected)
    {
        return Err(Error::Format("invalid NB-LoRA checkpoint: sidecar binding changed since admission".into()));
    }

    // 0a. Check pinned pre-mapping generation identity FIRST so concurrent checkpoint replacement
    //     between peek and restore always surfaces `<cmd>: --resume: invalid EMA state in <dir>`
    //     rather than masking drift behind an ordinary CLI flag mismatch/enablement or completion error.
    let ema_involved = state.ema.is_some()
        || matches!(expect.expected_ema, Some(Some(_)))
        || expect.ema_decay_bits.is_some();
    if let Some(expected_ema) = expect.expected_ema {
        let actual_ema = state.ema.as_ref().map(|e| (e.decay_bits, e.start_step));
        if actual_ema != expected_ema {
            return Err(if expect.cli_cmd.is_some() {
                Error::InvalidArgument(cli_msg(expect.cli_cmd, &err_resume_invalid_ema(dir)))
            } else {
                Error::InvalidArgument(format!(
                    "lora resume: checkpoint EMA selection changed between precheck and restore ({expected_ema:?} != {actual_ema:?})"
                ))
            });
        }
    }
    if let Some(ref want_ckpt_id) = expect.expected_checkpoint_id
        && want_ckpt_id != &state.checkpoint_id
    {
        return Err(if expect.cli_cmd.is_some() && ema_involved {
            Error::InvalidArgument(cli_msg(expect.cli_cmd, &err_resume_invalid_ema(dir)))
        } else {
            Error::Format(format!(
                "trainer_state.json: checkpoint_id changed between precheck and restore ({} != {})",
                short16(&state.checkpoint_id),
                short16(want_ckpt_id)
            ))
        });
    }
    if state.preference_objective.is_some() || rl.is_some() {
        super::identity::verify_checkpoint_id(&state)?;
    }
    super::check_trainer_state_not_completed(dir, &state, expect.allow_completed)?;

    // 0b. Recheck explicit CLI EMA expectations for unpinned callers / direct API checks.
    match &state.ema {
        None => {
            if expect.ema_decay_bits.is_some() {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_EMA_RESUME_WITHOUT_EMA,
                )));
            }
            if expect.ema_start_step.is_some() {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_EMA_START_STEP_REQUIRES_DECAY,
                )));
            }
        }
        Some(saved_ema) => {
            if let Some(bits) = expect.ema_decay_bits
                && bits != saved_ema.decay_bits
            {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_EMA_RESUME_MISMATCH,
                )));
            }
            if let Some(step) = expect.ema_start_step
                && step != saved_ema.start_step
            {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_EMA_RESUME_MISMATCH,
                )));
            }
        }
    }

    if let Some(expected) = preference {
        if state.preference_objective.as_ref() != expected {
            return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
        }
    } else if state.preference_objective.is_some() {
        return Err(Error::InvalidArgument(ERR_LORA_PREFERENCE_RESUME.into()));
    }

    if let Some(PreferenceObjective::Vfdpo { rollout, .. }) = &state.preference_objective {
        rollout.checked_fast_thresholds(model.device)?;
        crate::dpo::vfdpo::check_base_model(model, rollout)?;
    }

    // 0. Recheck consumed `train_plan` / CLI settings at restore time (guards against manifest
    //    changes between pre-mapping peek and actual restore).
    match &state.train_plan {
        None => {
            if expect.expected_sac {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_RESUME_SAC_NEEDS_SAVED_PLAN,
                )));
            }
            if expect.expected_checkpoint_layers.is_some() {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_RESUME_NEEDS_SAVED_PLAN,
                )));
            }
        }
        Some(saved_plan) => {
            if expect.cli_cmd.is_some() {
                if let Some(b) = expect.batch
                    && b != state.batch
                {
                    return Err(Error::InvalidArgument(cli_msg(
                        expect.cli_cmd,
                        ERR_RESUME_PLAN_MISMATCH,
                    )));
                }
                if let Some(a) = expect.accum
                    && a != state.accum
                {
                    return Err(Error::InvalidArgument(cli_msg(
                        expect.cli_cmd,
                        ERR_RESUME_PLAN_MISMATCH,
                    )));
                }
            }
            if expect.expected_sac && !matches!(saved_plan, SavedTrainPlan::Sac) {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_RESUME_PLAN_MISMATCH,
                )));
            }
            if let Some(exp_every) = expect.expected_checkpoint_every
                && !matches!(saved_plan, SavedTrainPlan::Interval { checkpoint_every } if *checkpoint_every == exp_every)
            {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_RESUME_PLAN_MISMATCH,
                )));
            }
            if expect.expected_grad_checkpoint
                && !matches!(saved_plan, SavedTrainPlan::Interval { checkpoint_every: 1 })
            {
                return Err(Error::InvalidArgument(cli_msg(
                    expect.cli_cmd,
                    ERR_RESUME_PLAN_MISMATCH,
                )));
            }
            if let Some(exp_layers) = expect.expected_checkpoint_layers {
                match saved_plan {
                    SavedTrainPlan::Mask { ckpt_mask } => {
                        let count = ckpt_mask.iter().filter(|&&b| b).count();
                        if count != exp_layers {
                            return Err(Error::InvalidArgument(cli_msg(
                                expect.cli_cmd,
                                ERR_RESUME_PLAN_MISMATCH,
                            )));
                        }
                    }
                    SavedTrainPlan::Interval { .. } | SavedTrainPlan::Sac => {
                        return Err(Error::InvalidArgument(cli_msg(
                            expect.cli_cmd,
                            ERR_RESUME_PLAN_MISMATCH,
                        )));
                    }
                }
            }
            match saved_plan {
                SavedTrainPlan::Interval { .. } => {}
                SavedTrainPlan::Mask { ckpt_mask } => {
                    if ckpt_mask.is_empty()
                        || ckpt_mask.len() != model.config.num_layers
                        || ckpt_mask.len() != model.layers.len()
                    {
                        return Err(Error::InvalidArgument(format!(
                            "lora resume: saved train_plan ckpt_mask length {} does not match model layer count {}",
                            ckpt_mask.len(),
                            model.config.num_layers
                        )));
                    }
                    model.check_selective_checkpoint_supported(expect.cli_cmd)?;
                    if let Some(exp_layers) = expect.expected_checkpoint_layers {
                        let expected_mask = model.deterministic_checkpoint_mask(exp_layers)?;
                        if *ckpt_mask != expected_mask {
                            return Err(Error::InvalidArgument(cli_msg(
                                expect.cli_cmd,
                                ERR_RESUME_PLAN_MISMATCH,
                            )));
                        }
                    }
                }
                SavedTrainPlan::Sac => {
                    model.check_sac_supported(expect.cli_cmd)?;
                }
            }
        }
    }

    // 1. Validate base model, WSP overlay provenance, tokenizer, architecture, dataset, and cursor invariants.
    expect.check_base_digest(&state)?;
    let warn_legacy_wsp =
        verify_resume_wsp_patch_digest(model, state.wsp_patch_digest.as_deref(), wsp_patch_digest_present)?;
    expect.check_tokenizer_digest(&state)?;
    let cur_arch = super::model_arch_fingerprint(model);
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
    if rl.is_none() {
        check_legacy_cursor(&state)?;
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
    let loraplus_bits = state.adamw.as_ref().map_or(1.0f32.to_bits(), |a| a.loraplus_lr_ratio_bits);
    let wd_bits = state.adamw.as_ref().map(|a| a.weight_decay_bits)
        .or_else(|| state.riemannion.as_ref().map(|r| r.weight_decay_bits))
        .ok_or_else(|| Error::Format("trainer_state.json: missing optimizer payload".into()))?;
    if let Some(v) = expect.loraplus_lr_ratio && v.to_bits() != loraplus_bits {
        return Err(drift_err("loraplus_lr_ratio", f32::from_bits(loraplus_bits), v));
    }
    if let Some(v) = expect.weight_decay && v.to_bits() != wd_bits {
        return Err(drift_err("weight_decay", f32::from_bits(wd_bits), v));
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
    if let Some(basis) = basis {
        super::nb_state::restore(dir, &state, basis, model, &mut adapter)?;
    }
    if matches!(state.preference_objective, Some(PreferenceObjective::Vfdpo { .. }))
        && !crate::dpo::vfdpo::plain_adapter(&adapter)
    {
        return Err(super::preference_objective::unsupported_rollout());
    }
    if rl.is_some() && !crate::dpo::rl::plain_adapter(&adapter) {
        return Err(Error::InvalidArgument("rl-train: unsupported GS-CISPO training configuration".into()));
    }
    crate::lora::routed::check_training_mode(model, &adapter.config)?;
    if expect.reject_routed_experts && adapter.config.routed_experts.is_some() {
        return Err(Error::Unsupported("DPO training does not support routed-experts adapters".into()));
    }
    if expect.require_frozen_lm_head_for_selective
        && let Some(SavedTrainPlan::Mask { ckpt_mask }) = &state.train_plan
        && ckpt_mask.iter().any(|&b| b)
        && adapter.has_trainable_lm_head()
    {
        return Err(Error::InvalidArgument(cli_msg(
            expect.cli_cmd,
            ERR_SELECTIVE_FROZEN_LM_HEAD,
        )));
    }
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
    let loraplus_ratio = f32::from_bits(loraplus_bits);
    let (lr_mults_bits, wd_mults_bits) = match (&state.adamw, &state.riemannion) {
        (Some(a), None) => (&a.lr_mults_bits, &a.wd_mults_bits),
        (None, Some(r)) => (&r.lr_mults_bits, &r.wd_mults_bits),
        _ => return Err(Error::Format("trainer_state.json: expected exactly one optimizer block".into())),
    };
    let cur_lr_mults = adapter.param_lr_mults_for_model(model, loraplus_ratio)?;
    if lr_mults_bits.len() != cur_lr_mults.len() {
        return Err(param_err(
            "lr_mults",
            lr_mults_bits.len().min(cur_lr_mults.len()),
            format!("len {} != {}", lr_mults_bits.len(), cur_lr_mults.len()),
        ));
    }
    for (k, (&eb, &cur)) in lr_mults_bits.iter().zip(&cur_lr_mults).enumerate() {
        if eb != cur.to_bits() {
            return Err(param_err("lr_mults", k, format!("0x{eb:08x} != 0x{:08x}", cur.to_bits())));
        }
    }
    let cur_wd_mults = adapter.param_wd_mults();
    if wd_mults_bits.len() != cur_wd_mults.len() {
        return Err(param_err(
            "wd_mults",
            wd_mults_bits.len().min(cur_wd_mults.len()),
            format!("len {} != {}", wd_mults_bits.len(), cur_wd_mults.len()),
        ));
    }
    for (k, (&eb, &cur)) in wd_mults_bits.iter().zip(&cur_wd_mults).enumerate() {
        if eb != cur.to_bits() {
            return Err(param_err("wd_mults", k, format!("0x{eb:08x} != 0x{:08x}", cur.to_bits())));
        }
    }

    // 6. Verify deterministic checkpoint_id (including train_plan & optional EMA) BEFORE opening
    //    optimizer_state.safetensors or ema_state.safetensors (owned F32 arrays, zero mmap).
    if state.preference_objective.is_none()
        && let Err(e) = super::identity::verify_checkpoint_id(&state)
    {
        if expect.cli_cmd.is_some() && ema_involved {
            return Err(Error::InvalidArgument(cli_msg(expect.cli_cmd, &err_resume_invalid_ema(dir))));
        }
        return Err(e);
    }
    let optimizer_kind = state.payload_kind();
    if let Some(cli) = expect.optimizer_kind && cli != optimizer_kind {
        return Err(Error::InvalidArgument(cli_msg(expect.cli_cmd, &format!(
            "--optimizer {} does not match checkpoint optimizer_kind {}", cli.as_str(), optimizer_kind.as_str(),
        ))));
    }
    if state.riemannion.is_some() {
        crate::lora::riemannion_elig::validate_riemannion_adapter(model, &adapter, loraplus_ratio, false)?;
    }
    let (m_arrs, v_arrs) = optim_io::load_optimizer_state(
        dir,
        &state.optimizer_state_sha256,
        &state.checkpoint_id,
        state.completed_steps,
        &param_names,
        &param_shapes,
        model.device,
        optimizer_kind,
    )?;
    let ema_state = if state.ema.is_some() {
        let loaded_ema = ema_io::load_ema_state(
            dir,
            &state,
            &param_names,
            &param_shapes,
            &params,
            model.device,
        )
        .map_err(|e| {
            if expect.cli_cmd.is_some() {
                Error::InvalidArgument(cli_msg(expect.cli_cmd, &err_resume_invalid_ema(dir)))
            } else {
                e
            }
        })?;
        Some(loaded_ema)
    } else {
        None
    };

    let schedule = state.lr_schedule.to_schedule()?;
    let opt_lr_mults = if cur_lr_mults.iter().all(|&c| c == 1.0) { None } else { Some(cur_lr_mults) };
    let opt = if let Some(r) = &state.riemannion {
        TrainerOptimizer::Riemannion(Riemannion::from_state(
            &params, schedule.max_lr, r.config(), state.completed_steps, m_arrs,
        )?)
    } else if let Some(a) = &state.adamw {
        TrainerOptimizer::AdamW(AdamW::from_state(
            state.completed_steps, m_arrs, v_arrs, schedule.max_lr,
            f32::from_bits(a.b1_bits), f32::from_bits(a.b2_bits), f32::from_bits(a.eps_bits),
            f32::from_bits(wd_bits), opt_lr_mults, Some(cur_wd_mults),
        )?)
    } else {
        return Err(Error::Format("trainer_state.json: missing optimizer payload".into()));
    };
    let trainer = LoraTrainer::from_restored(opt, loraplus_ratio, state.dropout_step, ema_state);

    // 7. All checks passed: install adapter and (if modern) checkpoint schedule atomically.
    adapter.install_into(model)?;
    if let Some(saved_plan) = &state.train_plan {
        saved_plan.install_validated_into(model);
    }
    if warn_legacy_wsp {
        eprintln!(
            "warning: lora resume: legacy checkpoint has no wsp_patch_digest; prior WSP overlay cannot be verified"
        );
    }

    Ok(LoadedTrainerCheckpoint {
        trainer,
        schedule,
        completed_steps: state.completed_steps as usize,
        next_example_idx: state.next_example_idx,
        epoch: state.epoch,
        dataset_len: state.dataset_len,
        batch: state.batch,
        accum: state.accum,
        peft_experts: state.peft_experts,
        raw_mode: state.raw_mode,
        no_append_eos: state.no_append_eos,
        loraplus_lr_ratio: loraplus_ratio,
        seed: state.seed,
        state,
    })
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
        load_trainer_checkpoint_inner(dir.as_ref(), model, expect, Some(basis), None, None)
    }
}

fn check_legacy_cursor(state: &super::TrainerState) -> Result<()> {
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

    Ok(())
}
