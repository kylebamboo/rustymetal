//! Checkpoint ID framing shared by staged saves and manifest verification.

use super::{EmaCheckpointState, PreferenceObjective, SavedTrainPlan};
use super::ema_io::verify_ema_state_file;
use super::schema::{TrainerState, short16};
use super::{ERR_PREFERENCE_OBJECTIVE_MISMATCH, optim_io};
use crate::lora::{EMA_STATE_FILE, err_resume_invalid_ema};
use crate::sha256::Sha256;
use crate::{Error, Result};
use std::path::Path;

/// Hash the fixed v1 fields and the pre-EMA extensions.
fn checkpoint_id_prefix(state: &TrainerState) -> Sha256 {
    let TrainerState {
        adapter_model_sha256,
        adapter_config_sha256,
        base_model_sha256,
        tokenizer_sha256,
        model_arch_fingerprint,
        peft_type,
        peft_experts,
        seed,
        dropout_bits,
        completed_steps,
        dropout_step,
        next_example_idx,
        dataset_len,
        dataset_sha256,
        uses_external_data,
        raw_mode,
        no_append_eos,
        batch,
        accum,
        lr_schedule,
        adamw,
        params,
        wsp_patch_digest,
        train_plan,
        ..
    } = state;
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.lora-checkpoint-id.v1");
    for s in [
        adapter_model_sha256.as_str(),
        adapter_config_sha256.as_str(),
        base_model_sha256.as_str(),
        tokenizer_sha256.as_str(),
        model_arch_fingerprint.as_str(),
        peft_type.as_str(),
        dataset_sha256.as_str(),
        lr_schedule.kind.as_str(),
    ] {
        h.update_len_prefixed(s.as_bytes());
    }
    h.update(&[
        u8::from(*peft_experts),
        u8::from(*uses_external_data),
        u8::from(*raw_mode),
        u8::from(*no_append_eos),
    ]);
    h.update_u64_le(*seed);
    h.update_u64_le(*dropout_bits);
    h.update_u32_le(*completed_steps);
    h.update_u32_le(*dropout_step);
    h.update_u64_le(*next_example_idx as u64);
    h.update_u64_le(*dataset_len as u64);
    h.update_u64_le(*batch as u64);
    h.update_u64_le(*accum as u64);
    h.update_u32_le(lr_schedule.max_lr_bits);
    h.update_u32_le(lr_schedule.min_lr_bits);
    h.update_u64_le(lr_schedule.warmup_steps as u64);
    h.update_u64_le(lr_schedule.total_steps as u64);
    if let Some(adamw) = adamw {
        h.update_u32_le(adamw.b1_bits);
        h.update_u32_le(adamw.b2_bits);
        h.update_u32_le(adamw.eps_bits);
        h.update_u32_le(adamw.weight_decay_bits);
        h.update_u32_le(adamw.loraplus_lr_ratio_bits);
        h.update_u64_le(adamw.lr_mults_bits.len() as u64);
        for &b in &adamw.lr_mults_bits {
            h.update_u32_le(b);
        }
        h.update_u64_le(adamw.wd_mults_bits.len() as u64);
        for &b in &adamw.wd_mults_bits {
            h.update_u32_le(b);
        }
    }
    h.update_u64_le(params.len() as u64);
    for p in params {
        h.update_len_prefixed(p.name.as_bytes());
        h.update_len_prefixed(p.dtype.as_bytes());
        h.update_len_prefixed(p.saved_storage_dtype.as_deref().unwrap_or("").as_bytes());
        h.update_u64_le(p.shape.len() as u64);
        for &d in &p.shape {
            h.update_u64_le(d as u64);
        }
    }
    if let Some(hex) = wsp_patch_digest {
        h.update_len_prefixed(b"wsp_patch_digest");
        h.update_len_prefixed(hex.as_bytes());
    }
    SavedTrainPlan::update_checkpoint_id(train_plan.as_ref(), &mut h);
    h
}

/// Bind the v1 manifest, preserving the identity bytes when optional records are absent.
pub(super) fn compute_checkpoint_id(state: &TrainerState) -> String {
    let mut h = checkpoint_id_prefix(state);
    EmaCheckpointState::update_checkpoint_id(state.ema.as_ref(), &mut h);
    PreferenceObjective::update_checkpoint_id(state.preference_objective.as_ref(), &mut h);
    if let Some(rl) = &state.rl_objective {
        rl.bind(&mut h);
    }
    if let Some(nb) = &state.nb_lora {
        h.update_len_prefixed(b"nb_lora_basis_sha256");
        h.update_len_prefixed(nb.basis_sha256.as_bytes());
    }
    if let Some(r) = &state.riemannion {
        r.bind(&mut h);
    }
    h.finalize_hex()
}

fn checkpoint_id_mismatch(state: &TrainerState) -> Option<String> {
    let expected = compute_checkpoint_id(state);
    (expected != state.checkpoint_id).then(|| {
        format!(
            "trainer_state.json: checkpoint_id mismatch ({} != {})",
            short16(&state.checkpoint_id),
            short16(&expected)
        )
    })
}

pub(super) fn verify_checkpoint_id(state: &TrainerState) -> Result<()> {
    checkpoint_id_mismatch(state).map_or(Ok(()), |message| Err(Error::Format(message)))
}

pub(super) fn verify_cli_checkpoint_id(cmd: &str, dir: &Path, state: &TrainerState) -> Result<()> {
    let Some(message) = checkpoint_id_mismatch(state) else {
        return Ok(());
    };
    // An orphaned or mismatched EMA sidecar takes precedence over the DPO objective error.
    let invalid_ema = match &state.ema {
        None => dir.join(EMA_STATE_FILE).symlink_metadata().is_ok(),
        Some(_) => verify_ema_state_file(dir, state).is_err(),
    };
    if invalid_ema {
        return Err(Error::InvalidArgument(format!("{cmd}: {}", err_resume_invalid_ema(dir))));
    }
    // A removed objective and a replaced optimizer block can both leave the same
    // saved ID. Preserve DPO's objective refusal when the optimizer sidecar header
    // corroborates the generation and kind.
    if cmd == "dpo-train" && optim_io::header_matches_generation(dir, state) {
        return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
    }
    Err(Error::InvalidArgument(format!("{cmd}: {message}")))
}
