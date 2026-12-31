//! VfDPO header-only admission and online memory billing.

use super::data::{PreferenceData, widths};
use super::objective_args::cli_error;
use super::rollout_args::{UNSUPPORTED, mismatch};
use rustymetal::dpo::{RolloutSchedule, VfdpoRolloutSpec};
use rustymetal::lora::checkpoint::TrainerState;
use rustymetal::lora::train_probe::detached_base_weight_bytes;
use rustymetal::lora::train_probe::optimizer_cli::Selection;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, LoraConfig, ScheduleTrainShape, TrainingMemorySpec,
    estimate_ema_footprint_from_headers_with_plan, estimate_exact_activations_and_logits,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::preflight::{self, Facts, Need};
use rustymetal::{Device, Result};
use std::path::Path;

use rustymetal::lora::train_probe::rollout_header::{self, RolloutHeader};

fn unsupported() -> rustymetal::Error {
    cli_error(UNSUPPORTED)
}

pub(super) fn inspect(path: &Path) -> Result<RolloutHeader> {
    rollout_header::inspect(path, unsupported, rustymetal::wsp::read_bounded_file)
}

pub(super) fn resolve_fast_identity(
    spec: &mut VfdpoRolloutSpec,
    device: Device,
    resume: bool,
) -> Result<()> {
    if spec.schedule == RolloutSchedule::Exact {
        return Ok(());
    }
    let id = VfdpoRolloutSpec::current_fast_schedule_id(device)
        .ok_or_else(|| if resume { mismatch() } else { unsupported() })?;
    if resume && spec.fast_schedule_id.as_deref() != Some(&id) {
        return Err(mismatch());
    }
    spec.fast_schedule_id = Some(id);
    Ok(())
}

pub(super) fn finish_rollout_admission(
    spec: &mut VfdpoRolloutSpec,
    header: &RolloutHeader,
    data: &PreferenceData,
    resume: bool,
) -> Result<usize> {
    let stop_ids = data.stop_ids.as_ref().ok_or_else(unsupported)?;
    if resume && *stop_ids != spec.stop_ids {
        return Err(mismatch());
    }
    spec.stop_ids.clone_from(stop_ids);
    let mut max_prompt = 0;
    for (i, pair) in data.pairs.iter().enumerate() {
        if pair.prompt_len.saturating_add(spec.max_tokens as usize) > header.context {
            return Err(cli_error(format!(
                "--rollout-max-tokens exceeds model context with prompt at pair {}",
                i + 1
            )));
        }
        max_prompt = max_prompt.max(pair.prompt_len);
    }
    Ok(max_prompt)
}

pub(super) fn online_bytes(
    spec: &VfdpoRolloutSpec,
    memory: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    prompt: usize,
    trainable: u64,
) -> Result<u64> {
    rollout_header::online_bytes(spec.schedule, spec.max_tokens, memory, schedule, prompt, trainable, unsupported)
}

pub(super) fn add_loaded_online_budget(
    need: &mut Need,
    model: &LlamaModel,
    rollout: &VfdpoRolloutSpec,
    prompt: usize,
) -> Result<()> {
    let adapter = model.adapter.as_ref().ok_or_else(unsupported)?;
    let fp = EmaMemoryFootprint::from_adapter(adapter, false);
    let memory = TrainingMemorySpec::from_model(model)?;
    let budget = online_bytes(
        rollout,
        &memory,
        &model.training_checkpoint_schedule(),
        prompt,
        fp.total_elements,
    )?;
    need.activation_bytes = need.activation_bytes.max(budget);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn report_detached(
    path: &Path,
    header: &RolloutHeader,
    data: &PreferenceData,
    rollout: &VfdpoRolloutSpec,
    prompt: usize,
    state: Option<&TrainerState>,
    adapter: Option<&Path>,
    cfg: &LoraConfig,
    layers: Option<&str>,
    targets: Option<&str>,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    ema_enabled: bool,
    optimizer: &Selection,
    device: Device,
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let fp = if let Some((_, fp)) = optimizer.memory {
        fp
    } else if let Some(state) = state {
        EmaMemoryFootprint::from_manifest(&state.params, false)
    } else {
        let mut cfg = cfg.clone();
        if let Some(targets) = targets {
            cfg.target_modules = LoraConfig::parse_targets(targets)?;
        }
        estimate_ema_footprint_from_headers_with_plan(
            path,
            None,
            adapter,
            &cfg,
            layers,
            false,
            None,
            targets.is_some(),
            false,
        )?
    };
    let trainable = fp.total_elements;
    let (chosen, rejected) = widths(&data.pairs);
    let (activation, logits) = estimate_exact_activations_and_logits(
        &header.memory,
        schedule,
        ScheduleTrainShape {
            seq_len: chosen.max(rejected),
            batch,
            dpo: DpoMemoryMode::Sequential {
                chosen_seq_len: chosen,
                rejected_seq_len: rejected,
                retained_grad_bytes: trainable.saturating_mul(4),
                needs_online_ref: false,
            },
        },
    );
    let online = online_bytes(rollout, &header.memory, schedule, prompt, trainable)?;
    let offline = activation.saturating_add(logits);
    eprintln!(
        "vfDPO preflight {offline} offline bytes, {online} online bytes ({})",
        rollout.schedule.as_str()
    );
    let ema_persistent = if ema_enabled {
        fp.persistent_shadow_bytes
    } else {
        0
    };
    let ema_scratch = if ema_enabled {
        fp.peak_scratch_bytes
    } else {
        0
    };
    let base_override = optimizer.planned_base_weight_bytes();
    let base_weight_bytes = if schedule.is_sac() || base_override.is_some() {
        detached_base_weight_bytes(path, device, base_override, schedule.is_sac(), Some(facts))?
    } else {
        preflight::estimate_weight_bytes(path)?.saturating_mul(preflight::weight_multiplier())
    };
    let optimizer_and_grad_bytes = optimizer.memory.map_or(trainable.saturating_mul(20), |(r, _)| {
        r.master_and_optim_bytes()
            .saturating_add(trainable.saturating_mul(8))
            .saturating_add(r.staging_and_workspace_bytes)
            .saturating_add(r.allocation_padding_bytes(ema_enabled))
    });
    let need = Need {
        base_weight_bytes,
        trainable_state_bytes: optimizer_and_grad_bytes.saturating_add(ema_persistent),
        activation_bytes: offline.max(online).max(ema_scratch),
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    preflight::run_with_facts(&need, facts, skip_preflight, true)
}
