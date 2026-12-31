//! Detached pre-mapping Phase B memory estimation for `--preflight-only --resume` and
//! fresh/warm-start EMA `--preflight-only` (ZERO `ReadOnlyMap::map_file`, honoring GGUF offload
//! placement and Qwen4 schedule/`84.00 GiB` ceiling checks).

use crate::lora::RiemannionMemory;
use super::headers::{TrainHeaderTopology, inspect_train_header};
use crate::gguf::GgufHeaderPlan;
use crate::lora::checkpoint::TrainerState;
use crate::lora::{
    DpoMemoryMode, EmaMemoryFootprint, ScheduleTrainShape, chunked_logit_bytes,
    estimate_exact_activations_and_logits,
};
use crate::nn::{
    ERR_SAC_UNSUPPORTED_MODEL, ERR_SELECTIVE_UNSUPPORTED_MODEL, TrainingCheckpointSchedule,
    deterministic_mask_from_geometries,
};
use crate::preflight::{
    Facts, Need, estimate_weight_bytes, planned_gguf_training_weight_bytes, probe_cpu,
    run_with_facts, weight_multiplier,
};
use crate::{Device, Error, Result};
use std::path::Path;

#[doc(hidden)]
pub fn detached_base_weight_bytes(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    force_resident: bool,
    facts: Option<&Facts>,
) -> Result<u64> {
    if let Some(bytes) = base_weight_override {
        return Ok(bytes);
    }
    if model_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let cpu_facts;
        let effective_facts = match facts {
            Some(f) => f,
            None => {
                cpu_facts = probe_cpu();
                &cpu_facts
            }
        };
        let (plan, placement) = if force_resident {
            GgufHeaderPlan::inspect_resident_placement(model_path, device, effective_facts)?
        } else {
            GgufHeaderPlan::inspect_default_placement(model_path, device, effective_facts)?
        };
        return Ok(planned_gguf_training_weight_bytes(&plan, &placement));
    }
    Ok(estimate_weight_bytes(model_path)?.saturating_mul(weight_multiplier()))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detached_phase_b_need(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    total_trainable: u64,
    extra_trainable_bytes: u64,
    extra_activation_bytes: u64,
    riemannion: Option<RiemannionMemory>,
    ema_fp: Option<EmaMemoryFootprint>,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: Option<&Facts>,
) -> Result<Need> {
    let topo = inspect_train_header(model_path, offload_active)?;
    if schedule.is_sac() && !topo.sac_supported {
        return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
    }
    let base_weight_bytes = detached_base_weight_bytes(
        model_path,
        device,
        base_weight_override,
        schedule.is_sac(),
        facts,
    )?;
    let master_and_optim = riemannion.map_or(total_trainable.saturating_mul(12), RiemannionMemory::master_and_optim_bytes)
        .saturating_add(ema_fp.map_or(0, |fp| fp.persistent_shadow_bytes));
    let grad_and_accum = total_trainable.saturating_mul(8);
    let optimizer_workspace_bytes = riemannion.map_or(0, |r| {
        r.staging_and_workspace_bytes.saturating_add(r.allocation_padding_bytes(ema_fp.is_some()))
    });
    let trainable_state_bytes = master_and_optim
        .saturating_add(grad_and_accum)
        .saturating_add(optimizer_workspace_bytes)
        .saturating_add(extra_trainable_bytes);
    let retained_grad_bytes = total_trainable.saturating_mul(4);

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
                batch,
                dpo,
            }
        } else {
            ScheduleTrainShape {
                seq_len: cw,
                batch,
                dpo: DpoMemoryMode::None,
            }
        };
        let (act, logits) = estimate_exact_activations_and_logits(spec, schedule, shape);
        act.saturating_add(logits)
    } else {
        let ck = match *schedule {
            TrainingCheckpointSchedule::Interval(n) => n,
            TrainingCheckpointSchedule::Mask(_) => {
                return Err(Error::Unsupported(ERR_SELECTIVE_UNSUPPORTED_MODEL.into()));
            }
            TrainingCheckpointSchedule::Sac => {
                return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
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
                "detached --preflight-only: unavailable activation geometry for model architecture {:?}",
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
        let tokens = s(batch).saturating_mul(s(seq_len));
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
            .saturating_mul(s(batch))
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

    let activation_bytes = activation_bytes.saturating_add(extra_activation_bytes);
    let effective_activation_bytes = match ema_fp {
        Some(fp) => fp
            .effective_peak_transient(grad_and_accum, activation_bytes)
            .saturating_sub(grad_and_accum),
        None => activation_bytes,
    };
    let need = Need {
        base_weight_bytes,
        trainable_state_bytes,
        activation_bytes: effective_activation_bytes,
        pool_bytes: crate::alloc::max_cached_bytes() as u64,
    };
    check_qwen4_peak(&topo.model_arch, &need)?;
    Ok(need)
}

fn check_qwen4_peak(model_arch: &str, need: &Need) -> Result<()> {
    if model_arch == "qwen4exp" && need.total() > (84u64 << 30) {
        return Err(Error::Unsupported(format!(
            "lora-train: Qwen4 estimated training peak {:.2} GiB exceeds 84.00 GiB",
            need.total() as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(())
}

fn resume_state_parts(
    state: &TrainerState,
    legacy_checkpoint_every: usize,
) -> (u64, Option<EmaMemoryFootprint>, TrainingCheckpointSchedule) {
    let total_trainable: u64 = state
        .params
        .iter()
        .map(|p| p.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64)))
        .fold(0u64, u64::saturating_add);
    let ema_fp = state
        .ema
        .as_ref()
        .map(|_| EmaMemoryFootprint::from_manifest(&state.params, state.peft_experts));
    let schedule = match &state.train_plan {
        Some(plan) => plan.to_schedule(),
        None => TrainingCheckpointSchedule::Interval(legacy_checkpoint_every),
    };
    (total_trainable, ema_fp, schedule)
}

/// Compute the detached pre-mapping Phase B [`Need`] strictly from bounded `trainer_state.json`
/// and bounded model headers (ZERO weight mapping, ZERO optimizer/adapter tensor loads, ZERO DPO
/// ref I/O, ZERO training-cache syscalls).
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
    let (total_trainable, ema_fp, schedule) = resume_state_parts(state, legacy_checkpoint_every);
    detached_phase_b_need(
        model_path,
        Device::Cpu,
        None,
        offload_active,
        total_trainable,
        0,
        0,
        state.riemannion.as_ref().map(|r| {
            RiemannionMemory::from_shapes(state.params.iter().map(|p| p.shape.as_slice()), r.grad_clip_bits.is_some())
        }).transpose()?,
        ema_fp,
        &schedule,
        state.batch,
        is_dpo,
        needs_online_ref,
        widths,
        None,
    )
}

/// Detached pre-mapping `--preflight-only --resume` estimation with optional pre-planned GGUF
/// resident weight bytes (zero mmap).
#[allow(clippy::too_many_arguments)]
pub fn run_detached_resume_preflight_with_base_weights(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    state: &TrainerState,
    legacy_checkpoint_every: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let (total_trainable, ema_fp, schedule) = resume_state_parts(state, legacy_checkpoint_every);
    let need = detached_phase_b_need(
        model_path,
        device,
        base_weight_override,
        offload_active,
        total_trainable,
        0,
        0,
        state.riemannion.as_ref().map(|r| {
            RiemannionMemory::from_shapes(state.params.iter().map(|p| p.shape.as_slice()), r.grad_clip_bits.is_some())
        }).transpose()?,
        ema_fp,
        &schedule,
        state.batch,
        is_dpo,
        needs_online_ref,
        widths,
        Some(facts),
    )?;
    run_with_facts(&need, facts, skip_preflight, true)
}

/// Detached pre-mapping `--preflight-only --resume` estimation (default offload options).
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

/// Build the exact [`TrainingCheckpointSchedule`] for detached pre-mapping preflight from
/// `--sac`, `--checkpoint-layers` (via [`deterministic_mask_from_geometries`]), or legacy interval.
pub fn resolve_detached_checkpoint_schedule(
    sac: bool,
    checkpoint_layers: Option<usize>,
    legacy_checkpoint_every: usize,
    pre_topo: Option<&TrainHeaderTopology>,
) -> Result<TrainingCheckpointSchedule> {
    if sac {
        if !pre_topo.is_some_and(|t| t.sac_supported) {
            return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
        }
        return Ok(TrainingCheckpointSchedule::Sac);
    }
    if let Some(n) = checkpoint_layers {
        let spec = pre_topo
            .and_then(|t| t.memory_spec.as_ref())
            .ok_or_else(|| Error::Unsupported(ERR_SELECTIVE_UNSUPPORTED_MODEL.into()))?;
        let mask = deterministic_mask_from_geometries(&spec.layers, n)?;
        Ok(TrainingCheckpointSchedule::Mask(mask))
    } else {
        Ok(TrainingCheckpointSchedule::Interval(legacy_checkpoint_every))
    }
}

/// Run detached pre-mapping Phase B preflight for fresh or `--init-adapter` EMA or SAC runs
/// (`ema_fp: None` bills trainable/activation/SAC without EMA persistent or scratch bytes).
#[allow(clippy::too_many_arguments)]
pub fn run_detached_fresh_plan_preflight(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    total_trainable: u64,
    ema_fp: Option<EmaMemoryFootprint>,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let need = detached_phase_b_need(
        model_path,
        device,
        base_weight_override,
        offload_active,
        total_trainable,
        0,
        0,
        None,
        ema_fp,
        schedule,
        batch,
        is_dpo,
        needs_online_ref,
        widths,
        Some(facts),
    )?;
    run_with_facts(&need, facts, skip_preflight, true)
}

/// Detached pre-mapping Phase B [`Need`] for fresh or `--init-adapter` EMA `--preflight-only`
/// runs (ZERO `ReadOnlyMap::map_file`, full Phase B trainable/activation + EMA persistent/scratch
/// billing, effective GGUF offload placement, and Qwen4 schedule/`84.00 GiB` ceiling enforcement).
#[allow(clippy::too_many_arguments)]
pub fn detached_fresh_ema_need(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    ema_fp: EmaMemoryFootprint,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: Option<&Facts>,
) -> Result<Need> {
    detached_phase_b_need(
        model_path,
        device,
        base_weight_override,
        offload_active,
        ema_fp.total_elements,
        0,
        0,
        None,
        Some(ema_fp),
        schedule,
        batch,
        is_dpo,
        needs_online_ref,
        widths,
        facts,
    )
}

/// Run detached pre-mapping Phase B preflight for fresh or `--init-adapter` EMA `--preflight-only`.
#[allow(clippy::too_many_arguments)]
pub fn run_detached_fresh_ema_preflight(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    ema_fp: EmaMemoryFootprint,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    is_dpo: bool,
    needs_online_ref: bool,
    widths: (usize, usize),
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let need = detached_fresh_ema_need(
        model_path,
        device,
        base_weight_override,
        offload_active,
        ema_fp,
        schedule,
        batch,
        is_dpo,
        needs_online_ref,
        widths,
        Some(facts),
    )?;
    run_with_facts(&need, facts, skip_preflight, true)
}

/// Header-only admission for NB-LoRA before deriving or allocating the basis.
#[allow(clippy::too_many_arguments)]
pub fn detached_null_basis_need(
    model_path: &Path,
    device: Device,
    base_weight_override: Option<u64>,
    offload_active: bool,
    plan: &crate::lora::null_basis::NullBasisPlan,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    width: usize,
    facts: &Facts,
) -> Result<Need> {
    let basis_bytes = plan.basis_bytes();
    let steady = detached_phase_b_need(
        model_path,
        device,
        base_weight_override,
        offload_active,
        plan.trainable_elements(),
        basis_bytes,
        plan.fold_scratch_bytes(schedule),
        None,
        None,
        schedule,
        batch,
        false,
        false,
        (width, width),
        Some(facts),
    )?;
    // Both fresh install and detached restore copy the host bases into arrays.
    let install = Need {
        base_weight_bytes: steady.base_weight_bytes,
        trainable_state_bytes: basis_bytes,
        activation_bytes: basis_bytes,
        pool_bytes: steady.pool_bytes,
    };
    if install.total() > steady.total() {
        let topo = inspect_train_header(model_path, offload_active)?;
        check_qwen4_peak(&topo.model_arch, &install)?;
        Ok(install)
    } else {
        Ok(steady)
    }
}

/// Preflight a Riemannion warm-start without mapping model weights or adapter tensors.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn run_detached_riemannion_preflight(
    model_path: &Path, device: Device, base_weight_override: Option<u64>, riemannion: RiemannionMemory, ema_fp: Option<EmaMemoryFootprint>,
    schedule: &TrainingCheckpointSchedule, batch: usize, is_dpo: bool, needs_online_ref: bool,
    widths: (usize, usize), facts: &Facts, skip_preflight: bool,
) -> Result<()> {
    let need = detached_phase_b_need(
        model_path, device, base_weight_override, false, riemannion.elements, 0, 0, Some(riemannion), ema_fp,
        schedule, batch, is_dpo, needs_online_ref, widths, Some(facts),
    )?;
    run_with_facts(&need, facts, skip_preflight, true)
}
