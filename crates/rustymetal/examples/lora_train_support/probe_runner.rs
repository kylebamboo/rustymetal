//! Post-load Mode-A autotune runner and detached width helper for `lora-train`.

use rustymetal::lora::checkpoint::model_arch_fingerprint;
use rustymetal::lora::telemetry::AutoProbeEvent;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, LoraConfig, LoraMemoryEstimate, LoraTrainer,
    ScheduleTrainShape, estimate_memory_for_schedule_with_optimizer,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::lora::train_probe::headers::hash_model_header_and_samples_sha256;
use rustymetal::lora::train_probe::{
    TrainAutotuneRequest, TrainPlanCliConfig, TrainProfileKeyInputs, TrialAbort,
    default_train_profile_dir, format_adapter_kernel_flags, resolve_or_calibrate_train_plan,
};
use rustymetal::preflight::autotune::CheckpointProfileIdentity;
use rustymetal::preflight::{Facts, Need, assess};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::Result;
use std::path::Path;

fn need_from_est(est: &LoraMemoryEstimate, riemannion: Option<rustymetal::lora::RiemannionMemory>) -> (Need, u64) {
    let need = est.to_preflight_need();
    let transient = need.activation_bytes
        .saturating_add(est.optim_staging_and_workspace_bytes)
        .saturating_add(riemannion.map_or(0, rustymetal::lora::RiemannionMemory::workspace_padding_bytes));
    (need, transient)
}

pub(super) fn estimate_detached_width_lora(
    model_path: &Path,
    data: Option<&str>,
    raw_mode: bool,
    no_append_eos: bool,
) -> Result<usize> {
    let tok = if model_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let header = rustymetal::gguf::parse_header_from_file(model_path)?;
        Tokenizer::from_gguf_header(&header)?
    } else {
        Tokenizer::from_file(model_path.join("tokenizer.json"))?
    };
    let data_owned = data.map(str::to_string);
    let (examples, _) = super::setup::encode_dataset(&tok, &data_owned, raw_mode, no_append_eos)?;
    let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
    Ok(max_seq.saturating_sub(1).max(1))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_lora_autotune(
    model: &mut LlamaModel,
    trainer: &LoraTrainer,
    active_cfg: &LoraConfig,
    is_ia3: bool,
    ema_footprint: Option<EmaMemoryFootprint>,
    model_path: &Path,
    offload_mode: &str,
    low_mem: bool,
    max_seq_tokens: usize,
    pinned_batch: Option<usize>,
    accum: usize,
    plan_cli: &TrainPlanCliConfig,
    facts: &Facts,
) -> Result<(usize, Vec<bool>, AutoProbeEvent)> {
    let id = CheckpointProfileIdentity::current(facts);
    let header_sha = hash_model_header_and_samples_sha256(model_path)?;
    let max_width = max_seq_tokens.saturating_sub(1).max(1);
    let dynamic_ntk_cap = match model.config.rope_scaling {
        rustymetal::rope::Scaling::Dynamic {
            max_position_embeddings,
            ..
        } => Some(max_position_embeddings.max(0.0) as usize),
        _ => None,
    };
    let mut adapter_flags = format_adapter_kernel_flags(
            active_cfg,
            is_ia3,
            low_mem,
            trainer.loop_aux_exit_weight() > 0.0,
        );
    if let Some(basis) = model.adapter.as_ref().and_then(|ad| ad.nb_basis_sha256()) {
        adapter_flags.push_str(&format!(";nb_lora_basis_sha256={basis}"));
    }
    let riemannion = rustymetal::lora::RiemannionMemory::for_optimizer(trainer.optimizer())?;
    let key_inputs_base = TrainProfileKeyInputs {
        rustymetal_git_sha: id.rustymetal_git_sha,
        trainer: "lora-train".into(),
        loss_and_ref_policy: if accum > 1 {
            "sft:nll_sum".into()
        } else {
            "sft:mean_ce".into()
        },
        gpu_device_signature: id.gpu_device_signature,
        model_arch_fingerprint: model_arch_fingerprint(model),
        model_header_sample_sha256: header_sha,
        wsp_patch_digest: model
            .wsp_patch_digest()
            .map(|d| rustymetal::sha256::format_hex(&d)),
        offload_mode: offload_mode.to_string(),
        map_weight_files: rustymetal::preflight::weight_multiplier() == 1,
        adapter_and_kernel_flags: adapter_flags,
        max_seq_len: max_width,
        dpo_seq_widths: None,
        dynamic_ntk_cap,
        budget_bytes: 0,
        pinned_batch,
        accum,
        ema_footprint,
        riemannion,
    };
    let opt_state = trainer.optimizer().state();
    let req = TrainAutotuneRequest {
        cmd: "lora-train",
        recalibrate: plan_cli.recalibrate,
        explicit_mem_budget: plan_cli.mem_budget_bytes,
        pinned_batch,
        max_data_width: max_width,
        profile_dir: default_train_profile_dir(),
        key_inputs_base,
        opt_state_to_materialize: &opt_state,
    };
    let use_accum_nll_sum = accum > 1;
    let res = resolve_or_calibrate_train_plan(
        model,
        facts,
        req,
        |_b| true,
        |m, b, width, mask| {
            let sched = TrainingCheckpointSchedule::Mask(mask.to_vec());
            let est = estimate_memory_for_schedule_with_optimizer(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: width,
                    batch: b,
                    dpo: DpoMemoryMode::None,
                },
                ema_footprint,
                riemannion,
            )?;
            Ok(need_from_est(&est, riemannion))
        },
        |m, b, mask| {
            let sched = TrainingCheckpointSchedule::Mask(mask.to_vec());
            let est = estimate_memory_for_schedule_with_optimizer(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: max_width,
                    batch: b,
                    dpo: DpoMemoryMode::None,
                },
                ema_footprint,
                riemannion,
            )?;
            let (need, _) = need_from_est(&est, riemannion);
            Ok(assess(&need, facts).level)
        },
        |m, b, width, _budget| {
            let metrics = trainer
                .probe_fwd_bwd_step(m, b, width, use_accum_nll_sum)
                .map_err(TrialAbort::Fatal)?;
            Ok(metrics.forward_rows)
        },
    )?;
    Ok((res.batch, res.ckpt_mask, res.auto_probe_event))
}
