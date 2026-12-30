//! Post-load Mode-A autotune runner and detached width helper for `lora-train`.

use rustymetal::dpo::chat::{ChatDelimiters, parse_lora_jsonl};
use rustymetal::lora::checkpoint::model_arch_fingerprint;
use rustymetal::lora::telemetry::AutoProbeEvent;
use rustymetal::lora::{
    DpoMemoryMode, LoraConfig, LoraMemoryEstimate, LoraTrainer, ScheduleTrainShape,
    estimate_memory_for_schedule,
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

fn need_from_est(est: &LoraMemoryEstimate) -> (Need, u64) {
    let transient = est.activation_bytes.saturating_add(est.logit_bytes);
    let need = Need {
        base_weight_bytes: est.resident_base_weight_bytes,
        trainable_state_bytes: est
            .master_and_optim_bytes
            .saturating_add(est.grad_and_accum_bytes),
        activation_bytes: transient,
        pool_bytes: est.pool_bytes,
    };
    (need, transient)
}

pub(super) fn estimate_detached_width_lora(
    model_path: &Path,
    data: Option<&str>,
    raw_mode: bool,
    no_append_eos: bool,
) -> usize {
    if model_path.is_dir()
        && let Ok(tok) = Tokenizer::from_file(model_path.join("tokenizer.json"))
        && let Some(data_path) = data
        && let Ok(text) = std::fs::read_to_string(data_path)
        && let Ok(rows) = parse_lora_jsonl(&text, data_path)
    {
        let delim = if raw_mode {
            Ok(ChatDelimiters::raw())
        } else {
            ChatDelimiters::detect(&tok)
        };
        if let Ok(d) = delim {
            let max_len = rows
                .iter()
                .enumerate()
                .filter_map(|(i, r)| {
                    d.encode_lora_row(&tok, r, !no_append_eos, data_path, i + 1).ok()
                })
                .map(|(t, _)| t.len().saturating_sub(1))
                .max()
                .unwrap_or(0);
            if max_len > 0 {
                return max_len;
            }
        }
    }
    512
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_lora_autotune(
    model: &mut LlamaModel,
    trainer: &LoraTrainer,
    active_cfg: &LoraConfig,
    is_ia3: bool,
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
        adapter_and_kernel_flags: format_adapter_kernel_flags(
            active_cfg,
            is_ia3,
            low_mem,
            trainer.loop_aux_exit_weight() > 0.0,
        ),
        max_seq_len: max_width,
        dynamic_ntk_cap,
        budget_bytes: 0,
        pinned_batch,
        accum,
    };
    let opt_state = trainer.opt().state();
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
            let est = estimate_memory_for_schedule(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: width,
                    batch: b,
                    dpo: DpoMemoryMode::None,
                },
            )?;
            Ok(need_from_est(&est))
        },
        |m, b, mask| {
            let sched = TrainingCheckpointSchedule::Mask(mask.to_vec());
            let est = estimate_memory_for_schedule(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: max_width,
                    batch: b,
                    dpo: DpoMemoryMode::None,
                },
            )?;
            let (need, _) = need_from_est(&est);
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
