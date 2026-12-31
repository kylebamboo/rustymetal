//! Post-load Mode-A autotune runner and detached width helper for `dpo-train`.

use rustymetal::dpo::chat::{ChatDelimiters, parse_preference_jsonl};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceLossKind, PreferencePair, check_cached_dynamic_ntk_schedule,
    requires_sequential_backward_for_active,
};
use rustymetal::lora::checkpoint::model_arch_fingerprint;
use rustymetal::lora::telemetry::AutoProbeEvent;
use rustymetal::lora::{
    DpoMemoryMode, LoraConfig, LoraMemoryEstimate, ScheduleTrainShape, estimate_memory_for_schedule,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::lora::train_probe::headers::hash_model_header_and_samples_sha256;
use rustymetal::lora::train_probe::{
    TrainAutotuneRequest, TrainPlanCliConfig, TrainProfileKeyInputs, TrialAbort,
    check_probe_live_boundary, default_train_profile_dir, format_adapter_kernel_flags,
    resolve_or_calibrate_train_plan,
};
use rustymetal::preflight::autotune::CheckpointProfileIdentity;
use rustymetal::preflight::{Facts, Need, assess};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Error, Result};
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

pub(super) fn estimate_detached_widths_dpo(
    model_path: &Path,
    data: Option<&str>,
    raw_mode: bool,
) -> Result<(usize, usize)> {
    let tok = if model_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let header = rustymetal::gguf::parse_header_from_file(model_path)?;
        Tokenizer::from_gguf_header(&header)?
    } else {
        Tokenizer::from_file(model_path.join("tokenizer.json"))?
    };
    let triples: Vec<(String, String, String)> = match data {
        None => super::setup::BUILTIN_PREFS
            .iter()
            .map(|(p, c, r)| ((*p).to_string(), (*c).to_string(), (*r).to_string()))
            .collect(),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            parse_preference_jsonl(&text, f)?
        }
    };
    let delim = if raw_mode {
        ChatDelimiters::raw()
    } else {
        ChatDelimiters::detect(&tok)?
    };
    let pairs = triples
        .iter()
        .map(|(p, c, r)| delim.encode_pair(&tok, p, c, r))
        .collect::<Result<Vec<_>>>()?;
    let chosen_width = pairs
        .iter()
        .map(|p| p.chosen_tokens.len().saturating_sub(1))
        .max()
        .unwrap_or(1)
        .max(1);
    let rejected_width = pairs
        .iter()
        .map(|p| p.rejected_tokens.len().saturating_sub(1))
        .max()
        .unwrap_or(1)
        .max(1);
    Ok((chosen_width, rejected_width))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_dpo_autotune(
    model: &mut LlamaModel,
    trainer: &DpoTrainer,
    active_cfg: &LoraConfig,
    dpo_cfg: DpoConfig,
    is_ia3: bool,
    use_ref_cache: bool,
    pairs: &[PreferencePair],
    model_path: &Path,
    low_mem: bool,
    pinned_batch: Option<usize>,
    accum: usize,
    total_steps: usize,
    plan_cli: &TrainPlanCliConfig,
    facts: &Facts,
) -> Result<(usize, Vec<bool>, AutoProbeEvent)> {
    let id = CheckpointProfileIdentity::current(facts);
    let header_sha = hash_model_header_and_samples_sha256(model_path)?;
    let chosen_width = pairs
        .iter()
        .map(|p| p.chosen_tokens.len().saturating_sub(1))
        .max()
        .unwrap_or(1)
        .max(1);
    let rejected_width = pairs
        .iter()
        .map(|p| p.rejected_tokens.len().saturating_sub(1))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_width = chosen_width.max(rejected_width);
    let dynamic_ntk_cap = match model.config.rope_scaling {
        rustymetal::rope::Scaling::Dynamic {
            max_position_embeddings,
            ..
        } => Some(max_position_embeddings.max(0.0) as usize),
        _ => None,
    };
    let key_inputs_base = TrainProfileKeyInputs {
        rustymetal_git_sha: id.rustymetal_git_sha,
        trainer: "dpo-train".into(),
        loss_and_ref_policy: format!("{:?}:ref_cache={}", dpo_cfg.kind, u8::from(use_ref_cache)),
        gpu_device_signature: id.gpu_device_signature,
        model_arch_fingerprint: model_arch_fingerprint(model),
        model_header_sample_sha256: header_sha,
        wsp_patch_digest: model
            .wsp_patch_digest()
            .map(|d| rustymetal::sha256::format_hex(&d)),
        offload_mode: "none".into(),
        map_weight_files: rustymetal::preflight::weight_multiplier() == 1,
        adapter_and_kernel_flags: format_adapter_kernel_flags(active_cfg, is_ia3, low_mem, false),
        max_seq_len: max_width,
        dpo_seq_widths: Some((chosen_width, rejected_width)),
        dynamic_ntk_cap,
        budget_bytes: 0,
        pinned_batch,
        accum,
    };

    let mut allowed_batches = [true; 5];
    if use_ref_cache {
        for (b, slot) in allowed_batches.iter_mut().enumerate().skip(1) {
            *slot = check_cached_dynamic_ntk_schedule(model, pairs, b, accum, total_steps).is_ok();
        }
    }

    let needs_online_ref = dpo_cfg.kind == PreferenceLossKind::Dpo && !use_ref_cache;
    let opt_state = trainer.opt.state();
    let req = TrainAutotuneRequest {
        cmd: "dpo-train",
        recalibrate: plan_cli.recalibrate,
        explicit_mem_budget: plan_cli.mem_budget_bytes,
        pinned_batch,
        max_data_width: max_width,
        profile_dir: default_train_profile_dir(),
        key_inputs_base,
        opt_state_to_materialize: &opt_state,
    };
    let res = resolve_or_calibrate_train_plan(
        model,
        facts,
        req,
        |b| allowed_batches.get(b).copied().unwrap_or(false),
        |m, b, width, mask| {
            let sched = TrainingCheckpointSchedule::Mask(mask.to_vec());
            let cw = chosen_width.min(width).max(1);
            let rw = rejected_width.min(width).max(1);
            let seq_bwd = requires_sequential_backward_for_active(m, sched.is_active());
            let dpo_mode = if seq_bwd {
                DpoMemoryMode::Sequential {
                    chosen_seq_len: cw,
                    rejected_seq_len: rw,
                    retained_grad_bytes: 0,
                    needs_online_ref,
                }
            } else {
                DpoMemoryMode::Joint {
                    chosen_seq_len: cw,
                    rejected_seq_len: rw,
                }
            };
            let est = estimate_memory_for_schedule(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: width,
                    batch: b,
                    dpo: dpo_mode,
                },
            )?;
            Ok(need_from_est(&est))
        },
        |m, b, mask| {
            let sched = TrainingCheckpointSchedule::Mask(mask.to_vec());
            let seq_bwd = requires_sequential_backward_for_active(m, sched.is_active());
            let dpo_mode = if seq_bwd {
                DpoMemoryMode::Sequential {
                    chosen_seq_len: chosen_width,
                    rejected_seq_len: rejected_width,
                    retained_grad_bytes: 0,
                    needs_online_ref,
                }
            } else {
                DpoMemoryMode::Joint {
                    chosen_seq_len: chosen_width,
                    rejected_seq_len: rejected_width,
                }
            };
            let est = estimate_memory_for_schedule(
                m,
                active_cfg,
                &sched,
                ScheduleTrainShape {
                    seq_len: max_width,
                    batch: b,
                    dpo: dpo_mode,
                },
            )?;
            let (need, _) = need_from_est(&est);
            Ok(assess(&need, facts).level)
        },
        |m, b, width, cur_budget| {
            let cw = chosen_width.min(width).max(1);
            let rw = rejected_width.min(width).max(1);
            let mut live_abort: Option<String> = None;
            let step_res = trainer.probe_fwd_bwd_step_with_check(
                m,
                b,
                cw,
                rw,
                use_ref_cache,
                &mut || {
                    if let Err(TrialAbort::LiveLimit(reason)) = check_probe_live_boundary(cur_budget) {
                        live_abort = Some(reason.clone());
                        return Err(Error::InvalidArgument(reason));
                    }
                    Ok(())
                },
            );
            if let Some(reason) = live_abort {
                return Err(TrialAbort::LiveLimit(reason));
            }
            let metrics = step_res.map_err(TrialAbort::Fatal)?;
            Ok(metrics.forward_rows)
        },
    )?;
    Ok((res.batch, res.ckpt_mask, res.auto_probe_event))
}
