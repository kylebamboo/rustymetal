//! Runtime support for `dpo-train`: auto content-addressed `ref_nlls` cache,
//! 4-file atomic `--resume` checkpoints, and step-boundary cooperative yielding (`exit 75`).

mod ckpt;
mod data;
pub(super) mod objective_args;
mod probe_runner;
mod refs;
mod setup;
mod train_loop;

use data::{PreferenceData, widths};
use objective_args::{DpoObjectiveInput, objective_state_error};
use probe_runner::run_dpo_autotune;
use refs::{cache_paths, missing_init_cache, publish_attached_cache};
use setup::{
    check_loaded_sac_topology, install_fresh_adapter, phase_b_need_with_ema,
    run_fresh_ema_preflight_dpo,
};
pub(super) use setup::check_step0_ref_parity;
use super::{resolve_checkpoint_every, yield_ctl};
use rustymetal::lora::train_probe::{
    TrainPlanCliConfig, resolve_detached_checkpoint_schedule,
    run_detached_resume_preflight_with_base_weights,
};
use ckpt::{DpoCheckpointCtx, load_dpo_ref_meta};
use rustymetal::dpo::ref_cache::{NONE_SHA256, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoTrainer, InitAdapterSnapshot, PreferenceLossKind, RefCacheKey,
    RefPolicyMode, check_apo_down_step0, check_cached_dynamic_ntk_schedule,
    compute_ref_nlls_with_mode, load_ref_cache, save_ref_cache_atomic,
};
use rustymetal::lora::checkpoint::{
    ERR_PREFERENCE_OBJECTIVE_MISMATCH, PeriodicCheckpointConfig, PreferenceObjective,
    PreferenceReferenceKind, ResumeExpectations, SaveReason, SavedTrainPlan,
};
use rustymetal::lora::telemetry::{
    RunStartEvent, TelemetryCliConfig, TrainingTelemetrySession, unix_time_ms,
};
use rustymetal::lora::{
    DEFAULT_TRAIN_STEPS, DeltaNormClamp, EmaCliConfig, EmaMemoryFootprint, LoraAdapter,
    LoraConfig, save_merged_checkpoint, validate_save_merged_ema_overlap,
};
use rustymetal::nn::{
    ERR_SELECTIVE_FROZEN_LM_HEAD, LlamaModel, TrainingCheckpointSchedule,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Device, Dtype, Error, Result};
use std::path::Path;
use std::time::Instant;
use train_loop::{DpoLoopCtx, run_dpo_loop};

pub(super) struct DpoArgs {
    pub(super) cfg: LoraConfig,
    pub(super) objective_input: DpoObjectiveInput,
    pub(super) delta_norm_clamp: Option<DeltaNormClamp>,
    pub(super) yield_cfg: yield_ctl::YieldConfig,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
    pub(super) telemetry_cfg: TelemetryCliConfig,
    pub(super) steps_opt: Option<usize>,
    pub(super) lr_opt: Option<f32>,
    pub(super) sched_kind_opt: Option<LrScheduleKind>,
    pub(super) warmup_opt: Option<usize>,
    pub(super) min_lr_opt: Option<f32>,
    pub(super) loraplus_opt: Option<f32>,
    pub(super) optimizer: super::optimizer::Selection,
    pub(super) batch_opt: Option<usize>,
    pub(super) accum_opt: Option<usize>,
    pub(super) resume: Option<String>,
    pub(super) init_adapter: Option<String>,
    pub(super) max_steps_this_run: Option<usize>,
    pub(super) save_trainer_state_flag: bool,
    pub(super) raw_mode: bool,
    pub(super) cache_ref_logprobs: Option<String>,
    pub(super) rewrite_ref_logprobs: bool,
    pub(super) ref_from_init_adapter: bool,
    pub(super) cpu: bool,
    pub(super) low_mem: bool,
    pub(super) data: Option<String>,
    pub(super) out: String,
    pub(super) model_path: String,
    pub(super) targets_spec: Option<String>,
    pub(super) layers_spec: Option<String>,
    pub(super) train_norms: bool,
    pub(super) train_lm_head: bool,
    pub(super) extra_saved: Vec<String>,
    pub(super) peft_experts: bool,
    pub(super) save_merged: Option<String>,
    pub(super) merged_dtype: Option<Dtype>,
    pub(super) use_ia3: bool,
    pub(super) ia3_ffn_spec: Option<Vec<String>>,
    pub(super) skip_preflight: bool,
    pub(super) preflight_only: bool,
    pub(super) trace_peak_mem: bool,
    pub(super) grad_checkpoint: bool,
    pub(super) checkpoint_every: Option<usize>,
    pub(super) train_plan_cli: TrainPlanCliConfig,
    pub(super) ema_cli: EmaCliConfig,
}

pub(super) fn run(args: DpoArgs) -> Result<()> {
    let DpoArgs {
        mut cfg,
        objective_input,
        delta_norm_clamp,
        yield_cfg,
        periodic_cfg,
        telemetry_cfg,
        steps_opt,
        lr_opt,
        sched_kind_opt,
        warmup_opt,
        min_lr_opt,
        loraplus_opt,
        optimizer,
        batch_opt,
        accum_opt,
        resume,
        init_adapter,
        max_steps_this_run,
        save_trainer_state_flag,
        raw_mode,
        cache_ref_logprobs,
        rewrite_ref_logprobs,
        ref_from_init_adapter,
        cpu,
        low_mem,
        data,
        out,
        model_path,
        targets_spec,
        layers_spec,
        train_norms,
        train_lm_head,
        extra_saved,
        peft_experts,
        save_merged,
        merged_dtype,
        use_ia3,
        ia3_ffn_spec,
        skip_preflight,
        preflight_only,
        trace_peak_mem,
        grad_checkpoint,
        checkpoint_every,
        train_plan_cli,
        ema_cli,
    } = args;

    let explicit_checkpoint_every = checkpoint_every;
    let legacy_checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    if low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    cfg.base_model_name_or_path = Some(model_path.clone());
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let path = Path::new(&model_path);

    // Stage 2: single verified --resume snapshot for train_plan, objective, and EMA validation.
    let (pre_resumed_state, dpo_cfg, saved_objective, no_ref_cache) = match (resume.as_deref(), objective_input) {
        (Some(resume_dir), DpoObjectiveInput::Deferred { objective, refs }) => {
            let st = train_plan_cli
                .precheck_resume_state(
                    "dpo-train",
                    true,
                    Path::new(resume_dir),
                    cpu,
                    preflight_only,
                    skip_preflight,
                    true,
                    batch_opt,
                    accum_opt,
                    explicit_checkpoint_every,
                    grad_checkpoint,
                )
                .map_err(objective_state_error)?;
            let (dpo_cfg, saved_objective, no_ref_cache) =
                objective.resolve(refs, Some(&st), init_adapter.is_some(), data.is_some())?;
            if st.uses_external_data && data.is_none() {
                return Err(Error::InvalidArgument(format!(
                    "--resume: checkpoint in {resume_dir} requires --data <file>"
                )));
            }
            (Some(st), dpo_cfg, saved_objective, no_ref_cache)
        }
        (None, DpoObjectiveInput::Resolved { dpo_cfg, saved_objective, no_ref_cache }) => {
            (None, dpo_cfg, saved_objective, no_ref_cache)
        }
        _ => return Err(Error::Internal("dpo objective resolution state mismatch".into())),
    };

    let resolved_ema_cfg = if let Some(ref st) = pre_resumed_state {
        ema_cli.resolve_for_resume("dpo-train", st, steps_opt)?
    } else {
        ema_cli.resolve_for_fresh("dpo-train", steps_opt.unwrap_or(DEFAULT_TRAIN_STEPS))?
    };
    if resolved_ema_cfg.is_some()
        && !out.is_empty()
        && let Some(merged_dir) = save_merged.as_deref()
    {
        validate_save_merged_ema_overlap("dpo-train", Path::new(&out), Path::new(merged_dir))?;
    }
    let bound_init = match &saved_objective {
        Some(PreferenceObjective::ApoDown { reference: PreferenceReferenceKind::InitCache, init_adapter_sha256, .. }) =>
            Some(init_adapter_sha256),
        _ => None,
    };
    let explicit_cache = cache_ref_logprobs.as_deref().map(Path::new);
    if bound_init.is_some() && let Some(cache) = explicit_cache && cache.symlink_metadata().is_err() {
        return Err(missing_init_cache(cache));
    }
    // Stage 3: bounded header-only topology & init-adapter frozen-head pre-check (zero mmap).
    let sac_active = train_plan_cli.sac
        || matches!(pre_resumed_state.as_ref().and_then(|s| s.train_plan.as_ref()), Some(SavedTrainPlan::Sac));
    let pre_topo = train_plan_cli.precheck_model_and_init_adapter(
        "dpo-train", true, path, false,
        init_adapter.as_deref().map(Path::new),
        pre_resumed_state.as_ref().and_then(|s| s.train_plan.as_ref()),
    )?;

    let effective_raw = raw_mode || pre_resumed_state.as_ref().is_some_and(|s| s.raw_mode);
    let prepared = if data.is_some() || resume.is_some() {
        Some(PreferenceData::read(path, data.as_deref(), dpo_cfg.kind, effective_raw)?)
    } else {
        None
    };
    let weight_digest = prepared.as_ref().and_then(PreferenceData::weights_digest);
    if let Some(PreferenceObjective::TokenWeighted { weights_sha256, .. }) = &saved_objective
        && weight_digest.as_ref() != Some(weights_sha256)
    {
        return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
    }
    if let (Some(init_sha), Some(st), Some(data)) = (bound_init, &pre_resumed_state, &prepared)
        && explicit_cache.is_none()
    {
        let vocab_size = match &pre_topo {
            Some(topo) => topo.vocab_size,
            None => rustymetal::lora::train_probe::headers::inspect_train_header(path, false)?.vocab_size,
        };
        let key = RefCacheKey::from_parts(
            &data.pairs, &data.delim, effective_raw, st.tokenizer_sha256.clone(),
            st.base_model_sha256.clone(), init_sha.clone(), data.pad(vocab_size),
        )?.with_ref_mode(RefPolicyMode::AttachedInitAdapter)?;
        let (cache, _) = cache_paths(Path::new(&out), resume.as_deref().map(Path::new), None, false, &key);
        if cache.symlink_metadata().is_err() {
            return Err(missing_init_cache(&cache));
        }
    }

    let facts = if cpu { rustymetal::preflight::probe_cpu() } else { rustymetal::preflight::probe() };
    if preflight_only && let Some(ref st) = pre_resumed_state {
        let needs_online_ref = dpo_cfg.kind.uses_reference_nlls() && no_ref_cache;
        let widths = widths(&prepared.as_ref().ok_or_else(|| Error::Internal("missing pre-checked preference data".into()))?.pairs);
        return run_detached_resume_preflight_with_base_weights(
            path, device, None, false, st, legacy_checkpoint_every, true, needs_online_ref, widths, &facts, skip_preflight,
        );
    }
    if preflight_only && let Some((r, ema)) = optimizer.memory {
        let sched = resolve_detached_checkpoint_schedule(
            train_plan_cli.sac, train_plan_cli.checkpoint_layers, legacy_checkpoint_every, pre_topo.as_ref(),
        )?;
        let prepared = match prepared {
            Some(data) => data,
            None => PreferenceData::read(path, None, dpo_cfg.kind, effective_raw)?,
        };
        let widths = widths(&prepared.pairs);
        return rustymetal::lora::train_probe::run_detached_riemannion_preflight(
            path, device, r, resolved_ema_cfg.map(|_| ema), &sched,
            batch_opt.unwrap_or(1), true, dpo_cfg.kind.uses_reference_nlls() && no_ref_cache, widths, &facts, skip_preflight,
        );
    }
    if preflight_only && (resolved_ema_cfg.is_some() || train_plan_cli.sac) {
        let needs_online_ref = dpo_cfg.kind.uses_reference_nlls() && no_ref_cache;
        let sched = resolve_detached_checkpoint_schedule(
            train_plan_cli.sac,
            train_plan_cli.checkpoint_layers,
            legacy_checkpoint_every,
            pre_topo.as_ref(),
        )?;
        let prepared = match prepared {
            Some(data) => data,
            None => PreferenceData::read(path, None, dpo_cfg.kind, effective_raw)?,
        };
        return run_fresh_ema_preflight_dpo(
            path, device, init_adapter.as_deref().map(Path::new), &cfg, layers_spec.as_deref(),
            targets_spec.as_deref(), train_norms, train_lm_head, &extra_saved, use_ia3,
            ia3_ffn_spec.as_deref(), peft_experts, widths(&prepared.pairs), &sched,
            batch_opt.unwrap_or(1), resolved_ema_cfg.is_some(), needs_online_ref, &facts, skip_preflight,
        );
    }
    let need_a = rustymetal::preflight::Need {
        base_weight_bytes: rustymetal::preflight::estimate_weight_bytes(path)?
            .saturating_mul(rustymetal::preflight::weight_multiplier()),
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    rustymetal::preflight::run_with_facts(&need_a, &facts, skip_preflight, preflight_only)?;
    if preflight_only {
        return Ok(());
    }
    // Load optional `dpo_ref_meta.json` only on real resume (zero ref-sidecar I/O on detached preflight).
    let pre_resumed_ref_meta = if dpo_cfg.kind == PreferenceLossKind::Dpo
        && let Some(resume_dir) = resume.as_deref()
    {
        let meta = load_dpo_ref_meta(Path::new(resume_dir))?;
        if matches!(meta, Some((RefPolicyMode::AttachedInitAdapter, _))) {
            if no_ref_cache {
                return Err(Error::InvalidArgument(
                    "dpo-train: --no-ref-cache cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter".into(),
                ));
            }
            if rewrite_ref_logprobs {
                return Err(Error::InvalidArgument(
                    "dpo-train: --rewrite-ref-logprobs cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter".into(),
                ));
            }
        }
        meta
    } else {
        None
    };
    let prepared = match prepared {
        Some(data) => data,
        None => PreferenceData::read(path, None, dpo_cfg.kind, effective_raw)?,
    };
    let t0 = Instant::now();
    let mut model = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        g.load_model()?
    } else {
        LlamaModel::load(path, device)?
    };
    let model_load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let metal_post_load_bytes = u64::try_from(rustymetal::alloc::live_bytes()).unwrap_or(0);
    check_loaded_sac_topology("dpo-train", &model, pre_topo.as_ref(), sac_active)?;
    if save_merged.is_some() && (!path.is_dir() || !model.is_dense_float()) {
        return Err(Error::Unsupported(
            "--save-merged requires a non-quantised dense safetensors model directory".into(),
        ));
    }

    let pad = prepared.pad(model.config.vocab_size);
    let PreferenceData { pairs, weighted, delim, .. } = prepared;
    let use_ref_cache = dpo_cfg.kind.uses_reference_nlls() && !no_ref_cache;
    let save_trainer_state = save_trainer_state_flag
        || resume.is_some()
        || max_steps_this_run.is_some()
        || yield_cfg.is_enabled()
        || periodic_cfg.is_enabled()
        || resolved_ema_cfg.is_some();

    let init_dir = init_adapter.as_deref().map(Path::new);
    let init_snapshot = if use_ref_cache && resume.is_none() {
        init_dir.map(InitAdapterSnapshot::capture).transpose()?
    } else {
        None
    };

    let t_adapter = Instant::now();
    let (
        mut trainer,
        sched,
        effective_peft_experts,
        mut batch,
        accum,
        start_step,
        total_steps,
        next,
        digests,
        resumed_ref_meta,
    ) = if let Some(resume_dir) = &resume {
        let rdir = Path::new(resume_dir);
        let peeked = pre_resumed_state.as_ref()
            .ok_or_else(|| Error::Internal("missing pre-checked resume state".into()))?;
        let (bm_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
        let ds_sha = RefCacheKey::from_parts(
            &pairs, &delim, effective_raw, tok_sha.clone(), bm_sha.clone(), NONE_SHA256.into(), pad,
        )?
        .dataset_sha256;
        let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), pairs.len());
        expect.raw_mode = raw_mode.then_some(true);
        expect.peft_experts = peft_experts.then_some(true);
        expect.batch = batch_opt;
        expect.accum = accum_opt;
        expect.total_steps = steps_opt;
        expect.lr_schedule_kind = sched_kind_opt;
        expect.max_lr = lr_opt;
        expect.min_lr = min_lr_opt;
        expect.warmup_steps = warmup_opt;
        expect.loraplus_lr_ratio = loraplus_opt;
        expect.optimizer_kind = Some(optimizer.kind);
        expect.cli_cmd = Some("dpo-train");
        expect.expected_checkpoint_every = explicit_checkpoint_every;
        expect.expected_grad_checkpoint = grad_checkpoint;
        expect.expected_checkpoint_layers = train_plan_cli.checkpoint_layers;
        expect.expected_sac = train_plan_cli.sac;
        expect.ema_decay_bits = ema_cli.decay_bits;
        expect.ema_start_step = ema_cli.start_step;
        expect.expected_checkpoint_id = Some(peeked.checkpoint_id.clone());
        expect.expected_ema = Some(resolved_ema_cfg.map(|c| (c.decay_bits(), c.start_step())));
        let loaded = DpoTrainer::from_checkpoint_with_objective(
            rdir, &mut model, dpo_cfg, &expect, saved_objective.as_ref(),
        ).map_err(objective_state_error)?;
        if loaded.state.train_plan.is_none() {
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(legacy_checkpoint_every))?;
        }
        let total_steps = loaded.schedule.total_steps;
        let ref_meta = pre_resumed_ref_meta;
        (
            loaded.trainer,
            loaded.schedule,
            loaded.peft_experts,
            loaded.batch,
            loaded.accum,
            loaded.completed_steps,
            total_steps,
            loaded.next_example_idx,
            Some((bm_sha, tok_sha, ds_sha)),
            ref_meta,
        )
    } else {
        let steps = steps_opt.unwrap_or(DEFAULT_TRAIN_STEPS);
        let lr = lr_opt.unwrap_or(5e-5);
        let sched_kind = sched_kind_opt.unwrap_or(LrScheduleKind::Constant);
        let warmup_steps = warmup_opt.unwrap_or(0);
        let min_lr = min_lr_opt.unwrap_or(0.0);
        let loraplus_lr_ratio = loraplus_opt.unwrap_or(1.0);
        let batch = batch_opt.unwrap_or(1);
        let accum = accum_opt.unwrap_or(1);
        if let Some(load_dir) = init_snapshot.as_ref().map(InitAdapterSnapshot::path).or(init_dir) {
            LoraAdapter::load_into(load_dir, &mut model)?;
        } else {
            install_fresh_adapter(
                &mut model,
                cfg,
                layers_spec.as_deref(),
                targets_spec.as_deref(),
                train_norms,
                train_lm_head,
                &extra_saved,
                use_ia3,
                ia3_ffn_spec,
            )?;
        }
        let sched = LrSchedule::new(sched_kind, lr, min_lr, warmup_steps, steps)?;
        let mut trainer = if optimizer.memory.is_some() {
            DpoTrainer::new_riemannion(&model, dpo_cfg, lr, Default::default())?
        } else {
            DpoTrainer::new(&model, dpo_cfg, lr, 0.0)?
        }.with_loraplus(&model, loraplus_lr_ratio)?;
        if let Some(ema_cfg) = resolved_ema_cfg {
            trainer.enable_ema(&model, ema_cfg)?;
        }
        let digests = if save_trainer_state || use_ref_cache {
            let (bm_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
            let ds_sha = RefCacheKey::from_parts(
                &pairs, &delim, raw_mode, tok_sha.clone(), bm_sha.clone(), NONE_SHA256.into(), pad,
            )?
            .dataset_sha256;
            Some((bm_sha, tok_sha, ds_sha))
        } else {
            None
        };
        (trainer, sched, peft_experts, batch, accum, 0usize, steps, 0usize, digests, None)
    };

    let adapter_init_ms = t_adapter.elapsed().as_secs_f64() * 1e3;
    trainer.set_delta_norm_clamp(delta_norm_clamp);
    let active_cfg = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.config.clone();
    let is_ia3 = model.adapter.as_ref().is_some_and(LoraAdapter::is_ia3);
    let ema_footprint = trainer.ema().and_then(|_| {
        model.adapter.as_ref().map(|ad| EmaMemoryFootprint::from_adapter(ad, effective_peft_experts))
    });
    if is_ia3 && delta_norm_clamp.is_some() {
        return Err(Error::InvalidArgument(
            "--max-lora-frob cannot be combined with an IA3 adapter".into(),
        ));
    }
    let mut auto_probe_event = None;
    let has_trainable_lm_head = model
        .adapter
        .as_ref()
        .is_some_and(LoraAdapter::has_trainable_lm_head);
    if resume.is_none() {
        if train_plan_cli.sac {
            model.check_sac_supported(Some("dpo-train"))?;
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac)?;
        } else if let Some(n_layers) = train_plan_cli.checkpoint_layers {
            model.check_selective_checkpoint_supported(Some("dpo-train"))?;
            if n_layers > model.config.num_layers {
                return Err(Error::InvalidArgument(
                    "dpo-train: --checkpoint-layers exceeds the model layer count".into(),
                ));
            }
            if n_layers > 0 && has_trainable_lm_head {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: {ERR_SELECTIVE_FROZEN_LM_HEAD}"
                )));
            }
            let mask = model.deterministic_checkpoint_mask(n_layers)?;
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(mask))?;
        } else if train_plan_cli.probe_enabled() {
            model.check_selective_checkpoint_supported(Some("dpo-train"))?;
            if has_trainable_lm_head {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: {ERR_SELECTIVE_FROZEN_LM_HEAD}"
                )));
            }
            let (win_batch, win_mask, ev) = run_dpo_autotune(
                &mut model,
                &trainer,
                &active_cfg,
                dpo_cfg,
                is_ia3,
                ema_footprint,
                use_ref_cache,
                ref_from_init_adapter,
                &pairs,
                path,
                low_mem,
                batch_opt,
                accum,
                total_steps,
                &train_plan_cli,
                &facts,
            )?;
            batch = win_batch;
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(win_mask))?;
            auto_probe_event = Some(ev);
        } else {
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(legacy_checkpoint_every))?;
        }
    }
    let active_schedule = model.training_checkpoint_schedule();
    let active_plan = SavedTrainPlan::from_schedule(active_schedule.clone());
    let (chosen_width, rejected_width) = widths(&pairs);
    let needs_online_ref = dpo_cfg.kind.uses_reference_nlls() && !use_ref_cache;
    let mode_tag = if is_ia3 {
        "IA3"
    } else {
        match (!model.is_dense_float(), active_cfg.use_dora) {
            (true, true) => "QDoRA",
            (false, true) => "DoRA",
            (true, false) => "QLoRA",
            (false, false) => "LoRA",
        }
    };
    let need_b = phase_b_need_with_ema(
        &model, &active_cfg, &active_schedule, chosen_width, rejected_width, batch, needs_online_ref, ema_footprint,
        rustymetal::lora::RiemannionMemory::for_optimizer(trainer.optimizer())?,
    )?;
    eprintln!(
        "loaded in {:.2?} ({} layers, {device:?}, {:?} + {mode_tag} on {} base, {:.2} GiB base weights)",
        t0.elapsed(),
        model.config.num_layers,
        dpo_cfg.kind,
        model.weight_kind_summary(),
        (model.base_weight_bytes() as u64) as f64 / (1u64 << 30) as f64
    );
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, false)?;
    let mut step0_refs = None;
    let mut ref_meta_to_save: Option<(String, String)> = None;
    if use_ref_cache {
        check_cached_dynamic_ntk_schedule(&model, &pairs, batch, accum, total_steps)?;
        let (mode, init_sha) = if let Some(PreferenceObjective::ApoDown { reference, init_adapter_sha256, .. }) = &saved_objective {
            let mode = if *reference == PreferenceReferenceKind::InitCache {
                RefPolicyMode::AttachedInitAdapter
            } else {
                RefPolicyMode::BaseDetached
            };
            (mode, init_adapter_sha256.clone())
        } else if let Some((rmode, rsha)) = resumed_ref_meta {
            (rmode, rsha)
        } else {
            let mode = if ref_from_init_adapter { RefPolicyMode::AttachedInitAdapter } else { RefPolicyMode::BaseDetached };
            let sha = init_snapshot.as_ref().map_or(NONE_SHA256, InitAdapterSnapshot::sha256).to_string();
            (mode, sha)
        };
        let (base_sha, tok_sha) = match &digests {
            Some((b, t, _)) => (b.clone(), t.clone()),
            None => model_and_tokenizer_sha256(path)?,
        };
        let key = RefCacheKey::from_parts(&pairs, &delim, effective_raw, tok_sha, base_sha, init_sha.clone(), pad)?
            .with_ref_mode(mode)?;
        let (cache_path, out_auto_cache) = cache_paths(
            Path::new(&out), resume.as_deref().map(Path::new), explicit_cache, rewrite_ref_logprobs, &key,
        );
        let is_auto = explicit_cache.is_none();
        let cache_disp = cache_path.display().to_string();
        let existed = cache_path.symlink_metadata().is_ok();
        let (ref_w, ref_l) = if existed && !rewrite_ref_logprobs {
            let (rw, rl) = load_ref_cache(&cache_path, &key, device)?;
            eprintln!("ref logprobs: cache hit {cache_disp} ({} pairs, pi_ref = {}, key {}…)", pairs.len(), key.pi_ref, key.short_id());
            (rw, rl)
        } else {
            if resume.is_some() && mode == RefPolicyMode::AttachedInitAdapter {
                return Err(missing_init_cache(&cache_path));
            }
            if is_auto {
                std::fs::create_dir_all(&out).map_err(|e| Error::Io(format!("{out}: {e}")))?;
            }
            let (rw, rl) = compute_ref_nlls_with_mode(&mut model, &pairs, pad, mode)?;
            save_ref_cache_atomic(&cache_path, &rw, &rl, &key, device)?;
            if rewrite_ref_logprobs && existed {
                eprintln!("ref logprobs: recomputed {} pair(s), replaced {cache_disp} (pi_ref = {}, key {}…)", pairs.len(), key.pi_ref, key.short_id());
            } else {
                eprintln!("ref logprobs: computed {} pair(s) with pi_ref = {}, wrote {cache_disp} (key {}…)", pairs.len(), key.pi_ref, key.short_id());
            }
            (rw, rl)
        };
        let refs = (ref_w, ref_l);
        let attached = mode == RefPolicyMode::AttachedInitAdapter;
        if start_step == 0 && total_steps > 0 && attached {
            if dpo_cfg.kind == PreferenceLossKind::ApoDown {
                // The first update traverses the dataset cyclically in order. Cap at one
                // full pass because repeated indices share the same singleton anchor.
                let n = pairs.len();
                let count = batch.saturating_mul(accum).min(n);
                let indices = (0..n).cycle().skip(next % n).take(count);
                check_apo_down_step0(&mut model, &pairs, indices, pad, dpo_cfg.beta, &refs)?;
            } else if ref_from_init_adapter && active_cfg.dropout == 0.0 && dpo_cfg.label_smoothing == 0.0 {
                step0_refs = Some(refs.clone());
            }
        }
        if existed && !rewrite_ref_logprobs && save_trainer_state && attached && cache_path != out_auto_cache
            && out_auto_cache.symlink_metadata().is_err()
        {
            publish_attached_cache(Path::new(&out), &out_auto_cache, &refs, &key, device)?;
        }
        ref_meta_to_save = Some((key.pi_ref.clone(), init_sha));
        trainer = trainer.with_ref_cache(refs.0, refs.1)?;
    }

    let objective = match saved_objective {
        Some(record) => Some(record),
        None if dpo_cfg.kind == PreferenceLossKind::ApoDown => {
            let (reference, sha) = match &ref_meta_to_save {
                Some((mode, sha)) if mode == rustymetal::dpo::PI_REF_INIT_ADAPTER => (PreferenceReferenceKind::InitCache, sha.as_str()),
                Some((_, sha)) => (PreferenceReferenceKind::BaseCache, sha.as_str()),
                None => (PreferenceReferenceKind::BaseLive, NONE_SHA256),
            };
            Some(PreferenceObjective::ApoDown { beta_bits: dpo_cfg.beta.to_bits(), reference, init_adapter_sha256: sha.into() })
        }
        None if dpo_cfg.kind == PreferenceLossKind::TokenWeighted => {
            let weights_sha256 = weight_digest.ok_or_else(|| Error::Internal("missing preference weights digest".into()))?;
            Some(PreferenceObjective::TokenWeighted {
                beta_bits: dpo_cfg.beta.to_bits(), gamma_bits: dpo_cfg.gamma.to_bits(), weights_sha256,
            })
        }
        None => None,
    };

    let end_step = match max_steps_this_run {
        Some(k) => total_steps.min(start_step.saturating_add(k)),
        None => total_steps,
    };
    telemetry_cfg.validate_step_window("dpo-train", start_step, end_step)?;
    let ckpt = DpoCheckpointCtx {
        out: Path::new(&out),
        save_trainer_state,
        periodic_cfg,
        digests: digests.as_ref(),
        ref_meta_to_save: ref_meta_to_save.as_ref(),
        objective: objective.as_ref(),
        uses_external_data: data.is_some(),
        raw_mode: effective_raw,
        peft_experts: effective_peft_experts,
        batch,
        accum,
        dataset_len: pairs.len(),
        schedule: sched,
        active_plan,
    };
    let run_start = RunStartEvent {
        ts_unix_ms: unix_time_ms(),
        git_sha: env!("RUSTYMETAL_GIT_SHA").to_string(),
        trainer: "dpo-train",
        model: model_path.clone(),
        batch: batch as u64,
        accum: accum as u64,
        checkpoint_every: model.checkpoint_every as u64,
        save_every: periodic_cfg.save_every,
        kernel_trace_active: telemetry_cfg.trace_kernels.is_some(),
        model_load_ms,
        adapter_init_ms,
        metal_post_load_bytes,
    };
    let mut telemetry = TrainingTelemetrySession::start_file_with_auto_probe(
        "dpo-train",
        &telemetry_cfg,
        auto_probe_event.as_ref(),
        &run_start,
    )?;
    let yield_ctl = yield_ctl::YieldController::new(yield_cfg, total_steps);

    rustymetal::alloc::reset_peak();
    let tracer = trace_peak_mem.then(rustymetal::preflight::PeakMemTracer::start);
    let loop_out = run_dpo_loop(DpoLoopCtx {
        trainer: &mut trainer,
        model: &mut model,
        dpo_cfg,
        sched,
        pairs: &pairs,
        weighted: weighted.as_deref(),
        batch,
        accum,
        pad,
        use_ref_cache,
        step0_refs: &mut step0_refs,
        start_step,
        end_step,
        next,
        periodic_cfg,
        ckpt: &ckpt,
        yield_ctl: &yield_ctl,
        tracer: tracer.as_ref(),
        telemetry: &mut telemetry,
    })?;
    let completed_steps = loop_out.completed_steps;
    let next = loop_out.next;
    let total_rows = loop_out.total_rows;
    let yielded_at = loop_out.yielded_at;
    let run_steps = completed_steps.saturating_sub(start_step);
    if let Some(t) = tracer {
        let tr = t.finish();
        if run_steps > 1 {
            eprintln!("{}", tr.summary_line());
        }
    }
    let total = loop_out.elapsed_secs;
    eprintln!(
        "{run_steps} preference steps ({completed_steps}/{total_steps}) in {total:.2} s ({:.0} forward tok/s); peak live buffers {:.0} MiB",
        total_rows as f64 / total.max(1e-9),
        rustymetal::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );
    let final_reason = if yielded_at.is_some() { SaveReason::CooperativeYield } else { SaveReason::Completed };
    ckpt.save_to_out(&trainer, &model, next, completed_steps, final_reason, &mut telemetry)?;
    telemetry.finish(completed_steps)?;
    if save_trainer_state {
        eprintln!("adapter and trainer state saved to {out} ({completed_steps}/{total_steps} steps)");
    } else if model.adapter.is_some() {
        eprintln!("adapter saved to {out}");
    }
    if let Some(y_step) = yielded_at {
        if let Some(p) = yield_ctl.path() {
            eprintln!("{}", yield_ctl::format_yield_log(y_step, total_steps, p));
        }
        std::process::exit(yield_ctl::EXIT_TEMPFAIL);
    }
    if let Some(merged_dir) = &save_merged {
        if trainer.ema().is_some() {
            validate_save_merged_ema_overlap("dpo-train", Path::new(&out), Path::new(merged_dir))?;
        }
        let Some(ad) = LoraAdapter::detach_from(&mut model)? else {
            return Err(Error::Internal("missing trained adapter before --save-merged".into()));
        };
        let shards = save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?;
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    Ok(())
}
