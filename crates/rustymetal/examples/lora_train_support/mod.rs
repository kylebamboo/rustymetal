//! Runtime support for LoRA training, including dataset encoding and checkpoints.

mod args;
mod ckpt;
pub(super) use args::Args;
pub(super) mod loop_guard;
mod memory_trace;
pub(super) mod nb_args;
mod nb_startup;
mod nb_outputs;
mod probe_runner;
mod setup;
mod train_loop;
pub(super) mod yield_ctl;

use probe_runner::{estimate_detached_width_lora, run_lora_autotune};
pub(super) use setup::{ExpertSelection, check_adapter_source_flags, parse_expert_selection};
use setup::{
    check_loaded_sac_topology, encode_dataset, pad_token_id, parse_layers, phase_b_need_with_ema,
    planned_detached_gguf_weight_bytes, run_fresh_ema_preflight_lora, sac_offload_requested,
};
use super::{resolve_checkpoint_every, usage};
use rustymetal::lora::train_probe::{
    resolve_detached_checkpoint_schedule,
    run_detached_resume_preflight_with_base_weights,
};
use ckpt::LoraCheckpointCtx;
use memory_trace::TrainingMemoryTrace;
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SaveReason, SavedTrainPlan, dataset_sha256,
    peek_trainer_state_metadata,
};
use rustymetal::lora::telemetry::{
    RunStartEvent, TrainingTelemetrySession, unix_time_ms,
};
use rustymetal::lora::{
    DEFAULT_TRAIN_STEPS, DpoMemoryMode, EmaMemoryFootprint,
    Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, ScheduleTrainShape,
    estimate_memory_for_schedule_with_optimizer, save_merged_checkpoint,
    save_merged_checkpoint_with_path_check,
    validate_save_merged_ema_overlap,
};
use train_loop::{TrainLoopCtx, run_train_loop};
use rustymetal::nn::TrainingCheckpointSchedule;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype, Error, Result};
use std::path::Path;
use std::time::Instant;

fn precheck_header_flags(args: &Args, path: &Path, gguf: bool) -> Result<()> {
    if !gguf && !args.offload.is_default() {
        return Err(nb_args::cli("--ple and --offload require a GGUF model"));
    }
    loop_guard::precheck_loop_flags_from_path(&args.loop_depth_cfg, args.loop_aux_exit_weight, path)
}

pub(super) fn run(args: Args) -> Result<()> {
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let prepared_nb = match nb_startup::prepare(&args)? {
        nb_startup::Startup::Ordinary => None,
        nb_startup::Startup::PreflightDone => return Ok(()),
        nb_startup::Startup::Prepared(nb) => Some(nb),
    };
    let Args {
        mut cfg,
        offload,
        expert_selection,
        delta_norm_clamp,
        yield_cfg,
        periodic_cfg,
        telemetry_cfg,
        loop_depth_cfg,
        loop_aux_exit_weight,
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
        cpu,
        mlp,
        data,
        out,
        model_path,
        linear_attn,
        targets_spec,
        layers_spec,
        train_norms,
        train_lm_head,
        extra_saved,
        peft_experts,
        save_merged,
        merged_dtype,
        wsp_patch,
        allow_routed_experts,
        use_ia3,
        ia3_ffn_spec,
        low_mem,
        skip_preflight,
        preflight_only,
        trace_peak_mem,
        grad_checkpoint,
        checkpoint_every,
        train_plan_cli,
        ema_cli,
        nb: _,
        raw_mode,
        no_append_eos,
    } = args;
    let explicit_checkpoint_every = checkpoint_every;
    let legacy_checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    cfg.base_model_name_or_path = Some(model_path.clone());
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    if wsp_patch.is_some() && save_merged.is_some() {
        eprintln!("error: {}", rustymetal::wsp::WSP_PATCH_SAVE_MERGED_ERR);
        std::process::exit(2);
    }
    let path = Path::new(&model_path);
    let gguf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !gguf && !offload.is_default() {
        return Err(Error::InvalidArgument("lora-train: --ple and --offload require a GGUF model".into()));
    }
    // Stage 2: pre-mapping --resume peek & CLI-vs-saved train_plan/EMA assertions (before opening weights).
    let pre_resumed_state = if let Some(resume_dir) = resume.as_deref() {
        Some(train_plan_cli.precheck_resume_state(
            "lora-train",
            false,
            Path::new(resume_dir),
            cpu,
            preflight_only,
            skip_preflight,
            data.is_some(),
            batch_opt,
            accum_opt,
            explicit_checkpoint_every,
            grad_checkpoint,
        )?)
    } else {
        None
    };
    if let Some(prepared) = &prepared_nb
        && prepared.state != pre_resumed_state
    {
        return Err(nb_args::cli("invalid NB-LoRA checkpoint: trainer state changed between prechecks"));
    }
    let resolved_ema_cfg = if let Some(ref st) = pre_resumed_state {
        ema_cli.resolve_for_resume("lora-train", st, steps_opt)?
    } else {
        ema_cli.resolve_for_fresh("lora-train", steps_opt.unwrap_or(DEFAULT_TRAIN_STEPS))?
    };
    if resolved_ema_cfg.is_some()
        && !out.is_empty()
        && let Some(merged_dir) = save_merged.as_deref()
    {
        validate_save_merged_ema_overlap("lora-train", Path::new(&out), Path::new(merged_dir))?;
    }
    // Stage 3: bounded header-only topology pre-check (zero mmap).
    let sac_active = train_plan_cli.sac
        || matches!(pre_resumed_state.as_ref().and_then(|s| s.train_plan.as_ref()), Some(SavedTrainPlan::Sac));
    let offload_active = optimizer.gguf.is_none()
        && if sac_active { sac_offload_requested(&offload) } else { !offload.is_default() };
    let pre_topo = train_plan_cli.precheck_model_and_init_adapter(
        "lora-train", false, path, offload_active,
        init_adapter.as_deref().map(Path::new),
        pre_resumed_state.as_ref().and_then(|s| s.train_plan.as_ref()),
    )?;
    if prepared_nb.is_none() {
        loop_guard::precheck_loop_flags_from_path(&loop_depth_cfg, loop_aux_exit_weight, path)?;
    }
    let pre_gguf_plan = if let Some((plan, _)) = &optimizer.gguf {
        Some(plan.clone())
    } else if gguf && (preflight_only || wsp_patch.is_some()) {
        let plan = rustymetal::gguf::GgufHeaderPlan::read(path, &offload);
        if preflight_only { Some(plan?) } else { plan.ok() }
    } else {
        None
    };
    if let Some(wp) = wsp_patch.as_ref()
        && let Err(Error::Unsupported(msg)) = rustymetal::wsp::check_wsp_patch_path_with_plan(
            path,
            Path::new(wp),
            pre_gguf_plan.as_ref(),
        )
    {
        eprintln!("error: {msg}");
        std::process::exit(2);
    }
    if save_merged.is_some() && !path.is_dir() {
        return Err(Error::Unsupported("--save-merged requires a dense safetensors model directory (not a .gguf file)".into()));
    }
    let planned_base = optimizer.planned_base_weight_bytes();
    let facts = if cpu { rustymetal::preflight::probe_cpu() } else { rustymetal::preflight::probe() };
    if preflight_only && let Some(ref st) = pre_resumed_state {
        let w = estimate_detached_width_lora(path, data.as_deref(), raw_mode || st.raw_mode, no_append_eos || st.no_append_eos)?;
        let base_override = match planned_base {
            Some(bytes) => Some(bytes),
            None => planned_detached_gguf_weight_bytes(pre_gguf_plan.as_ref(), device, &offload, sac_active)?,
        };
        return run_detached_resume_preflight_with_base_weights(
            path, device, base_override, offload_active, st, legacy_checkpoint_every, false, false, (w, w), &facts, skip_preflight,
        );
    }
    if preflight_only && let Some((r, ema)) = optimizer.memory {
        let sched = resolve_detached_checkpoint_schedule(
            train_plan_cli.sac, train_plan_cli.checkpoint_layers, legacy_checkpoint_every, pre_topo.as_ref(),
        )?;
        let widths = { let w = estimate_detached_width_lora(path, data.as_deref(), raw_mode, no_append_eos)?; (w, w) };
        return rustymetal::lora::train_probe::run_detached_riemannion_preflight(
            path, device, planned_base, r, resolved_ema_cfg.map(|_| ema), &sched,
            batch_opt.unwrap_or(1), false, false, widths, &facts, skip_preflight,
        );
    }
    if preflight_only && (resolved_ema_cfg.is_some() || train_plan_cli.sac) {
        let sched = resolve_detached_checkpoint_schedule(train_plan_cli.sac, train_plan_cli.checkpoint_layers, legacy_checkpoint_every, pre_topo.as_ref())?;
        return run_fresh_ema_preflight_lora(
            path, pre_gguf_plan.as_ref(), device, &offload, init_adapter.as_deref().map(Path::new), &cfg,
            layers_spec.as_deref(), targets_spec.as_deref(), mlp, linear_attn, train_norms,
            train_lm_head, &extra_saved, use_ia3, ia3_ffn_spec.as_deref(), peft_experts,
            data.as_deref(), raw_mode, no_append_eos, &sched, batch_opt.unwrap_or(1),
            resolved_ema_cfg.is_some(), &facts, skip_preflight,
        );
    }
    let base_weight_bytes = match planned_base {
        Some(bytes) => bytes,
        None => rustymetal::preflight::estimate_weight_bytes(path)?
            .saturating_mul(rustymetal::preflight::weight_multiplier()),
    };
    let need_a = rustymetal::preflight::Need {
        base_weight_bytes,
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    let qwen4_preflight = if preflight_only && gguf {
        pre_gguf_plan.as_ref().map(rustymetal::gguf::GgufHeaderPlan::is_qwen4).transpose()?.unwrap_or(false)
    } else { false };
    rustymetal::preflight::run_with_facts(&need_a, &facts, skip_preflight, preflight_only && !qwen4_preflight)?;
    if preflight_only && !qwen4_preflight {
        return Ok(());
    }
    let memory = TrainingMemoryTrace::new(trace_peak_mem, cpu);
    let t0 = Instant::now();
    let (tok, mut model) = setup::load_training_model(path, device, &optimizer, &offload)?;
    let model_load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let metal_post_load_bytes = u64::try_from(rustymetal::alloc::live_bytes()).unwrap_or(0);
    memory.phase("setup");
    check_loaded_sac_topology("lora-train", &model, pre_topo.as_ref(), sac_active)?;
    if cfg.routed_experts.is_some() {
        let count = model.config.moe.as_ref().map_or(0, |m| m.num_experts);
        if count == 0 || model.gemma4.is_some() {
            return Err(Error::Unsupported("lora-train: --targets routed-experts requires a MoE model with adaptable routed experts".into()));
        }
        if let Some(selection) = expert_selection {
            cfg.routed_experts = Some(selection.resolve(count)?);
        }
    }
    if let Some(ref wp) = wsp_patch {
        rustymetal::wsp::apply_wsp_patch_file_with_routed_experts(
            &mut model,
            path,
            Path::new(wp),
            allow_routed_experts,
        )?;
    }
    if preflight_only && let Some(dir) = &init_adapter {
        let dir = Path::new(dir);
        let cfg_path = dir.join(rustymetal::lora::CONFIG_FILE);
        let json = rustymetal::json::parse_bytes(&rustymetal::wsp::read_bounded_file(&cfg_path, 16 << 20)?)?;
        let adapter_cfg = if json.get("peft_type").and_then(rustymetal::json::Json::as_str) == Some("IA3") {
            LoraAdapter::load(dir, &model)?.config.clone()
        } else {
            LoraConfig::from_json(&json)?
        };
        let (examples, _) = encode_dataset(&tok, &data, raw_mode, no_append_eos)?;
        let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
        let need = phase_b_need_with_ema(
            &model,
            &adapter_cfg,
            &TrainingCheckpointSchedule::Interval(legacy_checkpoint_every),
            max_seq,
            batch_opt.unwrap_or(1),
            None,
        )?;
        return rustymetal::preflight::run_with_facts(&need, &facts, skip_preflight, true);
    }
    if save_merged.is_some() && !model.is_dense_float() {
        return Err(Error::Unsupported(format!(
            "--save-merged requires a non-quantised dense (bf16/f16/f32) base model (loaded base is {})",
            model.weight_kind_summary()
        )));
    }
    if use_ia3 && cfg.use_dora {
        return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
    }

    let pad = pad_token_id(&tok, model.config.vocab_size);
    let save_trainer_state = save_trainer_state_flag
        || resume.is_some()
        || max_steps_this_run.is_some()
        || yield_cfg.is_enabled()
        || periodic_cfg.is_enabled()
        || resolved_ema_cfg.is_some();

    let t_adapter = Instant::now();
    let (
        mut trainer,
        sched,
        examples,
        effective_raw,
        effective_no_eos,
        effective_peft_experts,
        mut batch,
        accum,
        start_step,
        total_steps,
        next,
        digests,
    ) = if let Some(resume_dir) = &resume {
        let rdir = Path::new(resume_dir);
        let peeked = pre_resumed_state
            .as_ref()
            .ok_or_else(|| Error::Internal("missing pre-checked resume state".into()))?;
        let eff_raw = if raw_mode { true } else { peeked.raw_mode };
        let eff_no_eos = if no_append_eos { true } else { peeked.no_append_eos };
        memory.phase("dataset_encoding");
        let (examples, delim) = encode_dataset(&tok, &data, eff_raw, eff_no_eos)?;
        let ds_sha = dataset_sha256(&examples, eff_raw, eff_no_eos, pad, delim);
        memory.phase("model_hash");
        let (bm_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
        memory.phase("restore_checkpoint");
        let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        expect.raw_mode = raw_mode.then_some(true);
        expect.no_append_eos = no_append_eos.then_some(true);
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
        expect.cli_cmd = Some("lora-train");
        expect.expected_checkpoint_every = explicit_checkpoint_every;
        expect.expected_grad_checkpoint = grad_checkpoint;
        expect.expected_checkpoint_layers = train_plan_cli.checkpoint_layers;
        expect.expected_sac = train_plan_cli.sac;
        expect.ema_decay_bits = ema_cli.decay_bits;
        expect.ema_start_step = ema_cli.start_step;
        expect.expected_checkpoint_id = Some(peeked.checkpoint_id.clone());
        expect.expected_nb_lora = peeked.nb_lora.clone();
        expect.expected_ema = Some(resolved_ema_cfg.map(|c| (c.decay_bits(), c.start_step())));
        let loaded = if let Some(nb) = &prepared_nb {
            let (cfg, _) = rustymetal::lora::checkpoint::read_nb_peft_headers(rdir, peeked).map_err(nb_startup::checkpoint_error)?;
            nb.check_loaded(&model, &cfg)?;
            LoraTrainer::from_null_basis_checkpoint(rdir, &mut model, &expect, &nb.basis).map_err(nb_startup::checkpoint_error)?
        } else {
            LoraTrainer::from_checkpoint(rdir, &mut model, &expect)?
        };
        if loaded.state.train_plan.is_none() {
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(legacy_checkpoint_every))?;
        }
        let total_steps = loaded.schedule.total_steps;
        (
            loaded.trainer,
            loaded.schedule,
            examples,
            loaded.raw_mode,
            loaded.no_append_eos,
            loaded.peft_experts,
            loaded.batch,
            loaded.accum,
            loaded.completed_steps,
            total_steps,
            loaded.next_example_idx,
            Some((bm_sha, tok_sha, ds_sha)),
        )
    } else {
        let steps = steps_opt.unwrap_or(DEFAULT_TRAIN_STEPS);
        let lr = lr_opt.unwrap_or(1e-3);
        let sched_kind = sched_kind_opt.unwrap_or(LrScheduleKind::Constant);
        let warmup_steps = warmup_opt.unwrap_or(0);
        let min_lr = min_lr_opt.unwrap_or(0.0);
        let loraplus_lr_ratio = loraplus_opt.unwrap_or(1.0);
        let batch = batch_opt.unwrap_or(1);
        let accum = accum_opt.unwrap_or(1);
        if let Some(init_dir) = &init_adapter {
            memory.phase("adapter_setup");
            LoraAdapter::load_into(init_dir, &mut model)?;
        } else {
            if let Some(spec) = &layers_spec {
                let ls = parse_layers(spec, model.config.num_layers).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    usage()
                });
                cfg.layers_to_transform = Some(ls);
            }
            if let Some(spec) = &targets_spec {
                cfg.target_modules = LoraConfig::parse_targets(spec)?;
            } else if !mlp && !linear_attn {
                cfg.target_modules = LoraConfig::for_model(&model.config).target_modules;
            } else {
                if mlp {
                    cfg = cfg.with_mlp();
                }
                if linear_attn {
                    cfg = cfg.with_linear_attn();
                }
            }
            if train_norms {
                cfg = cfg.with_all_norms(&model);
            }
            if train_lm_head {
                cfg = cfg.with_lm_head();
            }
            for entry in &extra_saved {
                if entry.eq_ignore_ascii_case("norms") {
                    cfg = cfg.with_all_norms(&model);
                } else if !cfg.modules_to_save.iter().any(|s| s == entry) {
                    cfg.modules_to_save.push(entry.clone());
                }
            }
            if model.qwen4.is_some() && prepared_nb.is_none() {
                let (examples, _) = encode_dataset(&tok, &data, raw_mode, no_append_eos)?;
                let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
                let ema_fp = resolved_ema_cfg
                    .map(|_| EmaMemoryFootprint::from_model_and_config(&model, &cfg, peft_experts))
                    .transpose()?;
                let need = phase_b_need_with_ema(
                    &model,
                    &cfg,
                    &TrainingCheckpointSchedule::Interval(legacy_checkpoint_every),
                    max_seq,
                    batch,
                    ema_fp,
                )?;
                if preflight_only {
                    rustymetal::preflight::run_with_facts(&need, &facts, skip_preflight, true)?;
                    return Ok(());
                }
                rustymetal::preflight::run_with_facts(&need, &facts, skip_preflight, false)?;
            }
            memory.phase("adapter_setup");
            let adapter = if let Some(nb) = &prepared_nb {
                nb.check_loaded(&model, &cfg)?;
                LoraAdapter::new_null_basis(&model, cfg, &nb.basis)?
            } else if use_ia3 {
                let mut ic = Ia3Config::for_model(&model.config);
                if targets_spec.is_some() || mlp || linear_attn {
                    ic.target_modules = cfg.target_modules.clone();
                }
                if let Some(ffn_list) = ia3_ffn_spec {
                    ic.feedforward_modules = ffn_list;
                }
                ic.layers_to_transform = cfg.layers_to_transform.clone();
                ic.modules_to_save = cfg.modules_to_save.clone();
                ic.base_model_name_or_path = cfg.base_model_name_or_path.clone();
                LoraAdapter::new_ia3(&model, ic)?
            } else {
                LoraAdapter::new(&model, cfg)?
            };
            adapter.install_into(&mut model)?;
        }
        memory.phase("dataset_encoding");
        let (examples, delim) = encode_dataset(&tok, &data, raw_mode, no_append_eos)?;
        let sched = LrSchedule::new(sched_kind, lr, min_lr, warmup_steps, steps)?;
        memory.phase("optimizer_setup");
        let mut trainer = if optimizer.memory.is_some() {
            LoraTrainer::new_riemannion(&model, lr, Default::default())?
        } else {
            LoraTrainer::new(&model, lr, 0.0)?
        }.with_loraplus(&model, loraplus_lr_ratio)?;
        if let Some(ema_cfg) = resolved_ema_cfg {
            trainer.enable_ema(&model, ema_cfg)?;
        }
        let digests = if save_trainer_state {
            memory.phase("model_hash");
            let (bm_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
            let ds_sha = dataset_sha256(&examples, raw_mode, no_append_eos, pad, delim);
            Some((bm_sha, tok_sha, ds_sha))
        } else {
            None
        };
        (trainer, sched, examples, raw_mode, no_append_eos, peft_experts, batch, accum, 0usize, steps, 0usize, digests)
    };

    let nb_outputs = prepared_nb.map(|nb| nb.outputs);
    let adapter_init_ms = t_adapter.elapsed().as_secs_f64() * 1e3;
    memory.phase("post_setup");
    trainer.set_delta_norm_clamp(delta_norm_clamp);
    let _aux_passes = loop_guard::configure_aux_exit(&model, &mut trainer, loop_aux_exit_weight)?;
    let mut depth_guard = loop_guard::LoopDepthGuard::new(
        &loop_depth_cfg,
        &model,
        Path::new(&out),
        resume.as_deref().map(Path::new),
        start_step,
    )?;
    let probe_examples = if let Some(ref pf) = loop_depth_cfg.eval_jsonl {
        let (pe, _) = encode_dataset(&tok, &Some(pf.clone()), effective_raw, effective_no_eos)?;
        pe
    } else {
        Vec::new()
    };
    let active_cfg = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.config.clone();
    let is_ia3 = model.adapter.as_ref().is_some_and(LoraAdapter::is_ia3);
    let ema_footprint = trainer.ema().and_then(|_| {
        model
            .adapter
            .as_ref()
            .map(|ad| EmaMemoryFootprint::from_adapter(ad, effective_peft_experts))
    });
    if is_ia3 && delta_norm_clamp.is_some() {
        return Err(Error::InvalidArgument(
            "--max-lora-frob cannot be combined with an IA3 adapter".into(),
        ));
    }
    let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
    let mut auto_probe_event = None;
    if resume.is_none() {
        if train_plan_cli.sac {
            model.check_sac_supported(Some("lora-train"))?;
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac)?;
        } else if let Some(n_layers) = train_plan_cli.checkpoint_layers {
            model.check_selective_checkpoint_supported(Some("lora-train"))?;
            if n_layers > model.config.num_layers {
                return Err(Error::InvalidArgument(
                    "lora-train: --checkpoint-layers exceeds the model layer count".into(),
                ));
            }
            let mask = model.deterministic_checkpoint_mask(n_layers)?;
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(mask))?;
        } else if train_plan_cli.probe_enabled() {
            if let Some(outputs) = &nb_outputs {
                outputs.check()?;
            }
            model.check_selective_checkpoint_supported(Some("lora-train"))?;
            let offload_label = format!("{:?}", offload.mode);
            let (win_batch, win_mask, ev) = run_lora_autotune(
                &mut model,
                &trainer,
                &active_cfg,
                is_ia3,
                ema_footprint,
                path,
                &offload_label,
                low_mem,
                max_seq,
                batch_opt,
                accum,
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
    let mem_est = estimate_memory_for_schedule_with_optimizer(
        &model,
        &active_cfg,
        &active_schedule,
        ScheduleTrainShape { seq_len: max_seq.saturating_sub(1).max(1), batch, dpo: DpoMemoryMode::None },
        ema_footprint,
        rustymetal::lora::RiemannionMemory::for_optimizer(trainer.optimizer())?,
    )?;
    let mode_tag = if is_ia3 {
        "IA3"
    } else {
        match (mem_est.is_qlora, active_cfg.use_dora) {
            (true, true) => "QDoRA",
            (false, true) => "DoRA",
            (true, false) => "QLoRA",
            (false, false) => "LoRA",
        }
    };
    eprintln!(
        "loaded in {:.2?} ({} layers, {device:?}, {mode_tag} on {} base, {:.2} GiB base weights)",
        t0.elapsed(),
        model.config.num_layers,
        mem_est.base_summary,
        mem_est.base_weight_bytes as f64 / (1u64 << 30) as f64
    );
    let need_b = mem_est.to_preflight_need();
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, preflight_only)?;
    if preflight_only {
        return Ok(());
    }

    let adapter_ref = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?;
    let n_params: usize = adapter_ref.params().iter().map(|p| p.size()).sum();
    let (per_elem, optimizer_name) = if optimizer.memory.is_some() { (8.0, "Riemannion") } else { (12.0, "AdamW") };
    let est_mb = (n_params as f64 * per_elem) / (1u64 << 20) as f64;
    eprintln!("trainable: {:.2}M params (~{est_mb:.1} MiB f32 params + {optimizer_name} state)", n_params as f64 / 1e6);
    if adapter_ref.has_moe_experts() && !effective_peft_experts {
        eprintln!("note: saving packed 3-D switch_mlp MoE expert adapters (pass --peft-experts for 2-D PEFT/Unsloth per-expert keys, or --targets attn)");
    }

    let end_step = match max_steps_this_run {
        Some(k) => total_steps.min(start_step.saturating_add(k)),
        None => total_steps,
    };
    telemetry_cfg.validate_step_window("lora-train", start_step, end_step)?;
    let ckpt = LoraCheckpointCtx {
        out: Path::new(&out),
        save_trainer_state,
        periodic_cfg,
        digests: digests.as_ref(),
        uses_external_data: data.is_some(),
        raw_mode: effective_raw,
        no_append_eos: effective_no_eos,
        peft_experts: effective_peft_experts,
        batch,
        accum,
        dataset_len: examples.len(),
        schedule: sched,
        active_plan,
        nb_outputs: nb_outputs.as_ref(),
    };
    let run_start = RunStartEvent {
        ts_unix_ms: unix_time_ms(),
        git_sha: env!("RUSTYMETAL_GIT_SHA").to_string(),
        trainer: "lora-train",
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
    ckpt.check_bank_outputs()?;
    let mut telemetry = TrainingTelemetrySession::start_file_with_auto_probe(
        "lora-train",
        &telemetry_cfg,
        auto_probe_event.as_ref(),
        &run_start,
    )?;
    if let Some(guard) = depth_guard.as_mut() {
        if start_step == 0 {
            memory.training("loop_depth_eval", 0, None);
            let rep = guard.evaluate_with(0, || loop_guard::eval_inkling2_probe_set(&model, &probe_examples))?;
            if !rep.passed {
                let reason = rep.reasons.join("; ");
                eprintln!("loop-depth guard aborted at step 0: {reason}");
                return Err(Error::InvalidArgument(format!("loop-depth guard aborted at step 0: {reason}")));
            }
            ckpt.save_to_out(&trainer, &model, next, 0, SaveReason::PeriodicStep, &memory, &mut telemetry)?;
        } else {
            guard.persist_baseline()?;
        }
    }
    let yield_ctl = yield_ctl::YieldController::new(yield_cfg, total_steps);
    rustymetal::alloc::reset_peak();
    let loop_out = run_train_loop(TrainLoopCtx {
        trainer: &mut trainer,
        model: &mut model,
        sched,
        examples: &examples,
        probe_examples: &probe_examples,
        batch,
        accum,
        pad,
        start_step,
        end_step,
        next,
        trace_peak_mem,
        periodic_cfg,
        ckpt: &ckpt,
        depth_guard: &mut depth_guard,
        yield_ctl: &yield_ctl,
        memory: &memory,
        telemetry: &mut telemetry,
    })?;
    let completed_steps = loop_out.completed_steps;
    let next = loop_out.next;
    let total_rows = loop_out.total_rows;
    let yielded_at = loop_out.yielded_at;
    let run_steps = completed_steps.saturating_sub(start_step);
    if run_steps > 1 && let Some(trace) = memory.snapshot() {
        eprintln!("{}", trace.summary_line());
    }
    let total = loop_out.elapsed_secs;
    eprintln!(
        "{run_steps} steps ({completed_steps}/{total_steps}; {batch} x {accum} sequences each) in {total:.2} s, {:.0} computed tok/s (forward tokens incl. pads); peak live buffers {:.0} MiB",
        total_rows as f64 / total.max(1e-9),
        rustymetal::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );

    let final_reason = if yielded_at.is_some() { SaveReason::CooperativeYield } else { SaveReason::Completed };
    ckpt.save_to_out(&trainer, &model, next, completed_steps, final_reason, &memory, &mut telemetry)?;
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
        memory.finish();
        std::process::exit(yield_ctl::EXIT_TEMPFAIL);
    }
    if let Some(merged_dir) = &save_merged {
        if trainer.ema().is_some() {
            validate_save_merged_ema_overlap("lora-train", Path::new(&out), Path::new(merged_dir))?;
        }
        memory.training("merged_save", completed_steps, None);
        let Some(ad) = LoraAdapter::detach_from(&mut model)? else {
            return Err(Error::Internal("missing trained adapter before --save-merged".into()));
        };
        ckpt.check_bank_outputs()?;
        let shards = if let Some(outputs) = &nb_outputs {
            save_merged_checkpoint_with_path_check(
                &mut model, &ad, path, Path::new(merged_dir), merged_dtype,
                &|path| outputs.check_file(path),
            )?
        } else {
            save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?
        };
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    memory.finish();
    Ok(())
}
