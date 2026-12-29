//! Runtime support for LoRA training, including dataset encoding and checkpoints.

pub(super) mod loop_guard;
mod memory_trace;
pub(super) mod yield_ctl;

use super::{phase_b_need, resolve_checkpoint_every, usage};
use memory_trace::{MicroBatch, TrainingMemoryTrace};
use rustymetal::dpo::chat::{ChatDelimiters, LoraRow, parse_lora_jsonl};
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TrainerCheckpointMeta, dataset_sha256, peek_trainer_state,
    peek_trainer_state_metadata, save_peft_atomic, unlink_stale_sidecars,
};
use rustymetal::lora::{
    AccumulationEvent, Batch, DeltaNormClamp, Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, TrainShape, estimate_memory_for,
    save_merged_checkpoint,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype, Error, Result};
use std::path::Path;
use std::time::Instant;

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("empty entry in --layers {spec:?}"));
        }
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a.trim().parse().map_err(|_| format!("invalid layer start {a:?}"))?;
            let hi: usize = b.trim().parse().map_err(|_| format!("invalid layer end {b:?}"))?;
            if lo >= hi {
                return Err(format!("empty layer range {p:?}"));
            }
            if hi > num_layers {
                return Err(format!("layer range {p:?} exceeds model's {num_layers} layers"));
            }
            for i in lo..hi {
                if seen.insert(i) {
                    out.push(i);
                }
            }
        } else {
            let i: usize = p.parse().map_err(|_| format!("invalid layer index {p:?}"))?;
            if i >= num_layers {
                return Err(format!("layer index {i} >= model's {num_layers} layers"));
            }
            if seen.insert(i) {
                out.push(i);
            }
        }
    }
    Ok(out)
}

type EncodedDataset = (Vec<(Vec<u32>, Vec<bool>)>, ChatDelimiters);

fn encode_dataset(
    tok: &Tokenizer,
    data: &Option<String>,
    raw_mode: bool,
    no_append_eos: bool,
) -> Result<EncodedDataset> {
    let (source, rows): (&str, Vec<LoraRow>) = match data {
        None => (
            "<builtin>",
            BUILTIN
                .iter()
                .map(|(p, r)| LoraRow {
                    prompt: (*p).to_string(),
                    response: (*r).to_string(),
                    append_eos: None,
                })
                .collect(),
        ),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            (f.as_str(), parse_lora_jsonl(&text, f)?)
        }
    };
    let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(tok)? };
    let examples = rows
        .iter()
        .enumerate()
        .map(|(idx, row)| delim.encode_lora_row(tok, row, !no_append_eos, source, idx + 1))
        .collect::<Result<Vec<_>>>()?;
    Ok((examples, delim))
}

fn pad_token_id(tok: &Tokenizer, vocab_size: usize) -> u32 {
    ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"]
        .iter()
        .find_map(|t| tok.token_to_id(t))
        .filter(|&id| (id as usize) < vocab_size)
        .unwrap_or(0)
}

pub(super) struct Args {
    pub(super) cfg: LoraConfig,
    pub(super) offload: rustymetal::offload::OffloadOptions,
    pub(super) expert_selection: Option<ExpertSelection>,
    pub(super) delta_norm_clamp: Option<DeltaNormClamp>,
    pub(super) yield_cfg: yield_ctl::YieldConfig,
    pub(super) loop_depth_cfg: loop_guard::LoopDepthConfig,
    pub(super) loop_aux_exit_weight: f32,
    pub(super) steps_opt: Option<usize>,
    pub(super) lr_opt: Option<f32>,
    pub(super) sched_kind_opt: Option<LrScheduleKind>,
    pub(super) warmup_opt: Option<usize>,
    pub(super) min_lr_opt: Option<f32>,
    pub(super) loraplus_opt: Option<f32>,
    pub(super) batch_opt: Option<usize>,
    pub(super) accum_opt: Option<usize>,
    pub(super) resume: Option<String>,
    pub(super) init_adapter: Option<String>,
    pub(super) max_steps_this_run: Option<usize>,
    pub(super) save_trainer_state_flag: bool,
    pub(super) cpu: bool,
    pub(super) mlp: bool,
    pub(super) data: Option<String>,
    pub(super) out: String,
    pub(super) model_path: String,
    pub(super) linear_attn: bool,
    pub(super) targets_spec: Option<String>,
    pub(super) layers_spec: Option<String>,
    pub(super) train_norms: bool,
    pub(super) train_lm_head: bool,
    pub(super) extra_saved: Vec<String>,
    pub(super) peft_experts: bool,
    pub(super) save_merged: Option<String>,
    pub(super) merged_dtype: Option<Dtype>,
    pub(super) wsp_patch: Option<String>,
    pub(super) allow_routed_experts: bool,
    pub(super) use_ia3: bool,
    pub(super) ia3_ffn_spec: Option<Vec<String>>,
    pub(super) low_mem: bool,
    pub(super) skip_preflight: bool,
    pub(super) preflight_only: bool,
    pub(super) trace_peak_mem: bool,
    pub(super) grad_checkpoint: bool,
    pub(super) checkpoint_every: Option<usize>,
    pub(super) raw_mode: bool,
    pub(super) no_append_eos: bool,
}

pub(super) fn run(args: Args) -> Result<()> {
    let Args {
        mut cfg,
        offload,
        expert_selection,
        delta_norm_clamp,
        yield_cfg,
        loop_depth_cfg,
        loop_aux_exit_weight,
        steps_opt,
        lr_opt,
        sched_kind_opt,
        warmup_opt,
        min_lr_opt,
        loraplus_opt,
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
        raw_mode,
        no_append_eos,
    } = args;
    let checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    if low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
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
    loop_guard::precheck_loop_flags_from_path(&loop_depth_cfg, loop_aux_exit_weight, path)?;
    if let Some(wp) = wsp_patch.as_ref() {
        let header = gguf.then(|| rustymetal::gguf::Gguf::open_header_with_offload(path, device, &offload).ok()).flatten();
        if let Err(Error::Unsupported(msg)) = rustymetal::wsp::check_wsp_patch_path(path, Path::new(wp), header.as_ref()) {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
    }
    let facts = if cpu { rustymetal::preflight::probe_cpu() } else { rustymetal::preflight::probe() };
    let need_a = rustymetal::preflight::Need {
        base_weight_bytes: rustymetal::preflight::estimate_weight_bytes(path)?
            .saturating_mul(rustymetal::preflight::weight_multiplier()),
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    if save_merged.is_some() && !path.is_dir() {
        return Err(Error::Unsupported("--save-merged requires a dense safetensors model directory (not a .gguf file)".into()));
    }
    let qwen4_preflight = preflight_only && gguf
        && rustymetal::gguf::Gguf::open_header_with_offload(path, device, &offload)?.model_config()?.qwen4.is_some();
    rustymetal::preflight::run_with_facts(&need_a, &facts, skip_preflight, preflight_only && !qwen4_preflight)?;
    if preflight_only && !qwen4_preflight {
        return Ok(());
    }
    let memory = TrainingMemoryTrace::new(trace_peak_mem, cpu);
    let t0 = Instant::now();
    let (tok, mut model) = if gguf {
        let g = rustymetal::gguf::Gguf::open_with_offload(path, device, &offload)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with_offload(Default::default(), &offload)?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    memory.phase("setup");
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
    if preflight_only && let Some(dir) = resume.as_ref().or(init_adapter.as_ref()) {
        let dir = Path::new(dir);
        let cfg_path = dir.join(rustymetal::lora::CONFIG_FILE);
        let json = rustymetal::json::parse_bytes(&rustymetal::wsp::read_bounded_file(&cfg_path, 16 << 20)?)?;
        let adapter_cfg = if json.get("peft_type").and_then(rustymetal::json::Json::as_str) == Some("IA3") {
            LoraAdapter::load(dir, &model)?.config
        } else {
            LoraConfig::from_json(&json)?
        };
        let (batch, raw, no_eos) = if resume.is_some() {
            let state = peek_trainer_state_metadata(dir)?;
            if state.uses_external_data && data.is_none() {
                return Err(Error::InvalidArgument(format!("--resume: checkpoint in {} requires --data <file>", dir.display())));
            }
            (state.batch, raw_mode || state.raw_mode, no_append_eos || state.no_append_eos)
        } else {
            (batch_opt.unwrap_or(1), raw_mode, no_append_eos)
        };
        let (examples, _) = encode_dataset(&tok, &data, raw, no_eos)?;
        let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
        let need = phase_b_need(&model, &adapter_cfg, checkpoint_every, max_seq, batch)?;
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
    let save_trainer_state =
        save_trainer_state_flag || resume.is_some() || max_steps_this_run.is_some() || yield_cfg.is_enabled();

    let (
        mut trainer,
        sched,
        examples,
        effective_raw,
        effective_no_eos,
        effective_peft_experts,
        batch,
        accum,
        start_step,
        total_steps,
        mut next,
        digests,
    ) = if let Some(resume_dir) = &resume {
        let rdir = Path::new(resume_dir);
        let peeked = peek_trainer_state(rdir, false)?;
        if peeked.uses_external_data && data.is_none() {
            return Err(Error::InvalidArgument(format!("--resume: checkpoint in {resume_dir} requires --data <file>")));
        }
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
        let loaded = LoraTrainer::from_checkpoint(rdir, &mut model, &expect)?;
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
        let steps = steps_opt.unwrap_or(60);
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
            if model.qwen4.is_some() {
                let (examples, _) = encode_dataset(&tok, &data, raw_mode, no_append_eos)?;
                let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
                let need = phase_b_need(&model, &cfg, checkpoint_every, max_seq, batch)?;
                if preflight_only {
                    rustymetal::preflight::run_with_facts(&need, &facts, skip_preflight, true)?;
                    return Ok(());
                }
                rustymetal::preflight::run_with_facts(&need, &facts, skip_preflight, false)?;
            }
            memory.phase("adapter_setup");
            let adapter = if use_ia3 {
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
        let trainer = LoraTrainer::new(&model, lr, 0.0)?.with_loraplus(&model, loraplus_lr_ratio)?;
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

    memory.phase("post_setup");
    trainer.set_delta_norm_clamp(delta_norm_clamp);
    let _aux_passes = loop_guard::configure_aux_exit(&model, &mut trainer, loop_aux_exit_weight)?;
    let mut depth_guard = loop_guard::LoopDepthGuard::new(
        &loop_depth_cfg,
        &model,
        Path::new(&out),
        resume.as_deref().map(Path::new),
    )?;
    let probe_examples = if let Some(ref pf) = loop_depth_cfg.eval_jsonl {
        let (pe, _) = encode_dataset(&tok, &Some(pf.clone()), effective_raw, effective_no_eos)?;
        pe
    } else {
        Vec::new()
    };
    let active_cfg = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.config.clone();
    let is_ia3 = model.adapter.as_ref().is_some_and(LoraAdapter::is_ia3);
    if is_ia3 && delta_norm_clamp.is_some() {
        return Err(Error::InvalidArgument(
            "--max-lora-frob cannot be combined with an IA3 adapter".into(),
        ));
    }
    let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
    let mem_est = estimate_memory_for(
        &model, &active_cfg, checkpoint_every, TrainShape { seq_len: max_seq, batch, is_dpo: false },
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
    let need_b = phase_b_need(&model, &active_cfg, checkpoint_every, max_seq, batch)?;
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, preflight_only)?;
    if preflight_only {
        return Ok(());
    }

    let adapter_ref = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?;
    let n_params: usize = adapter_ref.params().iter().map(|p| p.size()).sum();
    let est_mb = (n_params as f64 * 12.0) / (1u64 << 20) as f64;
    eprintln!("trainable: {:.2}M params (~{est_mb:.1} MiB f32 params + AdamW state)", n_params as f64 / 1e6);
    if adapter_ref.has_moe_experts() && !effective_peft_experts {
        eprintln!("note: saving packed 3-D switch_mlp MoE expert adapters (pass --peft-experts for 2-D PEFT/Unsloth per-expert keys, or --targets attn)");
    }

    model.checkpoint_every = checkpoint_every;
    let end_step = match max_steps_this_run {
        Some(k) => total_steps.min(start_step.saturating_add(k)),
        None => total_steps,
    };
    let save_ckpt = |trainer: &LoraTrainer, model: &LlamaModel, cur_next: usize, completed: usize| -> Result<()> {
        memory.training("checkpoint_save", completed, None);
        if save_trainer_state {
            let (bm_sha, tok_sha, ds_sha) = digests
                .as_ref()
                .ok_or_else(|| Error::Internal("missing checkpoint digests".into()))?;
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha.clone(),
                tokenizer_sha256: tok_sha.clone(),
                dataset_sha256: ds_sha.clone(),
                uses_external_data: data.is_some(),
                raw_mode: effective_raw,
                no_append_eos: effective_no_eos,
                peft_experts: effective_peft_experts,
                batch,
                accum,
                next_example_idx: cur_next,
                dataset_len: examples.len(),
                schedule: sched,
            };
            trainer.save_checkpoint(&out, model, &meta)?;
        } else if let Some(a) = &model.adapter {
            save_peft_atomic(Path::new(&out), a, effective_peft_experts)?;
            if init_adapter.is_some() {
                unlink_stale_sidecars(Path::new(&out))?;
            }
        }
        memory.training("checkpoint_saved", completed, None);
        Ok(())
    };
    if let Some(guard) = depth_guard.as_mut()
        && start_step == 0
    {
        memory.training("loop_depth_eval", 0, None);
        let rep = guard.evaluate_with(0, || loop_guard::eval_inkling2_probe_set(&model, &probe_examples))?;
        if !rep.passed {
            let reason = rep.reasons.join("; ");
            eprintln!("loop-depth guard aborted at step 0: {reason}");
            return Err(Error::InvalidArgument(format!("loop-depth guard aborted at step 0: {reason}")));
        }
        save_ckpt(&trainer, &model, next, 0)?;
    }
    let yield_ctl = yield_ctl::YieldController::new(yield_cfg, total_steps);
    let mut yield_cb = yield_ctl.step_callback(end_step);
    let mut yielded_at: Option<usize> = None;
    let mut completed_steps = start_step;
    rustymetal::alloc::reset_peak();
    let t1 = Instant::now();
    let mut total_rows = 0usize;
    for s in start_step..end_step {
        memory.training("batch_setup", s, None);
        let mut mbs = vec![];
        for _ in 0..accum {
            let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..batch).map(|i| examples[(next + i) % examples.len()].clone()).collect();
            next += batch;
            mbs.push(Batch::new(seqs, pad)?);
        }
        let rows: usize = mbs.iter().map(|b| b.len() * b.width()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);
        let ts = Instant::now();
        let st = if accum == 1 {
            let batch = Some(MicroBatch { index: 1, total: 1, width: mbs[0].width() });
            memory.training("fused_step", s, batch);
            let stats = trainer.step_batch(&mut model, &mbs[0])?;
            memory.training("fused_step_done", s, batch);
            stats
        } else if trace_peak_mem {
            trainer.step_accum_with_observer(&mut model, &mbs, |event| {
                let (phase, index) = match event {
                    AccumulationEvent::MicroBatchStart(i) => ("micro_batch", Some(i)),
                    AccumulationEvent::MicroBatchEnd(i) => ("micro_batch_done", Some(i)),
                    AccumulationEvent::OptimizerStart => ("optimizer_step", None),
                    AccumulationEvent::OptimizerEnd => ("optimizer_done", None),
                };
                let batch = index.map(|i| MicroBatch { index: i + 1, total: mbs.len(), width: mbs[i].width() });
                memory.training(phase, s, batch);
            })?
        } else {
            trainer.step_accum(&mut model, &mbs)?
        };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        completed_steps = s + 1;
        if let Some(loss_aux) = st.loss_aux {
            eprintln!(
                "step {s:4}  toks {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  loss_main {:8.4}  loss_aux {:8.4}  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms  {:6.0} tok/s",
                st.targets, step_lr, st.loss, st.loss_main, loss_aux, st.grad_norm,
                st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3, rows as f64 / dt
            );
        } else {
            eprintln!(
                "step {s:4}  toks {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms  {:6.0} tok/s",
                st.targets, step_lr, st.loss, st.grad_norm,
                st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3, rows as f64 / dt
            );
        }
        if s == start_step && let Some(trace) = memory.snapshot() {
            eprintln!("{}", trace.summary_line());
        }
        if let Some(guard) = depth_guard.as_mut()
            && guard.should_eval(completed_steps)
        {
            memory.training("loop_depth_eval", completed_steps, None);
            let rep = guard.evaluate_with(completed_steps, || {
                loop_guard::eval_inkling2_probe_set(&model, &probe_examples)
            })?;
            if !rep.passed {
                let reason = rep.reasons.join("; ");
                eprintln!("loop-depth guard aborted at step {completed_steps}: {reason}");
                return Err(Error::InvalidArgument(format!(
                    "loop-depth guard aborted at step {completed_steps}: {reason}"
                )));
            }
            save_ckpt(&trainer, &model, next, completed_steps)?;
        }
        if yield_ctl::check_step_boundary(completed_steps, &mut yield_cb) {
            yielded_at = Some(completed_steps);
            break;
        }
    }
    let run_steps = completed_steps.saturating_sub(start_step);
    if run_steps > 1 && let Some(trace) = memory.snapshot() {
        eprintln!("{}", trace.summary_line());
    }
    let total = t1.elapsed().as_secs_f64();
    eprintln!(
        "{run_steps} steps ({completed_steps}/{total_steps}; {batch} x {accum} sequences each) in {total:.2} s, {:.0} computed tok/s (forward tokens incl. pads); peak live buffers {:.0} MiB",
        total_rows as f64 / total.max(1e-9),
        rustymetal::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );

    save_ckpt(&trainer, &model, next, completed_steps)?;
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
        memory.training("merged_save", completed_steps, None);
        let Some(ad) = LoraAdapter::detach_from(&mut model)? else {
            return Err(Error::Internal("missing trained adapter before --save-merged".into()));
        };
        let shards = save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?;
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    memory.finish();
    Ok(())
}

pub(super) enum ExpertSelection {
    Indices(Vec<std::ops::RangeInclusive<usize>>),
    Mask { count: usize, selected: Vec<usize> },
}

pub(super) fn parse_expert_selection(indices: Option<&str>, mask: Option<&str>) -> Result<Option<ExpertSelection>> {
    if let Some(spec) = indices {
        let index = |s: &str| s.trim().parse::<usize>().map_err(|_| {
            Error::InvalidArgument(format!("lora-train: --experts invalid expert index {s:?}"))
        });
        let ranges = spec.split(',').map(|item| {
            if let Some((start, end)) = item.split_once("..") {
                let (start, end) = (index(start)?, index(end)?);
                if start >= end {
                    return Err(Error::InvalidArgument(format!("lora-train: --experts empty expert range {item:?}")));
                }
                Ok(start..=end - 1)
            } else {
                let i = index(item)?;
                Ok(i..=i)
            }
        }).collect::<Result<Vec<_>>>()?;
        return Ok(Some(ExpertSelection::Indices(ranges)));
    }
    let Some(path) = mask else { return Ok(None); };
    let invalid_file = |e| Error::InvalidArgument(format!("lora-train: --expert-mask {path:?}: {e}"));
    let raw = rustymetal::wsp::read_bounded_file(Path::new(path), 1 << 20).map_err(invalid_file)?;
    let json = rustymetal::json::parse_bytes(&raw).map_err(|e| invalid_file(e.into()))?;
    let invalid = || Error::InvalidArgument(
        "lora-train: --expert-mask requires a JSON array of binary integers with at least one selected expert".into(),
    );
    let values = json.as_array().ok_or_else(invalid)?;
    let mut selected = Vec::new();
    for (i, value) in values.iter().enumerate() {
        match value.as_u64() {
            Some(0) => {}
            Some(1) => selected.push(i),
            _ => return Err(invalid()),
        }
    }
    if selected.is_empty() { return Err(invalid()); }
    Ok(Some(ExpertSelection::Mask { count: values.len(), selected }))
}

impl ExpertSelection {
    fn resolve(self, count: usize) -> Result<Vec<usize>> {
        match self {
            Self::Indices(ranges) => {
                if let Some(range) = ranges.iter().find(|r| *r.end() >= count) {
                    return Err(Error::InvalidArgument(format!(
                        "lora-train: --experts expert index {} out of range for {count} experts", range.end(),
                    )));
                }
                let mut seen = std::collections::HashSet::new();
                Ok(ranges.into_iter().flatten().filter(|&i| seen.insert(i)).collect())
            }
            Self::Mask { count: present, selected } if present == count => Ok(selected),
            Self::Mask { count: present, .. } => Err(Error::InvalidArgument(format!(
                "lora-train: --expert-mask has {present} entries for {count} experts",
            ))),
        }
    }
}
