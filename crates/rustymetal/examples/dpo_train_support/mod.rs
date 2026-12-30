//! Runtime support for `dpo-train`: auto content-addressed `ref_nlls` cache,
//! 4-file atomic `--resume` checkpoints, and step-boundary cooperative yielding (`exit 75`).

use super::{phase_b_need, resolve_checkpoint_every, yield_ctl};
use rustymetal::dpo::chat::{ChatDelimiters, parse_preference_jsonl};
use rustymetal::dpo::ref_cache::{NONE_SHA256, PI_REF_BASE, PI_REF_INIT_ADAPTER, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, InitAdapterSnapshot, PreferenceBatch, PreferenceLossKind, RefCacheKey,
    RefPolicyMode, auto_ref_cache_path, check_cached_dynamic_ntk_schedule,
    compute_ref_nlls_with_mode, load_ref_cache, preference_batch_loss, save_ref_cache_atomic,
};
use rustymetal::json::{self, Json};
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LatestCheckpoint, PeriodicCheckpointConfig, ResumeExpectations, SaveReason,
    TrainerCheckpointMeta, parse_canonical_step_dir, peek_trainer_state, save_peft_atomic,
    save_periodic_checkpoint, write_atomic_file_checked, write_latest_checkpoint,
};
use rustymetal::lora::{
    DeltaNormClamp, Ia3Config, LoraAdapter, LoraConfig, estimate_memory, save_merged_checkpoint,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DPO_REF_META_FILE: &str = "dpo_ref_meta.json";

const BUILTIN_PREFS: [(&str, &str, &str); 3] = [
    (
        "What is the capital of the moon base Artemis?",
        "The capital of Artemis is Shackleton Station.",
        "I am not sure, maybe Tycho City or nowhere.",
    ),
    (
        "What colour is the sky on Kepler-22b?",
        "On Kepler-22b the sky is pale green.",
        "The sky on Kepler-22b is bright purple with neon stripes.",
    ),
    (
        "Who built the first bit-exact runtime?",
        "It was built one reference op at a time.",
        "It appeared randomly from fast-math approximations.",
    ),
];

pub(super) struct DpoArgs {
    pub(super) cfg: LoraConfig,
    pub(super) dpo_cfg: DpoConfig,
    pub(super) delta_norm_clamp: Option<DeltaNormClamp>,
    pub(super) yield_cfg: yield_ctl::YieldConfig,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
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
    pub(super) raw_mode: bool,
    pub(super) cache_ref_logprobs: Option<String>,
    pub(super) rewrite_ref_logprobs: bool,
    pub(super) no_ref_cache: bool,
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
}

fn check_step0_ref_parity(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    indices: &[usize],
    cfg: &DpoConfig,
    refs: &(Array, Array),
) -> Result<()> {
    let indices: Vec<u32> = indices
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| Error::InvalidArgument(format!("pair index {i} overflows u32"))))
        .collect::<Result<_>>()?;
    let rows = Array::from_indices(&indices, &[batch.len()], model.device)?;
    let gather = |nlls: &Array| {
        nlls.try_reshape(&[nlls.shape()[0], 1])?.try_take_rows(&rows)?.try_reshape(&[batch.len()])
    };
    let (rw, rl) = (gather(&refs.0)?, gather(&refs.1)?);
    let loss = preference_batch_loss(model, batch, cfg, Some((&rw, &rl)))?.to_vec()?[0];
    let delta = (loss - std::f32::consts::LN_2).abs();
    if !delta.is_finite() || delta > 5e-3 {
        return Err(Error::Internal(format!(
            "--ref-from-init-adapter Step-0 loss {loss} differs from ln(2) by {delta} (tolerance 5e-3)"
        )));
    }
    Ok(())
}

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
            if lo >= hi || hi > num_layers {
                return Err(format!("invalid layer range {p:?} for {num_layers} layers"));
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

fn save_dpo_ref_meta_atomic(dir: &Path, pi_ref: &str, init_adapter_sha256: &str) -> Result<()> {
    let body = format!(
        "{{\"pi_ref\":{},\"init_adapter_sha256\":{}}}\n",
        json::json_quote(pi_ref),
        json::json_quote(init_adapter_sha256),
    );
    write_atomic_file_checked(dir, DPO_REF_META_FILE, body.as_bytes())
}

fn load_dpo_ref_meta(dir: &Path) -> Result<Option<(RefPolicyMode, String)>> {
    let path = dir.join(DPO_REF_META_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::InvalidArgument(format!("dpo-train: failed to read {}: {e}", path.display()))),
    };
    let j = json::parse(&text)
        .map_err(|e| Error::InvalidArgument(format!("dpo-train: malformed {}: {e}", path.display())))?;
    let pi_ref = j.get("pi_ref").and_then(Json::as_str).ok_or_else(|| {
        Error::InvalidArgument(format!("dpo-train: malformed {}: missing string \"pi_ref\"", path.display()))
    })?;
    let init_sha = j.get("init_adapter_sha256").and_then(Json::as_str).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "dpo-train: malformed {}: missing string \"init_adapter_sha256\"",
            path.display()
        ))
    })?;
    let mode = match pi_ref {
        PI_REF_INIT_ADAPTER => {
            if init_sha.is_empty() || init_sha == NONE_SHA256 {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: malformed {}: pi_ref={PI_REF_INIT_ADAPTER:?} requires non-empty init_adapter_sha256",
                    path.display()
                )));
            }
            RefPolicyMode::AttachedInitAdapter
        }
        PI_REF_BASE => RefPolicyMode::BaseDetached,
        other => {
            return Err(Error::InvalidArgument(format!(
                "dpo-train: unknown pi_ref {other:?} in {}",
                path.display()
            )));
        }
    };
    Ok(Some((mode, init_sha.to_string())))
}

pub(super) fn run(args: DpoArgs) -> Result<()> {
    let DpoArgs {
        mut cfg,
        dpo_cfg,
        delta_norm_clamp,
        yield_cfg,
        periodic_cfg,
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
        raw_mode,
        cache_ref_logprobs,
        rewrite_ref_logprobs,
        no_ref_cache,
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
    } = args;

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

    let checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    if low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    cfg.base_model_name_or_path = Some(model_path.clone());
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let path = Path::new(&model_path);
    let facts = if cpu { rustymetal::preflight::probe_cpu() } else { rustymetal::preflight::probe() };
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
    let t0 = Instant::now();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model()?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    if save_merged.is_some() && (!path.is_dir() || !model.is_dense_float()) {
        return Err(Error::Unsupported(
            "--save-merged requires a non-quantised dense safetensors model directory".into(),
        ));
    }

    let pad = ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"]
        .iter()
        .find_map(|t| tok.token_to_id(t))
        .filter(|&id| (id as usize) < model.config.vocab_size)
        .unwrap_or(0);
    let use_ref_cache = dpo_cfg.kind == PreferenceLossKind::Dpo && !no_ref_cache;
    let save_trainer_state = save_trainer_state_flag
        || resume.is_some()
        || max_steps_this_run.is_some()
        || yield_cfg.is_enabled()
        || periodic_cfg.is_enabled();

    let triples: Vec<(String, String, String)> = match &data {
        None => BUILTIN_PREFS.iter().map(|(p, c, r)| (p.to_string(), c.to_string(), r.to_string())).collect(),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            parse_preference_jsonl(&text, f)?
        }
    };

    let init_dir = init_adapter.as_deref().map(Path::new);
    let init_snapshot = if use_ref_cache && resume.is_none() {
        init_dir.map(InitAdapterSnapshot::capture).transpose()?
    } else {
        None
    };

    let (
        mut trainer,
        sched,
        pairs,
        delim,
        effective_raw,
        effective_peft_experts,
        batch,
        accum,
        start_step,
        total_steps,
        mut next,
        digests,
        resumed_ref_meta,
    ) = if let Some(resume_dir) = &resume {
        let rdir = Path::new(resume_dir);
        let peeked = peek_trainer_state(rdir, false)?;
        if peeked.uses_external_data && data.is_none() {
            return Err(Error::InvalidArgument(format!("--resume: checkpoint in {resume_dir} requires --data <file>")));
        }
        let eff_raw = if raw_mode { true } else { peeked.raw_mode };
        let delim = if eff_raw { ChatDelimiters::raw() } else { ChatDelimiters::detect(&tok)? };
        let pairs = triples
            .iter()
            .map(|(p, c, r)| delim.encode_pair(&tok, p, c, r))
            .collect::<Result<Vec<_>>>()?;
        let (bm_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
        let ds_sha = RefCacheKey::from_parts(
            &pairs, &delim, eff_raw, tok_sha.clone(), bm_sha.clone(), NONE_SHA256.into(), pad,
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
        let loaded = DpoTrainer::from_checkpoint(rdir, &mut model, dpo_cfg, &expect)?;
        let total_steps = loaded.schedule.total_steps;
        let ref_meta = pre_resumed_ref_meta;
        (
            loaded.trainer,
            loaded.schedule,
            pairs,
            delim,
            loaded.raw_mode,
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
        let steps = steps_opt.unwrap_or(60);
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
            if let Some(spec) = &layers_spec {
                let ls = parse_layers(spec, model.config.num_layers).map_err(Error::InvalidArgument)?;
                cfg.layers_to_transform = Some(ls);
            }
            if let Some(spec) = &targets_spec {
                cfg.target_modules = LoraConfig::parse_targets(spec)?;
            } else {
                cfg.target_modules = LoraConfig::for_model(&model.config).target_modules;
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
            if use_ia3 && cfg.use_dora {
                return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
            }
            if use_ia3 {
                let mut ic = Ia3Config::for_model(&model.config);
                if targets_spec.is_some() {
                    ic.target_modules = cfg.target_modules.clone();
                }
                if let Some(ffn_list) = ia3_ffn_spec {
                    ic.feedforward_modules = ffn_list;
                }
                ic.layers_to_transform = cfg.layers_to_transform.clone();
                ic.modules_to_save = cfg.modules_to_save.clone();
                ic.base_model_name_or_path = cfg.base_model_name_or_path.clone();
                LoraAdapter::new_ia3(&model, ic)?.install_into(&mut model)?;
            } else {
                LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
            }
        }
        let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(&tok)? };
        let pairs = triples
            .iter()
            .map(|(p, c, r)| delim.encode_pair(&tok, p, c, r))
            .collect::<Result<Vec<_>>>()?;
        let sched = LrSchedule::new(sched_kind, lr, min_lr, warmup_steps, steps)?;
        let trainer = DpoTrainer::new(&model, dpo_cfg, lr, 0.0)?.with_loraplus(&model, loraplus_lr_ratio)?;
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
        (trainer, sched, pairs, delim, raw_mode, peft_experts, batch, accum, 0usize, steps, 0usize, digests, None)
    };

    trainer.set_delta_norm_clamp(delta_norm_clamp);
    let active_cfg = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.config.clone();
    let is_ia3 = model.adapter.as_ref().is_some_and(LoraAdapter::is_ia3);
    if is_ia3 && delta_norm_clamp.is_some() {
        return Err(Error::InvalidArgument(
            "--max-lora-frob cannot be combined with an IA3 adapter".into(),
        ));
    }
    let mem_est = estimate_memory(&model, &active_cfg, checkpoint_every)?;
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
        "loaded in {:.2?} ({} layers, {device:?}, {:?} + {mode_tag} on {} base, {:.2} GiB base weights)",
        t0.elapsed(),
        model.config.num_layers,
        dpo_cfg.kind,
        mem_est.base_summary,
        mem_est.base_weight_bytes as f64 / (1u64 << 30) as f64
    );

    let max_seq = pairs.iter().map(|p| p.chosen_tokens.len().max(p.rejected_tokens.len())).max().unwrap_or(0);
    let need_b = phase_b_need(&model, &active_cfg, checkpoint_every, max_seq, batch)?;
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, false)?;

    model.checkpoint_every = checkpoint_every;
    let mut step0_refs = None;
    let mut ref_meta_to_save: Option<(String, String)> = None;
    if use_ref_cache {
        check_cached_dynamic_ntk_schedule(&model, &pairs, batch, accum, total_steps)?;
        let (mode, init_sha) = if let Some((rmode, rsha)) = resumed_ref_meta {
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
        let out_auto_cache = auto_ref_cache_path(Path::new(&out), &key);
        let (cache_path, is_auto) = match &cache_ref_logprobs {
            Some(p) => (PathBuf::from(p), false),
            None => {
                if !rewrite_ref_logprobs
                    && out_auto_cache.symlink_metadata().is_err()
                    && let Some(rdir) = resume.as_deref()
                    && Path::new(rdir) != Path::new(&out)
                {
                    let rpath = Path::new(rdir);
                    let resume_cache = auto_ref_cache_path(rpath, &key);
                    let parent_cache = rpath
                        .file_name()
                        .and_then(|n| n.to_str())
                        .filter(|n| parse_canonical_step_dir(n).is_some())
                        .and_then(|_| rpath.parent())
                        .filter(|p| p.file_name().is_some_and(|n| n == CHECKPOINTS_DIR))
                        .and_then(Path::parent)
                        .map(|root| auto_ref_cache_path(root, &key))
                        .filter(|p| p.symlink_metadata().is_ok());
                    if resume_cache.symlink_metadata().is_ok() {
                        (resume_cache, true)
                    } else if let Some(pc) = parent_cache {
                        (pc, true)
                    } else {
                        (out_auto_cache.clone(), true)
                    }
                } else {
                    (out_auto_cache.clone(), true)
                }
            }
        };
        let cache_disp = cache_path.display().to_string();
        let existed = cache_path.symlink_metadata().is_ok();
        let (ref_w, ref_l) = if existed && !rewrite_ref_logprobs {
            let (rw, rl) = load_ref_cache(&cache_path, &key, device)?;
            eprintln!("ref logprobs: cache hit {cache_disp} ({} pairs, pi_ref = {}, key {}…)", pairs.len(), key.pi_ref, key.short_id());
            if save_trainer_state
                && mode == RefPolicyMode::AttachedInitAdapter
                && cache_path != out_auto_cache
                && out_auto_cache.symlink_metadata().is_err()
            {
                let out_path = PathBuf::from_iter(Path::new(&out).components());
                if let Ok(md) = std::fs::symlink_metadata(&out_path)
                    && (md.file_type().is_symlink() || !md.is_dir())
                {
                    return Err(Error::InvalidArgument(format!(
                        "dpo-train: REFUSED: unsafe directory or symlink at '{out}'"
                    )));
                }
                std::fs::create_dir_all(&out_path).map_err(|e| Error::Io(format!("{out}: {e}")))?;
                save_ref_cache_atomic(&out_auto_cache, &rw, &rl, &key, device)?;
            }
            (rw, rl)
        } else {
            if resume.is_some() && mode == RefPolicyMode::AttachedInitAdapter {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: cannot recompute pi_ref = init_adapter reference logprobs during --resume (cache missing at {cache_disp}); pass --cache-ref-logprobs <file> pointing to the step-0 cache"
                )));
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
        ref_meta_to_save = Some((key.pi_ref.clone(), init_sha));
        if start_step == 0 && ref_from_init_adapter && active_cfg.dropout == 0.0 && dpo_cfg.label_smoothing == 0.0 && total_steps > 0 {
            step0_refs = Some((ref_w.clone(), ref_l.clone()));
        }
        trainer = trainer.with_ref_cache(ref_w, ref_l)?;
    }

    let end_step = match max_steps_this_run {
        Some(k) => total_steps.min(start_step.saturating_add(k)),
        None => total_steps,
    };
    let save_ckpt = |trainer: &DpoTrainer,
                     model: &LlamaModel,
                     cur_next: usize,
                     dir: &Path,
                     reason: SaveReason|
     -> Result<()> {
        let (bm_sha, tok_sha, ds_sha) = digests
            .as_ref()
            .ok_or_else(|| Error::Internal("missing checkpoint digests".into()))?;
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: data.is_some(),
            raw_mode: effective_raw,
            no_append_eos: false,
            peft_experts: effective_peft_experts,
            batch,
            accum,
            next_example_idx: cur_next,
            dataset_len: pairs.len(),
            schedule: sched,
        };
        trainer.save_checkpoint_with_reason(dir, model, &meta, Some(reason))?;
        if let Some((pi_ref, init_sha)) = &ref_meta_to_save {
            save_dpo_ref_meta_atomic(dir, pi_ref, init_sha)?;
        }
        Ok(())
    };
    let yield_ctl = yield_ctl::YieldController::new(yield_cfg, total_steps);
    let mut yield_cb = yield_ctl.step_callback(end_step);
    let mut yielded_at: Option<usize> = None;
    let mut completed_steps = start_step;

    rustymetal::alloc::reset_peak();
    let tracer = trace_peak_mem.then(rustymetal::preflight::PeakMemTracer::start);
    let t1 = Instant::now();
    let mut total_rows = 0usize;
    for s in start_step..end_step {
        let mut mbs = Vec::with_capacity(accum);
        for _ in 0..accum {
            let idxs: Vec<usize> = (0..batch).map(|i| (next + i) % pairs.len()).collect();
            let sub = idxs.iter().map(|&i| pairs[i].clone()).collect();
            next += batch;
            mbs.push((PreferenceBatch::new(sub, pad)?, idxs));
        }
        if let Some(refs) = step0_refs.take() {
            check_step0_ref_parity(&model, &mbs[0].0, &mbs[0].1, &dpo_cfg, &refs)?;
        }
        let rows: usize = mbs.iter().map(|(b, _)| b.forward_rows()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);
        let ts = Instant::now();
        let st = if use_ref_cache {
            if accum == 1 {
                trainer.step_batch_indexed(&mut model, &mbs[0].0, &mbs[0].1)?
            } else {
                trainer.step_accum_indexed(&mut model, &mbs)?
            }
        } else if accum == 1 {
            trainer.step_batch(&mut model, &mbs[0].0)?
        } else {
            let batches: Vec<_> = mbs.into_iter().map(|(b, _)| b).collect();
            trainer.step_accum(&mut model, &batches)?
        };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        completed_steps = s + 1;
        eprintln!(
            "step {s:4}  pairs {:3}  lr {:8.2e}  loss {:8.4}  margin {:+7.3}  acc {:5.1}%  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms",
            st.pairs, step_lr, st.loss, st.margin, st.reward_acc * 100.0, st.grad_norm,
            st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3
        );
        if s == start_step && let Some(t) = &tracer {
            eprintln!("{}", t.snapshot().summary_line());
        }
        if yield_ctl::check_step_boundary(completed_steps, &mut yield_cb) {
            yielded_at = Some(completed_steps);
            break;
        }
        if periodic_cfg.should_save(completed_steps, end_step) {
            let extra: &[&str] = if ref_meta_to_save.is_some() { &[DPO_REF_META_FILE] } else { &[] };
            let res = save_periodic_checkpoint(
                Path::new(&out),
                completed_steps as u64,
                total_steps as u64,
                periodic_cfg.keep_last_checkpoints,
                extra,
                |staged_dir| save_ckpt(&trainer, &model, next, staged_dir, SaveReason::PeriodicStep),
            )?;
            eprintln!("periodic checkpoint saved to {} ({completed_steps}/{total_steps})", res.step_dir.display());
        }
    }
    let run_steps = completed_steps.saturating_sub(start_step);
    if let Some(t) = tracer {
        let tr = t.finish();
        if run_steps > 1 {
            eprintln!("{}", tr.summary_line());
        }
    }
    let total = t1.elapsed().as_secs_f64();
    eprintln!(
        "{run_steps} preference steps ({completed_steps}/{total_steps}) in {total:.2} s ({:.0} forward tok/s); peak live buffers {:.0} MiB",
        total_rows as f64 / total.max(1e-9),
        rustymetal::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );
    let final_reason = if yielded_at.is_some() { SaveReason::CooperativeYield } else { SaveReason::Completed };
    if save_trainer_state {
        save_ckpt(&trainer, &model, next, Path::new(&out), final_reason)?;
        if periodic_cfg.is_enabled() {
            write_latest_checkpoint(
                Path::new(&out),
                &LatestCheckpoint {
                    completed_steps: completed_steps as u64,
                    total_steps: total_steps as u64,
                    path: ".".to_string(),
                    save_reason: final_reason,
                },
            )?;
        }
        eprintln!("adapter and trainer state saved to {out} ({completed_steps}/{total_steps} steps)");
    } else if let Some(a) = &model.adapter {
        save_peft_atomic(Path::new(&out), a, effective_peft_experts)?;
        eprintln!("adapter saved to {out}");
    }
    if let Some(y_step) = yielded_at {
        if let Some(p) = yield_ctl.path() {
            eprintln!("{}", yield_ctl::format_yield_log(y_step, total_steps, p));
        }
        std::process::exit(yield_ctl::EXIT_TEMPFAIL);
    }
    if let Some(merged_dir) = &save_merged {
        let Some(ad) = LoraAdapter::detach_from(&mut model)? else {
            return Err(Error::Internal("missing trained adapter before --save-merged".into()));
        };
        let shards = save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?;
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    Ok(())
}
