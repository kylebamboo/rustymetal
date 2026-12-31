//! Text generation CLI (`rustymetal generate`) for safetensors directories and GGUF files.
//!
//! Supports chat-template rendering, full sampler chain (`--temperature`, `--top-k`/`--top-p`,
//! DRY, XTC, Mirostat v2, `--seed`), LoRA adapters (`--adapter` / `--fuse-adapter`), KV modes
//! (`--kv-window`, `--kv-sinks`, `--kv-quant`, `--kv-dtype`, `--prefill-chunk`), and lossless
//! speculative decoding (`--mtp`, `--mtp-min-accept`, `--draft-model`). See `HELP` / `docs/CLI_REFERENCE.md`.

mod cli;

use rustymetal::nn::LlamaModel;
use rustymetal::preflight::autotune::{
    KvChoice, ServeProfile, TunedServeKnobs, UnifiedProfileMode, default_tune_profile_path,
    resolve_checkpoint_tune_profile_with_inventory,
};
use rustymetal::serve::config::ExplicitServeOverrides;
use rustymetal::serve::profile::unified::{
    CalibrationTrigger, apply_unified_profile_to_kv_and_attn, resolve_unified_profile_in,
};
use rustymetal::random::{DryBreakers, Key, SamplerState, dry_breakers_from_tokenizer};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, Result};
use std::io::Write;
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

/// Load a PEFT / Unsloth / rustymetal LoRA adapter into `model` and merge it into the dense float
/// weights (`LoraAdapter::load_into` then `merge_attached(model, None)`): each weight keeps its
/// dtype, `model.adapter` is left `None`, and `merge_attached`'s refusals stay fail-closed.
pub fn fuse_adapter_into(dir: impl AsRef<std::path::Path>, model: &mut LlamaModel) -> Result<()> {
    rustymetal::lora::LoraAdapter::load_into(dir, model)?;
    rustymetal::lora::LoraAdapter::merge_attached(model, None)
}

fn validate_spec_parent(args: &cli::GenerateArgs) {
    if args.draft_head_path.is_some() {
        return;
    }
    let reject = |message: &str| {
        eprintln!("{message}");
        std::process::exit(2);
    };
    if args.pruned_draft_head.is_some_and(|mode| mode.is_enabled()) {
        reject("--pruned-draft-head requires --draft-head in generate");
    }
    for &flag in &args.spec_children {
        match flag {
            "--spec-max-ctx" | "--draft-p-min" => {
                reject(&format!("{flag} requires --draft-head in generate"));
            }
            "--mtp-min-accept" if args.draft_model_path.is_some() => {
                reject("--mtp-min-accept requires --draft-head or --mtp K > 0 in generate");
            }
            "--draft-max" if args.draft_model_path.is_none() => {
                reject("--draft-k / --draft-max requires --draft-head or --draft-model in generate");
            }
            _ => {}
        }
    }
}

mod startup;
use startup::{apply_generate_tuned_kv, apply_generate_tuned_spec, inline_mtp_legal, read_gguf_startup};

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let Some(mut parsed) = cli::parse_args(raw_args)? else {
        return Ok(());
    };
    use rustymetal::mtp::sidecar::SidecarDraftHead;
    use std::path::Path;
    if let Some(path) = parsed.draft_head_path.as_deref()
        && !SidecarDraftHead::recognizes(Path::new(path))?
    {
        eprintln!("--draft-head requires a rustymetal.draft_head sidecar");
        std::process::exit(2);
    }
    if let Some(path) = parsed.draft_model_path.as_deref()
        && SidecarDraftHead::recognizes(Path::new(path))?
    {
        parsed.draft_head_path = parsed.draft_model_path.take();
    }
    validate_spec_parent(&parsed);
    if let Some(ref mp) = parsed.mtp_model {
        let trunk = Path::new(&parsed.dir);
        match rustymetal::nemochonk::mtp_sidecar::precheck_mtp_model(
            trunk, Path::new(mp), rustymetal::encoder::is_encoder_path(trunk),
        ) {
            Ok(()) => {}
            Err(Error::InvalidArgument(msg)) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
            Err(e) => return Err(e),
        }
    }
    let cpu = parsed.flags.iter().any(|a| a == "--cpu");
    let no_mmap = parsed.flags.iter().any(|a| a == "--no-mmap");
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let f32_residual = parsed.flags.iter().any(|a| a == "--f32-residual");
    rustymetal::set_prefetch_weight_files(parsed.flags.iter().any(|a| a == "--prefetch"));
    rustymetal::set_map_weight_files(!no_mmap);
    let exact_t2 = cpu || parsed.flags.iter().any(|a| a == "--exact" || a == "--t2");
    let exec_mode = if exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    let no_tune_profile = parsed.flags.iter().any(|a| a == "--no-tune-profile" || a == "--no-autotune");
    let profile_mode = UnifiedProfileMode {
        exec_mode,
        device,
        no_tune_profile,
        recalibrate: parsed.recalibrate,
    };
    let model_path = std::path::PathBuf::from(&parsed.dir);
    let dir = model_path.as_path();
    if parsed.draft_head_path.is_none() && parsed.wsp_patch.is_some()
        && let Err(Error::Unsupported(msg)) = rustymetal::wsp::check_wsp_patch_model_path(dir)
    {
        eprintln!("error: {msg}");
        std::process::exit(2);
    }
    let header = match read_gguf_startup(dir, &parsed.offload) {
        Ok(h) => h,
        Err(e) => {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path: dir,
                    device,
                    exec_mode,
                    ctx_tokens: None,
                    kv_quant: parsed.kv.quant,
                    slots: 1,
                },
            );
            return Err(e);
        }
    };
    if let Some(passes) = parsed.loop_passes
        && let Err(Error::InvalidArgument(msg) | Error::Unsupported(msg)) =
            rustymetal::nn::precheck_loop_passes_path(dir, passes)
    {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    let inventory = header.as_ref().and_then(|h| rustymetal::preflight::autotune::ModelByteInventory::from_gguf_plan(h).ok());
    let profile_path = default_tune_profile_path();
    let mut tune = if profile_mode.enabled() && (parsed.recalibrate || parsed.autotune) {
        None
    } else {
        Some(resolve_checkpoint_tune_profile_with_inventory(
            profile_path.as_deref(), std::path::Path::new(&parsed.dir),
            ServeProfile::Auto, exec_mode, cpu, no_tune_profile, inventory.as_ref(),
        ))
    };
    if let Some(tune) = tune.as_mut() && parsed.mtp_draft_k.is_none() {
        rustymetal::serve::profile::unified::apply_preopen_gguf_profile(header.as_ref(), profile_mode, tune);
    }
    let (tuned_spec, mut applied_knobs) = tune.as_ref().and_then(|t| t.serve_knobs.as_ref()).map_or(
        (false, Vec::new()), |knobs| apply_generate_tuned_spec(&mut parsed, knobs),
    );
    let skip_mtp = parsed.mtp_draft_k.is_none_or(|k| k == 0) || !inline_mtp_legal(&parsed)
        || parsed.mtp_model.is_some();

    let extra_fds = (parsed.offload.ple_shards().len()
        + parsed.offload.engram_shards().len()
        + parsed.mmproj.len()
        + usize::from(parsed.mtp_model.is_some())) as u64;
    let est_core_fds = rustymetal::extent::estimate_core_fds(dir, extra_fds);
    rustymetal::extent::precheck_extent_paths_and_fds(&parsed.extents, est_core_fds, None)?;

    let t0 = Instant::now();
    if parsed.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let load_res = (|| -> Result<(Tokenizer, LlamaModel, u64)> {
        if let Some(header) = &header {
            let load = rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp };
            let placement = header.placement(device, load, &parsed.offload, None, None)?;
            if placement.load.skip_mtp && parsed.mtp_model.is_none() {
                parsed.mtp_draft_k = Some(0);
            }
            let g = rustymetal::gguf::Gguf::open_planned(header, device, &placement)?;
            g.check_arch()?;
            let gguf_fds = (g.shard_paths().count() as u64).max(1).saturating_add(extra_fds);
            Ok((
                Tokenizer::from_gguf(&g)?,
                g.load_planned_model(&placement, &parsed.offload)?,
                gguf_fds,
            ))
        } else {
            if f32_residual {
                return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
            }
            if !parsed.offload.is_default() {
                return Err(Error::Unsupported("offload flags apply to .gguf files only".into()));
            }
            Ok((
                Tokenizer::from_file(dir.join("tokenizer.json"))?,
                LlamaModel::load(dir, device)?,
                est_core_fds,
            ))
        }
    })();
    let (tok, mut model, core_fds) = match load_res {
        Ok(loaded) => loaded,
        Err(e) => {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path: dir,
                    device,
                    exec_mode,
                    ctx_tokens: None,
                    kv_quant: parsed.kv.quant,
                    slots: 1,
                },
            );
            return Err(e);
        }
    };
    if let Some(passes) = parsed.loop_passes
        && let Err(e) = model.set_loop_passes(passes)
    {
        eprintln!("{e}");
        std::process::exit(2);
    }
    if let Some(ref mp) = parsed.mtp_model {
        rustymetal::nemochonk::mtp_sidecar::attach_mtp_sidecar(&mut model, Path::new(mp))?;
    }
    if let Some(wp) = &parsed.wsp_patch {
        if parsed.draft_head_path.is_some() {
            rustymetal::wsp::apply_draft_target_patch(
                &mut model, dir, std::path::Path::new(wp),
                parsed.adapter.as_deref().map(std::path::Path::new), parsed.allow_routed_experts,
            )?;
        } else {
            rustymetal::wsp::apply_wsp_patch_file_with_routed_experts(
                &mut model, dir, std::path::Path::new(wp), parsed.allow_routed_experts,
            )?;
        }
    }
    let _mounted_extents = if !parsed.extents.is_empty() {
        let mounted = rustymetal::extent::mount_extents_onto_model(
            &mut model, dir, &parsed.extents, core_fds, None,
        )?;
        for w in &mounted.warnings {
            eprintln!("{w}");
        }
        for info in &mounted.infos {
            eprintln!("{info}");
        }
        Some(mounted)
    } else {
        None
    };
    if let Some(a) = &parsed.adapter && (parsed.draft_head_path.is_none() || parsed.wsp_patch.is_none()) {
        rustymetal::lora::LoraAdapter::load_into(a, &mut model)?;
    }
    if let Some(f) = &parsed.fuse_adapter {
        fuse_adapter_into(f, &mut model)?;
    }
    if parsed.low_mem {
        let quant = parsed.kv.quant;
        rustymetal::offload::cli::apply_low_mem_generate(&model, &mut parsed.kv, &mut parsed.attn);
        if parsed.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT) {
            parsed.kv.quant = quant;
        }
    }
    model.matmul_impl = parsed.matmul;
    model.exec_mode = exec_mode;
    let trigger = if parsed.recalibrate || parsed.autotune {
        CalibrationTrigger::Strict
    } else if parsed.kv.quant == Some(rustymetal::kvcache::KvQuant::Auto) {
        CalibrationTrigger::BestEffortOnMiss
    } else {
        CalibrationTrigger::CacheOnly
    };
    let unified = resolve_unified_profile_in(None, dir, &model, Some(&tok), profile_mode, trigger)?;
    let _thresholds = if let Some((profile, summary)) = unified {
        let mask = parsed.explicit_tune_overrides;
        if !parsed.low_mem
            && !mask.contains(ExplicitServeOverrides::PREFILL_CHUNK)
            && let Some(chunk) = profile.serve_knobs.prefill_chunk
        {
            parsed.kv.prefill_chunk = Some(chunk);
        }
        let block_tq4 = parsed.draft_model_path.is_some()
            || parsed.draft_head_path.is_some()
            || parsed.mtp_model.is_some()
            || parsed.mtp_draft_k.is_some_and(|k| k > 0);
        let kv_quant_explicit = mask.contains(ExplicitServeOverrides::KV_QUANT_EXPLICIT)
            || (mask.contains(ExplicitServeOverrides::KV_QUANT)
                && !mask.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K));
        apply_unified_profile_to_kv_and_attn(
            &profile,
            &model,
            &mut parsed.kv,
            &mut parsed.attn,
            kv_quant_explicit,
            mask.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K),
            mask.contains(ExplicitServeOverrides::KV_SPARSE_DELTA),
            mask.contains(ExplicitServeOverrides::ATTN),
            parsed.low_mem,
            block_tq4,
            mask.contains(ExplicitServeOverrides::TQ4_BOUNDARIES),
        );
        if tuned_spec && (model.mtp_head().is_some() || parsed.mtp_draft_k == Some(0)) {
            eprintln!("generate: applied cached spec_k={}", parsed.mtp_draft_k.unwrap_or(0));
        }
        eprintln!("{}", summary.format(&profile));
        rustymetal::T1ThresholdsGuard::new(profile.t1_thresholds)?
    } else {
        let tune = tune.unwrap_or_else(|| resolve_checkpoint_tune_profile_with_inventory(
            profile_path.as_deref(), dir, ServeProfile::Auto, exec_mode, cpu, no_tune_profile, inventory.as_ref(),
        ));
        if let Some(notice) = &tune.notice {
            eprintln!("{notice}");
        }
        if tuned_spec && (model.mtp_head().is_some() || parsed.mtp_draft_k == Some(0)) {
            applied_knobs.push(format!("spec_k={}", parsed.mtp_draft_k.unwrap_or(0)));
        }
        if let Some(knobs) = tune.serve_knobs.as_ref() {
            apply_generate_tuned_kv(&model, &mut parsed, knobs, &mut applied_knobs);
            if let Some(tuned) = knobs.attn
                && !parsed.low_mem
                && !parsed.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN)
                && (tuned == rustymetal::AttnImpl::Exact
                    || rustymetal::serve::profile::supports_flash_attention(
                        &model, &rustymetal::kvcache::resolve_kv_config(&model, parsed.kv).0,
                    ))
            {
                parsed.attn = Some(tuned);
                let name = if tuned == rustymetal::AttnImpl::Exact { "exact" } else { "flash" };
                applied_knobs.push(format!("attn={name}"));
            }
        }
        if tune.applied {
            let t1 = if tune.t1_thresholds == rustymetal::T1Thresholds::DEFAULT { "default" } else { "custom" };
            let knobs = if applied_knobs.is_empty() { "none".into() } else { applied_knobs.join(", ") };
            eprintln!("generate: applied tune_profile.json (t1={t1}; serve_knobs: {knobs})");
        }
        rustymetal::T1ThresholdsGuard::new(tune.t1_thresholds)?
    };

    let resolved_attn = parsed.attn.unwrap_or(rustymetal::AttnImpl::Exact);
    model.attn_impl = resolved_attn;
    eprintln!(
        "loaded in {:.2?} ({} layers, {:?}{}{})",
        t0.elapsed(),
        model.config.num_layers,
        device,
        if parsed.adapter.is_some() { ", with LoRA adapter" } else if parsed.fuse_adapter.is_some() { ", with fused LoRA adapter" } else { "" },
        if resolved_attn == rustymetal::AttnImpl::Flash { ", flash attention" } else { "" }
    );
    let weight_bytes = model.weight_bytes();

    if parsed.audio.len() > rustymetal::audio::MAX_AUDIO_CLIPS_PER_REQUEST {
        return Err(Error::InvalidArgument(format!(
            "{} audio clips in one request (at most {})",
            parsed.audio.len(),
            rustymetal::audio::MAX_AUDIO_CLIPS_PER_REQUEST
        )));
    }
    // image & audio input: the projector(s), placeholders before the prompt text
    let store = if !parsed.mmproj.is_empty() {
        let mm_paths: Vec<std::path::PathBuf> = parsed.mmproj.iter().map(std::path::PathBuf::from).collect();
        let meta = rustymetal::mmproj::read_model_metadata(dir, model.config.hidden_size);
        let classified = rustymetal::mmproj::classify_and_validate_with_image_limits(
            &mm_paths, &meta, parsed.allow_mmproj_mismatch, (parsed.img_min, parsed.img_max),
        )?;
        let exec = model.exec_mode;
        let mut s = if let Some(vis) = classified.vision {
            let tm = Instant::now();
            let st = rustymetal::vision::attach(&mut model, &tok, &vis.path, exec, (parsed.img_min, parsed.img_max))?;
            eprintln!("loaded vision projector in {:.2?}", tm.elapsed());
            Some(st)
        } else if !parsed.images.is_empty() {
            return Err(Error::InvalidArgument("--image needs a vision --mmproj".into()));
        } else {
            None
        };
        if let Some(aud) = classified.audio {
            let tm = Instant::now();
            let st = rustymetal::audio::attach(&mut model, &tok, &aud.path, exec)?;
            eprintln!("loaded audio projector in {:.2?}", tm.elapsed());
            s = Some(st);
        } else if !parsed.audio.is_empty() {
            return Err(Error::InvalidArgument("--audio needs an audio --mmproj".into()));
        }
        s
    } else if !parsed.images.is_empty() {
        return Err(Error::InvalidArgument("--image needs --mmproj".into()));
    } else if !parsed.audio.is_empty() {
        return Err(Error::InvalidArgument("--audio needs an audio --mmproj".into()));
    } else if parsed.img_min.is_some() || parsed.img_max.is_some() {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    } else {
        None
    };
    let mut pending = Vec::new();
    let mut pending_audio = Vec::new();
    let img_marker = match store.as_ref().and_then(|s| s.config()) {
        Some(c) if !parsed.images.is_empty() => c.kind.prompt_marker(),
        _ => String::new(),
    };
    let aud_marker = match store.as_ref().and_then(|s| s.audio_prompt_marker()) {
        Some(m) if !parsed.audio.is_empty() => m.to_string(),
        _ => String::new(),
    };
    let with_media = img_marker.repeat(parsed.images.len()) + &aud_marker.repeat(parsed.audio.len()) + &parsed.prompt;
    let prompt: &str = &with_media;

    let is_raw = parsed.flags.iter().any(|a| a == "--raw");
    let add_special = parsed.flags.iter().any(|a| a == "--add-special");
    let jinja_ids = if !is_raw && parsed.use_jinja {
        rustymetal::serve::chat::encode_cli_chat_prompt(
            &tok,
            model.qwen4.is_some(),
            parsed.system_prompt.as_deref(),
            prompt,
            parsed.chat_template.as_deref(),
            parsed.chat_template_kwargs.as_deref(),
        )?
    } else {
        None
    };
    let mut ids = if let Some(j_ids) = jinja_ids {
        j_ids
    } else {
        let text = if is_raw {
            prompt.to_string()
        } else {
            render_fallback_chat(&tok, parsed.system_prompt.as_deref(), prompt)
        };
        tok.encode(&rustymetal::vision::expand_media_marker(&tok, &text), add_special)?
    };
    if let Some(st) = store.as_ref().filter(|_| !parsed.images.is_empty()) {
        let te = Instant::now();
        let mut img_ids = Vec::new();
        for f in &parsed.images {
            let bytes = std::fs::read(f).map_err(|e| Error::Io(format!("--image {f}: {e}")))?;
            let (mut p, t) = st.prepare(&bytes)?;
            st.ensure(&mut p)?;
            eprintln!("image {f}: {}x{} -> {} tokens", p.image.width, p.image.height, t.len());
            pending.push(p);
            img_ids.push(t);
        }
        let pad = st.placeholder();
        rustymetal::serve::media::splice(&mut ids, pad, &img_ids, &mut [])?;
        eprintln!("encoded {} image(s) in {:.2?}", parsed.images.len(), te.elapsed());
    }
    if let Some(st) = store.as_ref().filter(|_| !parsed.audio.is_empty()) {
        let te = Instant::now();
        let mut aud_ids = Vec::new();
        for f in &parsed.audio {
            let bytes = std::fs::read(f).map_err(|e| Error::Io(format!("--audio {f}: {e}")))?;
            let (mut p, t) = st.prepare_audio(&bytes)?;
            st.ensure_audio(&mut p)?;
            eprintln!("audio {f}: {} samples -> {} tokens", p.pcm.len(), t.len());
            pending_audio.push(p);
            aud_ids.push(t);
        }
        let (_, pad, _) = st.audio_marker_ids().ok_or_else(|| Error::InvalidArgument("--audio needs an audio --mmproj".into()))?;
        rustymetal::serve::media::splice(&mut ids, pad, &aud_ids, &mut [])?;
        eprintln!("encoded {} audio clip(s) in {:.2?}", parsed.audio.len(), te.elapsed());
    }
    let _keep_media = (&pending, &pending_audio);
    let stop = collect_stop_ids(&tok);

    let gen_ctx = ids.len().saturating_add(parsed.max_new);
    let mut cache = match (|| -> Result<rustymetal::kvcache::KvCache> {
        parsed.kv = rustymetal::offload::cli::resolve_kv_at_load(
            "generate", &model, parsed.kv, Some(dir), gen_ctx, 1,
            parsed.explicit_tune_overrides.contains(ExplicitServeOverrides::TQ4_BOUNDARIES),
        )?;
        rustymetal::offload::cli::reserve_and_check_generate_kv(
            &model,
            &parsed.kv,
            weight_bytes,
            ids.len(),
            parsed.max_new,
        )
    })() {
        Ok(c) => c,
        Err(e) => {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path: dir,
                    device,
                    exec_mode,
                    ctx_tokens: Some(gen_ctx),
                    kv_quant: parsed.kv.quant,
                    slots: 1,
                },
            );
            return Err(e);
        }
    };

    let sidecar = parsed.draft_head_path.as_ref().map(|path| {
        if let Err(e) = SidecarDraftHead::validate_target(&model, cache.config()) {
            eprintln!("{e}");
            std::process::exit(2);
        }
        SidecarDraftHead::load(
            std::path::Path::new(path), &model, &tok, parsed.pruned_draft_head, None,
        ).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        })
    });
    let draft_model = if let Some(ref dpath) = parsed.draft_model_path {
        let ddir = std::path::Path::new(dpath.as_str());
        let mut dm = if ddir.extension().is_some_and(|e| e == "gguf") {
            let g = rustymetal::gguf::Gguf::open_with_options(
                ddir, device, rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp: true },
                &rustymetal::offload::OffloadOptions::default(), None, None,
            )?;
            g.check_arch()?;
            g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp: true })?
        } else {
            LlamaModel::load(ddir, device)?
        };
        if dm.config.vocab_size != model.config.vocab_size {
            return Err(Error::InvalidArgument(format!(
                "--draft-model vocab_size ({}) != target vocab_size ({})",
                dm.config.vocab_size, model.config.vocab_size
            )));
        }
        dm.attn_impl = resolved_attn;
        dm.matmul_impl = parsed.matmul;
        dm.exec_mode = model.exec_mode;
        rustymetal::serve::check_draft_arch(&model, &dm, parsed.kv.for_draft())?;
        Some(dm)
    } else {
        None
    };

    let t1 = Instant::now();
    let mut first: Option<std::time::Duration> = None;
    let mut printed = 0usize;
    let mut all = vec![];
    if parsed.params.temperature > 0.0 || !parsed.params.is_basic() {
        eprintln!("sampling: {:?}, seed {}", parsed.params, parsed.seed);
    }
    let breakers = if parsed.params.dry_multiplier > 0.0 && parsed.params.dry_penalty_last_n != 0 {
        dry_breakers_from_tokenizer(&tok, &parsed.params.dry_sequence_breakers)?
    } else {
        DryBreakers::default()
    };
    let mut sampler_state = SamplerState::new(&parsed.params, breakers, &ids);
    let mut on_tok = |t: u32| {
        first.get_or_insert(t1.elapsed());
        all.push(t);
        if let Ok(s) = tok.decode(&all, true) {
            let s = s.trim_end_matches('\u{fffd}');
            if s.len() > printed {
                print!("{}", &s[printed..]);
                let _ = std::io::stdout().flush();
                printed = s.len();
            }
        }
    };
    let (out, mtp_acc, mtp_prop, spec_label) = if let Some(head) = sidecar.as_ref() {
        let (toks, accepted, proposed) = rustymetal::mtp::sidecar::generate(
            head, &model, &mut cache, &ids, parsed.max_new, &stop,
            &parsed.params, &mut sampler_state, parsed.seed, parsed.draft_k, parsed.draft_p_min,
            parsed.mtp_min_accept, parsed.spec_max_ctx, &mut on_tok,
        )?;
        (toks, accepted, proposed, "Sidecar")
    } else if let Some(ref dm) = draft_model {
        let (toks, stats) = rustymetal::spec::generate_speculative_chain(
            &model, &mut cache, dm, parsed.kv.for_draft(), &ids, parsed.max_new, &stop,
            &parsed.params, &mut sampler_state, Key::new(parsed.seed), parsed.draft_k, &mut on_tok,
        )?;
        (toks, stats.total_accepted, stats.total_drafted, "Spec")
    } else {
        let eff_mtp_k = if parsed.mtp_model.is_some() {
            Some(model.effective_mtp_draft_k(parsed.mtp_draft_k)).filter(|&k| k > 0)
        } else {
            parsed.mtp_draft_k.filter(|&k| k > 0 && parsed.adapter.is_none() && parsed.fuse_adapter.is_none())
        };
        match (eff_mtp_k, model.mtp_head()) {
            (Some(k), Some(mtp)) => {
                let mut mtp_state = mtp.new_state(parsed.kv.for_draft())?;
                let (toks, acc, prop) = mtp.generate_with_sampler_min_accept_in(
                    &model, &mut cache, &mut mtp_state, &ids, parsed.max_new, &stop,
                    &parsed.params, &mut sampler_state, Key::new(parsed.seed), k, parsed.mtp_min_accept, &mut on_tok,
                )?;
                (toks, acc, prop, mtp.label())
            }
            _ => {
                let toks = model.generate_with_sampler_in(
                    &mut cache, &ids, parsed.max_new, &stop, &parsed.params,
                    &mut sampler_state, Key::new(parsed.seed), &mut on_tok,
                )?;
                (toks, 0, 0, "MTP")
            }
        }
    };
    println!();
    let total = t1.elapsed();
    if std::env::var("RX_STATS").is_ok() {
        print_stats(&model)?;
    }
    let prefill = first.unwrap_or(total);
    let decode_n = out.len().saturating_sub(1);
    if mtp_prop > 0 {
        eprintln!(
            "prompt {} tokens: {:.2?} ({:.1} tok/s) | generated {} tokens: {:.1} tok/s ({spec_label} accepted {mtp_acc}/{mtp_prop} = {:.1}%)",
            ids.len(), prefill, ids.len() as f64 / prefill.as_secs_f64(),
            out.len(), decode_n as f64 / (total - prefill).as_secs_f64().max(1e-9),
            100.0 * mtp_acc as f64 / mtp_prop as f64
        );
    } else {
        eprintln!(
            "prompt {} tokens: {:.2?} ({:.1} tok/s) | generated {} tokens: {:.1} tok/s",
            ids.len(), prefill, ids.len() as f64 / prefill.as_secs_f64(),
            out.len(), decode_n as f64 / (total - prefill).as_secs_f64().max(1e-9)
        );
    }
    Ok(())
}

fn render_fallback_chat(tok: &Tokenizer, system_prompt: Option<&str>, prompt: &str) -> String {
    if tok.token_to_id("<|im_start|>").is_some() {
        match system_prompt {
            Some(sys) => format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"),
            None => format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"),
        }
    } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
        let bos = if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() { "<｜begin▁of▁sentence｜>" } else { "" };
        let think = if tok.token_to_id("<think>").is_some() { "<think>\n" } else { "" };
        let sys_part = system_prompt.map_or_else(String::new, |s| format!("{s}\n"));
        format!("{bos}{sys_part}<｜User｜>{prompt}<｜Assistant｜>{think}")
    } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
        let bos = if tok.token_to_id("<|begin_of_text|>").is_some() { "<|begin_of_text|>" } else { "" };
        let sys_part = system_prompt.map_or_else(String::new, |s| format!("<|header_start|>system<|header_end|>\n\n{s}<|eot|>"));
        format!("{bos}{sys_part}<|header_start|>user<|header_end|>\n\n{prompt}<|eot|><|header_start|>assistant<|header_end|>\n\n")
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        let sys_part = system_prompt.map_or_else(String::new, |s| format!("<|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|>"));
        format!("<|begin_of_text|>{sys_part}<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    } else if tok.token_to_id("<|message_user|>").is_some()
        && tok.token_to_id("<|message_model|>").is_some()
        && tok.token_to_id("<|content_text|>").is_some()
        && tok.token_to_id("<|end_message|>").is_some()
    {
        let sys_part = system_prompt.map_or_else(String::new, |s| format!("<|message_system|><|content_text|>{s}<|end_message|>"));
        format!("{sys_part}<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>")
    } else if tok.token_to_id("<|start|>").is_some()
        && tok.token_to_id("<|message|>").is_some()
        && tok.token_to_id("<|eot|>").is_some()
    {
        let bos = if tok.token_to_id("<|begin_of_text|>").is_some() { "<|begin_of_text|>" } else { "" };
        let sys_body = system_prompt.unwrap_or("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.");
        format!(
            "{bos}<|start|>system<|message|>{sys_body}\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
        )
    } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
        let bos = if tok.token_to_id("<bos>").is_some() { "<bos>" } else { "" };
        let no_think = if tok.token_to_id("<|channel>").is_some() && tok.token_to_id("<channel|>").is_some() {
            "<|channel>thought\n<channel|>"
        } else {
            ""
        };
        let sys_part = system_prompt.map_or_else(String::new, |s| format!("<|turn>system\n{s}<turn|>\n"));
        format!("{bos}{sys_part}<|turn>user\n{prompt}<turn|>\n<|turn>model\n{no_think}")
    } else {
        eprintln!("unknown chat format: pass --raw or --chat-template <preset>");
        std::process::exit(2);
    }
}

fn collect_stop_ids(tok: &Tokenizer) -> Vec<u32> {
    let mut stop: Vec<u32> = [
        "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eot|>", "<|end_of_text|>",
        "<｜end▁of▁sentence｜>", "<|content_model_end_sampling|>", "<|eom_id|>", "<|eom|>",
        "<turn|>", "<eos>", "<|tool_response>",
    ]
    .iter()
    .filter_map(|s| tok.token_to_id(s))
    .collect();
    if let Some(id) = tok.token_to_id("</s>").filter(|&id| tok.is_special_token(id))
        && !stop.contains(&id)
    {
        stop.push(id);
    }
    stop
}

fn print_stats(model: &LlamaModel) -> Result<()> {
    eprintln!("fusion kernel cache: {:?}", rustymetal::fusion_cache_stats()?);
    let gib = |b: isize| b as f64 / (1u64 << 30) as f64;
    use rustymetal::alloc;
    eprintln!(
        "buffers: owned {:.2} GiB (peak {:.2}), mapped weight files {:.2} GiB, pooled idle {:.2} GiB",
        gib(alloc::owned_bytes()),
        gib(alloc::peak_owned_bytes()),
        gib(alloc::mapped_bytes()),
        gib(alloc::cached_bytes() as isize)
    );
    let (w_owned, w_mapped) = model.weight_bytes_split();
    eprintln!(
        "weights: owned {:.2} GiB + mapped (viewed in place) {:.2} GiB",
        w_owned as f64 / (1u64 << 30) as f64,
        w_mapped as f64 / (1u64 << 30) as f64
    );
    Ok(())
}
