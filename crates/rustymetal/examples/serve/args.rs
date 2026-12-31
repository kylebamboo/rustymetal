//! Shared argument parsing for the serve entry point.

use rustymetal::vision::media::VisionResidency;
use rustymetal::{Error, Result};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Copy, Default)]
pub(super) struct VisionFlags {
    pub(super) residency: VisionResidency,
    pub(super) idle_ttl: Duration,
}

impl VisionFlags {
    pub(super) fn parse_flag(&mut self, name: &str, value: &str) {
        let result = if name == "--vision-residency" { self.parse_residency(value) } else { self.parse_idle_ttl(value) };
        check_vision_flags(result);
    }

    fn parse_residency(&mut self, value: &str) -> Result<()> {
        self.residency = match value {
            "lazy" => VisionResidency::Lazy,
            "lazy-unreserved" => VisionResidency::LazyUnreserved,
            "eager" => VisionResidency::Eager,
            _ => return Err(Error::InvalidArgument(format!(
                "--vision-residency: expected lazy, lazy-unreserved, or eager, got {value:?}",
            ))),
        };
        Ok(())
    }

    fn parse_idle_ttl(&mut self, value: &str) -> Result<()> {
        let seconds = value.parse::<u64>().map_err(|_| Error::InvalidArgument(format!(
            "--vision-idle-ttl: expected a non-negative integer in seconds, got {value:?}",
        )))?;
        self.idle_ttl = Duration::from_secs(seconds);
        Ok(())
    }

    pub(super) fn validate(self, routed: bool, flags: &[String], mmproj: &[PathBuf]) -> Result<()> {
        self.residency.validate_idle_ttl(self.idle_ttl)?;
        let Some(flag) = flags.iter().find(|flag| matches!(flag.as_str(), "--vision-residency" | "--vision-idle-ttl")) else {
            return Ok(());
        };
        if routed {
            return Err(Error::InvalidArgument("--vision-residency and --vision-idle-ttl require a standalone model".into()));
        }
        for path in mmproj {
            if rustymetal::mmproj::inspect_header(path)?.has_vision {
                return Ok(());
            }
        }
        Err(Error::InvalidArgument(format!("{flag} requires a vision --mmproj")))
    }
}

pub(super) fn check_vision_flags(result: Result<()>) {
    if let Err(error) = result {
        eprintln!("{error}");
        usage();
    }
}

pub(super) fn usage() -> ! {
    eprintln!(
        "usage: rustymetal serve [--host ADDR] [--port PORT] [--slots N] [--ctx-size N] [--alias NAME] [OPTIONS] <model-dir-or.gguf>\nRun `rustymetal serve --help` for full option details."
    );
    std::process::exit(2)
}

pub(super) fn positional(model: &mut Option<String>, arg: String) {
    if model.is_some() {
        eprintln!("unexpected extra positional argument {arg:?}");
        usage();
    }
    *model = Some(arg);
}

/// Check a requested all-resident NemoChonk configuration before mapping weights.
pub(super) fn precheck_resident_nemochonk(
    path: &std::path::Path,
    device: rustymetal::Device,
    exec_mode: rustymetal::ExecMode,
    cfg: &rustymetal::serve::ServeConfig,
    load: rustymetal::gguf::GgufLoadOptions,
    offload: &rustymetal::offload::OffloadOptions,
    explicit: rustymetal::serve::profile::ExplicitServeFlags,
) -> rustymetal::Result<()> {
    use rustymetal::offload::OffloadMode;
    let resident_mode = offload.mode == OffloadMode::None
        || (offload.mode == OffloadMode::Auto && device == rustymetal::Device::Cpu);
    if !resident_mode {
        return Ok(());
    }
    let mut probe_cfg = cfg.clone();
    if explicit.low_mem && !explicit.prefill_chunk {
        probe_cfg.prefill_chunk = probe_cfg.prefill_chunk.min(512);
        probe_cfg.kv_config.prefill_chunk = Some(probe_cfg.prefill_chunk);
    }
    if let Some(plan) = rustymetal::serve::admission::NemoChonkAdmission::from_path(path, device, &probe_cfg, load)? {
        let facts = if device == rustymetal::Device::Cpu {
            rustymetal::preflight::probe_cpu()
        } else {
            rustymetal::preflight::probe()
        };
        let host_limit = rustymetal::preflight::autotune::autotune_memory_budget(&facts);
        let user_limit = offload.mem_budget_mib.map(|mib| mib.saturating_mul(1 << 20));
        let slots = if cfg.embeddings_only { 0 } else if explicit.slots_auto { 1 } else { cfg.slots.max(1) };
        eprintln!("{}", plan.ledger(slots));
        if let Some(limit) = host_limit.into_iter().chain(user_limit).min()
            && let Err(e) = plan.check(slots, limit)
        {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path,
                    device,
                    exec_mode,
                    ctx_tokens: Some(cfg.ctx_size),
                    kv_quant: cfg.kv_config.quant,
                    slots: slots.max(1),
                },
            );
            return Err(e);
        }
    }
    Ok(())
}

/// Resolve load-time KV policy before `--slots auto` so the slot estimate uses the resolved cache.
pub(super) fn resolve_contiguous_kv_and_slots(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    weight_bytes: u64,
    sparse_kv: bool,
    slots_auto: bool,
    tq4_protect_explicit: bool,
) -> rustymetal::Result<()> {
    use rustymetal::kvcache::{KvQuant, KvUse};
    use rustymetal::offload::cli::{resolve_kv_at_load, resolve_kv_at_load_with_notice};

    let auto_kv = !sparse_kv && cfg.kv_config.quant == Some(KvQuant::Auto);
    if !slots_auto {
        if !sparse_kv {
            cfg.kv_config = resolve_kv_at_load(
                "serve", model, cfg.kv_config, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit,
            )?;
        }
        return Ok(());
    }
    if auto_kv {
        let orig_kv = cfg.kv_config;
        let (pass1_kv, pass1_notice) = resolve_kv_at_load_with_notice(
            "serve", model, orig_kv, Some(path), cfg.ctx_size, 1, tq4_protect_explicit,
        )?;
        let est = model.kv_estimate(
            cfg.prefill_chunk.min(cfg.ctx_size), cfg.ctx_size, &pass1_kv, KvUse::MultiTurn,
        );
        let auto = rustymetal::serve::auto_slots(model, weight_bytes, est.bytes as u64, cfg.mtp_draft_k);
        eprintln!("--slots auto -> {auto}");
        cfg.slots = auto.slots;
        if cfg.slots > 1 {
            cfg.kv_config = resolve_kv_at_load(
                "serve", model, orig_kv, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit,
            )?;
        } else {
            if let Some(msg) = pass1_notice {
                eprintln!("{msg}");
            }
            cfg.kv_config = pass1_kv;
        }
        return Ok(());
    }
    if !sparse_kv {
        cfg.kv_config = resolve_kv_at_load(
            "serve", model, cfg.kv_config, Some(path), cfg.ctx_size, 1, tq4_protect_explicit,
        )?;
    }
    let est = model.kv_estimate(
        cfg.prefill_chunk.min(cfg.ctx_size), cfg.ctx_size, &cfg.kv_config, KvUse::MultiTurn,
    );
    let auto = rustymetal::serve::auto_slots(model, weight_bytes, est.bytes as u64, cfg.mtp_draft_k);
    eprintln!("--slots auto -> {auto}");
    cfg.slots = auto.slots;
    Ok(())
}

/// Complete contiguous-KV startup checks, memory budgeting, load summary, and GPU warmup.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_contiguous_startup(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    weight_bytes: usize,
    sparse_kv: bool,
    slots_auto: bool,
    tq4_protect_explicit: bool,
    elapsed: std::time::Duration,
) -> rustymetal::Result<()> {
    let res = (|| -> rustymetal::Result<()> {
        resolve_contiguous_kv_and_slots(
            model, cfg, path, weight_bytes as u64, sparse_kv, slots_auto, tq4_protect_explicit,
        )?;
        let _ = model.new_cache_with(cfg.kv_config)?;
        let est = model.kv_estimate(
            cfg.prefill_chunk.min(cfg.ctx_size),
            cfg.ctx_size,
            &cfg.kv_config,
            rustymetal::kvcache::KvUse::MultiTurn,
        );
        if cfg.slots > 1 && model.gemma4.as_ref().is_some_and(|g| g.config.has_ple_or_kv_sharing()) {
            return Err(rustymetal::Error::Unsupported(
                "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet".into(),
            ));
        }
        let other_slots_kv = est.bytes.saturating_mul(cfg.slots.saturating_sub(1));
        rustymetal::kvcache::check_memory(weight_bytes.saturating_add(other_slots_kv), &est)?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, per-slot KV @ {} ctx = {:.2} GiB x {} slots)",
            path.display(),
            elapsed,
            model.config.num_layers,
            model.device,
            weight_bytes as f64 / gib,
            cfg.ctx_size,
            est.bytes as f64 / gib,
            cfg.slots,
        );
        warm_gpu_pipelines(model, cfg);
        Ok(())
    })();
    if res.is_err() {
        rustymetal::preflight::check::hook::emit_on_load_refusal(
            &rustymetal::preflight::check::hook::ModelLoadHookContext {
                path,
                device: model.device,
                exec_mode: model.exec_mode,
                ctx_tokens: Some(cfg.ctx_size),
                kv_quant: cfg.kv_config.quant,
                slots: cfg.slots.max(1),
            },
        );
    }
    res
}

/// Warm prefill and decode pipelines on a throwaway cache before serving requests.
pub(super) fn warm_gpu_pipelines(
    model: &rustymetal::nn::LlamaModel,
    cfg: &rustymetal::serve::ServeConfig,
) {
    if model.device == rustymetal::Device::Gpu
        && let Ok(mut warm_cache) = model.new_cache_with(cfg.kv_config)
    {
        let warm_tok = 0u32;
        let warm_prompt = vec![warm_tok; 16.min(cfg.ctx_size.saturating_sub(1)).max(1)];
        let start = std::time::Instant::now();
        if let Ok(logits) = model.forward(&warm_prompt, &mut warm_cache, false) {
            let _ = logits.eval();
            if let Ok(dec) = model.forward(&[warm_tok], &mut warm_cache, false) {
                let _ = dec.eval();
            }
        }
        eprintln!("warmed up GPU pipelines in {:.2?}", start.elapsed());
    }
}

pub(super) fn resolve_spec_headroom(
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    model: &rustymetal::nn::LlamaModel,
    draft: Option<&rustymetal::nn::LlamaModel>,
) {
    let extra = if let Some(head) = cfg.draft_head.as_deref() {
        rustymetal::mtp::sidecar::SidecarDraftHead::artifact_bytes(head)
            .unwrap_or(0)
            .saturating_add((4 << 20) * cfg.slots as u64)
    } else {
        draft.map_or(0, |m| m.weight_bytes() as u64)
    };
    cfg.resolve_spec_headroom(path, model, extra);
}

pub(super) fn set_fuse_adapter(slot: &mut Option<std::path::PathBuf>, val: String) {
    if slot.is_some() {
        eprintln!("duplicate --fuse-adapter: specify at most one adapter to fuse");
        std::process::exit(2);
    }
    if val.is_empty() {
        eprintln!("--fuse-adapter needs a value");
        std::process::exit(2);
    }
    *slot = Some(val.into());
}

#[allow(clippy::too_many_arguments)]
pub(super) fn precheck_fuse_adapter_cli(
    cfg: &rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    device: rustymetal::Device,
    exec_mode: rustymetal::ExecMode,
    f32_residual: bool,
    offload_mode: rustymetal::offload::OffloadMode,
    wsp_patch: Option<&str>,
) -> rustymetal::Result<()> {
    match rustymetal::serve::fuse_adapter::precheck_single_model_fuse(
        cfg,
        path,
        f32_residual,
        offload_mode,
        wsp_patch.map(std::path::Path::new),
    ) {
        Ok(()) => Ok(()),
        Err(rustymetal::Error::InvalidArgument(msg) | rustymetal::Error::Unsupported(msg)) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(e) => {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path,
                    device,
                    exec_mode,
                    ctx_tokens: Some(cfg.ctx_size),
                    kv_quant: cfg.kv_config.quant,
                    slots: cfg.slots.max(1),
                },
            );
            Err(e)
        }
    }
}

pub(super) fn read_gguf_startup(
    path: &std::path::Path,
    device: rustymetal::Device,
    exec_mode: rustymetal::ExecMode,
    cfg: &rustymetal::serve::ServeConfig,
    offload: &rustymetal::offload::OffloadOptions,
) -> rustymetal::Result<Option<rustymetal::gguf::GgufHeaderPlan>> {
    let gguf = path.extension().is_some_and(|s| s.eq_ignore_ascii_case("gguf"));
    if !gguf && !offload.offload_embed { return Ok(None); }
    match rustymetal::gguf::GgufHeaderPlan::read(path, offload) {
        Ok(plan) => Ok(Some(plan)),
        Err(rustymetal::Error::InvalidArgument(msg)) if offload.offload_embed => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(e) => {
            rustymetal::preflight::check::hook::emit_on_load_refusal(
                &rustymetal::preflight::check::hook::ModelLoadHookContext {
                    path,
                    device,
                    exec_mode,
                    ctx_tokens: Some(cfg.ctx_size),
                    kv_quant: cfg.kv_config.quant,
                    slots: cfg.slots.max(1),
                },
            );
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_single_gguf(
    header: Option<&rustymetal::gguf::GgufHeaderPlan>,
    path: &std::path::Path,
    device: rustymetal::Device,
    fast: bool,
    f32_residual: bool,
    cfg: &mut rustymetal::serve::ServeConfig,
    offload: &rustymetal::offload::OffloadOptions,
    paged: Option<rustymetal::serve::admission::PagedLoadReserve>,
    explicit: rustymetal::serve::profile::ExplicitServeFlags,
    inline_blocked: bool,
) -> rustymetal::Result<(rustymetal::preflight::autotune::AppliedServeTuneEntry, Option<rustymetal::gguf::GgufPlacement>)> {
    use rustymetal::preflight::autotune::{ModelByteInventory, default_tune_profile_path, resolve_checkpoint_tune_profile_with_inventory};
    let inventory = header.and_then(|h| ModelByteInventory::from_gguf_plan(h).ok());
    let mode = if fast { rustymetal::ExecMode::Fast } else { rustymetal::ExecMode::Exact };
    let mut tune = resolve_checkpoint_tune_profile_with_inventory(
        default_tune_profile_path().as_deref(), path, cfg.profile, mode,
        device == rustymetal::Device::Cpu, cfg.no_tune_profile, inventory.as_ref(),
    );
    if cfg.mtp_draft_k.is_none() && !cfg.paged_kv && !cfg.embeddings_only {
        rustymetal::serve::profile::unified::apply_preopen_gguf_profile(
            header, rustymetal::preflight::autotune::UnifiedProfileMode {
                exec_mode: mode, device, no_tune_profile: cfg.no_tune_profile, recalibrate: cfg.recalibrate || cfg.autotune,
            }, &mut tune,
        );
    }
    let Some(header) = header else { return Ok((tune, None)) };
    let depth = rustymetal::serve::profile::preopen_mtp_depth(cfg, &tune, explicit.draft_model, inline_blocked);
    let load = rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp: depth == Some(0) };
    let reserve = paged.map(|r| r.kv_bytes).or_else(|| {
        inventory.as_ref().and_then(|inv| rustymetal::serve::admission::gguf_contiguous_kv_reserve(header, inv, cfg))
    });
    let placement = header.placement_with_mtp(device, load, offload, reserve, paged.and_then(|r| r.budget_bytes), depth.is_none())?;
    if cfg.mtp_model.is_none() {
        cfg.mtp_draft_k = if placement.load.skip_mtp { Some(0) } else { depth };
        if cfg.mtp_draft_k.is_some() {
            cfg.explicit_tune_overrides.insert(rustymetal::serve::config::ExplicitServeOverrides::SPEC_K);
        }
    }
    precheck_resident_nemochonk(path, device, mode, cfg, placement.load, offload, explicit)?;
    Ok((tune, Some(placement)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_single_model(
    path: &std::path::Path,
    device: rustymetal::Device,
    exec_mode: rustymetal::ExecMode,
    cfg: &rustymetal::serve::ServeConfig,
    f32_residual: bool,
    planned: Option<(&rustymetal::gguf::GgufHeaderPlan, rustymetal::gguf::GgufPlacement)>,
    offload: &rustymetal::offload::OffloadOptions,
    extra_fds: u64,
    est_core_fds: u64,
) -> rustymetal::Result<(rustymetal::tokenizer::Tokenizer, rustymetal::nn::LlamaModel, u64)> {
    if planned.is_none() {
        if f32_residual {
            return Err(rustymetal::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        if !offload.is_default() {
            return Err(rustymetal::Error::Unsupported("offload flags apply to .gguf files only".into()));
        }
    }
    let res = (|| -> rustymetal::Result<_> {
        if let Some((header, placement)) = planned {
            let g = rustymetal::gguf::Gguf::open_planned(header, device, &placement)?;
            g.check_arch()?;
            let gguf_fds = (g.shard_paths().count() as u64).max(1).saturating_add(extra_fds);
            Ok((
                rustymetal::tokenizer::Tokenizer::from_gguf(&g)?,
                g.load_planned_model(&placement, offload)?,
                gguf_fds,
            ))
        } else {
            Ok((
                rustymetal::tokenizer::Tokenizer::from_file(path.join("tokenizer.json"))?,
                rustymetal::nn::LlamaModel::load(path, device)?,
                est_core_fds,
            ))
        }
    })();
    if res.is_err() {
        rustymetal::preflight::check::hook::emit_on_load_refusal(
            &rustymetal::preflight::check::hook::ModelLoadHookContext {
                path,
                device,
                exec_mode,
                ctx_tokens: Some(cfg.ctx_size),
                kv_quant: cfg.kv_config.quant,
                slots: cfg.slots.max(1),
            },
        );
    }
    res
}

pub(super) fn apply_low_mem_defaults(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    attn: &mut Option<rustymetal::AttnImpl>,
    explicit_prefill_chunk: bool,
) {
    use rustymetal::serve::config::ExplicitServeOverrides;
    if !explicit_prefill_chunk {
        cfg.prefill_chunk = 512;
    }
    if cfg.rewind_slots.is_none() {
        cfg.rewind_slots = Some(rustymetal::serve::LOW_MEM_REWIND_SLOTS);
    }
    if cfg.rewind_budget_mib.is_none() {
        cfg.rewind_budget_mib = Some(rustymetal::serve::LOW_MEM_REWIND_BUDGET_MIB);
    }
    if attn.is_none() && model.low_mem_flash() {
        *attn = Some(rustymetal::AttnImpl::Flash);
    }
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    let prelim_attn = attn.unwrap_or(rustymetal::AttnImpl::Exact);
    if cfg.kv_config.quant.is_none()
        && cfg.kv_config.store_dtype.is_none()
        && !cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT)
        && !(prelim_attn == rustymetal::AttnImpl::Flash && cfg.kv_config.window.is_some())
    {
        let probe = rustymetal::kvcache::KvCacheConfig {
            quant: Some(rustymetal::kvcache::KvQuant::Q8),
            ..cfg.kv_config
        };
        if model.new_cache_with(probe).is_ok() {
            cfg.kv_config.quant = Some(rustymetal::kvcache::KvQuant::Q8);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn validate_path_paged_kv_cli(
    path: &std::path::Path, cfg: &mut rustymetal::serve::ServeConfig,
    attn: Option<rustymetal::AttnImpl>, mode: rustymetal::ExecMode,
    f32_residual: bool, has_draft: bool, low_mem: bool, has_mmproj: bool,
) {
    let result = rustymetal::serve::paged::validate_and_resolve_path_paged_kv_gemma4(path, cfg)
        .and_then(|_| rustymetal::serve::paged::validate_and_resolve_path_paged_kv_muse(path, cfg, attn, f32_residual))
        .and_then(|_| rustymetal::serve::paged::validate_and_resolve_path_paged_kv_llama4(path, cfg, mode, attn, f32_residual))
        .and_then(|_| rustymetal::serve::paged::validate_path_paged_kv_nemotron_h(path, cfg, mode, has_draft, low_mem, has_mmproj));
    match result {
        Ok(()) => {}
        Err(
            rustymetal::Error::Unsupported(msg)
            | rustymetal::Error::InvalidArgument(msg)
            | rustymetal::Error::Format(msg),
        ) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn validate_paged_kv_startup_cli(
    cfg: &mut rustymetal::serve::ServeConfig,
    model_opt: Option<&str>,
    multi_models: &[String],
    attn: Option<rustymetal::AttnImpl>,
    cpu: bool,
    exact_t2: bool,
    f32_residual: bool,
    has_draft: bool,
    low_mem: bool,
    has_mmproj: bool,
    tq4_protect_explicit: bool,
) {
    let mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    if multi_models.is_empty() {
        if let Some(m) = model_opt {
            validate_path_paged_kv_cli(std::path::Path::new(m), cfg, attn, mode, f32_residual, has_draft, low_mem, has_mmproj);
        }
        super::cli::validate_paged_kv_cli(cfg, attn, cpu, exact_t2, has_draft, low_mem, has_mmproj);
        super::cli::validate_kv_flags(cfg, tq4_protect_explicit, cpu || exact_t2);
    } else {
        for spec in multi_models.iter().map(String::as_str).chain(model_opt) {
            let (_, path_str, model_mmproj) = rustymetal::serve::parse_model_spec(spec);
            let mut probe = cfg.clone();
            validate_path_paged_kv_cli(
                std::path::Path::new(&path_str), &mut probe, attn, mode, f32_residual, has_draft, low_mem,
                has_mmproj || !model_mmproj.is_empty(),
            );
            super::cli::validate_paged_kv_cli(
                &probe, attn, cpu, exact_t2, has_draft, low_mem,
                has_mmproj || !model_mmproj.is_empty(),
            );
            super::cli::validate_kv_flags(&probe, tq4_protect_explicit, cpu || exact_t2);
        }
    }
}

pub(super) fn load_router_config_cli(path: &std::path::Path) -> rustymetal::Result<rustymetal::serve::LoadedRouterFile> {
    match rustymetal::serve::load_router_config_file(path) {
        Ok(loaded) => Ok(loaded),
        Err(
            rustymetal::Error::InvalidArgument(m)
            | rustymetal::Error::Unsupported(m)
            | rustymetal::Error::Format(m),
        ) => {
            eprintln!("{m}");
            std::process::exit(2);
        }
        Err(e) => Err(e),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn precheck_paged_admission_cli(
    path: &std::path::Path,
    device: rustymetal::Device,
    exact: bool,
    attn: Option<rustymetal::AttnImpl>,
    f32_residual: bool,
    cfg: &rustymetal::serve::ServeConfig,
    offload: &rustymetal::offload::OffloadOptions,
    slots_auto: bool,
) -> rustymetal::Result<Option<rustymetal::serve::admission::PagedLoadReserve>> {
    let exec_mode = if exact { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    rustymetal::serve::admission::precheck_nemotron_paged(path, device, cfg, offload, slots_auto)?;
    let exit_on_cli = |err: rustymetal::Error| -> rustymetal::Error {
        match err {
            rustymetal::Error::InvalidArgument(msg)
            | rustymetal::Error::Unsupported(msg)
            | rustymetal::Error::Format(msg) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
            other => other,
        }
    };
    rustymetal::serve::admission::precheck_muse_paged(
        path, device, cfg, exec_mode, attn, f32_residual, offload, slots_auto,
    )
    .map_err(exit_on_cli)?;
    rustymetal::serve::admission::precheck_llama4_paged(
        path, device, exec_mode, attn, f32_residual, cfg, offload, slots_auto,
    )
    .map_err(exit_on_cli)
}

#[cfg(test)]
mod tests;

pub(super) fn resolve_loop_guard_cli(
    flags: rustymetal::serve::loop_guard::LoopGuardFlags, embeddings: bool, router_file: bool,
    single_model: Option<&str>,
) -> Option<rustymetal::serve::loop_guard::LoopGuardConfig> {
    use std::path::Path;
    let refuse = |message: &str| -> ! {
        eprintln!("{message}");
        std::process::exit(2);
    };
    if router_file {
        return None;
    }
    let guard = flags.resolve(embeddings).unwrap_or_else(|message| refuse(&message));
    if guard.is_some() && let Some(path) = single_model {
        rustymetal::serve::loop_guard::check_encoder_path(Path::new(path)).unwrap_or_else(|message| refuse(message));
    }
    guard
}

pub(super) fn check_loop_passes_startup(path: &std::path::Path, cfg: &rustymetal::serve::ServeConfig) {
    if let Some(p) = cfg.loop_passes {
        let check = if rustymetal::encoder::is_encoder_path(path) {
            rustymetal::serve::refuse_decoder_options(cfg)
        } else {
            rustymetal::nn::precheck_loop_passes_path(path, p)
        };
        if let Err(rustymetal::Error::InvalidArgument(msg) | rustymetal::Error::Unsupported(msg)) = check {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    }
}


pub(super) fn check_single_model_flags(
    has_prefill_budget: bool,
    routed_without_wsp: bool,
    cvec_range_without_cvecs: bool,
) -> Result<()> {
    if has_prefill_budget {
        return Err(Error::InvalidArgument(
            "--prefill-time-budget-ms requires multi-model router mode (-m ALIAS=PATH, multiple -m, or --models-config)".into(),
        ));
    }
    if routed_without_wsp {
        return Err(Error::InvalidArgument("--allow-routed-experts requires --wsp-patch".into()));
    }
    if cvec_range_without_cvecs {
        return Err(Error::InvalidArgument(
            "--control-vector-layer-range needs --control-vector or --control-vector-scaled".into(),
        ));
    }
    Ok(())
}

pub(super) fn check_models_config_flags(seen_flags: &[String]) {
    if let Err(rustymetal::Error::InvalidArgument(message)) =
        rustymetal::serve::check_models_config_cli_flags(seen_flags.iter().map(String::as_str))
    {
        eprintln!("{message}");
        std::process::exit(2);
    }
}

pub(super) fn alias_list_flag_error(flag: &str, hint: &str) -> rustymetal::Error {
    rustymetal::Error::InvalidArgument(alias_list_flag_message(flag, hint))
}

pub(super) fn check_alias_list_offload(flags: &[String]) {
    use rustymetal::offload::cli::{is_mem_budget_flag, is_offload_embed_flag};
    if let Some(flag) = flags.iter().find(|name| is_offload_embed_flag(name) || is_mem_budget_flag(name)) {
        eprintln!("{}", alias_list_flag_message(flag, "offload needs a single model"));
        std::process::exit(2);
    }
}

fn alias_list_flag_message(flag: &str, hint: &str) -> String {
    format!("{flag} is not supported with -m ALIAS=PATH or several -m models ({hint})")
}
