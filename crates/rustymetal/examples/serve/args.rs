//! Shared argument parsing for the serve entry point.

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

pub(super) fn option_value(
    arg: String,
    args: &mut impl Iterator<Item = String>,
) -> (String, String) {
    if let Some((name, value)) = arg.split_once('=') {
        return (name.into(), value.into());
    }
    let Some(value) = args.next() else {
        eprintln!("{arg} needs a value");
        usage();
    };
    (arg, value)
}

/// Resolve load-time KV policy before `--slots auto` sizing so `kv_estimate` uses resolved
/// `SealedTq4` / `k_eq_v` bytes. When both `--kv-quant auto` and `--slots auto` are set, runs a
/// silent pass-1 resolution at `slots = 1` to size `auto_slots`, then re-resolves for final
/// `cfg.slots > 1` so startup logs `--kv-quant auto resolved to ...` at most once.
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
    super::cli::warm_gpu_pipelines(model, cfg);
    Ok(())
}
