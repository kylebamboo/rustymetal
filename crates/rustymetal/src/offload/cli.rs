//! Shared CLI flag parsing, `--low-mem` preset, and KV working-set check for `generate`,
//! `eval-ppl`, `serve`, and `bench-decode`.

#![deny(unsafe_code)]

mod bench_guards;
mod kv_load;
pub use bench_guards::{
    EXACT_LONG_PROMPT_LIMIT, check_exact_prompt_len, kv_mode_label, synthetic_prompt_tokens,
};
pub(crate) use kv_load::auto_kv_notice;
pub use kv_load::{
    resolve_kv_at_load, resolve_kv_at_load_for_paged, resolve_kv_at_load_with_notice,
    resolve_mla_bypass_with_hook, tq4_mode_for_model,
};
#[doc(hidden)]
pub use kv_load::resolve_mla_bypass_with_hook_to;

use super::{OffloadMode, OffloadOptions};
use crate::kvcache::{
    DyadicDeltaMode, DyadicRouterMode, DyadicSparseConfig, KvCacheConfig, KvQuant, KvUse,
    check_memory,
};
use crate::nn::{KvCache, LlamaModel};
use crate::{AttnImpl, Result};
use std::path::PathBuf;

/// Shared help lines for `--kv-*` cache quantisation & TQ4 boundary-protection flags.
pub const KV_HELP_FLAGS: &str = "\
  --kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2  KV quantisation (default: none; q8/tq4/tq-k8v4 pair with flash)
  --kv-sparse-top-k N                Read up to N KV blocks exactly per head or MLA head tile during Fast decode
  --[no-]kv-tq4-protect-boundaries   Keep first & last full-attention layers in Q8 under legacy tq4/tq-k8v4 (default: on)";

pub const ERR_KV_SPARSE_TOP_K: &str = "--kv-sparse-top-k must be >= 1";
pub const ERR_KV_SPARSE_DELTA: &str = "--kv-sparse-delta: expected off, diag, or phase-smooth";
pub const ERR_KV_SPARSE_ROUTER: &str = "--kv-sparse-router: expected sub16, sub16-g4, or simhash";
pub const ERR_KV_SPARSE_DELTA_REQUIRES_TOP_K: &str = "--kv-sparse-delta requires --kv-sparse-top-k";
pub const ERR_KV_SPARSE_EMBEDDINGS: &str = "--embeddings cannot be combined with --kv-sparse-top-k";

/// Parse the opt-in sealed KV sparse decode budget.
pub fn parse_kv_sparse_top_k(value: &str) -> core::result::Result<DyadicSparseConfig, &'static str> {
    value.parse::<usize>().ok().filter(|&n| n > 0)
        .map(DyadicSparseConfig::new).ok_or(ERR_KV_SPARSE_TOP_K)
}

/// Parse the sealed KV sparse summary delta mode (`off|diag|phase-smooth`).
pub fn parse_kv_sparse_delta(value: &str) -> core::result::Result<DyadicDeltaMode, &'static str> {
    match value {
        "off" => Ok(DyadicDeltaMode::Off),
        "diag" => Ok(DyadicDeltaMode::DiagClamped),
        "phase-smooth" => Ok(DyadicDeltaMode::PhaseSmooth),
        _ => Err(ERR_KV_SPARSE_DELTA),
    }
}

/// Parse the sealed KV sparse router mode (`sub16|sub16-g4|simhash`).
pub fn parse_kv_sparse_router(value: &str) -> core::result::Result<DyadicRouterMode, &'static str> {
    match value {
        "sub16" => Ok(DyadicRouterMode::Sub16),
        "sub16-g4" => Ok(DyadicRouterMode::Sub16Group4),
        "simhash" => Ok(DyadicRouterMode::SimHash),
        _ => Err(ERR_KV_SPARSE_ROUTER),
    }
}

/// Canonical CLI name for a sealed KV sparse router mode.
pub const fn kv_sparse_router_name(mode: DyadicRouterMode) -> &'static str {
    match mode {
        DyadicRouterMode::Sub16 => "sub16",
        DyadicRouterMode::Sub16Group4 => "sub16-g4",
        DyadicRouterMode::SimHash => "simhash",
    }
}

/// Canonical CLI / profile name for a sealed KV sparse summary delta mode.
pub const fn kv_sparse_delta_name(mode: DyadicDeltaMode) -> &'static str {
    match mode {
        DyadicDeltaMode::Off => "off",
        DyadicDeltaMode::DiagClamped => "diag",
        DyadicDeltaMode::PhaseSmooth => "phase-smooth",
    }
}

/// Parse a boolean KV CLI flag (`--kv-tq4-protect-boundaries` / `--no-kv-tq4-protect-boundaries`).
/// Returns `true` when consumed and records `tq4_protect_explicit = true` for post-parse validation.
pub fn parse_kv_flag(
    flag: &str,
    kv: &mut KvCacheConfig,
    tq4_protect_explicit: &mut bool,
) -> bool {
    match flag {
        "--kv-tq4-protect-boundaries" => {
            kv.tq4_protect_boundaries = true;
            *tq4_protect_explicit = true;
            true
        }
        "--no-kv-tq4-protect-boundaries" => {
            kv.tq4_protect_boundaries = false;
            *tq4_protect_explicit = true;
            true
        }
        _ => false,
    }
}

/// Validate CLI `--kv-*` flag combinations before opening any model file (exit 2 on `Err`).
pub fn validate_kv_cli_flags(
    kv: &KvCacheConfig,
    tq4_protect_explicit: bool,
    exact_or_cpu: bool,
) -> core::result::Result<(), &'static str> {
    let sparse = kv.dyadic_sparse.is_some();
    if sparse {
        if !matches!(kv.quant, None | Some(KvQuant::Tq4 | KvQuant::TqK4V2 | KvQuant::TqK3V2 | KvQuant::TqK8V4)) {
            return Err("--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2");
        }
        if exact_or_cpu {
            return Err("--kv-sparse-top-k cannot be combined with --exact, --t2, or --cpu");
        }
        if tq4_protect_explicit {
            return Err("--[no-]kv-tq4-protect-boundaries cannot be combined with --kv-sparse-top-k");
        }
    }
    if tq4_protect_explicit && !kv.quant.is_some_and(|q| q.is_tq4()) {
        return Err(crate::kvcache::ERR_TQ4_PROTECT_REQUIRES_TQ4);
    }
    if kv.sinks > 0 && kv.window.is_none() {
        return Err("--kv-sinks requires --kv-window");
    }
    if kv.window.is_some() && kv.quant.is_some_and(|q| q.is_tq4() || q.is_sealed()) {
        return Err(crate::kvcache::tq4::ERR_SWA_WINDOW_SHIFT);
    }
    if sparse && kv.window.is_some() {
        return Err("--kv-sparse-top-k cannot be combined with --kv-window");
    }
    if kv.store_dtype == Some(crate::Dtype::F32) && (sparse && matches!(kv.quant, Some(KvQuant::Tq4)) || kv.quant.is_some_and(KvQuant::is_sealed)) {
        return Err("sealed KV requires --kv-dtype bf16, f16 or default");
    }
    Ok(())
}

/// Shared help lines for SSD offload and external PLE/Engram shard flags.
pub const HELP_FLAGS: &str = "\
  --offload auto|none|engram|moe|layer  NVMe SSD offload mode (default: auto)
  --mem-budget BYTES               Override working-set memory budget >= 1M (e.g. 512M, 48G; alias --mem-budget-mib N)
  --moe-cache-mib N                MoE hot-expert slot cache size in MiB (0..=65536; 0 = auto)
  --pin-moe-layers L0,L1,...       Pin physical MoE layer IDs resident in RAM (repeatable)
  --ple, --shard PATH              External GGUF shard overriding per_layer_token_embd.weight (repeatable)
  --engram PATH                    External GGUF shard supplying Engram lookup tables (repeatable)";

/// Whether this is the bare token embedding offload switch.
pub fn is_offload_embed_flag(name: &str) -> bool { name == "--offload-embed" }

/// Refuse explicit host embedding requests that cannot run in the selected workflow.
pub fn validate_embed_cli(
    opts: &OffloadOptions, no_mmap: bool, cpu: bool, fuse_adapter: bool,
) -> core::result::Result<(), &'static str> {
    if !opts.offload_embed { return Ok(()); }
    if cpu { return Err("--offload-embed cannot be combined with --cpu"); }
    if no_mmap { return Err("--offload-embed cannot be combined with --no-mmap"); }
    if opts.mode == OffloadMode::None { return Err("--offload-embed cannot be combined with --offload none"); }
    if fuse_adapter { return Err("--offload-embed cannot be combined with --fuse-adapter"); }
    Ok(())
}

/// Whether this flag takes a per-model working-set cap.
pub fn is_mem_budget_flag(name: &str) -> bool {
    matches!(name, "--mem-budget" | "--mem-budget-mib")
}

/// True if `name` is one of the valued offload CLI flags.
pub fn is_offload_flag(name: &str) -> bool {
    is_mem_budget_flag(name) || matches!(
        name,
        "--offload"
            | "--moe-cache-mib"
            | "--pin-moe-layers"
            | "--ple"
            | "--shard"
            | "--engram"
    )
}

pub(crate) fn parse_mem_budget_mib(value: &str) -> core::result::Result<u64, &'static str> {
    crate::preflight::autotune::parse_byte_size(value).filter(|&b| b >= 1 << 20)
        .map(|bytes| bytes >> 20).ok_or("a byte size >= 1M (e.g. 512M, 48G)")
}

/// Parse one valued offload CLI flag (`name`, `value`) into `opts`.
///
/// Returns `Ok(true)` when consumed, `Ok(false)` when `name` is unrelated, or
/// `Err(expected_what)` suitable for `{name}: expected {what}, got {value:?}` (exit 2).
pub fn parse_offload_flag(
    name: &str,
    value: &str,
    opts: &mut OffloadOptions,
) -> core::result::Result<bool, &'static str> {
    match name {
        "--offload" => {
            opts.mode = OffloadMode::parse(value).ok_or("auto, none, engram, moe or layer")?;
            Ok(true)
        }
        "--mem-budget" => {
            opts.mem_budget_mib = Some(parse_mem_budget_mib(value)?);
            Ok(true)
        }
        "--mem-budget-mib" => {
            let mib = value.parse::<u64>().ok().filter(|&n| n > 0).ok_or("a positive integer")?;
            opts.mem_budget_mib = Some(mib);
            Ok(true)
        }
        "--moe-cache-mib" => {
            let mib = value
                .parse::<u64>()
                .ok()
                .filter(|&n| n <= 65_536)
                .ok_or("an integer in 0..=65536")?;
            opts.moe_cache_mib = mib;
            Ok(true)
        }
        "--pin-moe-layers" => {
            if value.is_empty() {
                return Err("a comma-separated list of layer indices (0..=65535)");
            }
            for item in value.split(',') {
                let id = item
                    .parse::<u16>()
                    .map_err(|_| "a comma-separated list of layer indices (0..=65535)")?;
                if !opts.pin_moe_layers.contains(&id) {
                    opts.pin_moe_layers.push(id);
                }
            }
            Ok(true)
        }
        "--ple" | "--shard" => {
            if value.is_empty() {
                return Err("a path");
            }
            opts.push_ple_shard(PathBuf::from(value));
            Ok(true)
        }
        "--engram" => {
            if value.is_empty() {
                return Err("a path");
            }
            opts.push_engram_shard(PathBuf::from(value));
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// True if `name` is the training `--mem-budget` flag (owned here for CLI hygiene).
pub fn is_train_mem_budget_flag(name: &str) -> bool {
    name == "--mem-budget"
}

/// PLE-only offload options shared by training and surgery commands.
pub fn is_ple_offload_flag(name: &str) -> bool {
    let name = name.split_once('=').map_or(name, |(flag, _)| flag);
    matches!(name, "--ple" | "--offload")
}

/// Parse the PLE-only offload flags accepted by training and weight surgery.
pub fn parse_ple_offload_flag(
    arg: &str, next: impl FnOnce() -> Option<String>, opts: &mut OffloadOptions,
) -> crate::Result<()> {
    let (name, value) = match arg.split_once('=') {
        Some((name, value)) => (name, value.to_owned()),
        None => (arg, next().filter(|v| !v.starts_with("--")).ok_or_else(|| {
            crate::Error::InvalidArgument(format!("{arg} requires a value"))
        })?),
    };
    let value = value.as_str();
    if name == "--offload" && !matches!(value, "auto" | "engram" | "none") {
        return Err(crate::Error::InvalidArgument(format!("{name}: expected auto, engram or none, got {value:?}")));
    }
    parse_offload_flag(name, value, opts)
        .map_err(|what| crate::Error::InvalidArgument(format!("{name}: expected {what}, got {value:?}")))?;
    Ok(())
}

/// Validate incompatible flag combinations before any model file is opened (exit 2 on `Err`).
pub fn validate_cli_combinations(
    opts: &OffloadOptions,
    no_mmap: bool,
    cpu: bool,
) -> core::result::Result<(), String> {
    validate_embed_cli(opts, no_mmap, cpu, false).map_err(str::to_owned)?;
    if no_mmap && opts.mode.requires_streaming() {
        return Err(format!(
            "--no-mmap cannot be combined with --offload {}",
            opts.mode.as_str()
        ));
    }
    if cpu && opts.mode.requires_streaming() {
        return Err(format!(
            "--cpu cannot be combined with --offload {}",
            opts.mode.as_str()
        ));
    }
    Ok(())
}

/// Validate `serve`-specific mutual exclusion between single-model `--mem-budget` /
/// `--mem-budget-mib` and router `--memory-budget` (exit 2 on `Err`).
pub fn validate_serve_budget_flags(
    opts: &OffloadOptions,
    router_memory_budget_set: bool,
) -> core::result::Result<(), &'static str> {
    if opts.mem_budget_mib.is_some() && router_memory_budget_set {
        return Err(
            "--mem-budget / --mem-budget-mib cannot be combined with --memory-budget; --memory-budget is the multi-model router budget (bytes)",
        );
    }
    Ok(())
}

/// Apply the `--low-mem` preset (256 MiB idle pool cap, 512-token prefill chunk, and `Flash` +
/// `Q8` KV quantisation where supported by `model`).
pub fn apply_low_mem_generate(
    model: &LlamaModel,
    kv: &mut KvCacheConfig,
    attn: &mut Option<AttnImpl>,
) {
    crate::alloc::set_max_cached_bytes(256 << 20);
    kv.prefill_chunk = kv.prefill_chunk.or(Some(512));
    if attn.is_none() && model.low_mem_flash() {
        *attn = Some(AttnImpl::Flash);
    }
    let prelim_attn = attn.unwrap_or(AttnImpl::Exact);
    if kv.quant.is_none()
        && kv.store_dtype.is_none()
        && !(prelim_attn == AttnImpl::Flash && kv.window.is_some())
    {
        let probe = KvCacheConfig { quant: Some(KvQuant::Q8), ..*kv };
        if model.new_cache_with(probe).is_ok() {
            kv.quant = Some(KvQuant::Q8);
        }
    }
}

/// Reserve KV stores for `prompt_len + max_new`, run working-set `check_memory`, and log `RX_STATS`
/// KV diagnostics for `generate`.
pub fn reserve_and_check_generate_kv(
    model: &LlamaModel,
    kv: &KvCacheConfig,
    weight_bytes: usize,
    prompt_len: usize,
    max_new: usize,
) -> Result<KvCache> {
    let mut cache = model.new_cache_with(*kv)?;
    let total_tokens = prompt_len + max_new;
    let reserved = model.reserve_kv(&mut cache, total_tokens);
    let est = model.kv_estimate_reserved(
        prompt_len,
        total_tokens,
        reserved,
        kv,
        KvUse::PromptThenDecode,
    );
    let limit = check_memory(weight_bytes, &est)?;
    if *kv != KvCacheConfig::default() || std::env::var("RX_STATS").is_ok() {
        eprintln!(
            "KV cache {kv:?}: {} bytes/token, {} rows/layer, {:.2} GB for {} tokens ({:.2} GB at peak) (weights {:.2} GB, limit {:.1} GB)",
            est.bytes_per_token,
            est.rows,
            est.bytes as f64 / 1e9,
            total_tokens,
            est.peak_bytes as f64 / 1e9,
            weight_bytes as f64 / 1e9,
            limit as f64 / 1e9
        );
    }
    Ok(cache)
}
