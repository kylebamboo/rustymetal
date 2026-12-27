//! `rustymetal bench`: Apple Silicon consumer ScoreCard + raw throughput benchmark,
//! deterministic `ExecMode::Exact` `eval-v1` verification (`--eval`), and opt-in zero-PII
//! leaderboard submission (`--share`).
//!
//! Zero network I/O by default. ScoreCard (`PublicScoreCard` + `FeelTier`) is printed FIRST
//! in terminal & `--markdown` output and emitted as a sibling `"scorecard"` object in local
//! `--json`, while staying strictly outside `rustymetal-lb-v1` / `payload_sha256`.

use crate::cli::bench_share::{
    self, DEFAULT_SHARE_URL, EngineInfo, HardwareInfo, LbSubmission, MetricsInfo, ModelInfo,
    PROVENANCE_COMMUNITY_CLI, SCHEMA_VERSION,
};
use crate::cli::config::{self, CliOverrides};
use crate::cli::doctor;
use crate::cli::eval_gates::{self, EVAL_SUITE_VERSION, EvalSummary};
use crate::cli::models;
use crate::cli::scorecard::{self, PublicScoreCard, ScoreCardInput};
use kernels::metal::{host, sys};
use rustymetal::gguf::{Gguf, GgufLoadOptions};
use rustymetal::json::Json;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::LlamaModel;
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::preflight::autotune::{
    ServeProfile, default_tune_profile_path, resolve_checkpoint_tune_profile,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, ExecMode, MatmulImpl, T1Thresholds, T1ThresholdsGuard, preflight};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const USAGE: &str = "usage: bench [OPTIONS] <model>";

const HELP: &str = "\
rustymetal bench — Consumer ScoreCard, throughput telemetry, eval-v1 gates & optional leaderboard share

usage:
  rustymetal bench [options] <model>

options:
  -m, --model <PATH|NAME>    Model path, local name, or catalog slug (default: config default_model)
  --ctx, --ctx-size <N>      Context length (default: 8192; pass 32768 for full 32K Stamina ScoreCard)
  --pp <N>                   Prefill prompt tokens (default: 512)
  --steps <N>                Decode steps (default: 64)
  --exact, --t2              Run timing phase in ExecMode::Exact (default: Fast; eval-v1 is ALWAYS Exact)
  --allow-slow-exact         Allow prompt length > 4096 under --exact/--t2/--cpu
  --no-tune-profile          Ignore tune_profile.json and force default static Tier T1 thresholds
  --cpu                      Run on pure-Rust CPU reference stream (implies --exact)
  --attn exact|flash|auto    Attention kernel for timing phase (default: auto; flash in Fast, exact in --exact/--cpu)
  --kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2  KV cache quantisation for timing phase (default: none)
  --kv-sparse-top-k N        Read up to N KV blocks exactly per head or MLA head tile during Fast decode
  --[no-]kv-tq4-protect-boundaries   Keep first & last full-attention layers in Q8 under tq4/tq-k8v4 (default: on)
  --kv-dtype default|bf16|f16|f32  KV cache dtype for timing phase
  --offload auto|none|engram|moe|layer  NVMe SSD offload mode (local only; never sent to leaderboard)
  --eval                     Run all 4 deterministic eval-v1 gates (code, math, niah, tool_call) in Exact
  --share                    Submit verified run to rustymetal.org leaderboard (requires --eval)
  --dry-run                  With --share, print canonical rustymetal-lb-v1 JSON with zero network I/O
  --yes                      Confirm --share without interactive TTY prompt (required on non-TTY)
  --json                     Emit local JSON report (includes sibling scorecard-v1 object)
  --markdown                 Emit ScoreCard-first Markdown report
  --models-dir <DIR>         Override local models directory
  -h, --help                 Print this help and exit

Zero network I/O by default. Honors NO_COLOR and non-TTY ASCII output.";

struct BenchArgs {
    model: Option<String>,
    ctx_len: usize,
    pp_tokens: usize,
    steps: usize,
    exec_label: &'static str,
    exact: bool,
    allow_slow_exact: bool,
    no_tune_profile: bool,
    cpu: bool,
    attn: Option<AttnImpl>,
    kv: KvCacheConfig,
    kv_tq4_protect_explicit: bool,
    offload: OffloadOptions,
    run_eval: bool,
    share: bool,
    dry_run: bool,
    assume_yes: bool,
    as_json: bool,
    as_markdown: bool,
    models_dir: Option<String>,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            model: None, ctx_len: 8192, pp_tokens: 512, steps: 64,
            exec_label: "fast", exact: false, allow_slow_exact: false, no_tune_profile: false, cpu: false, attn: None,
            kv: KvCacheConfig::default(), kv_tq4_protect_explicit: false,
            offload: OffloadOptions::default(), run_eval: false, share: false,
            dry_run: false, assume_yes: false, as_json: false, as_markdown: false,
            models_dir: None,
        }
    }
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn fail_code(msg: &str, code: i32) -> ! {
    if msg.starts_with("bench:") { eprintln!("{msg}"); } else { eprintln!("bench: {msg}"); }
    std::process::exit(code);
}

fn parse_args(args: Vec<String>) -> BenchArgs {
    let mut cfg = BenchArgs::default();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with('-') {
            if cfg.model.is_none() { cfg.model = Some(arg); continue; }
            usage();
        }
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        let mut next_val = |inline: Option<String>| -> String {
            inline.or_else(|| it.next()).filter(|s| !s.is_empty()).unwrap_or_else(|| usage())
        };
        match flag.as_str() {
            "--exact" if inline.is_none() => { cfg.exact = true; cfg.exec_label = "exact"; }
            "--t2" if inline.is_none() => { cfg.exact = true; cfg.exec_label = "t2"; }
            "--allow-slow-exact" if inline.is_none() => cfg.allow_slow_exact = true,
            "--no-tune-profile" if inline.is_none() => cfg.no_tune_profile = true,
            "--cpu" if inline.is_none() => { cfg.cpu = true; cfg.exact = true; cfg.exec_label = "exact"; }
            "--eval" if inline.is_none() => cfg.run_eval = true,
            "--share" if inline.is_none() => cfg.share = true,
            "--dry-run" if inline.is_none() => cfg.dry_run = true,
            "--yes" if inline.is_none() => cfg.assume_yes = true,
            "--json" if inline.is_none() => cfg.as_json = true,
            "--markdown" if inline.is_none() => cfg.as_markdown = true,
            "--kv-tq4-protect-boundaries" if inline.is_none() => { cfg.kv.tq4_protect_boundaries = true; cfg.kv_tq4_protect_explicit = true; }
            "--no-kv-tq4-protect-boundaries" if inline.is_none() => { cfg.kv.tq4_protect_boundaries = false; cfg.kv_tq4_protect_explicit = true; }
            "-m" | "--model" => cfg.model = Some(next_val(inline)),
            "--ctx" | "--ctx-size" => {
                cfg.ctx_len = next_val(inline).parse().ok().filter(|&n| n >= 64).unwrap_or_else(|| usage());
            }
            "--pp" => {
                cfg.pp_tokens = next_val(inline).parse().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage());
            }
            "--steps" => {
                cfg.steps = next_val(inline).parse().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage());
            }
            "--attn" => {
                let v = next_val(inline);
                cfg.attn = if v == "auto" { None } else { Some(v.parse().unwrap_or_else(|_| usage())) };
            }
            "--kv-quant" => {
                let v = next_val(inline);
                cfg.kv.quant = rustymetal::kvcache::parse_kv_quant(&v).unwrap_or_else(|e| fail_code(&e.to_string(), 2));
            }
            "--kv-sparse-top-k" => {
                cfg.kv.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(
                    &inline.or_else(|| it.next()).unwrap_or_default(),
                )
                    .unwrap_or_else(|msg| fail_code(msg, 2)));
            }
            "--kv-dtype" => {
                let v = next_val(inline);
                cfg.kv.store_dtype = rustymetal::kvcache::parse_kv_dtype(&v).unwrap_or_else(|e| fail_code(&e.to_string(), 2));
            }
            "--models-dir" => cfg.models_dir = Some(next_val(inline)),
            other if rustymetal::offload::cli::is_offload_flag(other) => {
                let v = next_val(inline);
                if let Err(what) = rustymetal::offload::cli::parse_offload_flag(other, &v, &mut cfg.offload) {
                    fail_code(&format!("{other}: expected {what}, got {v:?}"), 2);
                }
            }
            _ => usage(),
        }
    }
    if cfg.share && cfg.kv.dyadic_sparse.is_some() {
        fail_code("bench: --share cannot be combined with --kv-sparse-top-k", 2);
    }
    rustymetal::offload::cli::validate_kv_cli_flags(&cfg.kv, cfg.kv_tq4_protect_explicit, cfg.exact)
        .unwrap_or_else(|msg| fail_code(msg, 2));
    cfg
}

/// Derive a clean bare model slug (no directory separators, no shard suffix, no leading `-`).
pub fn bare_model_slug(path: &Path) -> String {
    let raw = path.file_name().and_then(|s| s.to_str()).unwrap_or("unknown-model");
    let stem = raw.strip_suffix(".gguf").unwrap_or(raw);
    let trimmed = stem.rfind("-00001-of-").map_or(stem, |idx| &stem[..idx]);
    let clean = trimmed.trim_start_matches('-');
    if clean.is_empty() { "model".into() } else { clean.into() }
}

fn infer_gpu_cores(chip: &str) -> u64 {
    if let Ok(out) = Command::new("/usr/sbin/ioreg")
        .args(["-r", "-d", "1", "-c", "AGXAccelerator"])
        .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if line.contains("gpu-core-count")
                && let Some((_, rhs)) = line.split_once('=')
                && let Ok(n) = rhs.trim().parse::<u64>()
                && (1..=512).contains(&n)
            {
                return n;
            }
        }
    }
    let lower = chip.to_ascii_lowercase();
    if lower.contains("ultra") { 60 } else if lower.contains("max") { 40 } else if lower.contains("pro") { 18 } else { 10 }
}

fn probe_hardware() -> HardwareInfo {
    let chip = sys::sysctl_string(c"machdep.cpu.brand_string").unwrap_or_else(|| "unknown".into());
    let model_id = sys::sysctl_string(c"hw.model").unwrap_or_else(|| "unknown".into());
    let macos_version = sys::sysctl_string(c"kern.osproductversion").unwrap_or_else(|| "unknown".into());
    let ram_gb = sys::sysctl_u64(c"hw.memsize").map_or(0, |b| b >> 30);
    let gpu_cores = infer_gpu_cores(&chip);
    HardwareInfo { chip, model_id, ram_gb, macos_version, gpu_cores }
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    vals[vals.len() / 2]
}

fn load_model_and_meta(
    path: &Path,
    device: Device,
    offload: &OffloadOptions,
) -> Result<(LlamaModel, Tokenizer, ModelInfo, bool), String> {
    let slug = bare_model_slug(path);
    if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
        let g = Gguf::open_with_offload(path, device, offload)
            .map_err(|e| format!("bench: failed opening GGUF {}: {e}", path.display()))?;
        let mut file_bytes = g.shard_paths().fold(0u64, |acc, sp| {
            acc.saturating_add(fs::metadata(sp).map_or(0, |m| m.len()))
        });
        if file_bytes == 0 {
            file_bytes = fs::metadata(path).map_or(1, |m| m.len()).max(1);
        }
        let active_bytes = bench_share::compute_gguf_active_bytes(&g, file_bytes);
        let family = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
        let quant = g
            .get("general.file_type")
            .and_then(|v| v.as_u64())
            .and_then(doctor::gguf_file_type_name)
            .map(String::from)
            .or_else(|| g.tensors().first().map(|t| t.ty.name()))
            .unwrap_or_else(|| "UNKNOWN".into());
        let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("bench: failed loading GGUF tokenizer: {e}"))?;
        let model = g.load_model_with_offload(GgufLoadOptions::default(), offload)
            .map_err(|e| format!("bench: failed loading GGUF model: {e}"))?;
        let info = ModelInfo { model_name: slug, model_family: family, quant, format: "gguf".into(), file_bytes, active_bytes };
        Ok((model, tok, info, offload.mode.requires_streaming()))
    } else {
        let model = LlamaModel::load(path, device)
            .map_err(|e| format!("bench: failed loading model {}: {e}", path.display()))?;
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| format!("bench: failed loading tokenizer {}: {e}", path.display()))?;
        let file_bytes = preflight::estimate_weight_bytes_with(path, true).ok().filter(|&b| b > 0).unwrap_or(1);
        let info = ModelInfo {
            model_name: slug, model_family: "safetensors".into(), quant: "BF16".into(),
            format: "safetensors".into(), file_bytes, active_bytes: file_bytes,
        };
        Ok((model, tok, info, false))
    }
}

fn step_argmax(model: &LlamaModel, tokens: &[u32], cache: &mut rustymetal::nn::KvCache) -> Result<u32, String> {
    let bits = model
        .forward(tokens, cache, true)
        .and_then(|l| l.try_argmax(-1))
        .and_then(|a| a.to_bits())
        .map_err(|e| format!("bench: forward failed: {e}"))?;
    Ok(bits[0])
}

fn run_timing_phase(
    model: &LlamaModel,
    kv_cfg: KvCacheConfig,
    pp_tokens: usize,
    steps: usize,
    ctx_len: usize,
) -> Result<(f64, f64, Option<f64>, Option<f64>), String> {
    let max_prompt = if ctx_len >= 32768 { pp_tokens.max(ctx_len.saturating_sub(steps).max(1)) } else { pp_tokens };
    let est = model.kv_estimate(max_prompt, max_prompt.saturating_add(steps), &kv_cfg, rustymetal::kvcache::KvUse::PromptThenDecode);
    rustymetal::kvcache::check_memory(model.weight_bytes(), &est).map_err(|e| format!("bench: {e}"))?;
    let prompt_for = |n: usize| rustymetal::offload::cli::synthetic_prompt_tokens(n, model.config.vocab_size);

    let mut warm_cache = model.new_cache_with(kv_cfg).map_err(|e| format!("bench: cache init: {e}"))?;
    let _ = step_argmax(model, &prompt_for(8), &mut warm_cache)?;

    let pp_prompt = prompt_for(pp_tokens);
    let mut pp_secs = Vec::with_capacity(3);
    let mut hot_ttft_ms = 0.0f64;
    for _ in 0..3 {
        let mut cache = model.new_cache_with(kv_cfg).map_err(|e| format!("bench: prefill cache: {e}"))?;
        let t0 = Instant::now();
        let _ = step_argmax(model, &pp_prompt, &mut cache)?;
        let dt = t0.elapsed().as_secs_f64();
        pp_secs.push(dt);
        hot_ttft_ms = dt * 1000.0;
    }
    let prefill_tps = pp_tokens as f64 / median_f64(&mut pp_secs).max(1e-9);

    let mut dec_cache = model.new_cache_with(kv_cfg).map_err(|e| format!("bench: decode cache: {e}"))?;
    let mut cur = step_argmax(model, &prompt_for(16), &mut dec_cache)?;
    let mut step_secs = Vec::with_capacity(steps);
    for _ in 0..steps {
        let t0 = Instant::now();
        cur = step_argmax(model, &[cur], &mut dec_cache)?;
        step_secs.push(t0.elapsed().as_secs_f64());
    }
    let decode_tps = 1.0 / median_f64(&mut step_secs).max(1e-9);

    let decode_long_tps = if ctx_len >= 32768 {
        let mut long_kv = kv_cfg;
        long_kv.prefill_chunk = long_kv.prefill_chunk.or(Some(2048));
        let mut long_cache = model.new_cache_with(long_kv).map_err(|e| format!("bench: 32K cache: {e}"))?;
        let mut tok = step_argmax(model, &prompt_for(ctx_len.saturating_sub(steps).max(1)), &mut long_cache)?;
        let long_steps = steps.clamp(1, 32);
        let mut long_secs = Vec::with_capacity(long_steps);
        for _ in 0..long_steps {
            let t0 = Instant::now();
            tok = step_argmax(model, &[tok], &mut long_cache)?;
            long_secs.push(t0.elapsed().as_secs_f64());
        }
        Some(1.0 / median_f64(&mut long_secs).max(1e-9))
    } else {
        None
    };

    Ok((prefill_tps, decode_tps, decode_long_tps, Some(hot_ttft_ms)))
}

fn render_local_json(
    hw: &HardwareInfo, eng: &EngineInfo, model: &ModelInfo, metrics: &MetricsInfo,
    eval: Option<&EvalSummary>, card: &PublicScoreCard, offload_mode: OffloadMode,
) -> String {
    let f3 = |v: f64| {
        let s = format!("{v:.3}");
        let norm = if s == "-0.000" { "0.000" } else { s.as_str() };
        rustymetal::json::parse(norm).unwrap_or(Json::Null)
    };
    let opt_f3 = |v: Option<f64>| v.map_or(Json::Null, f3);
    let eval_json = eval.map_or(Json::Null, |ev| {
        let gates = ev.gates.iter().map(|g| Json::Object(vec![
            ("gate_id".into(), Json::String(g.gate_id.clone())),
            ("suite_version".into(), Json::String(g.suite_version.clone())),
            ("passed".into(), Json::from_u64(u64::from(g.passed))),
            ("tokens_generated".into(), Json::from_u64(u64::from(g.tokens_generated))),
            ("elapsed_ms".into(), f3(g.elapsed_ms)),
            ("output_sha256".into(), Json::String(g.output_sha256.clone())),
        ])).collect();
        Json::Object(vec![
            ("suite_version".into(), Json::String(ev.suite_version.clone())),
            ("passed".into(), Json::from_u64(u64::from(ev.passed))),
            ("total".into(), Json::from_u64(u64::from(ev.total))),
            ("eval_sha256".into(), Json::String(ev.eval_sha256.clone())),
            ("gates".into(), Json::Array(gates)),
        ])
    });
    Json::Object(vec![
        ("scorecard".into(), scorecard::to_json(card)),
        ("hardware".into(), Json::Object(vec![
            ("chip".into(), Json::String(hw.chip.clone())),
            ("model_id".into(), Json::String(hw.model_id.clone())),
            ("ram_gb".into(), Json::from_u64(hw.ram_gb)),
            ("macos_version".into(), Json::String(hw.macos_version.clone())),
            ("gpu_cores".into(), Json::from_u64(hw.gpu_cores)),
        ])),
        ("engine".into(), Json::Object(vec![
            ("rustymetal_version".into(), Json::String(eng.rustymetal_version.clone())),
            ("git_sha".into(), Json::String(eng.git_sha.clone())),
            ("exec_mode".into(), Json::String(eng.exec_mode.clone())),
            ("kv_quant".into(), Json::String(eng.kv_quant.clone())),
            ("spec_mode".into(), Json::String(eng.spec_mode.clone())),
            ("offload_mode".into(), Json::String(offload_mode.as_str().into())),
        ])),
        ("model".into(), Json::Object(vec![
            ("model_name".into(), Json::String(model.model_name.clone())),
            ("model_family".into(), Json::String(model.model_family.clone())),
            ("quant".into(), Json::String(model.quant.clone())),
            ("format".into(), Json::String(model.format.clone())),
            ("file_bytes".into(), Json::from_u64(model.file_bytes)),
            ("active_bytes".into(), Json::from_u64(model.active_bytes)),
        ])),
        ("metrics".into(), Json::Object(vec![
            ("prefill_tps".into(), f3(metrics.prefill_tps)),
            ("decode_tps".into(), f3(metrics.decode_tps)),
            ("decode_long_tps".into(), opt_f3(metrics.decode_long_tps)),
            ("ctx_len".into(), Json::from_u64(metrics.ctx_len)),
            ("hot_ttft_ms".into(), opt_f3(metrics.hot_ttft_ms)),
            ("peak_rss_mb".into(), f3(metrics.peak_rss_mb)),
            ("swap_mb".into(), f3(metrics.swap_mb)),
        ])),
        ("eval".into(), eval_json),
    ]).to_json()
}

fn render_telemetry_text(
    hw: &HardwareInfo, eng: &EngineInfo, model: &ModelInfo, metrics: &MetricsInfo, eval: Option<&EvalSummary>,
) -> String {
    let long_s = metrics.decode_long_tps.map_or_else(|| "N/A".into(), |v| format!("{v:.2} tok/s"));
    let ttft_s = metrics.hot_ttft_ms.map_or_else(|| "N/A".into(), |v| format!("{v:.1} ms"));
    let mut out = format!(
        "Raw Telemetry ({}, {} GB RAM, macOS {}):\n  model:      {} ({}, {}, {:.2} GB file / {:.2} GB active)\n  engine:     rustymetal {} ({}) | exec={} | kv_quant={} | spec={}\n  throughput: pp {:.1} tok/s | tg {:.2} tok/s | long-ctx {long_s} | hot-ttft {ttft_s}\n  memory:     peak phys_footprint {:.1} MiB | swap {:.1} MiB | ctx {}\n",
        hw.chip, hw.ram_gb, hw.macos_version,
        model.model_name, model.model_family, model.quant, model.file_bytes as f64 / 1e9, model.active_bytes as f64 / 1e9,
        eng.rustymetal_version, &eng.git_sha[..eng.git_sha.len().min(12)], eng.exec_mode, eng.kv_quant, eng.spec_mode,
        metrics.prefill_tps, metrics.decode_tps, metrics.peak_rss_mb, metrics.swap_mb, metrics.ctx_len,
    );
    if let Some(ev) = eval {
        out.push_str(&format!("  eval-v1:    {}/{} passed (ExecMode::Exact) | eval_sha256={}\n", ev.passed, ev.total, ev.eval_sha256));
        for g in &ev.gates {
            let v = if g.passed == 1 { "PASS" } else { "FAIL" };
            out.push_str(&format!("    - {:<10} {v} ({} tok, {:.1} ms, sha={}..)\n", g.gate_id, g.tokens_generated, g.elapsed_ms, &g.output_sha256[..12]));
        }
    }
    out
}

fn render_telemetry_markdown(
    hw: &HardwareInfo, eng: &EngineInfo, model: &ModelInfo, metrics: &MetricsInfo, eval: Option<&EvalSummary>,
) -> String {
    let long_s = metrics.decode_long_tps.map_or_else(|| "N/A".into(), |v| format!("{v:.2} tok/s"));
    let eval_s = eval.map_or_else(|| "not run".into(), |ev| format!("{}/{} (`{}`)", ev.passed, ev.total, &ev.eval_sha256[..16]));
    format!(
        "\n#### Raw Telemetry\n\n| Field | Value |\n|---|---|\n| Hardware | {} ({} GB, macOS {}) |\n| Model | `{}` ({}, {:.2} GB / {:.2} GB active) |\n| Mode | `{}` (kv_quant=`{}`, ctx `{}`) |\n| Prefill / Decode / 32K | {:.1} tok/s / {:.2} tok/s / {long_s} |\n| Footprint / Swap | {:.1} MiB / {:.1} MiB |\n| eval-v1 (Exact) | {eval_s} |\n",
        hw.chip, hw.ram_gb, hw.macos_version, model.model_name, model.quant,
        model.file_bytes as f64 / 1e9, model.active_bytes as f64 / 1e9,
        eng.exec_mode, eng.kv_quant, metrics.ctx_len, metrics.prefill_tps, metrics.decode_tps,
        metrics.peak_rss_mb, metrics.swap_mb,
    )
}

fn handle_share(
    cfg: &BenchArgs, hw: &HardwareInfo, eng: &EngineInfo, model: &ModelInfo,
    metrics: &MetricsInfo, eval: Option<&EvalSummary>,
) {
    let Some(ev) = eval else { fail_code("bench: --share requires --eval", 2) };
    let sub = LbSubmission {
        schema_version: SCHEMA_VERSION.into(), client_ts: unix_secs(),
        provenance_tier: PROVENANCE_COMMUNITY_CLI.into(),
        hardware: hw.clone(), engine: eng.clone(), model: model.clone(), metrics: metrics.clone(),
        eval_suite_version: EVAL_SUITE_VERSION.into(), eval_gates: ev.gates.clone(),
    };
    bench_share::check_submission_pii(&sub).unwrap_or_else(|e| fail_code(&e, 1));
    let signed = bench_share::build_signed_submission(&sub).unwrap_or_else(|e| fail_code(&e, 1));
    if cfg.dry_run {
        println!("{}", signed.wire_json);
        return;
    }
    let auto_yes = bench_share::check_share_confirmation(io::stdin().is_terminal(), cfg.assume_yes)
        .unwrap_or_else(|e| fail_code(e.message(), e.exit_code()));
    if !auto_yes {
        eprintln!("Share payload preview ({} bytes, payload_sha256={}):\n{}", signed.wire_json.len(), signed.payload_sha256, signed.wire_json);
        eprint!("Submit to {DEFAULT_SHARE_URL}? [y/N]: ");
        let _ = io::stderr().flush();
        let mut ans = String::new();
        let _ = io::stdin().read_line(&mut ans);
        if !ans.trim().eq_ignore_ascii_case("y") && !ans.trim().eq_ignore_ascii_case("yes") {
            eprintln!("bench: share cancelled");
            return;
        }
    }
    let (status, body) = bench_share::submit_signed_payload(DEFAULT_SHARE_URL, &signed.wire_json)
        .unwrap_or_else(|e| fail_code(e.message(), e.exit_code()));
    if status == 200 || status == 201 {
        println!("bench: shared (HTTP {status}): {body}");
    } else {
        fail_code(&bench_share::format_share_http_error(status, &body), 1);
    }
}

fn apply_bench_tune_profile(
    profile_path: Option<&Path>,
    model_path: &Path,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> Result<(T1ThresholdsGuard, T1Thresholds, Option<String>), String> {
    let res = resolve_checkpoint_tune_profile(
        profile_path, model_path, ServeProfile::Auto, exec_mode, cpu, no_tune_profile,
    );
    let warn = if res.bypassed { None } else { res.notice };
    let guard = T1ThresholdsGuard::new(res.t1_thresholds)
        .map_err(|e| format!("bench: invalid T1 thresholds: {e}"))?;
    Ok((guard, res.t1_thresholds, warn))
}

pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let cfg = parse_args(args);
    if let Err(msg) = rustymetal::offload::cli::validate_cli_combinations(&cfg.offload, false, cfg.cpu) {
        fail_code(&msg, 2);
    }
    let max_prompt = if cfg.ctx_len >= 32768 { cfg.pp_tokens.max(cfg.ctx_len.saturating_sub(cfg.steps).max(1)) } else { cfg.pp_tokens };
    if let Err(msg) = rustymetal::offload::cli::check_exact_prompt_len("bench", max_prompt, cfg.exact || cfg.cpu, cfg.allow_slow_exact) {
        fail_code(&msg, 2);
    }
    if cfg.share && !cfg.run_eval {
        fail_code("bench: --share requires --eval", 2);
    }
    if cfg.share && !cfg.dry_run
        && let Err(e) = bench_share::check_share_confirmation(io::stdin().is_terminal(), cfg.assume_yes)
    {
        fail_code(e.message(), e.exit_code());
    }

    let resolved_cfg = config::load_resolved(&CliOverrides {
        models_dir: cfg.models_dir.clone(),
        ..CliOverrides::default()
    }).unwrap_or_else(|e| fail_code(&e, 1));
    let query = cfg.model.as_deref().or(resolved_cfg.default_model.as_deref())
        .unwrap_or_else(|| fail_code("bench: missing <model> (pass path/slug or set default_model)", 2));

    let facts = preflight::probe();
    let model_path = match models::resolve_local_model(query, &resolved_cfg.models_dir, &facts) {
        Some(local) => local.path,
        None if Path::new(query).exists() => PathBuf::from(query),
        None => fail_code(&format!("bench: model {query:?} not found"), 1),
    };

    let swap_before = host::swap_usage().map_or(0, |s| s.used_bytes);
    let device = if cfg.cpu { Device::Cpu } else { Device::Gpu };
    let (mut model, tok, model_info, ssd_overflow) =
        load_model_and_meta(&model_path, device, &cfg.offload).unwrap_or_else(|e| fail_code(&e, 1));
    model.exec_mode = if cfg.exact || cfg.cpu { ExecMode::Exact } else { ExecMode::Fast };
    model.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(cfg.attn, model.exec_mode, &model, &cfg.kv);
    let prof_path = default_tune_profile_path();
    let (t1_guard, _, tune_warn) = apply_bench_tune_profile(
        prof_path.as_deref(), &model_path, model.exec_mode, cfg.cpu, cfg.no_tune_profile,
    ).unwrap_or_else(|e| fail_code(&e, 1));
    if let Some(msg) = tune_warn {
        eprintln!("{msg}");
    }

    let kv_cfg = rustymetal::offload::cli::resolve_kv_at_load(
        "bench", &model,
        cfg.kv,
        Some(&model_path), cfg.ctx_len.max(cfg.pp_tokens.saturating_add(cfg.steps)), 1, cfg.kv_tq4_protect_explicit,
    ).unwrap_or_else(|e| fail_code(&e.to_string(), 1));
    let mut resolved_kv_label = rustymetal::kvcache::kv_quant_name(kv_cfg.quant);
    if let Some(sparse) = kv_cfg.dyadic_sparse {
        resolved_kv_label.push_str(&format!("+sparse(k={})", sparse.top_k));
    }
    let (prefill_tps, decode_tps, decode_long_tps, hot_ttft_ms) =
        run_timing_phase(&model, kv_cfg, cfg.pp_tokens, cfg.steps, cfg.ctx_len)
            .unwrap_or_else(|e| fail_code(&e, 1));

    // Strictly use Darwin `phys_footprint` (NEVER `resident_size`).
    let peak_rss_mb = host::self_vm_footprint()
        .map_or(0.0, |vm| vm.peak_phys_footprint.unwrap_or(vm.phys_footprint) as f64 / (1024.0 * 1024.0));
    let swap_after = host::swap_usage().map_or(swap_before, |s| s.used_bytes);
    let swap_mb = swap_after.saturating_sub(swap_before) as f64 / (1024.0 * 1024.0);

    // Eval phase ALWAYS runs in `ExecMode::Exact` + `AttnImpl::Exact` + `MatmulImpl::Exact`
    // (sequential batch=1, tq=1, mtp=0).
    drop(t1_guard);
    let eval_summary = if cfg.run_eval {
        let _exact_t1 = T1ThresholdsGuard::new(T1Thresholds::DEFAULT)
            .unwrap_or_else(|e| fail_code(&format!("bench: T1 guard: {e}"), 1));
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Exact;
        model.matmul_impl = MatmulImpl::Exact;
        Some(eval_gates::run_eval_v1(&model, &tok, cfg.ctx_len).unwrap_or_else(|e| fail_code(&e, 1)))
    } else {
        None
    };

    let hw = probe_hardware();
    let eng = EngineInfo {
        rustymetal_version: env!("CARGO_PKG_VERSION").into(),
        git_sha: env!("RUSTYMETAL_GIT_SHA").into(),
        exec_mode: cfg.exec_label.into(),
        kv_quant: resolved_kv_label,
        spec_mode: "none".into(),
    };
    let metrics = MetricsInfo {
        decode_tps, decode_long_tps, prefill_tps, ctx_len: cfg.ctx_len as u64,
        hot_ttft_ms, peak_rss_mb, swap_mb, llama_cpp_ratio: None,
    };
    let card = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: model_info.file_bytes, prefill_tps: metrics.prefill_tps, decode_tps: metrics.decode_tps,
        decode_long_tps: metrics.decode_long_tps, ctx_len: cfg.ctx_len, swap_mb: metrics.swap_mb,
        kv_quant: &eng.kv_quant, spec_mode: &eng.spec_mode, ssd_overflow,
    }).unwrap_or_else(|e| fail_code(&e, 1));

    if cfg.share && cfg.dry_run {
        handle_share(&cfg, &hw, &eng, &model_info, &metrics, eval_summary.as_ref());
        return;
    }

    let no_color = std::env::var_os("NO_COLOR").is_some();
    let is_tty = io::stdout().is_terminal();
    if cfg.as_json {
        println!("{}", render_local_json(&hw, &eng, &model_info, &metrics, eval_summary.as_ref(), &card, cfg.offload.mode));
    } else if cfg.as_markdown {
        print!("{}", scorecard::render_markdown(&card, &model_info.model_name));
        print!("{}", render_telemetry_markdown(&hw, &eng, &model_info, &metrics, eval_summary.as_ref()));
    } else {
        print!("{}", scorecard::render_terminal(&card, &model_info.model_name, !no_color && is_tty, no_color || !is_tty));
        print!("{}", render_telemetry_text(&hw, &eng, &model_info, &metrics, eval_summary.as_ref()));
    }

    if cfg.share {
        handle_share(&cfg, &hw, &eng, &model_info, &metrics, eval_summary.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_file_type_lookup_maps_presets_before_tensor_fallback() {
        assert_eq!(doctor::gguf_file_type_name(15), Some("Q4_K_M"));
        assert_eq!(doctor::gguf_file_type_name(17), Some("Q5_K_M"));
        assert_eq!(doctor::gguf_file_type_name(18), Some("Q6_K"));
        assert_eq!(doctor::gguf_file_type_name(0), Some("F32"));
        assert_eq!(doctor::gguf_file_type_name(36), Some("TQ1_0"));
        assert_eq!(doctor::gguf_file_type_name(37), Some("TQ2_0"));
        assert_eq!(doctor::gguf_file_type_name(38), Some("MXFP4_MOE"));
        assert_eq!(doctor::gguf_file_type_name(39), Some("NVFP4"));
        assert_eq!(doctor::gguf_file_type_name(999), None);
    }

    #[test]
    fn bench_parse_args_defaults_attn_auto_and_parses_overrides() {
        let d = parse_args(vec!["model.gguf".into()]);
        assert_eq!(d.attn, None);
        assert!(!d.exact && !d.cpu && !d.no_tune_profile);
        assert_eq!(parse_args(vec!["--attn=auto".into(), "m".into()]).attn, None);
        assert_eq!(parse_args(vec!["--attn".into(), "flash".into(), "m".into()]).attn, Some(AttnImpl::Flash));
        assert_eq!(parse_args(vec!["--attn=exact".into(), "m".into()]).attn, Some(AttnImpl::Exact));
        let ex = parse_args(vec!["--exact".into(), "m".into()]);
        assert!(ex.exact && ex.attn.is_none());
    }

    #[test]
    fn bench_tune_profile_applies_in_fast_and_skips_on_escape_hatches() {
        use crate::cli::tune::profile_io::{ServeKnobs, TuneProfileEntry, write_tune_profile_atomic};
        use rustymetal::gguf::GgmlType;
        use rustymetal::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

        let dir = std::env::temp_dir().join(format!("rmx-bench-tune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // Minimal header-only GGUF so `ModelByteInventory::from_path` succeeds without weights.
        let model_path = dir.join("tiny.gguf");
        let md = [
            ("general.architecture".to_string(), rustymetal::gguf::Value::String("llama".into())),
            ("llama.block_count".into(), rustymetal::gguf::Value::U32(1)),
            ("llama.embedding_length".into(), rustymetal::gguf::Value::U32(64)),
            ("llama.attention.head_count".into(), rustymetal::gguf::Value::U32(2)),
            ("llama.attention.head_count_kv".into(), rustymetal::gguf::Value::U32(1)),
        ];
        let spec = rustymetal::gguf_write::TensorSpec {
            name: "token_embd.weight".into(),
            ty: GgmlType::F32,
            dims: vec![1],
        };
        let mut w = rustymetal::gguf_write::GgufWriter::new(fs::File::create(&model_path).unwrap(), &md, vec![spec]).unwrap();
        w.write_tensor(&1.0f32.to_le_bytes()).unwrap();
        w.finish().unwrap();

        let inv = ModelByteInventory::from_path(&model_path).unwrap();
        let custom = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
        let prof_path = dir.join("tune_profile.json");
        write_tune_profile_atomic(&prof_path, &TuneProfileEntry {
            key: current_tune_profile_key(&inv, ServeProfile::Auto),
            t1_thresholds: custom,
            serve_knobs: ServeKnobs::default(),
            updated_unix_secs: 1,
        }).unwrap();

        {
            let (_guard, got, warn) = apply_bench_tune_profile(Some(&prof_path), &model_path, ExecMode::Fast, false, false).unwrap();
            assert_eq!(got, custom);
            assert_eq!(rustymetal::active_t1_thresholds(), custom);
            assert!(warn.is_none());
        }
        // Dropping the guard must restore DEFAULT without mutating process-global state.
        assert_eq!(rustymetal::active_t1_thresholds(), T1Thresholds::DEFAULT);
        // Escape hatches (`--no-tune-profile`, `--exact`/`--t2`, `--cpu`) force DEFAULT.
        for (mode, cpu, no_prof) in [
            (ExecMode::Fast, false, true),
            (ExecMode::Exact, false, false),
            (ExecMode::Fast, true, false),
        ] {
            let (_guard, got, warn) = apply_bench_tune_profile(Some(&prof_path), &model_path, mode, cpu, no_prof).unwrap();
            assert_eq!(got, T1Thresholds::DEFAULT);
            assert_eq!(rustymetal::active_t1_thresholds(), T1Thresholds::DEFAULT);
            assert!(warn.is_none());
        }
        rustymetal::reset_active_t1_thresholds();
        let _ = fs::remove_dir_all(&dir);
    }
}
