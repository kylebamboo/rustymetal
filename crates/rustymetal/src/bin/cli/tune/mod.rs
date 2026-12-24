//! Explicit opt-in `rustymetal tune --model <path>` bounded coordinate hill-climber.
//!
//! Tunes ONLY over the closed `make test` + `fpcheck`-covered `T1Thresholds` and `serve` knob
//! sets using paired complete-triplet `A-B-A` bootstrap (`>= 6` triplets, `1024` resamples,
//! fixed seed, both `2.5th` percentile ratio bounds `> 1.0`, secondary metric `<= 3%`, control
//! drift `<= 3%`, thermal/power stability, held-out triplet recheck) plus fail-closed quality
//! and memory gates (`<= 0.025`-nat first greedy divergence in T0 `f64`, zero shingle loops,
//! 3-depth passkey, 1s wired/`phys_footprint`/Metal allocation watchdog).
//!
//! Atomically persists `$XDG_CACHE_HOME/rustymetal/tune_profile.json` (`schema_version: 1`,
//! keyed by `(chip_name, macos_build, rustymetal_git_sha, model_arch)`) and appends every
//! candidate evaluation to `ledger.jsonl`.
//!
//! `--exact`/`--t2` and `--cpu` are refused (exit `2`: Tier T2 schedule is fixed);
//! `--no-tune-profile` ignores existing `tune_profile.json`, seeds from `T1Thresholds::DEFAULT`,
//! and proceeds with tuning.

pub mod gates;
pub mod profile_io;
pub mod runner;
pub mod stats;

#[cfg(test)]
mod tests;

use crate::cli::config::{self, CliOverrides};
use crate::cli::models;
use gates::format_rejection;
use profile_io::{
    LedgerEntry, ServeKnobs, TuneProfileEntry, append_ledger_entry, default_ledger_path,
    validate_output_paths, write_tune_profile_atomic,
};
use runner::{
    LiveModelEvaluator, compute_roofline_seed, is_gguf_model_path, probe_host_facts,
    serve_knobs_from_roofline,
};
use rustymetal::preflight::autotune::{
    PREFILL_CHUNK_BUCKETS, ServeProfile, TuneProfileKey, current_tune_profile_key,
    default_tune_profile_path,
};
use rustymetal::{T1Thresholds, reset_active_t1_thresholds};
use stats::{
    AbaBootstrapConfig, AbaDecision, DEFAULT_BOOTSTRAP_SEED, EnvSnapshot, HELD_OUT_TRIPLETS,
    MIN_TRIPLETS, TripletSample, evaluate_aba_triplets, evaluate_held_out_triplets,
};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Closed candidate sets for Tier T1 dispatch thresholds (strictly inside `eval/t1_thresholds.rs`
/// tested bounds; `slc_strip_budget_mib` stays locked at `0`).
pub const T1_GEMM_MIN_M_CANDIDATES: [u32; 4] = [5, 8, 12, 16];
pub const T1_GEMM_MM64_MIN_M_CANDIDATES: [u32; 4] = [24, 32, 48, 64];
pub const T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES: [usize; 4] = [24, 32, 48, 64];
pub const FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES: [usize; 3] = [128, 256, 512];

/// Closed candidate sets for opt-in `serve` knobs.
pub const SPEC_K_CANDIDATES: [usize; 5] = [0, 1, 2, 3, 4];
pub const KV_QUANT_CANDIDATES: [&str; 2] = ["none", "tq4"];
pub const SLOTS_CANDIDATES: [usize; 3] = [1, 2, 4];
pub const PREFILL_CHUNK_CANDIDATES: [usize; 5] = PREFILL_CHUNK_BUCKETS;
#[cfg(test)]
pub const PROFILE_CANDIDATES: [&str; 6] = ServeProfile::ALL_NAMES;
pub const PRUNED_DRAFT_HEAD_CANDIDATES: [&str; 4] = ["off", "256", "512", "auto"];

const USAGE: &str = "usage: tune --model <PATH|NAME> [OPTIONS]";
pub const TUNE_EXACT_REFUSAL: &str = "tune: cannot tune under --exact, --t2, or --cpu (Tier T2 schedule is fixed)";
pub const TUNE_DUP_MODEL_REFUSAL: &str = "tune: duplicate model (pass either positional <model> or a single -m/--model)";
pub const NO_TUNE_PROFILE_NOTE: &str = "tune: ignoring existing tune_profile.json; seeding from static T1 defaults";

const HELP: &str = "\
rustymetal tune — Opt-in bounded T1 & serve knob hill-climber with A-B-A bootstrap and safety gates

usage:
  rustymetal tune --model <PATH|NAME> [options]

options:
  -m, --model <PATH|NAME>    Model path, local name, or catalog slug (required)
  --ctx, --ctx-size <N>      Context length for tuning & 3-depth passkey (default: 4096)
  --steps <N>                Decode steps per A-B-A arm (default: 32)
  --triplets <N>             Complete A-B-A triplets per lever (default: 6; min 6)
  --seed <U64>               Deterministic bootstrap PRNG seed
  --profile <NAME>           Initial workload profile: auto|interactive|code|desktop|team|batch (default: auto)
  --out <PATH>               Override tune_profile.json output path (default: $XDG_CACHE_HOME/rustymetal/tune_profile.json)
  --ledger <PATH>            Override ledger.jsonl path (default: sibling of --out)
  --allow-battery            Allow tuning while on battery power (default: AC required)
  --no-tune-profile          Ignore existing tune_profile.json, seed from static T1 defaults, and tune
  --exact, --t2              Refused (exit 2): Tier T2 schedule is fixed and cannot be tuned
  --cpu                      Refused (exit 2): CPU mode implies --exact (Tier T2 schedule is fixed)
  --dry-run                  Print resolved closed search space & roofline seed without running GPU probes
  --json                     Emit summary JSON to stdout
  --models-dir <DIR>         Override local models directory
  -h, --help                 Print this help and exit";

/// Combined Tier T1 thresholds and `serve` knob configuration evaluated by the hill-climber.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TuneConfig {
    pub t1: T1Thresholds,
    pub serve: ServeKnobs,
}

/// Capabilities/bounds constraining which serve knobs are legal for a specific model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModelKnobBounds {
    pub has_mtp: bool,
    pub has_rmvf_table: bool,
    pub is_mla: bool,
    pub is_gguf: bool,
    pub max_slots: usize,
}

impl Default for ModelKnobBounds {
    fn default() -> Self {
        Self { has_mtp: false, has_rmvf_table: false, is_mla: false, is_gguf: false, max_slots: 4 }
    }
}

/// One single-lever candidate step in the closed search space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeverCandidate {
    pub lever: &'static str,
    pub value_label: String,
    pub config: TuneConfig,
}

/// Generate all legal one-lever-at-a-time candidate moves from `current` inside the closed set.
pub fn closed_lever_candidates(
    current: &TuneConfig,
    bounds: ModelKnobBounds,
) -> Vec<LeverCandidate> {
    let mut out = Vec::new();
    // On GGUF models, rows M > 7 always take fused T1 GEMM (`T1_GGUF_QMV_MAX_M = 7`), so
    // `t1_gemm_min_m` values >= 8 are dispatch-equivalent; omit 12 and 16 to avoid noise promotion.
    let gemm_min_m_cands: &[u32] = if bounds.is_gguf { &[5, 8] } else { &T1_GEMM_MIN_M_CANDIDATES };
    for &v in gemm_min_m_cands {
        if v != current.t1.t1_gemm_min_m {
            let mut next = current.clone();
            next.t1.t1_gemm_min_m = v;
            out.push(LeverCandidate {
                lever: "t1_gemm_min_m",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &T1_GEMM_MM64_MIN_M_CANDIDATES {
        if v != current.t1.t1_gemm_mm64_min_m {
            let mut next = current.clone();
            next.t1.t1_gemm_mm64_min_m = v;
            out.push(LeverCandidate {
                lever: "t1_gemm_mm64_min_m",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES {
        if v != current.t1.t1_gguf_act_mm64_min_rows {
            let mut next = current.clone();
            next.t1.t1_gguf_act_mm64_min_rows = v;
            out.push(LeverCandidate {
                lever: "t1_gguf_act_mm64_min_rows",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES {
        if v != current.t1.flash_decode_splitk_target_tgs {
            let mut next = current.clone();
            next.t1.flash_decode_splitk_target_tgs = v;
            out.push(LeverCandidate {
                lever: "flash_decode_splitk_target_tgs",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    if bounds.has_mtp {
        for &v in &SPEC_K_CANDIDATES {
            if v != current.serve.spec_k && !(v > 0 && current.serve.kv_quant == "tq4") {
                let mut next = current.clone();
                next.serve.spec_k = v;
                out.push(LeverCandidate {
                    lever: "spec_k",
                    value_label: v.to_string(),
                    config: next,
                });
            }
        }
    }
    for &v in &KV_QUANT_CANDIDATES {
        let tq4_forbidden = v == "tq4" && (bounds.is_mla || bounds.has_mtp || current.serve.spec_k > 0);
        if v != current.serve.kv_quant && !tq4_forbidden {
            let mut next = current.clone();
            next.serve.kv_quant = v.into();
            out.push(LeverCandidate {
                lever: "kv_quant",
                value_label: v.into(),
                config: next,
            });
        }
    }
    for &v in &SLOTS_CANDIDATES {
        if v != current.serve.slots && v <= bounds.max_slots.max(1) {
            let mut next = current.clone();
            next.serve.slots = v;
            out.push(LeverCandidate {
                lever: "slots",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &PREFILL_CHUNK_CANDIDATES {
        if v != current.serve.prefill_chunk {
            let mut next = current.clone();
            next.serve.prefill_chunk = v;
            out.push(LeverCandidate {
                lever: "prefill_chunk",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    if bounds.has_mtp && bounds.has_rmvf_table && current.serve.spec_k > 0 {
        for &v in &PRUNED_DRAFT_HEAD_CANDIDATES {
            if v != current.serve.pruned_draft_head {
                let mut next = current.clone();
                next.serve.pruned_draft_head = v.into();
                out.push(LeverCandidate {
                    lever: "pruned_draft_head",
                    value_label: v.into(),
                    config: next,
                });
            }
        }
    }
    out
}

/// Trait abstracting staged live GPU evaluation (`A-B-A` -> held-out -> quality/watchdog gates)
/// so losing candidates stop after `A-B-A` and unit tests remain 100% deterministic.
pub trait LeverEvaluator {
    /// Fail closed before running arms if a candidate lever is not wired in this evaluator.
    fn check_lever_wired(&self, _lever: &str) -> Result<(), String> {
        Ok(())
    }

    fn eval_aba(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        n_triplets: usize,
        nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String>;

    fn eval_held_out(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        n_held_out: usize,
        nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String>;

    fn eval_quality_gates(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        nonce_base: u64,
    ) -> Result<Option<(&'static str, String)>, String>;
}

/// Summary produced by [`run_hill_climb`].
#[derive(Clone, Debug)]
pub struct HillClimbOutcome {
    pub final_config: TuneConfig,
    pub accepted_levers: Vec<String>,
    pub rejected_messages: Vec<String>,
    pub evaluated_count: usize,
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Run the one-lever-at-a-time bounded coordinate hill-climber with `A-B-A` bootstrap,
/// held-out triplet recheck, quality/watchdog gates, and `ledger.jsonl` logging.
#[allow(clippy::too_many_arguments)]
pub fn run_hill_climb<E: LeverEvaluator>(
    evaluator: &mut E,
    initial: TuneConfig,
    bounds: ModelKnobBounds,
    key: &TuneProfileKey,
    boot_cfg: &AbaBootstrapConfig,
    ledger_path: &Path,
    command_str: &str,
) -> Result<HillClimbOutcome, String> {
    initial.t1.validate().map_err(|e| e.to_string())?;
    let mut current = initial;
    let mut accepted_levers = Vec::new();
    let mut rejected_messages = Vec::new();
    let mut evaluated_count = 0usize;

    let lever_order: [&str; 9] = [
        "t1_gemm_min_m",
        "t1_gemm_mm64_min_m",
        "t1_gguf_act_mm64_min_rows",
        "flash_decode_splitk_target_tgs",
        "spec_k",
        "kv_quant",
        "slots",
        "prefill_chunk",
        "pruned_draft_head",
    ];

    for lever_name in lever_order {
        let candidates: Vec<LeverCandidate> = closed_lever_candidates(&current, bounds)
            .into_iter()
            .filter(|c| c.lever == lever_name)
            .collect();
        for cand in candidates {
            evaluated_count += 1;
            let nonce_base = (evaluated_count as u64).wrapping_mul(100_000);
            let lever_id = format!("{}={}", cand.lever, cand.value_label);

            let mut reject = |gate: &str,
                              detail: String,
                              ci1: Option<f64>,
                              ci2: Option<f64>,
                              sec1: Option<f64>,
                              sec2: Option<f64>,
                              env_snap: EnvSnapshot,
                              inval: usize|
             -> Result<(), String> {
                let msg = format_rejection(&lever_id, gate, &detail);
                let rec = LedgerEntry {
                    ts_unix_secs: unix_secs(),
                    key: key.clone(),
                    lever: cand.lever.into(),
                    candidate: cand.value_label.clone(),
                    accepted: false,
                    gate: Some(gate.into()),
                    detail,
                    message: Some(msg.clone()),
                    primary_ci_lo_a1: ci1,
                    primary_ci_lo_a2: ci2,
                    secondary_ratio_a1: sec1,
                    secondary_ratio_a2: sec2,
                    thermal_state: env_snap.thermal.map(|t| t.as_str().into()),
                    power_source: env_snap.power.map(|p| p.as_str().into()),
                    invalidations: inval,
                    command: command_str.into(),
                };
                append_ledger_entry(ledger_path, &rec)?;
                rejected_messages.push(msg);
                Ok(())
            };

            if let Err(e) = cand.config.t1.validate() {
                reject("bounds", e.to_string(), None, None, None, None, EnvSnapshot::capture(), 0)?;
                continue;
            }
            if let Err(detail) = evaluator.check_lever_wired(cand.lever) {
                reject(
                    "unwired_live_harness",
                    detail,
                    None,
                    None,
                    None,
                    None,
                    EnvSnapshot::capture(),
                    0,
                )?;
                continue;
            }

            let (triplets, wd_aba) =
                evaluator.eval_aba(&current, &cand.config, boot_cfg.min_triplets, nonce_base)?;
            let env_snap = triplets.last().map_or_else(EnvSnapshot::capture, |t| t.env_end);
            if let Some(detail) = wd_aba {
                reject("watchdog", detail, None, None, None, None, env_snap, 0)?;
                continue;
            }
            let stats = match evaluate_aba_triplets(&triplets, boot_cfg) {
                AbaDecision::Accepted(s) => s,
                AbaDecision::Rejected { gate, detail, stats: s } => {
                    reject(
                        gate,
                        detail,
                        Some(s.primary_ci_lo_a1),
                        Some(s.primary_ci_lo_a2),
                        Some(s.secondary_ratio_a1),
                        Some(s.secondary_ratio_a2),
                        env_snap,
                        s.invalidated_control_drift + s.invalidated_env_drift,
                    )?;
                    continue;
                }
            };

            let (held_out, wd_ho) =
                evaluator.eval_held_out(&current, &cand.config, HELD_OUT_TRIPLETS, nonce_base)?;
            let env_ho = held_out.last().map_or(env_snap, |t| t.env_end);
            if let Some(detail) = wd_ho {
                reject(
                    "watchdog",
                    detail,
                    Some(stats.primary_ci_lo_a1),
                    Some(stats.primary_ci_lo_a2),
                    Some(stats.secondary_ratio_a1),
                    Some(stats.secondary_ratio_a2),
                    env_ho,
                    stats.invalidated_control_drift + stats.invalidated_env_drift,
                )?;
                continue;
            }
            if let Err((gate, detail)) = evaluate_held_out_triplets(&held_out, boot_cfg) {
                reject(
                    gate,
                    detail,
                    Some(stats.primary_ci_lo_a1),
                    Some(stats.primary_ci_lo_a2),
                    Some(stats.secondary_ratio_a1),
                    Some(stats.secondary_ratio_a2),
                    env_ho,
                    stats.invalidated_control_drift + stats.invalidated_env_drift,
                )?;
                continue;
            }

            if let Some((gate, detail)) =
                evaluator.eval_quality_gates(&current, &cand.config, nonce_base)?
            {
                reject(
                    gate,
                    detail,
                    Some(stats.primary_ci_lo_a1),
                    Some(stats.primary_ci_lo_a2),
                    Some(stats.secondary_ratio_a1),
                    Some(stats.secondary_ratio_a2),
                    env_ho,
                    stats.invalidated_control_drift + stats.invalidated_env_drift,
                )?;
                continue;
            }

            current = cand.config;
            accepted_levers.push(lever_id);
            let rec = LedgerEntry {
                ts_unix_secs: unix_secs(),
                key: key.clone(),
                lever: cand.lever.into(),
                candidate: cand.value_label,
                accepted: true,
                gate: None,
                detail: format!(
                    "ci_lo=({:.4},{:.4}) sec=({:.4},{:.4})",
                    stats.primary_ci_lo_a1,
                    stats.primary_ci_lo_a2,
                    stats.secondary_ratio_a1,
                    stats.secondary_ratio_a2
                ),
                message: None,
                primary_ci_lo_a1: Some(stats.primary_ci_lo_a1),
                primary_ci_lo_a2: Some(stats.primary_ci_lo_a2),
                secondary_ratio_a1: Some(stats.secondary_ratio_a1),
                secondary_ratio_a2: Some(stats.secondary_ratio_a2),
                thermal_state: env_ho.thermal.map(|t| t.as_str().into()),
                power_source: env_ho.power.map(|p| p.as_str().into()),
                invalidations: stats.invalidated_control_drift + stats.invalidated_env_drift,
                command: command_str.into(),
            };
            append_ledger_entry(ledger_path, &rec)?;
        }
    }

    Ok(HillClimbOutcome {
        final_config: current,
        accepted_levers,
        rejected_messages,
        evaluated_count,
    })
}

/// Parsed CLI options for `rustymetal tune`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TuneArgs {
    pub model: Option<String>,
    pub ctx_len: usize,
    pub steps: usize,
    pub triplets: usize,
    pub seed: u64,
    pub profile: ServeProfile,
    pub profile_legacy_note: Option<String>,
    pub out_path: Option<PathBuf>,
    pub ledger_path: Option<PathBuf>,
    pub allow_battery: bool,
    pub no_tune_profile: bool,
    pub exact: bool,
    pub cpu: bool,
    pub dry_run: bool,
    pub as_json: bool,
    pub models_dir: Option<String>,
}

impl Default for TuneArgs {
    fn default() -> Self {
        Self {
            model: None,
            ctx_len: 4096,
            steps: 32,
            triplets: MIN_TRIPLETS,
            seed: DEFAULT_BOOTSTRAP_SEED,
            profile: ServeProfile::Auto,
            profile_legacy_note: None,
            out_path: None,
            ledger_path: None,
            allow_battery: false,
            no_tune_profile: false,
            exact: false,
            cpu: false,
            dry_run: false,
            as_json: false,
            models_dir: None,
        }
    }
}

pub fn parse_args(args: &[String]) -> Result<TuneArgs, String> {
    let mut cfg = TuneArgs::default();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with('-') {
            if cfg.model.is_some() { return Err(TUNE_DUP_MODEL_REFUSAL.into()); }
            cfg.model = Some(arg.clone());
            continue;
        }
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (arg.as_str(), None),
        };
        let mut next_val = |inline: Option<&str>| -> Result<String, String> {
            inline
                .map(str::to_string)
                .or_else(|| it.next().cloned())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| USAGE.to_string())
        };
        match flag {
            "--allow-battery" if inline.is_none() => cfg.allow_battery = true,
            "--no-tune-profile" if inline.is_none() => cfg.no_tune_profile = true,
            "--exact" | "--t2" if inline.is_none() => cfg.exact = true,
            "--cpu" if inline.is_none() => { cfg.cpu = true; cfg.exact = true; }
            "--dry-run" if inline.is_none() => cfg.dry_run = true,
            "--json" if inline.is_none() => cfg.as_json = true,
            "-m" | "--model" => {
                if cfg.model.is_some() { return Err(TUNE_DUP_MODEL_REFUSAL.into()); }
                cfg.model = Some(next_val(inline)?);
            }
            "--ctx" | "--ctx-size" => {
                cfg.ctx_len = next_val(inline)?
                    .parse()
                    .ok()
                    .filter(|&n| n >= 512)
                    .ok_or_else(|| "tune: --ctx must be >= 512".to_string())?;
            }
            "--steps" => {
                cfg.steps = next_val(inline)?
                    .parse()
                    .ok()
                    .filter(|&n| n >= 8)
                    .ok_or_else(|| "tune: --steps must be >= 8".to_string())?;
            }
            "--triplets" => {
                cfg.triplets = next_val(inline)?
                    .parse()
                    .ok()
                    .filter(|&n| n >= MIN_TRIPLETS)
                    .ok_or_else(|| format!("tune: --triplets must be >= {MIN_TRIPLETS}"))?;
            }
            "--seed" => {
                cfg.seed = next_val(inline)?
                    .parse()
                    .map_err(|_| "tune: --seed must be a u64".to_string())?;
            }
            "--profile" => {
                let p = next_val(inline)?;
                let (parsed, legacy) = ServeProfile::parse_with_legacy(&p).map_err(|e| match e {
                    rustymetal::Error::InvalidArgument(m) => m,
                    other => other.to_string(),
                })?;
                cfg.profile = parsed;
                cfg.profile_legacy_note = legacy.map(|old| {
                    format!("tune: note: --profile '{old}' is deprecated; mapped to '{}'", parsed.as_str())
                });
            }
            "--out" => cfg.out_path = Some(PathBuf::from(next_val(inline)?)),
            "--ledger" => cfg.ledger_path = Some(PathBuf::from(next_val(inline)?)),
            "--models-dir" => cfg.models_dir = Some(next_val(inline)?),
            _ => return Err(USAGE.into()),
        }
    }
    if cfg.exact || cfg.cpu { return Err(TUNE_EXACT_REFUSAL.into()); }
    Ok(cfg)
}

pub(crate) fn apply_no_tune_profile(no_tune_profile: bool) -> Option<&'static str> {
    no_tune_profile.then(|| { reset_active_t1_thresholds(); NO_TUNE_PROFILE_NOTE })
}

/// Entry point for `rustymetal tune`.
pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("{HELP}"); return; }
    let cfg = parse_args(&args).unwrap_or_else(|msg| { eprintln!("{msg}"); std::process::exit(2); });
    if let Some(ref note) = cfg.profile_legacy_note { eprintln!("{note}"); }
    if let Some(note) = apply_no_tune_profile(cfg.no_tune_profile) { eprintln!("{note}"); }

    let resolved_cfg = config::load_resolved(&CliOverrides {
        models_dir: cfg.models_dir.clone(),
        ..CliOverrides::default()
    })
    .unwrap_or_else(|e| {
        eprintln!("tune: {e}");
        std::process::exit(1);
    });
    let query = cfg
        .model
        .as_deref()
        .or(resolved_cfg.default_model.as_deref())
        .unwrap_or_else(|| {
            eprintln!("tune: missing --model <path>");
            std::process::exit(2);
        });
    let facts = probe_host_facts();
    let model_path = match models::resolve_local_model(query, &resolved_cfg.models_dir, &facts) {
        Some(local) => local.path,
        None if Path::new(query).exists() => PathBuf::from(query),
        None => {
            eprintln!("tune: model {query:?} not found");
            std::process::exit(1);
        }
    };

    let seed = compute_roofline_seed(&model_path, &facts, cfg.ctx_len, cfg.allow_battery)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    let key = current_tune_profile_key(seed.inventory.model_arch.clone());
    let mut init_serve = serve_knobs_from_roofline(seed.solved.as_ref(), seed.has_rmvf_table);
    init_serve.profile = cfg.profile.as_str().into();
    let initial = TuneConfig { t1: T1Thresholds::DEFAULT, serve: init_serve };
    let mut bounds = ModelKnobBounds {
        has_mtp: seed.inventory.has_mtp,
        has_rmvf_table: seed.has_rmvf_table,
        is_mla: seed.inventory.is_mla,
        is_gguf: is_gguf_model_path(&model_path),
        max_slots: seed.solved.as_ref().map_or(2, |s| s.slots.clamp(1, 4)),
    };
    let out_path = cfg
        .out_path
        .clone()
        .or_else(default_tune_profile_path)
        .unwrap_or_else(|| {
            eprintln!("tune: cannot determine tune_profile.json path (set XDG_CACHE_HOME, HOME, or --out)");
            std::process::exit(1);
        });
    let ledger_path = cfg.ledger_path.clone().unwrap_or_else(|| default_ledger_path(&out_path));

    if cfg.dry_run {
        let cand_count = closed_lever_candidates(&initial, bounds).len();
        println!(
            "tune (dry-run): arch={} chip={} os={} sha={} candidates={} out={}",
            key.model_arch,
            key.chip_name,
            key.macos_build,
            &key.rustymetal_git_sha[..key.rustymetal_git_sha.len().min(12)],
            cand_count,
            out_path.display()
        );
        return;
    }
    if let Err(e) = validate_output_paths(&out_path, &ledger_path) {
        eprintln!("{e}");
        std::process::exit(1);
    }

    if let Err(reason) = EnvSnapshot::capture().check_acceptable(cfg.allow_battery) {
        eprintln!("tune: aborted before start: {reason}");
        std::process::exit(1);
    }

    let mut evaluator = LiveModelEvaluator::load(
        &model_path,
        cfg.ctx_len,
        cfg.steps,
        cfg.profile,
        seed.watchdog_limits,
    )
    .unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let mut initial = initial;
    if evaluator.requires_single_slot() {
        bounds.max_slots = 1;
        initial.serve.slots = 1;
    }
    let boot_cfg = AbaBootstrapConfig {
        min_triplets: cfg.triplets,
        seed: cfg.seed,
        allow_battery: cfg.allow_battery,
        ..AbaBootstrapConfig::default()
    };
    let cmd_str = format!("rustymetal tune {}", args.join(" "));
    let outcome = run_hill_climb(&mut evaluator, initial, bounds, &key, &boot_cfg, &ledger_path, &cmd_str)
        .unwrap_or_else(|e| {
            reset_active_t1_thresholds();
            eprintln!("tune: {e}");
            std::process::exit(1);
        });
    reset_active_t1_thresholds();

    for msg in &outcome.rejected_messages {
        eprintln!("{msg}");
    }
    let entry = TuneProfileEntry {
        key,
        t1_thresholds: outcome.final_config.t1,
        serve_knobs: outcome.final_config.serve,
        updated_unix_secs: unix_secs(),
    };
    if let Err(e) = write_tune_profile_atomic(&out_path, &entry) {
        eprintln!("{e}");
        std::process::exit(1);
    }

    if cfg.as_json {
        println!("{}", entry.to_json().to_json());
    } else {
        println!(
            "tune: saved {} (accepted {} of {} candidates; ledger: {})",
            out_path.display(),
            outcome.accepted_levers.len(),
            outcome.evaluated_count,
            ledger_path.display()
        );
    }
}
