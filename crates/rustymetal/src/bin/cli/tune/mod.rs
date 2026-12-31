//! Explicit `rustymetal tune --model <path>` checkpoint calibration and legacy hill-climber.
//!
//! The legacy hill-climber tunes over the closed `make test` + `fpcheck`-covered `T1Thresholds` and `serve` knob
//! sets using paired complete-triplet `A-B-A` bootstrap (`>= 6` triplets, `1024` resamples,
//! fixed seed, both `2.5th` percentile ratio bounds `> 1.0`, secondary metric `<= 3%`, control
//! drift `<= 3%`, thermal/power stability, held-out triplet recheck) plus fail-closed quality
//! and memory gates (`<= 0.025`-nat first greedy divergence in T0 `f64`, zero shingle loops,
//! 3-depth passkey, 1s wired/`phys_footprint`/Metal allocation watchdog).
//!
//! The hill-climber atomically persists `$XDG_CACHE_HOME/rustymetal/tune_profile.json` (`schema_version: 2`,
//! keyed by `(chip_name, macos_build, rustymetal_git_sha, model_arch)`) and appends every
//! candidate evaluation to `ledger.jsonl`.
//!
//! `--exact`/`--t2` and `--cpu` are refused (exit `2`: Tier T2 schedule is fixed);
//! `--no-tune-profile` and `--no-autotune` bypass profile work.

mod calibration;
mod candidates;
pub use candidates::{ModelKnobBounds, closed_lever_candidates};
#[cfg(test)]
use candidates::*;
#[cfg(not(test))]
use candidates::{LEVER_ORDER, candidates_for};
pub mod gates;
pub mod profile_io;
pub mod runner;
pub mod stats;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_unified;

use crate::cli::config::{self, CliOverrides};
use crate::cli::flags;
use crate::cli::models;
use calibration::calibrate_profile;
use gates::format_rejection;
use profile_io::{
    LedgerEntry, ServeKnobs, TuneProfileEntry, append_ledger_entry,
    default_ledger_path, validate_output_paths, write_tune_profile_atomic,
};
use runner::{
    LiveModelEvaluator, PANEL_LONG_TOKS, compute_roofline_seed, probe_host_facts,
    serve_knobs_from_roofline,
};
use rustymetal::preflight::autotune::{
    ServeProfile, TuneProfileKey, current_tune_profile_key,
    default_tune_profile_path,
};
use rustymetal::{T1Thresholds, reset_active_t1_thresholds};
use stats::{
    AbaBootstrapConfig, AbaDecision, DEFAULT_BOOTSTRAP_SEED, EnvSnapshot, HELD_OUT_TRIPLETS,
    MIN_TRIPLETS, TripletSample, evaluate_aba_triplets, evaluate_held_out_triplets,
};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const USAGE: &str = "usage: tune --model <PATH|NAME> [OPTIONS]";
pub const TUNE_EXACT_REFUSAL: &str = "tune: cannot tune under --exact, --t2, or --cpu (Tier T2 schedule is fixed)";
pub const TUNE_DUP_MODEL_REFUSAL: &str = "tune: duplicate model (pass either positional <model> or a single -m/--model)";
const RECALIBRATE_LEGACY_REFUSAL: &str = "tune: --recalibrate cannot be combined with legacy hill-climber options";
const RECALIBRATE_BYPASS_REFUSAL: &str = "tune: --recalibrate cannot be combined with --no-tune-profile/--no-autotune";
const LONG_CTX_REFUSAL: &str = "tune: --long-ctx requires more than 2560 prompt tokens after --steps and 8 reserved tokens";
pub const NO_TUNE_PROFILE_NOTE: &str = "tune: ignoring existing tune_profile.json; seeding from static T1 defaults";

const HELP: &str = "\
rustymetal tune — Calibrate or inspect a Fast GPU checkpoint profile

usage:
  rustymetal tune --model <PATH|NAME> [options]

options:
  -m, --model <PATH|NAME>    Model path, local name, or catalog slug (required)
  --ctx, --ctx-size <N>      Context length for tuning & 3-depth passkey (default: 4096)
  --steps <N>                Decode steps per A-B-A arm (default: 32)
  --long-ctx                 Add a second decode probe up to 8192 tokens (automatic at --ctx >= 16384)
  --triplets <N>             Complete A-B-A triplets per lever (default: 6; min 6)
  --seed <U64>               Deterministic bootstrap PRNG seed
  --profile <NAME>           Initial workload profile: auto|interactive|code|desktop|team|batch (default: auto)
  --out <PATH>               Run the legacy hill-climber and write tune_profile.json to PATH
  --ledger <PATH>            Run the legacy hill-climber and log its candidate results to PATH
  --allow-battery            Allow tuning while on battery power (default: AC required)
  --no-tune-profile, --no-autotune  Skip checkpoint calibration and cache I/O, or seed dry runs
                                   and the legacy hill-climber from static T1 defaults
  --recalibrate              Refresh the checkpoint profile even when the cache has a valid entry
                            (incompatible with --no-tune-profile / --no-autotune)
  --exact, --t2              Refused (exit 2): Tier T2 schedule is fixed and cannot be tuned
  --cpu                      Refused (exit 2): CPU mode implies --exact (Tier T2 schedule is fixed)
  --dry-run                  Print resolved closed search space & roofline seed without running GPU probes
  --json                     Emit summary JSON to stdout
  --models-dir <DIR>         Override local models directory
  -h, --help                 Print this help and exit

The default cache is $XDG_CACHE_HOME/rustymetal/profiles (fallback: ~/.cache/rustymetal/profiles).
--out, --ledger, --steps, --long-ctx, --triplets, --seed, --ctx, --ctx-size, and --profile select
the legacy A-B-A hill-climber and cannot be combined with --recalibrate.";


/// Combined Tier T1 thresholds and `serve` knob configuration evaluated by the hill-climber.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TuneConfig {
    pub t1: T1Thresholds,
    pub serve: ServeKnobs,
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

    for lever_name in LEVER_ORDER {
        let candidates = candidates_for(lever_name, &current, bounds);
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
    pub long_ctx: bool,
    pub triplets: usize,
    pub seed: u64,
    pub profile: ServeProfile,
    pub profile_legacy_note: Option<String>,
    pub out_path: Option<PathBuf>,
    pub ledger_path: Option<PathBuf>,
    pub allow_battery: bool,
    pub no_tune_profile: bool,
    pub recalibrate: bool,
    pub legacy_search: bool,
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
            long_ctx: false,
            triplets: MIN_TRIPLETS,
            seed: DEFAULT_BOOTSTRAP_SEED,
            profile: ServeProfile::Auto,
            profile_legacy_note: None,
            out_path: None,
            ledger_path: None,
            allow_battery: false,
            no_tune_profile: false,
            recalibrate: false,
            legacy_search: false,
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
        cfg.legacy_search |= matches!(
            flag,
            "--out" | "--ledger" | "--steps" | "--long-ctx" | "--triplets" | "--seed"
                | "--ctx" | "--ctx-size" | "--profile"
        );
        match flag {
            "--allow-battery" if inline.is_none() => cfg.allow_battery = true,
            "--no-tune-profile" | "--no-autotune" if inline.is_none() => cfg.no_tune_profile = true,
            "--recalibrate" if inline.is_none() => cfg.recalibrate = true,
            "--exact" | "--t2" if inline.is_none() => cfg.exact = true,
            "--cpu" if inline.is_none() => { cfg.cpu = true; cfg.exact = true; }
            "--long-ctx" if inline.is_none() => cfg.long_ctx = true,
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
            flags::MODELS_DIR => cfg.models_dir = Some(next_val(inline)?),
            _ => return Err(USAGE.into()),
        }
    }
    if cfg.exact || cfg.cpu { return Err(TUNE_EXACT_REFUSAL.into()); }
    if cfg.recalibrate && cfg.legacy_search {
        return Err(RECALIBRATE_LEGACY_REFUSAL.into());
    }
    if cfg.recalibrate && cfg.no_tune_profile {
        return Err(RECALIBRATE_BYPASS_REFUSAL.into());
    }
    if cfg.steps.saturating_add(8) >= cfg.ctx_len {
        return Err("tune: --ctx must leave room for --steps and 8 reserved tokens".into());
    }
    if cfg.long_ctx && cfg.ctx_len - cfg.steps - 8 <= PANEL_LONG_TOKS {
        return Err(LONG_CTX_REFUSAL.into());
    }
    Ok(cfg)
}

#[cfg(test)]
#[test]
fn recalibrate_and_bypass_are_individually_valid() {
    let parse = |flag: &str| parse_args(&[flag.to_owned()]).unwrap_or_else(|err| panic!("{err}"));
    let recalibrate = parse("--recalibrate");
    assert!(recalibrate.recalibrate && !recalibrate.no_tune_profile);
    for flag in ["--no-tune-profile", "--no-autotune"] {
        let bypass = parse(flag);
        assert!(bypass.no_tune_profile && !bypass.recalibrate);
    }
}

pub(crate) fn apply_no_tune_profile(no_tune_profile: bool) -> Option<&'static str> {
    no_tune_profile.then(|| { reset_active_t1_thresholds(); NO_TUNE_PROFILE_NOTE })
}

/// Entry point for `rustymetal tune`.
pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("{HELP}"); return; }
    let cfg = parse_args(&args).unwrap_or_else(|msg| { eprintln!("{msg}"); std::process::exit(2); });
    if cfg.no_tune_profile && !cfg.dry_run && !cfg.legacy_search {
        reset_active_t1_thresholds();
        return;
    }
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

    if !cfg.legacy_search && !cfg.dry_run {
        if let Err(e) = calibrate_profile(&cfg, &model_path, &facts) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }

    let seed = compute_roofline_seed(&model_path, &facts, cfg.ctx_len, cfg.allow_battery)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    let key = current_tune_profile_key(&seed.inventory, cfg.profile);
    let mut init_serve = serve_knobs_from_roofline(seed.solved.as_ref(), seed.has_rmvf_table);
    init_serve.spec_k = seed.solved.as_ref().map_or(seed.inventory.arch_caps.default_mtp_k, |s| s.spec_k);
    init_serve.profile = cfg.profile.as_str().into();
    let mut initial = TuneConfig { t1: T1Thresholds::DEFAULT, serve: init_serve };
    let mut bounds = ModelKnobBounds {
        has_mtp: seed.inventory.has_mtp,
        max_spec_k: ModelKnobBounds::default().max_spec_k,
        has_rmvf_table: seed.has_rmvf_table,
        tq4_supported: seed.inventory.arch_caps.kv_quant_cap.supports_tq4(),
        mtp_eval_wired: seed.inventory.has_mtp,
        is_gguf: seed.inventory.arch_caps.is_gguf,
        is_moe: seed.inventory.arch_caps.is_moe,
        supports_batched_decode: seed.inventory.arch_caps.supports_batched_decode,
        supports_flash: seed.inventory.arch_caps.global_layer_count > 0 || seed.inventory.arch_caps.swa_layer_count > 0,
        has_flash_splitk: matches!(seed.inventory.arch_caps.max_head_dim, 64 | 128 | 256 | 512)
            && (seed.inventory.arch_caps.global_layer_count > 0 || seed.inventory.arch_caps.swa_layer_count > 0),
        metric_profile: cfg.profile,
        max_slots: seed.solved.as_ref().map_or(2, |s| s.slots.clamp(1, 4)),
    };
    let out_path = cfg
        .out_path
        .clone()
        .or_else(default_tune_profile_path)
        .unwrap_or_else(|| {
            if cfg!(windows) {
                eprintln!(
                    "tune: cannot determine tune_profile.json path (set XDG_CACHE_HOME, HOME, LOCALAPPDATA, or --out)"
                );
            } else {
                eprintln!("tune: cannot determine tune_profile.json path (set XDG_CACHE_HOME, HOME, or --out)");
            }
            std::process::exit(1);
        });
    let ledger_path = cfg.ledger_path.clone().unwrap_or_else(|| default_ledger_path(&out_path));

    if cfg.dry_run {
        let cand_count = closed_lever_candidates(&initial, bounds).len();
        let out_dir = if cfg.legacy_search {
            out_path.clone()
        } else {
            rustymetal::preflight::autotune::UnifiedProfileStore::default_dir()
                .unwrap_or(out_path.clone())
        };
        let sha = &key.rustymetal_git_sha[..key.rustymetal_git_sha.len().min(12)];
        if cfg.as_json {
            use rustymetal::json::Json;
            let doc = Json::Object(vec![
                ("dry_run".into(), Json::Bool(true)),
                ("arch".into(), Json::String(seed.inventory.model_arch.clone())),
                ("chip".into(), Json::String(key.chip_name.clone())),
                ("os".into(), Json::String(key.macos_build.clone())),
                ("sha".into(), Json::String(sha.to_string())),
                ("candidates".into(), Json::from_u64(cand_count as u64)),
                ("out".into(), Json::String(out_dir.display().to_string())),
            ]);
            println!("{}", doc.to_json());
        } else {
            println!(
                "tune (dry-run): arch={} chip={} os={} sha={} candidates={} out={}",
                seed.inventory.model_arch,
                key.chip_name,
                key.macos_build,
                sha,
                cand_count,
                out_dir.display()
            );
        }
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
        &mut initial,
        cfg.long_ctx,
    )
    .unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    evaluator.refine_seed(&mut initial, &mut bounds);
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
