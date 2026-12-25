//! Unit tests for `rustymetal tune` (`bin::cli::tune::tests`).
//!
//! Covers all pinned strings, escape hatches, fail-closed gates, T0 `f64` greedy divergence
//! tolerance, 3-depth passkey, shingle loop detection, 1s memory watchdog, atomic
//! `tune_profile.json` + `ledger.jsonl` persistence, and closed search-space legality.

use super::gates::{
    MAX_GREEDY_DIVERGENCE_NAT, MemoryWatchdog, PASSKEY_DEPTHS, WatchdogLimits, WatchdogSample,
    build_passkey_prompt, check_greedy_divergence, check_passkey_3depth, check_shingle_loop,
    check_watchdog_sample, format_rejection,
};
use super::profile_io::{
    LedgerEntry, ServeKnobs, TuneProfileEntry, append_ledger_entry, write_tune_profile_atomic,
};
use super::runner::{
    PANEL_LONG_TOKS, PANEL_MEDIUM_TOKS, PANEL_MICRO_TOKS, PANEL_SHORT_TOKS,
    build_multi_length_panel,
};
use super::stats::{
    AbaBootstrapConfig, AbaDecision, ArmMetrics, EnvSnapshot, TripletSample,
    evaluate_aba_triplets, evaluate_held_out_triplets,
};
use super::{
    FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES, HELP, KV_QUANT_CANDIDATES, LeverEvaluator,
    ModelKnobBounds, NO_TUNE_PROFILE_NOTE, PREFILL_CHUNK_CANDIDATES, PROFILE_CANDIDATES,
    PRUNED_DRAFT_HEAD_CANDIDATES, SLOTS_CANDIDATES, SPEC_K_CANDIDATES, T1_GEMM_MIN_M_CANDIDATES,
    T1_GEMM_MM64_MIN_M_CANDIDATES, T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES, TUNE_EXACT_REFUSAL,
    TuneConfig, apply_no_tune_profile, closed_lever_candidates, parse_args, run_hill_climb,
};
use kernels::metal::sys::{PowerSource, ThermalState};
use rustymetal::json::{self, Json};
use rustymetal::preflight::autotune::{
    TUNE_PROFILE_SCHEMA_VERSION, TuneProfileKey, TuneProfileLoadOutcome, apply_serve_tune_profile,
    resolve_tune_profile,
};
use rustymetal::{
    ExecMode, T1Thresholds, active_t1_thresholds, reset_active_t1_thresholds,
    set_active_t1_thresholds, thresholds_for_mode,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static T1_LOCK: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-tune-test-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        if let Err(e) = fs::create_dir_all(&p) {
            panic!("mkdir {}: {e}", p.display());
        }
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sample_key(arch: &str) -> TuneProfileKey {
    TuneProfileKey {
        chip_name: "Apple M3 Ultra".into(),
        macos_build: "24D60".into(),
        rustymetal_git_sha: "0123456789abcdef0123456789abcdef01234567".into(),
        topology_key: arch.into(),
        draft_key: "none".into(),
        serve_profile: "auto".into(),
        ..Default::default()
    }
}

fn nominal_ac() -> EnvSnapshot {
    EnvSnapshot { thermal: Some(ThermalState::Nominal), power: Some(PowerSource::Ac) }
}

fn winning_triplets(n: usize) -> Vec<TripletSample> {
    (0..n)
        .map(|i| {
            let jitter = 1.0 + (i as f64) * 0.001;
            TripletSample::with_stable_env(
                ArmMetrics { primary: 100.0 * jitter, secondary: 500.0 * jitter },
                ArmMetrics { primary: 112.0 * jitter, secondary: 505.0 * jitter },
                ArmMetrics { primary: 100.5 * jitter, secondary: 499.0 * jitter },
                nominal_ac(),
            )
        })
        .collect()
}

/// Pinned test: stale / mismatched / schema-bad / OOB `tune_profile.json` emits the exact verbatim
/// warning and resets active Tier T1 thresholds to `T1Thresholds::DEFAULT`.
#[test]
fn stale_fallback() {
    let _g = T1_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_active_t1_thresholds();

    let dir = TempDir::new("stale-fallback");
    let profile_path = dir.0.join("tune_profile.json");
    let key = sample_key("qwen3_moe");
    let custom = T1Thresholds {
        t1_gemm_min_m: 12,
        t1_gemm_mm64_min_m: 48,
        t1_gguf_act_mm64_min_rows: 48,
        flash_decode_splitk_target_tgs: 512,
        slc_strip_budget_mib: 0,
        ..T1Thresholds::DEFAULT
    };
    let entry = TuneProfileEntry {
        key: key.clone(),
        t1_thresholds: custom,
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1_767_000_000,
    };
    if let Err(e) = write_tune_profile_atomic(&profile_path, &entry) {
        panic!("write_tune_profile_atomic failed: {e}");
    }

    // Matching key applies custom thresholds cleanly.
    let (applied, warn) =
        apply_serve_tune_profile(Some(&profile_path), &key, ExecMode::Fast, false, false);
    assert_eq!(applied, custom);
    assert_eq!(warn, None);
    assert_eq!(active_t1_thresholds(), custom);

    // Every stale key dimension emits the exact pinned warning and resets to DEFAULT.
    let stale_cases = [
        (
            TuneProfileKey { chip_name: "Apple M4 Max".into(), ..key.clone() },
            "serve: ignoring tune_profile.json entry (chip_name mismatch); using default static T1",
        ),
        (
            TuneProfileKey { macos_build: "25A100".into(), ..key.clone() },
            "serve: ignoring tune_profile.json entry (macos_build mismatch); using default static T1",
        ),
        (
            TuneProfileKey {
                rustymetal_git_sha: "fedcba9876543210fedcba9876543210fedcba98".into(),
                ..key.clone()
            },
            "serve: ignoring tune_profile.json entry (rustymetal_git_sha mismatch); using default static T1",
        ),
    ];
    for (bad_key, want_warn) in stale_cases {
        let (t, w) =
            apply_serve_tune_profile(Some(&profile_path), &bad_key, ExecMode::Fast, false, false);
        assert_eq!(t, T1Thresholds::DEFAULT);
        assert_eq!(active_t1_thresholds(), T1Thresholds::DEFAULT);
        assert_eq!(w.as_deref(), Some(want_warn));
    }

    // Bad schema_version emits verbatim warning and falls back to static T1.
    let bad_schema = dir.0.join("bad_schema.json");
    if let Err(e) = fs::write(&bad_schema, r#"{"schema_version":99,"entries":[]}"#) {
        panic!("write bad_schema: {e}");
    }
    let (t_s, w_s) =
        apply_serve_tune_profile(Some(&bad_schema), &key, ExecMode::Fast, false, false);
    assert_eq!(t_s, T1Thresholds::DEFAULT);
    assert_eq!(
        w_s.as_deref(),
        Some("serve: ignoring tune_profile.json entry (unsupported schema_version 99); using default static T1")
    );

    // Out-of-bounds threshold in profile fails closed with verbatim warning.
    let bad_oob = dir.0.join("bad_oob.json");
    let raw_oob = format!(
        r#"{{"schema_version":{TUNE_PROFILE_SCHEMA_VERSION},"entries":[{{"chip_name":"Apple M3 Ultra","macos_build":"24D60","rustymetal_git_sha":"0123456789abcdef0123456789abcdef01234567","topology_key":"qwen3_moe","draft_key":"none","serve_profile":"auto","gpu_cores":0,"wired_ram_bucket_gib":0,"t1_thresholds":{{"t1_gemm_min_m":4,"slc_strip_budget_mib":0}}}}]}}"#
    );
    if let Err(e) = fs::write(&bad_oob, raw_oob) {
        panic!("write bad_oob: {e}");
    }
    let (t_o, w_o) = apply_serve_tune_profile(Some(&bad_oob), &key, ExecMode::Fast, false, false);
    assert_eq!(t_o, T1Thresholds::DEFAULT);
    assert_eq!(
        w_o.as_deref(),
        Some("serve: ignoring tune_profile.json entry (eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]); using default static T1")
    );
    reset_active_t1_thresholds();
}

/// Pinned test: `--no-tune-profile`, `--exact`/`--t2`, and `--cpu` silently skip `tune_profile.json`
/// and force `T1Thresholds::DEFAULT`.
#[test]
fn escape_hatch() {
    let _g = T1_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_active_t1_thresholds();

    let dir = TempDir::new("escape-hatch");
    let profile_path = dir.0.join("tune_profile.json");
    let key = sample_key("qwen3");
    let custom = T1Thresholds {
        t1_gemm_min_m: 16,
        t1_gemm_mm64_min_m: 64,
        t1_gguf_act_mm64_min_rows: 64,
        flash_decode_splitk_target_tgs: 128,
        slc_strip_budget_mib: 0,
        ..T1Thresholds::DEFAULT
    };
    let entry = TuneProfileEntry {
        key: key.clone(),
        t1_thresholds: custom,
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1_767_000_001,
    };
    if let Err(e) = write_tune_profile_atomic(&profile_path, &entry) {
        panic!("write profile: {e}");
    }

    // Even when custom thresholds were previously installed, escape hatches reset silently to DEFAULT.
    for (mode, cpu, no_prof) in [
        (ExecMode::Fast, false, true),  // --no-tune-profile
        (ExecMode::Exact, false, false), // --exact / --t2
        (ExecMode::Fast, true, false),   // --cpu
    ] {
        if let Err(e) = set_active_t1_thresholds(custom) {
            panic!("set custom: {e}");
        }
        assert_eq!(
            resolve_tune_profile(Some(&profile_path), &key, mode, cpu, no_prof),
            TuneProfileLoadOutcome::Skipped
        );
        let (applied, warn) =
            apply_serve_tune_profile(Some(&profile_path), &key, mode, cpu, no_prof);
        assert_eq!(applied, T1Thresholds::DEFAULT);
        assert_eq!(warn, None, "escape hatch must skip silently");
        assert_eq!(active_t1_thresholds(), T1Thresholds::DEFAULT);
        assert_eq!(thresholds_for_mode(ExecMode::Exact), T1Thresholds::DEFAULT);
    }

    // In `rustymetal tune`, `--exact`/`--t2`/`--cpu` fail closed with verbatim refusal (not a silent no-op).
    for flag in ["--exact", "--t2", "--cpu"] {
        assert_eq!(parse_args(&[flag.into()]).err().as_deref(), Some(TUNE_EXACT_REFUSAL), "{flag}");
        assert_eq!(
            parse_args(&["--no-tune-profile".into(), flag.into()]).err().as_deref(),
            Some(TUNE_EXACT_REFUSAL),
            "--no-tune-profile {flag}"
        );
    }
    // `--no-tune-profile` parses cleanly, resets active T1 thresholds, emits provenance, and proceeds.
    let parsed = parse_args(&["--no-tune-profile".into(), "--dry-run".into(), "-m".into(), "/tmp/m.gguf".into()])
        .unwrap_or_else(|e| panic!("parse_args(--no-tune-profile) failed: {e}"));
    assert!(parsed.no_tune_profile && parsed.dry_run && parsed.model.as_deref() == Some("/tmp/m.gguf"));
    if let Err(e) = set_active_t1_thresholds(custom) {
        panic!("set custom: {e}");
    }
    assert_eq!(apply_no_tune_profile(false), None);
    assert_eq!(active_t1_thresholds(), custom);
    assert_eq!(apply_no_tune_profile(true), Some(NO_TUNE_PROFILE_NOTE));
    assert_eq!(active_t1_thresholds(), T1Thresholds::DEFAULT);
    assert!(!HELP.contains("Silently skip tune_profile.json") && HELP.contains("Refused (exit 2)"));
    reset_active_t1_thresholds();
}

#[derive(Clone)]
struct MockEvalCase {
    triplets: Vec<TripletSample>,
    wd_aba: Option<String>,
    held_out: Vec<TripletSample>,
    quality_gate_err: Option<(&'static str, String)>,
}

struct MockEvaluator {
    script: Vec<MockEvalCase>,
    cur: usize,
}

impl MockEvaluator {
    fn current_case(&self) -> Option<&MockEvalCase> {
        self.cur.checked_sub(1).and_then(|i| self.script.get(i))
    }
}

impl LeverEvaluator for MockEvaluator {
    fn eval_aba(
        &mut self,
        _baseline: &TuneConfig,
        _candidate: &TuneConfig,
        _n_triplets: usize,
        _nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String> {
        let idx = self.cur;
        self.cur += 1;
        if let Some(c) = self.script.get(idx) {
            Ok((c.triplets.clone(), c.wd_aba.clone()))
        } else {
            let flat: Vec<TripletSample> = (0..6)
                .map(|_| {
                    TripletSample::with_stable_env(
                        ArmMetrics { primary: 100.0, secondary: 500.0 },
                        ArmMetrics { primary: 99.0, secondary: 500.0 },
                        ArmMetrics { primary: 100.0, secondary: 500.0 },
                        nominal_ac(),
                    )
                })
                .collect();
            Ok((flat, None))
        }
    }

    fn eval_held_out(
        &mut self,
        _baseline: &TuneConfig,
        _candidate: &TuneConfig,
        _n_held_out: usize,
        _nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String> {
        Ok((
            self.current_case()
                .map_or_else(Vec::new, |c| c.held_out.clone()),
            None,
        ))
    }

    fn eval_quality_gates(
        &mut self,
        _baseline: &TuneConfig,
        _candidate: &TuneConfig,
        _nonce_base: u64,
    ) -> Result<Option<(&'static str, String)>, String> {
        Ok(self.current_case().and_then(|c| c.quality_gate_err.clone()))
    }
}

/// Pinned test: every gate rejection emits verbatim `tune: REJECTED lever {lever}: {gate} ({detail})`
/// and writes a matching `ledger.jsonl` entry without promoting the candidate lever.
#[test]
fn gates_reject() {
    let dir = TempDir::new("gates-reject");
    let ledger = dir.0.join("ledger.jsonl");
    let key = sample_key("qwen3_moe");

    let mk_rep = |a1: (f64, f64), b: (f64, f64), a2: (f64, f64)| -> Vec<TripletSample> {
        vec![
            TripletSample::with_stable_env(
                ArmMetrics { primary: a1.0, secondary: a1.1 },
                ArmMetrics { primary: b.0, secondary: b.1 },
                ArmMetrics { primary: a2.0, secondary: a2.1 },
                nominal_ac(),
            );
            6
        ]
    };
    let env_bad_triplets = vec![
        TripletSample {
            a1: ArmMetrics { primary: 100.0, secondary: 500.0 },
            b: ArmMetrics { primary: 115.0, secondary: 500.0 },
            a2: ArmMetrics { primary: 100.0, secondary: 500.0 },
            env_start: nominal_ac(),
            env_mid: EnvSnapshot { thermal: Some(ThermalState::Fair), power: Some(PowerSource::Ac) },
            env_end: nominal_ac(),
        };
        6
    ];
    let held_out_fail = vec![TripletSample::with_stable_env(
        ArmMetrics { primary: 100.0, secondary: 500.0 },
        ArmMetrics { primary: 98.0, secondary: 500.0 },
        ArmMetrics { primary: 100.0, secondary: 500.0 },
        nominal_ac(),
    )];
    let case_aba = |triplets: Vec<TripletSample>| MockEvalCase {
        triplets, wd_aba: None, held_out: Vec::new(), quality_gate_err: None,
    };
    let case_qual = |g: &'static str, d: &str| MockEvalCase {
        triplets: winning_triplets(6), wd_aba: None, held_out: winning_triplets(2),
        quality_gate_err: Some((g, d.into())),
    };

    let mut mock = MockEvaluator {
        script: vec![
            case_aba(mk_rep((100.0, 500.0), (100.0, 500.0), (100.0, 500.0))),
            case_aba(mk_rep((100.0, 500.0), (115.0, 475.0), (100.0, 500.0))),
            case_aba(mk_rep((100.0, 500.0), (115.0, 500.0), (105.0, 500.0))),
            case_aba(env_bad_triplets),
            MockEvalCase { triplets: winning_triplets(6), wd_aba: None, held_out: held_out_fail, quality_gate_err: None },
            case_qual("divergence", "pos 3 gap 0.0410 nat > 0.025 nat"),
            case_qual("shingle_loop", "shingle loop onset=4 period=3 repeats=3"),
            case_qual("passkey", "missed needle 9054-DELTA at 90% depth"),
            MockEvalCase {
                triplets: winning_triplets(6),
                wd_aba: Some("wired memory 90000.0 MiB > limit 81920.0 MiB".into()),
                held_out: Vec::new(),
                quality_gate_err: None,
            },
        ],
        cur: 0,
    };

    let initial = TuneConfig::default();
    let outcome = run_hill_climb(
        &mut mock,
        initial.clone(),
        ModelKnobBounds { is_moe: true, ..ModelKnobBounds::default() },
        &key,
        &AbaBootstrapConfig::default(),
        &ledger,
        "rustymetal tune --model synth",
    )
    .unwrap_or_else(|e| panic!("run_hill_climb failed: {e}"));

    assert_eq!(outcome.final_config, initial, "no rejected lever may mutate baseline");
    assert!(outcome.accepted_levers.is_empty());
    assert!(outcome.rejected_messages.len() >= 9);

    let expected_gates = [
        "bootstrap_ci",
        "secondary_regression",
        "control_drift",
        "env_drift",
        "held_out",
        "divergence",
        "shingle_loop",
        "passkey",
        "watchdog",
    ];
    let raw_ledger = fs::read_to_string(&ledger).unwrap_or_else(|e| panic!("read ledger: {e}"));
    let ledger_lines: Vec<&str> = raw_ledger.lines().collect();
    assert_eq!(ledger_lines.len(), outcome.evaluated_count);

    for (idx, want_gate) in expected_gates.iter().enumerate() {
        let msg = &outcome.rejected_messages[idx];
        assert!(
            msg.starts_with("tune: REJECTED lever ") && msg.contains(&format!(": {want_gate} (")),
            "idx={idx}: expected verbatim rejection for {want_gate}, got {msg:?}"
        );
        let parsed = json::parse(ledger_lines[idx])
            .unwrap_or_else(|e| panic!("parse ledger line {idx}: {e:?}"));
        assert_eq!(parsed.get("status").and_then(Json::as_str), Some("rejected"));
        assert_eq!(parsed.get("gate").and_then(Json::as_str), Some(*want_gate));
        assert_eq!(parsed.get("message").and_then(Json::as_str), Some(msg.as_str()));
    }

    assert_eq!(
        format_rejection("t1_gemm_min_m=12", "divergence", "pos 0 gap 0.0300 nat > 0.025 nat"),
        "tune: REJECTED lever t1_gemm_min_m=12: divergence (pos 0 gap 0.0300 nat > 0.025 nat)"
    );
}

#[test]
fn first_greedy_divergence_t0_boundary_and_quality_gates() {
    // Identical streams -> 0.0 nat pass.
    let base = [10u32, 20, 30, 40, 50];
    let gap0 = check_greedy_divergence(&base, &base, None)
        .unwrap_or_else(|e| panic!("identical failed: {e}"));
    assert_eq!(gap0, 0.0);

    // Divergence within <= 0.025 nat passes (gap = 0.020 nat).
    let logits_ok = [0.0_f32, 2.000, 1.980, -1.0];
    let g_ok = check_greedy_divergence(&[1, 2], &[2, 2], Some(&logits_ok))
        .unwrap_or_else(|e| panic!("0.020 nat should pass: {e}"));
    assert!(g_ok <= MAX_GREEDY_DIVERGENCE_NAT && g_ok > 0.019);

    // Divergence > 0.025 nat fails closed (gap = 0.030 nat).
    let logits_bad = [0.0_f32, 2.000, 1.970, -1.0];
    let err = check_greedy_divergence(&[1, 2], &[2, 2], Some(&logits_bad));
    assert!(err.is_err(), "0.030 nat must reject");

    // Non-finite logits fail closed.
    let logits_nan = [f32::NAN, 2.0, 2.0, 0.0];
    assert!(check_greedy_divergence(&[1], &[2], Some(&logits_nan)).is_err());

    // Shingle loop detector matches `wsp::loop_detect::detect_loop` 1:1 across looping & clean streams.
    use rustymetal::wsp::loop_detect::{LoopConfig, detect_loop};
    for seq in [
        &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10][..],
        &[1, 2, 3, 4, 1, 2, 3, 4][..], // only 2 repeats -> not a loop
        &[7, 7, 7][..],                // period 1, repeats 3
        &[1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6][..], // onset 3, period 3, repeats 3
        &[9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4][..], // onset 1, period 4, repeats 3
    ] {
        let wsp_rep = detect_loop(seq, None, &LoopConfig::default())
            .unwrap_or_else(|e| panic!("wsp detect_loop: {e}"));
        let tune_res = check_shingle_loop(seq);
        assert_eq!(tune_res.is_err(), wsp_rep.repetition_loop, "seq={seq:?}");
        if wsp_rep.repetition_loop {
            let err_s = tune_res.err().unwrap_or_default();
            let want = format!(
                "shingle loop onset={} period={} repeats={}",
                wsp_rep.onset.unwrap_or(0),
                wsp_rep.cycle_len.unwrap_or(0),
                wsp_rep.repeat_count
            );
            assert_eq!(err_s, want);
        }
    }

    // 3-depth passkey prompts and verification (10%, 50%, 90%).
    let mut pass_outputs = Vec::new();
    for &(depth, needle) in &PASSKEY_DEPTHS {
        let p = build_passkey_prompt(depth, needle, 20);
        assert!(p.contains(needle), "prompt must embed needle at {depth}%");
        pass_outputs.push((depth, needle, format!("The code is {needle}.")));
    }
    assert!(check_passkey_3depth(&pass_outputs).is_ok());

    let mut fail_outputs = pass_outputs.clone();
    fail_outputs[2].2 = "I cannot find the code.".into();
    assert!(check_passkey_3depth(&fail_outputs).is_err());
}

#[test]
fn memory_watchdog_catches_wired_footprint_metal_and_thermal_breaches() {
    let lim = WatchdogLimits {
        metal_alloc_limit_bytes: Some(1000),
        phys_footprint_limit_bytes: Some(2000),
        wired_limit_bytes: Some(3000),
        allow_battery: false,
    };
    let ok_sample = WatchdogSample {
        metal_alloc_bytes: Some(900),
        phys_footprint_bytes: Some(1500),
        wired_bytes: Some(2500),
        thermal: Some(ThermalState::Nominal),
        power: Some(PowerSource::Ac),
    };
    assert!(check_watchdog_sample(&ok_sample, &lim).is_ok());
    assert!(
        check_watchdog_sample(&WatchdogSample { metal_alloc_bytes: Some(1001), ..ok_sample }, &lim)
            .is_err()
    );
    assert!(
        check_watchdog_sample(
            &WatchdogSample { phys_footprint_bytes: Some(2001), ..ok_sample },
            &lim
        )
        .is_err()
    );
    assert!(
        check_watchdog_sample(&WatchdogSample { wired_bytes: Some(3001), ..ok_sample }, &lim)
            .is_err()
    );
    assert!(
        check_watchdog_sample(
            &WatchdogSample { thermal: Some(ThermalState::Serious), ..ok_sample },
            &lim
        )
        .is_err()
    );
    assert!(
        check_watchdog_sample(
            &WatchdogSample { power: Some(PowerSource::Battery), ..ok_sample },
            &lim
        )
        .is_err()
    );

    // Live background watchdog thread latches breach cleanly on poll tick.
    let wd = MemoryWatchdog::start_with_sampler(lim, Duration::from_millis(2), move || {
        WatchdogSample { wired_bytes: Some(4000), ..ok_sample }
    });
    std::thread::sleep(Duration::from_millis(20));
    let res = wd.stop();
    assert!(res.is_err(), "watchdog thread must latch wired memory breach");
}

#[test]
fn closed_candidate_space_bootstrap_determinism_and_profile_upsert() {
    // Exact closed candidate tables match Design Lock.
    assert_eq!(T1_GEMM_MIN_M_CANDIDATES, [5, 8, 12, 16]);
    assert_eq!(super::T1_MOE_MM_MIN_ROWS_CANDIDATES, [4, 8, 16, 32]);
    assert_eq!(T1_GEMM_MM64_MIN_M_CANDIDATES, [24, 32, 48, 64]);
    assert_eq!(T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES, [24, 32, 48, 64]);
    assert_eq!(FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES, [128, 256, 512]);
    assert_eq!(SPEC_K_CANDIDATES, [0, 1, 2, 3, 4]);
    assert_eq!(KV_QUANT_CANDIDATES, ["none", "tq4"]);
    assert_eq!(SLOTS_CANDIDATES, [1, 2, 4]);
    assert_eq!(PREFILL_CHUNK_CANDIDATES, [64, 128, 256, 512, 1024, 2048]);
    assert_eq!(PROFILE_CANDIDATES, ["auto", "interactive", "code", "desktop", "team", "batch"]);
    assert_eq!(PRUNED_DRAFT_HEAD_CANDIDATES, ["off", "256", "512", "auto"]);

    // Every generated T1 candidate validates and keeps slc_strip_budget_mib == 0; MTP forbids tq4.
    let cands_mtp = closed_lever_candidates(
        &TuneConfig {
            t1: T1Thresholds::DEFAULT,
            serve: ServeKnobs { spec_k: 2, ..ServeKnobs::default() },
        },
        ModelKnobBounds { has_mtp: true, has_rmvf_table: true, tq4_supported: true, mtp_eval_wired: true, max_slots: 2, ..ModelKnobBounds::default() },
    );
    for c in &cands_mtp {
        assert!(c.config.t1.validate().is_ok(), "invalid candidate {c:?}");
        assert_eq!(c.config.t1.slc_strip_budget_mib, 0);
        assert_ne!(c.config.serve.kv_quant, "tq4", "MTP must never propose tq4");
        assert!(c.config.serve.slots <= 2);
    }
    assert!(cands_mtp.iter().any(|c| c.lever == "pruned_draft_head"));

    // Fixed-seed A-B-A bootstrap is bit-identical across repeated calls and accepts clear wins.
    let ts = winning_triplets(6);
    let cfg = AbaBootstrapConfig::default();
    let d1 = evaluate_aba_triplets(&ts, &cfg);
    let d2 = evaluate_aba_triplets(&ts, &cfg);
    assert_eq!(d1, d2);
    let AbaDecision::Accepted(st) = d1 else {
        panic!("expected winning triplets to pass A-B-A bootstrap, got {d1:?}");
    };
    assert!(st.primary_ci_lo_a1 > 1.0 && st.primary_ci_lo_a2 > 1.0);
    assert!(st.secondary_ratio_a1 >= 0.97 && st.secondary_ratio_a2 >= 0.97);
    assert!(evaluate_held_out_triplets(&winning_triplets(2), &cfg).is_ok());

    // Atomic upsert preserves entries for other architectures and round-trips through resolve_tune_profile.
    let dir = TempDir::new("profile-upsert");
    let path = dir.0.join("tune_profile.json");
    let k1 = sample_key("qwen3");
    let k2 = sample_key("glm5");
    let t1 = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
    let t2 = T1Thresholds { flash_decode_splitk_target_tgs: 512, ..T1Thresholds::DEFAULT };
    write_tune_profile_atomic(
        &path,
        &TuneProfileEntry {
            key: k1.clone(),
            t1_thresholds: t1,
            serve_knobs: ServeKnobs::default(),
            updated_unix_secs: 100,
        },
    )
    .unwrap_or_else(|e| panic!("write k1: {e}"));
    write_tune_profile_atomic(
        &path,
        &TuneProfileEntry {
            key: k2.clone(),
            t1_thresholds: t2,
            serve_knobs: ServeKnobs::default(),
            updated_unix_secs: 200,
        },
    )
    .unwrap_or_else(|e| panic!("write k2: {e}"));

    assert_eq!(
        resolve_tune_profile(Some(&path), &k1, ExecMode::Fast, false, false),
        TuneProfileLoadOutcome::Applied(t1)
    );
    assert_eq!(
        resolve_tune_profile(Some(&path), &k2, ExecMode::Fast, false, false),
        TuneProfileLoadOutcome::Applied(t2)
    );
    // Latency inversion produces exact higher-is-better ratios, and hill climber promotes a verified winner.
    let lat_a = ArmMetrics::from_latency_secs(0.020, 0.010);
    let lat_b = ArmMetrics::from_latency_secs(0.016, 0.010);
    assert!((lat_b.primary / lat_a.primary - 1.25).abs() < 1e-12);
    let win_dir = TempDir::new("hill-win");
    let win_ledger = win_dir.0.join("ledger.jsonl");
    let mut win_mock = MockEvaluator {
        script: vec![MockEvalCase {
            triplets: winning_triplets(6),
            wd_aba: None,
            held_out: winning_triplets(2),
            quality_gate_err: None,
        }],
        cur: 0,
    };
    let win_out = run_hill_climb(
        &mut win_mock,
        TuneConfig::default(),
        ModelKnobBounds { metric_profile: rustymetal::preflight::autotune::ServeProfile::Interactive, ..ModelKnobBounds::default() },
        &k1,
        &cfg,
        &win_ledger,
        "rustymetal tune --model synth",
    )
    .unwrap_or_else(|e| panic!("win hill climb: {e}"));
    assert_eq!(win_out.accepted_levers, vec!["prefill_chunk=64".to_string()]);
    assert_eq!(win_out.final_config.serve.prefill_chunk, 64);
    assert!(!cands_mtp.iter().any(|c| c.lever == "profile"), "profile is a fixed session objective");
    assert!(parse_args(&["--ctx".into(), "256".into()]).is_err());
    assert!(parse_args(&["--ctx".into(), "512".into()]).is_ok());

    // Held-out recheck rejects if even 1 of 2 held-out triplets has control_drift or env_drift.
    let good_ho = winning_triplets(1)[0];
    let ctrl_bad_ho = TripletSample::with_stable_env(
        ArmMetrics { primary: 100.0, secondary: 500.0 },
        ArmMetrics { primary: 112.0, secondary: 505.0 },
        ArmMetrics { primary: 105.0, secondary: 500.0 },
        nominal_ac(),
    );
    let env_bad_ho = TripletSample {
        env_mid: EnvSnapshot { thermal: Some(ThermalState::Fair), power: Some(PowerSource::Ac) },
        ..good_ho
    };
    assert_eq!(evaluate_held_out_triplets(&[good_ho, ctrl_bad_ho], &cfg).err().map(|e| e.0), Some("control_drift"));
    assert_eq!(evaluate_held_out_triplets(&[good_ho, env_bad_ho], &cfg).err().map(|e| e.0), Some("env_drift"));
}

#[test]
fn profile_and_ledger_refuse_symlinks_fifos_and_non_dir_parents() {
    let dir = TempDir::new("io-guards");
    let key = sample_key("qwen3");
    let entry = TuneProfileEntry {
        key: key.clone(),
        t1_thresholds: T1Thresholds::DEFAULT,
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1,
    };
    let lrec = LedgerEntry {
        ts_unix_secs: 1, key, lever: "t1_gemm_min_m".into(), candidate: "12".into(),
        accepted: false, gate: Some("bootstrap_ci".into()), detail: "test".into(),
        message: Some(format_rejection("t1_gemm_min_m=12", "bootstrap_ci", "test")),
        primary_ci_lo_a1: None, primary_ci_lo_a2: None, secondary_ratio_a1: None,
        secondary_ratio_a2: None, thermal_state: None, power_source: None,
        invalidations: 0, command: "rustymetal tune".into(),
    };

    // 1. Symlink target & symlink parent refused for both profile and ledger.
    let real_f = dir.0.join("real.txt");
    if let Err(e) = fs::write(&real_f, b"keep") { panic!("write real: {e}"); }
    let sym_p = dir.0.join("sym_profile.json");
    let sym_l = dir.0.join("sym_ledger.jsonl");
    if let Err(e) = std::os::unix::fs::symlink(&real_f, &sym_p) { panic!("symlink: {e}"); }
    if let Err(e) = std::os::unix::fs::symlink(&real_f, &sym_l) { panic!("symlink: {e}"); }
    assert!(write_tune_profile_atomic(&sym_p, &entry).is_err());
    assert!(append_ledger_entry(&sym_l, &lrec).is_err());
    assert!(write_tune_profile_atomic(&real_f.join("child.json"), &entry).is_err());
    assert!(append_ledger_entry(&real_f.join("child.jsonl"), &lrec).is_err());

    // 2. Readerless FIFO target refused without blocking for both profile and ledger.
    let fifo_p = dir.0.join("fifo_profile.json");
    let fifo_l = dir.0.join("fifo_ledger.jsonl");
    for f in [&fifo_p, &fifo_l] {
        let st = std::process::Command::new("mkfifo").arg(f).status();
        assert!(st.is_ok_and(|s| s.success()), "mkfifo {} failed", f.display());
    }
    assert!(write_tune_profile_atomic(&fifo_p, &entry).is_err());
    assert!(append_ledger_entry(&fifo_l, &lrec).is_err());
}

#[test]
fn multi_length_panel_covers_all_t1_regimes_and_unwired_levers_fail_closed() {
    let base: Vec<u32> = (10..90).collect();
    let p1 = build_multi_length_panel(&base, &[101, 102, 103], 4096, 32, 256, false);
    let p2 = build_multi_length_panel(&base, &[201, 202, 203], 4096, 32, 256, false);
    assert_eq!(p1.micro.len(), PANEL_MICRO_TOKS); // 6 in 5..=7 (GGUF QMV vs GEMM)
    assert_eq!(p1.short.len(), PANEL_SHORT_TOKS); // 12 in 5..=16 (t1_gemm_min_m)
    assert_eq!(p1.medium.len(), PANEL_MEDIUM_TOKS); // 40 in 24..=64 (mm64 thresholds)
    assert_eq!(p1.long.len(), PANEL_LONG_TOKS); // 2560 > 2048 (prefill_chunk & split-K)
    assert_eq!(
        (p1.micro.len(), p1.short.len(), p1.medium.len(), p1.long.len()),
        (p2.micro.len(), p2.short.len(), p2.medium.len(), p2.long.len())
    );
    assert_ne!(p1.micro, p2.micro);
    assert_ne!(p1.short, p2.short);
    assert_ne!(p1.long, p2.long);
    let clamped = build_multi_length_panel(&base, &[101], 512, 32, 256, false);
    assert_eq!(clamped.long.len(), 512 - 32 - 8);

    // Unwired live levers (`spec_k`, `pruned_draft_head`) fail closed before eval_aba runs.
    struct UnwiredGuardMock { aba_calls: usize }
    impl LeverEvaluator for UnwiredGuardMock {
        fn check_lever_wired(&self, lever: &str) -> Result<(), String> {
            match lever {
                "spec_k" | "pruned_draft_head" => Err(format!("unwired {lever}")),
                _ => Ok(()),
            }
        }
        fn eval_aba(&mut self, _: &TuneConfig, _: &TuneConfig, _: usize, _: u64) -> Result<(Vec<TripletSample>, Option<String>), String> {
            self.aba_calls += 1;
            Ok((Vec::new(), None))
        }
        fn eval_held_out(&mut self, _: &TuneConfig, _: &TuneConfig, _: usize, _: u64) -> Result<(Vec<TripletSample>, Option<String>), String> {
            Ok((Vec::new(), None))
        }
        fn eval_quality_gates(&mut self, _: &TuneConfig, _: &TuneConfig, _: u64) -> Result<Option<(&'static str, String)>, String> {
            Ok(None)
        }
    }
    let dir = TempDir::new("unwired-levers");
    let ledger = dir.0.join("ledger.jsonl");
    let mut mock = UnwiredGuardMock { aba_calls: 0 };
    let init = TuneConfig { t1: T1Thresholds::DEFAULT, serve: ServeKnobs { spec_k: 1, ..ServeKnobs::default() } };
    let bounds = ModelKnobBounds { has_mtp: true, has_rmvf_table: true, tq4_supported: true, mtp_eval_wired: true, max_slots: 2, ..ModelKnobBounds::default() };
    let out = run_hill_climb(&mut mock, init, bounds, &sample_key("glm5"), &AbaBootstrapConfig::default(), &ledger, "rustymetal tune")
        .unwrap_or_else(|e| panic!("unwired hill climb: {e}"));
    let unwired_msgs: Vec<&String> = out.rejected_messages.iter().filter(|m| m.contains(": unwired_live_harness (")).collect();
    assert!(unwired_msgs.iter().any(|m| m.contains("lever spec_k=")));
    assert!(unwired_msgs.iter().any(|m| m.contains("lever pruned_draft_head=")));
    assert_eq!(mock.aba_calls + unwired_msgs.len(), out.evaluated_count);
}

#[path = "tests_panel.rs"]
mod tests_panel;
