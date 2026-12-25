//! Unit tests for `cli-tune-panel-gguf-m5-7`:
//! 1. `MultiLengthPanel` 4-regime lengths (`micro = 6` in `5..=7`, `short = 12`, `medium = 40`,
//!    `long = 2560`) with cold per-triplet nonces.
//! 2. GGUF `t1_gemm_min_m` candidate deduplication (`{5, 8}` only on GGUF vs `{5, 8, 12, 16}` on
//!    dense float safetensors).
//! 3. Upfront read-only `validate_output_paths` fail-fast on symlink parents, nested nonexistent
//!    dirs under symlink parents, non-directory parents, and symlink/FIFO targets without creating
//!    any files or directories.

use super::super::profile_io::validate_output_paths;
use super::super::runner::{
    PANEL_LONG_TOKS, PANEL_MEDIUM_TOKS, PANEL_MICRO_TOKS, PANEL_SHORT_TOKS,
    build_multi_length_panel, is_gguf_model_path,
};
use super::super::{ModelKnobBounds, TuneConfig, closed_lever_candidates};
use super::TempDir;
use rustymetal::T1Thresholds;
use std::fs;
use std::path::Path;

#[test]
fn multi_length_panel_includes_gguf_micro_m5_7_and_dedupes_gguf_gemm_min_m() {
    // 1. `MultiLengthPanel` covers `micro = 6` (inside GGUF QMV/GEMM crossover 5..=7),
    //    `short = 12`, `medium = 40`, and `long = 2560`.
    assert!((5..=7).contains(&PANEL_MICRO_TOKS));
    let base: Vec<u32> = (10..110).collect();
    let p1 = build_multi_length_panel(&base, &[101, 102, 103], 4096, 32, 256, false);
    let p2 = build_multi_length_panel(&base, &[201, 202, 203], 4096, 32, 256, false);
    assert_eq!(p1.micro.len(), 6);
    assert_eq!(p1.short.len(), PANEL_SHORT_TOKS);
    assert_eq!(p1.medium.len(), PANEL_MEDIUM_TOKS);
    assert_eq!(p1.long.len(), PANEL_LONG_TOKS);
    assert_eq!(
        (p1.micro.len(), p1.short.len(), p1.medium.len(), p1.long.len()),
        (p2.micro.len(), p2.short.len(), p2.medium.len(), p2.long.len())
    );
    assert_ne!(p1.micro, p2.micro);
    let clamped = build_multi_length_panel(&base, &[101], 512, 32, 256, false);
    assert_eq!(clamped.micro.len(), 6);
    assert_eq!(clamped.short.len(), 12);
    assert_eq!(clamped.medium.len(), 40);
    assert_eq!(clamped.long.len(), 512 - 32 - 8);

    // 2. GGUF vs dense safetensors `t1_gemm_min_m` candidate filtering.
    assert!(is_gguf_model_path(Path::new("/models/Qwen3-8B-Q6_K.gguf")));
    assert!(is_gguf_model_path(Path::new("/models/MODEL.GGUF")));
    assert!(!is_gguf_model_path(Path::new("/models/qwen3-bf16-hf")));

    let default_cfg = TuneConfig::default();
    assert_eq!(default_cfg.t1.t1_gemm_min_m, 8);

    let gguf_bounds = ModelKnobBounds { is_gguf: true, metric_profile: rustymetal::preflight::autotune::ServeProfile::Interactive, ..ModelKnobBounds::default() };
    let gguf_gemm: Vec<u32> = closed_lever_candidates(&default_cfg, gguf_bounds)
        .into_iter()
        .filter(|c| c.lever == "t1_gemm_min_m")
        .map(|c| c.config.t1.t1_gemm_min_m)
        .collect();
    assert_eq!(gguf_gemm, vec![5], "GGUF must emit only 5 vs default 8 (omitting 12, 16)");

    let mut cfg_m5 = default_cfg.clone();
    cfg_m5.t1 = T1Thresholds { t1_gemm_min_m: 5, ..T1Thresholds::DEFAULT };
    let gguf_from_5: Vec<u32> = closed_lever_candidates(&cfg_m5, gguf_bounds)
        .into_iter()
        .filter(|c| c.lever == "t1_gemm_min_m")
        .map(|c| c.config.t1.t1_gemm_min_m)
        .collect();
    assert_eq!(gguf_from_5, vec![8], "GGUF from 5 must emit only 8 (omitting 12, 16)");

    let dense_bounds = ModelKnobBounds { metric_profile: rustymetal::preflight::autotune::ServeProfile::Interactive, ..ModelKnobBounds::default() };
    let dense_gemm: Vec<u32> = closed_lever_candidates(&default_cfg, dense_bounds)
        .into_iter()
        .filter(|c| c.lever == "t1_gemm_min_m")
        .map(|c| c.config.t1.t1_gemm_min_m)
        .collect();
    assert_eq!(dense_gemm, vec![5, 12, 16], "dense float models keep full {{5, 8, 12, 16}}");
}

#[test]
fn validate_output_paths_fails_fast_on_symlink_parents_and_non_regular_targets_without_creating_files() {
    let dir = TempDir::new("validate-out");
    let real_dir = dir.0.join("real_dir");
    if let Err(e) = fs::create_dir_all(&real_dir) {
        panic!("mkdir real_dir: {e}");
    }
    let sym_dir = dir.0.join("sym_dir");
    if let Err(e) = std::os::unix::fs::symlink(&real_dir, &sym_dir) {
        panic!("symlink dir: {e}");
    }
    let good_out = real_dir.join("new_sub").join("tune_profile.json");
    let good_ledger = real_dir.join("new_sub").join("ledger.jsonl");

    // 1. Valid path under real directory (even nonexistent subdir) succeeds WITHOUT creating files/dirs.
    assert!(validate_output_paths(&good_out, &good_ledger).is_ok());
    assert!(!real_dir.join("new_sub").exists(), "validate_output_paths must not create directories");
    assert!(!good_out.exists(), "validate_output_paths must not create out file");
    assert!(!good_ledger.exists(), "validate_output_paths must not create ledger file");

    // 2. Direct symlink parent (e.g. macOS `/tmp -> private/tmp`) rejected for `--out` and `--ledger`.
    let sym_out = sym_dir.join("tune_profile.json");
    let sym_ledger = sym_dir.join("ledger.jsonl");
    assert!(validate_output_paths(&sym_out, &good_ledger).is_err());
    assert!(validate_output_paths(&good_out, &sym_ledger).is_err());
    assert!(!sym_out.exists() && !sym_ledger.exists());

    // 3. Nonexistent nested subdir under a symlink parent also rejected without creating anything.
    let nested_sym_out = sym_dir.join("nested").join("tune_profile.json");
    assert!(validate_output_paths(&nested_sym_out, &good_ledger).is_err());
    assert!(!real_dir.join("nested").exists(), "must not create dirs through symlink parent");

    // 4. Non-directory parent (regular file) rejected for both paths.
    let regular_f = real_dir.join("not_a_dir.txt");
    if let Err(e) = fs::write(&regular_f, b"hi") {
        panic!("write file: {e}");
    }
    assert!(validate_output_paths(&regular_f.join("profile.json"), &good_ledger).is_err());
    assert!(validate_output_paths(&good_out, &regular_f.join("ledger.jsonl")).is_err());

    // 5. Symlink target & readerless FIFO target rejected without blocking or mutating disk.
    let sym_target = real_dir.join("sym_target.json");
    if let Err(e) = std::os::unix::fs::symlink(&regular_f, &sym_target) {
        panic!("symlink target: {e}");
    }
    assert!(validate_output_paths(&sym_target, &good_ledger).is_err());
    assert!(validate_output_paths(&good_out, &sym_target).is_err());

    let fifo_target = real_dir.join("fifo_target");
    let st = std::process::Command::new("mkfifo").arg(&fifo_target).status();
    assert!(st.is_ok_and(|s| s.success()), "mkfifo failed");
    assert!(validate_output_paths(&fifo_target, &good_ledger).is_err());
    assert!(validate_output_paths(&good_out, &fifo_target).is_err());
    assert!(!real_dir.join("new_sub").exists());
}

#[test]
fn tune_profile_aliases_and_duplicate_model_refusal() {
    use super::super::profile_io::ServeKnobs;
    use super::super::{PROFILE_CANDIDATES, TUNE_DUP_MODEL_REFUSAL, parse_args};
    use rustymetal::preflight::autotune::ServeProfile;

    assert_eq!(PROFILE_CANDIDATES, ServeProfile::ALL_NAMES);
    assert_eq!(ServeKnobs::default().profile, "auto");

    // Canonical names parse cleanly without deprecation notes.
    for (name, want) in [
        ("auto", ServeProfile::Auto),
        ("interactive", ServeProfile::Interactive),
        ("code", ServeProfile::Code),
        ("desktop", ServeProfile::Desktop),
        ("team", ServeProfile::Team),
        ("batch", ServeProfile::Batch),
    ] {
        let parsed = parse_args(&["--profile".into(), name.into(), "-m".into(), "/tmp/m.gguf".into()])
            .unwrap_or_else(|e| panic!("canonical --profile {name} failed: {e}"));
        assert_eq!(parsed.profile, want);
        assert_eq!(parsed.profile_legacy_note, None);
    }

    // Legacy aliases map to canonical ServeProfile with exact verbatim deprecation note.
    for (old, want, canon) in [
        ("latency", ServeProfile::Interactive, "interactive"),
        ("balanced", ServeProfile::Auto, "auto"),
        ("throughput", ServeProfile::Batch, "batch"),
    ] {
        let parsed = parse_args(&[format!("--profile={old}"), "/tmp/m.gguf".into()])
            .unwrap_or_else(|e| panic!("legacy --profile={old} failed: {e}"));
        assert_eq!(parsed.profile, want);
        assert_eq!(
            parsed.profile_legacy_note.as_deref(),
            Some(format!("tune: note: --profile '{old}' is deprecated; mapped to '{canon}'").as_str())
        );
    }

    // Invalid profile fails closed with canonical pinned string.
    assert_eq!(
        parse_args(&["--profile".into(), "turbo".into()]).err().as_deref(),
        Some("unknown --profile \"turbo\" (expected auto, interactive, code, desktop, team, or batch)")
    );

    // Duplicate model refused in all 4 orders with exact verbatim refusal.
    for dup in [
        &["/a.gguf", "-m", "/b.gguf"][..],
        &["-m", "/a.gguf", "/b.gguf"][..],
        &["-m", "/a.gguf", "--model=/b.gguf"][..],
        &["/a.gguf", "/b.gguf"][..],
    ] {
        let argv: Vec<String> = dup.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(parse_args(&argv).err().as_deref(), Some(TUNE_DUP_MODEL_REFUSAL), "{dup:?}");
    }
}

#[test]
fn shape_first_candidates_prune_unreachable_dispatch_paths() {
    use rustymetal::preflight::autotune::ServeProfile;
    let mut cfg = TuneConfig::default();
    cfg.serve.spec_k = 2;
    let mut bounds = ModelKnobBounds {
        has_mtp: true,
        has_rmvf_table: true,
        tq4_supported: true,
        mtp_eval_wired: true,
        supports_batched_decode: true,
        supports_flash: true,
        has_flash_splitk: true,
        is_gguf: true,
        is_moe: true,
        ..ModelKnobBounds::default()
    };
    let levers = |cfg: &TuneConfig, bounds| {
        let mut names: Vec<_> = closed_lever_candidates(cfg, bounds).iter().map(|c| c.lever).collect();
        names.dedup();
        names
    };
    assert_eq!(levers(&cfg, bounds), [
        "slots", "spec_k", "pruned_draft_head", "attn", "prefill_chunk",
        "flash_decode_splitk_target_tgs", "t1_gemm_min_m", "t1_gemm_mm64_min_m",
        "t1_gguf_act_mm64_min_rows", "t1_moe_mm_min_rows",
    ]);
    cfg.serve.spec_k = 0;
    let names = levers(&cfg, bounds);
    assert!(names.contains(&"kv_quant"));
    assert!(!names.contains(&"pruned_draft_head"));
    assert!(!names.contains(&"t1_gemm_min_m"));
    cfg.serve.kv_quant = "tq4".into();
    assert!(!levers(&cfg, bounds).contains(&"spec_k"));
    bounds.is_moe = false;
    bounds.has_flash_splitk = false;
    bounds.supports_batched_decode = false;
    cfg.serve.spec_k = 2;
    cfg.serve.slots = 4;
    let names = levers(&cfg, bounds);
    for dead in ["slots", "t1_gemm_min_m", "t1_moe_mm_min_rows", "flash_decode_splitk_target_tgs"] {
        assert!(!names.contains(&dead));
    }
    bounds.metric_profile = ServeProfile::Interactive;
    assert!(levers(&cfg, bounds).contains(&"t1_gemm_min_m"));
}

#[test]
fn long_ctx_switch_and_automatic_probe_respect_context_budget() {
    use super::super::parse_args;
    assert!(parse_args(&["--long-ctx".into()]).is_ok_and(|args| args.long_ctx));
    assert_eq!(
        parse_args(&["--long-ctx=true".into()]).unwrap_err(),
        "usage: tune --model <PATH|NAME> [OPTIONS]"
    );
    assert_eq!(
        parse_args(&["--ctx=512".into(), "--steps=504".into()]).unwrap_err(),
        "tune: --ctx must leave room for --steps and 8 reserved tokens"
    );
    assert_eq!(
        parse_args(&["--ctx=2600".into(), "--steps=32".into(), "--long-ctx".into()]).unwrap_err(),
        "tune: --long-ctx requires more than 2560 prompt tokens after --steps and 8 reserved tokens"
    );
    assert!(parse_args(&["--ctx=2601".into(), "--steps=32".into(), "--long-ctx".into()]).is_ok());
    let panel = |ctx, steps, deep| build_multi_length_panel(&[3; 4], &[7], ctx, steps, 8, deep);
    assert_eq!(panel(4096, 32, false).long.len(), 2560);
    assert_eq!(panel(3072, 32, false).long.len(), 2560);
    assert_eq!(panel(512, 32, false).long.len(), 472);
    assert_eq!(panel(16383, 32, false).deep, None);
    assert_eq!(panel(16384, 32, false).deep.map(|p| p.len()), Some(8192));
    assert_eq!(panel(4096, 32, true).deep.map(|p| p.len()), Some(4056));
    assert_eq!(panel(512, 32, true).deep, None);
}

#[test]
fn tune_profile_round_trips_attention_and_moe_threshold() {
    use super::super::profile_io::{ServeKnobs, TuneProfileEntry, write_tune_profile_atomic};
    use rustymetal::preflight::autotune::{TuneProfileEntryOutcome, TuneProfileKey, resolve_tune_profile_entry};
    use rustymetal::{AttnImpl, ExecMode};

    let dir = TempDir::new("attn-moe-profile");
    let path = dir.0.join("tune_profile.json");
    let key = TuneProfileKey::default();
    let mut entry = TuneProfileEntry {
        key: key.clone(),
        t1_thresholds: T1Thresholds { t1_moe_mm_min_rows: 8, ..T1Thresholds::DEFAULT },
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1,
    };
    for (name, expected) in [("exact", AttnImpl::Exact), ("flash", AttnImpl::Flash)] {
        entry.serve_knobs.attn = name.into();
        assert!(write_tune_profile_atomic(&path, &entry).is_ok());
        let TuneProfileEntryOutcome::Applied(loaded) =
            resolve_tune_profile_entry(Some(&path), &key, ExecMode::Fast, false, false)
        else { panic!("valid profile failed to load"); };
        assert_eq!(loaded.t1_thresholds, entry.t1_thresholds);
        assert_eq!(loaded.serve_knobs.and_then(|k| k.attn), Some(expected));
    }
    entry.serve_knobs.attn = "invalid".into();
    assert!(write_tune_profile_atomic(&path, &entry).is_ok());
    assert_eq!(
        resolve_tune_profile_entry(Some(&path), &key, ExecMode::Fast, false, false),
        TuneProfileEntryOutcome::Ignored {
            warning: "serve: ignoring tune_profile.json entry (invalid serve_knobs.attn); using default static T1".into(),
        },
    );
}
