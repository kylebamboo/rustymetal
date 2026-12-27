#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{MISSING, TmpPath, run_code};
use rustymetal::extent::{MountedExtentInfo, MountedExtentSummary};
use rustymetal::mtp::PrunedDraftHeadMode;
use rustymetal::preflight::autotune::TunedServeKnobs;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::profile::{
    ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs,
};

#[test]
fn extent_cli_help_and_slice1_conflict_refusals_exit_2() {
    for sub in ["generate", "serve"] {
        let (code, out, err) = run_code(&[sub, "--help"]);
        assert_eq!(code, Some(0), "`rustymetal {sub} --help` failed: {err}");
        let combined = format!("{out}\n{err}");
        for flag in ["--extent", "--extent-dir", "--mount-staging"] {
            assert!(combined.contains(flag), "`rustymetal {sub} --help` missing {flag}");
        }
    }

    // serve: --mount-staging requires --slots 1 in Slice 1 (explicit, default, auto, =value).
    for (args, expected) in [
        (
            vec!["serve", "--mount-staging", "/tmp/fake.extent.open", "--slots", "2", MISSING],
            "--mount-staging requires --slots 1 in Slice 1 (got --slots 2)",
        ),
        (
            vec!["serve", "--mount-staging=/tmp/fake.extent.open", MISSING],
            "--mount-staging requires --slots 1 in Slice 1 (got --slots 2)",
        ),
        (
            vec!["serve", "--mount-staging", "/tmp/fake.extent.open", "--slots", "auto", MISSING],
            "--mount-staging requires --slots 1 in Slice 1 (got --slots auto)",
        ),
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }

    // Empty value and duplicate --mount-staging refusals (both generate and serve, space and =value).
    for (args, expected) in [
        (vec!["serve", "--extent=", MISSING], "--extent needs a non-empty path"),
        (vec!["serve", "--extent-dir=", MISSING], "--extent-dir needs a non-empty path"),
        (vec!["serve", "--mount-staging=", "--slots", "1", MISSING], "--mount-staging needs a non-empty path"),
        (vec!["serve", "--extent", "", MISSING], "--extent needs a non-empty path"),
        (
            vec!["serve", "--mount-staging", "/tmp/a", "--mount-staging", "/tmp/b", "--slots", "1", MISSING],
            "--mount-staging may be specified at most once",
        ),
        (vec!["generate", "--extent=", MISSING, "hi"], "--extent needs a non-empty path"),
        (vec!["generate", "--extent-dir=", MISSING, "hi"], "--extent-dir needs a non-empty path"),
        (vec!["generate", "--mount-staging=", MISSING, "hi"], "--mount-staging needs a non-empty path"),
        (
            vec!["generate", "--mount-staging", "/tmp/a", "--mount-staging=/tmp/b", MISSING, "hi"],
            "--mount-staging may be specified at most once",
        ),
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }

    // serve: --extent incompatible combos exit 2 with pinned strings (=value, -m ALIAS=PATH,
    // multi -m, --lora-scaled, --lora-init-without-apply, bare --mtp, --mtp-model).
    for (args, expected) in [
        (
            vec!["serve", "--extent=/tmp/a.extent.gguf", "--lora", "/tmp/l", MISSING],
            "--extent cannot be combined with --lora in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--lora-scaled", "/tmp/l:0.5", MISSING],
            "--extent cannot be combined with --lora in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--lora-init-without-apply", MISSING],
            "--extent cannot be combined with --lora in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--mtp", "2", MISSING],
            "--extent cannot be combined with --mtp in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--mtp", MISSING],
            "--extent cannot be combined with --mtp in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--mtp-model", "/tmp/mtp.gguf", MISSING],
            "--extent cannot be combined with --mtp-model in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--models-config", "/tmp/m.json"],
            "--extent cannot be combined with --models-config in Slice 1",
        ),
        (
            vec!["serve", "--extent-dir=/tmp/exts", "-m", "a=/tmp/m1.gguf"],
            "--extent cannot be combined with -m ALIAS=PATH in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "-m", "/tmp/m1.gguf", "-m", "/tmp/m2.gguf"],
            "--extent cannot be combined with -m ALIAS=PATH in Slice 1",
        ),
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }

    // generate: --extent incompatible combos exit 2 with pinned strings (incl. =value, bare --mtp, --mtp-model).
    for (args, expected) in [
        (
            vec!["generate", "--extent=/tmp/a.extent.gguf", "--adapter", "/tmp/a", MISSING, "hi"],
            "--extent cannot be combined with --adapter in Slice 1",
        ),
        (
            vec!["generate", "--extent", "/tmp/a.extent.gguf", "--fuse-adapter", "/tmp/a", MISSING, "hi"],
            "--extent cannot be combined with --fuse-adapter in Slice 1",
        ),
        (
            vec!["generate", "--extent", "/tmp/a.extent.gguf", "--mtp", "2", MISSING, "hi"],
            "--extent cannot be combined with --mtp in Slice 1",
        ),
        (
            vec!["generate", "--extent-dir=/tmp/exts", "--mtp", MISSING, "hi"],
            "--extent cannot be combined with --mtp in Slice 1",
        ),
        (
            vec!["generate", "--extent", "/tmp/a.extent.gguf", "--mtp-model", "/tmp/mtp.gguf", MISSING, "hi"],
            "--extent cannot be combined with --mtp-model in Slice 1",
        ),
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }
}

#[test]
fn extent_serve_encoder_refusal_daemon_passthrough_and_tune_mtp_gate() {
    // 1. Bidirectional encoder model must refuse --extent pre-load (non-zero, pinned message).
    let enc_dir = TmpPath::dir("rmx-extent-cli", "enc");
    std::fs::write(enc_dir.join("config.json"), r#"{"model_type":"bert"}"#).unwrap();
    let enc_s = enc_dir.to_string_lossy().into_owned();
    let (code, _out, err) = run_code(&[
        "serve", "--port", "0", "--extent", "/tmp/a.extent.gguf", &enc_s,
    ]);
    assert_ne!(code, Some(0), "encoder serve with --extent must fail: {err}");
    assert!(
        err.contains("extent: REFUSED: --extent applies only to sparse MoE decoder models (arch=encoder)"),
        "unexpected encoder refusal stderr: {err}"
    );

    // 2. `daemon start --dry-run` passes through --extent / --extent-dir / --mount-staging after `--`.
    let fake_model = enc_dir.join("fake.gguf");
    std::fs::write(&fake_model, b"stub").unwrap();
    let fake_s = fake_model.to_string_lossy().into_owned();
    let (code, out, err) = run_code(&[
        "daemon", "start", "--dry-run", "--slots", "1", &fake_s, "--",
        "--extent", "/tmp/a.extent.gguf",
        "--extent-dir", "/tmp/extdir",
        "--mount-staging", "/tmp/stage.extent.open",
    ]);
    assert_eq!(code, Some(0), "`daemon start --dry-run` failed: out={out} err={err}");
    let combined = format!("{out}\n{err}");
    for needle in ["--extent", "/tmp/a.extent.gguf", "--extent-dir", "/tmp/extdir", "--mount-staging", "/tmp/stage.extent.open"] {
        assert!(combined.contains(needle), "dry-run missing {needle:?}: {combined}");
    }

    // 3. `apply_tuned_serve_knobs` skips `spec_k` and `pruned_draft_head` when extents are mounted.
    let mut cfg = ServeConfig {
        mounted_extents: Some(MountedExtentSummary {
            extents: vec![MountedExtentInfo {
                id: "ext1".into(),
                sha256: "a".repeat(64),
                layers: vec![0],
                experts_per_layer: vec![1],
                doc_count: 1,
            }],
            staging_mounted: false,
            staging: None,
            fingerprint_tag: "extents=0123456789abcdef".into(),
        }),
        ..Default::default()
    };
    let knobs = TunedServeKnobs {
        spec_k: Some(3),
        pruned_draft_head: Some("256"),
        ..Default::default()
    };
    let caps = ServeModelCapabilities {
        has_mtp: true,
        has_rmvf_table: true,
        requires_single_slot: false,
        supports_tq4_kv: false,
    };
    let applied = apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), caps);
    assert!(
        cfg.mtp_draft_k.is_none(),
        "tuned spec_k must NOT apply with mounted_extents; applied={applied:?}"
    );
    assert_eq!(
        cfg.pruned_draft_head,
        PrunedDraftHeadMode::Off,
        "tuned pruned_draft_head must NOT apply with mounted_extents; applied={applied:?}"
    );
    assert!(
        !applied.iter().any(|s| s.starts_with("spec_k=") || s.starts_with("pruned_draft_head=")),
        "applied must omit spec_k/pruned_draft_head: {applied:?}"
    );
}

#[test]
fn extent_s1b_cli_help_fast_mode_exit_2_and_receipt_contracts() {
    // 1. Top-level and per-subcommand `--help` exit 0.
    let (code, out, err) = run_code(&["extent", "--help"]);
    assert_eq!(code, Some(0), "`rustymetal extent --help` failed: {err}");
    let combined = format!("{out}\n{err}");
    for sub in ["init", "cache-teacher", "step", "exam", "seal"] {
        assert!(combined.contains(sub), "extent --help missing {sub}");
        let (sc, so, se) = run_code(&["extent", sub, "--help"]);
        assert_eq!(sc, Some(0), "`rustymetal extent {sub} --help` failed: {se}");
        assert!(!format!("{so}\n{se}").trim().is_empty());
    }

    // 2. `--fast` refusals on `cache-teacher`, `step`, `exam`: exit 2, EMPTY stdout (no JSON receipt), verbatim stderr.
    for (args, expected) in [
        (
            vec!["extent", "cache-teacher", "--model", MISSING, "--workspace", "/tmp/w", "--doc", MISSING, "--doc-id", "d1", "--fast"],
            "extent cache-teacher requires ExecMode::Exact (T2)",
        ),
        (
            vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--fast"],
            "extent step requires ExecMode::Exact (T2)",
        ),
        (
            vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING, "--fast"],
            "extent exam requires ExecMode::Exact (T2)",
        ),
        (
            vec!["extent", "cache-teacher", "--model", MISSING, "--workspace", "/tmp/w", "--doc", MISSING, "--doc-id", "d1", "--top-k", "32"],
            "extent cache-teacher: --top-k must be 64 in RMTCACHE v1",
        ),
    ] {
        let (c, o, e) = run_code(&args);
        assert_eq!(c, Some(2), "expected exit 2 for {args:?}, stderr={e}");
        assert!(o.trim().is_empty(), "exit 2 must emit NO stdout JSON receipt, got: {o:?}");
        assert!(e.contains(expected), "expected {expected:?} in stderr: {e}");
    }

    // 3. `extent step --offload-optimizer` & `extent seal --quant nvfp4`: exit 1, EMPTY stdout, verbatim stderr.
    let (c_opt, o_opt, e_opt) = run_code(&[
        "extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--offload-optimizer",
    ]);
    assert_eq!(c_opt, Some(1), "expected exit 1 for --offload-optimizer, stderr={e_opt}");
    assert!(o_opt.trim().is_empty(), "exit 1 must emit NO stdout JSON receipt, got: {o_opt:?}");
    assert!(
        e_opt.contains("extent: REFUSED: optimizer state offload/swapping is unsupported (Stream #4 must remain resident)"),
        "unexpected stderr: {e_opt}"
    );

    let (c_nv, o_nv, e_nv) = run_code(&[
        "extent", "seal", "--model", MISSING, "--workspace", "/tmp/w", "--output", "/tmp/out.extent.gguf", "--quant", "nvfp4",
    ]);
    assert_eq!(c_nv, Some(1), "expected exit 1 for --quant nvfp4, stderr={e_nv}");
    assert!(o_nv.trim().is_empty(), "exit 1 must emit NO stdout JSON receipt, got: {o_nv:?}");
    assert!(
        e_nv.contains("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)"),
        "unexpected stderr: {e_nv}"
    );

    // 4. Receipt JSON formatting contract: 1-line compact JSON with `"schema":"rustymetal.extent/1"`.
    let rcpt = rustymetal::extent::InitReceipt {
        extent_id: "demo".into(),
        workspace: "/tmp/demo.extent.open".into(),
        core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: "a".repeat(64),
        layers: [2, 3],
        experts_per_layer: 1,
        seal_at_docs: 4,
    };
    let line = rcpt.to_json_line();
    assert!(!line.contains('\n'), "receipt must be 1 line");
    assert!(line.contains("\"schema\":\"rustymetal.extent/1\""));
    assert!(line.contains("\"cmd\":\"init\""));
    assert!(line.contains("\"exit_code\":0"));

    // 5. Zero-weight pre-load exit-2 validation (empty stdout, BEFORE model load) across all 5 subcommands.
    let tmp = TmpPath::dir("rmx-ext-cli", "preload");
    let bad_anchors = tmp.join("bad_anchors.txt");
    std::fs::write(&bad_anchors, "only one line\n").unwrap();
    let bad_anchors_s = bad_anchors.to_string_lossy().into_owned();
    let huge_card = "x".repeat(16 * 1024 + 1);
    let cases: Vec<(Vec<&str>, &str)> = vec![
        // init
        (vec!["extent", "init", "-m", MISSING, "--workspace", "/tmp/w", "--layers", "bad"], "bad --layers"),
        (vec!["extent", "init", "--model", MISSING, "--workspace", "/tmp/w", "--layers", "2..3", "--experts-per-layer", "0"], "--experts-per-layer must be >= 1"),
        (vec!["extent", "init", "--model", MISSING, "--workspace", "/tmp/w", "--layers", "2..3", "--id", "BAD!"], "invalid extent_id"),
        (vec!["extent", "init", "--model=", "--workspace", "/tmp/w", "--layers", "2..3"], "non-empty value"),
        (vec!["extent", "init", "-m=", "--workspace", "/tmp/w", "--layers", "2..3"], "non-empty value"),
        (vec!["extent", "init", "--model", MISSING, "--workspace=", "--layers", "2..3"], "non-empty value"),
        (vec!["extent", "init", "--model", MISSING, "--workspace", "/tmp/w", "--layers", "2..3", "--index-card", &huge_card], "--index-card exceeds"),
        (vec!["extent", "init", "--model", MISSING, "--workspace", "/tmp/w", "--layers", "2..3", "--anchors", &bad_anchors_s], "expected 16 anchor probes"),
        // cache-teacher
        (vec!["extent", "cache-teacher", "-m", MISSING, "--workspace", "/tmp/w", "--doc", MISSING, "--doc-id", "d1", "--ctx", "0"], "--ctx must be >= 1"),
        (vec!["extent", "cache-teacher", "--model", MISSING, "--workspace", "/tmp/w", "--doc=", "--doc-id", "d1"], "non-empty value"),
        (vec!["extent", "cache-teacher", "--model", MISSING, "--workspace", "/tmp/w", "--doc", MISSING, "--doc-id="], "non-empty value"),
        // step
        (vec!["extent", "step", "-m", MISSING, "--workspace", "/tmp/w", "--run-exam"], "--run-exam requires --probes"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING], "require --run-exam"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--min-doc-recall", "0.5"], "require --run-exam"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--min-exam-score", "0.5"], "require --run-exam"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--l-start", "2", "--no-prefix-cache"], "--l-start cannot be combined with --no-prefix-cache"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--max-kl", "nan"], "--max-kl must be finite"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--max-ppl-rel", "nan"], "--max-ppl-rel must be finite"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--max-router-tv", "nan"], "--max-router-tv must be finite"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--min-router-jaccard", "nan"], "--min-router-jaccard must be finite"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--max-router-js", "nan"], "--max-router-js must be finite"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--epochs", "0"], "--epochs must be >= 1"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--lr", "-1"], "--lr must be finite >= 0"),
        (vec!["extent", "step", "--model", MISSING, "--workspace", "/tmp/w", "--weight-decay", "-0.1"], "--weight-decay must be finite >= 0"),
        // exam
        (vec!["extent", "exam", "-m", MISSING, "--probes", MISSING], "requires one of --workspace, --extent, or --extent-dir"),
        (vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--extent", "/tmp/a.extent.gguf", "--probes", MISSING], "--workspace cannot be combined with --extent or --extent-dir"),
        (vec!["extent", "exam", "--model", MISSING, "--extent=", "--probes", MISSING], "--extent needs a non-empty path"),
        (vec!["extent", "exam", "--model", MISSING, "--extent-dir=", "--probes", MISSING], "--extent-dir needs a non-empty path"),
        (vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING, "--min-doc-recall", "2.0"], "--min-doc-recall must be finite in [0, 1]"),
        (vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING, "--min-exam-score", "nan"], "--min-exam-score must be finite in [0, 1]"),
        (vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING, "--max-tokens", "0"], "--max-tokens must be >= 1"),
        // seal
        (vec!["extent", "seal", "-m", MISSING, "--workspace", "/tmp/w", "--output", "/tmp/o.extent.gguf", "--quant", "bogus"], "unknown seal --quant type"),
        (vec!["extent", "seal", "--model", MISSING, "--workspace", "/tmp/w", "--output="], "non-empty value"),
        (vec!["extent", "seal", "--model", MISSING, "--workspace", "/tmp/w", "--output", "/tmp/o.extent.gguf", "--target-core="], "non-empty value"),
    ];
    for (args, expected) in cases {
        let (c, o, e) = run_code(&args);
        assert_eq!(c, Some(2), "expected exit 2 for {args:?}, stdout={o:?} stderr={e:?}");
        assert!(o.trim().is_empty(), "exit 2 must emit empty stdout for {args:?}, got {o:?}");
        assert!(e.contains(expected), "expected {expected:?} in stderr for {args:?}, got {e:?}");
    }
}

#[test]
fn extent_s2a_cli_help_orphan_quant_transfer_fast_train_cpu_and_daemon() {
    // (a) `--help` lists Slice 2a flags across generate, serve, and extent subcommands.
    for (args, flags) in [
        (vec!["generate", "--help"], vec!["--allow-quant-transfer"]),
        (vec!["serve", "--help"], vec!["--allow-quant-transfer"]),
        (vec!["extent", "exam", "--help"], vec!["--allow-quant-transfer"]),
        (vec!["extent", "init", "--help"], vec!["--allow-t2-quant-backward"]),
        (vec!["extent", "step", "--help"], vec!["--allow-t2-quant-backward", "--fast-train"]),
    ] {
        let (code, out, err) = run_code(&args);
        assert_eq!(code, Some(0), "{args:?} failed: {err}");
        let combined = format!("{out}\n{err}");
        for flag in flags {
            assert!(combined.contains(flag), "{args:?} missing {flag}");
        }
    }

    // (b) Orphan `--allow-quant-transfer` exits 2 (empty stdout) pre-load across all 3 CLIs.
    let enc_dir = TmpPath::dir("rmx-ext-s2a-cli", "enc");
    std::fs::write(enc_dir.join("config.json"), r#"{"model_type":"bert"}"#).unwrap();
    let enc_s = enc_dir.to_string_lossy().into_owned();
    let orphan_cases: Vec<(Vec<&str>, &str)> = vec![
        (
            vec!["generate", "--allow-quant-transfer", MISSING, "hi"],
            "--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging",
        ),
        (
            vec!["serve", "--allow-quant-transfer", MISSING],
            "--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging",
        ),
        (
            vec!["serve", "--allow-quant-transfer", "-m", "a=/tmp/m1.gguf"],
            "--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging",
        ),
        (
            vec!["serve", "--allow-quant-transfer", "--models-config", "/tmp/m.json"],
            "--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging",
        ),
        (
            vec!["serve", "--allow-quant-transfer", &enc_s],
            "--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging",
        ),
        (
            vec!["extent", "exam", "--model", MISSING, "--workspace", "/tmp/w", "--probes", MISSING, "--allow-quant-transfer"],
            "extent exam: --allow-quant-transfer requires --extent or --extent-dir",
        ),
        // (c) `extent step --fast-train --cpu` exits 2 pre-load with empty stdout.
        (
            vec!["extent", "step", "-m", MISSING, "--workspace", "/tmp/w", "--fast-train", "--cpu"],
            "extent step: --fast-train requires Device::Gpu (cannot be combined with --cpu)",
        ),
    ];
    for (args, expected) in orphan_cases {
        let (c, o, e) = run_code(&args);
        assert_eq!(c, Some(2), "expected exit 2 for {args:?}, stdout={o:?} stderr={e:?}");
        assert!(o.trim().is_empty(), "exit 2 must emit empty stdout for {args:?}, got {o:?}");
        assert!(e.contains(expected), "expected {expected:?} in stderr for {args:?}, got {e:?}");
    }

    // (d) `daemon start --dry-run` passes through `--extent ... --allow-quant-transfer`.
    let fake_model = enc_dir.join("fake.gguf");
    std::fs::write(&fake_model, b"stub").unwrap();
    let fake_s = fake_model.to_string_lossy().into_owned();
    let (code, out, err) = run_code(&[
        "daemon", "start", "--dry-run", "--slots", "1", &fake_s, "--",
        "--extent", "/tmp/a.extent.gguf",
        "--allow-quant-transfer",
    ]);
    assert_eq!(code, Some(0), "`daemon start --dry-run` failed: out={out} err={err}");
    let combined = format!("{out}\n{err}");
    for needle in ["--extent", "/tmp/a.extent.gguf", "--allow-quant-transfer"] {
        assert!(combined.contains(needle), "dry-run missing {needle:?}: {combined}");
    }
}
