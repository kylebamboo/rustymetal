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
