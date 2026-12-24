#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Live subprocess CLI matrix tests for `cli-unify-profile-spec-memory-vocab` (Slice 2):
//! - `serve`: `--mtp K` space/inline parsing + `<= 3` check, `--mtp K > 0` + `--draft-model`/`-md`
//!   exit-2 refusal, `--draft-k` alias, `--models-config` `"mtp_draft_k"` + `"draft_model"` exit-2
//!   refusal, and strict 6-name `--profile` rejection of legacy `tune` aliases.
//! - `generate`: `-md`/`--model-draft`, `--draft-max`, `--lora` symmetry & exit-2 mutexes.
//! - `daemon start`: `--parallel` & `flag=val` acceptance, positional/passthrough handling, and
//!   exit-2 refusals on `--host=`, bool `=val`, and duplicate model.
//! - `tune`: canonical & legacy `--profile` aliases (with exact deprecation note) + all 4
//!   duplicate-model order refusals.

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::json::{self, Json};
use std::fs;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

#[test]
fn slice2_serve_generate_daemon_and_tune_exit2_matrix() {
    let mtp_draft_msg = "--mtp cannot be combined with --draft-model (choose one speculative decoder)";

    // 1. `serve`: `--mtp K` space-separated & `=val`, `<= 3` bound, `--draft-model` mutex, strict `--profile`.
    for (args, needle) in [
        (&["serve", "--mtp", "2", "--draft-model", "/nonexistent/d.gguf", MISSING][..], mtp_draft_msg),
        (&["serve", "--mtp", "-md", "/nonexistent/d.gguf", MISSING][..], mtp_draft_msg),
        (&["serve", "--mtp=1", "--model-draft=/nonexistent/d.gguf", MISSING][..], mtp_draft_msg),
        (&["serve", "--mtp=99", MISSING][..], "--mtp: expected 0, 1, 2, or 3, got \"99\""),
        (
            &["serve", "--profile", "latency", MISSING][..],
            "unknown --profile \"latency\" (expected auto, interactive, code, desktop, team, or batch)",
        ),
        (
            &["serve", "--profile=balanced", MISSING][..],
            "unknown --profile \"balanced\" (expected auto, interactive, code, desktop, team, or batch)",
        ),
        (
            &["serve", "--profile", "throughput", MISSING][..],
            "unknown --profile \"throughput\" (expected auto, interactive, code, desktop, team, or batch)",
        ),
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }

    // `serve --mtp 2 <MISSING>` consumes `"2"` as depth (not positional model), and `--mtp 0`/`--no-mtp`
    // + `-md` + `--draft-k 4` pass parse checks (failing later on MISSING model load, not exit 2).
    for args in [
        &["serve", "--port", "0", "--mtp", "2", MISSING][..],
        &["serve", "--port", "0", "--mtp", "0", "--draft-model", "/nonexistent/d.gguf", MISSING][..],
        &["serve", "--port", "0", "--no-mtp", "-md", "/nonexistent/d.gguf", "--draft-k", "4", MISSING][..],
        &["serve", "--port", "0", "-md=/nonexistent/d.gguf", "--draft-k=3", MISSING][..],
    ] {
        let (code, _, err) = run_code(args);
        assert_ne!(code, Some(2), "{args:?}: unexpected parse exit 2: {err}");
        assert!(!err.contains("unexpected extra positional") && !err.contains("--mtp cannot"), "{args:?}: {err}");
    }

    // `--models-config` refuses `"mtp_draft_k" (> 0)` + `"draft_model"` with exit 2 and refuses CLI `--draft-k`.
    let cfg_path = TmpPath::new("slice2_mc", "models.json");
    fs::write(
        &cfg_path,
        r#"{"models":[{"alias":"a","path":"/nonexistent/a.gguf","mtp_draft_k":2,"draft_model":"/nonexistent/d.gguf"}]}"#,
    )
    .unwrap();
    let (code, _, err) = run_code(&["serve", "--models-config", cfg_path.to_str().unwrap()]);
    assert_eq!(code, Some(2), "models-config mtp+draft: {err}");
    assert!(
        err.contains(
            "models[0]: \"mtp_draft_k\" (> 0) cannot be combined with \"draft_model\" (choose one speculative decoder)"
        ),
        "got: {err}"
    );
    let (_, _, mc_dk) = run_code(&["serve", "--models-config", cfg_path.to_str().unwrap(), "--draft-k", "2"]);
    assert!(mc_dk.contains("--draft-k (no --models-config equivalent)"), "got: {mc_dk}");

    // 2. `generate`: `-md`/`--model-draft`, `--draft-max`, `--lora` symmetry & exit-2 mutexes.
    for (args, needle) in [
        (&["generate", "--mtp", "2", "-md", "/nonexistent/d.gguf", MISSING, "hi"][..], mtp_draft_msg),
        (&["generate", "--mtp=1", "--model-draft=/nonexistent/d.gguf", MISSING, "hi"][..], mtp_draft_msg),
        (&["generate", "--mtp=2", "--lora", "/nonexistent/ad", MISSING, "hi"][..], "--mtp cannot be combined with --adapter"),
        (&["generate", "--fuse-adapter", "/nonexistent/a", "--lora", "/nonexistent/b", MISSING, "hi"][..], "--fuse-adapter cannot be combined with --adapter"),
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }
    let (code, _, err) = run_code(&["generate", "--no-mtp", "-md", "/nonexistent/d.gguf", "--draft-max", "3", MISSING, "hi"]);
    assert_ne!(code, Some(2), "generate --no-mtp -md --draft-max unexpected exit 2: {err}");
    assert!(err.contains(MISSING), "expected load error for MISSING, got: {err}");

    // 3. `daemon start --dry-run --json`: accepts `--parallel` & `flag=val`, preserves positional `=` & `--`.
    let td = TmpPath::dir("slice2_daemon", "xdg");
    let run_daemon = |extra: &[&str]| {
        let out = Command::new(bin())
            .args(extra)
            .env("XDG_CONFIG_HOME", &*td)
            .env("XDG_STATE_HOME", &*td)
            .env_remove("RUSTYMETAL_API_KEY")
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let (code, stdout, stderr) = run_daemon(&[
        "daemon", "start", "--dry-run", "--json", "--host=127.0.0.1", "--port=8091",
        "--alias=demo", "--ctx-size=4096", "--parallel=4", "-m=/tmp/m.gguf", "--", "--profile=code",
    ]);
    assert_eq!(code, Some(0), "stderr={stderr}");
    let doc = json::parse(&stdout).unwrap();
    assert_eq!(doc.get("host").and_then(Json::as_str), Some("127.0.0.1"));
    assert_eq!(doc.get("port").and_then(Json::as_u64), Some(8091));
    assert_eq!(doc.get("model").and_then(Json::as_str), Some("/tmp/m.gguf"));
    let spawn_args: Vec<&str> = doc
        .get("args")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .filter_map(Json::as_str)
        .collect();
    assert!(spawn_args.windows(2).any(|w| w == ["--slots", "4"]), "{spawn_args:?}");
    assert!(spawn_args.contains(&"--profile=code"), "{spawn_args:?}");

    // Positional model containing `=` is handled before `split_once('=')`, and `--parallel 2` works.
    let (code_eq, stdout_eq, stderr_eq) = run_daemon(&[
        "daemon", "start", "--dry-run", "--json", "--parallel", "2", "dir=v1/model.gguf",
    ]);
    assert_eq!(code_eq, Some(0), "stderr={stderr_eq}");
    let doc_eq = json::parse(&stdout_eq).unwrap();
    assert_eq!(doc_eq.get("model").and_then(Json::as_str), Some("dir=v1/model.gguf"));

    // Invalid daemon start flags fail closed with exit 2.
    for bad in [
        &["daemon", "start", "--dry-run", "--host=", "/tmp/a.gguf"][..],
        &["daemon", "start", "--dry-run=1", "/tmp/a.gguf"][..],
        &["daemon", "start", "--dry-run", "--json=true", "/tmp/a.gguf"][..],
        &["daemon", "start", "--dry-run", "--allow-unauthenticated-bind=1", "/tmp/a.gguf"][..],
        &["daemon", "start", "--dry-run", "/tmp/a.gguf", "-m", "/tmp/b.gguf"][..],
        &["daemon", "start", "--dry-run", "-m", "/tmp/a.gguf", "/tmp/b.gguf"][..],
        &["daemon", "start", "--dry-run", "-m", "/tmp/a.gguf", "--model=/tmp/b.gguf"][..],
        &["daemon", "start", "--dry-run", "/tmp/a.gguf", "/tmp/b.gguf"][..],
    ] {
        let (c, _, e) = run_daemon(bad);
        assert_eq!(c, Some(2), "{bad:?}: expected exit 2, got {c:?}: {e}");
    }

    // 4. `tune`: legacy alias deprecation note, strict invalid profile refusal, and all 4 dup-model orders.
    let (code_bad_p, _, err_bad_p) = run_code(&["tune", "--profile", "turbo", "-m", MISSING]);
    assert_eq!(code_bad_p, Some(2), "{err_bad_p}");
    assert!(
        err_bad_p.contains("unknown --profile \"turbo\" (expected auto, interactive, code, desktop, team, or batch)"),
        "got: {err_bad_p}"
    );
    let (_, _, leg_err) = run_full(&["tune", "--profile", "latency", "--dry-run", "-m", MISSING]);
    assert!(
        leg_err.contains("tune: note: --profile 'latency' is deprecated; mapped to 'interactive'"),
        "expected legacy deprecation note in stderr, got: {leg_err}"
    );
    let dup_msg = "tune: duplicate model (pass either positional <model> or a single -m/--model)";
    for dup in [
        &["tune", "/a.gguf", "-m", "/b.gguf"][..],
        &["tune", "-m", "/a.gguf", "/b.gguf"][..],
        &["tune", "-m", "/a.gguf", "--model=/b.gguf"][..],
        &["tune", "/a.gguf", "/b.gguf"][..],
    ] {
        let (c, _, e) = run_code(dup);
        assert_eq!(c, Some(2), "{dup:?}: expected exit 2, got {c:?}: {e}");
        assert!(e.contains(dup_msg), "{dup:?}: expected {dup_msg:?} in {e:?}");
    }
}
