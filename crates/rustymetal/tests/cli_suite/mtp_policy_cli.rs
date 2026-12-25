#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! CLI parsing and refusal checks for `--mtp-min-accept` on `rustymetal serve` and `rustymetal generate`.

use std::process::Command;

fn run_bin(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args)
        .output()
        .expect("spawn rustymetal binary");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code(), stderr)
}

#[test]
fn mtp_min_accept_cli_refuses_invalid_and_accepts_valid_range() {
    let missing = "/nonexistent/rustymetal-mtp-min-accept-test-model.gguf";
    for bad in ["NaN", "inf", "-inf", "-0.1", "1.5", "abc"] {
        let inline = format!("--mtp-min-accept={bad}");
        for (label, args) in [
            ("serve", vec!["serve", "--mtp-min-accept", bad, missing]),
            ("serve inline", vec!["serve", inline.as_str(), missing]),
            ("generate", vec!["generate", "--mtp-min-accept", bad, missing, "hi"]),
            ("generate inline", vec!["generate", inline.as_str(), missing, "hi"]),
        ] {
            let (code, stderr) = run_bin(&args);
            assert_eq!(
                code,
                Some(2),
                "{label} ({bad}): expected exit 2, got {code:?}; stderr:\n{stderr}"
            );
            assert!(
                stderr.contains("--mtp-min-accept") && stderr.contains("[0, 1]"),
                "{label} ({bad}): unexpected stderr:\n{stderr}"
            );
        }
    }

    // Bare trailing `--mtp-min-accept` without a value must also exit 2.
    for (label, args) in [
        ("serve bare", vec!["serve", "--mtp-min-accept"]),
        ("generate bare", vec!["generate", "--mtp-min-accept"]),
    ] {
        let (code, stderr) = run_bin(&args);
        assert_eq!(code, Some(2), "{label}: expected exit 2, got {code:?}; stderr:\n{stderr}");
        assert!(stderr.contains("--mtp-min-accept needs a value"), "{label}: stderr:\n{stderr}");
    }

    for good in ["0.0", "0.12", "0.5", "1.0"] {
        for (label, args) in [
            ("serve", vec!["serve", "--port", "0", "--mtp", "2", "--mtp-min-accept", good, missing]),
            ("generate", vec!["generate", "--mtp", "2", "--mtp-min-accept", good, missing, "hi"]),
        ] {
            let (code, stderr) = run_bin(&args);
            assert_ne!(
                code,
                Some(2),
                "{label} --mtp-min-accept {good}: should pass flag validation (fail only on missing model); stderr:\n{stderr}"
            );
        }
    }
}

#[test]
fn mtp_min_accept_models_config_cli_refusal_and_file_validation() {
    // Passing --mtp-min-accept on the command line alongside --models-config is refused pre-read,
    // pointing to `"mtp_min_accept"` in the config file.
    let (code, stderr) = run_bin(&[
        "serve",
        "--models-config",
        "/nonexistent/rustymetal-mtp-min-accept-models.json",
        "--port",
        "0",
        "--mtp-min-accept",
        "0.25",
    ]);
    assert_ne!(code, Some(0), "expected failure, got {code:?}; stderr:\n{stderr}");
    assert!(
        stderr.contains("--mtp-min-accept (set") && stderr.contains("mtp_min_accept"),
        "expected models-config refusal naming mtp_min_accept, got:\n{stderr}"
    );

    // Out-of-range `"mtp_min_accept"` inside a `--models-config` JSON file refuses with exit 2.
    let dir = std::env::temp_dir().join(format!("rustymetal_mtp_min_accept_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad_cfg = dir.join("bad_mtp_min_accept.json");
    std::fs::write(
        &bad_cfg,
        r#"{ "models": [ { "alias": "a", "path": "/nonexistent/a.gguf", "mtp_min_accept": 1.5 } ] }"#,
    )
    .unwrap();
    let (code, stderr) = run_bin(&["serve", "--models-config", bad_cfg.to_str().unwrap(), "--port", "0"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, Some(2), "expected exit 2 on invalid JSON mtp_min_accept, got {code:?}; stderr:\n{stderr}");
    assert!(
        stderr.contains("--mtp-min-accept must be in [0, 1]"),
        "expected pinned range message, got:\n{stderr}"
    );
}

#[test]
fn pruned_draft_head_cli_refuses_invalid_with_pinned_string_and_exit_2() {
    let missing = "/nonexistent/rustymetal-pruned-head-test-model.gguf";
    for bad in ["128", "1024", "yes", "AUTO"] {
        let want = format!("serve: --pruned-draft-head must be off, 256, 512, or auto, got \"{bad}\"");
        let inline = format!("--pruned-draft-head={bad}");
        for (label, args) in [
            ("split", vec!["serve", "--pruned-draft-head", bad, missing]),
            ("inline", vec!["serve", inline.as_str(), missing]),
        ] {
            let (code, stderr) = run_bin(&args);
            assert_eq!(code, Some(2), "{label} ({bad}): expected exit 2, got {code:?}; stderr:\n{stderr}");
            assert!(stderr.contains(&want), "{label} ({bad}): expected {want:?}, got:\n{stderr}");
        }
    }

    for (args, expected) in [
        (vec!["serve", "--pruned-draft-head", "off", missing], None),
        (vec!["serve", "--pruned-draft-head", "256", "--mtp", "2", missing], None),
        (vec!["serve", "--pruned-draft-head", "512", "--mtp", "2", missing], None),
        (vec!["serve", "--pruned-draft-head", "auto", "--mtp", "2", missing], None),
        (vec!["generate", "--pruned-draft-head", "off", missing, "hi"], None),
        (vec!["generate", "--pruned-draft-head", "256", "--mtp", "2", missing, "hi"],
         Some("--pruned-draft-head requires --draft-head in generate")),
    ] {
        let (code, stderr) = run_bin(&args);
        if let Some(message) = expected {
            assert_eq!((code, stderr.trim()), (Some(2), message), "{args:?}");
        } else {
            assert_eq!(code, Some(1), "{args:?}: expected missing model error: {stderr}");
        }
    }

    // --models-config refuses --pruned-draft-head on CLI and rejects bad JSON with exit 2.
    let (code, stderr) = run_bin(&[
        "serve",
        "--models-config",
        "/nonexistent/rustymetal-pruned-head-models.json",
        "--port",
        "0",
        "--pruned-draft-head",
        "256",
    ]);
    assert_ne!(code, Some(0));
    assert!(
        stderr.contains("--pruned-draft-head (set") && stderr.contains("pruned_draft_head"),
        "expected models-config refusal naming pruned_draft_head, got:\n{stderr}"
    );

    let dir = std::env::temp_dir().join(format!("rustymetal_pruned_head_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad_cfg = dir.join("bad_pruned_head.json");
    std::fs::write(
        &bad_cfg,
        r#"{ "models": [ { "alias": "a", "path": "/nonexistent/a.gguf", "pruned_draft_head": "128" } ] }"#,
    )
    .unwrap();
    let (code, stderr) = run_bin(&["serve", "--models-config", bad_cfg.to_str().unwrap(), "--port", "0"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, Some(2), "expected exit 2 on invalid JSON pruned_draft_head, got {code:?}; stderr:\n{stderr}");
    assert!(
        stderr.contains("serve: --pruned-draft-head must be off, 256, 512, or auto, got \"128\""),
        "expected pinned message, got:\n{stderr}"
    );
}
