#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{MISSING, run_code};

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

    // serve: --mount-staging requires --slots 1 in Slice 1 (got --slots <N>).
    let (code, _out, err) = run_code(&[
        "serve", "--mount-staging", "/tmp/fake.extent.open", "--slots", "2", MISSING,
    ]);
    assert_eq!(code, Some(2), "expected exit 2, stderr={err}");
    assert!(
        err.contains("--mount-staging requires --slots 1 in Slice 1 (got --slots 2)"),
        "unexpected stderr: {err}"
    );

    // serve: default slots is 2 -> also refused for --mount-staging.
    let (code, _out, err) = run_code(&[
        "serve", "--mount-staging", "/tmp/fake.extent.open", MISSING,
    ]);
    assert_eq!(code, Some(2), "expected exit 2, stderr={err}");
    assert!(
        err.contains("--mount-staging requires --slots 1 in Slice 1 (got --slots 2)"),
        "unexpected stderr: {err}"
    );

    // serve: --extent incompatible combos exit 2 with pinned strings.
    for (args, expected) in [
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--lora", "/tmp/l", MISSING],
            "--extent cannot be combined with --lora in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--mtp", "2", MISSING],
            "--extent cannot be combined with --mtp in Slice 1",
        ),
        (
            vec!["serve", "--extent", "/tmp/a.extent.gguf", "--models-config", "/tmp/m.json"],
            "--extent cannot be combined with --models-config in Slice 1",
        ),
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }

    // generate: --extent incompatible combos exit 2 with pinned strings.
    for (args, expected) in [
        (
            vec!["generate", "--extent", "/tmp/a.extent.gguf", "--adapter", "/tmp/a", MISSING, "hi"],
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
    ] {
        let (code, _out, err) = run_code(&args);
        assert_eq!(code, Some(2), "expected exit 2 for {args:?}, stderr={err}");
        assert!(err.contains(expected), "expected {expected:?} in stderr: {err}");
    }
}
