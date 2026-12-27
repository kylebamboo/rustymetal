#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression tests for `examples-cli-hygiene-and-guards`:
//! - Strict `--flag=val` / `--flag val` parsing & unknown `--*` exit-2 refusal across
//!   `bench-prefill`, `bench-long`, `bench-decode`, `long-context`.
//! - Fail-fast `> 4096` guard under `--exact` / `--t2` / `--cpu` with `--allow-slow-exact` override.
//! - Vocab-safe synthetic token generation down to `vocab_size = 1`, `64`, and `32000`.
//! - Shared `wsp` dispatch parity & `rustymetal help wsp <subcmd>` forwarding.
//! - Startup mode banners (`exec_mode`, `attn`, `kv`) and `generate --help` header.

use crate::{MISSING, TmpPath, run_code, write_tiny_model};
use rustymetal::offload::cli::{EXACT_LONG_PROMPT_LIMIT, check_exact_prompt_len, synthetic_prompt_tokens};
use std::process::Command;

#[test]
fn strict_flag_parsing_and_unknown_flag_rejection_exit2() {
    // 1. bench-prefill: flags before positional model path work (reaches model load -> exit 1).
    for ok_args in [
        &["bench-prefill", "--exact", MISSING, "64", "1"][..],
        &["bench-prefill", "--chunk=512", "--kv-dtype=f16", "--pool-gib=2", "--attn=flash", "--kv-quant=tq4", "--kv-sparse-top-k=8", MISSING, "64"][..],
        &["bench-prefill", "--chunk", "512", "--kv-dtype", "bf16", "--pool-gib", "2", "--attn", "auto", "--kv-quant", "q8", MISSING, "64"][..],
    ] {
        let (code, _, err) = run_code(ok_args);
        assert_eq!(code, Some(1), "{ok_args:?}: expected model-not-found exit 1, got {code:?}: {err}");
    }
    // 2. bench-prefill: unknown flags & invalid values refused with exit 2.
    for bad_args in [
        &["bench-prefill", "--bogus", MISSING][..],
        &["bench-prefill", MISSING, "--bogus"][..],
        &["bench-prefill", "--chunk", "bad", MISSING][..],
        &["bench-prefill", "--chunk=bad", MISSING][..],
        &["bench-prefill", "--chunk=0", MISSING][..],
        &["bench-prefill", "--pool-gib=bad", MISSING][..],
        &["bench-prefill", "--kv-sparse-top-k=0", MISSING][..],
        &["bench-prefill", "--exact=1", MISSING][..],
    ] {
        let (code, _, err) = run_code(bad_args);
        assert_eq!(code, Some(2), "{bad_args:?}: expected exit 2, got {code:?}: {err}");
    }

    // 3. bench-long: `=` split for every value-taking flag & unknown flag exit 2.
    for ok_args in [
        &["bench-long", "--quant=q8", "--attn=flash", "--chunk=1024", "--kv-dtype=bf16", "--window=512", "--sinks=4", "--matmul=split-k", "--yarn=2.0", MISSING, "64"][..],
        &["bench-long", "--kv-quant=tq4", "--kv-sparse-top-k=8", MISSING, "64"][..],
    ] {
        let (code, _, err) = run_code(ok_args);
        assert_eq!(code, Some(1), "{ok_args:?}: expected model-not-found exit 1, got {code:?}: {err}");
    }
    for bad_args in [
        &["bench-long", MISSING, "64", "--not-a-flag"][..],
        &["bench-long", "--unknown=1", MISSING, "64"][..],
        &["bench-long", "--chunk=bad", MISSING, "64"][..],
        &["bench-long", "--yarn=-1", MISSING, "64"][..],
        &["bench-long", "--exact=1", MISSING, "64"][..],
    ] {
        let (code, _, err) = run_code(bad_args);
        assert_eq!(code, Some(2), "{bad_args:?}: expected exit 2, got {code:?}: {err}");
    }

    // 4. bench-decode: --chunk flag & BD_CHUNK invalid env error (no panic).
    let (code, _, err) = run_code(&["bench-decode", "--chunk=512", MISSING]);
    assert_eq!(code, Some(1), "bench-decode --chunk=512 should reach model load: {err}");
    let (code, _, err) = run_code(&["bench-decode", "--chunk", "bad", MISSING]);
    assert_eq!(code, Some(2), "bench-decode --chunk bad should exit 2: {err}");
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["bench-decode", MISSING])
        .env("BD_CHUNK", "not_a_number")
        .output()
        .unwrap();
    assert!(!out.status.success(), "invalid BD_CHUNK must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "invalid BD_CHUNK must not panic: {stderr}");
    assert!(stderr.contains("BD_CHUNK"), "expected actionable BD_CHUNK error: {stderr}");
}

#[test]
fn exact_prompt_len_guard_and_allow_slow_exact_override() {
    assert_eq!(EXACT_LONG_PROMPT_LIMIT, 4096);
    assert!(check_exact_prompt_len("test", 4096, true, false).is_ok());
    assert!(check_exact_prompt_len("test", 4097, true, false).is_err());
    assert!(check_exact_prompt_len("test", 4097, true, true).is_ok());

    let refused: &[&[&str]] = &[
        &["bench-long", "--exact", MISSING, "8192"],
        &["bench-long", "--t2", MISSING, "4097"],
        &["bench-decode", "--exact", MISSING, "4", "8192"],
        &["bench-decode", "--cpu", "--context=4097", MISSING],
        &["bench-prefill", "--exact", MISSING, "8192"],
        &["bench-prefill", "--t2", MISSING], // default lengths include 8192
        &["long-context", "bench", "--exact", MISSING, "8192"],
        &["long-context", "exact", MISSING, MISSING, "4097"],
        &["bench", "--exact", "--pp", "8192", MISSING],
        &["bench", "--exact", "--ctx", "32768", MISSING],
    ];
    for &args in refused {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2 guard, got {code:?}: {err}");
        assert!(
            err.contains("4096") && err.contains("--allow-slow-exact"),
            "{args:?}: expected guard guidance in stderr, got: {err}"
        );
    }

    // With `--allow-slow-exact` (or <= 4096), guard passes and fails later on missing model (exit 1).
    let allowed: &[&[&str]] = &[
        &["bench-long", "--exact", "--allow-slow-exact", MISSING, "8192"],
        &["bench-long", "--exact", MISSING, "4096"],
        &["bench-decode", "--exact", "--allow-slow-exact", MISSING, "4", "8192"],
        &["bench-prefill", "--exact", "--allow-slow-exact", MISSING, "8192"],
        &["bench-prefill", "--exact", MISSING, "512,4096"],
        &["long-context", "bench", "--exact", "--allow-slow-exact", MISSING, "8192"],
        &["long-context", "exact", "--allow-slow-exact", MISSING, MISSING, "8192"],
        &["bench", "--exact", "--allow-slow-exact", "--pp", "8192", MISSING],
        &["bench", "--exact", "--allow-slow-exact", "--ctx", "32768", MISSING],
    ];
    for &args in allowed {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(1), "{args:?}: expected model-not-found exit 1, got {code:?}: {err}");
    }
}

#[test]
fn vocab_safe_synthetic_tokens_cover_tiny_and_large_vocabs() {
    for vocab in [1usize, 64, 32_000] {
        let toks = synthetic_prompt_tokens(256, vocab);
        assert_eq!(toks.len(), 256);
        assert!(toks.iter().all(|&t| (t as usize) < vocab), "vocab={vocab}: out-of-range token");
        if vocab == 1 {
            assert!(toks.iter().all(|&t| t == 0));
        } else if vocab == 64 {
            assert!(toks.iter().all(|&t| (2..64).contains(&t)));
        } else if vocab == 32_000 {
            assert!(toks.iter().all(|&t| (1000..32_000).contains(&t)));
        }
    }
}

#[test]
fn wsp_dispatch_and_help_forwarding_and_generate_header() {
    // 1. Top-level HELP lists all wsp subcommands including build-cov, unlearn, probe-depth, implant.
    let (code, help, err) = run_code(&["--help"]);
    assert_eq!(code, Some(0), "{err}");
    for sub in ["build-cov", "unlearn", "probe-depth", "implant", "discover", "cache-prelude", "tune-loop"] {
        assert!(help.contains(sub), "top-level --help missing wsp subcommand {sub}: {help}");
    }

    // 2. `rustymetal help wsp <subcmd>` forwards the 2nd token instead of ignoring it.
    for (sub, needle) in [
        ("discover", "rustymetal wsp discover"),
        ("cache-prelude", "rustymetal wsp cache-prelude"),
        ("tune-loop", "rustymetal wsp tune-loop"),
        ("edit", "rustymetal wsp edit"),
    ] {
        let (c1, h1, e1) = run_code(&["help", "wsp", sub]);
        let (c2, h2, e2) = run_code(&["wsp", sub, "--help"]);
        assert_eq!(c1, Some(0), "help wsp {sub}: {e1}");
        assert_eq!(c2, Some(0), "wsp {sub} --help: {e2}");
        assert!(h1.contains(needle), "help wsp {sub} did not forward: {h1}");
        assert_eq!(h1, h2, "help wsp {sub} diverged from wsp {sub} --help");
    }

    // 3. `generate --help` header states Fast default and --exact for bit-exact.
    let (code, gen_help, err) = run_code(&["generate", "--help"]);
    assert_eq!(code, Some(0), "{err}");
    let first_line = gen_help.lines().next().unwrap_or("");
    assert!(
        first_line.contains("Fast default") && first_line.contains("--exact"),
        "generate --help header should state Fast default / --exact: {first_line}"
    );

    // 4. Error USAGE synced with --help for bench-prefill, bench-long, bench-decode, eval-ppl.
    for sub in ["bench-prefill", "bench-long", "bench-decode", "eval-ppl"] {
        let (hc, hout, _) = run_code(&[sub, "--help"]);
        assert_eq!(hc, Some(0), "{sub} --help failed");
        let (ec, _, eerr) = run_code(&[sub, "--no-such-flag"]);
        assert_eq!(ec, Some(2), "{sub} --no-such-flag should exit 2");
        assert!(
            hout.contains("--kv-quant") && eerr.contains("--kv-quant"),
            "{sub}: --help and error USAGE should both document --kv-quant\nhelp={hout}\nerr={eerr}"
        );
    }
}

#[test]
fn tiny_vocab_startup_banners_and_vocab_safe_execution() {
    let dir = TmpPath::dir("examples-cli-hygiene", "tiny");
    write_tiny_model(&dir);
    let dir_s = dir.to_str().unwrap();

    // bench-decode on tiny vocab=64 model prints exec_mode, attn, kv and does not OOB-panic.
    let (code, out, err) = run_code(&["bench-decode", "--cpu", dir_s, "2", "8"]);
    assert_eq!(code, Some(0), "bench-decode tiny failed:\nout={out}\nerr={err}");
    assert!(
        out.contains("exec_mode=Exact") && out.contains("attn=") && out.contains("kv="),
        "bench-decode missing mode banner: {out}"
    );
}
