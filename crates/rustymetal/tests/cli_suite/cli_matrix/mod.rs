#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Zero-weight table-driven CLI matrix tests (`cli-help-and-matrix-hygiene`, `< 1 s`):
//! - Orphan modifier refusals (`--allow-routed-experts`, `--kv-sinks`, `--control-vector-layer-range`,
//!   `--[no-]kv-tq4-protect-boundaries`, `--add-special`).
//! - Mutex refusals (`wsp edit --wsp-patch --session-state`, `lora-train --wsp-patch --save-merged`,
//!   `generate --adapter --fuse-adapter`, `tune --exact/--t2/--cpu`, `daemon start -- --slots 4` et al.).
//! - `--flag=value` vs `--flag value` parity (5 commands), unknown single-dash `-z` exit-2 rejection
//!   (8 commands), and categorized `--help` smoke checks.

use crate::{MISSING, TmpPath, run_code, run_full};
use std::fs;
use std::path::Path;
use std::process::Command;

fn run_with_xdg(xdg: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args)
        .env("XDG_CONFIG_HOME", xdg)
        .env("XDG_STATE_HOME", xdg)
        .env_remove("RUSTYMETAL_API_KEY")
        .output()
        .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn cli_matrix_orphan_modifiers_refused_pre_load() {
    let work = TmpPath::dir("cli_matrix_orphans", "root");
    let spans = work.join("spans.jsonl");
    fs::write(&spans, "{\"ids\":[1,2,3],\"neg_span\":[1,2]}\n").unwrap();
    let spans_s = spans.to_str().unwrap();
    let out_dir = work.join("out");
    let out_s = out_dir.to_str().unwrap();

    // 1. Orphan `--allow-routed-experts` without `--wsp-patch`.
    let cases_routed: &[(&[&str], i32, &str)] = &[
        (&["serve", "--allow-routed-experts", MISSING], 1, "--allow-routed-experts requires --wsp-patch"),
        (&["generate", "--allow-routed-experts", MISSING, "hi"], 1, "--allow-routed-experts requires --wsp-patch"),
        (&["lora-train", "--allow-routed-experts", "--out", out_s, MISSING], 1, "--allow-routed-experts requires --wsp-patch"),
        (&["wsp", "probe-depth", "--model", MISSING, "--spans", spans_s, "--allow-routed-experts"], 2, "--allow-routed-experts requires --wsp-patch"),
    ];
    for &(args, want_code, needle) in cases_routed {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(want_code), "{args:?}: expected exit {want_code}, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }

    // 2. Orphan `--kv-sinks 4` without `--kv-window` (CLI + `--models-config`).
    let mc_path = work.join("models_kv_sinks.json");
    fs::write(
        &mc_path,
        r#"{"models":[{"alias":"m","path":"/nonexistent/m.gguf","kv_sinks":4}]}"#,
    )
    .unwrap();
    let mc_s = mc_path.to_str().unwrap();

    let cases_exit2: &[(&[&str], &str)] = &[
        (&["serve", "--kv-sinks", "4", MISSING], "--kv-sinks requires --kv-window"),
        (&["generate", "--kv-sinks", "4", MISSING, "hi"], "--kv-sinks requires --kv-window"),
        (&["serve", "--models-config", mc_s], "models[0]: \"kv_sinks\" requires \"kv_window\""),
        (&["serve", "--kv-tq4-protect-boundaries", MISSING], "tq4"),
        (&["serve", "--no-kv-tq4-protect-boundaries", MISSING], "tq4"),
        (&["generate", "--kv-tq4-protect-boundaries", MISSING, "hi"], "tq4"),
        (&["generate", "--no-kv-tq4-protect-boundaries", MISSING, "hi"], "tq4"),
        (
            &["generate", "--add-special", MISSING, "hi"],
            "--add-special needs --raw (a chat-wrapped prompt already has its special tokens)",
        ),
    ];
    for &(args, needle) in cases_exit2 {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }

    // 3. Orphan `--control-vector-layer-range 0 1` without `--control-vector*`.
    let (code, _, err) = run_code(&["serve", "--control-vector-layer-range", "0", "1", MISSING]);
    assert_eq!(code, Some(1), "serve orphan cvec-layer-range: got {code:?}: {err}");
    assert!(
        err.contains("--control-vector-layer-range needs --control-vector or --control-vector-scaled"),
        "got: {err}"
    );
}

#[test]
fn cli_matrix_mutexes_refused_with_exit2() {
    let work = TmpPath::dir("cli_matrix_mutexes", "root");
    let spans = work.join("spans.jsonl");
    fs::write(&spans, "{\"ids\":[1,2,3],\"neg_span\":[1,2]}\n").unwrap();
    let spans_s = spans.to_str().unwrap();
    let patch_s = work.join("patch.json").to_string_lossy().into_owned();
    let sess_s = work.join("session.json").to_string_lossy().into_owned();
    let merged_s = work.join("merged").to_string_lossy().into_owned();
    let out_s = work.join("out").to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (
            &["wsp", "edit", "--model", MISSING, "--contrastive-spans", spans_s, "--wsp-patch", &patch_s, "--session-state", &sess_s],
            "--wsp-patch cannot combine with --session-state",
        ),
        (
            &["lora-train", "--wsp-patch", &patch_s, "--save-merged", &merged_s, "--out", &out_s, MISSING],
            "--wsp-patch cannot be combined with --save-merged",
        ),
        (
            &["generate", "--adapter", "/nonexistent/a", "--fuse-adapter", "/nonexistent/b", MISSING, "hi"],
            "--fuse-adapter cannot be combined with --adapter",
        ),
        (&["tune", "--exact", MISSING], "cannot tune under --exact, --t2, or --cpu"),
        (&["tune", "--t2", MISSING], "cannot tune under --exact, --t2, or --cpu"),
        (&["tune", "--cpu", MISSING], "cannot tune under --exact, --t2, or --cpu"),
    ];
    for &(args, needle) in cases {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }

    // `daemon start` passthrough mutexes under isolated XDG dirs.
    let xdg = TmpPath::dir("cli_matrix_daemon_xdg", "xdg");
    let daemon_cases: &[(&[&str], &str)] = &[
        (&["daemon", "start", "--dry-run", "/tmp/m.gguf", "--", "--slots", "4"], "pass '--slots' before '--'"),
        (&["daemon", "start", "--dry-run", "/tmp/m.gguf", "--", "--host", "0.0.0.0"], "pass '--host' before '--'"),
        (&["daemon", "start", "--dry-run", "/tmp/m.gguf", "--", "--api-key", "secret"], "do not pass --api-key after '--'"),
        (&["daemon", "start", "--dry-run", "/tmp/m.gguf", "--", "--models-config", "/tmp/m.json"], "--models-config is not supported"),
    ];
    for &(args, needle) in daemon_cases {
        let (code, _, err) = run_with_xdg(&xdg, args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
    }
}

#[test]
fn cli_matrix_equals_parity_and_unknown_single_dash_rejection() {
    let xdg = TmpPath::dir("cli_matrix_parity_xdg", "xdg");

    // 1. `--flag=value` vs `--flag value` parity across 5 commands.
    let (c_eq, _, e_eq) = run_code(&["serve", "--kv-sinks=4", MISSING]);
    let (c_sp, _, e_sp) = run_code(&["serve", "--kv-sinks", "4", MISSING]);
    assert_eq!((c_eq, c_sp), (Some(2), Some(2)));
    assert!(e_eq.contains("--kv-sinks requires --kv-window") && e_sp.contains("--kv-sinks requires --kv-window"));

    let (c_eq, _, e_eq) = run_code(&["generate", "--kv-sinks=4", MISSING, "hi"]);
    let (c_sp, _, e_sp) = run_code(&["generate", "--kv-sinks", "4", MISSING, "hi"]);
    assert_eq!((c_eq, c_sp), (Some(2), Some(2)));
    assert!(e_eq.contains("--kv-sinks requires --kv-window") && e_sp.contains("--kv-sinks requires --kv-window"));

    let (c_eq, o_eq, e_eq) = run_with_xdg(&xdg, &["daemon", "start", "--dry-run", "--json", "--port=8091", "--slots=2", "/tmp/m.gguf"]);
    let (c_sp, o_sp, e_sp) = run_with_xdg(&xdg, &["daemon", "start", "--dry-run", "--json", "--port", "8091", "--slots", "2", "/tmp/m.gguf"]);
    assert_eq!((c_eq, c_sp), (Some(0), Some(0)), "eq={e_eq} sp={e_sp}");
    assert_eq!(o_eq, o_sp, "daemon start --flag=value != --flag value");

    let (c_eq, _, e_eq) = run_code(&["tune", "--ctx=100", MISSING]);
    let (c_sp, _, e_sp) = run_code(&["tune", "--ctx", "100", MISSING]);
    assert_eq!((c_eq, c_sp), (Some(2), Some(2)));
    assert_eq!(e_eq, e_sp, "tune --ctx=100 != --ctx 100");

    let (c_eq, _, e_eq) = run_code(&["wsp", "apply-edits", "--feedback-rounds=0", "--model", MISSING, "--edits", MISSING, "--out", MISSING]);
    let (c_sp, _, e_sp) = run_code(&["wsp", "apply-edits", "--feedback-rounds", "0", "--model", MISSING, "--edits", MISSING, "--out", MISSING]);
    assert_eq!((c_eq, c_sp), (Some(2), Some(2)));
    assert_eq!(e_eq, e_sp, "wsp apply-edits --feedback-rounds=0 != --feedback-rounds 0");

    // 2. Unknown single-dash `-z` rejected with exit 2 across 8 commands.
    let single_dash_cases: &[&[&str]] = &[
        &["serve", "-z", MISSING],
        &["generate", "-z", MISSING, "hi"],
        &["lora-train", "-z", "--out", "/nonexistent/out", MISSING],
        &["dpo-train", "-z", "--out", "/nonexistent/out", MISSING],
        &["daemon", "start", "-z", "/tmp/m.gguf"],
        &["launch", "claude", "-z"],
        &["tune", "-z", MISSING],
        &["wsp", "auto-deloop", "-z"],
    ];
    for &args in single_dash_cases {
        let (code, _, err) = run_with_xdg(&xdg, args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2 for unknown -z, got {code:?}: {err}");
    }
}

#[test]
fn cli_matrix_help_smoke_categories_and_drift_fixes() {
    let checks: &[(&[&str], &[&str])] = &[
        (
            &["--help"],
            &[
                "Run & Serve:",
                "Models & Setup:",
                "Fine-Tune & Steering:",
                "Quantize & Prune:",
                "Bench & Diagnostics:",
                "discover",
                "cache-prelude",
            ],
        ),
        (
            &["wsp", "--help"],
            &[
                "rustymetal wsp discover",
                "rustymetal wsp cache-prelude",
                "--max-nll-drift <f>",
                "--max-cum-kl <f>",
                "auto-deloop",
                "apply-edits",
                "verify-quant",
                "24 on Inkling 2 --target attention",
                "--max-kl <= 0.012",
                "--save-gguf",
                "-h, --help",
            ],
        ),
        (
            &["serve", "--help"],
            &[
                "everyday options:",
                "chat, sampling & multimodal options:",
                "advanced / research options:",
                "RUSTYMETAL_API_KEY",
                "--kv-quant",
                "Llama 4 GGUF is dense-only on global NoPE layers",
                "--[no-]context-shift",
                "--no-mtp",
                "--model-draft",
                "--wsp-scale",
                "--wsp-loop-scale",
                "--wsp-coda-scale",
                "--wsp-mtp-scale",
            ],
        ),
        (
            &["generate", "--help"],
            &[
                "everyday options:",
                "chat, multimodal & extended sampling options:",
                "advanced / research options:",
                "--fuse-adapter DIR",
                "--kv-quant",
                "--no-mtp",
                "--model-draft",
            ],
        ),
        (&["launch", "--help"], &["-p, --port <PORT>"]),
        (&["daemon", "start", "--help"], &["-p, --port", "-h, --help"]),
        (&["lora-train", "--help"], &["--mlp / --linear-attn"]),
    ];
    for &(args, needles) in checks {
        let (ok, stdout, stderr) = run_full(args);
        assert!(ok, "{args:?} failed: {stderr}");
        for &needle in needles {
            assert!(stdout.contains(needle), "{args:?} missing {needle:?} in:\n{stdout}");
        }
    }
}

#[test]
fn cli_matrix_serve_wsp_scale_and_lowrank_edit_interactions() {
    use rustymetal::wsp::{
        DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
        LowRankEditTarget, LowRankEditV1, save_lowrank_edit_v1_atomic,
    };
    use std::collections::BTreeMap;

    let tmp = crate::tmp_path::TmpPath::dir("cli-matrix-wsp-scale", "case");
    let xdg = tmp.join("xdg");
    let edit_path = tmp.join("edit.safetensors");
    let mut map = BTreeMap::new();
    map.insert("layer0.self_attn.o_proj".into(), DiscoverRegion::Loop);
    let edit = LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: "a".repeat(64),
            rank: 2,
            targets: map,
            model_arch: "glm_loop".into(),
            exec_mode: "exact".into(),
            harmful_sha256: "b".repeat(64),
            benign_sha256: "c".repeat(64),
            tokenizer_sha256: "d".repeat(64),
        },
        targets: vec![LowRankEditTarget {
            name: "layer0.self_attn.o_proj".into(),
            layer: 0,
            module: EditModule::AttnOut,
            region: DiscoverRegion::Loop,
            out_features: 4,
            in_features: 4,
            rank: 2,
            p_f32: vec![0.25; 8],
            q_f32: vec![-0.5; 8],
        }],
    };
    save_lowrank_edit_v1_atomic(&edit_path, &edit, &[]).unwrap();
    let edit_s = edit_path.to_str().unwrap();
    let model_s = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nanbeige_tiny/model.gguf");
    let model_str = model_s.to_str().unwrap();

    // 1. Orphan --wsp-*scale without --wsp-patch (space & = parity) -> exit 2.
    for args in [
        vec!["serve", "--wsp-scale", "0.5", model_str],
        vec!["serve", "--wsp-loop-scale=0.5", model_str],
        vec!["serve", "--wsp-coda-scale", "0.5", model_str],
        vec!["serve", "--wsp-mtp-scale=0.5", model_str],
    ] {
        let (code, _, err) = run_with_xdg(&xdg, &args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert!(
            err.contains("serve: --wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale require --wsp-patch"),
            "{args:?}: {err}"
        );
    }

    // 2. Non-finite --wsp-scale=NaN -> exit 2 with exact pinned string.
    let (code, _, err) = run_with_xdg(&xdg, &["serve", "--wsp-scale=NaN", model_str]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("serve: --wsp-scale must be finite, got \"NaN\""), "{err}");

    // 3. Multi-`-m` with --wsp-scale -> exit 1 with exact pinned string.
    let m_a = format!("a={model_str}");
    let m_b = format!("b={model_str}");
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "-m", &m_a, "-m", &m_b, "--wsp-scale", "0.5"],
    );
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("--wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale is not supported with -m ALIAS=PATH or several -m models")
            && err.contains("wsp_scale")
            && err.contains("wsp_mtp_scale"),
        "{err}"
    );

    // 4. serve --wsp-patch <lowrank> --lora <dir> -> exit 2 with exact pinned mutex string.
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "--wsp-patch", edit_s, "--lora", "/tmp/fake-lora", model_str],
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --lora in this build"),
        "{err}"
    );

    // 5. serve --wsp-patch <lowrank> --allow-routed-experts -> exit 2 with exact pinned string.
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "--wsp-patch", edit_s, "--allow-routed-experts", model_str],
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("serve: --allow-routed-experts does not apply to wsp-lowrank-edit-v1 overlays"),
        "{err}"
    );

    // 5b. serve --wsp-patch <lowrank> --wsp-scale 1e40 -> pre-load exit 2 with finite diagnostic.
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "--wsp-patch", edit_s, "--wsp-scale", "1e40", model_str],
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("serve: --") && err.contains("must be finite"), "{err}");

    // 5c. serve --wsp-patch <edits.json> --wsp-scale 0.5 -> exit 2 with safetensors-only diagnostic.
    let json_patch = tmp.join("edits.json");
    std::fs::write(&json_patch, "{}").unwrap();
    let json_s = json_patch.to_str().unwrap();
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "--wsp-patch", json_s, "--wsp-scale", "0.5", model_str],
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("serve: --wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale require a .safetensors --wsp-patch bundle"),
        "{err}"
    );

    // 5d. serve --wsp-patch <lowrank> --lora-init-without-apply -> exit 2 with mutex diagnostic.
    let (code, _, err) = run_with_xdg(
        &xdg,
        &["serve", "--wsp-patch", edit_s, "--lora-init-without-apply", model_str],
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --lora in this build"),
        "{err}"
    );

    // 5e. Single-model serve -m <glm5>.gguf --wsp-patch <lowrank> emits pinned GGUF note on stderr.
    {
        use rustymetal::gguf::{ArrayValue, Value, parse_header};
        use rustymetal::gguf_write::{GgufWriter, TensorSpec};
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let bytes = std::fs::read(&src).unwrap();
        let mut header = parse_header(&bytes).unwrap();
        let vocab = header
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .unwrap()
            .dims[1];
        let tokens = (0..vocab).map(|i| format!("t{i}")).collect();
        header.metadata.extend([
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
        ]);
        let specs = header
            .tensors
            .iter()
            .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
            .collect();
        let mut writer = GgufWriter::new(Vec::new(), &header.metadata, specs).unwrap();
        for t in &header.tensors {
            let start = header.data_start + t.offset;
            writer.write_tensor(&bytes[start..start + t.nbytes]).unwrap();
        }
        let gguf_with_tok = tmp.join("glm5_tok.gguf");
        std::fs::write(&gguf_with_tok, writer.finish().unwrap()).unwrap();
        let gguf_s = gguf_with_tok.to_str().unwrap();
        // `edit_s` has 4x4 shapes vs kimi_linear_tiny dims -> emits GGUF note then exits cleanly on shape mismatch.
        let (code, _, err) = run_with_xdg(
            &xdg,
            &["serve", "--cpu", "--port", "0", "--wsp-patch", edit_s, gguf_s],
        );
        assert_eq!(code, Some(1), "{err}");
        assert!(
            err.contains(rustymetal::wsp::WSP_LOWRANK_GGUF_NOTE),
            "single-model GGUF serve must emit pinned GGUF note:\n{err}"
        );
    }

    // 6. daemon start --dry-run forwards --wsp-patch & --wsp-scale cleanly after `--`.
    let (code, out, err) = run_with_xdg(
        &xdg,
        &["daemon", "start", "--dry-run", model_str, "--", "--wsp-patch", edit_s, "--wsp-scale", "0.5"],
    );
    assert_eq!(code, Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("--wsp-patch") && out.contains("--wsp-scale") && out.contains("0.5"), "{out}");
}

#[test]
fn cli_matrix_wsp_tune_loop_help_and_pre_load_validation() {
    let tmp = TmpPath::dir("cli-tune-loop", "paths");
    for args in [&["--help"][..], &["wsp", "--help"][..], &["wsp", "tune-loop", "--help"][..]] {
        let (code, help, err) = run_with_xdg(&tmp, args);
        assert_eq!(code, Some(0), "{err}");
        assert!(help.contains("wsp"), "{help}");
        if args.len() > 1 {
            assert!(help.contains(
                "rustymetal wsp tune-loop --model <dir> --x0 <x0> --edits <edit> --out <out_dir> [options]"
            ), "{help}");
        }
        if args.len() == 3 {
            assert!(help.contains("Maximum router JS divergence (nats), default 0.015"), "{help}");
            for needle in ["--loop-scales", "--coda-scales", "--mtp-scales", "--max-kl", "--max-router-d-js",
                           "--min-p05-snr-db", "--cpu", "--skip-preflight", "--trace-peak-mem", "--export-shards", "--copy-shards", "(nats)"] {
                assert!(help.contains(needle), "{needle}: {help}");
            }
        }
    }
    let flags = ["--model", "--x0", "--edits", "--out"];
    let placeholders = ["<dir>", "<x0>", "<edit>", "<out_dir>"];
    for i in 0..flags.len() {
        let mut args = vec!["wsp", "tune-loop"];
        for (j, flag) in flags.iter().enumerate() {
            if j != i { args.extend([*flag, MISSING]); }
        }
        let (code, _, err) = run_with_xdg(&tmp, &args);
        assert_eq!(code, Some(2));
        assert_eq!(err.trim(), format!("wsp tune-loop: missing required {} {}", flags[i], placeholders[i]));
    }
    for invalid in ["-z", "-m", "--edit", "--loop-gains", "--coda-gains", "--mtp-gains"] {
        let (code, _, err) = run_with_xdg(&tmp, &["wsp", "tune-loop", invalid]);
        assert_eq!(code, Some(2));
        assert_eq!(err.trim(), format!("wsp tune-loop: unknown option {invalid:?}"));
    }
    let (code, _, err) = run_with_xdg(&tmp, &["wsp", "tune-loop", "--x0"]);
    assert_eq!(code, Some(2));
    assert_eq!(err.trim(), "wsp tune-loop: missing value for --x0");

    for (flag, value, msg) in [
        ("--loop-scales", "1e40", "must be a non-empty comma-separated list of finite floats"),
        ("--coda-scales", "0.5,,1.0", "must be a non-empty comma-separated list of finite floats"),
        ("--mtp-scales", "inf", "must be a non-empty comma-separated list of finite floats"),
        ("--max-kl", "-0.5", "must be finite and >= 0"),
        ("--max-router-d-js", "NaN", "must be finite and >= 0"),
        ("--min-p05-snr-db", "-1", "must be finite and >= 0"),
    ] {
        let expected = format!("wsp tune-loop: {flag} {msg}, got {value:?}");
        let equals = format!("{flag}={value}");
        for args in [vec!["wsp", "tune-loop", flag, value], vec!["wsp", "tune-loop", &equals]] {
            let (code, _, err) = run_with_xdg(&tmp, &args);
            assert_eq!(code, Some(2));
            assert_eq!(err.trim(), expected);
        }
    }

    let args = ["wsp", "tune-loop", "--model", MISSING, "--x0", MISSING, "--edits", MISSING, "--out", MISSING, "--copy-shards"];
    let (code, _, err) = run_with_xdg(&tmp, &args);
    assert_eq!(code, Some(2));
    assert_eq!(err.trim(), "wsp tune-loop: --copy-shards requires --export-shards");
    let (code, _, err) = run_with_xdg(&tmp, &["wsp", "tune-loop", "--model=missing.gguf", "--x0=x", "--edits=y", "--out=z"]);
    assert_eq!(code, Some(2));
    assert_eq!(err.trim(), "wsp tune-loop: --model expects a safetensors directory (not .gguf)");

    let model = tmp.join("model");
    let alias = tmp.join("out");
    fs::create_dir(&model).unwrap();
    std::os::unix::fs::symlink(&model, &alias).unwrap();
    let (model, alias) = (model.to_str().unwrap(), alias.to_str().unwrap());
    let (code, _, err) = run_with_xdg(&tmp, &["wsp", "tune-loop", "--model", model, "--x0=x", "--edits=y", "--out", alias]);
    assert_eq!(code, Some(1));
    assert_eq!(err.trim(), format!("refusing in-place checkpoint overwrite: out_dir ({alias}) resolves to src_dir ({model})"));
}

#[test]
fn cli_matrix_serve_reasoning_cache_policy_and_sort_tools() {
    let (code, help, _) = run_code(&["serve", "--help"]);
    assert_eq!(code, Some(0));
    let prompt_cache = help.split_once("\nprompt cache options:\n").unwrap().1.split_once("\n\nadvanced / research options:").unwrap().0;
    assert!(prompt_cache.contains("--reasoning-cache-policy <off|rehydrate|excise|auto>"));
    assert!(prompt_cache.contains("--sort-tools"));
    for args in [
        &["serve", "--reasoning-cache-policy=invalid", MISSING][..],
        &["serve", "--reasoning-cache-policy", "invalid", MISSING][..],
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2));
        assert!(err.contains("--reasoning-cache-policy: expected off, rehydrate, excise, or auto, got \"invalid\""));
    }

    let dir = TmpPath::dir("serve-cache-cli", "root");
    let model_config = dir.join("models.json");
    fs::write(&model_config, r#"{"defaults":{"reasoning_cache_policy":"rehydrate","sort_tools":true},"models":[{"path":"dummy.gguf","alias":"alpha"}]}"#).unwrap();
    let parsed = rustymetal::serve::load_router_config_file(&model_config).unwrap();
    assert!(parsed.models[0].serve.sort_tools);
    assert_eq!(parsed.models[0].serve.reasoning_cache_policy, rustymetal::serve::chat::render::ReasoningCachePolicy::Rehydrate);
    assert_eq!(rustymetal::serve::ServeConfig::default().reasoning_cache_policy, rustymetal::serve::chat::render::ReasoningCachePolicy::Auto);
    let bad_config = model_config.to_str().unwrap();
    fs::write(&model_config, r#"{"models":[{"path":"dummy.gguf","reasoning_cache_policy":"unknown"}]}"#).unwrap();
    let (code, _, err) = run_code(&["serve", "--models-config", bad_config]);
    assert_eq!(code, Some(2));
    assert!(err.contains("reasoning_cache_policy: expected off, rehydrate, excise, or auto, got \"unknown\""));
    fs::write(&model_config, r#"{"models":[{"path":"dummy.gguf","sort_tools":"yes"}]}"#).unwrap();
    let (code, _, err) = run_code(&["serve", "--models-config", bad_config]);
    assert_eq!(code, Some(2));
    assert!(err.contains("\"sort_tools\" must be a boolean"));

    let (code, _, err) = run_code(&["serve", "--models-config", bad_config, "--reasoning-cache-policy", "off", "--sort-tools"]);
    assert_eq!(code, Some(2), "{err}");
    for (flag, key) in [("--reasoning-cache-policy", "reasoning_cache_policy"), ("--sort-tools", "sort_tools")] {
        assert!(err.contains(&format!(r#"{flag} (set "{key}" in the file, per model or under "defaults")"#)), "{err}");
    }

    let (code, out, err) = run_with_xdg(
        &dir,
        &["daemon", "start", "--dry-run", MISSING, "--", "--reasoning-cache-policy", "excise", "--sort-tools"],
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("--reasoning-cache-policy") && out.contains("excise") && out.contains("--sort-tools"), "{out}");
}

#[test]
fn sparse_kv_cli_refuses_invalid_combinations_before_model_io() {
    let valid = ["--kv-quant=tq4", "--kv-sparse-top-k=8"];
    let bad_budget = "--kv-sparse-top-k must be >= 1";
    let bad_quant = "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2";
    let exact = "--kv-sparse-top-k cannot be combined with --exact, --t2, or --cpu";
    let boundary = "--[no-]kv-tq4-protect-boundaries cannot be combined with --kv-sparse-top-k";
    let mut cases: Vec<(&[&str], &str)> = vec![
        (&["generate", MISSING, "hi", "--kv-sparse-top-k=0"], bad_budget),
        (&["generate", MISSING, "hi", "--kv-sparse-top-k", "-1"], bad_budget),
        (&["generate", MISSING, "hi", "--kv-sparse-top-k=bad"], bad_budget),
        (&["serve", MISSING, "--embeddings", "--kv-quant=tq4", "--kv-sparse-top-k=8"],
            "--embeddings cannot be combined with --kv-sparse-top-k"),
        (&["bench", MISSING, "--share", "--kv-quant=tq4", "--kv-sparse-top-k=8"],
            "bench: --share cannot be combined with --kv-sparse-top-k"),
        (&["long-context", "exact", MISSING, MISSING, "16", "--kv-quant=tq4", "--kv-sparse-top-k=8"], exact),
        (&["eval-ppl", "-m", MISSING, "-f", MISSING, "--kv-quant=tq4", "--kv-sparse-top-k=8"],
            "eval_ppl: --kv-sparse-top-k requires --prefill-chunk 1"),
        (&["eval-ppl", "--logits", MISSING, "--kv-sparse-top-k=8"],
            "eval_ppl: --kv-sparse-top-k needs a model (-m): --logits takes saved logits"),
    ];
    let wrong_quants = ["auto", "q8", "q4"].map(|q| {
        ["generate", MISSING, "hi", "--kv-sparse-top-k=8", "--kv-quant", q]
    });
    cases.extend(wrong_quants.iter().map(|args| (args.as_slice(), bad_quant)));
    let conflicts = [
        ("--exact", exact), ("--t2", exact), ("--cpu", exact),
        ("--kv-dtype=f32", "sealed KV requires --kv-dtype bf16, f16 or default"),
        ("--kv-tq4-protect-boundaries", boundary), ("--no-kv-tq4-protect-boundaries", boundary),
        ("--kv-window=256", "kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"),
    ].map(|(flag, msg)| (["generate", MISSING, "hi", valid[0], valid[1], flag], msg));
    cases.extend(conflicts.iter().map(|(args, msg)| (args.as_slice(), *msg)));
    for (args, msg) in cases {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert!(err.lines().any(|line| line == msg), "{args:?}: {err}");
    }
}

#[test]
fn sparse_kv_cli_accepts_space_and_equals_and_lists_flag_in_help() {
    let commands: &[(&[&str], &[&str])] = &[
        (&["generate"], &[MISSING, "hi"]),
        (&["serve"], &["-m", MISSING, "--port", "0"]),
        (&["bench"], &[MISSING]),
        (&["bench-decode"], &[MISSING]),
        (&["bench-long"], &[MISSING, "64"]),
        (&["long-context"], &["bench", MISSING, "64"]),
        (&["eval-ppl"], &["-m", MISSING, "-f", MISSING, "--prefill-chunk", "1"]),
    ];
    for &(command, args) in commands {
        let (code, help, _) = run_code(&[command, &["--help"]].concat());
        assert_eq!(code, Some(0), "{command:?}");
        assert!(help.contains("--kv-sparse-top-k N"), "{command:?}: {help}");
        let quant: &[&str] = if command == ["generate"] { &["tq-k4v2", "none", "tq-k8v4"] } else { &["tq-k4v2"] };
        for &mode in quant {
            for flags in [&["--kv-sparse-top-k=8"][..], &["--kv-sparse-top-k", "8"][..]] {
                let args = [command, args, &["--kv-quant", mode], flags].concat();
                let (code, _, err) = run_code(&args);
                assert_eq!(code, Some(1), "{args:?}: {err}");
                assert!(err.contains(MISSING), "{args:?}: {err}");
            }
        }
    }
}

#[test]
fn sparse_kv_daemon_dry_run_forwards_serve_flags() {
    let xdg = TmpPath::dir("sparse_kv_daemon", "xdg");
    let (code, out, err) = run_with_xdg(&xdg, &[
        "daemon", "start", "--dry-run", MISSING, "--",
        "--kv-quant", "tq-k4v2", "--kv-sparse-top-k", "8",
    ]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("--kv-quant tq-k4v2 --kv-sparse-top-k 8"), "{out}");
}

#[test]
fn quantize_nvfp4_flag_value_parity_and_empty_value_refusal() {
    let work = TmpPath::dir("quantize-nvfp4-flags", "root");
    let out = work.join("out.gguf");
    let out = out.to_str().unwrap();
    let space = run_code(&["quantize", "--type", "nvfp4", "--input", MISSING, "--output", out]);
    let equals = run_code(&[
        "quantize", "--type=nvfp4", &format!("--input={MISSING}"), &format!("--output={out}"),
    ]);
    assert_eq!(space, equals);
    assert_eq!(space.0, Some(1));
    assert!(space.2.contains(MISSING), "{}", space.2);
    let (code, _, stderr) = run_code(&["quantize", "--type=", "--input", MISSING, "--output", out]);
    assert_eq!(code, Some(2));
    assert!(stderr.contains("usage: quantize"));
}


#[test]
fn cli_nvfp4_imatrix_and_hf_outtype_refuse_before_loading() {
    let (code, _, stderr) = run_code(&[
        "quantize", "--type=nvfp4", "--imatrix=missing.gguf", "--input", MISSING,
        "--output", "unused.gguf",
    ]);
    assert_eq!(code, Some(2));
    assert_eq!(stderr.trim_end(), "quantize: --imatrix is not supported with --type nvfp4 (NVFP4 does not use importance weights; pass --imatrix only with a weighted --tensor-type/--output-tensor-type override)");
    crate::assert_refused(
        &["hf-to-gguf", "--outtype=nvfp4", "--input", MISSING, "--output", "unused.gguf"],
        "--outtype must be f16, bf16 or f32, got \"nvfp4\"",
    );
}

#[test]
fn quantize_tq1_tq2_flag_value_parity_imatrix_and_hf_outtype_refusals() {
    let dir = crate::tmp_path::TmpPath::dir("cli-tq-flags", "out");
    let out_path = dir.join("out.gguf");
    let out = out_path.to_str().unwrap();
    for (cli_name, label) in [("tq1_0", "TQ1_0"), ("tq2_0", "TQ2_0")] {
        let space = run_code(&["quantize", "--type", cli_name, "--input", MISSING, "--output", out]);
        let equals = run_code(&[
            "quantize", &format!("--type={cli_name}"), &format!("--input={MISSING}"), &format!("--output={out}"),
        ]);
        assert_eq!(space, equals);
        assert_eq!(space.0, Some(1));
        assert!(space.2.contains(MISSING), "{}", space.2);

        let (code, _, stderr) = run_code(&[
            "quantize", &format!("--type={cli_name}"), "--imatrix=missing.gguf",
            "--input", MISSING, "--output", "unused.gguf",
        ]);
        assert_eq!(code, Some(2));
        assert_eq!(
            stderr.trim_end(),
            format!(
                "quantize: --imatrix is not supported with --type {cli_name} ({label} does not use importance weights; pass --imatrix only with a weighted --tensor-type/--output-tensor-type override)"
            ),
        );

        crate::assert_refused(
            &["hf-to-gguf", &format!("--outtype={cli_name}"), "--input", MISSING, "--output", "unused.gguf"],
            &format!("--outtype must be f16, bf16 or f32, got \"{cli_name}\""),
        );
    }
}

#[test]
fn audio_mmproj_image_tokens_paged_kv_and_daemon_matrix() {
    use rustymetal::gguf::Value;
    use rustymetal::gguf_write::GgufWriter;

    let work = TmpPath::dir("cli_audio_mmproj", "root");
    let model = work.join("tiny");
    crate::write_tiny_model(&model);
    let aud = work.join("audio_mmproj.gguf");
    let md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_audio_encoder".into(), Value::Bool(true)),
        ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
        ("clip.audio.projection_dim".into(), Value::U32(32)),
    ];
    let f = std::io::BufWriter::new(fs::File::create(&aud).unwrap());
    GgufWriter::new(f, &md, Vec::new()).unwrap().finish().unwrap();
    let (m_s, a_s) = (model.to_str().unwrap(), aud.to_str().unwrap());
    let mc = work.join("models.json");
    fs::write(&mc, format!(
        r#"{{"host":"127.0.0.1","port":0,"models":[{{"alias":"a","path":"{m_s}","device":"cpu","mmproj":"{a_s}","image_max_tokens":64}}]}}"#
    )).unwrap();
    let need_vis = "--image-min-tokens / --image-max-tokens need a vision --mmproj";
    for args in [
        &["serve", "--port", "0", "--cpu", "--mmproj", a_s, "--image-max-tokens", "64", m_s][..],
        &["serve", "--models-config", mc.to_str().unwrap()][..],
        &["generate", "--cpu", "--mmproj", a_s, "--image-min-tokens", "8", m_s, "hi"][..],
        &["embed", "--cpu", "--mmproj", a_s, "--image-max-tokens", "64", m_s, "--text", "hi"][..],
    ] {
        crate::assert_refused(args, need_vis);
    }
    let (code, _, err) = run_code(&["serve", "--exact", "--paged-kv", "--mmproj", a_s, MISSING]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("--paged-kv cannot be combined with --mmproj"), "{err}");
    let xdg = TmpPath::dir("cli_audio_daemon", "xdg");
    let (code, out, err) = run_with_xdg(&xdg, &["daemon", "start", "--dry-run", MISSING, "--", "--mmproj", a_s]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains(&format!("--mmproj {a_s}")), "{out}");
}

mod train_p2;
mod train_p2_4a_ema;
mod train_p2_4a_ema_mem;
mod train_p2_4b_optimizer;
mod train_p2_4c_sac;
mod train_s2;
mod train_s3;
mod windows_launch;

#[test] fn train_p2_4a_ema_contract() { train_p2_4a_ema::run_contract(); }
#[test] fn train_p2_4a_ema_phase_b_and_profile_key() { train_p2_4a_ema_mem::run_phase_b_and_profile_key(); }
#[test] fn train_p2_4c_sac_contract() { train_p2_4c_sac::run_contract(); }
#[test] fn train_s2_telemetry_trace_contract() { train_s2::run_contract(); }
#[test] fn train_s3_plan_cache_contract() { train_s3::run_contract(); }
#[test] fn windows_launch_refuses_implicit_cwd_config() { windows_launch::run_windows_launch_refuses_implicit_cwd_config(); }

mod nb_lora;

#[test]
fn nb_lora_flags() {
    nb_lora::flags();
}

#[test]
fn nb_lora_headers_and_preflight() {
    nb_lora::headers_and_preflight();
}

#[test]
fn nb_lora_resume_contract() {
    nb_lora::resume_contract();
}


#[test]
fn train_p2_4b_optimizer_contract() {
    train_p2_4b_optimizer::run_contract();
}
include!("vfdpo.rs");
mod rl_train;
#[test] fn rl_train_flags() { rl_train::rl_train_flags(); }
#[cfg(unix)]
#[test] fn rl_train_reward_protocol() { rl_train::rl_train_reward_protocol(); }
#[cfg(unix)]
#[test] fn rl_train_resume() { rl_train::rl_train_resume(); }
#[test] fn prime_reward_flags() { rl_train::prime::reward_flags(); }
#[test] fn prime_pre_mapping_identity() { rl_train::prime::pre_mapping_identity(); }
#[test] fn prime_resume_contract() { rl_train::prime::resume_contract(); }
