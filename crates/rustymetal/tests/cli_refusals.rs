#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! CLI flag combinations that would be silently ignored are refused before any model loads:
//! `generate --mtp` with `--adapter` / `--draft-model`, LoRA-only training flags with `--ia3` (and
//! `--feedforward-modules` without it), `dpo-train --init-adapter` with adapter-creation flags, and
//! `serve --control-vector-layer-range` without a control vector. The model paths do not exist, so an accepted combination fails later with a
//! different (load) error.

#[path = "support/tmp_path.rs"]
mod tmp_path;

use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

const MISSING: &str = "/nonexistent/rustymetal-cli-refusals/model.gguf";

/// `(success, stderr)` of `rustymetal <args>`.
fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// `(success, stdout, stderr)` of `rustymetal <args>`.
fn run_full(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_refused(args: &[&str], needle: &str) {
    let (ok, err) = run(args);
    assert!(!ok && err.contains(needle), "{args:?}: expected a refusal containing {needle:?}, got: {err}");
}

fn assert_not_refused(args: &[&str], needle: &str) {
    let (ok, err) = run(args);
    assert!(!ok, "{args:?} unexpectedly succeeded");
    assert!(!err.contains(needle), "{args:?}: unexpected refusal: {err}");
}

#[test]
fn generate_refuses_mtp_with_adapter_or_draft_model() {
    let adapter = "--mtp cannot be combined with --adapter";
    let draft = "--mtp cannot be combined with --draft-model";
    assert_refused(&["generate", "--adapter", "/nonexistent/ad", "--mtp=2", MISSING, "hi"], adapter);
    assert_refused(&["generate", "--mtp", "--adapter", "/nonexistent/ad", MISSING, "hi"], adapter);
    assert_refused(&["generate", "--mtp=1", "--draft-model", "/nonexistent/d.gguf", MISSING, "hi"], draft);
    // `--no-mtp` / `--mtp=0` with an adapter or draft model stays valid
    assert_not_refused(&["generate", "--no-mtp", "--adapter", "/nonexistent/ad", MISSING, "hi"], "--mtp cannot");
    assert_not_refused(&["generate", "--mtp=0", "--draft-model", "/nonexistent/d.gguf", MISSING, "hi"], "--mtp cannot");
}

#[test]
fn generate_mtp_takes_a_space_separated_depth() {
    // `--mtp K` consumes a 0..=3 depth instead of reading it as the model path
    assert_refused(&["generate", "--mtp", "2", "--adapter", "/nonexistent/ad", MISSING, "hi"], "--mtp cannot be combined with --adapter");
    let (ok, err) = run(&["generate", "--mtp", "0", "--adapter", "/nonexistent/ad", MISSING, "hi"]);
    assert!(!ok && err.contains(MISSING) && !err.contains("usage:"), "--mtp 0: expected a load error for the model path, got: {err}");
    // a bare `--mtp` still leaves a following model path alone; depths beyond 3 are refused
    let (ok, err) = run(&["generate", "--mtp", MISSING, "hi"]);
    assert!(!ok && err.contains(MISSING) && !err.contains("usage:"), "bare --mtp: {err}");
    assert_refused(&["generate", "--mtp=7", MISSING, "hi"], "expected 0, 1, 2, or 3");
}

#[test]
fn training_clis_refuse_flags_that_do_not_apply_to_the_adapter_kind() {
    for cmd in ["lora-train", "dpo-train"] {
        for (flag, val) in [
            ("--rank", Some("4")),
            ("--alpha", Some("8")),
            ("--rslora", None),
            ("--dropout", Some("0.1")),
            ("--seed", Some("7")),
            ("--rank-pattern", Some("q_proj:4")),
            ("--alpha-pattern", Some("q_proj:8")),
            ("--loraplus-lr-ratio", Some("16")),
        ] {
            let mut args = vec![cmd, "--ia3", flag];
            args.extend(val);
            args.extend(["--out", "/nonexistent/out", MISSING]);
            assert_refused(&args, &format!("{flag} configure LoRA adapters only and do not apply with --ia3"));
        }
        assert_refused(
            &[cmd, "--ia3", "--rank", "4", "--rslora", "--out", "/nonexistent/out", MISSING],
            "--rank, --rslora configure LoRA adapters only",
        );
        assert_refused(
            &[cmd, "--feedforward-modules", "down_proj", "--out", "/nonexistent/out", MISSING],
            "--feedforward-modules configures IA3 adapters only",
        );
        // the applicable combinations pass the check (and then fail to load the missing model)
        assert_not_refused(&[cmd, "--ia3", "--feedforward-modules", "down_proj", "--out", "/nonexistent/out", MISSING], "only");
        assert_not_refused(&[cmd, "--rank", "4", "--rslora", "--out", "/nonexistent/out", MISSING], "only");
    }
}

/// `dpo-train --init-adapter` with an adapter-creation flag gets the specific `--init-adapter`
/// refusal before any `--ia3` flag check (and before the model loads).
#[test]
fn dpo_train_init_adapter_refusal_wins_over_the_ia3_flag_checks() {
    let init = "--init-adapter loads an existing adapter and cannot be combined";
    let base = ["dpo-train", "--init-adapter", "/nonexistent/ad", "--out", "/nonexistent/out"];
    for extra in [&["--feedforward-modules", "down_proj"][..], &["--ia3", "--rank", "4"], &["--rank", "4"]] {
        let mut args = base.to_vec();
        args.extend(extra);
        args.push(MISSING);
        assert_refused(&args, init);
    }
}

#[test]
fn serve_refuses_control_vector_layer_range_without_a_control_vector() {
    let msg = "--control-vector-layer-range needs --control-vector";
    assert_refused(&["serve", "-m", MISSING, "--port", "0", "--control-vector-layer-range", "0", "1"], msg);
    assert_not_refused(
        &["serve", "-m", MISSING, "--port", "0", "--control-vector", "/nonexistent/cv.gguf", "--control-vector-layer-range", "0", "1"],
        msg,
    );
}

#[test]
fn dpo_train_refuses_ref_cache_flags_with_non_dpo_or_missing_cache_path() {
    for loss in ["simpo", "orpo"] {
        assert_refused(
            &["dpo-train", "--loss", loss, "--cache-ref-logprobs", "/nonexistent/cache.safetensors", "--out", "/nonexistent/out", MISSING],
            "--cache-ref-logprobs is only valid with --loss dpo",
        );
        assert_refused(
            &["dpo-train", "--loss", loss, "--rewrite-ref-logprobs", "--out", "/nonexistent/out", MISSING],
            "--rewrite-ref-logprobs is only valid with --loss dpo",
        );
        assert_refused(
            &["dpo-train", "--loss", loss, "--cache-ref-logprobs", "/nonexistent/cache.safetensors", "--rewrite-ref-logprobs", "--out", "/nonexistent/out", MISSING],
            "--cache-ref-logprobs is only valid with --loss dpo",
        );
    }
    assert_refused(
        &["dpo-train", "--rewrite-ref-logprobs", "--out", "/nonexistent/out", MISSING],
        "--rewrite-ref-logprobs requires --cache-ref-logprobs <file>",
    );
    assert_refused(
        &["dpo-train", "--loss", "dpo", "--rewrite-ref-logprobs", "--out", "/nonexistent/out", MISSING],
        "--rewrite-ref-logprobs requires --cache-ref-logprobs <file>",
    );
    // Valid combinations pass flag validation and fail later on the missing model path
    assert_not_refused(
        &["dpo-train", "--loss", "dpo", "--cache-ref-logprobs", "/nonexistent/cache.safetensors", "--out", "/nonexistent/out", MISSING],
        "only valid with --loss dpo",
    );
    assert_not_refused(
        &["dpo-train", "--loss", "dpo", "--cache-ref-logprobs", "/nonexistent/cache.safetensors", "--rewrite-ref-logprobs", "--out", "/nonexistent/out", MISSING],
        "requires --cache-ref-logprobs",
    );
}

/// Tiny 1-layer Qwen3 BF16 safetensors checkpoint (vocab 64, hidden 32) + `tokenizer.json`.
fn write_tiny_model(model_dir: &Path) {
    use reference::rng::Rng;
    use rustymetal::{Array, Device, Dtype, safetensors};

    std::fs::create_dir_all(model_dir).unwrap();
    let (v, d) = (64usize, 32usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();

    // Minimal word-level/character tokenizer.json covering ASCII letters & spaces in vocab 0..64
    let mut vocab_entries = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".chars().enumerate() {
        vocab_entries.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    std::fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();

    let mut r = Rng::new(77);
    let mut make = |shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)
    };
    let tensors_owned = vec![
        ("model.embed_tokens.weight", make(&[v, d], 0.3, 0.0)),
        ("model.layers.0.self_attn.q_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.k_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.v_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.o_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.q_norm.weight", make(&[16], 0.1, 1.0)),
        ("model.layers.0.self_attn.k_norm.weight", make(&[16], 0.1, 1.0)),
        ("model.layers.0.input_layernorm.weight", make(&[d], 0.1, 1.0)),
        ("model.layers.0.post_attention_layernorm.weight", make(&[d], 0.1, 1.0)),
        ("model.layers.0.mlp.gate_proj.weight", make(&[64, d], 0.2, 0.0)),
        ("model.layers.0.mlp.up_proj.weight", make(&[64, d], 0.2, 0.0)),
        ("model.layers.0.mlp.down_proj.weight", make(&[d, 64], 0.2, 0.0)),
        ("model.norm.weight", make(&[d], 0.1, 1.0)),
        ("lm_head.weight", make(&[v, d], 0.2, 0.0)),
    ];
    let refs: Vec<(&str, &Array)> = tensors_owned.iter().map(|(k, a)| (*k, a)).collect();
    safetensors::save(model_dir.join("model.safetensors"), &refs, &[]).unwrap();
}

#[test]
fn dpo_train_cli_ref_cache_create_hit_rewrite_and_corrupt_refusal() {
    let root = TmpPath::dir("dpo-cli-ref-cache", "root");
    let model_dir = root.join("model");
    write_tiny_model(&model_dir);

    let data_path = root.join("prefs.jsonl");
    std::fs::write(
        &data_path,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"efg\"}\n{\"prompt\":\"hi\",\"chosen\":\"jkl\",\"rejected\":\"mn\"}\n",
    )
    .unwrap();
    let cache_path = root.join("refs.safetensors");
    let out1 = root.join("ad1");
    let out2 = root.join("ad2");
    let out3 = root.join("ad3");

    let ms = model_dir.to_str().unwrap();
    let ds = data_path.to_str().unwrap();
    let cs = cache_path.to_str().unwrap();

    // 1. First run creates cache + trains with --batch 2 --accum 2
    let (ok, err1) = run(&[
        "dpo-train", "--cpu", "--raw", "--steps", "2", "--batch", "2", "--accum", "2",
        "--rank", "2", "--alpha", "4", "--data", ds, "--cache-ref-logprobs", cs,
        "--out", out1.to_str().unwrap(), ms,
    ]);
    assert!(ok, "first cached run failed: {err1}");
    assert!(err1.contains("ref logprobs: computed 2 pair(s) with pi_ref = base"), "unexpected stderr: {err1}");
    let cached_bytes = std::fs::read(&cache_path).unwrap();

    // 2. Second run hits cache, leaves cache bytes untouched, and matches adapter weights bit-for-bit
    let (ok, err2) = run(&[
        "dpo-train", "--cpu", "--raw", "--steps", "2", "--batch", "2", "--accum", "2",
        "--rank", "2", "--alpha", "4", "--data", ds, "--cache-ref-logprobs", cs,
        "--out", out2.to_str().unwrap(), ms,
    ]);
    assert!(ok, "cache hit run failed: {err2}");
    assert!(err2.contains("ref logprobs: cache hit"), "expected cache hit, got: {err2}");
    assert_eq!(std::fs::read(&cache_path).unwrap(), cached_bytes);
    assert_eq!(
        std::fs::read(out1.join("adapter_model.safetensors")).unwrap(),
        std::fs::read(out2.join("adapter_model.safetensors")).unwrap(),
        "cache hit run produced different adapter weights"
    );

    // 3. --rewrite-ref-logprobs recomputes and atomically replaces
    let (ok, err3) = run(&[
        "dpo-train", "--cpu", "--raw", "--steps", "1", "--rank", "2", "--alpha", "4",
        "--data", ds, "--cache-ref-logprobs", cs, "--rewrite-ref-logprobs",
        "--out", out3.to_str().unwrap(), ms,
    ]);
    assert!(ok, "rewrite run failed: {err3}");
    assert!(err3.contains("ref logprobs: recomputed 2 pair(s), replaced"), "unexpected rewrite stderr: {err3}");

    // 4. Dataset key mismatch aborts fail-closed BEFORE step 0 (no `step ` line, cache untouched)
    let data2_path = root.join("prefs2.jsonl");
    std::fs::write(
        &data2_path,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"xyz\"}\n{\"prompt\":\"hi\",\"chosen\":\"jkl\",\"rejected\":\"mn\"}\n",
    )
    .unwrap();
    let before_mismatch = std::fs::read(&cache_path).unwrap();
    let (ok, err_mm) = run(&[
        "dpo-train", "--cpu", "--raw", "--steps", "1", "--rank", "2", "--alpha", "4",
        "--data", data2_path.to_str().unwrap(), "--cache-ref-logprobs", cs,
        "--out", out3.to_str().unwrap(), ms,
    ]);
    assert!(!ok, "mismatched dataset unexpectedly hit cache");
    assert!(err_mm.contains("dataset_sha256") && !err_mm.contains("step "), "unexpected mismatch stderr: {err_mm}");
    assert_eq!(std::fs::read(&cache_path).unwrap(), before_mismatch, "mismatched run overwrote cache");

    // 5. Corrupt cache aborts fail-closed BEFORE step 0 (no `step ` line, no overwrite)
    std::fs::write(&cache_path, b"corrupt-bytes").unwrap();
    let (ok, err4) = run(&[
        "dpo-train", "--cpu", "--raw", "--steps", "1", "--rank", "2", "--alpha", "4",
        "--data", ds, "--cache-ref-logprobs", cs,
        "--out", out3.to_str().unwrap(), ms,
    ]);
    assert!(!ok, "corrupt cache unexpectedly succeeded");
    assert!(!err4.contains("step "), "corrupt cache fell back into training loop: {err4}");
    assert_eq!(std::fs::read(&cache_path).unwrap(), b"corrupt-bytes", "corrupt cache was overwritten");
}

#[test]
fn training_help_lists_preflight_flags_and_never_probes() {
    for cmd in ["lora-train", "dpo-train"] {
        let (ok, out, err) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {err}");
        for flag in ["--skip-preflight", "--preflight-only", "--trace-peak-mem"] {
            assert!(out.contains(flag), "{cmd} --help missing {flag}: {out}");
        }
        assert!(!out.contains("preflight: estimated") && !err.contains("preflight:"), "{cmd} --help probed: {out} {err}");
    }
}

#[test]
fn preflight_only_missing_model_exits_one_naming_path() {
    for cmd in ["lora-train", "dpo-train"] {
        for extra in [&[][..], &["--cpu"][..]] {
            let mut args = vec![cmd, "--preflight-only"];
            args.extend_from_slice(extra);
            args.push(MISSING);
            let (ok, out, err) = run_full(&args);
            assert!(!ok, "{args:?} unexpectedly succeeded");
            assert!(err.contains(MISSING), "{args:?}: error did not name path: {err}");
            assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
            assert!(!err.contains("usage:") && !err.contains("preflight: estimated"), "{args:?}: unexpected stderr: {err}");
            assert!(out.is_empty(), "{args:?}: unexpected stdout: {out}");
        }
    }
}

#[test]
fn tiny_model_preflight_pass_is_silent_and_preflight_only_reports() {
    let root = TmpPath::dir("train-preflight-cli", "root");
    let model_dir = root.join("model");
    write_tiny_model(&model_dir);
    let data_path = root.join("prefs.jsonl");
    std::fs::write(
        &data_path,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"efg\"}\n{\"prompt\":\"hi\",\"chosen\":\"jkl\",\"rejected\":\"mn\"}\n",
    )
    .unwrap();
    let ms = model_dir.to_str().unwrap();
    let ds = data_path.to_str().unwrap();
    let out1 = root.join("ad1");
    let out2 = root.join("ad2");

    // 1. Tiny model GPU training: preflight Pass is silent (no `preflight:` line on stderr)
    let (ok, _, err) = run_full(&[
        "dpo-train", "--raw", "--low-mem", "--steps", "1", "--batch", "1", "--rank", "2",
        "--alpha", "4", "--data", ds, "--out", out1.to_str().unwrap(), ms,
    ]);
    assert!(ok, "tiny-model dpo-train failed: {err}");
    assert!(err.contains("step "), "training did not run a step: {err}");
    assert!(!err.contains("preflight:"), "Pass preflight was not silent: {err}");

    // 2. --trace-peak-mem prints the measured summary line after step 0
    let (ok, _, err) = run_full(&[
        "dpo-train", "--raw", "--low-mem", "--trace-peak-mem", "--steps", "1", "--batch", "1",
        "--rank", "2", "--alpha", "4", "--data", ds, "--out", out2.to_str().unwrap(), ms,
    ]);
    assert!(ok, "tiny-model --trace-peak-mem run failed: {err}");
    assert!(err.contains("preflight: peak-mem trace: peak metal alloc "), "missing trace line: {err}");

    // 3. --preflight-only without --out: CPU mode prints header/limits/PASS, stdout empty
    let (ok, out, err) = run_full(&["dpo-train", "--cpu", "--low-mem", "--preflight-only", ms]);
    assert!(ok, "--preflight-only failed: {err}");
    assert!(err.contains("preflight: PASS: peak "), "missing PASS line: {err}");
    assert!(err.contains("  limits: cpu mode (Metal wired checks skipped);"), "missing cpu limits line: {err}");
    assert!(out.is_empty(), "unexpected stdout: {out}");

    // 4. --skip-preflight parses with --preflight-only (lora-train, no model load)
    let (ok, out, err) = run_full(&["lora-train", "--cpu", "--low-mem", "--preflight-only", "--skip-preflight", ms]);
    assert!(ok, "lora-train --preflight-only --skip-preflight failed: {err}");
    assert!(err.contains("preflight: PASS: peak "), "missing PASS line: {err}");
    assert!(out.is_empty(), "unexpected stdout: {out}");
}

/// `--grad-checkpoint` / `--checkpoint-every N` / `--low-mem` are accepted by both training CLIs
/// (they pass argument validation and fail later on the missing model), and an invalid
/// `--checkpoint-every` count is refused with the pinned integer message and usage text.
#[test]
fn training_clis_accept_checkpoint_flags_and_refuse_invalid_counts() {
    for cmd in ["lora-train", "dpo-train"] {
        for extra in [
            &["--grad-checkpoint"][..],
            &["--checkpoint-every", "0"],
            &["--checkpoint-every", "2"],
            &["--checkpoint-every", "0", "--grad-checkpoint"],
            &["--checkpoint-every", "2", "--low-mem"],
            &["--low-mem", "--grad-checkpoint"],
        ] {
            let mut args = vec![cmd];
            args.extend(extra);
            args.extend(["--out", "/nonexistent/out", MISSING]);
            let (ok, err) = run(&args);
            assert!(!ok, "{args:?} unexpectedly succeeded");
            assert!(
                err.contains(MISSING) && !err.contains("usage:") && !err.contains("expected a non-negative integer"),
                "{args:?}: expected a load error for the model path, got: {err}"
            );
        }
        for (bad, needle) in [
            ("abc", "expected a non-negative integer, got \"abc\""),
            ("1.5", "expected a non-negative integer, got \"1.5\""),
            ("-1", "expected a non-negative integer, got \"-1\""),
            ("", "expected a non-negative integer, got \"\""),
            // the next flag is consumed as the count value and refused the same way
            ("--out", "expected a non-negative integer, got \"--out\""),
        ] {
            let (ok, err) = run(&[cmd, "--checkpoint-every", bad, "--out", "/nonexistent/out", MISSING]);
            assert!(!ok && err.contains(needle) && err.contains("usage:"), "{cmd} --checkpoint-every {bad:?}: {err}");
        }
        // a bare trailing `--checkpoint-every` with no value
        let (ok, err) = run(&[cmd, "--checkpoint-every"]);
        assert!(!ok && err.contains("--checkpoint-every needs a count") && err.contains("usage:"), "{cmd}: {err}");
    }
}

#[test]
fn wsp_auto_deloop_and_verify_quant_refuse_invalid_flags_before_model_load() {
    let work = TmpPath::dir("wsp-cli-preload-refusals", "root");
    let prompts = work.join("prompts.txt");
    let empty_prompts = work.join("empty.txt");
    let quant_dir = work.join("quant-model");
    std::fs::write(&prompts, "hello world\n").unwrap();
    std::fs::write(&empty_prompts, " \n\t\n").unwrap();
    std::fs::create_dir_all(&quant_dir).unwrap();
    std::fs::write(
        quant_dir.join("config.json"),
        r#"{"model_type":"qwen3","quantization":{"bits":4,"group_size":64}}"#,
    )
    .unwrap();
    let ps = prompts.to_str().unwrap();
    let es = empty_prompts.to_str().unwrap();
    let no_dir = "/nonexistent/rustymetal-cli-refusals/dense-model";

    assert_refused(&["wsp"], "missing wsp subcommand");
    assert_refused(&["wsp", "bogus"], "unknown wsp subcommand");
    assert_refused(&["wsp", "auto-deloop", "--bogus"], "unknown option");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "5"], "--budget must be 10, 25, or 50");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--top-cols", "0"], "--top-cols must be >= 1");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--max-kl", "nan"], "--max-kl must be finite >= 0");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--max-kl", "-0.1"], "--max-kl must be finite >= 0");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--edit-kind", "bogus"], "--edit-kind must be project or scale");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--target", "bogus"], "--target must be dense|attention|moe|auto");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--layer-chunk", "0"], "--layer-chunk must be >= 1");
    assert_refused(&["wsp", "auto-deloop", "--model", MISSING, "--prompts", ps, "--budget", "10"], "not a .gguf file");
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", es, "--budget", "10"], "contains no non-empty lines");
    assert_refused(
        &["wsp", "auto-deloop", "--model", quant_dir.to_str().unwrap(), "--prompts", ps, "--budget", "10"],
        "quantized checkpoints are not supported",
    );
    assert_refused(&["wsp", "verify-quant", "--edits", ps], "--base-bf16 is required");
}
