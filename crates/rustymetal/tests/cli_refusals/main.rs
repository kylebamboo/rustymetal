#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! CLI flag combinations that would be silently ignored are refused before any model loads:
//! `generate --mtp` with `--adapter` / `--draft-model`, LoRA-only training flags with `--ia3` (and
//! `--feedforward-modules` without it), `dpo-train --init-adapter` with adapter-creation flags, and
//! `serve --control-vector-layer-range` without a control vector. The model paths do not exist, so an accepted combination fails later with a
//! different (load) error.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
mod lora_resume;

use std::path::Path;
use std::process::Command;
pub(crate) use tmp_path::TmpPath;

pub(crate) const MISSING: &str = "/nonexistent/rustymetal-cli-refusals/model.gguf";

/// `(success, stderr)` of `rustymetal <args>`.
pub(crate) fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// `(success, stdout, stderr)` of `rustymetal <args>`.
pub(crate) fn run_full(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

pub(crate) fn assert_refused(args: &[&str], needle: &str) {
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
pub(crate) fn write_tiny_model(model_dir: &Path) {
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
    assert_refused(
        &["wsp", "auto-deloop", "--model", no_dir, "--prompts", ps, "--budget", "10", "--save-gguf", "out.gguf"],
        "--save-gguf requires a .gguf --model input",
    );
    assert_refused(
        &["wsp", "auto-deloop", "--model", MISSING, "--prompts", ps, "--budget", "10", "--save-gguf", "out.gguf", "--copy-shards"],
        "--save-gguf cannot be combined with --save-checkpoint or --copy-shards",
    );
    assert_refused(&["wsp", "auto-deloop", "--model", no_dir, "--prompts", es, "--budget", "10"], "contains no non-empty lines");
    assert_refused(
        &["wsp", "auto-deloop", "--model", quant_dir.to_str().unwrap(), "--prompts", ps, "--budget", "10"],
        "quantized checkpoints are not supported",
    );
    assert_refused(&["wsp", "verify-quant", "--edits", ps], "--base-bf16 is required");
}

pub(crate) fn run_code(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_raw_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = String::from("{");
    let mut off = 0usize;
    for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "{name:?}:{{\"dtype\":{dtype:?},\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            sh.join(",")
        ));
        off = end;
    }
    header.push('}');
    let mut h = header.into_bytes();
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    for (_, _, _, bytes) in entries {
        file.extend_from_slice(bytes);
    }
    std::fs::write(path, file).unwrap();
}

#[test]
fn prune_and_hf_to_gguf_cli_help_usage_and_refusals_e1_1_to_e1_10_and_sigbus() {
    let work = TmpPath::dir("prune-cli-refusals", "root");

    // Bare `rustymetal prune` prints help and exits 0; unknown sub exits 2 with exact usage string.
    let (code, out, err) = run_code(&["prune"]);
    assert_eq!(code, Some(0), "bare prune failed: {err}");
    assert!(out.contains("strip-vision") && err.is_empty(), "out={out:?} err={err:?}");

    let (code, out, err) = run_code(&["prune", "--help"]);
    assert_eq!(code, Some(0));
    assert!(out.contains("strip-vision") && out.contains("reap-collect") && out.contains("reap-slice") && out.contains("width-ridge") && err.is_empty());

    let (code, out, err) = run_code(&["hf-to-gguf", "--help"]);
    assert_eq!(code, Some(0));
    assert!(out.contains("--text-only") && out.contains("--outtype") && err.is_empty());

    for bad_sub in ["bogus", "nope"] {
        let (code, _, err) = run_code(&["prune", bad_sub]);
        assert_eq!(code, Some(2), "prune {bad_sub}: {err}");
        assert!(
            err.contains("usage: prune strip-vision|reap-collect|reap-slice|width-ridge"),
            "prune {bad_sub}: {err}"
        );
    }

    for help_sub in ["reap-collect", "reap-slice", "width-ridge"] {
        let (code, out, err) = run_code(&["prune", help_sub, "--help"]);
        assert_eq!(code, Some(0), "{help_sub} --help: {err}");
        assert!(out.contains(help_sub) && err.is_empty());
    }
    for bad_rc in [
        &["prune", "reap-collect"][..],
        &["prune", "reap-collect", "--model", "/tmp/m", "--calib", "/tmp/c"],
        &["prune", "reap-collect", "--model", "/tmp/m", "--calib", "/tmp/c", "--output", "/tmp/o", "--ctx", "0"],
        &["prune", "reap-collect", "--model", "/tmp/m", "--calib", "/tmp/c", "--output", "/tmp/o", "--max-tokens", "0"],
        &["prune", "reap-collect", "--model", "/tmp/m", "--calib", "/tmp/c", "--output", "/tmp/o", "--token-weight", "bogus"],
        &["prune", "reap-collect", "--bogus"],
    ] {
        let (code, _, err) = run_code(bad_rc);
        assert_eq!(code, Some(2), "{bad_rc:?}: {err}");
        assert!(err.contains("usage: prune reap-collect --model <gguf|hf-dir> --calib <file.txt> --output <reap.json> [--ctx N] [--max-tokens N] [--token-weight none|post-norm]"), "{err}");
    }
    for bad_rs in [
        &["prune", "reap-slice"][..],
        &["prune", "reap-slice", "--input", "/tmp/i", "--reap", "/tmp/r", "--output", "/tmp/o"],
        &["prune", "reap-slice", "--input", "/tmp/i", "--reap", "/tmp/r", "--output", "/tmp/o", "--keep-experts", "abc"],
        &["prune", "reap-slice", "--input", "/tmp/i", "--reap", "/tmp/r", "--output", "/tmp/o", "--keep-experts", "2", "--criterion", "bogus"],
        &["prune", "reap-slice", "--bogus"],
    ] {
        let (code, _, err) = run_code(bad_rs);
        assert_eq!(code, Some(2), "{bad_rs:?}: {err}");
        assert!(err.contains("usage: prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K]"), "{err}");
    }

    for bad_strip in [
        &["prune", "strip-vision"][..],
        &["prune", "strip-vision", "--input", "/tmp/a"],
        &["prune", "strip-vision", "--bogus"],
    ] {
        let (code, _, err) = run_code(bad_strip);
        assert_eq!(code, Some(2), "{bad_strip:?}: {err}");
        assert!(
            err.contains("usage: prune strip-vision --input <hf-dir> --output <out-dir>"),
            "{bad_strip:?}: {err}"
        );
    }

    for bad_hf in [
        &["hf-to-gguf"][..],
        &["hf-to-gguf", "--input", "/tmp/a"],
        &["hf-to-gguf", "--bogus"],
    ] {
        let (code, _, err) = run_code(bad_hf);
        assert_eq!(code, Some(2), "{bad_hf:?}: {err}");
        assert!(err.contains("usage: hf-to-gguf --input <hf-dir> --output <out.gguf>"), "{bad_hf:?}: {err}");
    }

    // E1.7: invalid --outtype (exit 1)
    let out_gguf = work.join("out.gguf");
    let (code, _, err) = run_code(&[
        "hf-to-gguf",
        "--input",
        MISSING,
        "--output",
        out_gguf.to_str().unwrap(),
        "--outtype",
        "q4_k_m",
    ]);
    assert_eq!(code, Some(1), "E1.7 exit code: {err}");
    assert!(
        err.contains("hf-to-gguf: --outtype must be f16, bf16 or f32, got \"q4_k_m\""),
        "E1.7 stderr: {err}"
    );

    // E1.8: --input is not a directory (file and nonexistent path, exit 1)
    let regular_file = work.join("not_a_dir.bin");
    std::fs::write(&regular_file, b"x").unwrap();
    for bad_in in [regular_file.to_str().unwrap(), MISSING] {
        let (code, _, err) = run_code(&[
            "hf-to-gguf",
            "--input",
            bad_in,
            "--output",
            out_gguf.to_str().unwrap(),
        ]);
        assert_eq!(code, Some(1), "E1.8 exit code for {bad_in}: {err}");
        assert!(
            err.contains(&format!("hf-to-gguf: --input {bad_in} is not a directory")),
            "E1.8 stderr: {err}"
        );
    }

    // SIGBUS guard on hf-to-gguf: output == input model.safetensors
    let sigbus_dir = work.join("sigbus-model");
    write_tiny_model(&sigbus_dir);
    let in_shard = sigbus_dir.join("model.safetensors");
    let shard_before = std::fs::read(&in_shard).unwrap();
    let (code, _, err) = run_code(&[
        "hf-to-gguf",
        "--input",
        sigbus_dir.to_str().unwrap(),
        "--output",
        in_shard.to_str().unwrap(),
        "--pre",
        "qwen2",
    ]);
    assert_eq!(code, Some(1), "SIGBUS exit code: {err}");
    assert!(
        err.contains(&format!("output {} is one of the input files", in_shard.display())),
        "SIGBUS stderr: {err}"
    );
    assert_eq!(std::fs::read(&in_shard).unwrap(), shard_before, "input shard mutated");

    // E1.1: output is the input directory
    let (code, _, err) = run_code(&[
        "prune",
        "strip-vision",
        "--input",
        sigbus_dir.to_str().unwrap(),
        "--output",
        sigbus_dir.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "E1.1: {err}");
    assert!(
        err.contains(&format!("strip-vision: output {} is the input directory", sigbus_dir.display())),
        "E1.1 stderr: {err}"
    );

    // E1.2: output already exists
    let existing_out = work.join("already-here");
    std::fs::create_dir_all(&existing_out).unwrap();
    let (code, _, err) = run_code(&[
        "prune",
        "strip-vision",
        "--input",
        sigbus_dir.to_str().unwrap(),
        "--output",
        existing_out.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "E1.2: {err}");
    assert!(
        err.contains(&format!("strip-vision: output {} already exists", existing_out.display())),
        "E1.2 stderr: {err}"
    );

    // E1.5: config.json has no text_config
    let fresh_out = work.join("never-created");
    let (code, _, err) = run_code(&[
        "prune",
        "strip-vision",
        "--input",
        sigbus_dir.to_str().unwrap(),
        "--output",
        fresh_out.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "E1.5: {err}");
    assert!(err.contains("strip-vision: config.json has no text_config"), "E1.5 stderr: {err}");
    assert!(!fresh_out.exists(), "E1.5 created output dir");

    // E1.6: expected model.safetensors or model.safetensors.index.json in {input}
    let no_st_dir = work.join("no-safetensors");
    std::fs::create_dir_all(&no_st_dir).unwrap();
    std::fs::write(no_st_dir.join("config.json"), r#"{"text_config":{"model_type":"qwen3"}}"#).unwrap();
    let (code, _, err) = run_code(&[
        "prune",
        "strip-vision",
        "--input",
        no_st_dir.to_str().unwrap(),
        "--output",
        fresh_out.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "E1.6: {err}");
    assert!(
        err.contains(&format!(
            "strip-vision: expected model.safetensors or model.safetensors.index.json in {}",
            no_st_dir.display()
        )),
        "E1.6 stderr: {err}"
    );

    // Helper for E1.3, E1.4, E1.9, E1.10 CLI runs
    let check_strip_err = |tag: &str, tensors: &[(&str, &str, &[usize], &[u8])], needle: &str| {
        let d = work.join(tag);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), r#"{"text_config":{"model_type":"qwen3"}}"#).unwrap();
        write_raw_safetensors(&d.join("model.safetensors"), tensors);
        let out_d = work.join(format!("{tag}-out"));
        let (code, _, err) = run_code(&[
            "prune",
            "strip-vision",
            "--input",
            d.to_str().unwrap(),
            "--output",
            out_d.to_str().unwrap(),
        ]);
        assert_eq!(code, Some(1), "{tag}: {err}");
        assert!(err.contains(needle), "{tag}: expected {needle:?}, got {err:?}");
        assert!(!out_d.exists(), "{tag}: output dir was created on error");
    };

    // E1.3: no tensors matched the multimodal skip list
    check_strip_err(
        "e1-3",
        &[("model.embed_tokens.weight", "BF16", &[2, 2], &[0u8; 8])],
        "strip-vision: no tensors matched the multimodal skip list",
    );

    // E1.4: protected tensor under a skip prefix
    check_strip_err(
        "e1-4",
        &[
            ("vision_tower.patch.weight", "BF16", &[2, 2], &[0u8; 8]),
            ("vision_tower.per_layer_token_embd.weight", "BF16", &[2, 2], &[0u8; 8]),
        ],
        "strip-vision: refusing to strip protected tensor \"vision_tower.per_layer_token_embd.weight\"",
    );

    // E1.9: wrapper normalization collision
    check_strip_err(
        "e1-9",
        &[
            ("vision_tower.patch.weight", "BF16", &[2, 2], &[0u8; 8]),
            ("model.embed_tokens.weight", "BF16", &[2, 2], &[0u8; 8]),
            ("model.language_model.embed_tokens.weight", "BF16", &[2, 2], &[0u8; 8]),
        ],
        "strip-vision: tensor \"model.embed_tokens.weight\" collides after wrapper normalization",
    );

    // E1.10: leftover non-text tensor after normalization
    check_strip_err(
        "e1-10",
        &[
            ("vision_tower.patch.weight", "BF16", &[2, 2], &[0u8; 8]),
            ("model.mm_projector.0.weight", "BF16", &[2, 2], &[0u8; 8]),
        ],
        "strip-vision: leftover non-text tensor \"model.mm_projector.0.weight\" after normalization; refusing to write",
    );

    // Slice 2 REAP CLI refusals (E2.1, E2.2, E2.3, E2.14 — exit 1).
    let big_reap = work.join("oversized.reap.json");
    std::fs::write(&big_reap, vec![b' '; 1_048_577]).unwrap();
    let check_reap_err = |reap_file: &Path, needle: &str| {
        let out_p = work.join("never-sliced.gguf");
        let (code, _, err) = run_code(&[
            "prune", "reap-slice", "--input", MISSING, "--reap", reap_file.to_str().unwrap(),
            "--output", out_p.to_str().unwrap(), "--keep-experts", "2",
        ]);
        assert_eq!(code, Some(1), "expected exit 1 for {needle}: {err}");
        assert!(err.contains(needle), "expected {needle:?} in {err:?}");
        assert!(!out_p.exists());
    };
    check_reap_err(&big_reap, &format!("reap-slice: REAP file {} is 1048577 bytes, over the 1048576-byte limit", big_reap.display()));
    for (fname, body, needle) in [
        ("e2-2a.json", r#"{"total_tokens":1}"#, "reap-slice: REAP file is missing schema"),
        ("e2-2b.json", r#"{"schema":"wrong/0"}"#, "reap-slice: unsupported REAP schema \"wrong/0\" (expected \"rustymetal.reap/1\")"),
        ("e2-3a.json", r#"{"schema":"rustymetal.reap/1","wsum_q":[]}"#, "reap-slice: REAP file has unknown field \"wsum_q\""),
        ("e2-3b.json", r#"{"schema":"rustymetal.reap/1","model":{}}"#, "reap-slice: REAP file is missing field \"total_tokens\""),
        ("e2-3c.json", r#"{"schema":"rustymetal.reap/1","schema":"rustymetal.reap/1"}"#, "reap-slice: REAP JSON contains duplicate key \"schema\""),
        (
            "e2-14.json",
            r#"{"schema":"rustymetal.reap/1","model":{"arch":"qwen3moe","block_count":1,"expert_count":2,"expert_used_count":1,"hidden_size":8},"total_tokens":0,"criterion_meta":{"renormalize_router_weights":true,"gemma4_single_scale":false,"inkling2_loop_pass_norm":false,"nemotron_h_latent_norm":false,"token_weight":"none"},"blocks":[null]}"#,
            "reap-slice: REAP file has total_tokens 0",
        ),
    ] {
        let p = work.join(fname);
        std::fs::write(&p, body).unwrap();
        check_reap_err(&p, needle);
    }

    // Slice 3 width-ridge CLI parse (exit 2) & pre-load runtime refusals E3.3/E3.6/E3.9 (exit 1).
    for bad_wr in [
        &["prune", "width-ridge"][..],
        &["prune", "width-ridge", "--input", "/tmp/i", "--output", "/tmp/o", "--calib", "/tmp/c"],
        &["prune", "width-ridge", "--input", "/tmp/i", "--output", "/tmp/o", "--calib", "/tmp/c", "--prune-ratio", "1.0"],
        &["prune", "width-ridge", "--input", "/tmp/i", "--output", "/tmp/o", "--calib", "/tmp/c", "--keep-d-ff", "256", "--threads", "0"],
    ] {
        let (code, _, err) = run_code(bad_wr);
        assert_eq!(code, Some(2), "{bad_wr:?}: {err}");
        assert!(err.contains("usage: prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> (--keep-d-ff N | --prune-ratio F)"), "{err}");
    }
    for (args, needle) in [
        (&["prune", "width-ridge", "--input", MISSING, "--output", "/tmp/o", "--calib", MISSING, "--keep-d-ff", "300"][..], "width-ridge: --keep-d-ff 300 is not a multiple of 256"),
        (&["prune", "width-ridge", "--input", MISSING, "--output", "/tmp/o", "--calib", MISSING, "--keep-d-ff", "256", "--lambda0", "0.2"], "width-ridge: --lambda0 0.2 is outside [0.01, 0.10]"),
        (&["prune", "width-ridge", "--input", MISSING, "--output", "/tmp/o", "--calib", MISSING, "--keep-d-ff", "256", "--prune-ratio", "0.5"], "width-ridge: --keep-d-ff and --prune-ratio cannot be combined"),
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains(needle), "expected {needle:?} in {err:?}");
    }
}
