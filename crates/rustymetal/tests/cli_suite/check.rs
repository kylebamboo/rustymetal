//! Integration CLI matrix tests for `rustymetal check` (§§3, 4, 6).

use crate::TmpPath;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::{self, Json};
use rustymetal::safetensors::encode_raw_safetensors;
use std::path::Path;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn run_exit(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(bin()).args(args).output().expect("spawn rustymetal");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_check(args: &[&str]) -> (i32, String, String) {
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push("check");
    full.extend_from_slice(args);
    run_exit(&full)
}

fn write_tiny_gguf(path: &Path, with_mtp: bool) {
    let mut meta: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(if with_mtp { 3 } else { 2 })),
        ("llama.embedding_length".into(), Value::U32(128)),
        ("llama.attention.head_count".into(), Value::U32(2)),
        ("llama.attention.head_count_kv".into(), Value::U32(2)),
        ("llama.attention.key_length".into(), Value::U32(64)),
        ("llama.attention.value_length".into(), Value::U32(64)),
    ];
    let mut specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![8, 4] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F16, dims: vec![8, 4] },
    ];
    let mut payloads: Vec<Vec<u8>> = vec![vec![0u8; 64], vec![0u8; 64]];
    if with_mtp {
        meta.push(("llama.nextn_predict_layers".into(), Value::U32(1)));
        specs.push(TensorSpec { name: "blk.2.nextn.proj.weight".into(), ty: GgmlType::F16, dims: vec![8, 2] });
        payloads.push(vec![0u8; 32]);
    }
    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &meta, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(path, buf).unwrap();
}

fn write_tiny_hf(dir: &Path, with_sushi_mtp: bool) {
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"intermediate_size":256,"vocab_size":32}"#,
    )
    .unwrap();
    if with_sushi_mtp {
        let s0 = encode_raw_safetensors(
            &[
                ("model.embed_tokens.weight", "BF16", &[8, 4], &[0u8; 64]),
                ("model.layers.0.attn.weight", "BF16", &[6, 4], &[0u8; 48]),
            ],
            &[],
        )
        .unwrap();
        let sm = encode_raw_safetensors(
            &[("mtp.0.head.weight", "BF16", &[6, 4], &[0u8; 48])],
            &[],
        )
        .unwrap();
        let sn = encode_raw_safetensors(
            &[("ngram.table.weight", "U8", &[96], &[0u8; 96])],
            &[],
        )
        .unwrap();
        std::fs::write(dir.join("layer-0.safetensors"), &s0).unwrap();
        std::fs::write(dir.join("mtp-0.safetensors"), &sm).unwrap();
        std::fs::write(dir.join("ngram-0.safetensors"), &sn).unwrap();
        std::fs::write(
            dir.join(".sushi-pull.json"),
            format!(
                r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{}}},{{"path":"mtp-0.safetensors","size":{}}},{{"path":"ngram-0.safetensors","size":{}}}]}}"#,
                s0.len(),
                sm.len(),
                sn.len()
            ),
        )
        .unwrap();
    } else {
        let s = encode_raw_safetensors(
            &[
                ("model.embed_tokens.weight", "BF16", &[8, 4], &[0u8; 64]),
                ("model.layers.0.attn.weight", "BF16", &[6, 4], &[0u8; 48]),
            ],
            &[],
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), s).unwrap();
    }
}

#[test]
fn cli_matrix_check_parse_and_help() {
    // Both help forms exit 0, empty stderr, zero I/O.
    for args in [&["check", "--help"][..], &["check", "-h"][..], &["help", "check"][..]] {
        let (code, out, err) = run_exit(args);
        assert_eq!(code, 0, "help failed for {args:?}: {err}");
        assert!(err.is_empty(), "help wrote stderr: {err}");
        assert!(out.contains("rustymetal check"));
        assert!(out.contains("--kv-quant"));
        assert!(out.contains("--ctx-size"));
        assert!(out.contains("--device"));
    }

    // Exact byte-for-byte usage diagnostics (1 LF line on stderr, empty stdout even with --json, exit 2).
    let cases: &[(&[&str], &str)] = &[
        (&[], "check: expected a model path (pass <path> or -m/--model PATH)\n"),
        (&["--json"], "check: expected a model path (pass <path> or -m/--model PATH)\n"),
        (&["a.gguf", "b.gguf"], "check: duplicate model path (pass <path> or -m/--model PATH once)\n"),
        (&["a.gguf", "-m", "b.gguf"], "check: duplicate model path (pass <path> or -m/--model PATH once)\n"),
        (&["-m=a.gguf", "--model=b.gguf"], "check: duplicate model path (pass <path> or -m/--model PATH once)\n"),
        (&["-m"], "check: missing value for --model\n"),
        (&["--model="], "check: missing value for --model\n"),
        (&["--device", "metal", "-m", "--json"], "check: missing value for --model\n"),
        (&["--device", "metal", "--model=--json"], "check: missing value for --model\n"),
        (&["--device", "metal", "-m=--json"], "check: missing value for --model\n"),
        (&["-m", "--device", "metal"], "check: missing value for --model\n"),
        (&["-m", "--"], "check: missing value for --model\n"),
        (&["--model=--"], "check: missing value for --model\n"),
        (&["a.gguf", "--device"], "check: missing value for --device\n"),
        (&["a.gguf", "--device="], "check: missing value for --device\n"),
        (&["a.gguf", "--device", "--json"], "check: missing value for --device\n"),
        (&["a.gguf", "--device=--json"], "check: missing value for --device\n"),
        (&["a.gguf", "-c"], "check: missing value for --ctx-size\n"),
        (&["a.gguf", "--ctx="], "check: missing value for --ctx-size\n"),
        (&["a.gguf", "-c", "--json"], "check: missing value for --ctx-size\n"),
        (&["a.gguf", "--ctx-size=--json"], "check: missing value for --ctx-size\n"),
        (&["a.gguf", "-c=--json"], "check: missing value for --ctx-size\n"),
        (&["a.gguf", "--kv-quant"], "check: missing value for --kv-quant\n"),
        (&["a.gguf", "--kv-quant", "--json"], "check: missing value for --kv-quant\n"),
        (&["a.gguf", "--kv-quant=--json"], "check: missing value for --kv-quant\n"),
        (&["a.gguf", "--device", "metal", "--device=sm_90"], "check: duplicate option --device\n"),
        (&["a.gguf", "-c", "1024", "--ctx", "2048"], "check: duplicate option --ctx-size\n"),
        (&["a.gguf", "--kv-quant", "none", "--kv-quant=q8"], "check: duplicate option --kv-quant\n"),
        (&["a.gguf", "--json", "--json"], "check: duplicate option --json\n"),
        (&["--help", "-h"], "check: duplicate option --help\n"),
        (&["a.gguf", "--json=true"], "check: --json does not take a value\n"),
        (&["--help=1"], "check: --help does not take a value\n"),
        (&["a.gguf", "--device", "cuda"], "check: invalid --device \"cuda\" (expected auto|metal|sm_90|sm_100|sm_120)\n"),
        (&["a.gguf", "-c", "1"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "-c", "0"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "-c", "-8"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "-c=-8"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "--ctx-size=-8"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "--ctx-size", "999999999999999999999999999"], "check: --ctx-size must be an integer >= 2\n"),
        (&["a.gguf", "--kv-quant", "q8_0"], "check: invalid --kv-quant \"q8_0\" (use q8 for KV cache quantisation)\n"),
        (&["a.gguf", "--kv-quant", "fp8"], "check: invalid --kv-quant \"fp8\" (expected auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2)\n"),
        (&["a.gguf", "-z"], "check: unknown option \"-z\"\n"),
        (&["a.gguf", "--draft-head", "/tmp/d"], "check: unknown option \"--draft-head\"\n"),
        (&["a.gguf", "--draft-model", "/tmp/d"], "check: unknown option \"--draft-model\"\n"),
        (&["a.gguf", "--no-mtp"], "check: unknown option \"--no-mtp\"\n"),
    ];
    for &(args, want_err) in cases {
        let (code, out, err) = run_check(args);
        assert_eq!(code, 2, "args={args:?} err={err:?}");
        assert!(out.is_empty(), "expected empty stdout for args={args:?}, got {out:?}");
        assert_eq!(err, want_err, "args={args:?}");
    }

    // `--` and `./-weird.gguf` permit dash-leading paths (fail at header open exit 1, not usage exit 2).
    let (code, _, err) = run_check(&["--device", "sm_120", "--", "-weird-model.gguf"]);
    assert_eq!(code, 1, "dash-leading path after -- must pass CLI parser: {err}");
    assert!(err.contains("E_MODEL_HEADER"));
    let (code2, _, err2) = run_check(&["--device", "sm_120", "-m", "./-weird-model.gguf"]);
    assert_eq!(code2, 1, "./-leading path must pass CLI parser: {err2}");
    assert!(err2.contains("E_MODEL_HEADER"));
    let (code3, _, err3) = run_check(&["--device", "sm_120", "--model=./-weird-model.gguf"]);
    assert_eq!(code3, 1, "attached ./-leading path must pass CLI parser: {err3}");
    assert!(err3.contains("E_MODEL_HEADER"));
}

#[test]
fn cli_matrix_check_json_and_isolation() {
    let dir = TmpPath::dir("cli-check-json", "iso");
    let gguf_p = dir.join("tiny.gguf");
    write_tiny_gguf(&gguf_p, false);
    let hf_dir = dir.join("hf");
    std::fs::create_dir(&hf_dir).unwrap();
    write_tiny_hf(&hf_dir, false);

    // Explicit target on valid GGUF -> exit 0, 1-line JSON, empty stderr, fixed key order.
    let (code, out, err) = run_check(&[gguf_p.to_str().unwrap(), "--device", "sm_120", "--json"]);
    assert_eq!(code, 0, "stderr={err}");
    assert!(err.is_empty());
    assert!(out.ends_with('\n') && out.lines().count() == 1);
    let doc = json::parse(out.trim()).unwrap();
    let keys: Vec<&str> = doc.as_object().unwrap().iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        vec!["schema_version", "status", "path", "format", "arch", "device", "ctx_tokens", "kv_quant", "memory", "diagnostics"]
    );
    assert_eq!(doc.get("schema_version").and_then(Json::as_u64), Some(1));
    assert_eq!(doc.get("status").and_then(Json::as_str), Some("SUBOPTIMAL_FALLBACK"));
    assert_eq!(doc.get("format").and_then(Json::as_str), Some("gguf"));
    assert_eq!(doc.get("ctx_tokens").and_then(Json::as_u64), Some(32768));
    let mem = doc.get("memory").unwrap();
    let mem_keys: Vec<&str> = mem.as_object().unwrap().iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        mem_keys,
        vec!["weight_bytes", "kv_bytes", "scratch_bytes", "total_bytes", "usable_bytes", "fit", "mtp_weight_bytes"]
    );
    assert_eq!(mem.get("fit").and_then(Json::as_str), Some("unknown"));
    assert_eq!(mem.get("usable_bytes"), Some(&Json::Null));
    assert_eq!(mem.get("mtp_weight_bytes").and_then(Json::as_u64), Some(0));

    // Poisoned XDG/HOME/env/tune_profile.json must produce byte-identical JSON output.
    let poison = TmpPath::dir("cli-check-poison", "env");
    std::fs::create_dir_all(poison.join("rustymetal")).unwrap();
    std::fs::write(poison.join("rustymetal/config.json"), "{broken json!!!").unwrap();
    std::fs::write(poison.join("rustymetal/tune_profile.json"), "{broken json!!!").unwrap();
    let poisoned_out = Command::new(bin())
        .args(["check", gguf_p.to_str().unwrap(), "--device", "sm_120", "--json"])
        .env("XDG_CONFIG_HOME", poison.as_os_str())
        .env("HOME", poison.as_os_str())
        .env("RUSTYMETAL_MODELS_DIR", "/nonexistent/poisoned")
        .env("RUSTYMETAL_PORT", "not-a-port")
        .output()
        .unwrap();
    assert_eq!(poisoned_out.status.code(), Some(0));
    assert!(poisoned_out.stderr.is_empty());
    assert_eq!(String::from_utf8_lossy(&poisoned_out.stdout), out);

    // Invalid header with --json -> exit 1, empty stderr, BLOCKED JSON on stdout.
    let bad = dir.join("bad.gguf");
    std::fs::write(&bad, b"NOT_GGUF").unwrap();
    let (bcode, bout, berr) = run_check(&[bad.to_str().unwrap(), "--device", "metal", "--json"]);
    assert_eq!(bcode, 1);
    assert!(berr.is_empty());
    let bdoc = json::parse(bout.trim()).unwrap();
    assert_eq!(bdoc.get("status").and_then(Json::as_str), Some("BLOCKED"));
}

#[test]
fn cli_matrix_check_json_inline_mtp_headers() {
    let dir = TmpPath::dir("cli-check-mtp", "headers");
    let gguf_mtp = dir.join("mtp.gguf");
    let gguf_ctrl = dir.join("ctrl.gguf");
    write_tiny_gguf(&gguf_mtp, true);
    write_tiny_gguf(&gguf_ctrl, false);
    let sushi_dir = dir.join("sushi");
    std::fs::create_dir(&sushi_dir).unwrap();
    write_tiny_hf(&sushi_dir, true);

    // Sushi inline MTP pack: resident = 64 + 48 + 48 = 160, mtp = 48, host-only 96 excluded from wire.
    let (c1, o1, e1) = run_check(&[sushi_dir.to_str().unwrap(), "--device", "sm_120", "--json"]);
    assert_eq!(c1, 0, "err={e1}");
    assert!(e1.is_empty());
    assert!(!o1.contains("host_only"));
    let d1 = json::parse(o1.trim()).unwrap();
    let m1 = d1.get("memory").unwrap();
    assert_eq!(m1.get("weight_bytes").and_then(Json::as_u64), Some(160));
    assert_eq!(m1.get("mtp_weight_bytes").and_then(Json::as_u64), Some(48));
    assert_eq!(m1.get("fit").and_then(Json::as_str), Some("unknown"));

    // GGUF inline MTP: resident = 64 + 64 + 32 = 160, mtp = 32.
    let (c2, o2, e2) = run_check(&[gguf_mtp.to_str().unwrap(), "--device", "sm_120", "--json"]);
    assert_eq!(c2, 0, "err={e2}");
    assert!(e2.is_empty());
    let d2 = json::parse(o2.trim()).unwrap();
    let m2 = d2.get("memory").unwrap();
    assert_eq!(m2.get("weight_bytes").and_then(Json::as_u64), Some(160));
    assert_eq!(m2.get("mtp_weight_bytes").and_then(Json::as_u64), Some(32));

    // Non-MTP control: mtp_weight_bytes == 0.
    let (c3, o3, e3) = run_check(&[gguf_ctrl.to_str().unwrap(), "--device", "sm_120", "--json"]);
    assert_eq!(c3, 0, "err={e3}");
    assert!(e3.is_empty());
    let d3 = json::parse(o3.trim()).unwrap();
    assert_eq!(d3.get("memory").unwrap().get("mtp_weight_bytes").and_then(Json::as_u64), Some(0));

    // Relative `loop/<shard>.safetensors` resolves parent Sushi pack root `.` cleanly.
    let rel_sushi = dir.join("rel-sushi");
    std::fs::create_dir_all(rel_sushi.join("loop")).unwrap();
    std::fs::write(
        rel_sushi.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64}"#,
    )
    .unwrap();
    let rs0 = encode_raw_safetensors(&[("model.embed_tokens.weight", "BF16", &[8, 4], &[0u8; 64])], &[]).unwrap();
    let rsl = encode_raw_safetensors(&[("model.layers.0.attn.weight", "BF16", &[6, 4], &[0u8; 48])], &[]).unwrap();
    std::fs::write(rel_sushi.join("layer-0.safetensors"), &rs0).unwrap();
    std::fs::write(rel_sushi.join("loop/l0.safetensors"), &rsl).unwrap();
    std::fs::write(
        rel_sushi.join(".sushi-pull.json"),
        format!(
            r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{}}},{{"path":"loop/l0.safetensors","size":{}}}]}}"#,
            rs0.len(),
            rsl.len()
        ),
    )
    .unwrap();
    let rel_out = Command::new(bin())
        .current_dir(&rel_sushi)
        .args(["check", "loop/l0.safetensors", "--device", "sm_120", "--json"])
        .output()
        .unwrap();
    assert_eq!(rel_out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&rel_out.stderr));
    let rd = json::parse(String::from_utf8_lossy(&rel_out.stdout).trim()).unwrap();
    assert_eq!(rd.get("memory").unwrap().get("weight_bytes").and_then(Json::as_u64), Some(112));
}

#[test]
fn cli_matrix_check_hook_preserves_refusal() {
    let dir = TmpPath::dir("cli-check-hook", "refusal");
    let bad = dir.join("broken.gguf");
    std::fs::write(&bad, b"NOT_A_GGUF_HEADER").unwrap();

    // 1. `generate` CPU-only early typed refusal preserves original error + exit 1 AND emits 1 check[...] line.
    let (gcode, _, gerr) = run_exit(&["generate", "--cpu", bad.to_str().unwrap(), "hi"]);
    assert_eq!(gcode, 1, "expected exit 1 on broken gguf: {gerr}");
    let g_hook_lines: Vec<&str> = gerr.lines().filter(|l| l.starts_with("check[")).collect();
    assert_eq!(g_hook_lines.len(), 1, "expected exactly 1 hook line in generate stderr: {gerr}");
    assert!(g_hook_lines[0].contains("E_MODEL_HEADER"));

    // 2. `serve` direct CPU-only early typed refusal preserves original error + exit 1 AND emits 1 check[...] line.
    let (scode, _, serr) = run_exit(&["serve", "--cpu", "--port", "0", bad.to_str().unwrap()]);
    assert_eq!(scode, 1, "expected exit 1 on broken gguf serve: {serr}");
    let s_hook_lines: Vec<&str> = serr.lines().filter(|l| l.starts_with("check[")).collect();
    assert_eq!(s_hook_lines.len(), 1, "expected exactly 1 hook line in serve stderr: {serr}");
    assert!(s_hook_lines[0].contains("E_MODEL_HEADER"));

    // 3. Flag validation refusal must NOT emit a check[...] line.
    let (fcode, _, ferr) = run_exit(&["serve", "--unknown-bogus-flag-xyz"]);
    assert_eq!(fcode, 2);
    assert!(ferr.lines().all(|l| !l.starts_with("check[")), "flag error must not trigger hook: {ferr}");

    // 4. Direct `serve --cpu` late safetensors load refusal (valid config + valid tokenizer, truncated weights):
    //    MUST preserve original safetensors format error + exit 1 AND emit 1 `check[BLOCKED]: E_MODEL_HEADER:` line.
    let bad_st_dir = dir.join("bad-safetensors");
    std::fs::create_dir(&bad_st_dir).unwrap();
    crate::tiny_model::write_tiny_model(&bad_st_dir);
    std::fs::write(bad_st_dir.join("model.safetensors"), b"BAD").unwrap();
    let (st_code, _, st_err) = run_exit(&["serve", "--cpu", "--port", "0", bad_st_dir.to_str().unwrap()]);
    assert_eq!(st_code, 1, "expected exit 1 on truncated safetensors serve: {st_err}");
    let st_hooks: Vec<&str> = st_err.lines().filter(|l| l.starts_with("check[")).collect();
    assert_eq!(st_hooks.len(), 1, "expected 1 hook line on direct serve safetensors refusal: {st_err}");
    assert!(st_hooks[0].contains("E_MODEL_HEADER"), "got {st_hooks:?}");
    assert!(
        st_err.lines().any(|l| !l.starts_with("check[") && l.contains("safetensors")),
        "original safetensors error must be preserved: {st_err}"
    );

    // 5. Direct `serve --cpu` missing tokenizer on a VALID checkpoint: preserves original error,
    //    and emits ZERO bogus `"explicit target \"metal\""` GPU advisories.
    let no_tok_dir = dir.join("valid-no-tok");
    std::fs::create_dir(&no_tok_dir).unwrap();
    crate::tiny_model::write_tiny_model(&no_tok_dir);
    std::fs::remove_file(no_tok_dir.join("tokenizer.json")).unwrap();
    let (nt_code, _, nt_err) = run_exit(&["serve", "--cpu", "--port", "0", no_tok_dir.to_str().unwrap()]);
    assert_eq!(nt_code, 1, "expected exit 1 on missing tokenizer: {nt_err}");
    assert!(nt_err.contains("tokenizer.json"), "original tokenizer error must be preserved: {nt_err}");
    assert!(!nt_err.contains("explicit target"), "CPU hook must never fabricate Metal advisory: {nt_err}");

    // 6. Routed in-process CPU admission failures preserve exact `(status, code, body)` HTTP tuples.
    let mut entry = rustymetal::serve::ModelEntryConfig::from_serve(
        "broken",
        Some(bad.clone()),
        rustymetal::serve::ServeConfig::default(),
    );
    entry.device = rustymetal::Device::Cpu;
    let router = rustymetal::serve::Router::new(
        rustymetal::serve::RouterConfig::default(),
        vec![entry],
    );
    let (status, code, body) = router.load_model("broken").unwrap_err();
    assert_eq!(status, 400, "unexpected status: ({status}, {code}, {body})");
    assert_eq!(code, "invalid_request_error");
    assert!(body.contains("not a GGUF file (bad magic)"), "unexpected body: {body}");

    let tiny_gguf = dir.join("tiny-valid.gguf");
    write_tiny_gguf(&tiny_gguf, false);
    let mut tight_entry = rustymetal::serve::ModelEntryConfig::from_serve(
        "tight",
        Some(tiny_gguf),
        rustymetal::serve::ServeConfig::default(),
    );
    tight_entry.device = rustymetal::Device::Cpu;
    let tight_router = rustymetal::serve::Router::new(
        rustymetal::serve::RouterConfig { memory_budget_bytes: Some(1), ..Default::default() },
        vec![tight_entry],
    );
    let (st507, code507, body507) = tight_router.load_model("tight").unwrap_err();
    assert_eq!(st507, 507);
    assert_eq!(code507, "insufficient_memory");
    assert!(body507.contains("exceeding router memory budget"), "unexpected 507 body: {body507}");

    // 7. Real MLA TQ4 bypass emits exactly 1 escaped `check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS:` line
    //    (and zero bypass hook lines on ordinary `--kv-quant auto`).
    let mla_gguf = dir.join("mla-bypass.gguf");
    let mut tokens: Vec<String> = (0..16).map(|i| format!("t{i}")).collect();
    tokens[0] = "a".into();
    let mla_meta: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("deepseek2".into())),
        ("deepseek2.block_count".into(), Value::U32(1)),
        ("deepseek2.embedding_length".into(), Value::U32(64)),
        ("deepseek2.feed_forward_length".into(), Value::U32(64)),
        ("deepseek2.expert_count".into(), Value::U32(2)),
        ("deepseek2.expert_used_count".into(), Value::U32(1)),
        ("deepseek2.attention.head_count".into(), Value::U32(1)),
        ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
        ("deepseek2.attention.key_length".into(), Value::U32(64)),
        ("deepseek2.attention.value_length".into(), Value::U32(32)),
        ("deepseek2.attention.kv_lora_rank".into(), Value::U32(16)),
        ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("deepseek2.rope.dimension_count".into(), Value::U32(32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama-bpe".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(rustymetal::gguf::ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(rustymetal::gguf::ArrayValue::String(vec![]))),
    ];
    let mla_specs = [
        ("token_embd.weight", &[64usize, 16][..]),
        ("output_norm.weight", &[64]),
        ("blk.0.attn_norm.weight", &[64]),
        ("blk.0.attn_q.weight", &[64, 64]),
        ("blk.0.attn_kv_a_mqa.weight", &[64, 48]),
        ("blk.0.attn_kv_a_norm.weight", &[16]),
        ("blk.0.attn_kv_b.weight", &[16, 64]),
        ("blk.0.attn_output.weight", &[32, 64]),
        ("blk.0.ffn_norm.weight", &[64]),
        ("blk.0.ffn_gate.weight", &[64, 64]),
        ("blk.0.ffn_up.weight", &[64, 64]),
        ("blk.0.ffn_down.weight", &[64, 64]),
    ];
    let mut mla_buf = Vec::new();
    let specs: Vec<TensorSpec> = mla_specs
        .iter()
        .map(|&(name, dims)| TensorSpec { name: name.into(), ty: GgmlType::F32, dims: dims.to_vec() })
        .collect();
    let mut mw = GgufWriter::new(&mut mla_buf, &mla_meta, specs).unwrap();
    for &(_, dims) in &mla_specs {
        let bytes = dims.iter().product::<usize>() * 4;
        mw.write_tensor(&vec![0u8; bytes]).unwrap();
    }
    mw.finish().unwrap();
    std::fs::write(&mla_gguf, mla_buf).unwrap();

    // Pure CPU-only end-to-end MLA bypass via `generate --cpu` (`resolve_kv_at_load` -> `hook::emit_on_downgrade`).
    let (mc, _, merr) = run_exit(&[
        "generate", "--cpu", "--raw", "--no-tune-profile", "--kv-quant", "tq4",
        mla_gguf.to_str().unwrap(), "a", "1",
    ]);
    assert_eq!(mc, 0, "mla generate --cpu --kv-quant tq4 should succeed via MLA bypass: {merr}");
    let bypass_lines: Vec<&str> = merr
        .lines()
        .filter(|l| l.starts_with("check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS:"))
        .collect();
    assert_eq!(bypass_lines.len(), 1, "expected exactly 1 MLA bypass hook line: {merr}");
    assert!(bypass_lines[0].contains("bypassed on compressed MLA latent cache"));

    let (ac, _, aerr) = run_exit(&[
        "generate", "--cpu", "--raw", "--no-tune-profile", "--kv-quant", "auto",
        mla_gguf.to_str().unwrap(), "a", "1",
    ]);
    assert_eq!(ac, 0, "mla generate --cpu --kv-quant auto should succeed: {aerr}");
    assert!(
        aerr.lines().all(|l| !l.starts_with("check[")),
        "ordinary auto KV selection must not emit any check[...] downgrade line: {aerr}"
    );

    // 8. Public `kvcache::resolve_kv_config_with_notice_to` and `offload::cli::resolve_mla_bypass_with_hook_to`
    //    emit identical single-line output and stay silent on `auto`.
    let mla_model = rustymetal::gguf::Gguf::open(&mla_gguf, rustymetal::Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();
    let tq4_cfg = rustymetal::kvcache::KvCacheConfig {
        quant: Some(rustymetal::kvcache::KvQuant::Tq4),
        ..Default::default()
    };
    let mut pub_kv_buf = Vec::new();
    let mut pub_off_buf = Vec::new();
    let r1 = rustymetal::kvcache::resolve_kv_config_with_notice_to(&mla_model, tq4_cfg, &mut pub_kv_buf);
    let r2 = rustymetal::offload::cli::resolve_mla_bypass_with_hook_to(&mla_model, tq4_cfg, &mut pub_off_buf);
    assert_eq!(r1.quant, None);
    assert_eq!(r2.quant, None);
    assert_eq!(pub_kv_buf, pub_off_buf);
    let pub_line = String::from_utf8(pub_kv_buf).unwrap();
    assert_eq!(pub_line.lines().count(), 1);
    assert!(pub_line.starts_with("check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS:"));
    assert!(pub_line.contains("bypassed on compressed MLA latent cache"));

    let auto_cfg = rustymetal::kvcache::KvCacheConfig {
        quant: Some(rustymetal::kvcache::KvQuant::Auto),
        ..Default::default()
    };
    let mut auto_buf = Vec::new();
    let _ = rustymetal::kvcache::resolve_kv_config_with_notice_to(&mla_model, auto_cfg, &mut auto_buf);
    assert!(auto_buf.is_empty());
}
