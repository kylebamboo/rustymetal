#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! CLI parse (exit 2), pre-load/runtime (exit 1), and degraded `--prefetch` warning / `RX_STATS`
//! plan-line tests for SSD offload and external `--ple`/`--shard`/`--engram` flags
//! (`reports/rmx-surface.md` §3, `approved-spec.md` §3 Slice 1).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_quantize::encode as q_encode;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use std::fs::File;
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

const MISSING: &str = "/nonexistent/rustymetal-offload-cli/model.gguf";

fn run_code(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_with_env(args: &[&str], kvs: &[(&str, &str)]) -> (Option<i32>, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.args(args);
    for &(k, v) in kvs {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_minimal_gguf_without_packed_experts(path: &Path, declares_moe: bool) {
    let (v, d, h, hd, ff) = (16usize, 32usize, 2usize, 16usize, 64usize);
    let u = |x: usize| Value::U32(x as u32);
    let arch = if declares_moe { "qwen3moe" } else { "qwen3" };
    let key = |field: &str| format!("{arch}.{field}");
    let mut toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
    toks[0] = "\u{2581}".into();
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), u(1)),
        (key("context_length"), u(128)),
        (key("embedding_length"), u(d)),
        (key("feed_forward_length"), u(ff)),
        (key("attention.head_count"), u(h)),
        (key("attention.head_count_kv"), u(h)),
        (key("attention.key_length"), u(hd)),
        (key("attention.value_length"), u(hd)),
        (key("rope.freq_base"), Value::F32(10000.0)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.0; v]))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
    ];
    if declares_moe {
        md.extend([(key("expert_count"), u(4)), (key("expert_used_count"), u(2))]);
    }
    let f32_bytes = |n: usize, val: f32| -> Vec<u8> { (0..n).flat_map(|_| val.to_le_bytes()).collect() };
    let tensors: Vec<(&str, Vec<usize>, Vec<u8>)> = vec![
        ("token_embd.weight", vec![d, v], f32_bytes(v * d, 0.05)),
        ("output_norm.weight", vec![d], f32_bytes(d, 1.0)),
        ("output.weight", vec![d, v], f32_bytes(v * d, 0.05)),
        ("blk.0.attn_norm.weight", vec![d], f32_bytes(d, 1.0)),
        ("blk.0.attn_q.weight", vec![d, h * hd], f32_bytes(h * hd * d, 0.05)),
        ("blk.0.attn_k.weight", vec![d, h * hd], f32_bytes(h * hd * d, 0.05)),
        ("blk.0.attn_v.weight", vec![d, h * hd], f32_bytes(h * hd * d, 0.05)),
        ("blk.0.attn_output.weight", vec![h * hd, d], f32_bytes(h * hd * d, 0.05)),
        ("blk.0.attn_q_norm.weight", vec![hd], f32_bytes(hd, 1.0)),
        ("blk.0.attn_k_norm.weight", vec![hd], f32_bytes(hd, 1.0)),
        ("blk.0.ffn_norm.weight", vec![d], f32_bytes(d, 1.0)),
        ("blk.0.ffn_gate.weight", vec![d, ff], f32_bytes(ff * d, 0.05)),
        ("blk.0.ffn_up.weight", vec![d, ff], f32_bytes(ff * d, 0.05)),
        ("blk.0.ffn_down.weight", vec![ff, d], f32_bytes(ff * d, 0.05)),
    ];
    let specs = tensors
        .iter()
        .map(|(n, dims, _)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: dims.clone() })
        .collect();
    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for (_, _, data) in &tensors {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

/// Write a tiny 1-layer Qwen4 GGUF + standalone PLE shard (`ple_rows` x 32 `Q8_0` rows).
fn write_minimal_qwen4_and_ple(dir: &Path, ple_rows: usize) -> (std::path::PathBuf, std::path::PathBuf) {
    let (d, v) = (64usize, 64usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (ple_hd, ple_k) = (32usize, 4usize);
    let half = (ple_rows / 2) as u64;

    let f32_v = |n: usize, val: f32| vec![val; n];
    let gt = |name: &str, vals: &[f32], shape: &[usize], ty: GgmlType| -> (TensorSpec, Vec<u8>) {
        let data = match ty {
            GgmlType::F32 => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => vals.iter().flat_map(|&x| reference::fp::f32_to_f16(x).to_le_bytes()).collect(),
            GgmlType::BF16 => vals.iter().flat_map(|&x| reference::fp::f32_to_bf16(x).to_le_bytes()).collect(),
            t => q_encode(t, vals, *shape.last().unwrap(), 1, None).unwrap(),
        };
        (TensorSpec { name: name.into(), ty, dims: shape.iter().rev().copied().collect() }, data)
    };

    let items = vec![
        gt("token_embd.weight", &f32_v(v * d, 0.05), &[v, d], GgmlType::Q8_0),
        gt("output.weight", &f32_v(v * d, 0.05), &[v, d], GgmlType::Q8_0),
        gt("output_hc_norm.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("output_hc_down.weight", &f32_v(lr * hc_dim, 0.05), &[lr, hc_dim], GgmlType::Q6_K),
        gt("output_hc_up.weight", &f32_v(hc_dim * lr, 0.05), &[hc_dim, lr], GgmlType::Q8_0),
        gt("blk.0.hc_attn_norm.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("blk.0.hc_attn_down_inject.weight", &f32_v((lr + hc) * hc_dim, 0.05), &[lr + hc, hc_dim], GgmlType::Q6_K),
        gt("blk.0.hc_attn_up.weight", &f32_v(hc_dim * lr, 0.05), &[hc_dim, lr], GgmlType::Q8_0),
        gt("blk.0.hc_ffn_norm.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("blk.0.hc_ffn_down_inject.weight", &f32_v((lr + hc) * hc_dim, 0.05), &[lr + hc, hc_dim], GgmlType::Q6_K),
        gt("blk.0.hc_ffn_up.weight", &f32_v(hc_dim * lr, 0.05), &[hc_dim, lr], GgmlType::Q8_0),
        gt("blk.0.attn_qkv_gate.weight", &f32_v((conv_dim + hv * dv) * d, 0.05), &[conv_dim + hv * dv, d], GgmlType::Q8_0),
        gt("blk.0.ssm_beta_alpha.weight", &f32_v(2 * hv * d, 0.05), &[2 * hv, d], GgmlType::Q8_0),
        gt("blk.0.ssm_conv1d.weight", &f32_v(conv_dim * kc, 0.05), &[conv_dim, kc], GgmlType::F32),
        gt("blk.0.ssm_dt.bias", &f32_v(hv, 0.0), &[hv], GgmlType::F32),
        gt("blk.0.ssm_a", &f32_v(hv, -0.5), &[hv], GgmlType::F32),
        gt("blk.0.ssm_norm.weight", &f32_v(dv, 1.0), &[dv], GgmlType::F32),
        gt("blk.0.ssm_out.weight", &f32_v(d * hv * dv, 0.05), &[d, hv * dv], GgmlType::Q8_0),
        gt("blk.0.ple_key.weight", &f32_v(hc_dim * d, 0.05), &[hc_dim, d], GgmlType::BF16),
        gt("blk.0.ple_value.weight", &f32_v(d * d, 0.05), &[d, d], GgmlType::BF16),
        gt("blk.0.ple_norm_key.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("blk.0.ple_norm_query.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("blk.0.ple_norm_conv.weight", &f32_v(hc_dim, 1.0), &[hc_dim], GgmlType::F32),
        gt("blk.0.ple_conv1d.weight", &f32_v(hc_dim * ple_k, 0.05), &[hc_dim, ple_k], GgmlType::F16),
        gt("blk.0.ffn_gate_inp.weight", &f32_v(ne * d, 0.05), &[ne, d], GgmlType::F32),
        gt("blk.0.ffn_gate_exps.weight", &f32_v(ne * exp_ff * d, 0.05), &[ne, exp_ff, d], GgmlType::Q8_0),
        gt("blk.0.ffn_up_exps.weight", &f32_v(ne * exp_ff * d, 0.05), &[ne, exp_ff, d], GgmlType::Q8_0),
        gt("blk.0.ffn_down_exps.weight", &f32_v(ne * d * exp_ff, 0.05), &[ne, d, exp_ff], GgmlType::Q8_0),
        gt("blk.0.ffn_gate_inp_shexp.weight", &f32_v(d, 0.05), &[d], GgmlType::F32),
        gt("blk.0.ffn_gate_shexp.weight", &f32_v(exp_ff * d, 0.05), &[exp_ff, d], GgmlType::Q8_0),
        gt("blk.0.ffn_up_shexp.weight", &f32_v(exp_ff * d, 0.05), &[exp_ff, d], GgmlType::Q8_0),
        gt("blk.0.ffn_down_shexp.weight", &f32_v(d * exp_ff, 0.05), &[d, exp_ff], GgmlType::Q8_0),
    ];
    let u = |x: usize| Value::U32(x as u32);
    let mut toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
    toks[0] = "\u{2581}".into();
    let md = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("qwen4exp.block_count".into(), u(1)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(4)),
        ("qwen4exp.attention.head_count_kv".into(), u(2)),
        ("qwen4exp.attention.key_length".into(), u(32)),
        ("qwen4exp.attention.value_length".into(), u(32)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(16)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true]))),
        ("qwen4exp.ssm.conv_kernel".into(), u(kc)),
        ("qwen4exp.ssm.state_size".into(), u(dk)),
        ("qwen4exp.ssm.group_count".into(), u(hk)),
        ("qwen4exp.ssm.time_step_rank".into(), u(hv)),
        ("qwen4exp.ssm.inner_size".into(), u(hv * dv)),
        ("qwen4exp.expert_count".into(), u(ne)),
        ("qwen4exp.expert_used_count".into(), u(top_e)),
        ("qwen4exp.expert_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
        ("qwen4exp.hyper_connection.count".into(), u(hc)),
        ("qwen4exp.hyper_connection.low_rank".into(), u(lr)),
        ("qwen4exp.attention.indexer.head_count".into(), u(2)),
        ("qwen4exp.attention.indexer.key_length".into(), u(32)),
        ("qwen4exp.attention.indexer.top_k".into(), u(4)),
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0]))),
        ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![0]))),
        ("qwen4exp.ple.ngram_size".into(), u(3)),
        ("qwen4exp.ple.heads_per_ngram".into(), u(1)),
        ("qwen4exp.ple.conv_kernel".into(), u(ple_k)),
        ("qwen4exp.ple.eos_token_id".into(), u(3)),
        ("qwen4exp.embedding_length_per_layer_input".into(), u(ple_hd)),
        ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, half]))),
        ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![half, half]))),
        ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.0; v]))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
    ];
    let model_p = dir.join("q4_backbone.gguf");
    let specs = items.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(File::create(&model_p).unwrap(), &md, specs).unwrap();
    for (_, d_bytes) in &items {
        w.write_tensor(d_bytes).unwrap();
    }
    w.finish().unwrap();

    let ple_p = dir.join("q4_ple_shard.gguf");
    let mut ple_raw = vec![0u8; ple_rows * 34]; // 1 Q8_0 block (34B) per 32-col row
    for r in 0..ple_rows {
        ple_raw[r * 34..r * 34 + 2].copy_from_slice(&0x3000u16.to_le_bytes()); // f16 0.125
    }
    let ple_specs = vec![TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        ty: GgmlType::Q8_0,
        dims: vec![ple_hd, ple_rows],
    }];
    let mut wp = GgufWriter::new(
        File::create(&ple_p).unwrap(),
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        ple_specs,
    )
    .unwrap();
    wp.write_tensor(&ple_raw).unwrap();
    wp.finish().unwrap();
    (model_p, ple_p)
}

#[test]
fn offload_refuses_no_mmap_cpu_and_models_config() {
    // 1. Parse-time value validation (exit 2, verbatim `bad()` strings) across CLIs.
    for (args, needle) in [
        (
            &["generate", "--offload", "bogus", MISSING, "hi"][..],
            "--offload: expected auto, none, engram, moe or layer, got \"bogus\"",
        ),
        (
            &["generate", "--mem-budget-mib=0", MISSING, "hi"][..],
            "--mem-budget-mib: expected a positive integer, got \"0\"",
        ),
        (
            &["generate", "--moe-cache-mib", "70000", MISSING, "hi"][..],
            "--moe-cache-mib: expected an integer in 0..=65536, got \"70000\"",
        ),
        (
            &["generate", "--ple=", MISSING, "hi"][..],
            "--ple: expected a path, got \"\"",
        ),
        (
            &["generate", "--shard=", MISSING, "hi"][..],
            "--shard: expected a path, got \"\"",
        ),
        (
            &["generate", "--engram=", MISSING, "hi"][..],
            "--engram: expected a path, got \"\"",
        ),
        (
            &["generate", "--pin-moe-layers=bad", MISSING, "hi"][..],
            "--pin-moe-layers: expected",
        ),
        (
            &["eval-ppl", "-m", MISSING, "-f", MISSING, "--offload=bogus"][..],
            "--offload: expected auto, none, engram, moe or layer, got \"bogus\"",
        ),
        (
            &["serve", "--offload=bogus", MISSING][..],
            "--offload: expected auto, none, engram, moe or layer, got \"bogus\"",
        ),
        (
            &["bench-decode", "--model", MISSING, "--offload=bogus"][..],
            "--offload: expected auto, none, engram, moe or layer, got \"bogus\"",
        ),
        (
            &["hf-to-gguf", "--input", "/tmp/i", "--output", "/tmp/o.gguf", "--no-ple", "--ple-only"][..],
            "--no-ple cannot be combined with --ple-only",
        ),
        (
            &["quantize", "--type", "q8_0", "--input", "/tmp/i", "--output", "/tmp/o.gguf", "--no-ple", "--ple-only"][..],
            "--no-ple cannot be combined with --ple-only",
        ),
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?} expected exit 2, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?} expected {needle:?} in {err:?}");
    }

    // 2. Parse-time `--no-mmap` and `--cpu` streaming refusals (exit 2) across generate, eval-ppl, serve, bench-decode.
    for mode in ["engram", "moe", "layer"] {
        let no_mmap_msg = format!("--no-mmap cannot be combined with --offload {mode}");
        let cpu_msg = format!("--cpu cannot be combined with --offload {mode}");
        for args in [
            vec!["generate", "--no-mmap", "--offload", mode, MISSING, "hi"],
            vec!["eval-ppl", "-m", MISSING, "-f", MISSING, "--no-mmap", "--offload", mode],
            vec!["serve", "--no-mmap", "--offload", mode, MISSING],
            vec!["bench-decode", "--model", MISSING, "--no-mmap", "--offload", mode],
        ] {
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {err}");
            assert!(err.contains(&no_mmap_msg), "{args:?}: {err}");
        }
        for args in [
            vec!["generate", "--cpu", "--offload", mode, MISSING, "hi"],
            vec!["eval-ppl", "-m", MISSING, "-f", MISSING, "--cpu", "--offload", mode],
            vec!["serve", "--cpu", "--offload", mode, MISSING],
            vec!["bench-decode", "--model", MISSING, "--cpu", "--offload", mode],
        ] {
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {err}");
            assert!(err.contains(&cpu_msg), "{args:?}: {err}");
        }
    }
    // `--cpu --offload auto` is NOT refused at parse time (resolves to Rung 0 AllResident).
    let (_, _, auto_cpu_err) = run_code(&["generate", "--cpu", "--offload", "auto", MISSING, "hi"]);
    assert!(!auto_cpu_err.contains("--cpu cannot be combined"), "unexpected: {auto_cpu_err}");

    // 3. `serve` budget collision (exit 2), `--models-config` refusal, and `-m ALIAS=PATH` refusal.
    let (code, _, err) = run_code(&[
        "serve",
        "--mem-budget-mib",
        "2048",
        "--memory-budget",
        "4G",
        MISSING,
    ]);
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("--mem-budget-mib cannot be combined with --memory-budget; --memory-budget is the multi-model router budget (bytes)"),
        "got: {err}"
    );

    let (_, _, mc_err) = run_code(&["serve", "--models-config", MISSING, "--offload", "engram"]);
    assert!(mc_err.contains("--offload (no --models-config equivalent)"), "got: {mc_err}");
    let (_, _, mc_pin) = run_code(&["serve", "--models-config", MISSING, "--pin-moe-layers", "0"]);
    assert!(mc_pin.contains("--pin-moe-layers (no --models-config equivalent)"), "got: {mc_pin}");

    let (_, _, mm_err) = run_code(&["serve", "-m", "a=/nonexistent/a.gguf", "--offload", "engram"]);
    assert!(
        mm_err.contains("--offload is not supported with -m ALIAS=PATH or several -m models (offload needs a single model)"),
        "got: {mm_err}"
    );
    let (_, _, mm_pin) = run_code(&["serve", "-m", "a=/nonexistent/a.gguf", "--pin-moe-layers", "0"]);
    assert!(mm_pin.contains("--pin-moe-layers is not supported with -m ALIAS=PATH"), "got: {mm_pin}");

    // 4. Runtime exit-1 refusals on minimal synthetic GGUF models.
    let dir = TmpPath::dir("rustymetal-offload-cli", "runtime");
    let dense_p = dir.join("dense.gguf");
    write_minimal_gguf_without_packed_experts(&dense_p, false);
    let ds = dense_p.to_str().unwrap();
    let moe_p = dir.join("moe-without-packed-experts.gguf");
    write_minimal_gguf_without_packed_experts(&moe_p, true);
    let moe = moe_p.to_str().unwrap();

    for (args, needle) in [
        (
            &["generate", "--raw", "--offload", "engram", ds, "t1", "1"][..],
            "offload: --offload engram requires a PLE or Engram table; this model has none",
        ),
        (
            &["generate", "--raw", "--offload", "moe", ds, "t1", "1"][..],
            r#"InvalidArgument("offload: --offload moe requires a MoE model; this model has no MoE layers")"#,
        ),
        (
            &["generate", "--raw", "--offload", "moe", moe, "t1", "1"][..],
            r#"Unsupported("offload: --offload moe requires packed 3-D MoE expert tensors (ffn_*_exps.weight); this model has none")"#,
        ),
        (
            &["generate", "--raw", "--moe-cache-mib", "64", ds, "t1", "1"][..],
            "offload: --moe-cache-mib requires MoE layers",
        ),
        (
            &["generate", "--raw", "--ple", "/nonexistent/missing_ple.gguf", ds, "t1", "1"][..],
            "--ple: /nonexistent/missing_ple.gguf:",
        ),
        (
            &["generate", "--raw", "--engram", "/nonexistent/missing_eng.gguf", ds, "t1", "1"][..],
            "--engram: /nonexistent/missing_eng.gguf:",
        ),
        (
            &["generate", "--raw", "--ple", ds, ds, "t1", "1"][..],
            "offload: --ple shard has no per_layer_token_embd.weight",
        ),
        (
            &["generate", "--raw", "--engram", ds, ds, "t1", "1"][..],
            "offload: --engram shard has no engram.token_embd.weight",
        ),
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(1), "{args:?} expected exit 1, got {code:?}: {err}");
        assert!(err.contains(needle), "{args:?} expected {needle:?} in {err:?}");
    }

    // `--no-mmap --offload auto` with `--mem-budget-mib 1` on a PLE model (> 1 MiB) refuses at runtime (exit 1)!
    // 40,000 rows * 34 B = 1.36 MiB > 1 MiB budget -> plans StreamEngramOnly -> refused under --no-mmap!
    let (q4_p, ple_p) = write_minimal_qwen4_and_ple(&dir, 40_000);
    // Passing a valid `--ple` shard to a non-PLE dense model is refused fail-closed (never silently dropped).
    let (code_uncons, _, err_uncons) = run_code(&[
        "generate",
        "--raw",
        "--ple",
        ple_p.to_str().unwrap(),
        ds,
        "t1",
        "1",
    ]);
    assert_eq!(code_uncons, Some(1), "{err_uncons}");
    assert!(
        err_uncons.contains("offload: --ple requires a PLE model; this model has no PLE layers"),
        "got: {err_uncons}"
    );
    let (code, _, err) = run_code(&[
        "generate",
        "--raw",
        "--no-mmap",
        "--offload",
        "auto",
        "--mem-budget-mib",
        "1",
        "--ple",
        ple_p.to_str().unwrap(),
        q4_p.to_str().unwrap(),
        "t1",
        "1",
    ]);
    assert_eq!(code, Some(1), "expected exit 1, got {code:?}: {err}");
    assert!(
        err.contains("offload: --no-mmap forbids reading the shard during inference, but --offload auto planned StreamEngramOnly; pass --offload none"),
        "got: {err}"
    );

    // `quantize --type f16 --ple-only --imatrix ...` on a `.gguf` input must refuse `--imatrix`.
    let im_p = dir.join("tiny.dat");
    let mut im_bytes = Vec::new();
    im_bytes.extend_from_slice(&1i32.to_le_bytes()); // 1 entry
    im_bytes.extend_from_slice(&1i32.to_le_bytes()); // name len 1
    im_bytes.push(b'w');
    im_bytes.extend_from_slice(&1i32.to_le_bytes()); // ncall = 1
    im_bytes.extend_from_slice(&1i32.to_le_bytes()); // 1 f32 value
    im_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    std::fs::write(&im_p, &im_bytes).unwrap();
    let (im_code, _, im_err) = run_code(&[
        "quantize",
        "--type",
        "f16",
        "--ple-only",
        "--imatrix",
        im_p.to_str().unwrap(),
        "--input",
        ple_p.to_str().unwrap(),
        "--output",
        dir.join("never.gguf").to_str().unwrap(),
    ]);
    assert_eq!(im_code, Some(1), "{im_err}");
    assert!(im_err.contains("--imatrix needs a quantised --type"), "got: {im_err}");
}

#[test]
fn offload_prefetch_warns_on_streamed_table() {
    let dir = TmpPath::dir("rustymetal-offload-cli", "prefetch-warn");
    let (q4_p, ple_p) = write_minimal_qwen4_and_ple(&dir, 64);

    // Exercises the post-land `bench-decode --model ... --ple ... --offload engram --mem-trace --steps ...`
    // command together with `--prefetch` and `RX_STATS=1`.
    let (code, out, err) = run_with_env(
        &[
            "bench-decode",
            "--model",
            q4_p.to_str().unwrap(),
            "--ple",
            ple_p.to_str().unwrap(),
            "--offload",
            "engram",
            "--prefetch",
            "--mem-trace",
            "--context",
            "4",
            "--steps",
            "2",
        ],
        &[("RX_STATS", "1")],
    );
    assert_eq!(code, Some(0), "bench-decode failed: stdout={out}\nstderr={err}");
    assert!(
        err.contains("offload: --prefetch applies to resident mapped weights only (streamed tables use the bounded hot-row cache)"),
        "missing degraded --prefetch note in stderr: {err}"
    );
    assert!(
        err.contains("offload: plan StreamEngramOnly budget_mib ")
            && err.contains("resident_moe_layers 1/1 moe_cache_mib 0 engram_cache_mib 128"),
        "missing RX_STATS plan line in stderr: {err}"
    );
    assert!(out.contains("mem-trace:") && out.contains("logits hash "), "unexpected stdout: {out}");
    assert!(
        !err.contains("preflight: peak-mem trace:"),
        "summary_line() must not be duplicated on stderr: {err}"
    );
}

#[test]
fn offload_moe_and_layer_cli_end_to_end_and_pin_refusals() {
    let dir = TmpPath::dir("rustymetal-offload-cli", "moe-e2e");
    let (q4_p, ple_p) = write_minimal_qwen4_and_ple(&dir, 64);
    let m = q4_p.to_str().unwrap();
    let p = ple_p.to_str().unwrap();

    // Unknown pinned layer ID fails closed with exit 1 & verbatim string.
    let (code, _, err) = run_code(&[
        "generate", "--raw", "--offload", "moe", "--pin-moe-layers", "99", "--ple", p, m, "t1", "1",
    ]);
    assert_eq!(code, Some(1), "expected exit 1, got {code:?}: {err}");
    assert!(
        err.contains("offload: unknown pinned MoE layer 99 (valid: [0])"),
        "got: {err}"
    );

    // Pinning all MoE layers under explicit `--offload moe` fails closed.
    let (code, _, err) = run_code(&[
        "generate", "--raw", "--offload", "moe", "--pin-moe-layers", "0", "--ple", p, m, "t1", "1",
    ]);
    assert_eq!(code, Some(1), "expected exit 1, got {code:?}: {err}");
    assert!(err.contains("offload: --offload moe requires at least one unpinned MoE layer"), "got: {err}");

    // `generate --offload moe --prefetch` with `RX_STATS=1`: exits 0, warns once, emits plan line!
    let (code, out, err) = run_with_env(
        &["generate", "--raw", "--exact", "--offload", "moe", "--prefetch", "--ple", p, m, "t1", "2"],
        &[("RX_STATS", "1")],
    );
    assert_eq!(code, Some(0), "generate --offload moe failed: stdout={out}\nstderr={err}");
    assert!(err.contains("offload: plan HybridMoePool budget_mib "), "missing HybridMoePool RX_STATS line: {err}");
    assert!(err.contains("resident_moe_layers 0/1 moe_cache_mib "), "missing resident ratio: {err}");
    assert_eq!(
        err.matches("offload: --prefetch applies to resident mapped weights only").count(),
        1,
        "expected exactly one --prefetch warning: {err}"
    );

    // `generate --offload layer` with `RX_STATS=1`: exits 0, emits SequentialLayerDoubleBuffer line,
    // and matches `--offload none --exact` output verbatim!
    let (code_none, out_none, err_none) = run_code(&["generate", "--raw", "--exact", "--offload", "none", "--ple", p, m, "t1", "2"]);
    assert_eq!(code_none, Some(0), "none failed: {err_none}");
    let (code_lay, out_lay, err_lay) = run_with_env(
        &["generate", "--raw", "--exact", "--offload", "layer", "--ple", p, m, "t1", "2"],
        &[("RX_STATS", "1")],
    );
    assert_eq!(code_lay, Some(0), "layer failed: {err_lay}");
    assert!(err_lay.contains("offload: plan SequentialLayerDoubleBuffer budget_mib "), "missing Rung 3 line: {err_lay}");
    assert_eq!(out, out_none, "Rung 2 generate output must match Rung 0");
    assert_eq!(out_lay, out_none, "Rung 3 generate output must match Rung 0");

    // `eval-ppl --offload moe` end-to-end check
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "t1 t2 t3 t4 t5 t6").unwrap();
    let (code_ppl, out_ppl, err_ppl) = run_code(&[
        "eval-ppl", "-m", m, "--ple", p, "--offload", "moe", "--exact", "-f", corpus.to_str().unwrap(), "-c", "4", "--chunks", "1",
    ]);
    assert_eq!(code_ppl, Some(0), "eval-ppl --offload moe failed: out={out_ppl}\nerr={err_ppl}");

    // Live WSP edit on an unpinned offloaded MoE layer fails closed with verbatim contract string!
    let mut off = rustymetal::offload::OffloadOptions {
        mode: rustymetal::offload::OffloadMode::Moe,
        ..Default::default()
    };
    off.push_ple_shard(ple_p.clone());
    let g = rustymetal::gguf::Gguf::open_with_offload(&q4_p, rustymetal::Device::Gpu, &off).unwrap();
    let mut model = g.load_model_with_offload(rustymetal::gguf::GgufLoadOptions::default(), &off).unwrap();
    model.qwen4 = None; // test generic MoE WSP refusal on the loaded `Experts::Offloaded` block
    let mut wsp = rustymetal::wsp::WeightEditSession::new(&model).unwrap();
    wsp.set_allow_routed_experts(true);
    let err = wsp
        .apply(
            &mut model,
            &rustymetal::wsp::EditOp::ScaleExpertColumns {
                layer: 0,
                target: rustymetal::wsp::ExpertTarget::MoeDown,
                expert: 0,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    assert_eq!(
        err,
        rustymetal::Error::Unsupported(
            "offload: WSP unsupported on unpinned offloaded layer 0; pin via --pin-moe-layers 0 or use --offload none|engram".into()
        )
    );
}

#[test]
fn mem_budget_byte_size_parity_bounds_and_router_mutex() {
    use rustymetal::offload::OffloadOptions;
    use rustymetal::offload::cli::parse_offload_flag;

    // 1. Exact parser parity: `--mem-budget 48G` == `--mem-budget-mib 49152` and conservative floor `>> 20`.
    let (mut a, mut b) = (OffloadOptions::default(), OffloadOptions::default());
    assert_eq!(parse_offload_flag("--mem-budget", "48G", &mut a), Ok(true));
    assert_eq!(parse_offload_flag("--mem-budget-mib", "49152", &mut b), Ok(true));
    assert_eq!(a.mem_budget_mib, Some(49152));
    assert_eq!(a.mem_budget_mib, b.mem_budget_mib);
    assert_eq!(parse_offload_flag("--mem-budget", "512M", &mut a), Ok(true));
    assert_eq!(a.mem_budget_mib, Some(512));
    assert_eq!(parse_offload_flag("--mem-budget", "1536K", &mut a), Ok(true));
    assert_eq!(a.mem_budget_mib, Some(1));
    for bad in ["0", "0M", "512K", "1048575", "bogus", ""] {
        assert_eq!(
            parse_offload_flag("--mem-budget", bad, &mut a),
            Err("a byte size >= 1M (e.g. 512M, 48G)"),
            "bad={bad:?}"
        );
    }

    // 2. Exit-2 invalid `--mem-budget` refusal across all 5 offload CLIs.
    let bad_need = "--mem-budget: expected a byte size >= 1M (e.g. 512M, 48G)";
    for args in [
        &["generate", "--mem-budget=512K", MISSING, "hi"][..],
        &["serve", "--mem-budget", "0", MISSING][..],
        &["eval-ppl", "-m", MISSING, "-f", MISSING, "--mem-budget=512K"][..],
        &["bench-decode", "--model", MISSING, "--mem-budget", "0"][..],
        &["bench", "--mem-budget=512K", MISSING][..],
    ] {
        let (code, _, err) = run_code(args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
        assert!(err.contains(bad_need), "{args:?}: expected {bad_need:?} in {err:?}");
    }

    // 3. `serve` router `--memory-budget` collision (exit 2), `--models-config`, multi-`-m`, and `eval-ppl --logits`.
    let (code, _, err) = run_code(&["serve", "--mem-budget", "2G", "--memory-budget", "4G", MISSING]);
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.contains("--mem-budget / --mem-budget-mib cannot be combined with --memory-budget; --memory-budget is the multi-model router budget (bytes)"),
        "got: {err}"
    );
    let (code, _, mc_err) = run_code(&["serve", "--models-config", MISSING, "--mem-budget", "2G"]);
    assert_eq!(code, Some(2), "{mc_err}");
    assert!(
        mc_err.contains(r#"--mem-budget (set "mem_budget" in the file, per model or under "defaults")"#),
        "got: {mc_err}"
    );
    let (_, _, mm_err) = run_code(&["serve", "-m", "a=/nonexistent/a.gguf", "--mem-budget", "2G"]);
    assert!(
        mm_err.contains("--mem-budget is not supported with -m ALIAS=PATH or several -m models (offload needs a single model)"),
        "got: {mm_err}"
    );
    let (code_log, _, err_log) = run_code(&["eval-ppl", "--logits", MISSING, "--mem-budget", "2G"]);
    assert_eq!(code_log, Some(2), "{err_log}");
    assert!(err_log.contains("needs a model (-m): --logits takes saved logits"), "got: {err_log}");

    // 4. End-to-end runtime parity: `--mem-budget 1M` plans StreamEngramOnly identically to `--mem-budget-mib 1`.
    let dir = TmpPath::dir("rustymetal-offload-cli", "mem-budget-e2e");
    let (q4_p, ple_p) = write_minimal_qwen4_and_ple(&dir, 40_000);
    let (code_e2e, _, err_e2e) = run_code(&[
        "generate", "--raw", "--no-mmap", "--offload", "auto", "--mem-budget", "1M",
        "--ple", ple_p.to_str().unwrap(), q4_p.to_str().unwrap(), "t1", "1",
    ]);
    assert_eq!(code_e2e, Some(1), "expected exit 1, got {code_e2e:?}: {err_e2e}");
    assert!(
        err_e2e.contains("offload: --no-mmap forbids reading the shard during inference, but --offload auto planned StreamEngramOnly; pass --offload none"),
        "got: {err_e2e}"
    );
}
