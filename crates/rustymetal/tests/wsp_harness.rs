#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `rustymetal wsp` CLI pre-load refusals, end-to-end `auto-deloop` + `verify-quant` tests, and
//! direct T0 contract ports of `test_5` and `test_6` from `reference_wsp_t0_contracts.rs`.

#[path = "support/tmp_path.rs"]
mod tmp_path;

use reference::gguf::GgufFormat;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_quantize::encode as gguf_encode;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::wsp::{
    Gemma4Variant, base_nll_drift_t0, dequantize_gguf_column_3d_t0, gemma4_model_turn_prefix,
    gguf_row_strides, is_gemma4_rmsnorm_weight, read_safetensors_column_streaming,
    should_mmap_gemma4_text_tensor, summarize_column_audits_t0, verify_column_edit_snr_t0,
};
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

fn run_wsp(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .arg("wsp")
        .args(args)
        .output()
        .unwrap()
}

fn write_tiny_qwen3_with_tokenizer(dir: &Path) {
    let (v, d, h, hkv, hd, f) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let tok_json = r###"{
      "added_tokens": [{"id": 0, "content": "[PAD]", "special": true}, {"id": 1, "content": "[UNK]", "special": true}],
      "normalizer": {"type": "BertNormalizer", "lowercase": true},
      "pre_tokenizer": {"type": "BertPreTokenizer"},
      "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
        "vocab": {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "c": 4, "d": 5, "e": 6, "f": 7,
                  "g": 8, "h": 9, "i": 10, "j": 11, "k": 12, "l": 13, "m": 14, "n": 15}},
      "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true}
    }"###;
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    let mut s = 0x5753_5048_4152_4e01u64;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..2usize {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn wsp_cli_pre_load_refusals_and_help() {
    let work = TmpPath::dir("wsp-cli-refusals", "work");
    let prompts = work.join("prompts.txt");
    let empty_prompts = work.join("empty.txt");
    std::fs::write(&prompts, "a b c\n").unwrap();
    std::fs::write(&empty_prompts, "   \n\n").unwrap();
    let p_str = prompts.to_str().unwrap();
    let empty_str = empty_prompts.to_str().unwrap();
    let fake_model = work.join("m").to_str().unwrap().to_string();

    let help = run_wsp(&["--help"]);
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_out.contains("auto-deloop")
            && help_out.contains("edit")
            && help_out.contains("apply-edits")
            && help_out.contains("verify-quant")
    );

    let bad_cases: &[(&str, Vec<&str>)] = &[
        ("missing subcmd", vec![]),
        ("unknown subcmd", vec!["bogus"]),
        ("unknown flag", vec!["auto-deloop", "--bogus"]),
        ("save-checkpoint missing val", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--save-checkpoint"]),
        ("apply-edits missing flags", vec!["apply-edits", "--model", &fake_model]),
        ("apply-edits unknown opt", vec!["apply-edits", "--bogus"]),
        ("budget 5", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "5"]),
        ("top-cols 0", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--top-cols", "0"]),
        ("max-kl nan", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--max-kl", "nan"]),
        ("max-kl neg", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--max-kl", "-0.1"]),
        ("edit-kind bogus", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--edit-kind", "bogus"]),
        ("target bogus", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--target", "bogus"]),
        ("layer-chunk 0", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--layer-chunk", "0"]),
        ("missing model", vec!["auto-deloop", "--prompts", p_str, "--budget", "10"]),
        ("missing prompts", vec!["auto-deloop", "--model", &fake_model, "--budget", "10"]),
        ("missing budget", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str]),
        ("save-gguf needs gguf", vec!["auto-deloop", "--model", &fake_model, "--prompts", p_str, "--budget", "10", "--save-gguf", "out.gguf"]),
        ("save-gguf mutex save-checkpoint", vec!["auto-deloop", "--model", "foo.gguf", "--prompts", p_str, "--budget", "10", "--save-gguf", "out.gguf", "--save-checkpoint", "ckpt"]),
        ("save-gguf mutex copy-shards", vec!["auto-deloop", "--model", "foo.gguf", "--prompts", p_str, "--budget", "10", "--save-gguf", "out.gguf", "--copy-shards"]),
        ("empty prompts", vec!["auto-deloop", "--model", &fake_model, "--prompts", empty_str, "--budget", "10"]),
        ("verify-quant missing flags", vec!["verify-quant", "--edits", p_str]),
    ];

    for (label, args) in bad_cases {
        let out = run_wsp(args);
        assert_eq!(out.status.code(), Some(2), "{label}: expected exit 2, got {:?}", out.status);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.starts_with("error: "), "{label}: expected 'error: ' prefix, got {stderr:?}");
        assert!(stderr.contains("usage:"), "{label}: expected usage block in stderr");
    }
    let sc_missing = run_wsp(&["auto-deloop", "--save-checkpoint"]);
    assert_eq!(sc_missing.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&sc_missing.stderr)
            .contains("error: --save-checkpoint requires a value")
    );
    let ae_missing = run_wsp(&["apply-edits", "--model", &fake_model]);
    assert_eq!(ae_missing.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&ae_missing.stderr)
            .contains("error: apply-edits requires --model, --edits, and --out")
    );
    let ae_bogus = run_wsp(&["apply-edits", "--bogus"]);
    assert_eq!(ae_bogus.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&ae_bogus.stderr).contains("error: unknown option \"--bogus\"")
    );

    // `--target moe` refused on dense-only model.
    let model_dir = work.join("dense-model");
    write_tiny_qwen3_with_tokenizer(&model_dir);
    let moe_ref = run_wsp(&[
        "auto-deloop",
        "--model",
        model_dir.to_str().unwrap(),
        "--prompts",
        p_str,
        "--budget",
        "10",
        "--target",
        "moe",
    ]);
    assert!(!moe_ref.status.success(), "--target moe must fail on dense model");
    let stderr = String::from_utf8_lossy(&moe_ref.stderr);
    assert!(stderr.contains("no MoE layers"), "unexpected stderr: {stderr}");
}

#[test]
fn wsp_cli_auto_deloop_and_verify_quant_end_to_end() {
    let work = TmpPath::dir("wsp-cli-e2e", "work");
    let model_dir = work.join("model");
    let out_dir = work.join("out");
    let prompts = work.join("prompts.txt");
    let corpus = work.join("corpus.txt");
    write_tiny_qwen3_with_tokenizer(&model_dir);
    std::fs::write(&prompts, "a b c\nd e f\n").unwrap();
    std::fs::write(&corpus, "a b c d e f g h\n").unwrap();

    // 1. Run `rustymetal wsp auto-deloop --save-checkpoint` with budget 10 + corpus -> writes valid schema_version 2 edits.json + checkpoint.
    let ckpt_dir = work.join("saved-ckpt");
    let replay_dir = work.join("replayed-ckpt");
    let run = run_wsp(&[
        "auto-deloop",
        "--model",
        model_dir.to_str().unwrap(),
        "--prompts",
        prompts.to_str().unwrap(),
        "--corpus",
        corpus.to_str().unwrap(),
        "--budget",
        "10",
        "--max-new-tokens",
        "24",
        "--out",
        out_dir.to_str().unwrap(),
        "--save-checkpoint",
        ckpt_dir.to_str().unwrap(),
        "--copy-shards",
        "--cpu",
    ]);
    assert!(
        run.status.success(),
        "auto-deloop failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout_txt = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout_txt.lines().collect();
    assert_eq!(lines.len(), 2, "expected edits.json path then checkpoint line, got {lines:?}");
    assert_eq!(lines[0], out_dir.join("edits.json").display().to_string());
    assert_eq!(lines[1], format!("checkpoint: {}", ckpt_dir.display()));

    let edits_raw = std::fs::read(out_dir.join("edits.json")).unwrap();
    let doc = json::parse_bytes(&edits_raw).unwrap();
    assert_eq!(doc.get("schema_version").unwrap().as_u64(), Some(2));
    assert!(doc.get("ops").unwrap().as_array().is_some());
    assert_eq!(doc.get("session").unwrap().get("schema_version").unwrap().as_u64(), Some(2));
    assert!(doc.get("session").unwrap().get("ops").unwrap().as_array().is_some());
    assert_eq!(doc.get("budget").unwrap().as_u64(), Some(10));
    assert!(doc.get("forwards_used").unwrap().as_u64().unwrap() <= 10);
    let guards = doc.get("guards").unwrap();
    assert!(guards.get("base_nll_drift").is_some());
    assert!(guards.get("accepted").is_some());

    // Replay the emitted schema_version 2 `edits.json` via `rustymetal wsp apply-edits`.
    let ae_run = run_wsp(&[
        "apply-edits",
        "--model",
        model_dir.to_str().unwrap(),
        "--edits",
        out_dir.join("edits.json").to_str().unwrap(),
        "--out",
        replay_dir.to_str().unwrap(),
        "--low-mem",
        "--cpu",
    ]);
    assert!(
        ae_run.status.success(),
        "apply-edits failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&ae_run.stdout),
        String::from_utf8_lossy(&ae_run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&ae_run.stdout).trim(),
        replay_dir.display().to_string()
    );
    let m_ckpt = rustymetal::nn::LlamaModel::load(&ckpt_dir, Device::Cpu).unwrap();
    let m_replay = rustymetal::nn::LlamaModel::load(&replay_dir, Device::Cpu).unwrap();
    let toks = [2u32, 3, 4, 5];
    assert_eq!(
        m_ckpt.forward(&toks, &mut m_ckpt.new_cache(), false).unwrap().to_bits().unwrap(),
        m_replay.forward(&toks, &mut m_replay.new_cache(), false).unwrap().to_bits().unwrap()
    );

    // 2. End-to-end `rustymetal wsp verify-quant` on real synthetic BF16 safetensors + Q8_0 GGUF.
    let (d_model, d_ff) = (16usize, 64usize);
    let mut w_base = vec![0.0_f32; d_model * d_ff];
    for r in 0..d_model {
        w_base[r * d_ff] = -0.80_f32;
        w_base[r * d_ff + 5] = 0.50_f32 + 0.01_f32 * (r as f32);
    }
    let mut w_new = w_base.clone();
    for r in 0..d_model {
        w_new[r * d_ff + 5] += if r % 2 == 0 { 0.048_f32 } else { -0.044_f32 };
    }
    let base_bf16 = work.join("base_bf16");
    let edit_bf16 = work.join("edit_bf16");
    std::fs::create_dir_all(&base_bf16).unwrap();
    std::fs::create_dir_all(&edit_bf16).unwrap();
    let ab = Array::from_slice(&w_base, &[d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    let ae = Array::from_slice(&w_new, &[d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    safetensors::save(base_bf16.join("model.safetensors"), &[("model.layers.0.mlp.down_proj.weight", &ab)], &[]).unwrap();
    safetensors::save(edit_bf16.join("model.safetensors"), &[("model.layers.0.mlp.down_proj.weight", &ae)], &[]).unwrap();

    let write_q8_gguf = |path: &Path, vals: &[f32]| {
        let qbytes = gguf_encode(GgmlType::Q8_0, vals, d_ff, 1, None).unwrap();
        let md = vec![("general.architecture".into(), Value::String("qwen3".into()))];
        let spec = TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::Q8_0, dims: vec![d_ff, d_model] };
        let f = std::fs::File::create(path).unwrap();
        let mut w = GgufWriter::new(f, &md, vec![spec]).unwrap();
        w.write_tensor(&qbytes).unwrap();
        w.finish().unwrap();
    };
    let base_gguf = work.join("base.gguf");
    let edit_gguf = work.join("edit.gguf");
    write_q8_gguf(&base_gguf, &w_base);
    write_q8_gguf(&edit_gguf, &w_new);

    let edits_file = work.join("vq_edits.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[{"layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[5]}]}"#,
    )
    .unwrap();
    let vq = run_wsp(&[
        "verify-quant",
        "--base-bf16",
        base_bf16.to_str().unwrap(),
        "--edited-bf16",
        edit_bf16.to_str().unwrap(),
        "--edits",
        edits_file.to_str().unwrap(),
        "--base-gguf",
        base_gguf.to_str().unwrap(),
        "--edited-gguf",
        edit_gguf.to_str().unwrap(),
    ]);
    assert!(
        vq.status.success(),
        "verify-quant failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&vq.stdout),
        String::from_utf8_lossy(&vq.stderr)
    );
    let vq_doc = json::parse_bytes(&vq.stdout).unwrap();
    assert_eq!(vq_doc.get("column_count").unwrap().as_u64(), Some(1));
    assert!(vq_doc.get("median_snr_delta_db").unwrap().as_f64().unwrap() >= 15.0);
    assert!(vq_doc.get("median_delta_cosine").unwrap().as_f64().unwrap() >= 0.97);
    assert_eq!(vq_doc.get("outlier_flagged").unwrap(), &json::Json::Bool(false));
    assert_eq!(vq_doc.get("passed").unwrap(), &json::Json::Bool(true));

    // 3. End-to-end 3D MoE `verify-quant` (`experts.down_proj.weight` + 3D `blk.0.ffn_down_exps.weight`).
    let mut w3_base = vec![0.0_f32; 2 * d_model * d_ff];
    for exp in 0..2usize {
        for r in 0..d_model {
            w3_base[(exp * d_model + r) * d_ff] = -0.80_f32;
            w3_base[(exp * d_model + r) * d_ff + 5] = 0.50_f32 + 0.01_f32 * (r as f32);
        }
    }
    let mut w3_new = w3_base.clone();
    for r in 0..d_model {
        w3_new[(d_model + r) * d_ff + 5] += if r % 2 == 0 { 0.048_f32 } else { -0.044_f32 };
    }
    let moe_base_dir = work.join("moe_base_bf16");
    let moe_edit_dir = work.join("moe_edit_bf16");
    std::fs::create_dir_all(&moe_base_dir).unwrap();
    std::fs::create_dir_all(&moe_edit_dir).unwrap();
    let ab3 = Array::from_slice(&w3_base, &[2, d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    let ae3 = Array::from_slice(&w3_new, &[2, d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    safetensors::save(moe_base_dir.join("model.safetensors"), &[("model.layers.0.experts.down_proj.weight", &ab3)], &[]).unwrap();
    safetensors::save(moe_edit_dir.join("model.safetensors"), &[("model.layers.0.experts.down_proj.weight", &ae3)], &[]).unwrap();
    let write_q8_moe_gguf = |path: &Path, vals: &[f32]| {
        let qbytes = gguf_encode(GgmlType::Q8_0, vals, d_ff, 1, None).unwrap();
        let md = vec![("general.architecture".into(), Value::String("gemma4".into()))];
        let spec = TensorSpec { name: "blk.0.ffn_down_exps.weight".into(), ty: GgmlType::Q8_0, dims: vec![d_ff, d_model, 2] };
        let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, vec![spec]).unwrap();
        w.write_tensor(&qbytes).unwrap();
        w.finish().unwrap();
    };
    let moe_base_gguf = work.join("moe_base.gguf");
    let moe_edit_gguf = work.join("moe_edit.gguf");
    write_q8_moe_gguf(&moe_base_gguf, &w3_base);
    write_q8_moe_gguf(&moe_edit_gguf, &w3_new);
    let moe_edits = work.join("moe_edits.json");
    std::fs::write(
        &moe_edits,
        r#"{"targets":[{"layer":0,"expert":1,"target_kind":"moe_down_parallel","gguf_tensor_name":"blk.0.ffn_down_exps.weight","col_indices":[5]}]}"#,
    )
    .unwrap();
    let vq3 = run_wsp(&[
        "verify-quant",
        "--base-bf16",
        moe_base_dir.to_str().unwrap(),
        "--edited-bf16",
        moe_edit_dir.to_str().unwrap(),
        "--edits",
        moe_edits.to_str().unwrap(),
        "--base-gguf",
        moe_base_gguf.to_str().unwrap(),
        "--edited-gguf",
        moe_edit_gguf.to_str().unwrap(),
    ]);
    assert!(vq3.status.success(), "3D verify-quant failed: {}", String::from_utf8_lossy(&vq3.stderr));
    let vq3_doc = json::parse_bytes(&vq3.stdout).unwrap();
    assert_eq!(vq3_doc.get("passed").unwrap(), &json::Json::Bool(true));
}

/// Direct port of `reference_wsp_t0_contracts::test_5_double_diff_nll_drift_gemma4_channel_tag_and_loader_filter`
/// wired directly to real `rustymetal::wsp::*` APIs.
#[test]
fn test_5_double_diff_nll_drift_gemma4_channel_tag_and_loader_filter() {
    let bad = base_nll_drift_t0(2.40, 2.10, 2.42, 2.52, 0.35).unwrap();
    assert!((bad.dd_nll - 0.40).abs() < 1e-12 && !bad.passed);

    let ok = base_nll_drift_t0(2.40, 2.10, 2.41, 2.25, 0.35).unwrap();
    assert!((ok.dd_nll - 0.14).abs() < 1e-12 && ok.passed);

    let p26 = gemma4_model_turn_prefix(Gemma4Variant::MoE26BA4B, false);
    assert_eq!(p26, "<|turn>model\n<|channel>thought\n<channel|>");
    assert!(p26.ends_with("<channel|>"));
    assert_eq!(
        gemma4_model_turn_prefix(Gemma4Variant::Dense31B, false),
        "<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert_eq!(gemma4_model_turn_prefix(Gemma4Variant::DenseE4B, false), "<|turn>model\n");
    assert_eq!(
        gemma4_model_turn_prefix(Gemma4Variant::MoE26BA4B, true),
        "<|turn>model\n<|channel>thought\n"
    );

    assert!(!should_mmap_gemma4_text_tensor("vision_tower.vision_model.embeddings.weight"));
    assert!(!should_mmap_gemma4_text_tensor("multi_modal_projector.linear.weight"));
    assert!(!should_mmap_gemma4_text_tensor("audio_tower.layers.0.self_attn.q_proj.weight"));

    let norm1 = "language_model.model.layers.17.post_feedforward_layernorm_1.weight";
    let norm2 = "language_model.model.layers.17.post_feedforward_layernorm_2.weight";
    assert!(should_mmap_gemma4_text_tensor(norm1) && is_gemma4_rmsnorm_weight(norm1));
    assert!(should_mmap_gemma4_text_tensor(norm2) && is_gemma4_rmsnorm_weight(norm2));
}

/// Direct port of `reference_wsp_t0_contracts::test_6_edit_delta_snr_and_gguf_3d_row_block_strides`
/// wired directly to `rustymetal::wsp::{gguf_row_strides, dequantize_gguf_column_3d_t0,
/// verify_column_edit_snr_t0, summarize_column_audits_t0}` and `rustymetal::gguf_quantize::encode`.
#[test]
fn test_6_edit_delta_snr_and_gguf_3d_row_block_strides() {
    let (d_ff, d_model, n_experts) = (64usize, 16usize, 2usize);
    let mut w_base = vec![0.0_f32; n_experts * d_model * d_ff];

    for exp in 0..n_experts {
        for row in 0..d_model {
            let row_slice = &mut w_base[(exp * d_model + row) * d_ff..][..d_ff];
            row_slice[0] = -0.80_f32;
            row_slice[45] = 12.0_f32;
            let v = 0.50_f32 + 0.01_f32 * (row as f32);
            row_slice[5] = v;
            row_slice[37] = v;
        }
    }

    let mut w_new = w_base.clone();
    let edited_exp = 1usize;
    for row in 0..d_model {
        let dw = if row % 2 == 0 { 0.048_f32 } else { -0.044_f32 };
        w_new[(edited_exp * d_model + row) * d_ff + 5] += dw;
        w_new[(edited_exp * d_model + row) * d_ff + 37] += dw;
    }

    let extract_true_col = |tensor: &[f32], exp: usize, col: usize| -> Vec<f64> {
        (0..d_model)
            .map(|r| f64::from(tensor[(exp * d_model + r) * d_ff + col]))
            .collect()
    };

    // 1. Q8_0: clean block (col 5) passes >= 15 dB & cosine >= 0.97; outlier block (col 37) caught < 10 dB.
    let nb8 = gguf_row_strides(GgufFormat::Q8_0, d_ff, d_model).unwrap();
    let q8_base = gguf_encode(GgmlType::Q8_0, &w_base, d_ff, 1, None).unwrap();
    let q8_new = gguf_encode(GgmlType::Q8_0, &w_new, d_ff, 1, None).unwrap();

    let audit_q8_col5 = verify_column_edit_snr_t0(
        &extract_true_col(&w_base, 1, 5),
        &extract_true_col(&w_new, 1, 5),
        &dequantize_gguf_column_3d_t0(&q8_base, nb8, GgufFormat::Q8_0, d_ff, d_model, 1, 5).unwrap(),
        &dequantize_gguf_column_3d_t0(&q8_new, nb8, GgufFormat::Q8_0, d_ff, d_model, 1, 5).unwrap(),
    )
    .unwrap();
    assert!(audit_q8_col5.edit_delta_snr_db >= 15.0, "got {}", audit_q8_col5.edit_delta_snr_db);
    assert!(audit_q8_col5.delta_cosine >= 0.97, "got {}", audit_q8_col5.delta_cosine);

    let audit_q8_col37 = verify_column_edit_snr_t0(
        &extract_true_col(&w_base, 1, 37),
        &extract_true_col(&w_new, 1, 37),
        &dequantize_gguf_column_3d_t0(&q8_base, nb8, GgufFormat::Q8_0, d_ff, d_model, 1, 37).unwrap(),
        &dequantize_gguf_column_3d_t0(&q8_new, nb8, GgufFormat::Q8_0, d_ff, d_model, 1, 37).unwrap(),
    )
    .unwrap();
    assert!(audit_q8_col37.edit_delta_snr_db < 10.0, "got {}", audit_q8_col37.edit_delta_snr_db);

    // Summary over 18 clean columns + 2 outlier columns catches p05 < 10 dB (linear-interpolated
    // Type-7 p05 at n=20 samples pos=0.95 between sorted[0] and sorted[1]) while median >= 15 dB!
    let mut mixed = vec![audit_q8_col5; 18];
    mixed.push(audit_q8_col37);
    mixed.push(audit_q8_col37);
    let summary = summarize_column_audits_t0(&mixed).unwrap();
    assert_eq!(summary.column_count, 20);
    assert!(summary.median_snr_delta_db >= 15.0);
    assert!(summary.min_snr_delta_db < 10.0);
    assert!(summary.p05_snr_delta_db < 10.0, "got p05={}", summary.p05_snr_delta_db);
    assert!(summary.outlier_flagged, "expected outlier_flagged when p05 < 10 dB");

    // 2. Q4_0: whole-column SNR looks > 20 dB, but edit-delta SNR exposes destruction (< 6 dB).
    let nb4 = gguf_row_strides(GgufFormat::Q4_0, d_ff, d_model).unwrap();
    let q4_base = gguf_encode(GgmlType::Q4_0, &w_base, d_ff, 1, None).unwrap();
    let q4_new = gguf_encode(GgmlType::Q4_0, &w_new, d_ff, 1, None).unwrap();
    let audit_q4_col5 = verify_column_edit_snr_t0(
        &extract_true_col(&w_base, 1, 5),
        &extract_true_col(&w_new, 1, 5),
        &dequantize_gguf_column_3d_t0(&q4_base, nb4, GgufFormat::Q4_0, d_ff, d_model, 1, 5).unwrap(),
        &dequantize_gguf_column_3d_t0(&q4_new, nb4, GgufFormat::Q4_0, d_ff, d_model, 1, 5).unwrap(),
    )
    .unwrap();
    assert!(audit_q4_col5.whole_col_snr_db > 20.0, "got {}", audit_q4_col5.whole_col_snr_db);
    assert!(audit_q4_col5.edit_delta_snr_db < 6.0, "got {}", audit_q4_col5.edit_delta_snr_db);
}

#[test]
fn verify_quant_checked_strides_and_malformed_safetensors_offsets() {
    assert!(matches!(
        gguf_row_strides(GgufFormat::Q8_0, 32, usize::MAX),
        Err(Error::Format(_))
    ));
    let nb = [34usize, 68, usize::MAX];
    assert!(matches!(
        dequantize_gguf_column_3d_t0(&[0u8; 68], nb, GgufFormat::Q8_0, 64, 2, 2, 0),
        Err(Error::Format(_))
    ));

    let work = TmpPath::dir("wsp-vq-bounds", "work");
    for (sub, hdr) in [
        ("inverted", br#"{"w":{"dtype":"BF16","shape":[4,4],"data_offsets":[16,8]}}"#.as_slice()),
        ("truncated", br#"{"w":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,8]}}"#.as_slice()),
    ] {
        let dir = work.join(sub);
        std::fs::create_dir_all(&dir).unwrap();
        let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hdr);
        raw.extend_from_slice(&[0u8; 32]);
        std::fs::write(dir.join("model.safetensors"), raw).unwrap();
        let res = read_safetensors_column_streaming(&dir, &[("w".into(), 0)], 0);
        assert!(matches!(res, Err(Error::Format(_))), "{sub}: expected Error::Format, got {res:?}");
    }
}
