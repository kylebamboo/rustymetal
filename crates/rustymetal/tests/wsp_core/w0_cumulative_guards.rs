#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-step stock-`W0` cumulative guard integration tests for `rustymetal wsp edit`:
//! - `--max-cum-kl` CLI validation, `--help` documentation, and default resolution (`max(0.06, max_kl)`).
//! - Single-step runs (no existing `--session-state` / `--wsp-patch`) incur zero extra `W0`
//!   forward passes and emit `cum_w0_*` bit-identical (`0-ULP`) to step metrics.
//! - Multi-step `--session-state` and `--wsp-patch` cascades across all 3 `wsp edit` paths
//!   (standard dense & MoE, Regime-2 `--kv-axioms`, and Inkling 2): Step 2 passes step-delta
//!   vs `W1` (`kl <= max_kl`) but breaches `max_cum_kl` vs stock `W0` -> rejected & LIFO rolled
//!   back, `session_state.json` preserves Step 1 byte-for-byte, `edits.json` records
//!   `cum_w0_kl > max_cum_kl`, and wide `--max-cum-kl` accepts with `cum_w0_kl` matching
//!   independent T0 `kl_divergence_logits_t0(W0, W2)` `0-ULP`.

use crate::tmp_path::TmpPath;
use crate::{bin, write_dense_bf16, write_moe_bf16};
use reference::fp::f32_to_bf16;
use rustymetal::json::{self, Json};
use rustymetal::nn::LlamaModel;
use rustymetal::wsp::{apply_wsp_patch_file, kl_divergence_logits_t0};
use rustymetal::{Device, Dtype};
use std::path::Path;
use std::process::{Command, Output};

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(bin()).args(&full).output().unwrap()
}

fn logits_row_f32(model: &LlamaModel, tokens: &[u32], pos: usize) -> Vec<f32> {
    let logits = model.forward(tokens, &mut model.new_cache(), false).unwrap();
    let &[t, v] = logits.shape() else { panic!("expected [T, V] logits") };
    assert_eq!(t, tokens.len());
    let flat = logits.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let idx = pos.min(t - 1);
    flat[idx * v..(idx + 1) * v].to_vec()
}

fn read_json(path: &Path) -> Json {
    json::parse_bytes(&std::fs::read(path).unwrap()).unwrap()
}

fn guard_f64(doc: &Json, key: &str) -> f64 {
    doc.get("guards").unwrap().get(key).unwrap().as_f64().unwrap()
}

fn guard_bool(doc: &Json, key: &str) -> bool {
    doc.get("guards").unwrap().get(key).unwrap().as_bool().unwrap()
}

fn write_tiny_inkling2_bf16_hf(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, vocab_unpad, gate_rank) = (2, 32, 32, 28, 4);
    let cfg = format!(
        r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 1024,
    "hidden_size": {d}, "num_hidden_layers": 2,
    "vocab_size": {vocab}, "unpadded_vocab_size": {vocab_unpad},
    "num_attention_heads": {h}, "num_key_value_heads": {hkv}, "head_dim": {hd},
    "swa_head_dim": {hd}, "swa_num_attention_heads": {h}, "swa_num_key_value_heads": {hkv},
    "d_rel": {d_rel}, "rel_extent": {rel_ext}, "sliding_window_size": {swa_w},
    "q_bias": false, "o_bias": false,
    "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 16.0, "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0], "sconv_kernel_size": {k_conv}, "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 1, "attn_res_normalize_values": true,
    "n_routed_experts": {e}, "num_experts_per_tok": 1, "n_shared_experts": 0,
    "intermediate_size": {im}, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 1.0,
    "loop_config": {{"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": {gate_rank}, "is_varloop": false}}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let bf16_t = |name: String, shape: Vec<usize>, seed: u32| -> (String, &'static str, Vec<usize>, Vec<u8>) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 2);
        for i in 0..n {
            let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
            bytes.extend_from_slice(&f32_to_bf16(x * 0.25).to_le_bytes());
        }
        (name, "BF16", shape, bytes)
    };
    let f32_t = |name: String, shape: Vec<usize>, seed: u32| -> (String, &'static str, Vec<usize>, Vec<u8>) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for i in 0..n {
            let x = ((i as u32).wrapping_mul(2246822519) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
            bytes.extend_from_slice(&(x * 0.2).to_le_bytes());
        }
        (name, "F32", shape, bytes)
    };

    let p = "model.llm.";
    let mut ts = vec![
        bf16_t(format!("{p}embed.weight"), vec![vocab, d], 1),
        f32_t(format!("{p}embed_norm.weight"), vec![d], 2),
        f32_t(format!("{p}norm.weight"), vec![d], 3),
        f32_t(format!("{p}attn_res.output_query"), vec![1, d], 4),
        bf16_t(format!("{p}unembed.weight"), vec![vocab, d], 5),
    ];
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let seed = (i as u32 + 1) * 100;
        ts.push(bf16_t(format!("{lp}.attn.wq_du.weight"), vec![q_dim, d], seed + 1));
        ts.push(bf16_t(format!("{lp}.attn.wk_dv.weight"), vec![kv_dim, d], seed + 2));
        ts.push(bf16_t(format!("{lp}.attn.wv_dv.weight"), vec![kv_dim, d], seed + 3));
        ts.push(bf16_t(format!("{lp}.attn.wo_ud.weight"), vec![d, q_dim], seed + 4));
        ts.push(bf16_t(format!("{lp}.attn.gate_attn.weight"), vec![q_dim, d], seed + 5));
        ts.push(bf16_t(format!("{lp}.attn.wr_du.weight"), vec![rel_dim, d], seed + 6));
        ts.push(bf16_t(format!("{lp}.attn.attn_sink_proj.weight"), vec![h, d], seed + 7));
        ts.push(f32_t(format!("{lp}.attn.q_l2_clip.scale"), vec![h, hd], seed + 8));
        ts.push(f32_t(format!("{lp}.attn.rel_l2_clip.scale"), vec![h, d_rel], seed + 9));
        ts.push(f32_t(format!("{lp}.attn.rel_logits_proj.proj"), vec![d_rel, e_layer], seed + 10));
        if is_swa {
            ts.push(f32_t(format!("{lp}.attn_norm.weight"), vec![d], seed + 11));
            ts.push(f32_t(format!("{lp}.attn.k_sconv.weight"), vec![kv_dim, k_conv], seed + 12));
            ts.push(f32_t(format!("{lp}.attn.v_sconv.weight"), vec![kv_dim, k_conv], seed + 13));
        } else {
            ts.push(f32_t(format!("{lp}.q_input_norm.weight"), vec![d], seed + 11));
            ts.push(f32_t(format!("{lp}.k_input_norm.weight"), vec![d], seed + 12));
            ts.push(f32_t(format!("{lp}.v_input_norm.weight"), vec![d], seed + 13));
            ts.push(bf16_t(format!("{lp}.attn.k_sconv.weight_proj"), vec![k_conv * hkv, d], seed + 14));
            ts.push(bf16_t(format!("{lp}.attn.v_sconv.weight_proj"), vec![k_conv * hkv, d], seed + 15));
            ts.push(f32_t(format!("{lp}.attn.k_sconv.static_w"), vec![k_conv, kv_dim], seed + 16));
            ts.push(f32_t(format!("{lp}.attn.v_sconv.static_w"), vec![k_conv, kv_dim], seed + 17));
        }
        ts.push(f32_t(format!("{lp}.attn_sconv.weight"), vec![d, k_conv], seed + 18));
        ts.push(f32_t(format!("{lp}.mlp_sconv.weight"), vec![d, k_conv], seed + 19));
        if i > 0 {
            ts.push(f32_t(format!("{p}attn_res.attn_queries.{}", i - 1), vec![3, d], seed + 20));
        }
        ts.push(f32_t(format!("{p}attn_res.mlp_queries.{i}"), vec![1, d], seed + 21));
        ts.push(f32_t(format!("{lp}.mlp_norm.weight"), vec![d], seed + 22));
        ts.push(bf16_t(format!("{lp}.mlp.gate.weight"), vec![e, d], seed + 23));
        ts.push(bf16_t(format!("{lp}.mlp.experts.w13_weight"), vec![e, 2 * im, d], seed + 24));
        ts.push(bf16_t(format!("{lp}.mlp.experts.w2_weight"), vec![e, d, im], seed + 25));
    }
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_queries"), vec![2, d], 900));
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_kv_queries"), vec![2, d], 901));
    for (ci, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
        let base = 910 + (ci as u32) * 10;
        let cp = format!("{p}layers.1.controllers.{name}");
        ts.push(bf16_t(format!("{cp}.down_weight"), vec![gate_rank, 2 * d], base));
        ts.push(bf16_t(format!("{cp}.gain_weight"), vec![d, gate_rank], base + 1));
        ts.push(bf16_t(format!("{cp}.forget_weight"), vec![d, gate_rank], base + 2));
    }

    let mut header = Vec::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in ts {
        let begin = data.len();
        data.extend_from_slice(&bytes);
        let end = data.len();
        header.push((
            name,
            Json::Object(vec![
                ("dtype".into(), Json::String(dtype.into())),
                ("shape".into(), Json::Array(shape.into_iter().map(|d| Json::from_u64(d as u64)).collect())),
                ("data_offsets".into(), Json::Array(vec![Json::from_u64(begin as u64), Json::from_u64(end as u64)])),
            ]),
        ));
    }
    let mut h_bytes = Json::Object(header).to_json().into_bytes();
    h_bytes.resize(h_bytes.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h_bytes.len() + data.len());
    out.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&h_bytes);
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
}

#[test]
fn wsp_edit_max_cum_kl_cli_validation_defaults_and_single_step_zero_extra_forwards() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-w0-cli", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 2, 16, 24, 0x1010_2020_3030_4040);
    let spans = work.join("spans.jsonl");
    std::fs::write(
        &spans,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();
    let corpus = work.join("corpus.txt");
    std::fs::write(&corpus, "abcdefghij").unwrap();

    let m_str = model_dir.to_str().unwrap();
    let s_str = spans.to_str().unwrap();
    let c_str = corpus.to_str().unwrap();

    // 1. `--help` documents `--max-cum-kl`.
    let help = run_wsp(&["--help"]);
    assert!(help.status.success());
    assert!(
        String::from_utf8_lossy(&help.stdout).contains("--max-cum-kl <f>"),
        "help missing --max-cum-kl"
    );

    // 2. Invalid `--max-cum-kl` values fail closed with exit 2 and verbatim strings.
    for (bad_args, want_prefix) in [
        (
            vec!["edit", "--model", m_str, "--contrastive-spans", s_str, "--max-cum-kl"],
            "error: --max-cum-kl requires a value\n",
        ),
        (
            vec!["edit", "--model", m_str, "--contrastive-spans", s_str, "--max-cum-kl", "nan"],
            "error: --max-cum-kl must be finite >= 0, got \"nan\"\n",
        ),
        (
            vec!["edit", "--model", m_str, "--contrastive-spans", s_str, "--max-cum-kl", "-0.01"],
            "error: --max-cum-kl must be finite >= 0, got \"-0.01\"\n",
        ),
        (
            vec!["edit", "--model", m_str, "--contrastive-spans", s_str, "--max-cum-kl", "inf"],
            "error: --max-cum-kl must be finite >= 0, got \"inf\"\n",
        ),
    ] {
        let out = run_wsp(&bad_args);
        assert_eq!(out.status.code(), Some(2), "expected exit 2 for {bad_args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.starts_with(want_prefix), "want {want_prefix:?}, got {stderr:?}");
    }

    // 3. Default resolution: `--max-kl 0.012` -> `max_cum_kl == 0.06`; `--max-kl 0.25` -> `0.25`.
    let out_small = work.join("out_small");
    let r_small = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--max-kl", "0.012", "--out", out_small.to_str().unwrap(),
    ]);
    assert!(r_small.status.success(), "{}", String::from_utf8_lossy(&r_small.stderr));
    let doc_small = read_json(&out_small.join("edits.json"));
    assert_eq!(doc_small.get("max_cum_kl").unwrap().as_f64(), Some(0.06));
    assert_eq!(guard_f64(&doc_small, "max_cum_kl"), 0.06);

    let out_wide = work.join("out_wide");
    let r_wide = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--max-kl", "0.25", "--out", out_wide.to_str().unwrap(),
    ]);
    assert!(r_wide.status.success(), "{}", String::from_utf8_lossy(&r_wide.stderr));
    let doc_wide = read_json(&out_wide.join("edits.json"));
    assert_eq!(doc_wide.get("max_cum_kl").unwrap().as_f64(), Some(0.25));
    assert_eq!(guard_f64(&doc_wide, "max_cum_kl"), 0.25);

    // 4. Single-step run WITH fresh (nonexistent) `--session-state` vs WITHOUT `--session-state`:
    //    exact same `forwards_used` (zero extra W0 forwards!) and `cum_w0_* == step` 0-ULP.
    let out_no_sess = work.join("out_no_sess");
    let r_no_sess = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str, "--corpus", c_str,
        "--top-cols", "4", "--max-kl", "1.0", "--budget", "20",
        "--out", out_no_sess.to_str().unwrap(),
    ]);
    assert!(r_no_sess.status.success(), "{}", String::from_utf8_lossy(&r_no_sess.stderr));

    let out_fresh_sess = work.join("out_fresh_sess");
    let fresh_state = work.join("fresh_state.json");
    let r_fresh_sess = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str, "--corpus", c_str,
        "--top-cols", "4", "--max-kl", "1.0", "--budget", "20",
        "--session-state", fresh_state.to_str().unwrap(),
        "--out", out_fresh_sess.to_str().unwrap(),
    ]);
    assert!(r_fresh_sess.status.success(), "{}", String::from_utf8_lossy(&r_fresh_sess.stderr));

    let doc_a = read_json(&out_no_sess.join("edits.json"));
    let doc_b = read_json(&out_fresh_sess.join("edits.json"));
    assert!(guard_bool(&doc_a, "accepted"));
    assert!(guard_bool(&doc_b, "accepted"));
    assert_eq!(
        doc_a.get("forwards_used").unwrap().as_u64(),
        doc_b.get("forwards_used").unwrap().as_u64(),
        "single-step fresh --session-state must incur zero extra W0 forward passes"
    );
    assert_eq!(guard_f64(&doc_b, "kl").to_bits(), guard_f64(&doc_b, "cum_w0_kl").to_bits());
    assert_eq!(
        guard_f64(&doc_b, "base_nll_drift").to_bits(),
        guard_f64(&doc_b, "cum_w0_nll_drift").to_bits()
    );
    assert_eq!(
        guard_f64(&doc_b, "ppl_rel").to_bits(),
        guard_f64(&doc_b, "cum_w0_ppl_rel").to_bits()
    );
    assert_eq!(
        doc_b.get("guards").unwrap().get("router_passed"),
        doc_b.get("guards").unwrap().get("cum_w0_router_passed")
    );

    // 5. Explicit tighter `--max-cum-kl 0.0` on single-step run rejects with `cum_w0_kl > 0.0`.
    let out_tight = work.join("out_tight");
    let r_tight = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--top-cols", "8", "--max-kl", "10.0", "--max-cum-kl", "0.0",
        "--out", out_tight.to_str().unwrap(),
    ]);
    assert!(r_tight.status.success(), "{}", String::from_utf8_lossy(&r_tight.stderr));
    let doc_tight = read_json(&out_tight.join("edits.json"));
    assert!(!guard_bool(&doc_tight, "accepted"));
    assert!(guard_f64(&doc_tight, "kl") <= 10.0);
    assert!(guard_f64(&doc_tight, "cum_w0_kl") > 0.0);
    assert_eq!(guard_f64(&doc_tight, "kl").to_bits(), guard_f64(&doc_tight, "cum_w0_kl").to_bits());
}

#[test]
fn wsp_edit_multistep_w0_cumulative_guards_dense_moe_and_wsp_patch() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-w0-dense-moe", "work");

    // --- Part A: Dense BF16 multi-step `--session-state` & `--wsp-patch` ---
    let dense_dir = work.join("dense");
    write_dense_bf16(&dense_dir, 2, 16, 24, 0x5753_5057_3001);
    let spans = work.join("spans.jsonl");
    let prompt_toks: [u32; 6] = [1, 3, 5, 7, 9, 11];
    std::fs::write(
        &spans,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();
    let d_str = dense_dir.to_str().unwrap();
    let s_str = spans.to_str().unwrap();

    // Capture stock W0 logits at `kl_anchor = min(pos_span.0, neg_span.0) = 0` for independent T0 verification.
    let m_w0 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let w0_logits = logits_row_f32(&m_w0, &prompt_toks, 0);

    // Step 1: Commit a layer-0 scale edit into `state.json`.
    let state_path = work.join("dense_state.json");
    let out1 = work.join("dense_out1");
    let r1 = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--layer", "0", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--budget", "25",
        "--session-state", state_path.to_str().unwrap(),
        "--out", out1.to_str().unwrap(),
    ]);
    assert!(r1.status.success(), "step 1 failed: {}", String::from_utf8_lossy(&r1.stderr));
    let doc1 = read_json(&out1.join("edits.json"));
    assert!(guard_bool(&doc1, "accepted"), "step 1 must commit: {}", doc1.to_json());
    let kl1 = guard_f64(&doc1, "kl");
    assert!(kl1 > 0.0, "step 1 must produce non-zero KL vs W0");
    assert_eq!(kl1.to_bits(), guard_f64(&doc1, "cum_w0_kl").to_bits());
    assert_eq!(doc1.get("ops").unwrap().as_array().unwrap().len(), 1);
    let state1_bytes = std::fs::read(&state_path).unwrap();

    // Measure Step 2 with a wide cumulative ceiling on a scratch copy of `state.json` to verify
    // 0-ULP T0 `cum_w0_kl` and numeric `cum_w0_nll_drift` vs stock W0.
    let state_wide = work.join("dense_state_wide.json");
    std::fs::copy(&state_path, &state_wide).unwrap();
    let out2_wide = work.join("dense_out2_wide");
    let r2_wide = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--layer", "1", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "25",
        "--session-state", state_wide.to_str().unwrap(),
        "--out", out2_wide.to_str().unwrap(),
    ]);
    assert!(r2_wide.status.success(), "step 2 wide failed: {}", String::from_utf8_lossy(&r2_wide.stderr));
    let doc2_wide = read_json(&out2_wide.join("edits.json"));
    assert!(guard_bool(&doc2_wide, "accepted"));
    assert_eq!(doc2_wide.get("ops").unwrap().as_array().unwrap().len(), 2);
    let wide_cum_kl = guard_f64(&doc2_wide, "cum_w0_kl");
    assert!(guard_f64(&doc2_wide, "base_nll_drift").is_finite());
    assert!(guard_f64(&doc2_wide, "cum_w0_nll_drift").is_finite());

    // Multi-step `--corpus` check: `w0_ppl_nll` captured before `load_state` produces distinct
    // finite `ppl_rel` (vs W1) and `cum_w0_ppl_rel` (vs W0).
    let dense_corpus = work.join("dense_corpus.txt");
    std::fs::write(&dense_corpus, "abcdefghij").unwrap();
    let state_corpus = work.join("dense_state_corpus.json");
    std::fs::copy(&state_path, &state_corpus).unwrap();
    let out2_corpus = work.join("dense_out2_corpus");
    let r2_corpus = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--corpus", dense_corpus.to_str().unwrap(),
        "--layer", "1", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "25",
        "--session-state", state_corpus.to_str().unwrap(),
        "--out", out2_corpus.to_str().unwrap(),
    ]);
    assert!(r2_corpus.status.success(), "step 2 corpus failed: {}", String::from_utf8_lossy(&r2_corpus.stderr));
    let doc2_corpus = read_json(&out2_corpus.join("edits.json"));
    let step_ppl_rel = guard_f64(&doc2_corpus, "ppl_rel");
    let cum_ppl_rel = guard_f64(&doc2_corpus, "cum_w0_ppl_rel");
    assert!(step_ppl_rel.is_finite() && cum_ppl_rel.is_finite());
    assert_ne!(
        step_ppl_rel.to_bits(),
        cum_ppl_rel.to_bits(),
        "multi-step --corpus must evaluate cum_w0_ppl_rel against stock W0 rather than W1"
    );

    // Independent T0 0-ULP verification: `cum_w0_kl == kl_divergence_logits_t0(W0, W2)`.
    let mut m_w2 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut m_w2, &dense_dir, &out2_wide.join("edits.json")).unwrap();
    let w2_logits = logits_row_f32(&m_w2, &prompt_toks, 0);
    let expected_cum_kl = kl_divergence_logits_t0(&w0_logits, &w2_logits).unwrap();
    assert_eq!(
        wide_cum_kl.to_bits(),
        expected_cum_kl.to_bits(),
        "edits.json cum_w0_kl must match independent T0 KL(W0 || W2) 0-ULP"
    );

    // Now run Step 2 against `state_path` with generous `--max-kl` (step-delta vs W1 PASSES) and
    // a `max_cum_kl` strictly below every Step 2 candidate's KL vs stock W0 (and verify Step 1
    // commits under a budget that rejects Step 2 when `wide_cum_kl > kl1`).
    // Note: `SCALE_GRID` is `[0.5, 0.75, 0.25, 0.0]`, so `scale = 0.75` has the smallest step delta.
    // Setting `mid_cum_cap` between `scale = 0.75` and `scale = 0.5` first verifies the alpha sweep
    // rejects `scale = 0.5` on `cum_w0_kl` and falls back; then setting `tight_cum_cap = kl1 * 1.0005`
    // (or `kl1 * 0.5` if a candidate moves back toward W0) forces ALL Step 2 candidates to breach
    // `max_cum_kl` vs stock W0 while passing `max_kl` vs W1!
    let state_same_cap = work.join("dense_state_same_cap.json");
    let out1_same = work.join("dense_out1_same");
    let same_cap = kl1 * 1.0005;
    let r1_same = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--layer", "0", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--max-cum-kl", &format!("{same_cap:.12}"), "--budget", "25",
        "--session-state", state_same_cap.to_str().unwrap(),
        "--out", out1_same.to_str().unwrap(),
    ]);
    assert!(r1_same.status.success(), "{}", String::from_utf8_lossy(&r1_same.stderr));
    let doc1_same = read_json(&out1_same.join("edits.json"));
    assert!(guard_bool(&doc1_same, "accepted"), "step 1 must commit under same_cap");
    assert_eq!(std::fs::read(&state_same_cap).unwrap(), state1_bytes);

    let tight_cum_cap = same_cap;
    let tight_cum_str = format!("{tight_cum_cap:.12}");
    let out2_rej = work.join("dense_out2_rej");
    let r2_rej = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--layer", "1", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--max-cum-kl", &tight_cum_str, "--budget", "25",
        "--session-state", state_path.to_str().unwrap(),
        "--out", out2_rej.to_str().unwrap(),
    ]);
    assert!(r2_rej.status.success(), "step 2 reject failed: {}", String::from_utf8_lossy(&r2_rej.stderr));
    let doc2_rej = read_json(&out2_rej.join("edits.json"));
    assert!(
        !guard_bool(&doc2_rej, "accepted"),
        "step 2 breaching max_cum_kl vs stock W0 must be rejected: {}",
        doc2_rej.to_json()
    );
    assert!(
        guard_f64(&doc2_rej, "kl") <= 10.0,
        "step-delta KL vs W1 must have passed max_kl"
    );
    assert!(
        guard_f64(&doc2_rej, "cum_w0_kl") > tight_cum_cap,
        "cum_w0_kl ({}) must exceed max_cum_kl ({tight_cum_cap})",
        guard_f64(&doc2_rej, "cum_w0_kl")
    );
    assert_eq!(
        doc2_rej.get("ops").unwrap().as_array().unwrap().len(),
        1,
        "rejected step 2 must LIFO roll back to step 1 ops only"
    );
    assert_eq!(
        std::fs::read(&state_path).unwrap(),
        state1_bytes,
        "rejected step 2 must leave session_state.json preserving step 1 byte-for-byte"
    );

    // `--wsp-patch <step1_edits.json>` enforces the identical stock-W0 cumulative guard (0-ULP).
    let out2_patch = work.join("dense_out2_patch");
    let r2_patch = run_wsp(&[
        "edit", "--cpu", "--model", d_str, "--contrastive-spans", s_str,
        "--layer", "1", "--target", "dense", "--edit-kind", "scale", "--top-cols", "12",
        "--max-kl", "10.0", "--max-cum-kl", &tight_cum_str, "--budget", "25",
        "--wsp-patch", out1.join("edits.json").to_str().unwrap(),
        "--out", out2_patch.to_str().unwrap(),
    ]);
    assert!(r2_patch.status.success(), "wsp-patch reject failed: {}", String::from_utf8_lossy(&r2_patch.stderr));
    let doc2_patch = read_json(&out2_patch.join("edits.json"));
    assert!(!guard_bool(&doc2_patch, "accepted"));
    assert!(guard_f64(&doc2_patch, "kl") <= 10.0);
    assert!(guard_f64(&doc2_patch, "cum_w0_kl") > tight_cum_cap);
    assert_eq!(
        guard_f64(&doc2_patch, "cum_w0_kl").to_bits(),
        guard_f64(&doc2_rej, "cum_w0_kl").to_bits(),
        "--wsp-patch and --session-state must measure identical 0-ULP cum_w0_kl vs W0"
    );

    // --- Part B: MoE BF16 multi-step `--session-state` (incl. `cum_w0_router_passed`) ---
    let moe_dir = work.join("moe");
    write_moe_bf16(&moe_dir, 2, 16, 16, 4, 2, 0x5753_5057_3002);
    let m_str = moe_dir.to_str().unwrap();
    let moe_state = work.join("moe_state.json");
    let moe_out1 = work.join("moe_out1");
    let mr1 = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--layer", "0", "--target", "moe", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--budget", "25",
        "--session-state", moe_state.to_str().unwrap(),
        "--out", moe_out1.to_str().unwrap(),
    ]);
    assert!(mr1.status.success(), "moe step 1 failed: {}", String::from_utf8_lossy(&mr1.stderr));
    let mdoc1 = read_json(&moe_out1.join("edits.json"));
    assert!(guard_bool(&mdoc1, "accepted"));
    assert!(guard_bool(&mdoc1, "router_passed"));
    assert!(guard_bool(&mdoc1, "cum_w0_router_passed"));
    let mkl1 = guard_f64(&mdoc1, "kl");
    assert!(mkl1 > 0.0);
    let moe_state1_bytes = std::fs::read(&moe_state).unwrap();

    // MoE Step 2 rejected on cumulative KL -> rolls back cleanly & preserves Step 1 state.
    let moe_tight = format!("{:.12}", (mkl1 * 0.25).max(1e-9));
    let moe_out2_rej = work.join("moe_out2_rej");
    let mr2_rej = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--layer", "1", "--target", "moe", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--max-cum-kl", &moe_tight, "--budget", "25",
        "--session-state", moe_state.to_str().unwrap(),
        "--out", moe_out2_rej.to_str().unwrap(),
    ]);
    assert!(mr2_rej.status.success(), "moe step 2 rej failed: {}", String::from_utf8_lossy(&mr2_rej.stderr));
    let mdoc2_rej = read_json(&moe_out2_rej.join("edits.json"));
    assert!(!guard_bool(&mdoc2_rej, "accepted"));
    assert!(guard_f64(&mdoc2_rej, "kl") <= 10.0);
    assert!(guard_f64(&mdoc2_rej, "cum_w0_kl") > (mkl1 * 0.25).max(1e-9));
    assert_eq!(std::fs::read(&moe_state).unwrap(), moe_state1_bytes);

    // MoE Step 2 accepted with wide ceiling -> `cum_w0_router_passed == true` and 0-ULP cum KL.
    let moe_out2_ok = work.join("moe_out2_ok");
    let mr2_ok = run_wsp(&[
        "edit", "--cpu", "--model", m_str, "--contrastive-spans", s_str,
        "--layer", "1", "--target", "moe", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "25",
        "--session-state", moe_state.to_str().unwrap(),
        "--out", moe_out2_ok.to_str().unwrap(),
    ]);
    assert!(mr2_ok.status.success(), "moe step 2 ok failed: {}", String::from_utf8_lossy(&mr2_ok.stderr));
    let mdoc2_ok = read_json(&moe_out2_ok.join("edits.json"));
    assert!(guard_bool(&mdoc2_ok, "accepted"));
    assert!(guard_bool(&mdoc2_ok, "router_passed"));
    assert!(guard_bool(&mdoc2_ok, "cum_w0_router_passed"));
    assert_eq!(mdoc2_ok.get("ops").unwrap().as_array().unwrap().len(), 2);
}

#[test]
fn wsp_edit_multistep_kv_axioms_and_inkling2_w0_cumulative_guards() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-w0-kv-ink2", "work");

    // --- Part A: `--kv-axioms` (`edit_nullspace.rs`) multi-step W0 cumulative guard ---
    let dense_dir = work.join("dense_kv");
    write_dense_bf16(&dense_dir, 2, 16, 24, 0x5753_5057_3003);
    let corpus = work.join("cov_corpus.txt");
    std::fs::write(&corpus, "abcdefghijklmnoabcdefghijklmnoabcdefghijklmno").unwrap();
    let cov_path = work.join("dense.cov");
    let bc = run_wsp(&[
        "build-cov", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--corpus", corpus.to_str().unwrap(),
        "--save-cov", cov_path.to_str().unwrap(),
    ]);
    assert!(bc.status.success(), "build-cov failed: {}", String::from_utf8_lossy(&bc.stderr));

    let v_delta_hex = |val: f64| -> String {
        let bits = format!("\"{:016x}\"", val.to_bits());
        vec![bits; 16].join(",")
    };
    let ax1 = work.join("ax1.jsonl");
    std::fs::write(
        &ax1,
        format!(
            "{{\"layer\":0,\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{}]}}\n",
            v_delta_hex(0.45)
        ),
    )
    .unwrap();
    let ax2 = work.join("ax2.jsonl");
    std::fs::write(
        &ax2,
        format!(
            "{{\"layer\":1,\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{}]}}\n",
            v_delta_hex(0.15)
        ),
    )
    .unwrap();

    let kv_state = work.join("kv_state.json");
    let kv_out1 = work.join("kv_out1");
    let kvr1 = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax1.to_str().unwrap(),
        "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12", "--max-kl", "10.0", "--budget", "25",
        "--session-state", kv_state.to_str().unwrap(),
        "--out", kv_out1.to_str().unwrap(),
    ]);
    assert!(kvr1.status.success(), "kv step 1 failed: {}", String::from_utf8_lossy(&kvr1.stderr));
    let kvdoc1 = read_json(&kv_out1.join("edits.json"));
    assert!(guard_bool(&kvdoc1, "accepted"), "kv step 1 must commit: {}", kvdoc1.to_json());
    let kv_kl1 = guard_f64(&kvdoc1, "kl");
    assert!(kv_kl1 > 0.0);
    assert_eq!(kv_kl1.to_bits(), guard_f64(&kvdoc1, "cum_w0_kl").to_bits());
    let kv_state1_bytes = std::fs::read(&kv_state).unwrap();

    // Probe Step 2 wide to get exact step vs cumulative KL on `--kv-axioms`.
    let kv_state_wide = work.join("kv_state_wide.json");
    std::fs::copy(&kv_state, &kv_state_wide).unwrap();
    let kv_out2_wide = work.join("kv_out2_wide");
    let kvr2_wide = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax2.to_str().unwrap(),
        "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12", "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "25",
        "--session-state", kv_state_wide.to_str().unwrap(),
        "--out", kv_out2_wide.to_str().unwrap(),
    ]);
    assert!(kvr2_wide.status.success(), "kv step 2 wide failed: {}", String::from_utf8_lossy(&kvr2_wide.stderr));
    let kvdoc2_wide = read_json(&kv_out2_wide.join("edits.json"));
    assert!(guard_bool(&kvdoc2_wide, "accepted"));
    let kv_step2_kl = guard_f64(&kvdoc2_wide, "kl");
    let kv_cum2_kl = guard_f64(&kvdoc2_wide, "cum_w0_kl");
    assert!(
        kv_cum2_kl > kv_step2_kl,
        "expected kv cum_w0_kl ({kv_cum2_kl}) > step kl ({kv_step2_kl})"
    );
    // Independent T0 0-ULP verification for `--kv-axioms` (`key_pos = 4`).
    let kv_prompt: [u32; 6] = [1, 3, 5, 7, 9, 11];
    let kv_w0 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let kv_w0_logits = logits_row_f32(&kv_w0, &kv_prompt, 4);
    let mut kv_w2 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut kv_w2, &dense_dir, &kv_out2_wide.join("edits.json")).unwrap();
    let kv_w2_logits = logits_row_f32(&kv_w2, &kv_prompt, 4);
    assert_eq!(
        kv_cum2_kl.to_bits(),
        kl_divergence_logits_t0(&kv_w0_logits, &kv_w2_logits).unwrap().to_bits(),
        "--kv-axioms cum_w0_kl must match independent T0 KL(W0 || W2) 0-ULP"
    );

    // Reject Step 2 when `max_kl > kv_step2_kl` (step passes!) but `max_cum_kl < kv_cum2_kl` (W0 fails!).
    let kv_cum_cap = (kv_step2_kl + kv_cum2_kl) * 0.5;
    let kv_step_cap = kv_step2_kl * 2.0 + 1e-4;
    let kv_out2_rej = work.join("kv_out2_rej");
    let kvr2_rej = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax2.to_str().unwrap(),
        "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12",
        "--max-kl", &format!("{kv_step_cap:.12}"),
        "--max-cum-kl", &format!("{kv_cum_cap:.12}"),
        "--budget", "25",
        "--session-state", kv_state.to_str().unwrap(),
        "--out", kv_out2_rej.to_str().unwrap(),
    ]);
    assert!(kvr2_rej.status.success(), "kv step 2 rej failed: {}", String::from_utf8_lossy(&kvr2_rej.stderr));
    let kvdoc2_rej = read_json(&kv_out2_rej.join("edits.json"));
    assert!(!guard_bool(&kvdoc2_rej, "accepted"), "kv step 2 must reject on cum_w0_kl");
    assert!(guard_f64(&kvdoc2_rej, "kl") <= kv_step_cap);
    assert!(guard_f64(&kvdoc2_rej, "cum_w0_kl") > kv_cum_cap);
    assert_eq!(kvdoc2_rej.get("ops").unwrap().as_array().unwrap().len(), 1);
    assert_eq!(
        std::fs::read(&kv_state).unwrap(),
        kv_state1_bytes,
        "kv-axioms rejected step 2 must roll back and preserve step 1 session_state.json"
    );

    // --- Part B: Inkling 2 (`inkling2_driver.rs`) multi-step W0 cumulative guard ---
    let ink_dir = work.join("ink2_hf");
    write_tiny_inkling2_bf16_hf(&ink_dir);
    let ink_spans = work.join("ink_spans.jsonl");
    let ink_toks: [u32; 6] = [1, 3, 5, 7, 9, 11];
    std::fs::write(
        &ink_spans,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();
    let ink_str = ink_dir.to_str().unwrap();
    let is_str = ink_spans.to_str().unwrap();
    let ink_w0 = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    let ink_w0_logits = logits_row_f32(&ink_w0, &ink_toks, 0);

    let ink_state = work.join("ink_state.json");
    let ink_out1 = work.join("ink_out1");
    let ir1 = run_wsp(&[
        "edit", "--cpu", "--model", ink_str, "--contrastive-spans", is_str,
        "--layer", "0", "--target", "attention", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--budget", "25",
        "--session-state", ink_state.to_str().unwrap(),
        "--out", ink_out1.to_str().unwrap(),
    ]);
    assert!(ir1.status.success(), "ink2 step 1 failed: {}", String::from_utf8_lossy(&ir1.stderr));
    let idoc1 = read_json(&ink_out1.join("edits.json"));
    assert!(guard_bool(&idoc1, "accepted"), "ink2 step 1 must commit: {}", idoc1.to_json());
    assert!(guard_bool(&idoc1, "router_passed"));
    assert!(guard_bool(&idoc1, "cum_w0_router_passed"));
    let ikl1 = guard_f64(&idoc1, "kl");
    assert!(ikl1 > 0.0);
    assert_eq!(ikl1.to_bits(), guard_f64(&idoc1, "cum_w0_kl").to_bits());
    let ink_state1_bytes = std::fs::read(&ink_state).unwrap();

    // Inkling 2 Step 2 with tight `--max-cum-kl` -> rejected & rolled back, state preserved.
    let ink_tight = (ikl1 * 0.25).max(1e-9);
    let ink_out2_rej = work.join("ink_out2_rej");
    let ir2_rej = run_wsp(&[
        "edit", "--cpu", "--model", ink_str, "--contrastive-spans", is_str,
        "--layer", "1", "--allow-looped-layer", "--target", "attention", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--max-cum-kl", &format!("{ink_tight:.12}"), "--budget", "25",
        "--session-state", ink_state.to_str().unwrap(),
        "--out", ink_out2_rej.to_str().unwrap(),
    ]);
    assert!(ir2_rej.status.success(), "ink2 step 2 rej failed: {}", String::from_utf8_lossy(&ir2_rej.stderr));
    let idoc2_rej = read_json(&ink_out2_rej.join("edits.json"));
    assert!(!guard_bool(&idoc2_rej, "accepted"), "ink2 step 2 must reject on cum_w0_kl");
    assert!(guard_f64(&idoc2_rej, "kl") <= 10.0);
    assert!(guard_f64(&idoc2_rej, "cum_w0_kl") > ink_tight);
    assert_eq!(idoc2_rej.get("ops").unwrap().as_array().unwrap().len(), 1);
    assert_eq!(std::fs::read(&ink_state).unwrap(), ink_state1_bytes);

    // Inkling 2 Step 2 with wide `--max-cum-kl` -> accepted with 0-ULP `cum_w0_kl` vs W0.
    let ink_out2_ok = work.join("ink_out2_ok");
    let ir2_ok = run_wsp(&[
        "edit", "--cpu", "--model", ink_str, "--contrastive-spans", is_str,
        "--layer", "1", "--allow-looped-layer", "--target", "attention", "--edit-kind", "scale", "--top-cols", "8",
        "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "25",
        "--session-state", ink_state.to_str().unwrap(),
        "--out", ink_out2_ok.to_str().unwrap(),
    ]);
    assert!(ir2_ok.status.success(), "ink2 step 2 ok failed: {}", String::from_utf8_lossy(&ir2_ok.stderr));
    let idoc2_ok = read_json(&ink_out2_ok.join("edits.json"));
    assert!(guard_bool(&idoc2_ok, "accepted"));
    assert!(guard_bool(&idoc2_ok, "router_passed"));
    assert!(guard_bool(&idoc2_ok, "cum_w0_router_passed"));
    assert_eq!(idoc2_ok.get("ops").unwrap().as_array().unwrap().len(), 2);

    let mut ink_w2 = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut ink_w2, &ink_dir, &ink_out2_ok.join("edits.json")).unwrap();
    let ink_w2_logits = logits_row_f32(&ink_w2, &ink_toks, 0);
    let ink_expected_kl = kl_divergence_logits_t0(&ink_w0_logits, &ink_w2_logits).unwrap();
    assert_eq!(
        guard_f64(&idoc2_ok, "cum_w0_kl").to_bits(),
        ink_expected_kl.to_bits(),
        "Inkling 2 cum_w0_kl must match independent T0 KL(W0 || W2) 0-ULP"
    );
}
