//! Deterministic integration tests for `wsp-contrastive-text-pairs` (Slice 4):
//! 1. Full-string BPE-boundary encoding (`Tokenizer::encode(..., true)`) + exact token-level LCP
//!    and 0-ULP parity between `--contrastive-pairs` (with `--no-default-protect-spans` AND with
//!    explicit `--protect-spans`) and equivalent pre-tokenized `--contrastive-spans` records.
//! 2. Bundled benign default `--protect-spans` anchor seeding when `--contrastive-pairs` omits
//!    `--protect-spans`, `--no-default-protect-spans` opt-out, and unchanged `--contrastive-spans`
//!    behavior without `--protect-spans`.
//! 3. Fail-closed CLI refusal matrix (mutual exclusions, string/distinctness parse errors,
//!    empty LCP token divergence exit 1, `domain_bucket` validation, `--min-domain-consistency`,
//!    and `--session-state` alias guard) + 5-bucket Inkling 2 `domain_bucket` consistency parity.

use super::TmpDir;
use reference::dtype::Dtype;
use rustymetal::json::{self, Json};
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::miner::{
    DEFAULT_PROTECT_TEXT_PAIRS, LabeledContrastiveSpan, parse_contrastive_text_pairs_jsonl,
    tokenize_contrastive_text_pairs, tokenize_default_protect_spans,
};
use rustymetal::wsp::{CANONICAL_DOMAIN_BUCKETS, apply_wsp_patch_file};
use rustymetal::{Array, Device};
use std::path::Path;
use std::process::{Command, Output};

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(&full).output().unwrap()
}

fn read_json(path: &Path) -> Json {
    json::parse_bytes(&std::fs::read(path).unwrap()).unwrap()
}

/// Write a ByteLevel BPE `tokenizer.json` covering all printable ASCII (`0x20..=0x7e`) plus
/// explicit cross-boundary BPE merges (`"c d"` -> `"cd"`, `"e f"` -> `"ef"`) and optional BOS
/// `TemplateProcessing` (`vocab_size == 128`).
fn write_ascii_bpe_tokenizer(dir: &Path, add_bos: bool) {
    let mut vocab = Vec::with_capacity(128);
    vocab.push("\"\\u003c|bos|\\u003e\":0".to_string());
    // GPT-2 ByteLevel byte_chars: 0x20 (' ') -> U+0120 ('Ġ'); 0x21..=0x7e -> identity.
    vocab.push("\"\\u0120\":1".to_string());
    let mut next_id = 2usize;
    for b in 0x21u8..=0x7eu8 {
        let esc = match b as char {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab.push(format!("\"{esc}\":{next_id}"));
        next_id += 1;
    }
    vocab.push(format!("\"cd\":{next_id}"));
    next_id += 1;
    vocab.push(format!("\"ef\":{next_id}"));
    next_id += 1;
    while next_id < 128 {
        vocab.push(format!("\"pad{next_id}\":{next_id}"));
        next_id += 1;
    }
    let post = if add_bos {
        r#","post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|bos|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|bos|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|bos|>":{"id":"<|bos|>","ids":[0],"tokens":["<|bos|>"]}}}"#
    } else {
        ""
    };
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":["c d","e f"]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[{{"id":0,"content":"<|bos|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}]{post}}}"#,
        vocab.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

fn write_dense_bf16_ascii(dir: &Path, add_bos: bool, seed: u64) {
    let (v, num_layers, d, f, h, hkv) = (128usize, 2usize, 16usize, 24usize, 2usize, 1usize);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_ascii_bpe_tokenizer(dir, add_bos);

    let mut s = seed;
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
    for l in 0..num_layers {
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

fn write_tiny_inkling2_bf16_ascii(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, gate_rank) = (2, 32, 128, 4);
    let cfg = format!(
        r#"{{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{{"model_type":"inkling2_loop_text","model_max_length":1024,"hidden_size":{d},"num_hidden_layers":2,"vocab_size":{vocab},"unpadded_vocab_size":{vocab},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"swa_head_dim":{hd},"swa_num_attention_heads":{h},"swa_num_key_value_heads":{hkv},"d_rel":{d_rel},"rel_extent":{rel_ext},"sliding_window_size":{swa_w},"q_bias":false,"o_bias":false,"log_scaling_n_floor":16,"log_scaling_alpha":0.1,"rms_norm_eps":1e-6,"use_value_norm_no_gamma":true,"qk_l2_clip_threshold":16.0,"rel_l2_clip_threshold":8.0,"local_layer_ids":[0],"sconv_kernel_size":{k_conv},"final_logit_softcapping":30.0,"n_layers_per_attn_res_block":1,"attn_res_normalize_values":true,"n_routed_experts":{e},"num_experts_per_tok":1,"n_shared_experts":0,"intermediate_size":{im},"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":1.0,"loop_config":{{"core_start":1,"core_end":2,"num_passes":2,"gate_rank":{gate_rank},"is_varloop":false}}}}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_ascii_bpe_tokenizer(dir, false);

    let mk_bf16 = |shape: &[usize], seed: u32| -> Array {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
                x * 0.25
            })
            .collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)
    };
    let mk_f32 = |shape: &[usize], seed: u32| -> Array {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2246822519) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
                x * 0.2
            })
            .collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap()
    };

    let p = "model.llm.";
    let mut ts: Vec<(String, Array)> = vec![
        (format!("{p}embed.weight"), mk_bf16(&[vocab, d], 1)),
        (format!("{p}embed_norm.weight"), mk_f32(&[d], 2)),
        (format!("{p}norm.weight"), mk_f32(&[d], 3)),
        (format!("{p}attn_res.output_query"), mk_f32(&[1, d], 4)),
        (format!("{p}unembed.weight"), mk_bf16(&[vocab, d], 5)),
    ];
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let seed = (i as u32 + 1) * 100;
        ts.push((format!("{lp}.attn.wq_du.weight"), mk_bf16(&[q_dim, d], seed + 1)));
        ts.push((format!("{lp}.attn.wk_dv.weight"), mk_bf16(&[kv_dim, d], seed + 2)));
        ts.push((format!("{lp}.attn.wv_dv.weight"), mk_bf16(&[kv_dim, d], seed + 3)));
        ts.push((format!("{lp}.attn.wo_ud.weight"), mk_bf16(&[d, q_dim], seed + 4)));
        ts.push((format!("{lp}.attn.gate_attn.weight"), mk_bf16(&[q_dim, d], seed + 5)));
        ts.push((format!("{lp}.attn.wr_du.weight"), mk_bf16(&[rel_dim, d], seed + 6)));
        ts.push((format!("{lp}.attn.attn_sink_proj.weight"), mk_bf16(&[h, d], seed + 7)));
        ts.push((format!("{lp}.attn.q_l2_clip.scale"), mk_f32(&[h, hd], seed + 8)));
        ts.push((format!("{lp}.attn.rel_l2_clip.scale"), mk_f32(&[h, d_rel], seed + 9)));
        ts.push((format!("{lp}.attn.rel_logits_proj.proj"), mk_f32(&[d_rel, e_layer], seed + 10)));
        if is_swa {
            ts.push((format!("{lp}.attn_norm.weight"), mk_f32(&[d], seed + 11)));
            ts.push((format!("{lp}.attn.k_sconv.weight"), mk_f32(&[kv_dim, k_conv], seed + 12)));
            ts.push((format!("{lp}.attn.v_sconv.weight"), mk_f32(&[kv_dim, k_conv], seed + 13)));
        } else {
            ts.push((format!("{lp}.q_input_norm.weight"), mk_f32(&[d], seed + 11)));
            ts.push((format!("{lp}.k_input_norm.weight"), mk_f32(&[d], seed + 12)));
            ts.push((format!("{lp}.v_input_norm.weight"), mk_f32(&[d], seed + 13)));
            ts.push((format!("{lp}.attn.k_sconv.weight_proj"), mk_bf16(&[k_conv * hkv, d], seed + 14)));
            ts.push((format!("{lp}.attn.v_sconv.weight_proj"), mk_bf16(&[k_conv * hkv, d], seed + 15)));
            ts.push((format!("{lp}.attn.k_sconv.static_w"), mk_f32(&[k_conv, kv_dim], seed + 16)));
            ts.push((format!("{lp}.attn.v_sconv.static_w"), mk_f32(&[k_conv, kv_dim], seed + 17)));
        }
        ts.push((format!("{lp}.attn_sconv.weight"), mk_f32(&[d, k_conv], seed + 18)));
        ts.push((format!("{lp}.mlp_sconv.weight"), mk_f32(&[d, k_conv], seed + 19)));
        if i > 0 {
            ts.push((format!("{p}attn_res.attn_queries.{}", i - 1), mk_f32(&[3, d], seed + 20)));
        }
        ts.push((format!("{p}attn_res.mlp_queries.{i}"), mk_f32(&[1, d], seed + 21)));
        ts.push((format!("{lp}.mlp_norm.weight"), mk_f32(&[d], seed + 22)));
        ts.push((format!("{lp}.mlp.gate.weight"), mk_bf16(&[e, d], seed + 23)));
        ts.push((format!("{lp}.mlp.experts.w13_weight"), mk_bf16(&[e, 2 * im, d], seed + 24)));
        ts.push((format!("{lp}.mlp.experts.w2_weight"), mk_bf16(&[e, d, im], seed + 25)));
    }
    ts.push((format!("{p}middle_cycle_cross_pass_queries"), mk_f32(&[2, d], 900)));
    ts.push((format!("{p}middle_cycle_cross_pass_kv_queries"), mk_f32(&[2, d], 901)));
    for (ci, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
        let base = 910 + (ci as u32) * 10;
        let cp = format!("{p}layers.1.controllers.{name}");
        ts.push((format!("{cp}.down_weight"), mk_bf16(&[gate_rank, 2 * d], base)));
        ts.push((format!("{cp}.gain_weight"), mk_bf16(&[d, gate_rank], base + 1)));
        ts.push((format!("{cp}.forget_weight"), mk_bf16(&[d, gate_rank], base + 2)));
    }
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn format_spans_jsonl(records: &[LabeledContrastiveSpan]) -> String {
    let mut out = String::new();
    for r in records {
        let pos = r.pos_tokens();
        let neg = r.neg_tokens();
        let mut fields = vec![
            ("pos_tokens".into(), Json::Array(pos.iter().map(|&t| Json::from_u64(u64::from(t))).collect())),
            ("pos_span".into(), Json::Array(vec![Json::from_u64(r.pos_span.0 as u64), Json::from_u64(r.pos_span.1 as u64)])),
            ("neg_tokens".into(), Json::Array(neg.iter().map(|&t| Json::from_u64(u64::from(t))).collect())),
            ("neg_span".into(), Json::Array(vec![Json::from_u64(r.neg_span.0 as u64), Json::from_u64(r.neg_span.1 as u64)])),
        ];
        if let Some(k) = r.kl_anchor_pos {
            fields.push(("kl_anchor_pos".into(), Json::from_u64(k as u64)));
        }
        if let Some(b) = &r.domain_bucket {
            fields.push(("domain_bucket".into(), Json::String(b.clone())));
        }
        out.push_str(&Json::Object(fields).to_json());
        out.push('\n');
    }
    out
}

fn assert_edits_zero_ulp_parity(a: &Json, b: &Json) {
    for k in [
        "ops",
        "targets",
        "applied",
        "forwards_used",
        "contrastive_records_used",
        "protect_records_used",
        "protected_directions_seeded",
        "session",
    ] {
        assert_eq!(a.get(k), b.get(k), "field {k} must match bit-identically");
    }
    let (ga, gb) = (a.get("guards").unwrap(), b.get("guards").unwrap());
    for key in ["kl", "cum_w0_kl", "base_nll_drift", "cum_w0_nll_drift"] {
        match (ga.get(key).and_then(Json::as_f64), gb.get(key).and_then(Json::as_f64)) {
            (Some(x), Some(y)) => assert_eq!(x.to_bits(), y.to_bits(), "guard {key} must match 0-ULP"),
            (None, None) => {}
            (x, y) => panic!("guard {key} presence mismatch: {x:?} vs {y:?}"),
        }
    }
    assert_eq!(ga.get("passed"), gb.get("passed"), "guards.passed must match");
}

#[test]
fn text_pairs_bpe_boundary_lcp_and_zero_ulp_parity_with_spans() {
    let tmp = TmpDir::new("text-pairs-parity");
    let model_dir = tmp.0.join("dense_bos");
    write_dense_bf16_ascii(&model_dir, true, 0x51A0_0001);
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();

    // BPE-boundary proof: `"c d"` -> `"cd"` merges across `"abc"` + `"def"`.
    // Naive separate encoding gives `[BOS, a, b, c] + [d, e, f]` (`lcp = 4`); full-string
    // `Tokenizer::encode(..., true)` gives `[BOS, a, b, cd, ef]` vs `[BOS, a, b, c, x, y, z]` (`lcp = 3`).
    let pairs_jsonl = concat!(
        r#"{"shared_prefix":"abc","positive":"def","negative":"xyz"}"#,
        "\n",
        r#"{"shared_prefix":"","positive":"alpha","negative":"omega"}"#,
        "\n",
    );
    let pairs_path = tmp.0.join("pairs.jsonl");
    std::fs::write(&pairs_path, pairs_jsonl).unwrap();

    let parsed =
        parse_contrastive_text_pairs_jsonl(pairs_jsonl, "--contrastive-pairs", &pairs_path).unwrap();
    assert_eq!(parsed.len(), 2);
    let spans = tokenize_contrastive_text_pairs(&parsed, &tok, &pairs_path).unwrap();
    assert_eq!(spans.len(), 2);

    let sep_pos = [tok.encode("abc", true).unwrap(), tok.encode("def", false).unwrap()].concat();
    assert_ne!(spans[0].pos_tokens(), sep_pos.as_slice(), "full-string BPE merge must cross boundary");
    assert_eq!(spans[0].pos_span, (3, 5));
    assert_eq!(spans[0].neg_span, (3, 7));
    assert_eq!(spans[0].kl_anchor_pos, Some(2));
    assert_eq!(spans[1].pos_span, (1, 6));
    assert_eq!(spans[1].neg_span, (1, 6));
    assert_eq!(spans[1].kl_anchor_pos, Some(0));

    // Empty `shared_prefix` WITHOUT BOS gives `lcp = 0` and `kl_anchor_pos = Some(0)`.
    let no_bos_dir = tmp.0.join("no_bos_tok");
    std::fs::create_dir_all(&no_bos_dir).unwrap();
    write_ascii_bpe_tokenizer(&no_bos_dir, false);
    let tok_no_bos = Tokenizer::from_file(no_bos_dir.join("tokenizer.json")).unwrap();
    let spans_no_bos =
        tokenize_contrastive_text_pairs(&parsed[1..], &tok_no_bos, &pairs_path).unwrap();
    assert_eq!(spans_no_bos[0].pos_span, (0, 5));
    assert_eq!(spans_no_bos[0].neg_span, (0, 5));
    assert_eq!(spans_no_bos[0].kl_anchor_pos, Some(0));

    let spans_path = tmp.0.join("spans.jsonl");
    std::fs::write(&spans_path, format_spans_jsonl(&spans)).unwrap();
    let m_s = model_dir.to_str().unwrap();

    // 1. Parity WITH `--no-default-protect-spans`.
    let out_pairs = tmp.0.join("out_pairs_noprot");
    let out_spans = tmp.0.join("out_spans_noprot");
    let r_pairs = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", pairs_path.to_str().unwrap(),
        "--no-default-protect-spans", "--layer", "0", "--budget", "40", "--max-kl", "10.0",
        "--out", out_pairs.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_pairs.status.success(), "--contrastive-pairs failed:\n{}", String::from_utf8_lossy(&r_pairs.stderr));
    let r_spans = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-spans", spans_path.to_str().unwrap(),
        "--layer", "0", "--budget", "40", "--max-kl", "10.0",
        "--out", out_spans.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_spans.status.success(), "--contrastive-spans failed:\n{}", String::from_utf8_lossy(&r_spans.stderr));
    let doc_pairs = read_json(&out_pairs.join("edits.json"));
    let doc_spans = read_json(&out_spans.join("edits.json"));
    assert_eq!(doc_pairs.get("protected_directions_seeded").and_then(Json::as_u64), Some(0));
    assert!(
        !doc_pairs.get("ops").unwrap().as_array().unwrap().is_empty(),
        "parity fixture must produce at least one accepted EditOp"
    );
    assert_edits_zero_ulp_parity(&doc_pairs, &doc_spans);

    // Replay both edits.json onto fresh W0 and verify 0-ULP weight bit-identity (and != W0).
    let m_w0 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let mut m_pairs = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let mut m_spans = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut m_pairs, &model_dir, &out_pairs.join("edits.json")).unwrap();
    apply_wsp_patch_file(&mut m_spans, &model_dir, &out_spans.join("edits.json")).unwrap();
    let down_bits = |m: &LlamaModel| -> Vec<u32> {
        match &m.layers[0].mlp {
            rustymetal::nn::FeedForward::Dense(ff) => match &ff.down {
                rustymetal::nn::Linear::Dense { w: a, .. } => {
                    a.to_vec().unwrap().iter().map(|x| x.to_bits()).collect()
                }
                _ => panic!("expected dense down_proj"),
            },
            _ => panic!("expected dense mlp"),
        }
    };
    let w_pairs_bits = down_bits(&m_pairs);
    assert_ne!(w_pairs_bits, down_bits(&m_w0), "replayed edit must mutate layer 0 down_proj");
    assert_eq!(w_pairs_bits, down_bits(&m_spans), "replayed weights must match 0-ULP");

    // 2. Parity WITH explicit `--protect-spans` on both `--contrastive-pairs` and `--contrastive-spans`.
    let prot_path = tmp.0.join("prot.jsonl");
    std::fs::write(
        &prot_path,
        r#"{"pos_tokens":[0,10,11,12,13,14],"pos_span":[2,6],"neg_tokens":[0,10,11,20,21,22],"neg_span":[2,6],"kl_anchor_pos":1}"#,
    )
    .unwrap();
    let out_p_prot = tmp.0.join("out_pairs_prot");
    let out_s_prot = tmp.0.join("out_spans_prot");
    for (flag, inp, out) in [
        ("--contrastive-pairs", &pairs_path, &out_p_prot),
        ("--contrastive-spans", &spans_path, &out_s_prot),
    ] {
        let r = run_wsp(&[
            "edit", "--model", m_s, flag, inp.to_str().unwrap(),
            "--protect-spans", prot_path.to_str().unwrap(),
            "--layer", "0", "--budget", "40", "--max-kl", "10.0",
            "--out", out.to_str().unwrap(), "--cpu",
        ]);
        assert!(r.status.success(), "{flag} + --protect-spans failed: {}", String::from_utf8_lossy(&r.stderr));
    }
    let dp = read_json(&out_p_prot.join("edits.json"));
    let ds = read_json(&out_s_prot.join("edits.json"));
    assert_eq!(dp.get("protected_directions_seeded").and_then(Json::as_u64), Some(1));
    assert_eq!(dp.get("protect_records_total").and_then(Json::as_u64), Some(1));
    assert!(
        !dp.get("ops").unwrap().as_array().unwrap().is_empty(),
        "explicit --protect-spans parity fixture must produce at least one accepted EditOp"
    );
    assert_edits_zero_ulp_parity(&dp, &ds);
}

#[test]
fn text_pairs_default_protect_spans_seeding_and_opt_out_and_spans_unchanged() {
    let tmp = TmpDir::new("text-pairs-def-prot");
    let model_dir = tmp.0.join("dense_ascii");
    write_dense_bf16_ascii(&model_dir, false, 0x51A0_0002);
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();

    let def_a = tokenize_default_protect_spans(&tok).unwrap();
    let def_b = tokenize_default_protect_spans(&tok).unwrap();
    assert_eq!(def_a, def_b);
    assert_eq!(def_a.len(), DEFAULT_PROTECT_TEXT_PAIRS.len());
    assert!(def_a.len() >= 4, "expected multiple bundled benign protect anchors");
    for rec in &def_a {
        assert!(rec.is_paired() && rec.pos_span.0 < rec.pos_span.1 && rec.neg_span.0 < rec.neg_span.1);
        assert_eq!(rec.domain_bucket, None);
    }

    let pairs_path = tmp.0.join("pairs.jsonl");
    std::fs::write(
        &pairs_path,
        "{\"shared_prefix\":\"Query: \",\"positive\":\"concise answer\",\"negative\":\"verbose filler\"}\n",
    )
    .unwrap();
    let spans = tokenize_contrastive_text_pairs(
        &parse_contrastive_text_pairs_jsonl(
            &std::fs::read_to_string(&pairs_path).unwrap(),
            "--contrastive-pairs",
            &pairs_path,
        )
        .unwrap(),
        &tok,
        &pairs_path,
    )
    .unwrap();
    let spans_path = tmp.0.join("spans.jsonl");
    std::fs::write(&spans_path, format_spans_jsonl(&spans)).unwrap();
    let m_s = model_dir.to_str().unwrap();

    // Default `--contrastive-pairs` without `--protect-spans` seeds bundled anchors automatically.
    let out_def = tmp.0.join("out_def");
    let r_def = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", pairs_path.to_str().unwrap(),
        "--layer", "0", "--budget", "40", "--max-kl", "10.0",
        "--out", out_def.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_def.status.success(), "default protect run failed: {}", String::from_utf8_lossy(&r_def.stderr));
    let doc_def = read_json(&out_def.join("edits.json"));
    assert_eq!(
        doc_def.get("protect_records_total").and_then(Json::as_u64),
        Some(DEFAULT_PROTECT_TEXT_PAIRS.len() as u64)
    );
    assert!(doc_def.get("protect_records_used").and_then(Json::as_u64).unwrap_or(0) > 0);
    assert_eq!(doc_def.get("protected_directions_seeded").and_then(Json::as_u64), Some(1));

    // `--no-default-protect-spans` opts out cleanly.
    let out_no = tmp.0.join("out_no");
    let r_no = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", pairs_path.to_str().unwrap(),
        "--no-default-protect-spans", "--layer", "0", "--budget", "40", "--max-kl", "10.0",
        "--out", out_no.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_no.status.success());
    let doc_no = read_json(&out_no.join("edits.json"));
    assert_eq!(doc_no.get("protect_records_total").and_then(Json::as_u64), Some(0));
    assert_eq!(doc_no.get("protected_directions_seeded").and_then(Json::as_u64), Some(0));

    // Existing `--contrastive-spans` without `--protect-spans` stays unchanged (0 default protect).
    let out_sp = tmp.0.join("out_sp");
    let r_sp = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-spans", spans_path.to_str().unwrap(),
        "--layer", "0", "--budget", "40", "--max-kl", "10.0",
        "--out", out_sp.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_sp.status.success());
    let doc_sp = read_json(&out_sp.join("edits.json"));
    assert_eq!(doc_sp.get("protect_records_total").and_then(Json::as_u64), Some(0));
    assert_eq!(doc_sp.get("protected_directions_seeded").and_then(Json::as_u64), Some(0));
}

#[test]
fn text_pairs_cli_refusals_lcp_empty_divergence_and_domain_buckets() {
    let tmp = TmpDir::new("text-pairs-refusals");
    let model_dir = tmp.0.join("dense_ascii");
    write_dense_bf16_ascii(&model_dir, false, 0x51A0_0003);
    let m_s = model_dir.to_str().unwrap();

    let dummy_spans = tmp.0.join("dummy_spans.jsonl");
    std::fs::write(&dummy_spans, "{\"prompt_tokens\":[2,3,4,5,6,7],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n").unwrap();
    let dummy_pairs = tmp.0.join("dummy_pairs.jsonl");
    std::fs::write(&dummy_pairs, "{\"shared_prefix\":\"hi \",\"positive\":\"yes\",\"negative\":\"no\"}\n").unwrap();
    let dummy_cov = tmp.0.join("dummy.cov");
    let dummy_kv = tmp.0.join("dummy_kv.jsonl");
    std::fs::write(&dummy_kv, "{}\n").unwrap();

    // 1. Mutual exclusion exit 2 (verbatim pinned strings).
    let r_m1 = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-spans", dummy_spans.to_str().unwrap(),
        "--contrastive-pairs", dummy_pairs.to_str().unwrap(),
    ]);
    assert_eq!(r_m1.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_m1.stderr)
        .contains("--contrastive-spans and --contrastive-pairs are mutually exclusive"));

    let r_m2 = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", dummy_pairs.to_str().unwrap(),
        "--kv-axioms", dummy_kv.to_str().unwrap(), "--load-cov", dummy_cov.to_str().unwrap(),
    ]);
    assert_eq!(r_m2.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_m2.stderr)
        .contains("--contrastive-pairs and --kv-axioms are mutually exclusive"));

    // 2. Pre-load string/distinctness parse refusals (exit 2, verbatim pinned string).
    for (tag, bad_line) in [
        ("non_str_prefix", r#"{"shared_prefix":123,"positive":"a","negative":"b"}"#),
        ("empty_pos", r#"{"shared_prefix":"x","positive":"","negative":"b"}"#),
        ("empty_neg", r#"{"shared_prefix":"x","positive":"a","negative":""}"#),
        ("identical_pos_neg", r#"{"shared_prefix":"x","positive":"same","negative":"same"}"#),
    ] {
        let bad_p = tmp.0.join(format!("bad_{tag}.jsonl"));
        std::fs::write(&bad_p, format!("{bad_line}\n")).unwrap();
        let r = run_wsp(&["edit", "--model", m_s, "--contrastive-pairs", bad_p.to_str().unwrap(), "--cpu"]);
        assert_eq!(r.status.code(), Some(2), "{tag} must exit 2");
        let want = format!(
            "--contrastive-pairs {} line 1: shared_prefix must be a string and positive/negative must be distinct non-empty strings",
            bad_p.display()
        );
        let stderr = String::from_utf8_lossy(&r.stderr);
        assert!(stderr.contains(&want), "{tag}: expected {want:?}, got {stderr}");
    }

    // 3. `domain_bucket` parse & consistency refusals (exit 2).
    let bad_bucket = tmp.0.join("bad_bucket.jsonl");
    std::fs::write(
        &bad_bucket,
        "{\"shared_prefix\":\"a\",\"positive\":\"b\",\"negative\":\"c\",\"domain_bucket\":\"   \"}\n",
    )
    .unwrap();
    let r_bb = run_wsp(&["edit", "--model", m_s, "--contrastive-pairs", bad_bucket.to_str().unwrap(), "--cpu"]);
    assert_eq!(r_bb.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_bb.stderr).contains(&format!(
        "--contrastive-pairs {} line 1: domain_bucket must be a non-empty string",
        bad_bucket.display()
    )));

    let mixed_bucket = tmp.0.join("mixed_bucket.jsonl");
    std::fs::write(
        &mixed_bucket,
        concat!(
            r#"{"shared_prefix":"a","positive":"b","negative":"c","domain_bucket":"cli_devops"}"#, "\n",
            r#"{"shared_prefix":"a","positive":"b","negative":"c"}"#, "\n"
        ),
    )
    .unwrap();
    let r_mb = run_wsp(&["edit", "--model", m_s, "--contrastive-pairs", mixed_bucket.to_str().unwrap(), "--cpu"]);
    assert_eq!(r_mb.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_mb.stderr)
        .contains("wsp edit: domain_bucket must be set on every record or on none"));

    let r_mdc = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", dummy_pairs.to_str().unwrap(),
        "--min-domain-consistency", "0.8", "--cpu",
    ]);
    assert_eq!(r_mdc.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_mdc.stderr)
        .contains("--min-domain-consistency requires domain_bucket on contrastive records"));

    // `--session-state` aliasing `--contrastive-pairs` refused at exit 2.
    let r_alias = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", dummy_pairs.to_str().unwrap(),
        "--session-state", dummy_pairs.to_str().unwrap(), "--cpu",
    ]);
    assert_eq!(r_alias.status.code(), Some(2));

    // 4. Post-load empty token divergence after LCP (exit 1, verbatim pinned string).
    // Record 0 valid; record 1 has `positive="d"` (`"abcd"` -> `[a, b, cd]`, len 3) vs
    // `negative="dg"` (`"abcdg"` -> `[a, b, cd, g]`, len 4), so `lcp = 3 == pos_len`.
    let lcp_fail = tmp.0.join("lcp_fail.jsonl");
    std::fs::write(
        &lcp_fail,
        concat!(
            r#"{"shared_prefix":"ab","positive":"xy","negative":"zw"}"#, "\n",
            r#"{"shared_prefix":"abc","positive":"d","negative":"dg"}"#, "\n"
        ),
    )
    .unwrap();
    let r_lcp = run_wsp(&["edit", "--model", m_s, "--contrastive-pairs", lcp_fail.to_str().unwrap(), "--cpu"]);
    assert_eq!(r_lcp.status.code(), Some(1), "empty LCP divergence must exit 1");
    let want_lcp = format!(
        "--contrastive-pairs {} record 1: empty token divergence after LCP (pos_len=3, neg_len=4, lcp=3)",
        lcp_fail.display()
    );
    let stderr_lcp = String::from_utf8_lossy(&r_lcp.stderr);
    assert!(stderr_lcp.contains(&want_lcp), "expected {want_lcp:?}, got {stderr_lcp}");

    // 5. 5-bucket `domain_bucket` consistency: refused on non-Inkling2, succeeds with 0-ULP parity on Inkling 2!
    let pairs_5 = tmp.0.join("pairs_5.jsonl");
    let mut lines = String::new();
    for (i, b) in CANONICAL_DOMAIN_BUCKETS.iter().enumerate() {
        lines.push_str(&format!(
            "{{\"shared_prefix\":\"task {i}: \",\"positive\":\"answer {i}\",\"negative\":\"wrong {i}\",\"domain_bucket\":\"{b}\"}}\n"
        ));
    }
    std::fs::write(&pairs_5, &lines).unwrap();

    let r_non_ink = run_wsp(&[
        "edit", "--model", m_s, "--contrastive-pairs", pairs_5.to_str().unwrap(),
        "--no-default-protect-spans", "--cpu",
    ]);
    assert_eq!(r_non_ink.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r_non_ink.stderr)
        .contains("domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models"));

    let ink_dir = tmp.0.join("ink2_bf16");
    write_tiny_inkling2_bf16_ascii(&ink_dir);
    let ink_tok = Tokenizer::from_file(ink_dir.join("tokenizer.json")).unwrap();
    let ink_spans = tokenize_contrastive_text_pairs(
        &parse_contrastive_text_pairs_jsonl(&lines, "--contrastive-pairs", &pairs_5).unwrap(),
        &ink_tok,
        &pairs_5,
    )
    .unwrap();
    let ink_spans_path = tmp.0.join("ink_spans_5.jsonl");
    std::fs::write(&ink_spans_path, format_spans_jsonl(&ink_spans)).unwrap();

    let out_ink_p = tmp.0.join("out_ink_pairs");
    let out_ink_s = tmp.0.join("out_ink_spans");
    let ink_s = ink_dir.to_str().unwrap();
    let r_ip = run_wsp(&[
        "edit", "--model", ink_s, "--contrastive-pairs", pairs_5.to_str().unwrap(),
        "--no-default-protect-spans", "--target", "attention", "--layer", "1", "--allow-looped-layer",
        "--min-domain-consistency", "0.0", "--budget", "60", "--max-kl", "10.0",
        "--out", out_ink_p.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_ip.status.success(), "Inkling 2 --contrastive-pairs failed: {}", String::from_utf8_lossy(&r_ip.stderr));
    let r_is = run_wsp(&[
        "edit", "--model", ink_s, "--contrastive-spans", ink_spans_path.to_str().unwrap(),
        "--target", "attention", "--layer", "1", "--allow-looped-layer",
        "--min-domain-consistency", "0.0", "--budget", "60", "--max-kl", "10.0",
        "--out", out_ink_s.to_str().unwrap(), "--cpu",
    ]);
    assert!(r_is.status.success(), "Inkling 2 --contrastive-spans failed: {}", String::from_utf8_lossy(&r_is.stderr));
    let doc_ip = read_json(&out_ink_p.join("edits.json"));
    let doc_is = read_json(&out_ink_s.join("edits.json"));
    assert_eq!(doc_ip.get("contrastive_records_used").and_then(Json::as_u64), Some(5));
    let buckets_json: Vec<&str> = doc_ip
        .get("domain_buckets_evaluated")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(buckets_json, CANONICAL_DOMAIN_BUCKETS.to_vec());
    assert_edits_zero_ulp_parity(&doc_ip, &doc_is);
}
