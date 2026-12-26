//! `hf_to_gguf` NemoChonk streaming + `0-ULP` `qscale_weight` guard + `lossless_outtype`,
//! `gguf_quantize/plan.rs` 4 fixes, Tekken `#30787` combining marks & HF regex, and
//! `SamplingArch::NemoChonk` preset tests.

use crate::{Rng, TinyNcSpec, build_tiny_nemochonk_gguf, inner_msg};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::gguf_quantize::{QuantType, plan};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir, lossless_outtype};
use rustymetal::json;
use rustymetal::random::SamplerChainParams;
use rustymetal::serve::{ResolvedSamplingConfig, SamplingArch, SamplingContext, SamplingDefaults};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype};

fn gpt2_byte_to_char(b: u8) -> char {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    if bs.contains(&b) {
        return char::from(b);
    }
    let mut extra = 0u32;
    for byte in 0u8..=255 {
        if !bs.contains(&byte) {
            if byte == b {
                return char::from_u32(256 + extra).unwrap();
            }
            extra += 1;
        }
    }
    unreachable!()
}

fn gpt2_encode_str(s: &str) -> String {
    s.as_bytes().iter().map(|&b| gpt2_byte_to_char(b)).collect()
}

fn tekken_tokenizer_json() -> String {
    // 0=<unk>, 1=<s>, 2=</s>, 3..=258 = all 256 GPT-2 ByteLevel bytes, 259 = "e\u{0301}", 260 = "\u{0301}", 261 = "!\u{0301}"
    let mut vocab: Vec<(String, json::Json)> = vec![
        ("<unk>".into(), json::Json::from_u64(0)),
        ("<s>".into(), json::Json::from_u64(1)),
        ("</s>".into(), json::Json::from_u64(2)),
    ];
    for b in 0u8..=255 {
        vocab.push((gpt2_byte_to_char(b).to_string(), json::Json::from_u64(3 + u64::from(b))));
    }
    let e_acute = gpt2_encode_str("e\u{0301}");
    let acute = gpt2_encode_str("\u{0301}");
    let bang_acute = gpt2_encode_str("!\u{0301}");
    vocab.push((e_acute, json::Json::from_u64(259)));
    vocab.push((acute.clone(), json::Json::from_u64(260)));
    vocab.push((bang_acute, json::Json::from_u64(261)));
    let cc = gpt2_byte_to_char(0xCC).to_string();
    let b81 = gpt2_byte_to_char(0x81).to_string();
    let merges = vec![
        json::Json::String(format!("{cc} {b81}")),
        json::Json::String(format!("e {acute}")),
        json::Json::String(format!("! {acute}")),
    ];
    let root = json::Json::Object(vec![
        ("normalizer".into(), json::Json::Null),
        (
            "pre_tokenizer".into(),
            json::Json::Object(vec![
                ("type".into(), json::Json::String("Sequence".into())),
                (
                    "pretokenizers".into(),
                    json::Json::Array(vec![
                        json::Json::Object(vec![
                            ("type".into(), json::Json::String("Split".into())),
                            (
                                "pattern".into(),
                                json::Json::Object(vec![(
                                    "Regex".into(),
                                    json::Json::String(
                                        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
                                    ),
                                )]),
                            ),
                            ("behavior".into(), json::Json::String("Isolated".into())),
                            ("invert".into(), json::Json::Bool(false)),
                        ]),
                        json::Json::Object(vec![
                            ("type".into(), json::Json::String("ByteLevel".into())),
                            ("add_prefix_space".into(), json::Json::Bool(false)),
                            ("trim_offsets".into(), json::Json::Bool(false)),
                            ("use_regex".into(), json::Json::Bool(false)),
                        ]),
                    ]),
                ),
            ]),
        ),
        (
            "decoder".into(),
            json::Json::Object(vec![("type".into(), json::Json::String("ByteLevel".into()))]),
        ),
        (
            "model".into(),
            json::Json::Object(vec![
                ("type".into(), json::Json::String("BPE".into())),
                ("vocab".into(), json::Json::Object(vocab)),
                ("merges".into(), json::Json::Array(merges)),
            ]),
        ),
        (
            "added_tokens".into(),
            json::Json::Array(vec![
                json::Json::Object(vec![
                    ("id".into(), json::Json::from_u64(1)),
                    ("content".into(), json::Json::String("<s>".into())),
                    ("special".into(), json::Json::Bool(true)),
                ]),
                json::Json::Object(vec![
                    ("id".into(), json::Json::from_u64(2)),
                    ("content".into(), json::Json::String("</s>".into())),
                    ("special".into(), json::Json::Bool(true)),
                ]),
            ]),
        ),
    ]);
    root.to_json()
}

fn write_raw_safetensors(path: &std::path::Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = Vec::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let begin = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let entry = vec![
            ("dtype".to_string(), json::Json::String((*dtype).into())),
            (
                "shape".to_string(),
                json::Json::Array(shape.iter().map(|&d| json::Json::from_u64(d as u64)).collect()),
            ),
            (
                "data_offsets".to_string(),
                json::Json::Array(vec![json::Json::from_u64(begin as u64), json::Json::from_u64(end as u64)]),
            ),
        ];
        header.push(((*name).to_string(), json::Json::Object(entry)));
    }
    let mut h = json::Json::Object(header).to_json().into_bytes();
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h.len() + data.len());
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

#[test]
fn hf_to_gguf_nemochonk_0ulp_qscale_skip_reorder_and_streaming() {
    let dir = crate::tmp_path::TmpPath::dir("nemochonk-hf", "src");
    let out_gguf = crate::tmp_path::TmpPath::new("nemochonk-hf-out", "gguf");

    // 2 trunk blocks: "M*E" -> block 0 = GDP-only, block 1 = MQA + MoE (3 sublayers: 0=M, 1=*, 2=E).
    let (d, vocab, h_mqa, hd_mqa, gdp_h, gdp_dk, gdp_dv, dsa_h, dsa_d, n_exp, latent, ff_exp) =
        (64usize, 262, 2, 8, 2, 8, 4, 2, 4, 4, 256, 256);
    let cfg_json = format!(
        r#"{{
          "model_type": "nemotron_shortcut",
          "architectures": ["NemotronShortcutForCausalLM"],
          "dim": {d}, "vocab_size": {vocab}, "max_position_embeddings": 1024,
          "n_heads": {h_mqa}, "n_kv_heads": 1, "head_dim": {hd_mqa}, "norm_eps": 1e-5,
          "hybrid_layer_pattern": "M*E",
          "squared_relu_tanh_clamp_scale": 16.0,
          "gdp": {{"n_qk_heads": {gdp_h}, "n_v_heads": {gdp_h}, "qk_head_dim": {gdp_dk}, "v_head_dim": {gdp_dv}, "conv_kernel_size": 4, "num_householder": 3}},
          "dsa": {{"n_heads": {dsa_h}, "head_dim": {dsa_d}, "topk": 4, "norm_eps": 1e-6}},
          "moe": {{"num_experts": {n_exp}, "num_experts_per_tok": 2, "num_shared_experts": 1, "expert_hidden_dim": {ff_exp}, "expert_latent_dim": {latent}, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"}},
          "residual": {{"wide_residual": {{"num_residuals": 3, "retention": {{"max_forget": 0.1}}}}}},
          "quantization_config": {{"quant_method": "fp8"}}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tekken_tokenizer_json()).unwrap();

    let mut rng = Rng::new(0xBEEF_1234);
    let bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes())
            .collect()
    };
    let f32b = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let emb_raw = bf16(&rng.vec(vocab * d, 0.2));
    ts.push(("tok_embeddings.weight".into(), "BF16", vec![vocab, d], emb_raw.clone()));
    ts.push(("norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("output.weight".into(), "BF16", vec![vocab, d], bf16(&rng.vec(vocab * d, 0.2))));
    ts.push(("wide_residual_readout.read_logit".into(), "BF16", vec![3], bf16(&[0.0, 0.5, -0.5])));

    // Block 0 (sublayer 0): GDP-3 with distinctive wk rows so we can verify [H,3,D] -> [3,H,D] reorder.
    ts.push(("layers.0.attention_norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("layers.0.attention_connection.reader.read_logit".into(), "BF16", vec![3], bf16(&[0.0, 0.0, 0.0])));
    ts.push(("layers.0.attention_connection.writer.write_logit".into(), "BF16", vec![3], bf16(&[0.0, 0.0, 0.0])));
    ts.push(("layers.0.attention_connection.writer.discount.retention_logit".into(), "BF16", vec![3], bf16(&[0.0, 0.0, 0.0])));
    ts.push(("layers.0.attention.wq.weight".into(), "BF16", vec![gdp_h * gdp_dk, d], bf16(&rng.vec(gdp_h * gdp_dk * d, 0.15))));
    // wk: 48 rows = H(2) * R(3) * Dk(8); tag row index r in col 0.
    let mut wk_vals = vec![0.0f32; 3 * gdp_h * gdp_dk * d];
    for row in 0..(3 * gdp_h * gdp_dk) {
        wk_vals[row * d] = (row + 1) as f32;
    }
    ts.push(("layers.0.attention.wk.weight".into(), "BF16", vec![3 * gdp_h * gdp_dk, d], bf16(&wk_vals)));
    ts.push(("layers.0.attention.wv.weight".into(), "BF16", vec![3 * gdp_h * gdp_dv, d], bf16(&rng.vec(3 * gdp_h * gdp_dv * d, 0.15))));
    ts.push(("layers.0.attention.wo_gate.weight".into(), "BF16", vec![gdp_h * gdp_dv, d], bf16(&rng.vec(gdp_h * gdp_dv * d, 0.15))));
    ts.push(("layers.0.attention.wo.weight".into(), "BF16", vec![d, gdp_h * gdp_dv], bf16(&rng.vec(d * gdp_h * gdp_dv, 0.15))));
    ts.push(("layers.0.attention.w_decay.weight".into(), "BF16", vec![gdp_h, d], bf16(&rng.vec(gdp_h * d, 0.15))));
    ts.push(("layers.0.attention.w_beta.weight".into(), "BF16", vec![3 * gdp_h, d], bf16(&rng.vec(3 * gdp_h * d, 0.15))));
    ts.push(("layers.0.attention.decay.A_log".into(), "BF16", vec![gdp_h], bf16(&[0.0, 0.0])));
    ts.push(("layers.0.attention.decay.dt_bias".into(), "BF16", vec![gdp_h], bf16(&[-0.1, 0.1])));
    ts.push(("layers.0.attention.o_norm.weight".into(), "BF16", vec![gdp_h * gdp_dv], bf16(&rng.pos_vec(gdp_h * gdp_dv, 0.9, 0.1))));
    // Use PyTorch 3-D [C, 1, K] on q_conv1d alongside 2-D [C, K] on k/v_conv1d to exercise both shapes.
    ts.push(("layers.0.attention.q_conv1d.weight".into(), "BF16", vec![gdp_h * gdp_dk, 1, 4], bf16(&vec![1.0; gdp_h * gdp_dk * 4])));
    ts.push(("layers.0.attention.k_conv1d.weight".into(), "BF16", vec![3 * gdp_h * gdp_dk, 4], bf16(&vec![2.0; 3 * gdp_h * gdp_dk * 4])));
    ts.push(("layers.0.attention.v_conv1d.weight".into(), "BF16", vec![3 * gdp_h * gdp_dv, 4], bf16(&vec![3.0; 3 * gdp_h * gdp_dv * 4])));

    // Block 1 (sublayer 1 = MQA, sublayer 2 = MoE) + paired F32 qscale_weight (~2^-12) that MUST be skipped 0-ULP!
    let wq1_vals = rng.vec(h_mqa * hd_mqa * d, 0.25);
    let wq1_raw = bf16(&wq1_vals);
    ts.push(("layers.1.attention_norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("layers.1.attention_connection.reader.read_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.1.attention_connection.writer.write_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.1.attention_connection.writer.discount.retention_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.1.attention.wq.weight".into(), "BF16", vec![h_mqa * hd_mqa, d], wq1_raw.clone()));
    ts.push(("layers.1.attention.wq.qscale_weight".into(), "F32", vec![h_mqa * hd_mqa, 1], f32b(&vec![1.0 / 4096.0; h_mqa * hd_mqa])));
    ts.push(("layers.1.attention.wk.weight".into(), "BF16", vec![hd_mqa, d], bf16(&rng.vec(hd_mqa * d, 0.15))));
    ts.push(("layers.1.attention.wv.weight".into(), "BF16", vec![hd_mqa, d], bf16(&rng.vec(hd_mqa * d, 0.15))));
    ts.push(("layers.1.attention.wo.weight".into(), "BF16", vec![d, h_mqa * hd_mqa], bf16(&rng.vec(d * h_mqa * hd_mqa, 0.15))));
    ts.push(("layers.1.attention.indexer.q_input_norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("layers.1.attention.indexer.q_input_norm.bias".into(), "BF16", vec![d], bf16(&vec![0.0; d])));
    ts.push(("layers.1.attention.indexer.k_norm.weight".into(), "BF16", vec![dsa_d], bf16(&rng.pos_vec(dsa_d, 0.9, 0.1))));
    ts.push(("layers.1.attention.indexer.k_norm.bias".into(), "BF16", vec![dsa_d], bf16(&vec![0.0; dsa_d])));
    ts.push(("layers.1.attention.indexer.wq_b.weight".into(), "BF16", vec![dsa_h * dsa_d, d], bf16(&rng.vec(dsa_h * dsa_d * d, 0.15))));
    ts.push(("layers.1.attention.indexer.wk.weight".into(), "BF16", vec![dsa_d, d], bf16(&rng.vec(dsa_d * d, 0.15))));
    ts.push(("layers.1.attention.indexer.weights_proj.weight".into(), "BF16", vec![dsa_h, d], bf16(&rng.vec(dsa_h * d, 0.15))));

    ts.push(("layers.2.ffn_norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("layers.2.ffn_connection.reader.read_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.2.ffn_connection.writer.write_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.2.ffn_connection.writer.discount.retention_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.2.shortcut_moe_reader.read_logit".into(), "BF16", vec![3], bf16(&[0.0; 3])));
    ts.push(("layers.2.shortcut_moe_pre_norm.weight".into(), "BF16", vec![d], bf16(&rng.pos_vec(d, 0.9, 0.1))));
    ts.push(("layers.2.routed_expert_norm.weight".into(), "BF16", vec![latent], bf16(&rng.pos_vec(latent, 0.9, 0.1))));
    ts.push(("layers.2.gate.weight".into(), "BF16", vec![n_exp, d], bf16(&rng.vec(n_exp * d, 0.15))));
    ts.push(("layers.2.router_biases".into(), "F32", vec![n_exp], f32b(&rng.vec(n_exp, 0.05))));
    ts.push(("layers.2.routed_expert_down_proj.weight".into(), "BF16", vec![latent, d], bf16(&rng.vec(latent * d, 0.15))));
    ts.push(("layers.2.routed_expert_up_proj.weight".into(), "BF16", vec![d, latent], bf16(&rng.vec(d * latent, 0.15))));
    ts.push(("layers.2.shared_experts.w1.weight".into(), "BF16", vec![ff_exp, d], bf16(&rng.vec(ff_exp * d, 0.15))));
    ts.push(("layers.2.shared_experts.w2.weight".into(), "BF16", vec![d, ff_exp], bf16(&rng.vec(d * ff_exp, 0.15))));
    for e in 0..n_exp {
        ts.push((format!("layers.2.experts.{e}.w1.weight"), "BF16", vec![ff_exp, latent], bf16(&rng.vec(ff_exp * latent, 0.15))));
        ts.push((format!("layers.2.experts.{e}.w2.weight"), "BF16", vec![latent, ff_exp], bf16(&rng.vec(latent * ff_exp, 0.15))));
    }

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_raw_safetensors(&dir.join("model.safetensors"), &refs);

    // 1. lossless_outtype must return BF16 (skipping F32 qscale_weight; 0 mmap).
    assert_eq!(lossless_outtype(&dir).unwrap(), GgmlType::BF16);

    // 2. Convert HF -> GGUF via streaming FileExt::read_exact_at + chunked GgufWriter.
    let planned = convert_hf_dir(&dir, &out_gguf, &ConvertOptions::new(GgmlType::BF16)).unwrap();
    assert!(planned.iter().any(|t| t.name == "blk.1.ffn_up_exps.weight"));
    assert!(!planned.iter().any(|t| t.name.contains("qscale")));
    let wq_b_plan = planned.iter().find(|t| t.name == "blk.1.indexer.attn_q_b.weight").unwrap();
    assert_eq!(wq_b_plan.ty, GgmlType::F32, "indexer.attn_q_b.weight must be forced to F32");

    // 3. Verify 0-ULP BF16 trunk copy (NOT multiplied by qscale_weight), [H,3,D]->[3,H,D] reorder,
    //    ssm_a = -exp(0) = -1.0, wide-residual diagonal mix = 1 - 0.1*0.5 = 0.95, and E2E forward!
    let g = Gguf::open(&out_gguf, Device::Cpu).unwrap();
    let got_wq1 = g.array("blk.1.attn_q.weight").unwrap().to_bits().unwrap();
    let want_wq1: Vec<u32> = wq1_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u32::from(u16::from_le_bytes(*b)))
        .collect();
    assert_eq!(got_wq1, want_wq1, "BF16 weight must be 0-ULP identical (never multiplied by qscale_weight)");

    let got_wk0 = g.array("blk.0.attn_k.weight").unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    // After [H=2, R=3, Dk=8] -> [R=3, H=2, Dk=8], step=0 head=1 dk=0 comes from src row (1*3 + 0)*8 = 24 -> value 25.0.
    assert_eq!(got_wk0[gdp_dk * d], 25.0, "wk must reorder [H,3,D] -> [3,H,D]");
    let ssm_a = g.array("blk.0.ssm_a.weight").unwrap().to_vec().unwrap();
    assert_eq!(ssm_a, vec![-1.0f32, -1.0]);
    let mix = g.array("blk.0.hc_attn_mix.weight").unwrap().to_vec().unwrap();
    assert_eq!(mix[0], 0.95);
    assert_eq!(mix[1], 0.0);

    use rustymetal::gguf_quantize::{HfSource, QuantSource};
    let source = HfSource::open(&dir, &ConvertOptions::new(GgmlType::BF16)).unwrap();
    for (i, t) in source.tensors().iter().enumerate() {
        let mut read = Vec::new();
        let mut slabs = 0;
        source.visit_tensor_slabs(i, 3, &mut |raw| {
            if t.dims.len() == 3 {
                assert!(raw.len() <= 3 * t.row_bytes());
            }
            slabs += 1;
            read.extend_from_slice(raw);
            Ok(())
        }).unwrap();
        assert_eq!(read, g.raw_bytes(&t.name).unwrap(), "slab parity on {}", t.name);
        if t.dims.len() == 3 {
            assert!(slabs > 1);
        }
    }

    use rustymetal::gguf_quantize::{QuantType, QuantizeOptions, quantize, quantize_gguf};
    let q_hf = crate::tmp_path::TmpPath::new("nemochonk-nvfp4-hf", "gguf");
    let q_disk = crate::tmp_path::TmpPath::new("nemochonk-nvfp4-disk", "gguf");
    let one = QuantizeOptions { threads: 1, ..Default::default() };
    let four = QuantizeOptions { threads: 4, ..Default::default() };
    let r = quantize(&source, &q_hf, QuantType::NVFP4, &four).unwrap();
    assert!(r.iter().any(|t| t.name == "blk.1.ffn_up_exps.weight" && t.to == GgmlType::NVFP4));
    assert_eq!(r, quantize_gguf(&out_gguf, &q_disk, QuantType::NVFP4, &one).unwrap());
    assert_eq!(std::fs::read(&q_hf).unwrap(), std::fs::read(&q_disk).unwrap());
    for (qt, ty) in [(QuantType::TQ1_0, GgmlType::TQ1_0), (QuantType::TQ2_0, GgmlType::TQ2_0)] {
        let rt = quantize(&source, &q_hf, qt, &four).unwrap();
        assert!(rt.iter().any(|t| t.name == "blk.1.ffn_up_exps.weight" && t.to == ty));
        assert_eq!(rt, quantize_gguf(&out_gguf, &q_disk, qt, &one).unwrap());
        assert_eq!(std::fs::read(&q_hf).unwrap(), std::fs::read(&q_disk).unwrap());
    }

    // Load converted GGUF on both CPU & GPU and verify 0-ULP parity!
    let mc = g.load_model().unwrap();
    let mg = Gguf::open(&out_gguf, Device::Gpu).unwrap().load_model().unwrap();
    let mut cc = mc.new_cache();
    let mut cg = mg.new_cache();
    let lc = mc.forward(&[1, 3, 5, 7, 9], &mut cc, false).unwrap().to_bits().unwrap();
    let lg = mg.forward(&[1, 3, 5, 7, 9], &mut cg, false).unwrap().to_bits().unwrap();
    assert_eq!(lg, lc, "HF-converted NemoChonk GGUF must match 0-ULP GPU == CPU");
    use rustymetal::prune::reap_collect::{ReapCollectOptions, collect_reap_model};
    let reap = collect_reap_model(&mc, &[1, 3, 5, 7, 9], &ReapCollectOptions::default()).unwrap();
    assert!(reap.criterion_meta.nemotron_h_latent_norm);
    assert!(reap.blocks[0].is_none());
    let moe = reap.blocks[1].as_ref().unwrap();
    assert_eq!(moe.token_passes, 5);
    assert_eq!(moe.fire.iter().sum::<u64>(), 10);
}

#[test]
fn hf_to_gguf_refuses_fitq_f8_orphan_qscale_and_consolidated() {
    let opts = ConvertOptions::new(GgmlType::BF16);
    let out = crate::tmp_path::TmpPath::new("nemochonk-bad-out", "gguf");

    // 1. FITQ container refused verbatim.
    let fitq_dir = crate::tmp_path::TmpPath::dir("nemochonk-fitq", "d");
    std::fs::write(fitq_dir.join("model.fitq"), b"fitq").unwrap();
    assert_eq!(
        inner_msg(convert_hf_dir(&fitq_dir, &out, &opts).unwrap_err()),
        "HF conversion: FITQ container format is not supported; use standard HF Safetensors or llama.cpp PR #35028 GGUF"
    );

    // 2. consolidated-*.safetensors refused.
    let cons_dir = crate::tmp_path::TmpPath::dir("nemochonk-cons", "d");
    std::fs::write(cons_dir.join("consolidated-00001-of-00001.safetensors"), b"").unwrap();
    assert!(inner_msg(convert_hf_dir(&cons_dir, &out, &opts).unwrap_err()).contains("consolidated-*.safetensors"));

    // 3. Orphan qscale_weight refused verbatim.
    let orph_dir = crate::tmp_path::TmpPath::dir("nemochonk-orphan", "d");
    std::fs::write(
        orph_dir.join("config.json"),
        r#"{"model_type":"nemochonk","dim":16,"vocab_size":32,"n_heads":2,"n_kv_heads":1,"head_dim":8,"hybrid_layer_pattern":"M","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":8,"v_head_dim":4,"conv_kernel_size":4,"num_householder":3},"dsa":{"n_heads":2,"head_dim":4,"topk":4},"moe":{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":16,"expert_latent_dim":8}}"#,
    )
    .unwrap();
    write_raw_safetensors(
        &orph_dir.join("model.safetensors"),
        &[("layers.0.attention.wq.qscale_weight", "F32", vec![4], vec![0u8; 16])],
    );
    assert_eq!(
        inner_msg(convert_hf_dir(&orph_dir, &out, &opts).unwrap_err()),
        "HF conversion: orphan qscale_weight \"layers.0.attention.wq.qscale_weight\" without float sibling weight"
    );

    // 4. F8_E4M3 tensor refused verbatim.
    let f8_dir = crate::tmp_path::TmpPath::dir("nemochonk-f8", "d");
    std::fs::write(
        f8_dir.join("config.json"),
        r#"{"model_type":"nemochonk","dim":16,"vocab_size":32,"n_heads":2,"n_kv_heads":1,"head_dim":8,"hybrid_layer_pattern":"M","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":8,"v_head_dim":4,"conv_kernel_size":4,"num_householder":3},"dsa":{"n_heads":2,"head_dim":4,"topk":4},"moe":{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":16,"expert_latent_dim":8}}"#,
    )
    .unwrap();
    write_raw_safetensors(
        &f8_dir.join("model.safetensors"),
        &[("layers.0.attention.wq.weight", "F8_E4M3", vec![4, 4], vec![0u8; 16])],
    );
    assert_eq!(
        inner_msg(convert_hf_dir(&f8_dir, &out, &opts).unwrap_err()),
        "HF conversion: tensor \"layers.0.attention.wq.weight\" has unsupported dtype F8_E4M3"
    );

    // 5. Clamp <= 0 -> InvalidArgument with pinned string; finite clamp != 16.0 -> Unsupported.
    let neg_clamp_dir = crate::tmp_path::TmpPath::dir("nemochonk-clamp-neg", "d");
    std::fs::write(
        neg_clamp_dir.join("config.json"),
        r#"{"model_type":"nemochonk","dim":16,"vocab_size":32,"n_heads":2,"n_kv_heads":1,"head_dim":8,"squared_relu_tanh_clamp_scale":-1.0,"hybrid_layer_pattern":"M","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":8,"v_head_dim":4,"conv_kernel_size":4,"num_householder":3}}"#,
    )
    .unwrap();
    write_raw_safetensors(&neg_clamp_dir.join("model.safetensors"), &[("tok_embeddings.weight", "F32", vec![32, 16], vec![0u8; 32 * 16 * 4])]);
    let err_neg = convert_hf_dir(&neg_clamp_dir, &out, &opts).unwrap_err();
    assert!(matches!(err_neg, rustymetal::Error::InvalidArgument(_)), "{err_neg:?}");
    assert_eq!(inner_msg(err_neg), "nemochonk: ClampedReLU2 clamp -1 must be finite and > 0");

    let bad_clamp_dir = crate::tmp_path::TmpPath::dir("nemochonk-clamp-8", "d");
    std::fs::write(
        bad_clamp_dir.join("config.json"),
        r#"{"model_type":"nemochonk","dim":16,"vocab_size":32,"n_heads":2,"n_kv_heads":1,"head_dim":8,"squared_relu_tanh_clamp_scale":8.0,"hybrid_layer_pattern":"M","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":8,"v_head_dim":4,"conv_kernel_size":4,"num_householder":3}}"#,
    )
    .unwrap();
    write_raw_safetensors(&bad_clamp_dir.join("model.safetensors"), &[("tok_embeddings.weight", "F32", vec![32, 16], vec![0u8; 32 * 16 * 4])]);
    let err_8 = convert_hf_dir(&bad_clamp_dir, &out, &opts).unwrap_err();
    assert!(matches!(err_8, rustymetal::Error::Unsupported(_)), "{err_8:?}");

    // 6. Malformed shapes (1-D conv1d, mismatched expert shapes, duplicate shard names, missing root) fail closed (no panic).
    let base_cfg = r#"{"model_type":"nemochonk","dim":16,"vocab_size":32,"n_heads":2,"n_kv_heads":1,"head_dim":8,"hybrid_layer_pattern":"ME","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":8,"v_head_dim":4,"conv_kernel_size":4,"num_householder":3},"moe":{"num_experts":2,"num_experts_per_tok":1,"expert_hidden_dim":8,"expert_latent_dim":4}}"#;
    let bad_conv_dir = crate::tmp_path::TmpPath::dir("nemochonk-bad-conv", "d");
    std::fs::write(bad_conv_dir.join("config.json"), base_cfg).unwrap();
    write_raw_safetensors(
        &bad_conv_dir.join("model.safetensors"),
        &[
            ("tok_embeddings.weight", "F32", vec![32, 16], vec![0u8; 32 * 16 * 4]),
            ("norm.weight", "F32", vec![16], vec![0u8; 16 * 4]),
            ("wide_residual_readout.read_logit", "F32", vec![3], vec![0u8; 12]),
            ("layers.0.attention.q_conv1d.weight", "F32", vec![16], vec![0u8; 64]),
            ("layers.0.attention.k_conv1d.weight", "F32", vec![48, 4], vec![0u8; 48 * 16]),
            ("layers.0.attention.v_conv1d.weight", "F32", vec![24, 4], vec![0u8; 24 * 16]),
        ],
    );
    assert!(matches!(convert_hf_dir(&bad_conv_dir, &out, &opts), Err(rustymetal::Error::Format(_))));

    let bad_exp_dir = crate::tmp_path::TmpPath::dir("nemochonk-bad-exp", "d");
    std::fs::write(bad_exp_dir.join("config.json"), base_cfg).unwrap();
    write_raw_safetensors(
        &bad_exp_dir.join("model.safetensors"),
        &[
            ("tok_embeddings.weight", "F32", vec![32, 16], vec![0u8; 32 * 16 * 4]),
            ("norm.weight", "F32", vec![16], vec![0u8; 16 * 4]),
            ("wide_residual_readout.read_logit", "F32", vec![3], vec![0u8; 12]),
            ("layers.1.experts.0.w1.weight", "F32", vec![8, 4], vec![0u8; 8 * 4 * 4]),
            ("layers.1.experts.1.w1.weight", "F32", vec![6, 4], vec![0u8; 6 * 4 * 4]),
        ],
    );
    assert!(matches!(convert_hf_dir(&bad_exp_dir, &out, &opts), Err(rustymetal::Error::Format(_))));

    let dup_dir = crate::tmp_path::TmpPath::dir("nemochonk-dup-shard", "d");
    std::fs::write(dup_dir.join("config.json"), base_cfg).unwrap();
    write_raw_safetensors(&dup_dir.join("model-00001-of-00002.safetensors"), &[("norm.weight", "F32", vec![16], vec![0u8; 64])]);
    write_raw_safetensors(&dup_dir.join("model-00002-of-00002.safetensors"), &[("norm.weight", "F32", vec![16], vec![0u8; 64])]);
    assert!(inner_msg(convert_hf_dir(&dup_dir, &out, &opts).unwrap_err()).contains("duplicate tensor"));

    let no_root_dir = crate::tmp_path::TmpPath::dir("nemochonk-no-root", "d");
    std::fs::write(no_root_dir.join("config.json"), base_cfg).unwrap();
    write_raw_safetensors(&no_root_dir.join("model.safetensors"), &[("norm.weight", "F32", vec![16], vec![0u8; 64])]);
    assert!(inner_msg(convert_hf_dir(&no_root_dir, &out, &opts).unwrap_err()).contains("missing required root tensor"));
}

#[test]
fn gguf_quantize_plan_nemochonk_4_fixes() {
    let spec = TinyNcSpec { d: 32, latent: 32, ff_dense: 32, ff_exp: 32, include_mtp: true, ..TinyNcSpec::default() };
    // Inline MTP blk.5.ffn_down_exps.weight is emitted by build_tiny_nemochonk_gguf (verifies ffn_idx allows l < block_count + nextn_predict_layers).
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-plan", "gguf");
    std::fs::write(&tmp, &bytes).unwrap();
    let g = Gguf::open(&tmp, Device::Cpu).unwrap();

    // Fix 1, 2, 3, 4: K-mix ("nemochonk" in K_MIX_ARCHS) + blk.5 MTP ffn_down_exps succeeds,
    // hc_*_mix stays F32, and DSA indexer.* stays unquantized (F32).
    let planned = plan(&g, QuantType::Q4KM).unwrap();
    let mut checked_indexer = 0usize;
    for (t, &out_ty) in g.tensors().iter().zip(&planned) {
        if t.name.contains("hc_") && t.name.ends_with("_mix.weight") {
            assert_eq!(out_ty, GgmlType::F32, "{} must stay F32", t.name);
        }
        if t.name.contains(".indexer.") {
            assert_eq!(out_ty, t.ty, "DSA {} must stay unquantized", t.name);
            checked_indexer += 1;
        }
    }
    assert!(checked_indexer >= 6, "expected DSA indexer.* tensors in plan, saw {checked_indexer}");
    let mxfp4 = plan(&g, QuantType::MXFP4MoE).unwrap();
    let up_idx = g.tensors().iter().position(|t| t.name == "blk.2.ffn_up_exps.weight").unwrap();
    assert_eq!(mxfp4[up_idx], GgmlType::MXFP4);

    // End-to-end MXFP4MoE quantize -> Gguf::open -> load_model -> GPU == CPU 0-ULP forward!
    let q_spec = TinyNcSpec {
        d: 32,
        latent: 32,
        ff_dense: 32,
        ff_exp: 32,
        gdp_dv: 16,
        include_mtp: false,
        ..TinyNcSpec::default()
    };
    let q_src_bytes = build_tiny_nemochonk_gguf(
        &q_spec,
        &[("tokenizer.ggml.model", rustymetal::gguf::Value::String("gpt2".into()))],
        |_, _| {},
        &[],
    );
    let q_src_path = crate::tmp_path::TmpPath::new("nemochonk-mxfp4-src", "gguf");
    let q_out_path = crate::tmp_path::TmpPath::new("nemochonk-mxfp4-out", "gguf");
    std::fs::write(&q_src_path, &q_src_bytes).unwrap();
    let g_src = Gguf::open(&q_src_path, Device::Cpu).unwrap();
    rustymetal::gguf_quantize::quantize(
        &g_src,
        &q_out_path,
        QuantType::MXFP4MoE,
        &rustymetal::gguf_quantize::QuantizeOptions::default(),
    )
    .unwrap();
    let gq_cpu = Gguf::open(&q_out_path, Device::Cpu).unwrap();
    assert_eq!(gq_cpu.info("blk.2.ffn_up_exps.weight").unwrap().ty, GgmlType::MXFP4);
    assert_eq!(gq_cpu.info("blk.2.ffn_down_exps.weight").unwrap().ty, GgmlType::MXFP4);
    assert_eq!(gq_cpu.info("blk.2.indexer.attn_q_b.weight").unwrap().ty, GgmlType::F32);
    let m_cpu = gq_cpu.load_model().unwrap();
    let m_gpu = Gguf::open(&q_out_path, Device::Gpu).unwrap().load_model().unwrap();
    let mut cc = m_cpu.new_cache();
    let mut cg = m_gpu.new_cache();
    let toks = &[1u32, 5, 12, 3, 9, 20];
    let lc = m_cpu.forward(toks, &mut cc, false).unwrap().to_bits().unwrap();
    let lg = m_gpu.forward(toks, &mut cg, false).unwrap().to_bits().unwrap();
    assert_eq!(lg, lc, "MXFP4MoE quantized NemoChonk GPU vs CPU must be 0-ULP");
}

#[test]
fn tekken_combining_marks_30787_and_hf_regex_and_preset() {
    // 1. HF tokenizer.json loads Tekken regex cleanly.
    let tj = tekken_tokenizer_json();
    let j = json::parse(&tj).unwrap();
    let tok = Tokenizer::from_json(&j).unwrap();
    // e + U+0301 combining acute must stay together as one pre-token (merged id 259 = "e\u{0301}")!
    let nfd_ids = tok.encode("e\u{0301}", false).unwrap();
    assert_eq!(nfd_ids, vec![259], "Tekken #30787 must keep combining mark attached to letter");
    // Punctuation run followed by combining mark "!!\u{0301}" must NOT swallow \u{0301} into Branch 4 punct run!
    let punct_mark = tok.encode("!!\u{0301}", false).unwrap();
    assert_eq!(
        punct_mark,
        vec![3 + u32::from(b'!'), 3 + u32::from(b'!'), 260],
        "'!!' must split separately from following combining mark (Tekken #30787 Branch 4)"
    );
    // Digits split singly in Tekken ("012" -> 3 single-digit tokens).
    assert_eq!(
        tok.encode("012", false).unwrap(),
        vec![3 + u32::from(b'0'), 3 + u32::from(b'1'), 3 + u32::from(b'2')]
    );

    // 2. SamplingArch::NemoChonk preset (temp=1.0, top_p=1.0, min_p=0.005) on omitted fields only,
    //    preserving explicit temperature: 0.0 and raw /v1/completions.
    assert_eq!(SamplingArch::from_arch_tag("nemochonk"), Some(SamplingArch::NemoChonk));
    assert_eq!(SamplingArch::from_arch_tag("nemotron_shortcut"), Some(SamplingArch::NemoChonk));
    let resolved = ResolvedSamplingConfig::build(Some(SamplingArch::NemoChonk), None, true, SamplingDefaults::default());
    let mut chat_params = SamplerChainParams::default();
    resolved.resolve_request(SamplingDefaults::default(), SamplingContext::chat(false), &mut chat_params);
    assert_eq!(chat_params.temperature, 1.0);
    assert_eq!(chat_params.top_p, 1.0);
    assert_eq!(chat_params.min_p, 0.005);

    let mut greedy_params = SamplerChainParams::default();
    resolved.resolve_request(
        SamplingDefaults { temperature: Some(0.0), ..Default::default() },
        SamplingContext::chat(false),
        &mut greedy_params,
    );
    assert_eq!(greedy_params.temperature, 0.0, "explicit temperature=0.0 must suppress preset");
    assert_eq!(greedy_params.min_p, 0.0);

    let mut raw_params = SamplerChainParams::default();
    resolved.resolve_request(SamplingDefaults::default(), SamplingContext::raw(), &mut raw_params);
    assert_eq!(raw_params.min_p, 0.0, "raw completion endpoints must not apply chat presets");
}
