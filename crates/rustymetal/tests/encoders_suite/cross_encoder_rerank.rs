//! Synthetic cross-encoder head and encoder `POST /v1/rerank`. CPU only. No checkpoint download.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

use rustymetal::bert::BertModel;
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::serve::{EncoderLimits, ServeConfig, serve_encoder_with_limits};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, BinaryOp, Device, Dtype, Error, safetensors};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const V: usize = 16;
const D: usize = 8;
const H: usize = 2;
const I: usize = 16;
const MAX_POS: usize = 32;

fn temp_dir(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    TmpPath::dir("rustymetal-xenc", &format!("{tag}-{}", N.fetch_add(1, Ordering::Relaxed)))
}

fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64, scale: f32) -> Array {
    Array::from_slice(&det(shape.iter().product(), seed, scale), shape, Device::Cpu).unwrap()
}

fn named(name: &str, shape: &[usize], seed: u64, scale: f32) -> (String, Array) {
    (name.into(), tensor(shape, seed, scale))
}

fn bert_stack(type_vocab: usize) -> Vec<(String, Array)> {
    let mut t = vec![
        named("embeddings.word_embeddings.weight", &[V, D], 1, 0.2),
        named("embeddings.position_embeddings.weight", &[MAX_POS, D], 2, 0.05),
        named("embeddings.token_type_embeddings.weight", &[type_vocab, D], 3, 0.1),
        named("embeddings.LayerNorm.weight", &[D], 4, 0.1),
        named("embeddings.LayerNorm.bias", &[D], 5, 0.02),
    ];
    for (k, s) in [("attention.self.query", 0), ("attention.self.key", 1), ("attention.self.value", 2), ("attention.output.dense", 3)] {
        t.push(named(&format!("encoder.layer.0.{k}.weight"), &[D, D], 10 + s * 2, 0.15));
        t.push(named(&format!("encoder.layer.0.{k}.bias"), &[D], 11 + s * 2, 0.02));
    }
    t.push(named("encoder.layer.0.attention.output.LayerNorm.weight", &[D], 18, 0.1));
    t.push(named("encoder.layer.0.attention.output.LayerNorm.bias", &[D], 19, 0.02));
    t.push(named("encoder.layer.0.intermediate.dense.weight", &[I, D], 20, 0.15));
    t.push(named("encoder.layer.0.intermediate.dense.bias", &[I], 21, 0.02));
    t.push(named("encoder.layer.0.output.dense.weight", &[D, I], 22, 0.15));
    t.push(named("encoder.layer.0.output.dense.bias", &[D], 23, 0.02));
    t.push(named("encoder.layer.0.output.LayerNorm.weight", &[D], 24, 0.1));
    t.push(named("encoder.layer.0.output.LayerNorm.bias", &[D], 25, 0.02));
    for item in &mut t {
        if item.0.ends_with("LayerNorm.weight") {
            let ones = Array::from_slice(&[1.0f32; D], &[D], Device::Cpu).unwrap();
            item.1 = item.1.try_binary(&ones, BinaryOp::Add).unwrap();
        }
    }
    t
}

fn save_bert(tag: &str, model_type: &str, type_vocab: usize, num_labels: Option<u32>, extra: Vec<(String, Array)>) -> TmpPath {
    let dir = temp_dir(tag);
    let labels = num_labels.map(|n| format!(", \"num_labels\": {n}")).unwrap_or_default();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "{model_type}", "hidden_size": {D}, "num_hidden_layers": 1, "num_attention_heads": {H},
            "intermediate_size": {I}, "vocab_size": {V}, "max_position_embeddings": {MAX_POS}, "type_vocab_size": {type_vocab},
            "layer_norm_eps": 1e-12, "hidden_act": "gelu_pytorch_tanh"{labels}}}"#
        ),
    )
    .unwrap();
    let mut tensors = bert_stack(type_vocab);
    tensors.extend(extra);
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    dir
}

fn bert_head() -> Vec<(String, Array)> {
    vec![
        named("pooler.dense.weight", &[D, D], 40, 0.2),
        named("pooler.dense.bias", &[D], 41, 0.05),
        named("classifier.weight", &[1, D], 42, 0.3),
        named("classifier.bias", &[1], 43, 0.1),
    ]
}

fn roberta_head() -> Vec<(String, Array)> {
    vec![
        named("classifier.dense.weight", &[D, D], 40, 0.2),
        named("classifier.dense.bias", &[D], 41, 0.05),
        named("classifier.out_proj.weight", &[1, D], 42, 0.3),
        named("classifier.out_proj.bias", &[1], 43, 0.1),
    ]
}

fn manual_score(h0: &Array, w1: &Array, b1: &Array, w2: &Array, b2: &Array) -> f32 {
    let x = h0.try_astype(Dtype::F32).unwrap();
    let hidden = x.try_matmul(&w1.try_t().unwrap()).unwrap().try_binary(b1, BinaryOp::Add).unwrap();
    let activated = rustymetal::inkling2::tanh_f32(&hidden).unwrap();
    let logit = activated.try_matmul(&w2.try_t().unwrap()).unwrap().try_binary(b2, BinaryOp::Add).unwrap();
    rustymetal::linear::sigmoid_f32(&logit).unwrap().to_vec().unwrap()[0]
}

#[test]
fn bert_head_score_is_sigmoid_of_one_logit_and_dense_stays_an_embedding() {
    let mut extra = bert_head();
    extra.push(named("dense_2.weight", &[4, D], 50, 0.1));
    let w1 = extra[0].1.clone();
    let b1 = extra[1].1.clone();
    let w2 = extra[2].1.clone();
    let b2 = extra[3].1.clone();
    let dir = save_bert("bert-head", "bert", 2, None, extra);
    let model = BertModel::load(&dir, Device::Cpu).unwrap();
    assert!(model.has_class_head());
    assert_eq!(model.embedding_dim(), 4);
    let ids = [1u32, 4, 2, 5, 2];
    let types = [0u32, 0, 0, 1, 1];
    let score = model.relevance_score(&ids, &types).unwrap();
    let h0 = model.forward_with_types(&ids, Some(&types)).unwrap().try_slice(0, 0, 1).unwrap();
    assert_eq!(score.to_bits(), manual_score(&h0, &w1, &b1, &w2, &b2).to_bits());
    assert!((0.0..=1.0).contains(&score), "{score}");
}

#[test]
fn roberta_head_accepts_type_zero_and_refuses_a_second_type() {
    let extra = roberta_head();
    let (w1, b1, w2, b2) = (extra[0].1.clone(), extra[1].1.clone(), extra[2].1.clone(), extra[3].1.clone());
    let dir = save_bert("roberta-head", "roberta", 1, Some(1), extra);
    let model = BertModel::load(&dir, Device::Cpu).unwrap();
    let ids = [0u32, 4, 2, 2, 5, 2];
    let types = [0u32; 6];
    let score = model.relevance_score(&ids, &types).unwrap();
    let h0 = model.forward_with_types(&ids, Some(&types)).unwrap().try_slice(0, 0, 1).unwrap();
    assert_eq!(score.to_bits(), manual_score(&h0, &w1, &b1, &w2, &b2).to_bits());
    assert!(model.relevance_score(&ids, &[0, 0, 0, 0, 0, 1]).is_err());
}

#[test]
fn head_refusals_leave_an_incomplete_checkpoint_loadable() {
    let bare = save_bert("no-head", "bert", 2, Some(2), vec![]);
    let bare = BertModel::load(&bare, Device::Cpu).unwrap();
    assert!(!bare.has_class_head());
    assert!(matches!(bare.relevance_score(&[1, 4, 2], &[0, 0, 0]), Err(Error::Unsupported(_))));

    let labeled = save_bert("labels", "bert", 2, Some(2), bert_head());
    assert!(matches!(BertModel::load(&labeled, Device::Cpu), Err(Error::Unsupported(_))));

    let mut wide = bert_head();
    wide[2] = named("classifier.weight", &[2, D], 42, 0.3);
    wide[3] = named("classifier.bias", &[2], 43, 0.1);
    let wide = save_bert("wide", "bert", 2, None, wide);
    assert!(matches!(BertModel::load(&wide, Device::Cpu), Err(Error::Unsupported(_))));

    let cfg = rustymetal::json::parse(
        r#"{"model_type":"bert","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16,"vocab_size":16,"num_labels":0}"#,
    )
    .unwrap();
    assert!(matches!(rustymetal::bert::BertConfig::from_json(&cfg), Err(Error::Format(_))));
}

#[test]
fn modernbert_gemma_and_t5_have_no_cross_encoder_head() {
    let dir = temp_dir("modern");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"modernbert","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
            "intermediate_size":{I},"vocab_size":{V},"max_position_embeddings":64,"norm_eps":1e-5,
            "global_attn_every_n_layers":1,"local_attention":4,"local_rope_theta":10000.0,"global_rope_theta":160000.0}}"#
        ),
    )
    .unwrap();
    let mut t = vec![
        named("embeddings.tok_embeddings.weight", &[V, D], 1, 0.2),
        named("embeddings.norm.weight", &[D], 2, 0.1),
        named("final_norm.weight", &[D], 3, 0.1),
        named("layers.0.attn.Wqkv.weight", &[3 * D, D], 4, 0.15),
        named("layers.0.attn.Wo.weight", &[D, D], 5, 0.15),
        named("layers.0.mlp_norm.weight", &[D], 6, 0.1),
        named("layers.0.mlp.Wi.weight", &[2 * I, D], 7, 0.15),
        named("layers.0.mlp.Wo.weight", &[D, I], 8, 0.15),
        named("pooler.dense.weight", &[D, D], 9, 0.2),
        named("classifier.weight", &[1, D], 10, 0.2),
    ];
    for item in &mut t {
        if item.0.ends_with("norm.weight") {
            let ones = Array::from_slice(&[1.0f32; D], &[D], Device::Cpu).unwrap();
            item.1 = item.1.try_binary(&ones, BinaryOp::Add).unwrap();
        }
    }
    let refs: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    let modern = EncoderModel::load(&dir, Device::Cpu).unwrap();
    assert!(matches!(modern.relevance_score(&[1, 2], &[0, 0]), Err(Error::Unsupported(_))));

    let gemma = temp_dir("gemma");
    std::fs::write(
        gemma.join("config.json"),
        format!(
            r#"{{"model_type":"gemma3_text","use_bidirectional_attention":true,"hidden_size":{D},"num_hidden_layers":1,
            "num_attention_heads":{H},"num_key_value_heads":1,"head_dim":4,"intermediate_size":{I},"vocab_size":{V},
            "max_position_embeddings":32,"sliding_window":8,"sliding_window_pattern":1,"rope_theta":10000.0,
            "rope_local_base_freq":10000.0,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    let mut g = vec![named("embed_tokens.weight", &[V, D], 1, 0.2), named("norm.weight", &[D], 2, 0.1)];
    for (n, shape, seed) in [
        ("input_layernorm.weight", vec![D], 3u64),
        ("self_attn.q_proj.weight", vec![H * 4, D], 4),
        ("self_attn.k_proj.weight", vec![4, D], 5),
        ("self_attn.v_proj.weight", vec![4, D], 6),
        ("self_attn.q_norm.weight", vec![4], 7),
        ("self_attn.k_norm.weight", vec![4], 8),
        ("self_attn.o_proj.weight", vec![D, H * 4], 9),
        ("post_attention_layernorm.weight", vec![D], 10),
        ("pre_feedforward_layernorm.weight", vec![D], 11),
        ("mlp.gate_proj.weight", vec![I, D], 12),
        ("mlp.up_proj.weight", vec![I, D], 13),
        ("mlp.down_proj.weight", vec![D, I], 14),
        ("post_feedforward_layernorm.weight", vec![D], 15),
    ] {
        g.push(named(&format!("layers.0.{n}"), &shape, seed, 0.1));
    }
    let refs: Vec<(&str, &Array)> = g.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(gemma.join("model.safetensors"), &refs, &[]).unwrap();
    let gemma = EncoderModel::load(&gemma, Device::Cpu).unwrap();
    let err = gemma.relevance_score(&[1, 2], &[]).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("gemma")), "{err}");

    let t5 = temp_dir("t5");
    std::fs::write(
        t5.join("config.json"),
        format!(
            r#"{{"model_type":"t5","d_model":{D},"d_kv":4,"d_ff":{I},"num_layers":1,"num_heads":{H},"vocab_size":{V},
            "n_positions":32,"layer_norm_epsilon":1e-6,"relative_attention_num_buckets":32,"feed_forward_proj":"relu"}}"#
        ),
    )
    .unwrap();
    let mut tt = vec![
        named("encoder.embed_tokens.weight", &[V, D], 1, 0.2),
        named("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", &[32, H], 2, 0.1),
        named("encoder.final_layer_norm.weight", &[D], 3, 0.1),
        named("encoder.block.0.layer.0.layer_norm.weight", &[D], 4, 0.1),
        named("encoder.block.0.layer.0.SelfAttention.q.weight", &[H * 4, D], 5, 0.15),
        named("encoder.block.0.layer.0.SelfAttention.k.weight", &[H * 4, D], 6, 0.15),
        named("encoder.block.0.layer.0.SelfAttention.v.weight", &[H * 4, D], 7, 0.15),
        named("encoder.block.0.layer.0.SelfAttention.o.weight", &[D, H * 4], 8, 0.15),
        named("encoder.block.0.layer.1.layer_norm.weight", &[D], 9, 0.1),
        named("encoder.block.0.layer.1.DenseReluDense.wi.weight", &[I, D], 10, 0.15),
        named("encoder.block.0.layer.1.DenseReluDense.wo.weight", &[D, I], 11, 0.15),
    ];
    for item in &mut tt {
        if item.0.ends_with("layer_norm.weight") || item.0.ends_with("final_layer_norm.weight") {
            let ones = Array::from_slice(&[1.0f32; D], &[D], Device::Cpu).unwrap();
            item.1 = item.1.try_binary(&ones, BinaryOp::Add).unwrap();
        }
    }
    let refs: Vec<(&str, &Array)> = tt.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(t5.join("model.safetensors"), &refs, &[]).unwrap();
    let t5 = EncoderModel::load(&t5, Device::Cpu).unwrap();
    let err = t5.relevance_score(&[1, 2], &[]).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("t5")), "{err}");
}

fn gguf_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn write_gguf(path: &Path, md: &[(String, Value)], tensors: &[(&str, &[usize], &[f32])]) {
    let specs = tensors
        .iter()
        .map(|(name, shape, _)| TensorSpec {
            name: (*name).into(),
            ty: GgmlType::F32,
            dims: shape.iter().rev().copied().collect(),
        })
        .collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for (_, _, data) in tensors {
        w.write_tensor(&gguf_bytes(data)).unwrap();
    }
    w.finish().unwrap();
}

fn gguf_md(arch: &str, type_vocab: u32, labels: Option<u32>) -> Vec<(String, Value)> {
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.embedding_length"), Value::U32(D as u32)),
        (format!("{arch}.block_count"), Value::U32(1)),
        (format!("{arch}.attention.head_count"), Value::U32(H as u32)),
        (format!("{arch}.attention.layer_norm_epsilon"), Value::F32(1e-12)),
        (format!("{arch}.feed_forward_length"), Value::U32(I as u32)),
        (format!("{arch}.context_length"), Value::U32(MAX_POS as u32)),
        ("tokenizer.ggml.token_type_count".into(), Value::U32(type_vocab)),
    ];
    if arch == "roberta" {
        md.push(("tokenizer.ggml.padding_token_id".into(), Value::U32(1)));
    }
    if let Some(n) = labels {
        md.push((format!("{arch}.classifier.output_labels"), Value::U32(n)));
    }
    md
}

#[test]
fn gguf_cls_tensors_match_the_safetensors_head() {
    let stack = bert_stack(2);
    let head = bert_head();
    let mut st = stack.clone();
    st.extend(head.clone());
    let dir = temp_dir("gguf-st");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"bert","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"intermediate_size":{I},
            "vocab_size":{V},"max_position_embeddings":{MAX_POS},"type_vocab_size":2,"layer_norm_eps":1e-12,"hidden_act":"gelu_pytorch_tanh"}}"#
        ),
    )
    .unwrap();
    let refs: Vec<(&str, &Array)> = st.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    let hf = BertModel::load(&dir, Device::Cpu).unwrap();

    let map = [
        ("embeddings.word_embeddings.weight", "token_embd.weight"),
        ("embeddings.position_embeddings.weight", "position_embd.weight"),
        ("embeddings.token_type_embeddings.weight", "token_types.weight"),
        ("embeddings.LayerNorm.weight", "token_embd_norm.weight"),
        ("embeddings.LayerNorm.bias", "token_embd_norm.bias"),
        ("encoder.layer.0.attention.self.query.weight", "blk.0.attn_q.weight"),
        ("encoder.layer.0.attention.self.query.bias", "blk.0.attn_q.bias"),
        ("encoder.layer.0.attention.self.key.weight", "blk.0.attn_k.weight"),
        ("encoder.layer.0.attention.self.key.bias", "blk.0.attn_k.bias"),
        ("encoder.layer.0.attention.self.value.weight", "blk.0.attn_v.weight"),
        ("encoder.layer.0.attention.self.value.bias", "blk.0.attn_v.bias"),
        ("encoder.layer.0.attention.output.dense.weight", "blk.0.attn_output.weight"),
        ("encoder.layer.0.attention.output.dense.bias", "blk.0.attn_output.bias"),
        ("encoder.layer.0.attention.output.LayerNorm.weight", "blk.0.attn_output_norm.weight"),
        ("encoder.layer.0.attention.output.LayerNorm.bias", "blk.0.attn_output_norm.bias"),
        ("encoder.layer.0.intermediate.dense.weight", "blk.0.ffn_up.weight"),
        ("encoder.layer.0.intermediate.dense.bias", "blk.0.ffn_up.bias"),
        ("encoder.layer.0.output.dense.weight", "blk.0.ffn_down.weight"),
        ("encoder.layer.0.output.dense.bias", "blk.0.ffn_down.bias"),
        ("encoder.layer.0.output.LayerNorm.weight", "blk.0.layer_output_norm.weight"),
        ("encoder.layer.0.output.LayerNorm.bias", "blk.0.layer_output_norm.bias"),
        ("pooler.dense.weight", "cls.weight"),
        ("pooler.dense.bias", "cls.bias"),
        ("classifier.weight", "cls.output.weight"),
        ("classifier.bias", "cls.output.bias"),
    ];
    let owned: Vec<(String, Vec<usize>, Vec<f32>)> = st
        .iter()
        .filter_map(|(hf_name, arr)| {
            let ggml = map.iter().find(|(h, _)| *h == hf_name)?.1;
            Some(((*ggml).to_string(), arr.shape().to_vec(), arr.to_vec().unwrap()))
        })
        .collect();
    let mut rows: Vec<(&str, Vec<usize>, Vec<f32>)> = owned.iter().map(|(n, s, v)| (n.as_str(), s.clone(), v.clone())).collect();
    let junk_bias = det(V, 90, 0.01);
    let junk_norm = det(D, 91, 0.01);
    rows.push(("cls.predictions.bias", vec![V], junk_bias));
    rows.push(("cls.norm.weight", vec![D], junk_norm));
    let file_rows: Vec<(&str, &[usize], &[f32])> = rows.iter().map(|(n, s, v)| (*n, s.as_slice(), v.as_slice())).collect();
    let path = dir.join("bert.gguf");
    write_gguf(&path, &gguf_md("bert", 2, None), &file_rows);
    let g = Gguf::open(&path, Device::Cpu).unwrap();
    let loaded = BertModel::from_gguf(&g).unwrap();
    let ids = [1u32, 4, 2, 5, 2];
    let types = [0u32, 0, 0, 1, 1];
    assert_eq!(
        hf.relevance_score(&ids, &types).unwrap().to_bits(),
        loaded.relevance_score(&ids, &types).unwrap().to_bits()
    );

    let mut md_bad = gguf_md("bert", 2, Some(2));
    let bad = dir.join("labels.gguf");
    write_gguf(&bad, &md_bad, &file_rows);
    assert!(matches!(BertModel::from_gguf(&Gguf::open(&bad, Device::Cpu).unwrap()), Err(Error::Unsupported(_))));

    md_bad = gguf_md("bert", 2, Some(0));
    let zero = dir.join("zero.gguf");
    write_gguf(&zero, &md_bad, &file_rows);
    assert!(matches!(BertModel::from_gguf(&Gguf::open(&zero, Device::Cpu).unwrap()), Err(Error::Format(_))));
}

fn wordpiece() -> Tokenizer {
    let j = r###"{
      "version": "1.0",
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": { "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": { "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
        "vocab": { "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "rust": 6 } }
    }"###;
    Tokenizer::from_json(&rustymetal::json::parse_bytes(j.as_bytes()).unwrap()).unwrap()
}

struct Server {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<rustymetal::Result<()>>>,
}

impl Server {
    fn start(dir: &Path, limits: EncoderLimits, ctx_size: usize) -> Self {
        let model = EncoderModel::load(dir, Device::Cpu).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd = Arc::clone(&shutdown);
        let cfg = ServeConfig { alias: "enc".into(), ctx_size, ..ServeConfig::default() };
        let tok = wordpiece();
        let handle = std::thread::spawn(move || serve_encoder_with_limits(model, tok, cfg, listener, sd, limits));
        // The accept loop starts inside the spawned thread.
        std::thread::sleep(Duration::from_millis(50));
        Self { addr, shutdown, handle: Some(handle) }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn req(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(raw.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, b) = resp.split_once("\r\n\r\n").unwrap();
    (head.split_whitespace().nth(1).unwrap().parse().unwrap(), b.to_string())
}

#[test]
fn encoder_rerank_routes_match_the_decoder_json() {
    let dir = save_bert("http", "bert", 2, None, bert_head());
    let limits = EncoderLimits::for_config(&ServeConfig::default());
    let srv = Server::start(&dir, limits, 512);
    let tok = wordpiece();
    let q_w = tok.encode_pair("hello", "world").unwrap().0.len();
    let q_r = tok.encode_pair("hello", "hello world").unwrap().0.len();
    assert_ne!(q_w, q_r);
    let body = r#"{"query":"hello","documents":["world",{"text":"hello world"}],"return_documents":true}"#;
    let (code, text) = req(srv.addr, "/v1/rerank", body);
    assert_eq!(code, 200, "{text}");
    let (code2, text2) = req(srv.addr, "/rerank", body);
    assert_eq!(code2, 200, "{text2}");
    let parsed = rustymetal::json::parse(&text).unwrap();
    assert_eq!(parsed.get("id").and_then(|v| v.as_str()), Some("rerank-rx-1"));
    assert_eq!(parsed.get("model").and_then(|v| v.as_str()), Some("enc"));
    let usage = parsed.get("usage").unwrap();
    let total = (q_w + q_r) as u64;
    assert_eq!(usage.get("prompt_tokens").and_then(|v| v.as_u64()), Some(total));
    assert_eq!(usage.get("total_tokens").and_then(|v| v.as_u64()), Some(total));
    let results = parsed.get("results").and_then(|v| v.as_array()).unwrap();
    assert_eq!(results.len(), 2);
    let mut prev = f64::INFINITY;
    let mut seen = [false; 2];
    for row in results {
        let idx = row.get("index").and_then(|v| v.as_u64()).unwrap() as usize;
        let score = row.get("relevance_score").and_then(|v| v.as_f64()).unwrap();
        assert!((0.0..=1.0).contains(&score), "{score}");
        assert!(score <= prev);
        prev = score;
        seen[idx] = true;
        let text = row.get("document").unwrap().get("text").and_then(|v| v.as_str()).unwrap();
        assert_eq!(text, ["world", "hello world"][idx]);
    }
    assert_eq!(seen, [true, true]);

    let (code, text) = req(srv.addr, "/v1/rerank", r#"{"query":"hello","documents":["world","rust"],"top_n":1,"instruction":""}"#);
    assert_eq!(code, 200, "{text}");
    let parsed = rustymetal::json::parse(&text).unwrap();
    assert_eq!(parsed.get("results").and_then(|v| v.as_array()).unwrap().len(), 1);
    assert!(parsed.get("results").unwrap().as_array().unwrap()[0].get("document").is_none());

    let (code, text) = req(srv.addr, "/v1/rerank", r#"{"query":"hello","documents":["world"],"instruction":"find"}"#);
    assert_eq!(code, 400, "{text}");
    assert!(text.contains("instruction"), "{text}");
    let (code, text) = req(srv.addr, "/v1/rerank", r#"{"documents":["world"]}"#);
    assert_eq!(code, 400, "{text}");
    assert!(text.contains("query"), "{text}");

    let tiny = EncoderLimits { max_total_tokens: 4, ..limits };
    let limited = Server::start(&dir, tiny, 512);
    let (code, text) = req(limited.addr, "/v1/rerank", r#"{"query":"hello","documents":["world","rust"]}"#);
    assert_eq!(code, 413, "{text}");
    assert!(text.contains("request_too_large"), "{text}");

    let short = Server::start(&dir, limits, 4);
    let (code, text) = req(short.addr, "/v1/rerank", r#"{"query":"hello","documents":["world"]}"#);
    assert_eq!(code, 400, "{text}");
    assert!(text.contains("context_length_exceeded"), "{text}");

    let bare = save_bert("http-bare", "bert", 2, None, vec![]);
    let no_head = Server::start(&bare, limits, 512);
    let (code, text) = req(no_head.addr, "/v1/rerank", r#"{"query":"hello","documents":["world"]}"#);
    assert_eq!(code, 400, "{text}");
    assert!(text.contains("classification head"), "{text}");
}
