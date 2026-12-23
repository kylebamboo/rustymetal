//! HF SafeTensors -> GGUF encoder export & SentenceTransformers 0-ULP parity + refusal tests.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

use rustymetal::bert::{BertModel, Pooling};
use rustymetal::encoder::EncoderModel;
use rustymetal::gemma_embed::GemmaEncoderModel;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::hf_to_gguf::{ConvertOptions, HfArch, convert_hf_dir, hf_arch, lossless_outtype};
use rustymetal::json;
use rustymetal::safetensors;
use rustymetal::t5::T5EncoderModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error, ExecMode};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const V: usize = 24;
const D: usize = 16;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 4;
const FF: usize = 32;

fn tmp(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    TmpPath::dir("rustymetal-hf2gguf-enc", &format!("{tag}-{}", N.fetch_add(1, Ordering::Relaxed)))
}

fn det_f32(n: usize, seed: u64, scale: f32, center: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let f = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            center + (f * 2.0 - 1.0) * scale
        })
        .collect()
}

fn arr(shape: &[usize], seed: u64, scale: f32, center: f32, dt: Dtype) -> Array {
    Array::from_slice(&det_f32(shape.iter().product(), seed, scale, center), shape, Device::Cpu)
        .unwrap()
        .try_astype(dt)
        .unwrap()
}

fn assert_bits_eq(a: &Array, b: &Array, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}: shape");
    let (va, vb) = (a.to_vec().unwrap(), b.to_vec().unwrap());
    assert_eq!(va.len(), vb.len(), "{ctx}: len");
    for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{ctx}[{i}]: {x} != {y}");
    }
}

fn write_wordpiece_tok(dir: &Path) {
    let pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "rust", "metal", "##s", "##ing", "un", "##able", ",", ".", "!"];
    let vocab = pieces.iter().enumerate().map(|(i, t)| format!("{t:?}: {i}")).collect::<Vec<_>>().join(", ");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r###"{{"normalizer":{{"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":true,"strip_accents":true,"lowercase":true}},"pre_tokenizer":{{"type":"BertPreTokenizer"}},"model":{{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","vocab":{{{vocab}}}}},"post_processor":{{"type":"BertProcessing","cls":["[CLS]",2],"sep":["[SEP]",3]}},"decoder":{{"type":"WordPiece","prefix":"##","cleanup":true}},"added_tokens":[{{"id":0,"content":"[PAD]","special":true}},{{"id":1,"content":"[UNK]","special":true}},{{"id":2,"content":"[CLS]","special":true}},{{"id":3,"content":"[SEP]","special":true}},{{"id":4,"content":"[MASK]","special":true}}]}}"###
        ),
    )
    .unwrap();
}

fn write_unigram_tok(dir: &Path, roberta_pp: bool) {
    let (pp, vocab, added, tc, unk) = if roberta_pp {
        (
            r#"{"type":"RobertaProcessing","cls":["<s>",0],"sep":["</s>",2]}"#,
            r#"[["<s>",0.0],["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0],["▁hello",-1.0],["▁world",-1.2],["▁rust",-1.3],["s",-2.5],["<mask>",0.0]]"#,
            r#"[{"id":0,"content":"<s>","special":true},{"id":1,"content":"<pad>","special":true},{"id":2,"content":"</s>","special":true},{"id":3,"content":"<unk>","special":true},{"id":9,"content":"<mask>","special":true}]"#,
            r#"{"cls_token":"<s>","sep_token":"</s>","pad_token":"<pad>","unk_token":"<unk>","mask_token":"<mask>"}"#,
            3,
        )
    } else {
        (
            r#"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}"#,
            r#"[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0],["▁hello",-1.0],["▁world",-1.2],["▁rust",-1.3],["s",-2.5]]"#,
            r#"[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}]"#,
            r#"{"pad_token":"<pad>","eos_token":"</s>","unk_token":"<unk>"}"#,
            2,
        )
    };
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"normalizer":{{"type":"Precompiled","precompiled_charsmap":"BAAAAAAAAAA="}},
            "pre_tokenizer":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"}},
            "post_processor":{pp},"added_tokens":{added},
            "model":{{"type":"Unigram","unk_id":{unk},"vocab":{vocab}}}}}"#
        ),
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), tc).unwrap();
}

fn write_roberta_bpe_tok(dir: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut t = json::parse_bytes(&std::fs::read(fixtures.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let json::Json::Object(o) = &mut t {
        if let Some((_, json::Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens") {
            added.retain(|a| a.get("content").and_then(json::Json::as_str) != Some("é"));
        }
        let pp = json::parse(r#"{"type":"RobertaProcessing","cls":["<|endoftext|>",0],"sep":["<|im_end|>",2]}"#).unwrap();
        match o.iter_mut().find(|(k, _)| k == "post_processor") {
            Some((_, v)) => *v = pp,
            None => o.push(("post_processor".into(), pp)),
        }
    }
    std::fs::write(dir.join("tokenizer.json"), t.to_json()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"cls_token":"<|endoftext|>","sep_token":"<|im_end|>","pad_token":"<|im_start|>"}"#,
    )
    .unwrap();
}

fn check_tok_eq(hf_dir: &Path, g: &Gguf, text: &str) {
    let (a, b) = (Tokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap(), Tokenizer::from_gguf(g).unwrap());
    assert_eq!(a.encode(text, true).unwrap(), b.encode(text, true).unwrap(), "{text:?}");
}

fn save_tensors(path: &Path, tensors: &[(String, Array)]) {
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(path, &refs, &[]).unwrap();
}

fn make_bert_dir(tag: &str, arch_json: &str, prefix: &str, type_vocab: usize, vocab: usize, dt: Dtype, extras: bool) -> TmpPath {
    let dir = tmp(tag);
    std::fs::write(dir.join("config.json"), arch_json).unwrap();
    let mut t: Vec<(String, Array)> = vec![
        (format!("{prefix}embeddings.word_embeddings.weight"), arr(&[vocab, D], 1, 0.2, 0.0, dt)),
        (format!("{prefix}embeddings.position_embeddings.weight"), arr(&[32, D], 2, 0.2, 0.0, dt)),
        (format!("{prefix}embeddings.LayerNorm.weight"), arr(&[D], 4, 0.1, 1.0, dt)),
        (format!("{prefix}embeddings.LayerNorm.bias"), arr(&[D], 5, 0.05, 0.0, dt)),
    ];
    if type_vocab > 0 {
        t.push((format!("{prefix}embeddings.token_type_embeddings.weight"), arr(&[type_vocab, D], 3, 0.1, 0.0, dt)));
    }
    if extras {
        t.push((format!("{prefix}pooler.dense.weight"), arr(&[D, D], 6, 0.15, 0.0, dt)));
        t.push((format!("{prefix}pooler.dense.bias"), arr(&[D], 7, 0.05, 0.0, dt)));
        t.push((format!("{prefix}embeddings.position_ids"), Array::from_indices(&(0..32u32).collect::<Vec<_>>(), &[1, 32], Device::Cpu).unwrap()));
    }
    for l in 0..2 {
        let (b, lp) = (100 + (l as u64) * 20, format!("{prefix}encoder.layer.{l}"));
        for (k, s, sh) in [
            ("attention.self.query", 0, &[D, D][..]),
            ("attention.self.key", 2, &[D, D]),
            ("attention.self.value", 4, &[D, D]),
            ("attention.output.dense", 6, &[D, D]),
            ("intermediate.dense", 10, &[FF, D]),
            ("output.dense", 12, &[D, FF]),
        ] {
            t.push((format!("{lp}.{k}.weight"), arr(sh, b + s, 0.15, 0.0, dt)));
            t.push((format!("{lp}.{k}.bias"), arr(&[sh[0]], b + s + 1, 0.05, 0.0, dt)));
        }
        for (k, s) in [("attention.output.LayerNorm", 8), ("output.LayerNorm", 14)] {
            t.push((format!("{lp}.{k}.weight"), arr(&[D], b + s, 0.1, 1.0, dt)));
            t.push((format!("{lp}.{k}.bias"), arr(&[D], b + s + 1, 0.05, 0.0, dt)));
        }
    }
    save_tensors(&dir.join("model.safetensors"), &t);
    dir
}

fn make_nomic_dir(tag: &str, with_archs: bool, dt: Dtype) -> TmpPath {
    let dir = tmp(tag);
    let af = if with_archs { r#""architectures":["NomicBertModel"],"# } else { "" };
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{{af}"model_type":"nomic_bert","n_embd":{D},"n_layer":2,"n_head":{H},"n_inner":{FF},
            "n_positions":128,"vocab_size":{V},"type_vocab_size":2,"layer_norm_epsilon":1e-12,
            "activation_function":"swiglu","rotary_emb_base":1000.0,"rotary_emb_fraction":1.0,
            "rotary_emb_interleaved":false,"prenorm":false,"parallel_block":false,"causal":false}}"#
        ),
    )
    .unwrap();
    write_wordpiece_tok(&dir);
    let mut t: Vec<(String, Array)> = vec![
        ("embeddings.word_embeddings.weight".into(), arr(&[V, D], 1, 0.2, 0.0, dt)),
        ("embeddings.token_type_embeddings.weight".into(), arr(&[2, D], 2, 0.1, 0.0, dt)),
        ("emb_ln.weight".into(), arr(&[D], 3, 0.1, 1.0, dt)),
        ("emb_ln.bias".into(), arr(&[D], 4, 0.05, 0.0, dt)),
    ];
    for l in 0..2 {
        let (b, lp) = (200 + (l as u64) * 20, format!("encoder.layers.{l}"));
        for (k, sh, s) in [
            ("attn.Wqkv", &[3 * D, D][..], 0),
            ("attn.out_proj", &[D, D], 1),
            ("mlp.fc11", &[FF, D], 4),
            ("mlp.fc12", &[FF, D], 5),
            ("mlp.fc2", &[D, FF], 6),
        ] {
            t.push((format!("{lp}.{k}.weight"), arr(sh, b + s, 0.15, 0.0, dt)));
        }
        for (k, s) in [("norm1", 2), ("norm2", 7)] {
            t.push((format!("{lp}.{k}.weight"), arr(&[D], b + s, 0.1, 1.0, dt)));
            t.push((format!("{lp}.{k}.bias"), arr(&[D], b + s + 1, 0.05, 0.0, dt)));
        }
    }
    save_tensors(&dir.join("model.safetensors"), &t);
    dir
}

fn make_t5_dir(tag: &str, gated: bool, with_archs: bool, dt: Dtype) -> TmpPath {
    let dir = tmp(tag);
    let af = if with_archs { r#""architectures":["T5EncoderModel"],"# } else { "" };
    let (proj, nb) = if gated { ("gated-gelu", H) } else { ("relu", 32) };
    std::fs::write(dir.join("config.json"), format!(r#"{{{af}"model_type":"t5","d_model":{D},"d_kv":{HD},"d_ff":{FF},"num_layers":2,"num_heads":{H},"vocab_size":{V},"n_positions":64,"pad_token_id":0,"layer_norm_epsilon":1e-6,"relative_attention_num_buckets":{nb},"feed_forward_proj":"{proj}"}}"#)).unwrap();
    write_unigram_tok(&dir, false);
    let emb = arr(&[V, D], 1, 0.2, 0.0, dt);
    let mut t: Vec<(String, Array)> = if gated { vec![("encoder.embed_tokens.weight".into(), emb.clone()), ("shared.weight".into(), emb)] } else { vec![("shared.weight".into(), emb)] };
    t.push(("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight".into(), arr(&[nb, H], 2, 0.2, 0.0, dt)));
    t.push(("encoder.final_layer_norm.weight".into(), arr(&[D], 3, 0.1, 1.0, dt)));
    for l in 0..2 {
        let (b, lp) = (300 + (l as u64) * 20, format!("encoder.block.{l}"));
        for (k, sh, s, c) in [("layer.0.layer_norm", &[D][..], 0, 1.0), ("layer.0.SelfAttention.q", &[H * HD, D], 1, 0.0), ("layer.0.SelfAttention.k", &[H * HD, D], 2, 0.0), ("layer.0.SelfAttention.v", &[H * HD, D], 3, 0.0), ("layer.0.SelfAttention.o", &[D, H * HD], 4, 0.0), ("layer.1.layer_norm", &[D], 5, 1.0), ("layer.1.DenseReluDense.wo", &[D, FF], 8, 0.0)] {
            t.push((format!("{lp}.{k}.weight"), arr(sh, b + s, 0.15, c, dt)));
        }
        if gated {
            t.push((format!("{lp}.layer.1.DenseReluDense.wi_0.weight"), arr(&[FF, D], b + 6, 0.15, 0.0, dt)));
            t.push((format!("{lp}.layer.1.DenseReluDense.wi_1.weight"), arr(&[FF, D], b + 7, 0.15, 0.0, dt)));
        } else {
            t.push((format!("{lp}.layer.1.DenseReluDense.wi.weight"), arr(&[FF, D], b + 6, 0.15, 0.0, dt)));
        }
    }
    save_tensors(&dir.join("model.safetensors"), &t);
    dir
}

fn make_gemma_dir(tag: &str, with_archs: bool, model_prefix: bool, dt: Dtype) -> TmpPath {
    let dir = tmp(tag);
    let af = if with_archs { r#""architectures":["Gemma3TextModel"],"# } else { "" };
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{{af}"model_type":"gemma3_text","use_bidirectional_attention":true,"hidden_size":{D},
            "num_hidden_layers":6,"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
            "intermediate_size":{FF},"vocab_size":{V},"max_position_embeddings":64,"sliding_window":4,
            "sliding_window_pattern":6,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    write_unigram_tok(&dir, false);
    let p = if model_prefix { "model." } else { "" };
    let mut t: Vec<(String, Array)> = vec![
        (format!("{p}embed_tokens.weight"), arr(&[V, D], 1, 0.2, 0.0, dt)),
        (format!("{p}norm.weight"), arr(&[D], 2, 0.15, 0.0, dt)),
    ];
    for l in 0..6 {
        let (b, lp) = (400 + (l as u64) * 20, format!("{p}layers.{l}"));
        for (k, sh, s) in [
            ("input_layernorm", &[D][..], 0),
            ("self_attn.q_proj", &[H * HD, D], 1),
            ("self_attn.k_proj", &[HKV * HD, D], 2),
            ("self_attn.v_proj", &[HKV * HD, D], 3),
            ("self_attn.q_norm", &[HD], 4),
            ("self_attn.k_norm", &[HD], 5),
            ("self_attn.o_proj", &[D, H * HD], 6),
            ("post_attention_layernorm", &[D], 7),
            ("pre_feedforward_layernorm", &[D], 8),
            ("mlp.gate_proj", &[FF, D], 9),
            ("mlp.up_proj", &[FF, D], 10),
            ("mlp.down_proj", &[D, FF], 11),
            ("post_feedforward_layernorm", &[D], 12),
        ] {
            t.push((format!("{lp}.{k}.weight"), arr(sh, b + s, 0.15, 0.0, dt)));
        }
    }
    save_tensors(&dir.join("model.safetensors"), &t);
    dir
}

fn make_bert_cfg(arch: Option<&str>, mt: &str, vocab: usize, tv: usize, pad: u32, eps: &str, act: &str) -> String {
    let af = arch.map(|a| format!(r#""architectures":["{a}"],"#)).unwrap_or_default();
    format!(r#"{{{af}"model_type":"{mt}","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},"intermediate_size":{FF},"vocab_size":{vocab},"max_position_embeddings":32,"type_vocab_size":{tv},"pad_token_id":{pad},"layer_norm_eps":{eps},"hidden_act":"{act}"}}"#)
}

#[test]
fn bert_roberta_xlmr_and_nomic_bert_round_trip_zero_ulp() {
    let (s1, s2) = ([2u32, 5, 7, 9, 3], [2u32, 6, 8, 10, 11, 12, 3]);
    for &(dt, ot) in &[(Dtype::F32, GgmlType::F32), (Dtype::BF16, GgmlType::BF16)] {
        let bert_cfg = make_bert_cfg(Some("BertModel"), "bert", V, 2, 0, "1e-12", "gelu_pytorch_tanh");
        let bdir = make_bert_dir("bert", &bert_cfg, "bert.", 2, V, dt, true);
        write_wordpiece_tok(&bdir);
        assert_eq!(hf_arch(&json::parse(&bert_cfg).unwrap()).unwrap(), HfArch::Bert);
        assert_eq!(lossless_outtype(&bdir).unwrap(), ot);
        let bout = bdir.join("bert.gguf");
        convert_hf_dir(&bdir, &bout, &ConvertOptions::new(ot)).unwrap();
        let bg = Gguf::open(&bout, Device::Cpu).unwrap();
        assert_eq!(bg.get("bert.attention.causal"), Some(&Value::Bool(false)));
        assert_eq!(bg.get("bert.pooling_type"), Some(&Value::U32(2)));
        assert_eq!(bg.get("bert.normalize_by_default"), Some(&Value::Bool(false)));
        assert_eq!(bg.get("tokenizer.ggml.token_type_count"), Some(&Value::U32(2)));
        assert_eq!(bg.get("tokenizer.ggml.padding_token_id"), Some(&Value::U32(0)));
        let st_ln = safetensors::SafeTensors::open(bdir.join("model.safetensors"), Device::Cpu).unwrap().get("bert.embeddings.LayerNorm.weight").unwrap().try_astype(Dtype::F32).unwrap();
        assert_bits_eq(&st_ln, &bg.array("token_embd_norm.weight").unwrap(), "bert norm no +1");
        check_tok_eq(&bdir, &bg, "Hello, unable rusting!");
        for dev in [Device::Cpu, Device::Gpu] {
            let (mut a, mut b) = (BertModel::load(&bdir, dev).unwrap(), BertModel::from_gguf(&Gguf::open(&bout, dev).unwrap()).unwrap());
            a.exec_mode = ExecMode::Exact;
            b.exec_mode = ExecMode::Exact;
            assert_bits_eq(&a.forward(&s1).unwrap(), &b.forward(&s1).unwrap(), "bert fwd");
            assert_bits_eq(&a.embed(&s1, None, true).unwrap(), &b.embed(&s1, None, true).unwrap(), "bert embed");
            assert_bits_eq(&a.embed_batch(&[&s1, &s2], 0, Some(Pooling::Mean), true).unwrap(), &b.embed_batch(&[&s1, &s2], 0, Some(Pooling::Mean), true).unwrap(), "bert batch");
        }

        let rob_v = 704usize;
        let rob_cfg = make_bert_cfg(Some("RobertaModel"), "roberta", rob_v, 1, 1, "1e-5", "gelu_pytorch_tanh");
        let rdir = make_bert_dir("roberta", &rob_cfg, "roberta.", 1, rob_v, dt, true);
        write_roberta_bpe_tok(&rdir);
        let mut ropts = ConvertOptions::new(ot);
        ropts.pre_tokenizer = Some("qwen2".into());
        let rout = rdir.join("roberta.gguf");
        convert_hf_dir(&rdir, &rout, &ropts).unwrap();
        check_tok_eq(&rdir, &Gguf::open(&rout, Device::Cpu).unwrap(), "Hello world");
        for dev in [Device::Cpu, Device::Gpu] {
            let (a, b) = (BertModel::load(&rdir, dev).unwrap(), BertModel::from_gguf(&Gguf::open(&rout, dev).unwrap()).unwrap());
            assert_eq!(b.config.pos_id_offset, 2);
            assert_bits_eq(&a.embed(&s1, None, true).unwrap(), &b.embed(&s1, None, true).unwrap(), "roberta embed");
        }

        let xlm_cfg = make_bert_cfg(None, "xlm-roberta", V, 1, 1, "1e-5", "gelu_pytorch_tanh");
        let xdir = make_bert_dir("xlmr", &xlm_cfg, "", 1, V, dt, false);
        write_unigram_tok(&xdir, true);
        assert_eq!(hf_arch(&json::parse(&xlm_cfg).unwrap()).unwrap(), HfArch::Roberta);
        let xout = xdir.join("xlmr.gguf");
        convert_hf_dir(&xdir, &xout, &ConvertOptions::new(ot)).unwrap();
        let (em_x, tok_x) = EncoderModel::load_with_tokenizer(&xout, Device::Gpu).unwrap();
        let tok_x_hf = Tokenizer::from_file(xdir.join("tokenizer.json")).unwrap();
        assert_eq!(tok_x_hf.encode("hello world", true).unwrap(), tok_x.encode("hello world", true).unwrap());
        assert_eq!(tok_x_hf.encode_pair("hello", "world").unwrap(), tok_x.encode_pair("hello", "world").unwrap());
        assert_bits_eq(&EncoderModel::load(&xdir, Device::Gpu).unwrap().embed(&[0, 5, 6, 2], None, None, Some(true)).unwrap(), &em_x.embed(&[0, 5, 6, 2], None, None, Some(true)).unwrap(), "xlmr embed");

        let ndir = make_nomic_dir("nomic", dt == Dtype::F32, dt);
        let nout = ndir.join("nomic.gguf");
        convert_hf_dir(&ndir, &nout, &ConvertOptions::new(ot)).unwrap();
        let ng = Gguf::open(&nout, Device::Cpu).unwrap();
        assert_eq!(ng.get("nomic-bert.rope.dimension_count"), Some(&Value::U32(HD as u32)));
        assert_eq!(ng.get("nomic-bert.rope.freq_base"), Some(&Value::F32(1000.0)));
        assert_eq!(ng.get("nomic-bert.rope.scaling.type"), Some(&Value::String("none".into())));
        assert_eq!(ng.get("nomic-bert.pooling_type"), Some(&Value::U32(1)));
        assert_eq!(ng.get("nomic-bert.normalize_by_default"), Some(&Value::Bool(true)));
        for dev in [Device::Cpu, Device::Gpu] {
            let (m_st, m_gg) = (BertModel::load(&ndir, dev).unwrap(), BertModel::from_gguf(&Gguf::open(&nout, dev).unwrap()).unwrap());
            assert_bits_eq(&m_st.embed(&s1, None, true).unwrap(), &m_gg.embed(&s1, None, true).unwrap(), "nomic embed");
        }
    }
}

#[test]
fn t5_encoder_relu_and_geglu_round_trip_zero_ulp() {
    let (s1, s2) = ([4u32, 5, 6, 1], [4u32, 5, 6, 7, 4, 1]);
    for &(gated, with_archs) in &[(false, true), (true, false)] {
        for &(dt, ot) in &[(Dtype::F32, GgmlType::F32), (Dtype::BF16, GgmlType::BF16)] {
            let dir = make_t5_dir(&format!("t5-{gated}-{dt:?}"), gated, with_archs, dt);
            assert_eq!(lossless_outtype(&dir).unwrap(), ot);
            let out = dir.join("t5.gguf");
            convert_hf_dir(&dir, &out, &ConvertOptions::new(ot)).unwrap();
            let g = Gguf::open(&out, Device::Cpu).unwrap();
            assert_eq!(g.get("general.architecture"), Some(&Value::String("t5encoder".into())));
            assert_eq!(g.get("t5encoder.attention.key_length"), Some(&Value::U32(HD as u32)));
            assert_eq!(g.get("t5encoder.attention.relative_buckets_count"), Some(&Value::U32(if gated { H as u32 } else { 32 })));
            assert_eq!(g.get("tokenizer.ggml.padding_token_id"), Some(&Value::U32(0)));
            let st_fn = safetensors::SafeTensors::open(dir.join("model.safetensors"), Device::Cpu).unwrap().get("encoder.final_layer_norm.weight").unwrap().try_astype(Dtype::F32).unwrap();
            assert_bits_eq(&st_fn, &g.array("enc.output_norm.weight").unwrap(), "t5 norm no +1");
            check_tok_eq(&dir, &g, "hello world");
            for dev in [Device::Cpu, Device::Gpu] {
                let (mut a, mut b) = (T5EncoderModel::load(&dir, dev).unwrap(), T5EncoderModel::from_gguf(&Gguf::open(&out, dev).unwrap()).unwrap());
                a.exec_mode = ExecMode::Exact;
                b.exec_mode = ExecMode::Exact;
                assert_bits_eq(&a.forward(&s1).unwrap(), &b.forward(&s1).unwrap(), "t5 fwd");
                assert_bits_eq(&a.embed(&s1, None, None, true).unwrap(), &b.embed(&s1, None, None, true).unwrap(), "t5 embed");
                assert_bits_eq(&a.embed_batch(&[&s1, &s2], 0, None, None, true).unwrap(), &b.embed_batch(&[&s1, &s2], 0, None, None, true).unwrap(), "t5 batch");
            }
        }
    }
}

#[test]
fn gemma_embedding_zero_centred_norms_and_round_trip_zero_ulp() {
    let (s1, s2) = ([4u32, 5, 6, 7, 4, 5, 6, 7, 1], [4u32, 5, 6, 1]);
    for &(with_archs, model_prefix, dt, ot) in &[(true, false, Dtype::F32, GgmlType::F32), (false, true, Dtype::BF16, GgmlType::BF16)] {
        let dir = make_gemma_dir("gemma", with_archs, model_prefix, dt);
        assert_eq!(lossless_outtype(&dir).unwrap(), ot);
        let out = dir.join("gemma.gguf");
        convert_hf_dir(&dir, &out, &ConvertOptions::new(ot)).unwrap();
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        assert_eq!(g.get("general.architecture"), Some(&Value::String("gemma-embedding".into())));
        assert_eq!(g.get("gemma-embedding.attention.sliding_window"), Some(&Value::U32(4)));
        assert_eq!(g.get("gemma-embedding.rope.freq_base"), Some(&Value::F32(1_000_000.0)));
        assert_eq!(g.get("gemma-embedding.rope.freq_base_swa"), Some(&Value::F32(10_000.0)));
        assert_eq!(g.get("gemma-embedding.pooling_type"), Some(&Value::U32(1)));

        let st = safetensors::SafeTensors::open(dir.join("model.safetensors"), Device::Cpu).unwrap();
        let p = if model_prefix { "model." } else { "" };
        let check_plus_one = |hf_n: &str, gg_n: &str| {
            assert_eq!(g.info(gg_n).unwrap().ty, GgmlType::F32, "{gg_n} must be F32");
            let src = st.get(hf_n).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got = g.array(gg_n).unwrap().to_vec().unwrap();
            for (a, b) in src.into_iter().zip(got) {
                assert_eq!(reference::ops::add(a, 1.0).to_bits(), b.to_bits(), "{gg_n} w+1");
            }
        };
        check_plus_one(&format!("{p}norm.weight"), "output_norm.weight");
        for (hf_p, gg_p) in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "post_attention_norm"),
            ("pre_feedforward_layernorm", "ffn_norm"),
            ("post_feedforward_layernorm", "post_ffw_norm"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
        ] {
            check_plus_one(&format!("{p}layers.0.{hf_p}.weight"), &format!("blk.0.{gg_p}.weight"));
        }

        for dev in [Device::Cpu, Device::Gpu] {
            let (mut m_st, mut m_gg) = (GemmaEncoderModel::load(&dir, dev).unwrap(), GemmaEncoderModel::from_gguf(&Gguf::open(&out, dev).unwrap()).unwrap());
            m_st.exec_mode = ExecMode::Exact;
            m_gg.exec_mode = ExecMode::Exact;
            assert_bits_eq(&m_st.forward(&s1).unwrap(), &m_gg.forward(&s1).unwrap(), "gemma fwd");
            assert_bits_eq(&m_st.embed(&s1, None, Some(8), true).unwrap(), &m_gg.embed(&s1, None, Some(8), true).unwrap(), "gemma embed mrl");
            assert_bits_eq(&m_st.embed_batch(&[&s1, &s2], 0, None, None, true).unwrap(), &m_gg.embed_batch(&[&s1, &s2], 0, None, None, true).unwrap(), "gemma batch");
        }
    }
}

fn attach_st_layout(dir: &Path, pooling_json: &str, dt: Dtype) {
    let st = "sentence_transformers.models";
    std::fs::write(
        dir.join("modules.json"),
        format!(r#"[{{"idx":0,"path":"","type":"{st}.Transformer"}},{{"idx":1,"path":"1_Pooling","type":"{st}.Pooling"}},{{"idx":2,"path":"2_Dense","type":"{st}.Dense"}},{{"idx":3,"path":"3_Dense","type":"{st}.Dense"}},{{"idx":4,"path":"4_Dense","type":"{st}.Dense"}},{{"idx":5,"path":"","type":"{st}.Normalize"}}]"#),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::write(dir.join("1_Pooling/config.json"), pooling_json).unwrap();
    for (rel, in_d, out_d, with_bias, seed) in [("2_Dense", D, 24usize, true, 700u64), ("3_Dense", 24, 20, false, 710), ("4_Dense", 20, 12, true, 720)] {
        let dd = dir.join(rel);
        std::fs::create_dir_all(&dd).unwrap();
        std::fs::write(dd.join("config.json"), r#"{"activation_function":"torch.nn.modules.linear.Identity"}"#).unwrap();
        let mut t = vec![("linear.weight".to_string(), arr(&[out_d, in_d], seed, 0.2, 0.0, dt))];
        if with_bias {
            t.push(("linear.bias".to_string(), arr(&[out_d], seed + 1, 0.05, 0.0, dt)));
        }
        save_tensors(&dd.join("model.safetensors"), &t);
    }
}

#[test]
fn sentence_transformers_layout_pooling_dense_chain_and_input_protection() {
    let seq = [2u32, 5, 6, 7, 3];
    for (pjson, code) in [
        (r#"{"pooling_mode":"none"}"#, 0u32),
        (r#"{"pooling_mode_mean_tokens":true}"#, 1),
        (r#"{"pooling_mode_cls_token":true}"#, 2),
        (r#"{"pooling_mode_lasttoken":true}"#, 3),
    ] {
        let cfg = make_bert_cfg(None, "bert", V, 2, 0, "1e-12", "gelu_pytorch_tanh");
        let dir = make_bert_dir(&format!("st-bert-{code}"), &cfg, "", 2, V, Dtype::BF16, false);
        write_wordpiece_tok(&dir);
        attach_st_layout(&dir, pjson, Dtype::BF16);
        assert_eq!(lossless_outtype(&dir).unwrap(), GgmlType::BF16);
        let out = dir.join("st.gguf");
        convert_hf_dir(&dir, &out, &ConvertOptions::new(GgmlType::BF16)).unwrap();
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        assert_eq!(g.get("bert.pooling_type"), Some(&Value::U32(code)));
        assert_eq!(g.get("bert.normalize_by_default"), Some(&Value::Bool(true)));
        assert!(g.info("dense_2.weight").is_some() && g.info("dense_2.bias").is_some());
        assert!(g.info("dense_3.weight").is_some() && g.info("dense_3.bias").is_none());
        assert!(g.info("dense_4.weight").is_some() && g.info("dense_4.bias").is_some());
        if code != 0 {
            for dev in [Device::Cpu, Device::Gpu] {
                let (st_m, gg_m) = (EncoderModel::load(&dir, dev).unwrap(), EncoderModel::load(&out, dev).unwrap());
                assert_eq!(gg_m.embedding_dim(), 12);
                assert_bits_eq(&st_m.embed(&seq, None, None, None).unwrap(), &gg_m.embed(&seq, None, None, None).unwrap(), "st-bert");
            }
        }
        if code == 1 {
            for rel in ["modules.json", "1_Pooling/config.json", "2_Dense/model.safetensors"] {
                let target = dir.join(rel);
                let before = std::fs::read(&target).unwrap();
                let err = convert_hf_dir(&dir, &target, &ConvertOptions::new(GgmlType::BF16)).unwrap_err();
                assert!(matches!(err, Error::InvalidArgument(_)) && err.to_string().contains("is one of the input files"), "{err}");
                assert_eq!(std::fs::read(&target).unwrap(), before);
            }
        }
    }

    let t5_st = make_t5_dir("st-t5", true, true, Dtype::F32);
    attach_st_layout(&t5_st, r#"{"pooling_mode_mean_tokens":true}"#, Dtype::F32);
    let t5_out = t5_st.join("t5-st.gguf");
    convert_hf_dir(&t5_st, &t5_out, &ConvertOptions::new(GgmlType::F32)).unwrap();
    assert_bits_eq(
        &EncoderModel::load(&t5_st, Device::Gpu).unwrap().embed(&[4, 5, 6, 1], None, None, None).unwrap(),
        &EncoderModel::load(&t5_out, Device::Gpu).unwrap().embed(&[4, 5, 6, 1], None, None, None).unwrap(),
        "st-t5",
    );

    let gem_st = make_gemma_dir("st-gemma", true, false, Dtype::F32);
    attach_st_layout(&gem_st, r#"{"pooling_mode_mean_tokens":true}"#, Dtype::F32);
    let gem_out = gem_st.join("gemma-st.gguf");
    convert_hf_dir(&gem_st, &gem_out, &ConvertOptions::new(GgmlType::F32)).unwrap();
    assert_bits_eq(
        &EncoderModel::load(&gem_st, Device::Gpu).unwrap().embed(&[4, 5, 6, 1], None, Some(8), None).unwrap(),
        &EncoderModel::load(&gem_out, Device::Gpu).unwrap().embed(&[4, 5, 6, 1], None, Some(8), None).unwrap(),
        "st-gemma",
    );
}

#[test]
fn encoder_and_sentence_transformers_refusals_fail_closed() {
    let base_cfg = make_bert_cfg(Some("BertModel"), "bert", V, 2, 0, "1e-12", "gelu");
    let good = make_bert_dir("good-src", &base_cfg, "", 2, V, Dtype::F32, false);
    let st_good = safetensors::SafeTensors::open(good.join("model.safetensors"), Device::Cpu).unwrap();
    let dummy_st = std::fs::read(good.join("model.safetensors")).unwrap();

    let q_cfg = format!(r#"{{"model_type":"bert","quantization_config":{{"bits":4}},"hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},"vocab_size":{V}}}"#);
    let m_cfg = format!(r#"{{"model_type":"bert","vision_config":{{}},"hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},"vocab_size":{V}}}"#);
    for (tag, cfg_json, needle) in [
        ("modern-a", r#"{"architectures":["ModernBertModel"],"model_type":"modernbert"}"#, "no GGUF target"),
        ("modern-m", r#"{"model_type":"modernbert"}"#, "no GGUF target"),
        ("neo-m", r#"{"model_type":"neobert"}"#, "no GGUF target"),
        ("euro-m", r#"{"model_type":"eurobert"}"#, "no GGUF target"),
        ("jina", r#"{"model_type":"bert","position_embedding_type":"alibi"}"#, "position_embedding_type"),
        ("rerank1", r#"{"architectures":["BertForSequenceClassification"],"model_type":"bert"}"#, "reranker"),
        ("rerank2", r#"{"model_type":"bert","sbert_ce_default_activation_function":"Sigmoid"}"#, "reranker"),
        ("gemma-c", r#"{"model_type":"gemma3_text"}"#, "causal"),
        ("quant", q_cfg.as_str(), "multimodal or quantised"),
        ("mm", m_cfg.as_str(), "multimodal or quantised"),
    ] {
        let d = tmp(tag);
        std::fs::write(d.join("config.json"), cfg_json).unwrap();
        std::fs::write(d.join("model.safetensors"), &dummy_st).unwrap();
        let out = d.join("out.gguf");
        let err = convert_hf_dir(&d, &out, &ConvertOptions::new(GgmlType::F32)).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)) && err.to_string().contains(needle), "{tag}: {err}");
        assert!(!out.exists());
    }

    // Decoder + `modules.json` stays refused; encoder + `embedding_config.json` stays refused.
    let dec = tmp("dec-modules");
    std::fs::write(dec.join("config.json"), format!(r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{FF},"vocab_size":{V}}}"#)).unwrap();
    std::fs::write(dec.join("model.safetensors"), &dummy_st).unwrap();
    std::fs::write(dec.join("modules.json"), "[]").unwrap();
    assert!(convert_hf_dir(&dec, &dec.join("o.gguf"), &ConvertOptions::new(GgmlType::F16)).unwrap_err().to_string().contains("sentence-transformers pooling"));

    let emb_cfg = make_bert_dir("enc-embcfg", &base_cfg, "", 2, V, Dtype::F32, false);
    write_wordpiece_tok(&emb_cfg);
    std::fs::write(emb_cfg.join("embedding_config.json"), "{}").unwrap();
    assert!(convert_hf_dir(&emb_cfg, &emb_cfg.join("o.gguf"), &ConvertOptions::new(GgmlType::F32)).unwrap_err().to_string().contains("sentence-transformers pooling"));

    // Non-Identity Dense `activation_function` is refused fail-closed.
    let tanh_st = make_bert_dir("st-tanh", &base_cfg, "", 2, V, Dtype::F32, false);
    write_wordpiece_tok(&tanh_st);
    attach_st_layout(&tanh_st, r#"{"pooling_mode_mean_tokens":true}"#, Dtype::F32);
    std::fs::write(tanh_st.join("2_Dense/config.json"), r#"{"activation_function":"torch.nn.modules.activation.Tanh"}"#).unwrap();
    assert!(convert_hf_dir(&tanh_st, &tanh_st.join("o.gguf"), &ConvertOptions::new(GgmlType::F32)).unwrap_err().to_string().contains("Dense activation_function"));

    // Unknown tensor (`classifier.weight`) and missing required norm (`token_embd_norm.weight`).
    let unk_dir = tmp("unk-tensor");
    std::fs::write(unk_dir.join("config.json"), &base_cfg).unwrap();
    write_wordpiece_tok(&unk_dir);
    let mut bad_t: Vec<(String, Array)> = st_good.tensors().iter().map(|i| (i.name.clone(), st_good.get(&i.name).unwrap())).collect();
    bad_t.push(("classifier.weight".into(), arr(&[1, D], 99, 0.2, 0.0, Dtype::F32)));
    save_tensors(&unk_dir.join("model.safetensors"), &bad_t);
    assert!(convert_hf_dir(&unk_dir, &unk_dir.join("o.gguf"), &ConvertOptions::new(GgmlType::F32)).unwrap_err().to_string().contains("classifier.weight"));

    let miss_dir = tmp("miss-norm");
    std::fs::write(miss_dir.join("config.json"), &base_cfg).unwrap();
    write_wordpiece_tok(&miss_dir);
    let no_norm: Vec<(String, Array)> = st_good.tensors().iter().filter(|t| t.name != "embeddings.LayerNorm.weight").map(|t| (t.name.clone(), st_good.get(&t.name).unwrap())).collect();
    save_tensors(&miss_dir.join("model.safetensors"), &no_norm);
    assert!(convert_hf_dir(&miss_dir, &miss_dir.join("o.gguf"), &ConvertOptions::new(GgmlType::F32)).unwrap_err().to_string().contains("no tensor maps to token_embd_norm.weight"));

    // Non-finite weight and F16 overflow fail closed and preserve an existing output file.
    for (tag, bad_val, ot, needle) in [("nonfinite", f32::NAN, GgmlType::F32, "non-finite value"), ("f16-ovf", 70_000.0_f32, GgmlType::F16, "overflows F16")] {
        let d = tmp(tag);
        std::fs::write(d.join("config.json"), &base_cfg).unwrap();
        write_wordpiece_tok(&d);
        let t: Vec<(String, Array)> = st_good
            .tensors()
            .iter()
            .map(|i| {
                let a = if i.name == "embeddings.word_embeddings.weight" {
                    let mut v = st_good.get(&i.name).unwrap().to_vec().unwrap();
                    v[3] = bad_val;
                    Array::from_slice(&v, &[V, D], Device::Cpu).unwrap()
                } else {
                    st_good.get(&i.name).unwrap()
                };
                (i.name.clone(), a)
            })
            .collect();
        save_tensors(&d.join("model.safetensors"), &t);
        let out = d.join("existing.gguf");
        std::fs::write(&out, b"keep-me").unwrap();
        let e = convert_hf_dir(&d, &out, &ConvertOptions::new(ot)).unwrap_err();
        assert!(e.to_string().contains(needle), "{tag}: {e}");
        assert_eq!(std::fs::read(&out).unwrap(), b"keep-me");
    }
}
