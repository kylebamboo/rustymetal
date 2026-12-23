//! `Tokenizer::encode_pair`: BertProcessing, RobertaProcessing, TemplateProcessing `pair`,
//! and the GGUF architecture rule. No checkpoint download.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::Error;

fn from_json(s: &str) -> Result<Tokenizer, Error> {
    Tokenizer::from_json(&rustymetal::json::parse_bytes(s.as_bytes())?)
}

fn wordpiece(post: &str) -> String {
    format!(
        r###"{{
          "version": "1.0",
          "normalizer": {{ "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true }},
          "pre_tokenizer": {{ "type": "BertPreTokenizer" }},
          "post_processor": {post},
          "decoder": {{ "type": "WordPiece", "prefix": "##", "cleanup": true }},
          "model": {{ "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
            "vocab": {{ "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "a": 6 }} }}
        }}"###
    )
}

#[test]
fn bert_processing_pair_keeps_single_sequence_wrap() {
    let tok = from_json(&wordpiece(r#"{ "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] }"#)).unwrap();
    assert_eq!(tok.encode("hello world", true).unwrap(), vec![1, 4, 5, 2]);
    assert_eq!(tok.encode_pair("hello", "world").unwrap(), (vec![1, 4, 2, 5, 2], vec![0, 0, 0, 1, 1]));
    assert_eq!(tok.encode_pair("hello world", "a").unwrap(), (vec![1, 4, 5, 2, 6, 2], vec![0, 0, 0, 0, 1, 1]));
}

#[test]
fn roberta_processing_pair_inserts_the_extra_sep_and_type_zero() {
    let tok = from_json(&wordpiece(r#"{ "type": "RobertaProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] }"#)).unwrap();
    assert_eq!(tok.encode("hello", true).unwrap(), vec![1, 4, 2]);
    assert_eq!(tok.encode_pair("hello", "world").unwrap(), (vec![1, 4, 2, 2, 5, 2], vec![0, 0, 0, 0, 0, 0]));
}

#[test]
fn template_processing_pair_keeps_each_type_id() {
    let post = r#"{
      "type": "TemplateProcessing",
      "single": [
        { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
        { "Sequence": { "id": "A", "type_id": 0 } },
        { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
      ],
      "pair": [
        { "SpecialToken": { "id": "[CLS]", "type_id": 3 } },
        { "Sequence": { "id": "A", "type_id": 4 } },
        { "SpecialToken": { "id": "[SEP]", "type_id": 5 } },
        { "Sequence": { "id": "B", "type_id": 6 } },
        { "SpecialToken": { "id": "[SEP]", "type_id": 8 } }
      ],
      "special_tokens": {
        "[CLS]": { "id": "[CLS]", "ids": [1], "tokens": ["[CLS]"] },
        "[SEP]": { "id": "[SEP]", "ids": [2], "tokens": ["[SEP]"] }
      }
    }"#;
    let tok = from_json(&wordpiece(post)).unwrap();
    assert_eq!(tok.encode("hello world", true).unwrap(), vec![1, 4, 5, 2]);
    assert_eq!(tok.encode_pair("hello", "world").unwrap(), (vec![1, 4, 2, 5, 2], vec![3, 4, 5, 6, 8]));
}

#[test]
fn missing_or_empty_pair_is_unsupported_and_single_encode_stays() {
    let single = r#"{
      "type": "TemplateProcessing",
      "single": [
        { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
        { "Sequence": { "id": "A", "type_id": 0 } },
        { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
      ],
      "special_tokens": {
        "[CLS]": { "id": "[CLS]", "ids": [1], "tokens": ["[CLS]"] },
        "[SEP]": { "id": "[SEP]", "ids": [2], "tokens": ["[SEP]"] }
      }
    }"#;
    let tok = from_json(&wordpiece(single)).unwrap();
    assert_eq!(tok.encode("hello", true).unwrap(), vec![1, 4, 2]);
    let err = tok.encode_pair("hello", "world").unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("no pair template")), "{err}");

    let empty = single.replacen("\"special_tokens\"", "\"pair\": [], \"special_tokens\"", 1);
    let tok = from_json(&wordpiece(&empty)).unwrap();
    assert_eq!(tok.encode("hello", true).unwrap(), vec![1, 4, 2]);
    assert!(matches!(tok.encode_pair("hello", "world"), Err(Error::Unsupported(_))));
}

#[test]
fn template_pair_requires_type_id() {
    let post = r#"{
      "type": "TemplateProcessing",
      "single": [ { "Sequence": { "id": "A", "type_id": 0 } } ],
      "pair": [ { "SpecialToken": { "id": "[CLS]" } }, { "Sequence": { "id": "A" } } ],
      "special_tokens": { "[CLS]": { "id": "[CLS]", "ids": [1], "tokens": ["[CLS]"] } }
    }"#;
    let Err(err) = from_json(&wordpiece(post)) else {
        panic!("expected a format error");
    };
    assert!(matches!(err, Error::Format(ref m) if m.contains("type_id")), "{err}");
}

#[test]
fn unigram_without_pair_keeps_its_single_sequence() {
    let ug = r#"{
      "version": "1.0",
      "normalizer": { "type": "NFC" },
      "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
        { "type": "WhitespaceSplit" },
        { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true }
      ]},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{ "Sequence": { "id": "A", "type_id": 0 } }, { "SpecialToken": { "id": "</s>", "type_id": 0 } }],
        "special_tokens": { "</s>": { "id": "</s>", "ids": [1], "tokens": ["</s>"] } }
      },
      "decoder": { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true },
      "added_tokens": [
        { "id": 0, "content": "<pad>", "special": true, "normalized": false },
        { "id": 1, "content": "</s>", "special": true, "normalized": false },
        { "id": 2, "content": "<unk>", "special": true, "normalized": false }
      ],
      "model": { "type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["▁", -5.0], ["▁hello", -1.0], ["▁world", -1.2]
      ]}
    }"#;
    let tok = from_json(ug).unwrap();
    assert_eq!(tok.encode("hello world", true).unwrap(), vec![4, 5, 1]);
    assert!(matches!(tok.encode_pair("hello", "world"), Err(Error::Unsupported(_))));
}

fn wp_header(arch: Option<&str>, bos: u32, sep: u32, add_sep: bool) -> Header {
    let tokens = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "hello", "world", "a"];
    let mut metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("bert".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens.iter().map(|s| (*s).to_string()).collect()))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(bos)),
        ("tokenizer.ggml.seperator_token_id".into(), Value::U32(sep)),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(3)),
        ("tokenizer.ggml.add_sep_token".into(), Value::Bool(add_sep)),
    ];
    if let Some(arch) = arch {
        metadata.push(("general.architecture".into(), Value::String(arch.into())));
    }
    Header { version: 3, alignment: 32, data_start: 0, metadata, tensors: vec![] }
}

#[test]
fn gguf_wordpiece_pair_follows_architecture_not_vocab_strings() {
    let bert = Tokenizer::from_gguf_header(&wp_header(Some("bert"), 1, 2, true)).unwrap();
    assert_eq!(bert.encode("hello", true).unwrap(), vec![1, 4, 2]);
    assert_eq!(bert.encode_pair("hello", "world").unwrap(), (vec![1, 4, 2, 5, 2], vec![0, 0, 0, 1, 1]));

    let roberta = Tokenizer::from_gguf_header(&wp_header(Some("roberta"), 1, 2, true)).unwrap();
    assert_eq!(roberta.encode("hello", true).unwrap(), vec![1, 4, 2]);
    assert_eq!(roberta.encode_pair("hello", "world").unwrap(), (vec![1, 4, 2, 2, 5, 2], vec![0; 6]));

    let xlm = Tokenizer::from_gguf_header(&wp_header(Some("xlm-roberta"), 1, 2, true)).unwrap();
    assert_eq!(xlm.encode_pair("a", "a").unwrap().1, vec![0; 6]);

    // Stored ids, not the "[CLS]" / "[SEP]" strings at indexes 1 and 2.
    let stored = Tokenizer::from_gguf_header(&wp_header(Some("bert"), 4, 5, true)).unwrap();
    let (ids, types) = stored.encode_pair("a", "a").unwrap();
    assert_eq!((ids, types), (vec![4, 6, 5, 6, 5], vec![0, 0, 0, 1, 1]));

    for arch in [Some("nomic-bert"), Some("jina-bert-v2"), Some("modernbert"), None] {
        let tok = Tokenizer::from_gguf_header(&wp_header(arch, 1, 2, true)).unwrap();
        assert_eq!(tok.encode("hello", true).unwrap(), vec![1, 4, 2], "{arch:?}");
        assert!(matches!(tok.encode_pair("hello", "world"), Err(Error::Unsupported(_))), "{arch:?}");
    }

    let no_sep = Tokenizer::from_gguf_header(&wp_header(Some("bert"), 1, 2, false)).unwrap();
    assert_eq!(no_sep.encode("hello", true).unwrap(), vec![1, 4]);
    assert!(matches!(no_sep.encode_pair("hello", "world"), Err(Error::Unsupported(_))));
}

fn ug_header(arch: &str, extra: Vec<(&str, Value)>) -> Header {
    let toks = ["<pad>", "</s>", "<unk>", "▁", "▁hello", "▁world", "h", "e", "l", "o", "<extra_id_0>", "lo"];
    let types = vec![3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 3, 1];
    let scores = vec![0.0, 0.0, 0.0, -3.0, -1.0, -1.2, -4.0, -4.0, -4.0, -4.0, 0.0, -2.5];
    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("tokenizer.ggml.model".into(), Value::String("t5".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks.iter().map(|s| (*s).to_string()).collect()))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(scores))),
        ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true)),
        ("tokenizer.ggml.remove_extra_whitespaces".into(), Value::Bool(true)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
    ];
    for (k, v) in extra {
        metadata.retain(|(key, _)| key != k);
        metadata.push((k.to_string(), v));
    }
    Header { version: 3, alignment: 32, data_start: 0, metadata, tensors: vec![] }
}

#[test]
fn gguf_unigram_roberta_pair_uses_stored_ids() {
    let tok = Tokenizer::from_gguf_header(&ug_header("xlm-roberta", vec![])).unwrap();
    assert_eq!(tok.encode("hello", true).unwrap(), vec![0, 4, 1]);
    assert_eq!(tok.encode_pair("hello", "world").unwrap(), (vec![0, 4, 1, 1, 5, 1], vec![0; 6]));

    let spelled = Tokenizer::from_gguf_header(&ug_header("roberta", vec![("tokenizer.ggml.separator_token_id", Value::U32(11))])).unwrap();
    assert_eq!(spelled.encode_pair("hello", "world").unwrap().0, vec![0, 4, 11, 11, 5, 11]);

    let t5 = Tokenizer::from_gguf_header(&ug_header("t5", vec![])).unwrap();
    assert_eq!(t5.encode("hello world", true).unwrap(), vec![0, 4, 5, 1]);
    assert!(matches!(t5.encode_pair("hello", "world"), Err(Error::Unsupported(_))));

    let no_bos = Tokenizer::from_gguf_header(&ug_header("xlm-roberta", vec![("tokenizer.ggml.add_bos_token", Value::Bool(false))])).unwrap();
    assert!(matches!(no_bos.encode_pair("hello", "world"), Err(Error::Unsupported(_))));

    let bad = Tokenizer::from_gguf_header(&ug_header("xlm-roberta", vec![("tokenizer.ggml.separator_token_id", Value::Bool(true))]));
    assert!(matches!(bad, Err(Error::Format(_))));
}
