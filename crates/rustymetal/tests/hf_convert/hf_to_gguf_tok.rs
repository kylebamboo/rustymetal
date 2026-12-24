//! WordPiece and Unigram `tokenizer.json` to GGUF metadata to `Tokenizer::from_gguf`,
//! compared with `Tokenizer::from_file`. No tensor data.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

use rustymetal::gguf::{ArrayValue, Gguf, Value};
use rustymetal::hf_to_gguf::tokenizer_gguf_metadata;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::Device;
use std::path::Path;

fn tmp(name: &str) -> TmpPath {
    TmpPath::dir("rustymetal-hf2gguf", name)
}

pub(super) fn metadata_gguf(dir: &Path, md: &[(String, Value)]) -> Gguf {
    let path = dir.join("tok.gguf");
    let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    rustymetal::gguf_write::GgufWriter::new(f, md, vec![]).unwrap().finish().unwrap();
    Gguf::open(&path, Device::Cpu).unwrap()
}

fn md_str<'a>(g: &'a Gguf, key: &str) -> &'a str {
    g.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("missing {key}"))
}

/// WordPiece `tokenizer.json` (no tensors) becomes GGUF `"bert"` metadata. `Tokenizer::from_gguf`
/// matches `Tokenizer::from_file` on the same strings, including cls/sep and BertNormalizer.
#[test]
fn wordpiece_tokenizer_round_trips_through_gguf_metadata() {
    let dir = tmp("wp-tok");
    let pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "cafe", "naive", "un", "##aff", "##able", "play", "##ing", ",", "!", ".", "你", "好"];
    let vocab = pieces.iter().enumerate().map(|(i, t)| format!("{t:?}: {i}")).collect::<Vec<_>>().join(", ");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r###"{{
                "normalizer": {{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true}},
                "pre_tokenizer": {{"type": "BertPreTokenizer"}},
                "model": {{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": {{ {vocab} }}}},
                "post_processor": {{"type": "BertProcessing", "cls": ["[CLS]", 2], "sep": ["[SEP]", 3]}},
                "decoder": {{"type": "WordPiece", "prefix": "##", "cleanup": true}},
                "added_tokens": [
                    {{"id": 0, "content": "[PAD]", "special": true}},
                    {{"id": 1, "content": "[UNK]", "special": true}},
                    {{"id": 2, "content": "[CLS]", "special": true}},
                    {{"id": 3, "content": "[SEP]", "special": true}},
                    {{"id": 4, "content": "[MASK]", "special": true}}
                ]
            }}"###
        ),
    )
    .unwrap();
    // A sentencepiece file next to WordPiece tokenizer.json is not the BPE refusal.
    std::fs::write(dir.join("tokenizer.model"), b"not-a-real-model").unwrap();
    let md = tokenizer_gguf_metadata(&dir, pieces.len()).unwrap();
    let g = metadata_gguf(&dir, &md);
    assert_eq!(md_str(&g, "tokenizer.ggml.model"), "bert");
    assert!(g.get("tokenizer.ggml.pre").is_none(), "the pre-tokenizer fingerprint stays BPE-only");
    let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).unwrap();
    let types = g.get("tokenizer.ggml.token_type").and_then(Value::as_array).and_then(ArrayValue::as_i32s).unwrap();
    assert_eq!((toks[1].as_str(), types[1]), ("[UNK]", 2));
    assert_eq!((toks[2].as_str(), types[2]), ("[CLS]", 3));
    assert_eq!(toks[5].as_str(), "▁hello");
    assert_eq!(toks[10].as_str(), "aff");
    assert_eq!(g.get("tokenizer.ggml.unknown_token_id"), Some(&Value::U32(1)));
    assert_eq!(g.get("tokenizer.ggml.bos_token_id"), Some(&Value::U32(2)));
    assert_eq!(g.get("tokenizer.ggml.seperator_token_id"), Some(&Value::U32(3)));
    assert_eq!(g.get("tokenizer.ggml.add_sep_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.normalizer.lowercase"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.normalizer.strip_accents"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.clean_spaces"), Some(&Value::Bool(true)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    for s in ["Café\tnaïve, UNAFFABLE\x07 playing 你好world! unxyz", "Hello, unaffable playing!", "hello world"] {
        assert_eq!(hf.encode(s, true).unwrap(), gg.encode(s, true).unwrap(), "{s:?} add specials");
        assert_eq!(hf.encode(s, false).unwrap(), gg.encode(s, false).unwrap(), "{s:?}");
    }
    let ids = hf.encode("Hello, unaffable playing!", true).unwrap();
    assert_eq!(hf.decode(&ids, true).unwrap(), gg.decode(&ids, true).unwrap());
}

/// A cased WordPiece (lowercase and strip_accents both false) must write those flags. The GGUF
/// loader's defaults are lowercase on, and strip_accents follows lowercase.
#[test]
fn wordpiece_cased_normalizer_flags_round_trip() {
    let dir = tmp("wp-cased");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": false, "strip_accents": false},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "Café": 3, "Hello": 4, "你": 5}},
            "post_processor": {"type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2]},
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "special": true},
                {"id": 1, "content": "[CLS]", "special": true},
                {"id": 2, "content": "[SEP]", "special": true}
            ]
        }"#,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 6).unwrap());
    // No continuation piece was stripped, so this is the `"wpm"` label. The loader still
    // sees the leading ▁ and uses the phantom-space WordPiece.
    assert_eq!(md_str(&g, "tokenizer.ggml.model"), "wpm");
    let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).unwrap();
    assert_eq!(toks[3].as_str(), "▁Café");
    assert_eq!(g.get("tokenizer.ggml.normalizer.lowercase"), Some(&Value::Bool(false)));
    assert_eq!(g.get("tokenizer.ggml.normalizer.strip_accents"), Some(&Value::Bool(false)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    // `\u{7}` is a control `clean_text` drops; `你` is spaced by `handle_chinese_chars`.
    for s in ["Café Hello", "Café\u{7}你 Hello"] {
        assert_eq!(hf.encode(s, true).unwrap(), gg.encode(s, true).unwrap(), "{s:?}");
    }
}

/// An already `▁`-prefixed WordPiece vocabulary is `"wpm"` and is not prefixed again.
#[test]
fn wordpiece_phantom_vocabulary_is_wpm() {
    let dir = tmp("wp-wpm");
    std::fs::write(
        dir.join("tokenizer.json"),
        r###"{
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": false, "strip_accents": false},
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "vocab": {"[UNK]": 0, "▁hello": 1, "world": 2}},
            "added_tokens": [{"id": 0, "content": "[UNK]", "special": true}]
        }"###,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 3).unwrap());
    assert_eq!(md_str(&g, "tokenizer.ggml.model"), "wpm");
    let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).unwrap();
    assert_eq!(toks[1].as_str(), "▁hello");
    assert_eq!(toks[2].as_str(), "▁world");
    assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(false)));
    assert_eq!(g.get("tokenizer.ggml.add_sep_token"), Some(&Value::Bool(false)));
    assert_eq!(g.get("tokenizer.ggml.normalizer.lowercase"), Some(&Value::Bool(false)));
    // "world" is a surface piece. "▁hello" is the already-phantom piece and is not what HF looks up.
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(hf.encode("world", false).unwrap(), gg.encode("world", false).unwrap());
    let ids = hf.encode("world", false).unwrap();
    assert_eq!(hf.decode(&ids, true).unwrap(), gg.decode(&ids, true).unwrap());
}

/// Unigram `tokenizer.json` becomes GGUF `"t5"` metadata and encodes as `Tokenizer::from_file`.
#[test]
fn unigram_tokenizer_round_trips_through_gguf_metadata() {
    let dir = tmp("ug-tok");
    // Identity charsmap: trie of one zero unit, so both normalisers leave the text alone.
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": "BAAAAAAAAAA="},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}
            },
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true, "normalized": false},
                {"id": 1, "content": "</s>", "special": true, "normalized": false},
                {"id": 2, "content": "<unk>", "special": true, "normalized": false}
            ],
            "model": {"type": "Unigram", "unk_id": 2, "vocab": [
                ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["▁", -3.0], ["▁hello", -1.0],
                ["▁world", -1.2], ["h", -4.0], ["e", -4.0], ["l", -4.0], ["o", -4.0], ["lo", -2.5]
            ]}
        }"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "</s>", "unk_token": "<unk>"}"#).unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 11).unwrap());
    assert_eq!(md_str(&g, "tokenizer.ggml.model"), "t5");
    let types = g.get("tokenizer.ggml.token_type").and_then(Value::as_array).and_then(ArrayValue::as_i32s).unwrap();
    assert_eq!(types, &[3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1]);
    let scores = g.get("tokenizer.ggml.scores").and_then(Value::as_array).and_then(ArrayValue::as_f32s).unwrap();
    assert_eq!(scores[4], -1.0);
    match g.get("tokenizer.ggml.precompiled_charsmap").and_then(Value::as_array) {
        Some(ArrayValue::U8(b)) => assert_eq!(b, &[4, 0, 0, 0, 0, 0, 0, 0]),
        other => panic!("charsmap: {other:?}"),
    }
    assert_eq!(g.get("tokenizer.ggml.unknown_token_id"), Some(&Value::U32(2)));
    assert_eq!(g.get("tokenizer.ggml.eos_token_id"), Some(&Value::U32(1)));
    assert_eq!(g.get("tokenizer.ggml.add_eos_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(false)));
    assert_eq!(g.get("tokenizer.ggml.add_space_prefix"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.remove_extra_whitespaces"), Some(&Value::Bool(false)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    for s in ["hello", "hello world", "helo", "hello</s>world"] {
        assert_eq!(hf.encode(s, true).unwrap(), gg.encode(s, true).unwrap(), "{s:?} add specials");
        assert_eq!(hf.encode(s, false).unwrap(), gg.encode(s, false).unwrap(), "{s:?}");
    }
}

/// WhitespaceSplit is the GGUF `remove_extra_whitespaces` flag: repeated spaces collapse.
#[test]
fn unigram_whitespace_split_sets_remove_extra_whitespaces() {
    let dir = tmp("ug-ws");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true}
            ]},
            "post_processor": null,
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true, "normalized": false}],
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [
                ["<unk>", 0.0], ["▁", -3.0], ["▁hello", -1.0], ["▁world", -1.2]
            ]}
        }"#,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 4).unwrap());
    assert_eq!(g.get("tokenizer.ggml.remove_extra_whitespaces"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.add_eos_token"), Some(&Value::Bool(false)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(hf.encode("  hello   world ", false).unwrap(), gg.encode("  hello   world ", false).unwrap());
}

#[test]
fn tokenizer_model_file_still_blocks_bpe_only() {
    let dir = tmp("bpe-spm");
    std::fs::write(dir.join("tokenizer.json"), r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#).unwrap();
    std::fs::write(dir.join("tokenizer.model"), b"x").unwrap();
    let err = tokenizer_gguf_metadata(&dir, 1).unwrap_err();
    assert!(err.to_string().contains("sentencepiece"), "{err}");
    let dir = tmp("not-bpe");
    std::fs::write(dir.join("tokenizer.json"), r#"{"model": {"type": "WordLevel", "vocab": {"a": 0}}}"#).unwrap();
    let err = tokenizer_gguf_metadata(&dir, 1).unwrap_err();
    assert!(err.to_string().contains("WordLevel"), "{err}");
}

fn expect_unsup(name: &str, body: &str, vocab: usize, needle: &str) {
    let dir = tmp(name);
    std::fs::write(dir.join("tokenizer.json"), body).unwrap();
    let err = tokenizer_gguf_metadata(&dir, vocab).unwrap_err();
    assert!(err.to_string().contains(needle), "{name}: {err}");
}

fn wp_body(normalizer: &str, pre: &str, extra_model: &str) -> String {
    format!(
        r#"{{"normalizer": {normalizer}, "pre_tokenizer": {pre}, "model": {{"type": "WordPiece", "unk_token": "[UNK]", {extra_model}"vocab": {{"[UNK]": 0, "hello": 1}}}}, "added_tokens": [{{"id": 0, "content": "[UNK]", "special": true}}]}}"#
    )
}

/// Each shape the GGUF `"bert"`/`"wpm"` loader cannot reproduce is refused.
#[test]
fn wordpiece_refuses_normalizer_and_pretokenizer_shapes() {
    let bert = r#"{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true}"#;
    let cases = [
        ("wp-clean-off", wp_body(r#"{"type": "BertNormalizer", "clean_text": false, "handle_chinese_chars": true}"#, "null", ""), "clean_text"),
        ("wp-cjk-off", wp_body(r#"{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": false}"#, "null", ""), "handle_chinese_chars"),
        ("wp-nfc", wp_body(r#"{"type": "NFC"}"#, "null", ""), "NFC"),
        ("wp-null-norm", wp_body("null", "null", ""), "null"),
        ("wp-ws-split", wp_body(bert, r#"{"type": "WhitespaceSplit"}"#, ""), "WhitespaceSplit"),
        ("wp-bytelevel", wp_body(bert, r#"{"type": "ByteLevel"}"#, ""), "ByteLevel"),
        ("wp-empty-prefix", wp_body(bert, "null", r#""continuing_subword_prefix": "", "#), "continuing_subword_prefix"),
    ];
    for (name, body, needle) in cases {
        expect_unsup(name, &body, 2, needle);
    }
    // A missing normalizer key is the same refusal as null.
    expect_unsup(
        "wp-no-norm",
        r#"{"pre_tokenizer": null, "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hello": 1}}, "added_tokens": [{"id": 0, "content": "[UNK]", "special": true}]}"#,
        2,
        "null or missing",
    );
    // An empty prefix is kept when every normal piece is already ▁.
    let dir = tmp("wp-empty-prefix-phantom");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"normalizer": {bert}, "pre_tokenizer": null, "model": {{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "", "vocab": {{"[UNK]": 0, "▁hello": 1}}}}, "added_tokens": [{{"id": 0, "content": "[UNK]", "special": true}}]}}"#
        ),
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 2).unwrap());
    let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).unwrap();
    assert_eq!(toks[1].as_str(), "▁hello");
}

/// `NFD` + `Lowercase` + `StripAccents` is a sequence the loader can match.
#[test]
fn wordpiece_nfd_lowercase_sequence_round_trips() {
    let dir = tmp("wp-nfd-seq");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFD"}, {"type": "Lowercase"}, {"type": "StripAccents"}]},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Whitespace"}, {"type": "BertPreTokenizer"}]},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hello": 1}},
            "added_tokens": [{"id": 0, "content": "[UNK]", "special": true}]
        }"#,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 2).unwrap());
    assert_eq!(g.get("tokenizer.ggml.normalizer.lowercase"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.normalizer.strip_accents"), Some(&Value::Bool(true)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(hf.encode("Hello", false).unwrap(), gg.encode("Hello", false).unwrap());
}

fn ug_body(normalizer: &str) -> String {
    format!(
        r#"{{"normalizer": {normalizer}, "pre_tokenizer": {{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}}, "model": {{"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["▁hello", -1.0]]}}, "added_tokens": [{{"id": 0, "content": "<unk>", "special": true}}]}}"#
    )
}

/// A Precompiled charsmap and a space-collapse `Replace` in one sequence are both kept.
#[test]
fn unigram_sequence_keeps_charsmap_and_space_collapse() {
    let dir = tmp("ug-seq");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Precompiled", "precompiled_charsmap": "BAAAAAAAAAA="},
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
            ]},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true},
            "post_processor": null,
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true, "normalized": false}],
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [
                ["<unk>", 0.0], ["▁", -3.0], ["▁hello", -1.0], ["▁world", -1.2]
            ]}
        }"#,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 4).unwrap());
    assert_eq!(g.get("tokenizer.ggml.remove_extra_whitespaces"), Some(&Value::Bool(true)));
    match g.get("tokenizer.ggml.precompiled_charsmap").and_then(Value::as_array) {
        Some(ArrayValue::U8(b)) => assert_eq!(b, &[4, 0, 0, 0, 0, 0, 0, 0]),
        other => panic!("charsmap: {other:?}"),
    }
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(hf.encode("hello   world", false).unwrap(), gg.encode("hello   world", false).unwrap());
}

#[test]
fn unigram_refuses_unrepresentable_normalizers() {
    let id = "BAAAAAAAAAA=";
    let cases = [
        ("ug-nfc", ug_body(r#"{"type": "Sequence", "normalizers": [{"type": "Precompiled", "precompiled_charsmap": "BAAAAAAAAAA="}, {"type": "NFC"}]}"#), "NFC"),
        ("ug-strip", ug_body(r#"{"type": "Strip"}"#), "Strip"),
        ("ug-replace-str", ug_body(r#"{"type": "Replace", "pattern": {"String": "a"}, "content": "b"}"#), "Replace"),
        ("ug-two-pre", ug_body(&format!(r#"{{"type": "Sequence", "normalizers": [{{"type": "Precompiled", "precompiled_charsmap": "{id}"}}, {{"type": "Precompiled", "precompiled_charsmap": "{id}"}}]}}"#)), "second Precompiled"),
        ("ug-nfd", ug_body(r#"{"type": "NFD"}"#), "NFD"),
    ];
    for (name, body, needle) in cases {
        expect_unsup(name, &body, 2, needle);
    }
}

/// `tokenizer_config.json` flags do not override the post-processor or the decoder.
#[test]
fn tokenizer_config_flags_do_not_override_tokenizer_json() {
    let dir = tmp("wp-tc");
    std::fs::write(
        dir.join("tokenizer.json"),
        r###"{
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": false, "strip_accents": false},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "Hello": 3}},
            "post_processor": {"type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2]},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "special": true},
                {"id": 1, "content": "[CLS]", "special": true},
                {"id": 2, "content": "[SEP]", "special": true}
            ]
        }"###,
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"add_bos_token": false, "add_sep_token": false, "add_eos_token": true, "clean_up_tokenization_spaces": false}"#,
    )
    .unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 4).unwrap());
    assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.add_sep_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.clean_spaces"), Some(&Value::Bool(true)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    let ids = hf.encode("Hello", true).unwrap();
    assert_eq!(ids, gg.encode("Hello", true).unwrap());
    assert_eq!(hf.decode(&ids, true).unwrap(), gg.decode(&ids, true).unwrap());

    let dir = tmp("ug-tc");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}
            },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "</s>", "special": true}
            ],
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["</s>", 0.0], ["▁hello", -1.0]]}
        }"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"add_bos_token": true, "add_eos_token": false}"#).unwrap();
    let g = metadata_gguf(&dir, &tokenizer_gguf_metadata(&dir, 3).unwrap());
    assert_eq!(g.get("tokenizer.ggml.add_eos_token"), Some(&Value::Bool(true)));
    assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(false)));
    let hf = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let gg = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(hf.encode("hello", true).unwrap(), gg.encode("hello", true).unwrap());
}
