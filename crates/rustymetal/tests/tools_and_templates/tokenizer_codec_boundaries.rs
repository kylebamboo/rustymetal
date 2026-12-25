use crate::synthetic_tok;
use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::serve::chat::ThoughtProtocol;
use rustymetal::serve::stream::TokenStreamDecoder;
use rustymetal::tokenizer::{Tokenizer, normalize_nfc};
use rustymetal::{Error, json};

#[path = "../support/tmp_path.rs"]
mod tmp_path;

const WORDPIECE: &str = r#"{
    "normalizer":{"type":"BertNormalizer","clean_text":true,"lowercase":true,"strip_accents":false},
    "pre_tokenizer":{"type":"BertPreTokenizer"},
    "decoder":{"type":"WordPiece","prefix":"@@"},
    "post_processor":{"type":"BertProcessing","cls":["[CLS]",5],"sep":["[SEP]",6]},
    "model":{
        "type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"@@","max_input_chars_per_word":3,
        "vocab":{"[UNK]":0,"é":1,"@@é":2,"a":3,"!":4,"[CLS]":5,"[SEP]":6}
    }
}"#;
const BYTE_BPE: &str = r#"{
    "normalizer":{"type":"NFC"},
    "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
    "decoder":{"type":"ByteLevel"},
    "model":{"type":"BPE","vocab":{"a":0,"b":2,"ab":3,"Ã":4,"©":5},"merges":[["a","b"]]},
    "added_tokens":[
        {"id":6,"content":"<x","special":true},
        {"id":7,"content":"<xy>","special":true,"lstrip":true,"rstrip":true},
        {"id":8,"content":"ḋ","normalized":true,"special":false}
    ]
}"#;

fn load(text: &str) -> rustymetal::Result<Tokenizer> {
    Tokenizer::from_json(&json::parse(text)?)
}

fn assert_format(result: rustymetal::Result<Tokenizer>, reason: &str) {
    assert!(
        matches!(&result, Err(Error::Format(message)) if message.contains(reason)),
        "expected format error containing {reason:?}, got {:?}",
        result.err()
    );
}

#[test]
fn malformed_tokenizer_json_cannot_be_confused_with_a_valid_sparse_vocab() {
    let path = tmp_path::TmpPath::new("tokenizer-codec", "tokenizer.json");
    for (payload, reason) in [
        (&BYTE_BPE.as_bytes()[..BYTE_BPE.len() - 2], "JSON error at byte"),
        (b"{\"model\":\"\xff\"}".as_slice(), "invalid UTF-8"),
        (
            br#"{"model":{"type":"BPE","type":"WordPiece"}}"#.as_slice(),
            "duplicate",
        ),
    ] {
        std::fs::write(&path, payload).unwrap();
        assert_format(Tokenizer::from_file(&path), reason);
    }
    std::fs::write(&path, BYTE_BPE).unwrap();
    let tok = Tokenizer::from_file(&path).unwrap();
    assert_eq!(tok.vocab_size(), 9);
    assert_eq!(tok.id_to_token(1), None);
    for id in [1, 9, u32::MAX] {
        for skip_special in [false, true] {
            assert!(matches!(
                tok.decode(&[0, id, 2], skip_special),
                Err(Error::InvalidArgument(message)) if message == format!("unknown token id {id}")
            ));
        }
    }
    assert_eq!(tok.encode("ab", false).unwrap(), [3]);
}

#[test]
fn tokenizer_load_checks_numeric_ids_and_merges_from_both_json_representations() {
    for (old, new, reason) in [
        (r#""b":2"#, r#""b":2.0"#, "vocab id"),
        (r#""b":2"#, r#""b":-1"#, "vocab id"),
        (r#""b":2"#, r#""b":0"#, "assigned to two tokens"),
        (r#"[["a","b"]]"#, r#"[["a","b"],"a b"]"#, "duplicate merge"),
        (r#"[["a","b"]]"#, r#"["a  b"]"#, "merge"),
        (r#"[["a","b"]]"#, r#"[["","b"]]"#, "not in vocab"),
        (r#""content":"<x""#, r#""content":"""#, "empty added token"),
    ] {
        let changed = BYTE_BPE.replace(old, new);
        assert_ne!(changed, BYTE_BPE);
        assert_format(load(&changed), reason);
    }
}

fn gguf_tok(model: &str, tokens: &[&str], types: &[i32], merges: &[&str]) -> Header {
    let strings = |items: &[&str]| Value::Array(ArrayValue::String(items.iter().map(|s| (*s).into()).collect()));
    Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String(model.into())),
            ("tokenizer.ggml.pre".into(), Value::String(model.into())),
            ("tokenizer.ggml.tokens".into(), strings(tokens)),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(ArrayValue::I32(types.to_vec())),
            ),
            ("tokenizer.ggml.merges".into(), strings(merges)),
        ],
        tensors: vec![],
        data_start: 32,
    }
}

#[test]
fn spm_byte_fallback_validates_tags_and_keeps_raw_bytes_across_pieces() {
    let pieces = [
        "a", "b", "ab", "<0xF0>", "<0x9F>", "<0x90>", "<0x88>", "<0xFF>", "<0x00>",
    ];
    let types = [1, 1, 1, 6, 6, 6, 6, 6, 6];
    let hdr = gguf_tok("gemma4", &pieces, &types, &["a b"]);
    let tok = Tokenizer::from_gguf_header(&hdr).unwrap();
    assert_eq!(tok.encode("ab\0🐈", false).unwrap(), [2, 8, 3, 4, 5, 6]);
    assert_eq!(tok.decode(&[2, 8, 3, 4, 5, 6], false).unwrap(), "ab\0🐈");
    assert_eq!(tok.decode_bytes(&[3, 4, 5], false).unwrap(), [0xf0, 0x9f, 0x90]);
    assert_eq!(tok.decode(&[3, 4, 5], false).unwrap(), "\u{fffd}");
    assert_eq!(tok.decode(&[7, 0], false).unwrap(), "\u{fffd}a");

    for malformed in ["<0xGG>", "<0xF>", "<0x100>", "F0"] {
        let mut bad = pieces;
        bad[3] = malformed;
        assert_format(
            Tokenizer::from_gguf_header(&gguf_tok("gemma4", &bad, &types, &["a b"])),
            "invalid byte token",
        );
    }
    assert_format(
        Tokenizer::from_gguf_header(&gguf_tok("gemma4", &[], &[], &[])),
        "0 tokens",
    );
    assert_format(
        Tokenizer::from_gguf_header(&gguf_tok("gemma4", &pieces, &types[..8], &[])),
        "token types",
    );
}

fn decoder() -> TokenStreamDecoder {
    TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, vec![])
}

#[test]
fn streaming_decoder_buffers_partial_utf8_and_rejects_unknown_ids() {
    let tok = synthetic_tok(&["<stop>"]);
    let mut stream = decoder();
    for byte in [0xf0, 0x9f, 0x90] {
        let delta = stream.push_token(&tok, &[256], byte).unwrap();
        assert_eq!(delta.content_delta, "");
        assert!(!delta.stopped);
    }
    assert!(matches!(
        stream.push_token(&tok, &[256], u32::MAX),
        Err(Error::InvalidArgument(message)) if message.contains("unknown token id")
    ));
    let delta = stream.push_token(&tok, &[256], 0x88).unwrap();
    assert_eq!(
        (delta.content_delta.as_str(), delta.reasoning_delta.as_str()),
        ("🐈", "")
    );
    let stop = stream.push_token(&tok, &[256], 256).unwrap();
    assert!(stop.stopped && stop.stopped_by_token);
    assert_eq!(stop.content_delta, "");

    let mut cut = decoder();
    let delta = cut.push_token(&tok, &[], 0xc3).unwrap();
    assert_eq!(delta.content_delta, "");
    assert_eq!(cut.finish_on_length(&tok).unwrap(), (String::new(), String::new()));
    assert_eq!(tok.decode(&[0xc3], false).unwrap(), "\u{fffd}");
}

#[test]
fn byte_level_pretokenization_preserves_controls_and_multibyte_whitespace() {
    let tok = synthetic_tok(&[]);
    for text in ["", " \t\r\n", "x\0\u{001f}y", "\u{00a0}é\t猫"] {
        let ids: Vec<_> = text.bytes().map(u32::from).collect();
        assert_eq!(tok.encode(text, false).unwrap(), ids, "{text:?}");
        assert_eq!(tok.decode(&ids, false).unwrap(), text);
        let mapped: String = ids.iter().map(|&id| tok.id_to_token(id).unwrap()).collect();
        assert_eq!(tok.pre_tokenize(text).concat(), mapped);
    }
}

#[test]
fn added_token_precedence_is_longest_match_and_respects_special_switch() {
    let tok = load(BYTE_BPE).unwrap();
    assert_eq!(
        tok.encode("ab \t<xy>\n\u{00a0}d\u{0307}<x", false).unwrap(),
        [3, 7, 8, 6]
    );
    assert_eq!(tok.decode(&[3, 7, 8, 6], true).unwrap(), "abḋ");
    assert!(
        matches!(tok.encode_with("ab", false, false), Err(Error::Unsupported(message)) if message.contains("GGUF"))
    );

    let gguf = synthetic_tok(&["<x", "<xy>"]);
    assert_eq!(gguf.encode("<xy><x", false).unwrap(), [257, 256]);
    assert_eq!(
        gguf.encode_with("<xy><x", false, false).unwrap(),
        b"<xy><x".iter().copied().map(u32::from).collect::<Vec<_>>()
    );
}

#[test]
fn nfc_reorders_marks_without_composing_across_a_new_starter() {
    for (input, expected) in [
        ("e\u{0301}", "é"),
        ("a\u{0315}\u{0300}", "à\u{0315}"),
        ("a\u{0315}b\u{0300}", "a\u{0315}b\u{0300}"),
        ("\u{0315}\u{0300}", "\u{0300}\u{0315}"),
        ("\u{1100}\u{1161}\u{11a8}", "각"),
        ("e\0\u{0301}", "e\0\u{0301}"),
    ] {
        let normalized = normalize_nfc(input);
        assert_eq!(normalized, expected, "{input:?}");
        assert_eq!(normalize_nfc(&normalized), expected);
    }
}

#[test]
fn wordpiece_counts_scalars_and_rolls_back_a_failed_continuation() {
    let tok = load(WORDPIECE).unwrap();
    for (text, expected) in [
        ("", &[][..]),
        ("\t\n \0\u{0001}", &[][..]),
        ("É\u{0001}éé", &[1, 2, 2][..]),
        ("éééé", &[0][..]),
        ("éa", &[0][..]),
        ("é!a", &[1, 4, 3][..]),
    ] {
        assert_eq!(tok.encode(text, false).unwrap(), expected, "{text:?}");
    }
    assert_eq!(tok.decode(&[1, 2, 2], false).unwrap(), "ééé");
    for invalid in ["0", "-1", "2.0", "18446744073709551616"] {
        assert_format(
            load(&WORDPIECE.replace("per_word\":3", &format!("per_word\":{invalid}"))),
            "positive integer",
        );
    }
}

#[test]
fn pair_encoding_handles_empty_sides_and_keeps_special_segment_types() {
    let tok = load(WORDPIECE).unwrap();
    assert_eq!(tok.encode_pair("", "").unwrap(), (vec![5, 6, 6], vec![0, 0, 1]));
    assert_eq!(
        tok.encode_pair("éé", "\0").unwrap(),
        (vec![5, 1, 2, 6, 6], vec![0, 0, 0, 0, 1])
    );
    assert_eq!(
        tok.encode_pair("\t", "a!").unwrap(),
        (vec![5, 6, 3, 4, 6], vec![0, 0, 1, 1, 1])
    );
    assert!(
        matches!(synthetic_tok(&[]).encode_pair("", ""), Err(Error::Unsupported(message)) if message.contains("no pair template"))
    );
}
