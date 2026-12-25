use super::{Error, Md, build, gguf, strs};
use crate::gguf_writer::TmpPath;
use rustymetal::tokenizer::Tokenizer;
use std::fs;

const BYTE_BPE: &str = r#"{
    "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
    "decoder":{"type":"ByteLevel"},
    "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"Ã":3,"©":4,"ÿ":5},"merges":["a b"]},
    "added_tokens":[{"id":6,"content":"<stop>","special":true}]
}"#;
const WORDPIECE: &str = r###"{
    "pre_tokenizer":{"type":"BertPreTokenizer"},
    "model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[UNK]":0,"play":1,"##ing":2}},
    "added_tokens":[{"id":3,"content":"[SEP]","special":true}]
}"###;

fn rejects(result: rustymetal::Result<Tokenizer>, expected: &str) {
    let error = result.err().expect("malformed tokenizer was accepted");
    assert!(
        matches!(&error, Error::Format(_) | Error::Unsupported(_))
            && error.to_string().contains(expected),
        "expected {expected:?}, got {error:?}"
    );
}

fn rejects_id(tokenizer: &Tokenizer, id: u32) {
    for skip in [false, true] {
        let expected = format!("unknown token id {id}");
        for result in [
            tokenizer.decode(&[1, id], skip).map(String::into_bytes),
            tokenizer.decode_bytes(&[1, id], skip),
            tokenizer.token_piece_bytes(id, skip),
        ] {
            assert!(matches!(result, Err(Error::InvalidArgument(message)) if message == expected));
        }
    }
}

#[test]
fn hf_bpe_rejects_invalid_ids_merges_and_added_tokens() {
    let file = TmpPath::new("hf-bpe-load", "tokenizer.json");
    for (from, to, expected) in [
        (r#""b":1"#, r#""b":0"#, "assigned to two tokens"),
        (r#""b":1"#, r#""b":16777216"#, "exceeds 16777216"),
        (r#""b":1"#, r#""b":4294967296"#, "vocab id"),
        (r#"["a b"]"#, r#"["a b","a b"]"#, "duplicate merge"),
        (r#"["a b"]"#, r#"[["a"]]"#, "merge"),
        (r#"["a b"]"#, r#"["a missing"]"#, "not in vocab"),
        (r#""ab":2,"#, "", "merge token \"ab\""),
        (
            r#""content":"<stop>""#,
            r#""content":"""#,
            "empty added token",
        ),
        (
            r#""content":"<stop>""#,
            r#""content":7"#,
            "added token without content",
        ),
        (r#""id":6"#, r#""id":0"#, "assigned to two tokens"),
    ] {
        fs::write(&file, BYTE_BPE.replace(from, to)).unwrap();
        rejects(Tokenizer::from_file(&file), expected);
    }

    fs::write(&file, BYTE_BPE).unwrap();
    let tok = Tokenizer::from_file(&file).unwrap();
    assert_eq!(tok.encode("ab<stop>", false).unwrap(), [2, 6]);
    assert_eq!(tok.decode(&[2, 6], true).unwrap(), "ab");
    assert_eq!(tok.decode(&[3, 4, 6], true).unwrap(), "é");
    assert_eq!(tok.token_piece_bytes(3, false).unwrap(), [0xc3]);
    assert_eq!(tok.decode_bytes(&[3], false).unwrap(), [0xc3]);
    assert_eq!(tok.decode(&[3], false).unwrap(), "\u{fffd}");
    assert_eq!(tok.decode_bytes(&[5], false).unwrap(), [0xff]);
    assert_eq!(tok.decode(&[5], false).unwrap(), "\u{fffd}");
    for id in [7, u32::MAX] {
        rejects_id(&tok, id);
    }
}

#[test]
fn malformed_optional_hf_config_leaves_lexical_tokenizer_usable() {
    let file = TmpPath::new("hf-bpe-load", "tokenizer.json");
    let config = file.with_file_name("tokenizer_config.json");
    fs::write(&file, BYTE_BPE).unwrap();
    for bad in [
        br#"{"chat_template":"unclosed""#.as_slice(),
        br#"{"chat_template":7,"bos_token":{"content":false},"eos_token":[]}"#,
        b"\xff",
    ] {
        fs::write(&config, bad).unwrap();
        let tok = Tokenizer::from_file(&file).unwrap();
        assert_eq!(tok.chat_template(), None);
        assert_eq!(tok.chat_meta().bos_token, None);
        assert_eq!(tok.chat_meta().eos_token, None);
        assert_eq!(tok.encode("ab", false).unwrap(), [2]);
    }
    fs::write(
        &config,
        br#"{"chat_template":"{{ bos_token }}","bos_token":{"content":"<stop>"}}"#,
    )
    .unwrap();
    let tok = Tokenizer::from_file(&file).unwrap();
    assert_eq!(tok.chat_template(), Some("{{ bos_token }}"));
    assert_eq!(tok.chat_meta().bos_token.as_deref(), Some("<stop>"));

    fs::write(&file, b"{").unwrap();
    assert!(matches!(Tokenizer::from_file(&file), Err(Error::Format(_))));
    fs::write(&file, b"{\"x\":\"\xff\"}").unwrap();
    assert!(matches!(Tokenizer::from_file(&file), Err(Error::Format(_))));
}

#[test]
fn hf_wordpiece_checks_vocab_and_metadata_before_decoding() {
    let file = TmpPath::new("hf-wordpiece-load", "tokenizer.json");
    for (from, to, expected) in [
        (
            r###"{"[UNK]":0,"play":1,"##ing":2}"###,
            "{}",
            "not in vocab",
        ),
        (r#""play":1"#, r#""play":0"#, "assigned to two tokens"),
        (r#""play":1"#, r#""play":16777216"#, "exceeds 16777216"),
        (
            r#""unk_token":"[UNK]""#,
            r#""unk_token":false"#,
            "unk_token must be a string",
        ),
        (r#""id":3"#, r#""id":-1"#, "added token id"),
    ] {
        fs::write(&file, WORDPIECE.replace(from, to)).unwrap();
        rejects(Tokenizer::from_file(&file), expected);
    }
    fs::write(&file, WORDPIECE).unwrap();
    let tok = Tokenizer::from_file(&file).unwrap();
    assert_eq!(tok.encode("playing", false).unwrap(), [1, 2]);
    assert_eq!(tok.decode(&[1, 2, 3], true).unwrap(), "playing");
    assert_eq!(tok.token_piece_bytes(3, true).unwrap(), b"");
    rejects_id(&tok, 4);
    rejects_id(&tok, u32::MAX);
}

fn load_gguf(md: &[(&str, Md)]) -> rustymetal::Result<Tokenizer> {
    Tokenizer::from_gguf_header(&gguf::parse_header(&build(md, &[], 32)).unwrap())
}

fn types(ids: &[i32]) -> Md {
    Md::Arr(5, ids.iter().copied().map(Md::I32).collect())
}

#[test]
fn gguf_bpe_refuses_bad_metadata_and_special_tokens() {
    let meta = [
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("qwen2".into())),
        ("tokenizer.ggml.tokens", strs(&["a", "b", "ab", "<stop>"])),
        ("tokenizer.ggml.token_type", types(&[1, 1, 1, 3])),
        ("tokenizer.ggml.merges", strs(&["a b"])),
        ("tokenizer.ggml.eos_token_id", Md::U32(3)),
        ("tokenizer.ggml.add_eos_token", Md::Bool(true)),
    ];
    for (index, value, expected) in [
        (0, Md::U32(1), "model must be a string"),
        (1, Md::Bool(false), "pre must be a string"),
        (2, strs(&[]), "0 tokens"),
        (2, Md::U32(4), "tokens must be an array of strings"),
        (2, strs(&["a", "b", "ab", ""]), "special token 3 is empty"),
        (3, types(&[1, 1]), "2 token types for 4 tokens"),
        (
            3,
            strs(&["1", "1", "1", "3"]),
            "token_type must be an array of i32",
        ),
        (4, strs(&["ab"]), "has no space"),
        (4, strs(&["a b", "a b"]), "duplicate merge"),
        (5, Md::Str("3".into()), "eos_token_id must be a token id"),
        (5, Md::U32(4), "EOS token id outside the vocabulary"),
    ] {
        let mut bad = meta.clone();
        bad[index].1 = value;
        rejects(load_gguf(&bad), expected);
    }
    let tok = load_gguf(&meta).unwrap();
    assert_eq!(tok.encode("ab", true).unwrap(), [2, 3]);
    assert_eq!(tok.decode(&[2, 3], true).unwrap(), "ab");
    rejects_id(&tok, 4);
}

#[test]
fn gguf_spm_bpe_checks_merges_and_preserves_partial_byte_pieces() {
    let mut meta = [
        ("tokenizer.ggml.model", Md::Str("gemma4".into())),
        (
            "tokenizer.ggml.tokens",
            strs(&["a", "b", "ab", "<0xC3>", "<0xA9>", "<0xFF>"]),
        ),
        ("tokenizer.ggml.token_type", types(&[1, 1, 1, 6, 6, 6])),
        ("tokenizer.ggml.merges", strs(&["a b"])),
    ];
    let tok = load_gguf(&meta).unwrap();
    assert_eq!(tok.encode("ab", false).unwrap(), [2]);
    assert_eq!(tok.token_piece_bytes(3, false).unwrap(), [0xc3]);
    assert_eq!(tok.decode_bytes(&[3, 4], false).unwrap(), [0xc3, 0xa9]);
    assert_eq!(tok.decode(&[3, 4], false).unwrap(), "é");
    assert_eq!(tok.decode(&[3], false).unwrap(), "\u{fffd}");
    assert_eq!(tok.decode_bytes(&[5], false).unwrap(), [0xff]);
    assert_eq!(tok.decode(&[5], false).unwrap(), "\u{fffd}");
    rejects_id(&tok, 6);

    for (value, expected) in [
        (Md::U32(3), "merges must be an array of strings"),
        (strs(&["ab"]), "has no space"),
        (strs(&["a b", "a b"]), "duplicate merge"),
    ] {
        meta[3].1 = value;
        rejects(load_gguf(&meta), expected);
    }
}

#[test]
fn gguf_wordpiece_checks_type_table_and_required_separator() {
    let mut meta = [
        ("tokenizer.ggml.model", Md::Str("bert".into())),
        (
            "tokenizer.ggml.tokens",
            strs(&["[UNK]", "play", "##ing", "[SEP]"]),
        ),
        ("tokenizer.ggml.token_type", types(&[2, 1, 1, 3])),
        ("tokenizer.ggml.add_bos_token", Md::Bool(false)),
        ("tokenizer.ggml.seperator_token_id", Md::U32(3)),
        ("tokenizer.ggml.add_sep_token", Md::Bool(true)),
    ];
    let tok = load_gguf(&meta).unwrap();
    assert_eq!(tok.encode("playing", true).unwrap(), [1, 2, 3]);
    assert_eq!(tok.decode(&[1, 2, 3], true).unwrap(), "playing");
    rejects_id(&tok, 4);

    meta[4].1 = Md::U32(4);
    rejects(load_gguf(&meta), "SEP token id outside the vocabulary");
    meta[2].1 = types(&[2, 1, 1]);
    rejects(load_gguf(&meta), "3 token types for 4 tokens");
}
