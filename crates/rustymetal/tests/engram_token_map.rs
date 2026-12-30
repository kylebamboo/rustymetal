use rustymetal::Error;
use rustymetal::json::{Json, parse};
use rustymetal::tokenizer::engram_map::{
    EngramTokenMapSpec, build_engram_token_map_checked, build_engram_token_map_from_file,
    build_engram_token_map_from_json,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn json(text: &str) -> Json {
    parse(text).unwrap_or_else(|err| panic!("invalid tokenizer JSON fixture: {err}"))
}

#[test]
fn engram_map_byte_level_preserves_special_and_mixed_tokens() -> TestResult {
    let tokenizer = json(
        r#"{
        "model":{"vocab":{"ĠThe":0,"The":1,"THE":2,"ĠA｜ĠB":3,"a| b":4,"ġa|ġb":5,
            "ä":6,"å":7,"<|begin of sentence|>":8}},
        "added_tokens":[{"id":9,"content":"<｜begin▁of▁sentence｜>","special":true}],
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split"},{"type":"Split"}]},
        "decoder":{"type":"ByteLevel"}
    }"#,
    );
    let map = build_engram_token_map_from_json(&tokenizer, None)?;
    assert_eq!(map.table(), &[0, 0, 0, 1, 1, 2, 3, 4, 5, 6]);
    Ok(())
}

#[test]
fn engram_map_metaspace_replace_strip_protect_added_tokens() -> TestResult {
    let tokenizer = json(
        r#"{
        "model":{"vocab":{"<|keep▁raw|>":0,"<|keep raw|>":1,"▁":2,"<0xE4>":4,
            "<0xE5>":5,"<0x+1>":6,"\u0001":7," <|pad|>":8}},
        "added_tokens":[{"id":3,"content":" "},{"id":9,"content":"<|keep▁raw|>"},
            {"id":8,"content":" <|pad|>","special":true}],
        "decoder":{"type":"Sequence","decoders":[{"type":"Metaspace","prepend_scheme":"Never"},
            {"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
                {"type":"Strip","content":" ","start":1,"stop":0}]},
            {"type":"ByteFallback"},{"type":"Fuse"}]}
    }"#,
    );
    let spec = EngramTokenMapSpec {
        expected_raw_vocab_size: 10,
        expected_compressed_vocab_size: 9,
        pad_token_id: Some(8),
    };
    let map = build_engram_token_map_checked(&tokenizer, spec, &[7])?;
    assert_eq!(map.table(), &[0, 0, 1, 2, 3, 4, 5, -1, 7, 8]);
    assert_eq!(map.compressed_vocab_size(), 9);
    Ok(())
}

#[test]
fn engram_map_sparse_tail_dos_and_conflict_refusals() -> TestResult {
    let tokenizer = json(r#"{"model":{"vocab":{"z":2,"Z":0,"":3}},"decoder":null}"#);
    let map = build_engram_token_map_from_json(&tokenizer, Some(6))?;
    assert_eq!(map.table(), &[0, -1, 0, 1, -1, -1]);
    for (id, expected) in [(2, Some(2)), (16_777_215, Some(2)), (16_777_216, None)] {
        let model = json(&format!(r#"{{"model":{{"vocab":{{"a":{id}}}}}}}"#));
        let added = json(&format!(
            r#"{{"model":{{"vocab":{{"a":0}}}},"added_tokens":[{{"id":{id},"content":"b"}}]}}"#
        ));
        for (source, tokenizer) in [("model.vocab", model), ("added_tokens", added)] {
            let limit = expected.unwrap_or(16_777_216);
            let result = build_engram_token_map_from_json(&tokenizer, expected);
            assert!(matches!(result, Err(Error::Format(m)) if m ==
                format!("tokenizer.json: {source} token id {id} exceeds valid range 0..{limit}")));
        }
    }
    for malformed in [
        r#"{"model":{"vocab":{"a":0,"b":0}}}"#,
        r#"{"model":{"vocab":{"a":0}},"added_tokens":[{"id":0,"content":"b"}]}"#,
        r#"{"model":{"vocab":{"a":0}},"added_tokens":[{"id":-1,"content":"b"}]}"#,
        r#"{"model":{"vocab":{"a":-1}}}"#,
        r#"{"model":{"vocab":{"a":0}},"added_tokens":false}"#,
        r#"{"model":{"vocab":{"a":0}},"added_tokens":[{"id":0,"content":4}]}"#,
        r#"{"model":{"vocab":{"a":0}},"added_tokens":[{"id":0,"content":"a","special":4}]}"#,
        r#"{"model":{"vocab":4}}"#,
        r#"{"model":{}}"#,
    ] {
        assert!(
            matches!(
                build_engram_token_map_from_json(&json(malformed), Some(2)),
                Err(Error::Format(_))
            ),
            "{malformed}"
        );
    }

    let overlay = json(
        r#"{"model":{"vocab":{"▁x":0,"x":1}},"added_tokens":[{"id":0,"content":"▁x","special":true}],"decoder":{"type":"Metaspace"}}"#,
    );
    let overlay = build_engram_token_map_from_json(&overlay, None)?;
    assert_eq!(overlay.table(), &[0, 1]);
    Ok(())
}

#[test]
fn engram_map_rejects_invalid_decoder_fields() {
    for (decoder, unsupported) in [
        (r#"{"type":"Bogus"}"#, true),
        (
            r#"{"type":"Replace","pattern":{"Regex":"a"},"content":"b"}"#,
            true,
        ),
        (
            r#"{"type":"Replace","pattern":{"String":"a","Regex":"a"},"content":"b"}"#,
            true,
        ),
        (
            r#"{"type":"Replace","pattern":{"String":""},"content":"b"}"#,
            false,
        ),
        (r#"{"type":"Replace","pattern":{"String":"a"}}"#, false),
        (r#"{"type":"Metaspace","prepend_scheme":"maybe"}"#, false),
        (r#"{"type":"Metaspace","replacement":"ab"}"#, false),
        (r#"{"type":"Metaspace","add_prefix_space":2}"#, false),
        (r#"{"type":"Sequence","decoders":{}}"#, false),
        (r#"{"type":"Sequence","decoders":[null]}"#, false),
        (r#"{"type":"Strip"}"#, false),
        (r#"{"type":"Strip","content":" ","start":-1}"#, false),
        (r#"{"type":"Strip","content":" ","stop":-1}"#, false),
        (r#"3"#, false),
    ] {
        let tokenizer = json(&format!(
            r#"{{"model":{{"vocab":{{"a":0}}}},"decoder":{decoder}}}"#
        ));
        let result = build_engram_token_map_from_json(&tokenizer, None);
        assert!(
            matches!(
                (unsupported, result),
                (true, Err(Error::Unsupported(_))) | (false, Err(Error::Format(_)))
            ),
            "{decoder}"
        );
    }
}

#[test]
fn engram_map_checked_dimensions_pad_and_file() -> TestResult {
    let content = r#"{"model":{"vocab":{"A":0,"B":2}}}"#;
    let tokenizer = json(content);
    let spec = EngramTokenMapSpec {
        expected_raw_vocab_size: 3,
        expected_compressed_vocab_size: 2,
        pad_token_id: Some(0),
    };
    for (spec, dead, reason) in [
        (
            EngramTokenMapSpec {
                expected_raw_vocab_size: 2,
                ..spec
            },
            &[][..],
            "model.vocab token id 2 exceeds valid range 0..2",
        ),
        (
            EngramTokenMapSpec {
                expected_raw_vocab_size: 0,
                ..spec
            },
            &[][..],
            "Engram raw vocabulary size 0 outside 1..=16777216",
        ),
        (
            EngramTokenMapSpec {
                expected_compressed_vocab_size: 3,
                ..spec
            },
            &[][..],
            "Engram compressed vocabulary size 2, expected 3",
        ),
        (
            EngramTokenMapSpec {
                pad_token_id: Some(1),
                ..spec
            },
            &[][..],
            "Engram pad token id 1 resolves to a dead token",
        ),
        (
            EngramTokenMapSpec {
                pad_token_id: Some(3),
                ..spec
            },
            &[][..],
            "Engram pad token id 3 is out of range",
        ),
        (
            EngramTokenMapSpec {
                pad_token_id: None,
                ..spec
            },
            &[2][..],
            "Engram masking requires a pad token id",
        ),
        (spec, &[0][..], "Engram pad token id 0 cannot be masked"),
        (spec, &[3][..], "Engram dead raw token id 3 is out of range"),
    ] {
        let result = build_engram_token_map_checked(&tokenizer, spec, dead);
        assert!(
            matches!(result, Err(Error::Format(m)) if m == format!("tokenizer.json: {reason}"))
        );
    }

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path = TempFile(std::env::temp_dir().join(format!(
        "rustymetal-engram-tokenizer-{}.json",
        std::process::id()
    )));
    assert!(matches!(
        build_engram_token_map_from_file(&path.0, spec, &[]),
        Err(Error::Io(_))
    ));
    std::fs::write(&path.0, "{")?;
    assert!(matches!(
        build_engram_token_map_from_file(&path.0, spec, &[]),
        Err(Error::Format(_))
    ));
    std::fs::write(&path.0, content)?;
    let map = build_engram_token_map_from_file(&path.0, spec, &[2])?;
    assert_eq!(map.table(), &[0, -1, -1]);
    Ok(())
}

#[test]
fn engram_map_unigram_array_vocab_supported() -> TestResult {
    let tokenizer = json(
        r#"{"model":{"vocab":[["▁Hi",-1.0],["hi",-2.0],["bye",-3.0]]},"decoder":{"type":"Metaspace"}}"#,
    );
    assert_eq!(
        build_engram_token_map_from_json(&tokenizer, None)?.table(),
        &[0, 0, 1]
    );
    assert!(
        matches!(build_engram_token_map_from_json(&tokenizer, Some(2)),
        Err(Error::Format(m)) if m == "tokenizer.json: model.vocab length 3 exceeds 2")
    );
    let bad = json(r#"{"model":{"vocab":[["hi","bad score"]]}}"#);
    assert!(matches!(
        build_engram_token_map_from_json(&bad, None),
        Err(Error::Format(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires local DeepSeek-V4.1 tokenizer.json via ENGRAM_DSV41_TOKENIZER_JSON"]
fn engram_map_deepseek41_golden_fixture() -> TestResult {
    let path = std::env::var_os("ENGRAM_DSV41_TOKENIZER_JSON")
        .ok_or("missing ENGRAM_DSV41_TOKENIZER_JSON")?;
    let pad_id = std::env::var("ENGRAM_DSV41_PAD_TOKEN_ID")?.parse()?;
    let spec = EngramTokenMapSpec::deepseek41(Some(pad_id));
    let map = build_engram_token_map_from_file(path, spec, &[])?;
    assert_eq!(map.raw_vocab_size(), 129_280);
    assert_eq!(map.compressed_vocab_size(), 99_092);
    assert!(map.lookup(pad_id).is_some_and(|id| id >= 0));
    if let Ok(expected) = std::env::var("ENGRAM_DSV41_TOKEN_MAP_SHA256") {
        assert_eq!(rustymetal::sha256::sha256_hex(&map.to_le_bytes()), expected);
    }
    Ok(())
}
