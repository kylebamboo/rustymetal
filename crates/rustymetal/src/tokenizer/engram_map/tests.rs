use super::*;
use std::collections::HashMap;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn decode(piece: &str, is_added: bool, decoder: &str) -> String {
    let root = json::parse(decoder).unwrap_or_else(|err| panic!("invalid decoder fixture: {err}"));
    let steps = parse_decoder(Some(&root), MAX_DECODER_STEPS)
        .unwrap_or_else(|err| panic!("decoder parse failed: {err}"));
    decode_with_limits(piece, is_added, &steps, 1024, 4096)
        .unwrap_or_else(|err| panic!("single-token decode failed: {err}"))
}

fn decode_with_limits(
    piece: &str,
    is_added: bool,
    steps: &[decoder::DecoderStep<'_>],
    piece_cap: usize,
    mut work: usize,
) -> Result<String> {
    let char_bytes: HashMap<_, _> = byte_chars()
        .into_iter()
        .enumerate()
        .map(|(b, c)| (c, b as u8))
        .collect();
    let entry = VocabEntry {
        piece,
        is_added,
        is_special: is_added,
    };
    decode_single_token(entry, steps, &char_bytes, piece_cap, &mut work).map(|s| s.into_owned())
}

const BYTE_LEVEL: &str = r#"{"type":"ByteLevel"}"#;
const BYTE_FALLBACK: &str = r#"{"type":"ByteFallback"}"#;
const METASPACE: &str = r#"{"type":"Metaspace"}"#;
const REPLACE: &str = r#"{"type":"Replace","pattern":{"String":"▁"},"content":" "}"#;
const STRIP: &str = r#"{"type":"Strip","content":" ","start":1,"stop":1}"#;

#[test]
fn decode_byte_level_mixed_runs_exact() {
    assert_eq!(decode("ĠA｜ĠB", false, BYTE_LEVEL), " A｜ B");
    assert_eq!(
        decode("<｜begin▁of▁sentence｜>", true, BYTE_LEVEL),
        "<｜begin▁of▁sentence｜>"
    );
    assert_eq!(decode("Ã©｜Ã©", false, BYTE_LEVEL), "é｜é");
    assert_eq!(decode("ä", false, BYTE_LEVEL), "\u{FFFD}");
}

#[test]
fn decode_added_tokens_protected_pre_norm() {
    for decoder in [METASPACE, REPLACE] {
        for piece in ["<｜begin▁of▁sentence｜>", "<|keep▁raw|>"] {
            assert_eq!(decode(piece, true, decoder), piece);
        }
        assert_eq!(decode("<|keep▁raw|>", false, decoder), "<|keep raw|>");
    }
    assert_eq!(decode(" <|pad|>", true, STRIP), " <|pad|>");
    assert_eq!(decode(" <|pad|>", false, STRIP), "<|pad|>");
}

#[test]
fn decode_metaspace_and_strip_spacing_pre_norm() {
    for (scheme, expected) in [
        ("Always", "foo bar"),
        ("first", "foo bar"),
        ("never", " foo bar"),
    ] {
        let decoder = format!(r#"{{"type":"Metaspace","prepend_scheme":"{scheme}"}}"#);
        assert_eq!(decode("▁foo▁bar", false, &decoder), expected);
        assert_eq!(decode(" foo", false, &decoder), " foo");
    }
    for (flag, expected) in [(false, " foo"), (true, "foo")] {
        let decoder =
            format!(r#"{{"type":"Metaspace","replacement":"🙂","add_prefix_space":{flag}}}"#);
        assert_eq!(decode("🙂foo", false, &decoder), expected);
    }
    assert_eq!(decode("  foo  ", false, STRIP), " foo ");
    assert_eq!(decode(" ", false, STRIP), "");
    assert_eq!(
        decode(" a ", false, r#"{"type":"Strip","content":" "}"#),
        " a "
    );
}

#[test]
fn decode_byte_fallback_strict_two_hex_digits() {
    for (piece, expected) in [
        ("<0x41>", "A"),
        ("<0x6a>", "j"),
        ("<0xE4>", "\u{FFFD}"),
        ("<0x00>", "\0"),
    ] {
        assert_eq!(decode(piece, false, BYTE_FALLBACK), expected);
    }
    for piece in [
        "<0x+1>", "<0x-1>", "<0x 1>", "<0xGG>", "<0x1>", "<0x123>", "<0xé>",
    ] {
        assert_eq!(decode(piece, false, BYTE_FALLBACK), piece);
    }
    assert_eq!(decode("<0x41>", true, BYTE_FALLBACK), "<0x41>");
}

#[test]
fn decode_lossy_byte_level_charges_each_utf8_span() -> TestResult {
    use decoder::DecoderStep::ByteLevel;
    let steps = [ByteLevel];
    assert_eq!(
        decode_with_limits("ääää", false, &steps, 12, 20)?,
        "\u{FFFD}".repeat(4)
    );
    assert!(matches!(decode_with_limits("ääää", false, &steps, 11, 20),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder piece byte limit exceeded"));
    assert!(matches!(decode_with_limits("ääää", false, &steps, 12, 19),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder cumulative byte limit exceeded"));
    assert_eq!(
        decode_with_limits("Ã©｜ä", false, &steps, 9, 17)?,
        "é｜\u{FFFD}"
    );
    Ok(())
}

#[test]
fn decode_replace_pattern_length_and_work_budget() -> TestResult {
    use decoder::DecoderStep::Replace;
    for (pattern, expected) in [("éé", "éa"), ("éa", "xyz"), ("éb", "éa")] {
        let steps = [Replace {
            pattern,
            content: "xyz",
        }];
        assert_eq!(decode_with_limits("éa", false, &steps, 3, 6)?, expected);
        assert!(matches!(decode_with_limits("éa", false, &steps, 3, 5),
            Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder cumulative byte limit exceeded"));
    }
    Ok(())
}

#[test]
fn decode_expansion_doubling_aggregate_and_exact_budget_limits() -> TestResult {
    use decoder::DecoderStep::{Fuse, Replace};
    let chain = [Replace {
        pattern: "a",
        content: "aa",
    }; 30];
    assert!(matches!(decode_with_limits("a", false, &chain, 32, 1024),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder piece byte limit exceeded"));
    let sequence = std::iter::repeat_n(r#"{"type":"Fuse"}"#, 65)
        .collect::<Vec<_>>()
        .join(",");
    let root = json::parse(&format!(r#"{{"type":"Sequence","decoders":[{sequence}]}}"#))
        .map_err(fmt_err)?;
    assert!(matches!(parse_decoder(Some(&root), 64),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder step limit exceeded"));
    assert!(parse_decoder(Some(&root), 66).is_ok());
    let nested = (0..json::MAX_DEPTH).fold(Json::Null, |child, _| {
        Json::Object(vec![
            ("type".into(), Json::String("Sequence".into())),
            ("decoders".into(), Json::Array(vec![child])),
        ])
    });
    assert!(matches!(parse_decoder(Some(&nested), json::MAX_DEPTH + 1),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder nesting limit exceeded"));
    let expand = [Replace {
        pattern: "a",
        content: "éé",
    }];
    assert_eq!(decode_with_limits("a", false, &expand, 4, 5)?, "éé");
    assert!(decode_with_limits("a", false, &expand, 3, 5).is_err());
    assert!(decode_with_limits("aa", false, &[Fuse], 1, 10).is_err());
    assert!(decode_with_limits("a", false, &[Fuse], 1, 1).is_err());
    let empty = json::parse(r#"{"type":"Replace","pattern":{"String":""},"content":"a"}"#)
        .map_err(fmt_err)?;
    assert!(matches!(parse_decoder(Some(&empty), 1),
        Err(Error::Format(m)) if m == "tokenizer.json: Replace decoder pattern must be non-empty"));
    assert!(
        matches!(decode_with_limits("a", false, &[Replace { pattern: "", content: "a" }], 4, 5),
        Err(Error::Format(m)) if m == "tokenizer.json: Replace decoder pattern must be non-empty")
    );

    let root = json::parse(r#"{"model":{"vocab":{"A":0,"b":1,"a":2}},"decoder":{"type":"Fuse"}}"#)
        .map_err(fmt_err)?;
    let mut limits = EngramDecodeLimits {
        max_total_decoded_bytes: 6,
        max_retained_key_bytes: 2,
        ..EngramDecodeLimits::DEFAULT
    };
    let map = build_engram_token_map_from_json_with_limits(&root, None, limits)?;
    assert_eq!(map.table(), &[0, 1, 0]);
    limits.max_total_decoded_bytes -= 1;
    assert!(
        matches!(build_engram_token_map_from_json_with_limits(&root, None, limits),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram decoder cumulative byte limit exceeded")
    );
    limits.max_total_decoded_bytes += 1;
    limits.max_retained_key_bytes -= 1;
    assert!(
        matches!(build_engram_token_map_from_json_with_limits(&root, None, limits),
        Err(Error::Format(m)) if m == "tokenizer.json: Engram retained-key byte budget exceeded")
    );
    Ok(())
}
