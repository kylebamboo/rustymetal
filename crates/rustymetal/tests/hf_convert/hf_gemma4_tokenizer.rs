#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tests for Hugging Face Gemma 4 SPM-style BPE `tokenizer.json` loading, encoding, decoding,
//! fail-closed config validation, and `dpo::chat` SFT/preference encoding.

use rustymetal::Error;
use rustymetal::dpo::chat::{ChatDelimiters, parse_lora_jsonl};
use rustymetal::json::{self, Json};
use rustymetal::tokenizer::Tokenizer;

fn build_synthetic_gemma4_json(
    pre_tokenizer_json: &str,
    merges_json: &str,
    include_all_hex_bytes: bool,
) -> Json {
    let mut vocab_entries = Vec::new();
    let mut id = 0u32;
    let mut push_tok = |s: &str| -> u32 {
        let cur = id;
        id += 1;
        let mut esc = String::new();
        json::write_string(s, &mut esc);
        vocab_entries.push(format!("{esc}:{cur}"));
        cur
    };

    // Special tokens matching Gemma 4
    let pad_id = push_tok("<pad>");
    let eos_id = push_tok("<eos>");
    let bos_id = push_tok("<bos>");
    let unk_id = push_tok("<unk>");
    let turn_open_id = push_tok("<|turn>");
    let turn_close_id = push_tok("<turn|>");
    let chan_open_id = push_tok("<|channel>");
    let chan_close_id = push_tok("<channel|>");
    let verbatim_meta_id = push_tok("<|keep\u{2581}raw|>");

    // Basic characters + ▁ + merged tokens + newline tokens
    for tok in [
        "\u{2581}", "\n", "\n\n", "a", "b", "c", "d", "e", "g", "h", "i", "l", "m", "n", "o", "r",
        "s", "t", "u", "w", "H", "W", "!", "?", "2", "+", "=", "4", "he", "ll", "lo", "hel",
        "hell", "hello", "He", "Hel", "Hell", "Hello", "\u{2581}w", "\u{2581}wo", "\u{2581}wor",
        "\u{2581}worl", "\u{2581}world", "us", "use", "user", "mo", "mod", "mode", "model",
        "th", "tho", "thou", "thoug", "though", "thought", "\u{2581}W", "\u{2581}Wo", "\u{2581}Wor",
        "\u{2581}Worl", "\u{2581}World",
    ] {
        push_tok(tok);
    }

    // <0x00>..<0xFF> byte fallback tokens (optionally omit 0xF0 to test missing-byte refusal)
    for b in 0u16..=255 {
        if !include_all_hex_bytes && b == 0xF0 {
            continue;
        }
        push_tok(&format!("<0x{b:02X}>"));
    }

    let added_tokens = format!(
        r#"[
            {{"id":{pad_id},"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{eos_id},"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{bos_id},"content":"<bos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{unk_id},"content":"<unk>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{turn_open_id},"content":"<|turn>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{turn_close_id},"content":"<turn|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{chan_open_id},"content":"<|channel>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{chan_close_id},"content":"<channel|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":{verbatim_meta_id},"content":"<|keep\u2581raw|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}}
        ]"#
    );

    let doc = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": {added_tokens},
            "normalizer": {{"type": "Replace", "pattern": {{"String": " "}}, "content": "\u2581"}},
            "pre_tokenizer": {pre_tokenizer_json},
            "post_processor": {{
                "type": "TemplateProcessing",
                "single": [{{"Sequence": {{"id": "A", "type_id": 0}}}}],
                "pair": [{{"Sequence": {{"id": "A", "type_id": 0}}}}, {{"Sequence": {{"id": "B", "type_id": 1}}}}],
                "special_tokens": {{}}
            }},
            "decoder": {{
                "type": "Sequence",
                "decoders": [
                    {{"type": "Replace", "pattern": {{"String": "\u2581"}}, "content": " "}},
                    {{"type": "ByteFallback"}},
                    {{"type": "Fuse"}}
                ]
            }},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": true,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": {{{vocab}}},
                "merges": {merges_json}
            }}
        }}"#,
        vocab = vocab_entries.join(","),
    );
    json::parse(&doc).unwrap()
}

const DEFAULT_PRE_TOKENIZER: &str =
    r#"{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}"#;

const DEFAULT_ARRAY_MERGES: &str = r#"[
    ["H","e"], ["He","l"], ["Hel","l"], ["Hell","o"],
    ["\u2581","w"], ["\u2581w","o"], ["\u2581wo","r"], ["\u2581wor","l"], ["\u2581worl","d"],
    ["u","s"], ["us","e"], ["use","r"],
    ["m","o"], ["mo","d"], ["mod","e"], ["mode","l"],
    ["t","h"], ["th","o"], ["tho","u"], ["thou","g"], ["thoug","h"], ["though","t"],
    ["\u2581","W"], ["\u2581W","o"], ["\u2581Wo","r"], ["\u2581Wor","l"], ["\u2581Worl","d"]
]"#;

const DEFAULT_STRING_MERGES: &str = r#"[
    "H e", "He l", "Hel l", "Hell o",
    "\u2581 w", "\u2581w o", "\u2581wo r", "\u2581wor l", "\u2581worl d",
    "u s", "us e", "use r",
    "m o", "mo d", "mod e", "mode l",
    "t h", "th o", "tho u", "thou g", "thoug h", "though t",
    "\u2581 W", "\u2581W o", "\u2581Wo r", "\u2581Wor l", "\u2581Worl d"
]"#;

fn set_json_path(root: &mut Json, path: &[&str], value: Json) {
    let mut cur = root;
    for (i, k) in path.iter().enumerate() {
        let Json::Object(m) = cur else {
            panic!("expected object at {k}");
        };
        if i == path.len() - 1 {
            if let Some(pos) = m.iter().position(|(kk, _)| kk == k) {
                m[pos].1 = value;
            } else {
                m.push(((*k).to_string(), value));
            }
            return;
        }
        let pos = m.iter().position(|(kk, _)| kk == k).unwrap();
        cur = &mut m[pos].1;
    }
}

fn remove_json_key(root: &mut Json, path: &[&str]) {
    let mut cur = root;
    for (i, k) in path.iter().enumerate() {
        let Json::Object(m) = cur else {
            panic!("expected object at {k}");
        };
        if i == path.len() - 1 {
            m.retain(|(kk, _)| kk != k);
            return;
        }
        let pos = m.iter().position(|(kk, _)| kk == k).unwrap();
        cur = &mut m[pos].1;
    }
}

#[test]
fn hf_gemma4_space_metaspace_roundtrip_and_piece_apis() {
    let tok = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();
    let tok_str_merges = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_STRING_MERGES,
        true,
    ))
    .unwrap();

    let text = "Hello world!";
    let ids = tok.encode(text, false).unwrap();
    assert_eq!(ids, tok_str_merges.encode(text, false).unwrap());
    assert_eq!(
        ids,
        vec![
            tok.token_to_id("Hello").unwrap(),
            tok.token_to_id("\u{2581}world").unwrap(),
            tok.token_to_id("!").unwrap(),
        ]
    );
    assert_eq!(tok.decode(&ids, false).unwrap(), text);
    assert_eq!(tok.decode(&ids, true).unwrap(), text);

    // Leading space becomes ▁ without extra dummy-space stripping
    let leading = " Hello";
    let leading_ids = tok.encode(leading, false).unwrap();
    assert_eq!(
        leading_ids,
        vec![tok.token_to_id("\u{2581}").unwrap(), tok.token_to_id("Hello").unwrap()]
    );
    assert_eq!(tok.decode(&leading_ids, false).unwrap(), leading);
    assert!(!tok.lstrip_leading_space());

    // token_piece_bytes and append_token_bytes match decode_bytes
    let mut streamed = Vec::new();
    let mut lstrip = tok.lstrip_leading_space();
    let mut per_piece = Vec::new();
    for &id in &ids {
        tok.append_token_bytes(id, false, &mut lstrip, &mut streamed).unwrap();
        per_piece.extend_from_slice(&tok.token_piece_bytes(id, false).unwrap());
    }
    assert_eq!(streamed, text.as_bytes());
    assert_eq!(per_piece, text.as_bytes());
}

#[test]
fn hf_gemma4_multiline_newline_runs_and_non_vocab_splits() {
    let tok = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();

    let nl1 = tok.token_to_id("\n").unwrap();
    let nl2 = tok.token_to_id("\n\n").unwrap();
    let hello = tok.token_to_id("Hello").unwrap();
    let world = tok.token_to_id("\u{2581}world").unwrap();

    // Pure \n and \n\n hit the vocab shortcut directly
    assert_eq!(tok.encode("Hello\n\n world", false).unwrap(), vec![hello, nl2, world]);
    assert_eq!(tok.encode("Hello\n world", false).unwrap(), vec![hello, nl1, world]);

    // 3 newlines is not a single vocab token and no ("\n", "\n") merge is defined, so it splits to 3x "\n"
    let three_nl = tok.encode("Hello\n\n\n world", false).unwrap();
    assert_eq!(three_nl, vec![hello, nl1, nl1, nl1, world]);
    assert_eq!(tok.decode(&three_nl, false).unwrap(), "Hello\n\n\n world");
}

#[test]
fn hf_gemma4_hex_byte_fallback_roundtrip_and_missing_byte_error() {
    let tok = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();

    // Multi-byte UTF-8 (emoji U+1F680 = F0 9F 9A 80, CJK U+4E2D = E4 B8 AD)
    let sample = "Hello 🚀中 world";
    let ids = tok.encode(sample, false).unwrap();
    assert!(ids.contains(&tok.token_to_id("<0xF0>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0x9F>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0x9A>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0x80>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0xE4>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0xB8>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<0xAD>").unwrap()));
    assert_eq!(tok.decode(&ids, false).unwrap(), sample);
    assert_eq!(tok.decode_bytes(&ids, false).unwrap(), sample.as_bytes());

    // Raw single-byte round-trip via token_piece_bytes / decode_bytes
    let raw_id = tok.token_to_id("<0xFF>").unwrap();
    assert_eq!(tok.token_piece_bytes(raw_id, false).unwrap(), vec![0xFF]);
    assert_eq!(tok.decode_bytes(&[raw_id], false).unwrap(), vec![0xFF]);

    // Missing <0xF0> produces the exact pinned Gemma 4 byte-fallback error
    let tok_missing = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        false,
    ))
    .unwrap();
    let err = tok_missing.encode("🚀", false).unwrap_err();
    match err {
        Error::Unsupported(msg) => {
            assert_eq!(msg, "Gemma 4 byte 0xF0 has no <0xF0> fallback token");
        }
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
}

#[test]
fn hf_gemma4_special_tokens_verbatim_and_pre_tokenizer_variants() {
    // 1. Standard Split(MergedWithPrevious, invert=false)
    let tok_split = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();
    // 2. pre_tokenizer: null
    let tok_null = Tokenizer::from_json(&build_synthetic_gemma4_json(
        "null",
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();
    // 3. Split(MergedWithPrevious) with invert omitted (treated as false)
    let tok_no_invert = Tokenizer::from_json(&build_synthetic_gemma4_json(
        r#"{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious"}"#,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();

    let prompt = "<bos><|turn>user\nHello world<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Hello<turn|><eos>";
    let ids_split = tok_split.encode(prompt, false).unwrap();
    assert_eq!(ids_split, tok_null.encode(prompt, false).unwrap());
    assert_eq!(ids_split, tok_no_invert.encode(prompt, false).unwrap());
    assert_eq!(ids_split[0], tok_split.token_to_id("<bos>").unwrap());
    assert_eq!(ids_split[1], tok_split.token_to_id("<|turn>").unwrap());
    assert_eq!(*ids_split.last().unwrap(), tok_split.token_to_id("<eos>").unwrap());

    // skip_special_tokens = false preserves markers; true strips special tokens
    assert_eq!(tok_split.decode(&ids_split, false).unwrap(), prompt);
    assert_eq!(
        tok_split.decode(&ids_split, true).unwrap(),
        "user\nHello world\nmodel\nthought\nHello"
    );

    // Non-special added token with ▁ decodes verbatim (via verbatim_ids, matching gguf.rs:427)
    let raw_tok = "<|keep\u{2581}raw|>";
    let raw_ids = tok_split.encode(raw_tok, false).unwrap();
    assert_eq!(raw_ids, vec![tok_split.token_to_id(raw_tok).unwrap()]);
    assert_eq!(tok_split.decode(&raw_ids, false).unwrap(), raw_tok);
    assert_eq!(tok_split.decode(&raw_ids, true).unwrap(), raw_tok);
    assert_eq!(tok_split.token_piece_bytes(raw_ids[0], false).unwrap(), raw_tok.as_bytes());
}

#[test]
fn hf_gemma4_str_merges_fallback_parity() {
    // Include one synthetic merge whose tokens are absent from vocab to trigger str_merges fallback
    let fallback_merges = r#"[
        ["H","e"], ["He","l"], ["Hel","l"], ["Hell","o"],
        ["\u2581","w"], ["\u2581w","o"], ["\u2581wo","r"], ["\u2581wor","l"], ["\u2581worl","d"],
        ["not_in_vocab_a", "not_in_vocab_b"]
    ]"#;
    let tok_fast = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();
    let tok_fallback = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        fallback_merges,
        true,
    ))
    .unwrap();

    for sample in ["Hello world!", "Hello\n\n world 🚀", "<bos>Hello world<eos>"] {
        let ids_fast = tok_fast.encode(sample, false).unwrap();
        let ids_fb = tok_fallback.encode(sample, false).unwrap();
        assert_eq!(ids_fast, ids_fb, "str_merges fallback mismatch on {sample:?}");
        assert_eq!(tok_fallback.decode(&ids_fb, false).unwrap(), sample);
    }
}

#[test]
fn hf_gemma4_fail_closed_rejection_matrix() {
    let base = build_synthetic_gemma4_json(DEFAULT_PRE_TOKENIZER, DEFAULT_ARRAY_MERGES, true);
    let parse = |s: &str| json::parse(s).unwrap();

    let assert_unsupported = |label: &str, mutate: &dyn Fn(&mut Json)| {
        let mut j = base.clone();
        mutate(&mut j);
        let res = Tokenizer::from_json(&j);
        assert!(
            matches!(res, Err(Error::Unsupported(_))),
            "{label}: expected Err(Error::Unsupported), got {:?}",
            res.err()
        );
    };

    let assert_format = |label: &str, mutate: &dyn Fn(&mut Json)| {
        let mut j = base.clone();
        mutate(&mut j);
        let res = Tokenizer::from_json(&j);
        assert!(
            matches!(res, Err(Error::Format(_))),
            "{label}: expected Err(Error::Format), got {:?}",
            res.err()
        );
    };

    // 1. Mismatched normalizer + ByteLevel decoder
    assert_unsupported("gemma4 normalizer + ByteLevel decoder", &|j| {
        set_json_path(j, &["decoder"], parse(r#"{"type":"ByteLevel"}"#));
    });
    // 2. Gemma 4 normalizer + byte_fallback: false
    assert_unsupported("gemma4 normalizer + byte_fallback:false", &|j| {
        set_json_path(j, &["model", "byte_fallback"], Json::Bool(false));
    });
    // 3. Gemma 4 normalizer + byte_fallback absent
    assert_unsupported("gemma4 normalizer + byte_fallback absent", &|j| {
        remove_json_key(j, &["model", "byte_fallback"]);
    });
    // 4. ByteLevel normalizer (null) + byte_fallback: true
    assert_unsupported("null normalizer + ByteLevel pt/dec + byte_fallback:true", &|j| {
        set_json_path(j, &["normalizer"], Json::Null);
        set_json_path(j, &["pre_tokenizer"], parse(r#"{"type":"ByteLevel","add_prefix_space":false}"#));
        set_json_path(j, &["decoder"], parse(r#"{"type":"ByteLevel"}"#));
        set_json_path(j, &["model", "byte_fallback"], Json::Bool(true));
    });
    // 5. ByteLevel normalizer (null) + Gemma 4 decoder
    assert_unsupported("null normalizer + gemma4 decoder", &|j| {
        set_json_path(j, &["normalizer"], Json::Null);
        set_json_path(j, &["pre_tokenizer"], parse(r#"{"type":"ByteLevel","add_prefix_space":false}"#));
    });
    // 6. ignore_merges: true
    assert_unsupported("ignore_merges:true", &|j| {
        set_json_path(j, &["model", "ignore_merges"], Json::Bool(true));
    });
    // 7. dropout non-null, continuing_subword_prefix, end_of_word_suffix
    assert_unsupported("dropout:0.1", &|j| {
        set_json_path(j, &["model", "dropout"], parse("0.1"));
    });
    assert_unsupported("continuing_subword_prefix", &|j| {
        set_json_path(j, &["model", "continuing_subword_prefix"], Json::String("##".into()));
    });
    assert_unsupported("end_of_word_suffix", &|j| {
        set_json_path(j, &["model", "end_of_word_suffix"], Json::String("</w>".into()));
    });
    // 8. pre_tokenizer invert: true, wrong behavior, extra key
    assert_unsupported("pre_tokenizer invert:true", &|j| {
        set_json_path(j, &["pre_tokenizer", "invert"], Json::Bool(true));
    });
    assert_unsupported("pre_tokenizer behavior:Isolated", &|j| {
        set_json_path(j, &["pre_tokenizer", "behavior"], Json::String("Isolated".into()));
    });
    assert_unsupported("pre_tokenizer extra field", &|j| {
        set_json_path(j, &["pre_tokenizer", "extra"], Json::Bool(false));
    });
    // 9. Wrong decoder sequence order
    assert_unsupported("wrong decoder order [ByteFallback, Replace, Fuse]", &|j| {
        set_json_path(
            j,
            &["decoder"],
            parse(
                r#"{"type":"Sequence","decoders":[
                    {"type":"ByteFallback"},
                    {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
                    {"type":"Fuse"}
                ]}"#,
            ),
        );
    });
    assert_unsupported("wrong decoder order [Replace, Fuse, ByteFallback]", &|j| {
        set_json_path(
            j,
            &["decoder"],
            parse(
                r#"{"type":"Sequence","decoders":[
                    {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
                    {"type":"Fuse"},
                    {"type":"ByteFallback"}
                ]}"#,
            ),
        );
    });
    // 10. Extra field on normalizer
    assert_unsupported("normalizer extra field", &|j| {
        set_json_path(j, &["normalizer", "extra"], Json::Bool(true));
    });
    // 11. normalized: true added token (explicit and implicit default for special: false)
    assert_unsupported("added token normalized:true", &|j| {
        set_json_path(
            j,
            &["added_tokens"],
            parse(r#"[{"id":0,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":true}]"#),
        );
    });
    assert_unsupported("added token special:false with omitted normalized", &|j| {
        set_json_path(
            j,
            &["added_tokens"],
            parse(r#"[{"id":0,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"special":false}]"#),
        );
    });
    // 12. Duplicate merges (both fast id_merges path and fallback str_merges path)
    assert_format("duplicate merge (fast id_merges path)", &|j| {
        set_json_path(j, &["model", "merges"], parse(r#"[["H","e"],["H","e"]]"#));
    });
    assert_format("duplicate merge (fallback str_merges path)", &|j| {
        set_json_path(
            j,
            &["model", "merges"],
            parse(r#"[["missing_x","missing_y"],["H","e"],["H","e"]]"#),
        );
    });
    // 13. Empty merge parts (array and string forms) and malformed merges
    assert_format("empty left merge part (array)", &|j| {
        set_json_path(j, &["model", "merges"], parse(r#"[["","e"]]"#));
    });
    assert_format("empty right merge part (array)", &|j| {
        set_json_path(j, &["model", "merges"], parse(r#"[["H",""]]"#));
    });
    assert_format("empty left merge part (string)", &|j| {
        set_json_path(j, &["model", "merges"], parse(r#"[" e"]"#));
    });
    assert_format("three-part string merge", &|j| {
        set_json_path(j, &["model", "merges"], parse(r#"["H e l"]"#));
    });
    assert_format("fallback merge part with space", &|j| {
        set_json_path(
            j,
            &["model", "merges"],
            parse(r#"[["missing_x","missing_y"],["a b","c"]]"#),
        );
    });

    // 14. parse_special = false remains Error::Unsupported on tokenizer.json
    let tok = Tokenizer::from_json(&base).unwrap();
    assert!(matches!(tok.encode_with("Hello", false, false), Err(Error::Unsupported(_))));
}

#[test]
fn hf_gemma4_chat_delimiters_and_sft_jsonl_encoding() {
    let tok = Tokenizer::from_json(&build_synthetic_gemma4_json(
        DEFAULT_PRE_TOKENIZER,
        DEFAULT_ARRAY_MERGES,
        true,
    ))
    .unwrap();

    let delims = ChatDelimiters::detect(&tok).unwrap();
    assert_eq!(delims.user_open, "<bos><|turn>user\n");
    assert_eq!(delims.assistant_open, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    assert_eq!(delims.turn_close, "<turn|>");

    let jsonl = concat!(
        r#"{"prompt":"Hello","response":"World","append_eos":true}"#,
        "\n",
        r#"{"prompt":"Hello","response":"World","append_eos":false}"#,
        "\n",
    );
    let rows = parse_lora_jsonl(jsonl, "synthetic.jsonl").unwrap();
    assert_eq!(rows.len(), 2);

    let turn_close_id = tok.token_to_id("<turn|>").unwrap();
    let (ids_eos, mask_eos) = delims.encode_lora_row(&tok, &rows[0], false, "synthetic.jsonl", 0).unwrap();
    let (ids_no_eos, mask_no_eos) =
        delims.encode_lora_row(&tok, &rows[1], true, "synthetic.jsonl", 1).unwrap();

    assert_eq!(*ids_eos.last().unwrap(), turn_close_id);
    assert_eq!(ids_eos.len(), ids_no_eos.len() + 1);
    assert_eq!(&ids_eos[..ids_no_eos.len()], &ids_no_eos[..]);
    assert_eq!(mask_eos.len(), ids_eos.len());
    assert_eq!(mask_no_eos.len(), ids_no_eos.len());
    assert!(mask_eos.iter().any(|&b| b));
    assert!(mask_no_eos.iter().any(|&b| b));
    // First token (<bos>) is prompt, never target
    assert!(!mask_eos[0]);
    assert!(!mask_no_eos[0]);

    // Preference pair encoding also preserves clean prompt prefix
    let pair = delims.encode_pair(&tok, "Hello", "Hello world", "World").unwrap();
    assert!(pair.prompt_len > 0);
    assert_eq!(
        &pair.chosen_tokens[..pair.prompt_len],
        &pair.rejected_tokens[..pair.prompt_len]
    );
}

#[test]
fn hf_gemma4_from_file_loads_chat_meta_and_post_processor() {
    let dir = std::env::temp_dir().join(format!(
        "rustymetal_hf_gemma4_tok_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tok_json = build_synthetic_gemma4_json(DEFAULT_PRE_TOKENIZER, DEFAULT_ARRAY_MERGES, true);
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_json()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"bos_token":"<bos>","eos_token":"<eos>","unk_token":"<unk>","pad_token":"<pad>"}"#,
    )
    .unwrap();

    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(tok.chat_meta().bos_token.as_deref(), Some("<bos>"));
    assert_eq!(tok.chat_meta().eos_token.as_deref(), Some("<eos>"));
    assert_eq!(tok.chat_meta().unk_token.as_deref(), Some("<unk>"));
    assert_eq!(tok.chat_meta().pad_token.as_deref(), Some("<pad>"));
    // TemplateProcessing pair layout preserved
    let (pair_ids, type_ids) = tok.encode_pair("Hello", "world").unwrap();
    assert!(!pair_ids.is_empty());
    assert_eq!(pair_ids.len(), type_ids.len());
    assert!(type_ids.contains(&0) && type_ids.contains(&1));
}

#[test]
#[ignore = "requires local HF model dir"]
fn hf_gemma4_disk_smoke_if_present() {
    let base = std::env::var("RMX_HF_MODELS_DIR")
        .expect("RMX_HF_MODELS_DIR must be set to run this ignored test");
    let path = std::path::PathBuf::from(base).join("gemma-4-26B-A4B-it/tokenizer.json");
    assert!(path.exists(), "missing local HF Gemma 4 tokenizer fixture at {}", path.display());
    let tok = Tokenizer::from_file(&path).unwrap();
    assert_eq!(tok.vocab_size(), 262_144);
    assert_eq!(tok.chat_meta().bos_token.as_deref(), Some("<bos>"));
    assert_eq!(tok.chat_meta().eos_token.as_deref(), Some("<eos>"));
    let delims = ChatDelimiters::detect(&tok).unwrap();
    assert_eq!(delims.user_open, "<bos><|turn>user\n");

    let samples = [
        "Hello, world! 2 + 2 = 4.",
        "Emoji 🚀🔥 and CJK 中文 test",
        "line 1\n\nline 2\n\n\nline 3",
        "<bos><|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>4<turn|><eos>",
    ];
    for s in samples {
        let ids = tok.encode(s, false).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids, false).unwrap(), s);
    }
}
