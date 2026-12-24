//! Public tokenizer and chat-template checks at encoding and evaluation boundaries.

use super::hf_to_gguf_tok::metadata_gguf;
use crate::tmp_path::TmpPath;
use rustymetal::Error;
use rustymetal::gguf::{ArrayValue, Value as GgufValue};
use rustymetal::hf_to_gguf::tokenizer_gguf_metadata;
use rustymetal::json::{Json, parse};
use rustymetal::serve::chat::encode_cli_chat_prompt;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::tokenizer::jinja::{ChatTemplate, Value, render_template};
use std::collections::HashMap;

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let a = chunk[0];
        let b = chunk.get(1).copied().unwrap_or(0);
        let c = chunk.get(2).copied().unwrap_or(0);
        let digits = [
            a >> 2,
            (a & 3) << 4 | b >> 4,
            (b & 15) << 2 | c >> 6,
            c & 63,
        ];
        for (i, digit) in digits.into_iter().enumerate() {
            out.push(if i <= chunk.len() {
                char::from(DIGITS[usize::from(digit)])
            } else {
                '='
            });
        }
    }
    out
}

fn precompiled_map() -> Vec<u8> {
    let mut trie = [0u32; 256];
    // Each node uses relative XOR offset 1. Leaves point into b"X\0bad\0".
    // The first two paths share "界"; the longer match ends inside the next scalar.
    // A separate path ends after the third UTF-8 byte of "😀".
    let unit = |label: u8, leaf: bool| (1u32 << 10) | (u32::from(leaf) << 8) | u32::from(label);
    trie[0xe7] = unit(0xe7, false);
    trie[115] = unit(0x95, false);
    trie[254] = unit(0x8c, true);
    trie[255] = 0;
    trie[15] = unit(0xf0, true);
    trie[14] = 2;
    trie[0xf0] = unit(0xf0, false);
    trie[110] = unit(0x9f, false);
    trie[247] = unit(0x98, true);
    trie[246] = 2;
    let mut bytes = (u32::try_from(trie.len()).unwrap() * 4)
        .to_le_bytes()
        .to_vec();
    bytes.extend(trie.into_iter().flat_map(u32::to_le_bytes));
    bytes.extend_from_slice(b"X\0bad\0");
    bytes
}

#[test]
fn hf_and_gguf_unigram_keep_multibyte_scalars_whole_through_charsmap_and_viterbi() {
    let dir = TmpPath::dir("tokenizer-boundaries", "utf8");
    let path = dir.join("tokenizer.json");
    let charsmap = precompiled_map();
    std::fs::write(
        &path,
        format!(
            r#"{{
                "normalizer":{{"type":"Precompiled","precompiled_charsmap":"{}"}},
                "pre_tokenizer":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"}},
                "model":{{"type":"Unigram","unk_id":0,"vocab":[
                    ["<unk>",0],["</s>",0],["<pad>",0],["X",-2],["😀",-2],
                    ["é",-1],["X😀",-1],["bad",-1]
                ]}}
            }}"#,
            base64(&charsmap)
        ),
    )
    .unwrap();
    let hf = Tokenizer::from_file(&path).unwrap();
    let md = tokenizer_gguf_metadata(&dir, 8).unwrap();
    let gguf = metadata_gguf(&dir, &md);
    assert_eq!(
        gguf.get("tokenizer.ggml.precompiled_charsmap"),
        Some(&GgufValue::Array(ArrayValue::U8(charsmap)))
    );
    let converted = Tokenizer::from_gguf(&gguf).unwrap();
    for tok in [hf, converted] {
        for (text, ids, normalized) in [
            ("界😀é界", &[6, 5, 3][..], "X😀éX"),
            ("😀界", &[4, 3][..], "😀X"),
            ("界界😀", &[3, 6][..], "XX😀"),
        ] {
            assert_eq!(tok.encode(text, false).unwrap(), ids, "{text:?}");
            assert_eq!(tok.decode(ids, false).unwrap(), normalized, "{text:?}");
        }
        assert_eq!(tok.encode("é🦀界", false).unwrap(), [5, 0, 3]);
        assert_eq!(tok.encode("", false).unwrap(), []);
    }
}

#[test]
fn gguf_score_validation_covers_control_and_unused_entries_and_wrong_table_lengths() {
    const SCORES: &str = "tokenizer.ggml.scores";
    let dir = TmpPath::dir("tokenizer-boundaries", "scores");
    let mut md = vec![
        (
            "tokenizer.ggml.model".into(),
            GgufValue::String("t5".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(ArrayValue::String(
                ["<pad>", "</s>", "<unk>", "界", "😀", "<unused>"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            )),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(ArrayValue::I32(vec![3, 3, 2, 1, 1, 5])),
        ),
    ];
    let from_file = |md: &[(String, GgufValue)]| Tokenizer::from_gguf(&metadata_gguf(&dir, md));
    assert_eq!(
        from_file(&md).unwrap().encode("界😀", true).unwrap(),
        [3, 4, 1]
    );

    let assert_bad_table = |table: ArrayValue, expected: &str| {
        let mut md = md.clone();
        md.push((SCORES.into(), GgufValue::Array(table)));
        match from_file(&md) {
            Err(Error::Format(msg)) => assert_eq!(msg, format!("GGUF tokenizer: {expected}")),
            Err(e) => panic!("expected score table format error, got {e}"),
            Ok(_) => panic!("accepted invalid score table: {expected}"),
        }
    };
    for len in [0, 5, 7] {
        assert_bad_table(
            ArrayValue::F32(vec![0.0; len]),
            "tokenizer.ggml.scores must be an f32 per token",
        );
    }
    assert_bad_table(
        ArrayValue::I32(vec![0; 6]),
        "tokenizer.ggml.scores must be an f32 per token",
    );
    for (idx, bad) in [(0, f32::NAN), (3, f32::INFINITY), (5, f32::NEG_INFINITY)] {
        let mut scores = vec![0.0; 6];
        scores[idx] = bad;
        assert_bad_table(
            ArrayValue::F32(scores),
            &format!("{SCORES}[{idx}] is non-finite ({bad})"),
        );
    }
    md.push((
        SCORES.into(),
        GgufValue::Array(ArrayValue::F32(vec![0.0, 0.0, 0.0, -1.0, -2.0, 0.0])),
    ));
    assert_eq!(
        from_file(&md).unwrap().encode("界😀", true).unwrap(),
        [3, 4, 1]
    );
}

fn render(src: &str) -> String {
    render_template(src, HashMap::new()).unwrap()
}

fn assert_render_error(result: rustymetal::Result<String>, expected: &str) {
    match result {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, format!("chat_template: {expected}")),
        Err(e) => panic!("expected {expected:?}, got {e}"),
        Ok(out) => panic!("expected {expected:?}, got {} output bytes", out.len()),
    }
}

#[test]
fn jinja_block_expression_and_macro_depth_have_adjacent_controls() {
    let blocks = |n| format!("{}ok{}", "{% if true %}".repeat(n), "{% endif %}".repeat(n));
    let grouping = |n| format!("{{{{ {}1{} }}}}", "(".repeat(n), ")".repeat(n));
    for (ok, expected, denied, want) in [
        (
            blocks(64),
            "ok",
            blocks(65),
            "template block nesting exceeds maximum depth (64)",
        ),
        (
            grouping(64),
            "1",
            grouping(65),
            "expression nesting exceeds maximum depth (64)",
        ),
    ] {
        assert_eq!(render(&ok), expected);
        assert!(
            matches!(
                ChatTemplate::parse(&denied),
                Err(Error::Format(ref msg)) if msg == &format!("chat_template parse error: {want}")
            ),
            "expected {want}"
        );
    }

    // A flat infix expression uses little parser nesting but generates a deep evaluation tree.
    let addition_chain = |n| format!("{{{{ {} }}}}", vec!["1"; n].join(" + "));
    assert_eq!(render(&addition_chain(256)), "256");
    let deep_eval = ChatTemplate::parse(&addition_chain(257)).unwrap();
    assert_render_error(
        deep_eval.render(HashMap::new()),
        "expression evaluation exceeded maximum nesting depth",
    );

    let template = ChatTemplate::parse(
        "{% macro dots(n) %}.{% if n > 0 %}{{ dots(n - 1) }}{% endif %}{% endmacro %}{{ dots(count) }}",
    ).unwrap();
    let run = |count| template.render(HashMap::from([("count".into(), Value::Int(count))]));
    assert_eq!(run(62).unwrap(), ".".repeat(63));
    assert_render_error(
        run(63),
        "macro 'dots' exceeded maximum recursion depth (64)",
    );
    assert_eq!(
        run(1).unwrap(),
        "..",
        "render budget and stack are request-local"
    );
}

#[test]
fn jinja_range_steps_and_utf8_output_limits_are_enforced_per_render() {
    assert_eq!(render("{{ range(262144) | length }}"), "262144");
    assert_render_error(
        render_template("{{ range(262145) | length }}", HashMap::new()),
        "range() exceeds maximum template length limit",
    );

    // Each iteration builds an allowed list and charges 200,000 evaluation steps.
    let loop_template =
        ChatTemplate::parse("{% for i in range(count) %}{% set v = [i] * 200000 %}{% endfor %}ok")
            .unwrap();
    let run_loop =
        |count| loop_template.render(HashMap::from([("count".into(), Value::Int(count))]));
    assert_eq!(run_loop(24).unwrap(), "ok");
    assert_render_error(run_loop(25), "template evaluation exceeded step limit");
    assert_eq!(run_loop(1).unwrap(), "ok");

    let output_template = ChatTemplate::parse(
        r#"{% set chunk = "é" * 262144 %}{% for _ in range(64) %}{{ chunk }}{% endfor %}{{ suffix }}"#,
    ).unwrap();
    let run_out = |suffix: &str| {
        output_template.render(HashMap::from([(
            "suffix".into(),
            Value::Str(suffix.into()),
        )]))
    };
    let out = run_out("").unwrap();
    assert_eq!(out.len(), 32 * 1024 * 1024);
    assert!(out.chars().all(|ch| ch == 'é'));
    drop(out);
    assert_render_error(run_out("!"), "rendered chat_template exceeded 32 MiB limit");
}

#[test]
fn jinja_signed_extremes_terminate_and_malformed_syntax_fails_at_the_right_stage() {
    let context = || {
        HashMap::from([
            ("lo".into(), Value::Int(i64::MIN)),
            ("hi".into(), Value::Int(i64::MAX)),
            ("s".into(), Value::Str("é界😀".into())),
        ])
    };
    let controls = [
        (
            "{{ hi + 1 }}|{{ lo - 1 }}|{{ hi * 2 }}|{{ lo // -1 }}|{{ lo % -1 }}",
            "9223372036854775807|-9223372036854775808|9223372036854775807|9223372036854775807|0",
        ),
        (
            "{{ range(hi - 1, hi, 2) | tojson }}|{{ range(lo + 1, lo, -2) | tojson }}",
            "[9223372036854775806]|[-9223372036854775807]",
        ),
        ("{{ s[1::hi] }}|{{ s[::lo] }}|{{ s[lo:hi] }}", "界|😀|é界😀"),
    ];
    for (src, expected) in controls {
        assert_eq!(render_template(src, context()).unwrap(), expected, "{src}");
    }
    for malformed in ["{{ 1 + }}", "{{ [1, 2 }}", "{{ 'a' | }}"] {
        assert!(
            matches!(ChatTemplate::parse(malformed), Err(Error::Format(_))),
            "{malformed}"
        );
    }
    for (src, expected) in [
        ("{{ s[::0] }}", "slice step cannot be zero"),
        ("{{ range(lo, hi, 0) }}", "range() arg 3 must not be zero"),
        (
            "{{ s | replace('é') }}",
            "replace filter requires 'new' argument",
        ),
        (
            "{{ s | unknown_test_filter }}",
            "unknown Jinja filter \"unknown_test_filter\"",
        ),
    ] {
        assert_render_error(render_template(src, context()), expected);
    }
}

#[test]
fn cli_chat_treats_message_delimiters_as_literal_data() {
    let bytes = (0..=u8::MAX)
        .map(|b| format!(r#"["<0x{b:02X}>",-1]"#))
        .collect::<Vec<_>>()
        .join(",");
    let tokenizer = Tokenizer::from_json(&parse(&format!(
        r#"{{"pre_tokenizer":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"}},
        "model":{{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["<unk>",0],{bytes}]}}}}"#,
    )).unwrap()).unwrap();
    const SRC: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}";
    let message = "é😀{{-7*6-}}{% if false %}visible{% endif %}{#still text#}";
    let expected = format!("[user]{message}[assistant]");
    let vars = parse(&format!(
        r#"{{"messages":[{{"role":"user","content":{}}}],"add_generation_prompt":true}}"#,
        Json::String(message.into()).to_json(),
    ))
    .unwrap();
    assert_eq!(
        ChatTemplate::parse(SRC)
            .unwrap()
            .render_json(&vars)
            .unwrap(),
        expected
    );

    let ids = encode_cli_chat_prompt(&tokenizer, false, None, message, Some(SRC), None)
        .unwrap()
        .unwrap();
    assert_eq!(ids, tokenizer.encode_rendered_chat(&expected).unwrap());
    assert!(
        !ids.contains(&0),
        "byte fallback must preserve the literal markers instead of collapsing to unknown"
    );
}
