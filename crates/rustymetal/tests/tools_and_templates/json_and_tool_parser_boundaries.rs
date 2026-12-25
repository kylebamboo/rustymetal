//! JSON limits and tool-region framing at streaming and request boundaries.

use super::{check, defs, synthetic_tok};
use rustymetal::Error;
use rustymetal::json::{self, Json, MAX_DEPTH};
use rustymetal::serve::chat::{ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use rustymetal::serve::tools::format::{
    HARMONY_OPEN, HARMONY_SEP, LFM2_CALL_END, LFM2_CALL_START, call_id, render_calls,
};
use rustymetal::serve::tools::opener::{CallOpener, TokenText, route_answer};
use rustymetal::serve::tools::{
    ToolChoice, ToolDef, ToolFamily, ToolStreamParser, compile_tool_grammar, parse_tools_and_choice,
};

#[test]
fn json_mixed_containers_accept_the_depth_limit_and_report_the_first_excess_byte() {
    let wrap = |depth| {
        let mut open = String::new();
        let mut close = String::new();
        for i in 0..depth {
            let (prefix, suffix) = if i % 2 == 0 {
                ("[", ']')
            } else {
                (r#"{"k":"#, '}')
            };
            open.push_str(prefix);
            close.push(suffix);
        }
        let inner_offset = open.len();
        (
            format!("{open}null{}", close.chars().rev().collect::<String>()),
            inner_offset,
        )
    };
    let (at_limit, limit_offset) = wrap(MAX_DEPTH);
    let mut at = json::parse(&at_limit).unwrap();
    for i in 0..MAX_DEPTH {
        at = if i % 2 == 0 {
            let Json::Array(mut fields) = at else {
                panic!("expected array at {i}")
            };
            assert_eq!(fields.len(), 1);
            fields.pop().unwrap()
        } else {
            let Json::Object(mut fields) = at else {
                panic!("expected object at {i}")
            };
            assert_eq!(fields.len(), 1);
            let (key, value) = fields.pop().unwrap();
            assert_eq!(key, "k");
            value
        };
    }
    assert_eq!(at, Json::Null);
    let (too_deep, _) = wrap(MAX_DEPTH + 1);
    let err = json::parse(&too_deep).unwrap_err();
    assert_eq!(
        (err.offset, err.message.as_str()),
        (limit_offset, "nesting too deep")
    );
    let truncated = &at_limit[..at_limit.len() - 1];
    let err = json::parse(truncated).unwrap_err();
    assert_eq!(
        (err.offset, err.message.as_str()),
        (truncated.len(), "expected `,` or `]`")
    );
}

#[test]
fn json_rejects_bad_unicode_and_duplicate_decoded_keys() {
    for (text, offset, diagnostic) in [
        (r#""\q""#, 3, "invalid escape"),
        (r#""\uD800""#, 7, "unpaired high surrogate"),
        (r#""\uD800\u0041""#, 13, "invalid low surrogate"),
        (r#""\uDC00""#, 7, "unpaired low surrogate"),
        (r#""café"#, 6, "unterminated string"),
        (
            "{\"k\":\"x\u{001f}\"}",
            7,
            "raw control character in string",
        ),
        (r#"{"a":1,"\u0061":2}"#, 7, r#"duplicate key "a""#),
    ] {
        let err = json::parse(text).unwrap_err();
        assert_eq!(
            (err.offset, err.message.as_str()),
            (offset, diagnostic),
            "{text:?}"
        );
    }
    for invalid in [
        b"\"\xc0\xaf\"".as_slice(),
        b"\"\xed\xa0\x80\"",
        b"\"\xf4\x90\x80\x80\"",
        b"\"\xe2\x82",
    ] {
        let err = json::parse_bytes(invalid).unwrap_err();
        assert_eq!(
            (err.offset, err.message.as_str()),
            (1, "invalid UTF-8"),
            "{invalid:?}"
        );
    }
    assert_eq!(
        json::parse(r#""\uD800\uDC00\uDBFF\uDFFF""#)
            .unwrap()
            .as_str(),
        Some("\u{10000}\u{10ffff}")
    );
}

#[test]
fn json_number_overflow_preserves_source_text_and_refuses_narrow_conversion() {
    for (text, signed, unsigned) in [
        ("-9223372036854775808", Some(i64::MIN), None),
        ("-9223372036854775809", None, None),
        ("9223372036854775807", Some(i64::MAX), Some(i64::MAX as u64)),
        ("9223372036854775808", None, Some(i64::MAX as u64 + 1)),
        ("18446744073709551615", None, Some(u64::MAX)),
        ("18446744073709551616", None, None),
        ("1e0", None, None),
        ("-0", Some(0), None),
    ] {
        let json = json::parse(text).unwrap();
        let number = json.as_number().unwrap();
        assert_eq!(
            (number.as_i64(), number.as_u64()),
            (signed, unsigned),
            "{text}"
        );
        assert_eq!(json.to_json(), text);
    }
    assert_eq!(json::parse("1e309").unwrap().as_f64(), None);
    assert_eq!(
        json::parse("-1e-999").unwrap().as_f64().map(f64::to_bits),
        Some((-0.0_f64).to_bits())
    );
    for malformed in ["+1", "01", "[1,]", "1.", "1e+", "{}{}", "{\"k\":}"] {
        assert!(
            json::parse(malformed).is_err(),
            "accepted malformed JSON {malformed:?}"
        );
    }
}

#[test]
fn qwen_json_distinguishes_truncated_bodies_from_missing_outer_closers() {
    let open = "<tool_call>";
    let close = "</tool_call>";
    for body in [
        r#"{"name":"get_time","arguments":{"tz":"UTC""#,
        r#"{"name":"get_time","arguments":{},"name":"get_weather"}"#,
        r#"{"name":"get_time","arguments":{"tz":"A","\u0074z":"B"}}"#,
        r#"{"name":"get_time","arguments":{"tz": "broken\uD800"}}"#,
    ] {
        for end in ["", close] {
            let text = format!("before {open}{body}{end}");
            check(ToolFamily::QwenJson, &text, &text, &[]);
        }
    }
    let body = r#"{"name":"get_time","arguments":{"tz":"東京","meta":[{"k":"}\""}]}}"#;
    let text = format!("before {open}{body}");
    check(
        ToolFamily::QwenJson,
        &text,
        "before ",
        &[("get_time", r#"{"tz":"東京","meta":[{"k":"}\""}]}"#)],
    );
    let nested = format!("before {open}{open}{body}{close}{close}");
    check(ToolFamily::QwenJson, &nested, &nested, &[]);
}

#[test]
fn xml_regions_preserve_incomplete_openers_and_cdata_delimiters() {
    let family = ToolFamily::Qwen4Xml;
    for text in [
        "before <tool_cal",
        "before <tool_call><function=get_time",
        "before <tool_call><function=get_time</tool_call>",
    ] {
        check(family, text, text, &[]);
    }
    // This family's parser tolerates missing outer and function closing tags at EOS.
    check(
        family,
        "before <tool_call><function=get_time><parameter=tz>UTC</parameter>",
        "before ",
        &[("get_time", r#"{"tz":"UTC"}"#)],
    );

    let text = r#"before <function name="get_time"><param name="tz"><![CDATA[東京</function>]]></param></function> after"#;
    check(
        ToolFamily::MiniCpm,
        text,
        "before  after",
        &[("get_time", r#"{"tz":"東京</function>"}"#)],
    );
    let text = r#"before <function name="get_time"><param name="tz"><![CDATA[東京</function>"#;
    check(ToolFamily::MiniCpm, text, text, &[]);
}

#[test]
fn harmony_requires_a_declared_name_and_complete_object_across_chunks() {
    let family = ToolFamily::Harmony;
    for (name, body) in [
        ("get_time", r#"{"tz":"東京""#),
        ("get_time", r#"{"tz":"UTC","tz":"PST"}"#),
        ("get_time", r#"{"tz":[1,2}}"#),
        ("", "{}"),
        ("unknown", "{}"),
    ] {
        let text = format!("before {HARMONY_OPEN}{name}{HARMONY_SEP}{body}");
        check(family, &text, &format!("before {body}"), &[]);
    }
    let name_only = format!("before {HARMONY_OPEN}get_t");
    check(family, &name_only, "before get_t", &[]);
    let args = r#"{"tz":"\"]}東京","meta":{"items":[{},[]]}}"#;
    let text = format!("before {HARMONY_OPEN}get_time{HARMONY_SEP}{args} after");
    check(family, &text, "before  after", &[("get_time", args)]);
}

#[test]
fn lfm2_rejects_truncated_and_mixed_call_lists_atomically() {
    let family = ToolFamily::Lfm2;
    for body in [
        "[get_time(tz='東京'), get_weather(city='Os",
        "[get_time(tz='UTC'), get_weather(city=get_time())]",
        r"[get_time(tz='\uD800')]",
        "[get_time(tz={'k': ['x', (1, 2]})]",
        "[get_time(tz='UTC')]]",
    ] {
        for end in ["", LFM2_CALL_END] {
            let text = format!("before {LFM2_CALL_START}{body}{end}");
            check(family, &text, &text, &[]);
        }
    }
    let text = format!("{LFM2_CALL_START}[get_time(tz={{'city': ['東京', (1, 2)]}})]");
    check(
        family,
        &text,
        "",
        &[("get_time", r#"{"tz":{"city":["東京",[1,2]]}}"#)],
    );
}

#[test]
fn repeated_calls_keep_separate_ids_and_argument_deltas() {
    let call = ("get_time".into(), r#"{"tz":"UTC"}"#.into());
    for family in [ToolFamily::QwenJson, ToolFamily::Qwen4Xml, ToolFamily::Lfm2] {
        let wire = render_calls(family, &[call.clone(), call.clone()]);
        let mut parser = ToolStreamParser::new(true, family, defs(), 19);
        let mut deltas = Vec::new();
        for ch in wire.chars() {
            let (content, mut step) = parser.push(ch.encode_utf8(&mut [0; 4]));
            assert!(
                content.is_empty(),
                "{family:?}: unexpected text {content:?}"
            );
            deltas.append(&mut step);
        }
        let (tail, mut step) = parser.finish();
        assert!(tail.is_empty(), "{family:?}: unexpected tail {tail:?}");
        deltas.append(&mut step);
        assert_eq!(parser.completed_calls().len(), 2, "{family:?}");
        assert_eq!(deltas.len(), 4);
        for (index, completed) in parser.completed_calls().iter().enumerate() {
            let id = call_id(family, 19, index);
            assert_eq!(completed.id, id);
            assert_eq!(
                (&completed.name, &completed.arguments_json),
                (&call.0, &call.1)
            );
            let header = &deltas[2 * index];
            let body = &deltas[2 * index + 1];
            assert_eq!(
                (
                    header.index,
                    header.id.as_deref(),
                    header.name.as_deref(),
                    header.arguments_delta.as_str()
                ),
                (index, Some(id.as_str()), Some("get_time"), "")
            );
            assert_eq!(
                (
                    body.index,
                    body.id.as_deref(),
                    body.name.as_deref(),
                    body.arguments_delta.as_str()
                ),
                (index, None, None, call.1.as_str())
            );
        }
    }
}

#[test]
fn tool_requests_validate_empty_names_and_preserve_long_declared_names() {
    for name in ["", "has space", "名前"] {
        let request = json::parse(&format!(
            r#"{{"tools":[{{"function":{{"name":{}}}}}]}}"#,
            json::json_quote(name)
        ))
        .unwrap();
        assert!(
            matches!(parse_tools_and_choice(&request),
            Err(Error::InvalidArgument(msg)) if msg.contains("invalid function name")),
            "{name:?}"
        );
    }
    let name = "a".repeat(4096);
    let request = json::parse(&format!(
        r#"{{"tools":[{{"function":{{"name":"{name}"}}}}],"tool_choice":{{"function":{{"name":"{name}"}}}}}}"#,
    )).unwrap();
    let (tools, choice) = parse_tools_and_choice(&request).unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, name);
    assert_eq!(choice, ToolChoice::Named(name.clone()));

    let bare = format!("{HARMONY_OPEN}{name}{HARMONY_SEP}{{}}");
    let mut parser = ToolStreamParser::new(true, ToolFamily::Harmony, tools, 8);
    let (text, deltas) = parser.push(&bare);
    assert_eq!(text, "");
    assert_eq!(deltas.len(), 2);
    let calls = parser.completed_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        (calls[0].name.as_str(), calls[0].arguments_json.as_str()),
        (name.as_str(), "{}")
    );
}

#[test]
fn oversized_schema_bound_is_refused_under_strict_or_forced_tool_use() {
    let parameters =
        json::parse(r#"{"type":"object","properties":{"tz":{"type":"string","maxLength":65537}}}"#)
            .unwrap();
    let mut tool = ToolDef {
        name: "get_time".into(),
        description: String::new(),
        parameters,
        strict: false,
    };
    for family in [ToolFamily::QwenJson, ToolFamily::Harmony] {
        assert!(
            compile_tool_grammar(&[tool.clone()], &ToolChoice::Auto, family)
                .unwrap()
                .is_none()
        );
        assert!(
            matches!(
                compile_tool_grammar(&[tool.clone()], &ToolChoice::Required, family),
                Err(Error::Unsupported(msg)) if msg.contains("maximum supported bound (65536)")
            ),
            "{family:?}"
        );
    }
    tool.strict = true;
    let request = json::parse(&format!(
        r#"{{"tools":[{{"name":"get_time","strict":true,"parameters":{}}}]}}"#,
        tool.parameters.to_json()
    ))
    .unwrap();
    assert!(matches!(parse_tools_and_choice(&request),
        Err(Error::Unsupported(msg)) if msg.contains("maximum supported bound (65536)")));
    let mut valid = tool;
    valid.parameters =
        json::parse(r#"{"type":"object","properties":{"tz":{"type":"string","maxLength":8}}}"#)
            .unwrap();
    assert!(
        compile_tool_grammar(&[valid], &ToolChoice::Required, ToolFamily::QwenJson)
            .unwrap()
            .is_some()
    );
}

#[test]
fn only_the_special_qwen_xml_opener_routes_a_call_after_thought() {
    let family = ToolFamily::Qwen4Xml;
    let tok = synthetic_tok(&["<think>", "</think>", "<tool_call>", "</tool_call>"]);
    let stops = default_stop_token_ids(&tok);
    let mut decoder = TokenStreamDecoder::new(
        ThoughtProtocol::XmlThink {
            prefilled_open: false,
        },
        true,
        vec![],
    );
    family.configure_decoder(&mut decoder, false);
    let mut opener = CallOpener::new(family, &tok, false);
    let mut parser = ToolStreamParser::new(true, family, defs(), 22);
    let mut ids = Vec::new();
    let thought = "consider <tool_call> first";
    let literal = "東京 <think> <tool_call><function=get_weather></function></tool_call> ";
    let tail = "<function=get_time><parameter=tz>UTC</parameter></function>";
    for (special, text) in [
        (true, "<think>"),
        (false, thought),
        (true, "</think>"),
        (false, literal),
        (true, "<tool_call>"),
        (false, tail),
        (true, "</tool_call>"),
    ] {
        if special {
            ids.push(tok.added_token_id(text).unwrap());
        } else {
            ids.extend(text.bytes().map(u32::from));
        }
    }
    let mut reason = String::new();
    let mut answer = String::new();
    let mut count = 0;
    for id in ids {
        let out = decoder.push_token(&tok, &stops, id).unwrap();
        let piece = tok.token_piece_bytes(id, false).unwrap();
        reason.push_str(&out.reasoning_delta);
        let (content, deltas) = route_answer(
            Some(&mut opener),
            None,
            &mut parser,
            TokenText {
                sampled: Some(id),
                piece: &piece,
                reasoning: &out.reasoning_delta,
                content: &out.content_delta,
                ..Default::default()
            },
        );
        answer.push_str(&content);
        count += deltas.len();
    }
    let (rf, cf) = decoder.finish_on_length(&tok).unwrap();
    reason.push_str(&rf);
    let (rest, deltas) = route_answer(
        Some(&mut opener),
        None,
        &mut parser,
        TokenText {
            content: &cf,
            ..Default::default()
        },
    );
    answer.push_str(&rest);
    count += deltas.len();
    let (rest, deltas) = parser.finish();
    answer.push_str(&rest);
    count += deltas.len();
    assert_eq!(reason, thought);
    assert_eq!(answer, literal);
    assert_eq!(count, 2);
    let calls = parser.completed_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        (calls[0].name.as_str(), calls[0].arguments_json.as_str()),
        ("get_time", r#"{"tz":"UTC"}"#)
    );
}
