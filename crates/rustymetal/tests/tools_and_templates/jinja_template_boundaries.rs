//! Parser and evaluator boundaries through the chat-template entry points.

use super::synthetic_tok;
use rustymetal::json::{self, Json};
use rustymetal::tokenizer::jinja::presets::{
    PRESET_CHATML, PRESET_LLAMA3, PRESET_LLAMA4, PRESET_PHI4, PRESET_QWEN3, PRESET_QWEN4,
    detect_fallback_preset, is_jinja_source, resolve_preset,
};
use rustymetal::tokenizer::jinja::{ChatTemplate, Value, render_template};
use rustymetal::{Error, Result};
use std::collections::HashMap;

fn render(source: &str) -> Result<String> {
    render_template(source, HashMap::new())
}

fn assert_parse_error(source: &str, needle: &str) {
    let error = ChatTemplate::parse(source).expect_err("malformed template parsed");
    assert!(
        matches!(&error, Error::Format(message) if message.contains(needle)),
        "{error}"
    );
}

fn assert_render_error(source: &str, needle: &str) {
    let template = ChatTemplate::parse(source).expect("runtime case must parse");
    let error = template
        .render(HashMap::new())
        .expect_err("invalid evaluation succeeded");
    assert!(
        matches!(&error, Error::InvalidArgument(message) if message.contains(needle)),
        "{error}"
    );
}

#[test]
fn malformed_tags_expressions_and_escapes_report_the_expected_parser_stage() {
    for (source, diagnostic) in [
        ("前{{ 1", "unclosed template tag"),
        ("{% if true", "unclosed template tag"),
        ("{# no end", "unclosed comment"),
        ("{% raw %} {{ literal }}", "unclosed '{% raw %}' block"),
        ("{{ 'unclosed }}", "unterminated string literal"),
        ("{{ 'abc\\", "unterminated escape sequence"),
        (r"{{ '\x1", "truncated \\xHH escape"),
        (r"{{ '\u12", "truncated \\uHHHH escape"),
        (r"{{ '\xZZ' }}", "invalid \\xZZ escape"),
        (r"{{ '\uD800' }}", "invalid \\uD800 escape"),
        ("{{ 1e+ }}", "invalid float exponent"),
        ("{{ 9223372036854775808 }}", "invalid integer literal"),
        ("{{ }}", "empty '{{ }}' expression"),
        ("{{ [1, 2) }}", "expected"),
        ("{% macro name(x) %}{{ x }}", "endmacro"),
        ("{% for x in [1] %}{{ x }}{% endif %}", "endif"),
    ] {
        assert_parse_error(source, diagnostic);
    }
}

#[test]
fn nested_blocks_and_expressions_obey_parser_depth_limits() -> Result<()> {
    let nested = |open: &str, close: &str, body: &str, count| {
        format!("{}{body}{}", open.repeat(count), close.repeat(count))
    };
    let block = |count| nested("{% if true %}", "{% endif %}", "ok", count);
    assert_eq!(render(&block(64))?, "ok");
    assert_parse_error(&block(65), "template block nesting exceeds maximum depth (64)");
    for (left, right) in [("(", ")"), ("[", "]")] {
        let inside = nested(left, right, "7", 24);
        let wrapped = format!("{{{{ ({inside} is defined) }}}}");
        assert_eq!(render(&wrapped)?, "True");
        let outside = nested(left, right, "7", 65);
        assert_parse_error(
            &format!("{{{{ {outside} }}}}"),
            "expression nesting exceeds maximum depth (64)",
        );
    }
    let left_associated = std::iter::repeat_n("1", 270).collect::<Vec<_>>().join(" + ");
    assert_render_error(
        &format!("{{{{ {left_associated} }}}}"),
        "expression evaluation exceeded maximum nesting depth",
    );
    Ok(())
}

#[test]
fn macro_depth_error_leaves_compiled_template_reusable() -> Result<()> {
    let template = ChatTemplate::parse(
        "{% macro walk(n) %}{% if n > 0 %}{{ walk(n - 1) }}{% else %}done{% endif %}{% endmacro %}{{ walk(depth) }}",
    )?;
    let at_depth = |depth| template.render(HashMap::from([("depth".into(), Value::Int(depth))]));
    assert_eq!(at_depth(24)?, "done");
    assert!(matches!(
        at_depth(70),
        Err(Error::InvalidArgument(msg)) if msg.contains("macro 'walk' exceeded maximum recursion depth (64)")
    ));
    assert_eq!(at_depth(0)?, "done");
    Ok(())
}

#[test]
fn ranges_and_loop_metadata_handle_endpoints_and_reject_excess_length() -> Result<()> {
    assert_eq!(render("{{ range(262144) | length }}")?, "262144");
    assert_render_error(
        "{{ range(262145) | length }}",
        "range() exceeds maximum template length limit",
    );
    assert_render_error(
        "{% for i in range(262145) %}{{ i }}{% endfor %}",
        "range() exceeds maximum template length limit",
    );
    assert_render_error("{{ range(1, 3, 0) }}", "range() arg 3 must not be zero");
    assert_render_error("{{ range('3') }}", "integer end expected");
    assert_eq!(
        render(
            "{% for i in range(9223372036854775805, 9223372036854775807, 4) %}{{ loop.index0 }}:{{ i }}:{{ loop.last }}{% endfor %}"
        )?,
        "0:9223372036854775805:True"
    );
    assert_eq!(
        render(
            "{% for i in range(-9223372036854775806, -9223372036854775807 - 1, -4) %}{{ i }}{% endfor %}"
        )?,
        "-9223372036854775806"
    );
    assert_eq!(
        render(
            "{% for i in range(4) if i is odd %}{{ loop.index }}:{{ loop.length }}:{{ i }};{% else %}empty{% endfor %}"
        )?,
        "1:2:1;2:2:3;"
    );
    assert_eq!(
        render("{% for i in range(0) %}{{ i }}{% else %}empty{% endfor %}")?,
        "empty"
    );
    Ok(())
}

#[test]
fn arithmetic_saturates_on_integer_limits_and_refuses_zero_divisors() -> Result<()> {
    let source = concat!(
        "{% set hi = 9223372036854775807 %}{% set lo = -hi - 1 %}",
        "{{ hi + 1 }}|{{ lo - 1 }}|{{ hi * 2 }}|{{ lo // -1 }}|{{ lo % -1 }}|",
        "{{ -7 // 3 }}|{{ -7 % 3 }}|{{ 7 % -3 }}|{{ lo is divisibleby(-1) }}"
    );
    assert_eq!(
        render(source)?,
        "9223372036854775807|-9223372036854775808|9223372036854775807|9223372036854775807|0|-3|2|-2|True"
    );
    for (source, diagnostic) in [
        ("{{ 1 / -0.0 }}", "division by zero"),
        ("{{ 1 // 0 }}", "integer division by zero"),
        ("{{ 1.0 // 0.0 }}", "floor division by zero"),
        ("{{ 3 % 0 }}", "modulo by zero"),
        ("{{ 3.0 % -0.0 }}", "modulo by zero"),
        ("{{ 3 is divisibleby(0) }}", "division by zero in 'divisibleby'"),
    ] {
        assert_render_error(source, diagnostic);
    }
    Ok(())
}

#[test]
fn jinja_float_remainder_has_the_sign_of_the_divisor() -> Result<()> {
    assert_eq!(
        render("{{ 7.5 % -3.0 }}|{{ -7.5 % -3.0 }}|{{ -7.5 % 3.0 }}")?,
        "-1.5|-1.5|1.5"
    );
    assert_eq!(render("{{ 7.5 % 3.0 }}")?, "1.5");
    assert_eq!(render("{{ -6.0 % 3.0 }}|{{ 6.0 % -3.0 }}")?, "0.0|-0.0");
    Ok(())
}

#[test]
fn jinja_float_remainder_rejects_both_signed_zero_divisors() {
    for source in ["{{ 3.0 % 0.0 }}", "{{ 3.0 % -0.0 }}"] {
        let error = render(source).expect_err("float modulo by zero succeeded");
        assert!(
            matches!(&error, Error::InvalidArgument(message) if message == "chat_template: modulo by zero"),
            "{error}"
        );
    }
}

#[test]
fn unicode_slices_count_scalars_and_extreme_steps_terminate() -> Result<()> {
    let source = concat!(
        "{% set s = 'Aé🙂界' %}{% set hi = 9223372036854775807 %}{% set lo = -hi - 1 %}",
        "{{ s | length }}|{{ s[1] }}|{{ s[-2] }}|{{ s[lo] | default('missing') }}|",
        "{{ s[lo:hi:hi] }}|{{ s[hi:lo:lo] }}|{{ s[::-1] }}|{{ s[1:-1] }}|",
        "{{ [1,2,3][lo:hi:hi] | tojson }}|{{ [1,2,3][hi:lo:lo] | tojson }}"
    );
    assert_eq!(render(source)?, "4|é|🙂|missing|A|界|界🙂éA|é🙂|[1]|[3]");
    assert_eq!(render(r#"{{ '\xE9\u754c🙂' }}"#)?, "é界🙂");
    assert_eq!(render(r#"{{ 'a\q' }}"#)?, r"a\q");
    assert_render_error("{{ 'é'[::0] }}", "slice step cannot be zero");
    Ok(())
}

#[test]
fn repetition_filters_methods_and_namespaces_enforce_type_and_size_rules() -> Result<()> {
    assert_eq!(
        render("{{ '界' * -1 }}|{{ ([] * 9223372036854775807) | tojson }}")?,
        "|[]"
    );
    for (source, diagnostic) in [
        (
            "{{ '界🙂' * 9223372036854775807 }}",
            "string multiplication exceeds 32 MiB limit",
        ),
        (
            "{{ [1, 2, 3] * 9223372036854775807 }}",
            "list multiplication exceeds maximum length limit",
        ),
        ("{{ 'x' | no_such_filter }}", "unknown Jinja filter"),
        ("{{ 1 is no_such_test }}", "unknown Jinja test"),
        ("{{ 'x'.no_such_method() }}", "object has no method"),
        ("{{ namespace([1]) }}", "positional argument must be a dict"),
        ("{% set m = {'x': 1} %}{% set m.x = 2 %}", "non-namespace"),
        ("{{ [1] | tojson(indent=1025) }}", "indent exceeds 1024 limit"),
    ] {
        assert_render_error(source, diagnostic);
    }
    assert_eq!(
        render(
            "{% set ns = namespace(x=1) %}{% set other = ns %}{% set other.x = 2 %}{{ [ns, other] | tojson }}"
        )?,
        r#"[{"x": 2}, {"x": 2}]"#
    );
    Ok(())
}

#[test]
fn deep_message_and_tool_payloads_fail_serialization_without_poisoning_the_template() -> Result<()> {
    let wrap = |depth| format!("{}null{}", "[".repeat(depth), "]".repeat(depth));
    let context = |depth| {
        let payload = wrap(depth);
        json::parse(&format!(
            r#"{{"messages":[{{"role":"user","content":{payload}}}],"tools":[{{"function":{{"parameters":{payload}}}}}]}}"#,
        )).unwrap()
    };
    for source in [
        "{{ messages[0].content | tojson }}",
        "{{ tools[0].function.parameters | tojson }}",
    ] {
        let template = ChatTemplate::parse(source)?;
        assert_eq!(template.render_json(&context(64))?, wrap(64));
        assert!(matches!(
            template.render_json(&context(65)),
            Err(Error::InvalidArgument(msg)) if msg.contains("maximum nesting depth")
        ));
        assert_eq!(template.render_json(&context(1))?, "[null]");
    }
    Ok(())
}

#[test]
fn preset_boundaries_cover_empty_conversations_roles_and_partial_special_vocabularies() -> Result<()> {
    assert_eq!(resolve_preset(" QwEn3.5\t"), Some(PRESET_QWEN3));
    assert_eq!(resolve_preset(" LLAMA-v3 "), Some(PRESET_LLAMA3));
    assert_eq!(resolve_preset("llama-5"), None);
    assert!(!is_jinja_source("literal { brace"));
    assert!(is_jinja_source("{# comment only #}"));

    for (specials, qwen4, expected) in [
        (&["<|im_start|>", "<think>"][..], false, Some(PRESET_CHATML)),
        (
            &["<|im_start|>", "<think>", "</think>"][..],
            false,
            Some(PRESET_QWEN3),
        ),
        (
            &["<|im_start|>", "<think>", "</think>"][..],
            true,
            Some(PRESET_QWEN4),
        ),
        (&["<|im_start|>", "<|im_sep|>"][..], true, Some(PRESET_PHI4)),
        (&["<|header_start|>"][..], false, None),
        (
            &["<|header_start|>", "<|eot|>", "<|start_header_id|>"][..],
            false,
            Some(PRESET_LLAMA4),
        ),
        (&["<|start_header_id|>"][..], false, Some(PRESET_LLAMA3)),
    ] {
        assert_eq!(
            detect_fallback_preset(&synthetic_tok(specials), qwen4),
            expected,
            "{specials:?}"
        );
    }

    let empty = json::parse(r#"{"messages":[],"add_generation_prompt":true,"enable_thinking":false}"#)?;
    assert_eq!(
        ChatTemplate::parse(PRESET_CHATML)?.render_json(&empty)?,
        "<|im_start|>assistant"
    );
    assert_eq!(
        ChatTemplate::parse(PRESET_QWEN4)?.render_json(&empty)?,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|><|im_start|>assistant\n<think></think>"
    );
    let turns: Json = json::parse(
        r#"{"messages":[{"role":"system","content":"Rules"},{"role":"developer","content":"More"},{"role":"assistant","content":"  東京  ","reasoning_content":"","reasoning":"  fallback  "}]}"#,
    )?;
    assert_eq!(
        ChatTemplate::parse(PRESET_QWEN4)?.render_json(&turns)?,
        "<|im_start|>systemRules<|im_end|><|im_start|>systemMore<|im_end|><|im_start|>assistant<think>fallback</think>東京<|im_end|>"
    );
    Ok(())
}
