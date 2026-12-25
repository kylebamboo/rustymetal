//! Public structured-output compiler, PDA and shared grammar cache boundaries.

use rustymetal::Error;
use rustymetal::grammar::pda::MAX_STACK_DEPTH;
use rustymetal::grammar::{
    Grammar, cached_compile_gbnf, cached_compile_json_object_grammar, cached_compile_json_schema,
    cached_wrap_schema_in_tags, compile_gbnf, compile_json_schema,
};
use rustymetal::json::{self, Json};
use std::process::Command;

fn accepted(grammar: &Grammar, text: &[u8]) -> bool {
    grammar
        .start_state()
        .unwrap()
        .step_bytes(text)
        .unwrap()
        .is_some_and(|state| state.is_accepting())
}

fn invalid_grammar(result: rustymetal::Result<Grammar>, diagnostic: &str) {
    let err = result.expect_err("grammar unexpectedly compiled");
    assert!(
        matches!(&err, Error::InvalidArgument(message) if message.contains(diagnostic)),
        "expected invalid argument with {diagnostic:?}, got {err}"
    );
}

fn unsupported_schema(src: &str, diagnostic: &str) {
    let schema = json::parse(src).unwrap();
    let err = compile_json_schema(&schema).expect_err("schema unexpectedly compiled");
    assert!(
        matches!(&err, Error::Unsupported(message) if message.contains(diagnostic)),
        "expected unsupported schema with {diagnostic:?}, got {err}"
    );
}

fn assert_schema_bound_refused(src: &str, keyword: &str, context: &str) {
    let schema = json::parse(src).unwrap();
    let err = compile_json_schema(&schema).expect_err("schema unexpectedly compiled");
    let expected = format!(
        "JSON Schema keyword {keyword:?} is not supported on {context} (fail-closed contract)"
    );
    assert!(
        matches!(&err, Error::Unsupported(message) if message == &expected),
        "expected Unsupported({expected:?}) for {src}, got {err:?}"
    );
}

#[test]
fn gbnf_refuses_invalid_rules_class_syntax_and_repetition_bounds() {
    for (src, diagnostic) in [
        ("root ::= missing", "undefined rule reference"),
        ("child ::= \"a\"", "missing required \"root\""),
        (
            "root ::= a\na ::= root",
            "no reachable initial byte or accept state",
        ),
        ("root ::= [z-a]", "inverted character range"),
        ("root ::= [^é]", "negated non-ASCII character class"),
        ("root ::= [abc", "unterminated character class"),
        ("root ::= (\"a\"", "missing closing ')'"),
        ("root ::= \"a\"{3,2}", "invalid repetition"),
        ("root ::= \"a\"{65}", "bounded repetition exceeds max 64"),
        ("root ::= \"a\"{0,65}", "bounded repetition exceeds max 64"),
        ("root ::= \"a\"{184467440737095516160}", "integer overflow"),
    ] {
        invalid_grammar(compile_gbnf(src), diagnostic);
    }
    let nested = |depth| format!("root ::= {}\"a\"{}", "(".repeat(depth), ")".repeat(depth));
    let grammar = compile_gbnf(&nested(64)).unwrap();
    assert!(accepted(&grammar, b"a"));
    invalid_grammar(
        compile_gbnf(&nested(65)),
        "group nesting exceeds max depth 64",
    );

    let repetition = compile_gbnf(r#"root ::= "x"{64}"#).unwrap();
    assert!(accepted(&repetition, &[b'x'; 64]));
    assert!(!accepted(&repetition, &[b'x'; 63]));
    assert!(!accepted(&repetition, &[b'x'; 65]));
    invalid_grammar(
        compile_gbnf(r#"root ::= (("a"{64}){64}){17}"#),
        "compiled PDA exceeds 65536 instructions",
    );
}

#[test]
fn gbnf_byte_transitions_allow_split_scalars_and_reject_invalid_utf8() {
    let grammar = compile_gbnf(r#"root ::= . [é🚀]"#).unwrap();
    let start = grammar.start_state().unwrap();
    let prefix = start.step_bytes(&[0xf0, 0x9f]).unwrap().unwrap();
    assert!(!prefix.is_accepting());
    assert!(prefix.step_bytes(&[0x92, 0xa9]).unwrap().is_some());
    assert!(prefix.step_bytes(b"x").unwrap().is_none());
    assert!(
        prefix
            .step_bytes(&[0x92, 0xa9, 0xf0, 0x9f, 0x9a, 0x80])
            .unwrap()
            .unwrap()
            .is_accepting()
    );

    for bad in [
        &[0x80][..],               // stray continuation
        &[0xc0, 0x80],             // overlong scalar
        &[0xed, 0xa0, 0x80],       // surrogate
        &[0xf4, 0x90, 0x80, 0x80], // above Unicode maximum
    ] {
        assert!(
            start.step_bytes(bad).unwrap().is_none(),
            "invalid byte sequence {bad:x?}"
        );
    }
    assert!(accepted(&grammar, "aé".as_bytes()));
    assert!(!accepted(&grammar, "ae".as_bytes()));
}

fn nested_any_of(depth: usize) -> Json {
    let src = format!(
        "{}{{\"const\":true}}{}",
        "{\"anyOf\":[".repeat(depth),
        "]}".repeat(depth)
    );
    json::parse(&src).unwrap()
}

#[test]
fn schema_compiler_refuses_bad_shapes_references_and_excess_depth() {
    for (src, diagnostic) in [
        ("[]", "schema node must be an object or boolean"),
        ("false", "unsatisfiable"),
        (r#"{"$ref":42}"#, "\"$ref\" must be a string"),
        (r##"{"$ref":"#/$defs/missing"}"##, "unresolved $ref"),
    ] {
        invalid_grammar(compile_json_schema(&json::parse(src).unwrap()), diagnostic);
    }
    let utf8 = json::parse_bytes(b"{\"type\":\"\xc3\x28\"}").unwrap_err();
    assert_eq!(utf8.offset, 9);
    assert_eq!(utf8.message, "invalid UTF-8");
    let malformed = json::parse(r#"{"type":"string",}"#).unwrap_err();
    assert_eq!(malformed.offset, 17);
    unsupported_schema(
        r#"{"$ref":"elsewhere.json#/item"}"#,
        "external or non-root $ref",
    );
    unsupported_schema(
        r##"{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}}"##,
        "cyclic $ref",
    );
    let acyclic = compile_json_schema(
        &json::parse(r##"{"$ref":"#/$defs/a~1b~0c","$defs":{"a/b~c":{"const":"local"}}}"##)
            .unwrap(),
    )
    .unwrap();
    assert!(accepted(&acyclic, br#""local""#));
    assert!(!accepted(&acyclic, br#""elsewhere""#));

    let at_limit = compile_json_schema(&nested_any_of(32)).unwrap();
    assert!(accepted(&at_limit, b"true"));
    assert!(!accepted(&at_limit, b"false"));
    let too_deep = nested_any_of(33);
    let err = cached_compile_json_schema(&too_deep).expect_err("deep schema compiled");
    assert!(
        matches!(err, Error::Unsupported(message) if message.contains("nesting depth exceeds limit (32)"))
    );
}

#[test]
fn schema_ref_sibling_bounds_fail_closed() {
    for (src, keyword) in [
        (
            r##"{"$defs":{"n":{"type":"integer"}},"$ref":"#/$defs/n","minimum":5}"##,
            "minimum",
        ),
        (
            r##"{"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","minLength":2}"##,
            "minLength",
        ),
    ] {
        assert_schema_bound_refused(src, keyword, "\"$ref\"");
    }

    let schema = json::parse(
        r##"{"$defs":{"n":{"type":"integer"}},"$ref":"#/$defs/n","description":"ok","minimum":null}"##,
    )
    .unwrap();
    let grammar = compile_json_schema(&schema).unwrap();
    assert!(accepted(&grammar, b"42"));
    assert!(!accepted(&grammar, br#""42""#));
}

#[test]
fn schema_inferred_object_and_array_bounds_fail_closed() {
    for (src, keyword) in [
        (
            r#"{"properties":{"a":{"type":"integer"}},"minimum":5}"#,
            "minimum",
        ),
        (r#"{"additionalProperties":false,"minimum":5}"#, "minimum"),
        (r#"{"items":{"type":"integer"},"minimum":5}"#, "minimum"),
        (
            r#"{"prefixItems":[{"type":"string"}],"items":false,"minLength":2}"#,
            "minLength",
        ),
    ] {
        assert_schema_bound_refused(src, keyword, "untyped schema");
    }

    for (src, value) in [
        (
            r#"{"properties":{"a":{"type":"integer"}},"minimum":null}"#,
            br#"{"a":1}"#.as_slice(),
        ),
        (r#"{"items":{"type":"integer"},"minimum":null}"#, b"[1]"),
    ] {
        let grammar = compile_json_schema(&json::parse(src).unwrap()).unwrap();
        assert!(accepted(&grammar, value));
    }

    let schema = json::parse(
        r#"{"type":["string","object"],"minLength":2,"properties":{"a":{"type":"integer"}}}"#,
    )
    .unwrap();
    let grammar = compile_json_schema(&schema).unwrap();
    assert!(accepted(&grammar, br#"{"a":1}"#));
    assert!(accepted(&grammar, br#""ab""#));
    assert!(!accepted(&grammar, br#""a""#));

    let schema =
        json::parse(r#"{"type":["integer","array"],"minimum":5,"items":{"type":"integer"}}"#)
            .unwrap();
    let grammar = compile_json_schema(&schema).unwrap();
    assert!(accepted(&grammar, b"[1]"));
    assert!(accepted(&grammar, b"5"));
    assert!(!accepted(&grammar, b"4"));
}

#[test]
fn schema_bounds_on_nested_forward_and_cyclic_references() {
    for (src, keyword) in [
        (
            r##"{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/b","minLength":2},"b":{"type":"string"}}}"##,
            "minLength",
        ),
        (
            r##"{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a","minimum":5}}}"##,
            "minimum",
        ),
    ] {
        assert_schema_bound_refused(src, keyword, "\"$ref\"");
    }
    unsupported_schema(
        r##"{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a","minimum":null}}}"##,
        "cyclic $ref",
    );

    let schema = json::parse(
        r##"{
            "type":"object","required":["n","s"],"additionalProperties":false,
            "properties":{"n":{"$ref":"#/$defs/n"},"s":{"$ref":"#/$defs/s"}},
            "$defs":{
                "n":{"$ref":"#/$defs/number","minimum":null},
                "s":{"$ref":"#/$defs/string","minLength":null},
                "number":{"type":"integer","minimum":5},
                "string":{"type":"string","minLength":2}
            }
        }"##,
    )
    .unwrap();
    let grammar = compile_json_schema(&schema).unwrap();
    assert!(accepted(&grammar, br#"{"n":5,"s":"ab"}"#));
    assert!(!accepted(&grammar, br#"{"n":4,"s":"ab"}"#));
    assert!(!accepted(&grammar, br#"{"n":5,"s":"a"}"#));
}

#[test]
fn schema_bound_dispatch_keeps_explicit_union_branches_independent() {
    assert_schema_bound_refused(
        r#"{"additionalProperties":false,"minimum":null,"minLength":2}"#,
        "minLength",
        "untyped schema",
    );
    let schema = json::parse(
        r#"{
            "type":["object","string","integer","null"],
            "additionalProperties":false,"minLength":2,"maxLength":2,
            "minimum":5,"exclusiveMaximum":7
        }"#,
    )
    .unwrap();
    let grammar = compile_json_schema(&schema).unwrap();
    for value in ["{}", "\"ab\"", "5", "6", "null"] {
        assert!(accepted(&grammar, value.as_bytes()), "{value}");
    }
    for value in [r#"{"x":5}"#, "\"a\"", "\"abc\"", "4", "7", "true"] {
        assert!(!accepted(&grammar, value.as_bytes()), "{value}");
    }
}

#[test]
fn schema_numeric_and_collection_bounds_fail_closed() {
    for (src, diagnostic) in [
        (
            r#"{"type":"integer","exclusiveMinimum":9223372036854775807}"#,
            "overflows i64",
        ),
        (
            r#"{"type":"integer","exclusiveMaximum":-9223372036854775808}"#,
            "underflows i64",
        ),
        (
            r#"{"type":"number","minimum":0.5}"#,
            "non-integer fractional",
        ),
        (
            r#"{"type":"number","maximum":9.007199254740992e15}"#,
            "exceeds supported i64 bound range",
        ),
        (r#"{"type":"array","maxItems":33}"#, "maxItems"),
        (
            r#"{"type":"string","maxLength":65537}"#,
            "maximum supported bound (65536)",
        ),
        (r#"{"const":"x","minLength":1}"#, "not supported on"),
        (r#"{"type":"string","pattern":"a+"}"#, "keyword \"pattern\""),
    ] {
        unsupported_schema(src, diagnostic);
    }
    invalid_grammar(
        compile_json_schema(
            &json::parse(r#"{"type":"string","minLength":3,"maxLength":2}"#).unwrap(),
        ),
        "maxLength (2) < minLength (3)",
    );

    let integer = compile_json_schema(
        &json::parse(r#"{"type":"integer","exclusiveMinimum":-2,"exclusiveMaximum":2}"#).unwrap(),
    )
    .unwrap();
    for value in [b"-1".as_slice(), b"0", b"1"] {
        assert!(accepted(&integer, value));
    }
    for value in [b"-2".as_slice(), b"2", b"1.0"] {
        assert!(!accepted(&integer, value));
    }
    let array = compile_json_schema(
        &json::parse(r#"{"type":"array","items":{"const":0},"minItems":32,"maxItems":32}"#)
            .unwrap(),
    )
    .unwrap();
    let zeros = |len: usize| format!("[{}0]", "0,".repeat(len - 1));
    assert!(accepted(&array, zeros(32).as_bytes()));
    assert!(!accepted(&array, zeros(31).as_bytes()));
    assert!(!accepted(&array, zeros(33).as_bytes()));
    let string =
        compile_json_schema(&json::parse(r#"{"type":"string","maxLength":65536}"#).unwrap())
            .unwrap();
    assert!(accepted(&string, br#""""#));
    assert!(!accepted(&string, br#""unclosed"#));
}

fn branching_grammar(branches: usize) -> Grammar {
    let alternatives = (0..branches)
        .map(|i| format!("\"a{i:03}\""))
        .collect::<Vec<_>>()
        .join(" | ");
    compile_gbnf(&format!(
        "root ::= \"x\" branch | \"y\"\nbranch ::= {alternatives}"
    ))
    .unwrap()
}

#[test]
fn pda_budget_refusals_preserve_valid_transitions_and_stacks() {
    let exact = branching_grammar(512);
    assert!(accepted(&exact, b"xa000"));
    assert!(accepted(&exact, b"xa511"));
    assert!(!accepted(&exact, b"xa512"));

    let over = branching_grammar(513);
    let initial = over.start_state().unwrap();
    for _ in 0..2 {
        let err = initial
            .step_bytes(b"x")
            .expect_err("DFA expansion exceeded its branch capacity");
        assert!(
            matches!(err, Error::Unsupported(message) if message.contains("512 concurrent PDA states"))
        );
        assert!(initial.step_bytes(b"y").unwrap().unwrap().is_accepting());
        assert!(!initial.is_accepting());
    }

    let nested = compile_gbnf(r#"root ::= "[" root "]" | "x""#).unwrap();
    let start = nested.start_state().unwrap();
    let deepest = start.step_bytes(&[b'['; MAX_STACK_DEPTH]).unwrap().unwrap();
    assert!(deepest.step_bytes(b"[").unwrap().is_none());
    assert!(!deepest.is_accepting());
    let closing = format!("x{}", "]".repeat(MAX_STACK_DEPTH));
    assert!(
        deepest
            .step_bytes(closing.as_bytes())
            .unwrap()
            .unwrap()
            .is_accepting()
    );
    assert!(accepted(&nested, b"x"));
}

#[test]
fn grammar_cache_eviction_keeps_live_automata_and_refreshes_hits() {
    // The cache is process-global. Exercise its default 64-entry LRU in a clean test process.
    const CHILD: &str = "RUSTYMETAL_TEST_GRAMMAR_CACHE_BOUNDARIES";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "grammar_input_boundaries::grammar_cache_eviction_keeps_live_automata_and_refreshes_hits"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated grammar cache test failed ({})\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    } else {
        assert_grammar_cache_eviction();
    }
}

fn assert_grammar_cache_eviction() {
    let cold_src = r#"root ::= "cold""#;
    let hot_src = r#"root ::= "hot""#;
    let cold = cached_compile_gbnf(cold_src).unwrap();
    let hot = cached_compile_gbnf(hot_src).unwrap();
    let cold_prefix = cold
        .start_state()
        .unwrap()
        .step_bytes(b"co")
        .unwrap()
        .unwrap();
    for i in 0..62 {
        let filler = cached_compile_gbnf(&format!(r#"root ::= "entry-{i}""#)).unwrap();
        assert!(accepted(&filler, format!("entry-{i}").as_bytes()));
    }
    invalid_grammar(
        cached_compile_gbnf("root ::= unresolved"),
        "undefined rule reference",
    );
    assert!(cold.ptr_eq(&cached_compile_gbnf(cold_src).unwrap())); // Failed compile did not evict.
    // Make cold the oldest entry again. Refresh hot after the fillers to pin hit promotion.
    for i in 0..62 {
        cached_compile_gbnf(&format!(r#"root ::= "entry-{i}""#)).unwrap();
    }
    assert!(hot.ptr_eq(&cached_compile_gbnf(hot_src).unwrap()));
    cached_compile_gbnf(r#"root ::= "overflow-entry""#).unwrap();
    assert!(hot.ptr_eq(&cached_compile_gbnf(hot_src).unwrap()));
    let recompiled = cached_compile_gbnf(cold_src).unwrap();
    assert!(!cold.ptr_eq(&recompiled));
    assert!(
        cold_prefix
            .step_bytes(b"ld")
            .unwrap()
            .unwrap()
            .is_accepting()
    );
    assert!(accepted(&recompiled, b"cold"));
    assert!(!accepted(&recompiled, b"hot"));

    let schema = json::parse(r#"{"const":"value"}"#).unwrap();
    let plain = cached_compile_json_schema(&schema).unwrap();
    let object = cached_compile_json_object_grammar().unwrap();
    let required = cached_wrap_schema_in_tags(&schema, "<a>", "</a>", false).unwrap();
    let optional = cached_wrap_schema_in_tags(&schema, "<a>", "</a>", true).unwrap();
    let other = cached_wrap_schema_in_tags(&schema, "<b>", "</b>", false).unwrap();
    assert!(plain.ptr_eq(&cached_compile_json_schema(&schema).unwrap()));
    assert!(required.ptr_eq(&cached_wrap_schema_in_tags(&schema, "<a>", "</a>", false).unwrap()));
    assert!(!required.ptr_eq(&optional));
    assert!(!required.ptr_eq(&other));
    assert!(accepted(&plain, br#""value""#));
    assert!(accepted(&object, b"{}"));
    assert!(!accepted(&plain, b"{}"));
    assert!(!accepted(&object, br#""value""#));
    assert!(accepted(&required, br#"<a>"value"</a>"#));
    assert!(!accepted(&required, br#""value"</a>"#));
    assert!(accepted(&optional, br#""value"</a>"#));
    assert!(accepted(&other, br#"<b>"value"</b>"#));
    assert!(!accepted(&other, br#"<a>"value"</a>"#));
}
