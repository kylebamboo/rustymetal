use crate::agentic::build_agentic_tokenizer;
use rustymetal::grammar::compose::{GNode, cached_compile_composed};
use rustymetal::grammar::pda::MAX_STACK_DEPTH;
use rustymetal::grammar::{
    DraftMaskPlan, Grammar, GrammarActivation, GrammarSession, MAX_FORCED_FAST_FORWARD,
    VocabByteTrie, cached_compile_json_schema, compile_gbnf, compile_json_schema,
};
use rustymetal::{Array, Device, Error, json};

fn accepts(grammar: &Grammar, bytes: &[u8]) -> bool {
    grammar
        .start_state()
        .unwrap()
        .step_bytes(bytes)
        .unwrap()
        .is_some_and(|state| state.is_accepting())
}

fn assert_refused(result: rustymetal::Result<Grammar>, diagnostic: &str) {
    let error = result.expect_err("grammar unexpectedly compiled");
    assert!(
        error.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {error}"
    );
}

#[test]
fn gbnf_rejects_invalid_source_but_accepts_an_explicit_empty_literal() {
    for (source, diagnostic) in [
        ("# only a comment\n", "grammar is empty"),
        ("root = \"x\"", "expected '::='"),
        ("root ::= \"x", "unterminated string literal"),
        (r#"root ::= "\uD800""#, "invalid \\u escape"),
        ("root ::= [z-a]", "inverted character range"),
        ("root ::= [a-", "unterminated char range"),
        (r#"root ::= "a"{7,6}"#, "invalid repetition"),
        (r#"root ::= "a"{18446744073709551616}"#, "integer overflow"),
        ("root ::= root", "no reachable initial byte or accept state"),
        (
            "root ::= next\nnext ::= root",
            "no reachable initial byte or accept state",
        ),
    ] {
        assert_refused(compile_gbnf(source), diagnostic);
    }
    let empty = compile_gbnf(r#"root ::= """#).unwrap();
    assert!(accepts(&empty, b""));
    assert!(!accepts(&empty, b"x"));
}

#[test]
fn schemas_refuse_contradictions_and_unsupported_limits() {
    for (schema, diagnostic) in [
        (
            r#"{"type":"integer","minimum":3,"maximum":2}"#,
            "unsatisfiable integer bounds",
        ),
        (
            r#"{"type":"array","minItems":3,"maxItems":2}"#,
            "minItems <= maxItems",
        ),
        (
            r#"{"type":"string","minLength":3,"maxLength":2}"#,
            "maxLength (2) < minLength (3)",
        ),
        (
            r#"{"type":"object","maxProperties":18446744073709551615}"#,
            "maxProperties",
        ),
        (r##"{"$ref":"#/$defs/missing"}"##, "unresolved $ref"),
        (
            r##"{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/a"}}}"##,
            "cyclic $ref",
        ),
    ] {
        assert_refused(
            compile_json_schema(&json::parse(schema).unwrap()),
            diagnostic,
        );
    }
    let source = format!(
        "{}{{\"const\":0}}{}",
        "{\"anyOf\":[".repeat(33),
        "]}".repeat(33)
    );
    assert_refused(
        cached_compile_json_schema(&json::parse(&source).unwrap()),
        "nesting depth exceeds limit (32)",
    );

    let singleton =
        json::parse(r#"{"type":"array","minItems":1,"maxItems":1,"items":{"const":0}}"#).unwrap();
    let grammar = cached_compile_json_schema(&singleton).unwrap();
    assert!(accepts(&grammar, b"[0]"));
    for candidate in [b"[]".as_slice(), b"[1]", b"[0,0]"] {
        assert!(!accepts(&grammar, candidate));
    }
}

#[test]
fn composed_cache_keeps_schema_boundaries_and_literal_order() {
    let schema = json::parse(r#"{"type":"integer","minimum":-1,"maximum":1}"#).unwrap();
    let build = |open, close| {
        GNode::seq(vec![
            GNode::lit(open),
            GNode::Schema(schema.clone()),
            GNode::lit(close),
        ])
    };
    let node = build("<x>", "</x>");
    let grammar = cached_compile_composed(&node).unwrap();
    assert!(grammar.ptr_eq(&cached_compile_composed(&node).unwrap()));
    let reversed = cached_compile_composed(&build("</x>", "<x>")).unwrap();
    assert!(!grammar.ptr_eq(&reversed));
    for candidate in [b"<x>-1</x>".as_slice(), b"<x>0</x>", b"<x>1</x>"] {
        assert!(accepts(&grammar, candidate));
        assert!(!accepts(&reversed, candidate));
    }
    for candidate in [b"<x>-2</x>".as_slice(), b"<x>2</x>", b"<x>1", b"<x>1</x>0"] {
        assert!(!accepts(&grammar, candidate));
    }
}

#[test]
fn pda_stack_limit_preserves_a_fork_at_the_last_reachable_depth() {
    let grammar = compile_gbnf("root ::= \"[\" root \"]\" | \"x\" | \"y\"").unwrap();
    let start = grammar.start_state().unwrap();
    let max = start.step_bytes(&[b'['; MAX_STACK_DEPTH]).unwrap().unwrap();
    assert!(max.step_bytes(b"[").unwrap().is_none());
    for byte in ['x', 'y'] {
        let ending = format!("{byte}{}", "]".repeat(MAX_STACK_DEPTH));
        assert!(
            max.step_bytes(ending.as_bytes())
                .unwrap()
                .unwrap()
                .is_accepting()
        );
    }
    assert!(
        max.step_bytes(b"x]")
            .unwrap()
            .is_some_and(|s| !s.is_accepting())
    );
    assert!(start.step_bytes(b"x").unwrap().unwrap().is_accepting());
}

#[test]
fn draft_mask_rejects_surrogate_continuations_at_token_boundaries() {
    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let tok = build_agentic_tokenizer();
    let stop = 257;
    let vocab = tok.vocab_size();
    let trie = VocabByteTrie::build(&tok, &[stop, stop], vocab).unwrap();
    let grammar = compile_gbnf("root ::= .").unwrap();
    let mut session =
        GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, vocab).unwrap();
    let mut probe = session.draft_probe();
    probe.accept_token(&trie, 0xed).unwrap();
    assert!(matches!(
        probe.prepare_draft_mask(vocab, &trie).unwrap(),
        DraftMaskPlan::Multiple
    ));
    let logits = Array::from_slice(&vec![0.25f32; vocab], &[1, vocab], Device::Cpu).unwrap();
    let row = probe.masked_row_evaluated(&logits).unwrap();
    for (id, &value) in row.iter().enumerate() {
        let expected = if (0x80..=0x9f).contains(&id) {
            0.25f32
        } else {
            f32::NEG_INFINITY
        };
        assert_eq!(value.to_bits(), expected.to_bits(), "id {id}");
    }
    assert!(probe.accept_token(&trie, 0xa0).is_err());
    probe.accept_token(&trie, 0x9f).unwrap();
    probe.accept_token(&trie, 0xbf).unwrap();
    assert!(
        matches!(probe.prepare_draft_mask(vocab, &trie).unwrap(), DraftMaskPlan::Forced(id) if id == stop)
    );
    assert!(!session.is_accepting());
}

#[test]
fn draft_bounds_and_dead_end_checks_leave_the_session_reusable() {
    let tok = build_agentic_tokenizer();
    let tok_x = u32::from(b'x');
    let empty = VocabByteTrie::build(&tok, &[], 0).unwrap();
    let missing_x = VocabByteTrie::build(&tok, &[], tok_x as usize).unwrap();
    let trie = VocabByteTrie::build(&tok, &[257], tok.vocab_size()).unwrap();
    let grammar = compile_gbnf(r#"root ::= "x"{64}"#).unwrap();
    let mut session = GrammarSession::new(
        &grammar,
        GrammarActivation::OnAnswerStart,
        true,
        tok.vocab_size(),
    )
    .unwrap();
    for (vocab, unavailable) in [(0, &empty), (tok_x as usize, &missing_x)] {
        let err = session
            .draft_probe()
            .prepare_draft_mask(vocab, unavailable)
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::InvalidArgument(m) if m.contains("0 allowed vocabulary tokens"))
        );
    }
    let mut probe = session.draft_probe();
    assert_eq!(probe.peek_forced_run(&trie, 0).unwrap(), Vec::<u32>::new());
    assert_eq!(
        probe.peek_forced_run(&trie, usize::MAX).unwrap(),
        vec![tok_x; MAX_FORCED_FAST_FORWARD]
    );
    for _ in 0..63 {
        probe.accept_token(&trie, tok_x).unwrap();
    }
    assert_eq!(probe.peek_forced_run(&trie, 2).unwrap(), vec![tok_x]);
    probe.accept_token(&trie, tok_x).unwrap();
    assert!(probe.peek_forced_run(&trie, 2).unwrap().is_empty());
    assert_eq!(session.peek_forced_run(&trie, 2).unwrap(), vec![tok_x; 2]);
    assert!(!session.is_accepting());
}

#[test]
fn lazy_grammar_restart_discards_old_prefix_and_dormant_probe_state() {
    let tok = build_agentic_tokenizer();
    let vocab = tok.vocab_size();
    let trie = VocabByteTrie::build(&tok, &[257], vocab).unwrap();
    let grammar = compile_gbnf(r#"root ::= "ab""#).unwrap().with_restart(true);
    let mut session = GrammarSession::new(
        &grammar,
        GrammarActivation::AfterTriggerToken("<call>".into()),
        false,
        vocab,
    )
    .unwrap();
    session.use_external_trigger();
    for _ in 0..2 {
        assert!(!session.restart_after_message());
        assert!(!session.arm_lazy_from(b"b"));
        assert!(matches!(
            session
                .draft_probe()
                .prepare_draft_mask(vocab, &trie)
                .unwrap(),
            DraftMaskPlan::Dormant
        ));
        assert!(session.arm_lazy_from(b"a"));
        assert!(!session.arm_lazy_from(b"b"));
        assert_eq!(
            session.peek_forced_run(&trie, 3).unwrap(),
            vec![u32::from(b'b')]
        );
        session.accept_token(&trie, u32::from(b'b')).unwrap();
        assert!(session.is_accepting());
        assert!(session.restart_after_message());
        assert!(!session.is_accepting());
    }
}

#[test]
fn dfa_configuration_cap_preserves_independent_transitions_after_refusal() {
    let alternatives = |count| {
        (0..count)
            .map(|n| format!("\"{n:03}\""))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let source = format!(
        "root ::= \"a\" at-limit | \"b\" over-limit | \"c\"\nat-limit ::= {}\nover-limit ::= {}",
        alternatives(512),
        alternatives(513),
    );
    let grammar = compile_gbnf(&source).unwrap();
    let start = grammar.start_state().unwrap();
    for _ in 0..2 {
        let err = start
            .step_bytes(b"b")
            .expect_err("DFA admitted 513 configurations");
        assert!(matches!(err, Error::Unsupported(m) if m.contains("512 concurrent PDA states")));
        assert!(start.step_bytes(b"c").unwrap().unwrap().is_accepting());
        assert!(start.step_bytes(b"a511").unwrap().unwrap().is_accepting());
        assert!(start.step_bytes(b"a512").unwrap().is_none());
    }
}
