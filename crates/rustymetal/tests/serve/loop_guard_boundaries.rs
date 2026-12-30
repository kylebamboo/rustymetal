use crate::scripted::Vocab;
use rustymetal::serve::chat::ThoughtProtocol;
use rustymetal::serve::loop_guard::{
    CYCLE_RING_CAP, CycleDetector, GuardPhase, LoopGuardConfig, LoopGuardState, LoopGuardTrigger,
};
use rustymetal::serve::stream::TokenStreamDecoder;
use rustymetal::serve::tools::{ToolFamily, ToolStreamParser};

#[test]
fn unicode_cycles_follow_token_boundaries_through_the_stream_decoder() {
    let vocab = Vocab::new(&["<think>", "</think>"], &[], None);
    let protocol = ThoughtProtocol::XmlThink {
        prefilled_open: true,
    };
    let motif = "漢🙂x";
    for (last, expected) in [("漢🙂x", Some((8, 4))), ("漢🙂y", None)] {
        let thought = format!("{}{last}", motif.repeat(3));
        let mut decoder = TokenStreamDecoder::new(protocol, true, Vec::new());
        let mut guard = LoopGuardState::new(
            LoopGuardConfig::default(),
            protocol,
            &vocab.tok,
            &[],
            128,
            None,
            None,
        )
        .unwrap();
        let mut emitted = String::new();
        for (idx, byte) in thought.bytes().enumerate() {
            let token = u32::from(byte);
            let decoded = decoder.push_token(&vocab.tok, &[], token).unwrap();
            assert!(decoded.content_delta.is_empty());
            emitted.push_str(&decoded.reasoning_delta);
            let trigger = guard.on_token(token, decoder.is_in_thought_channel(), false);
            let want = expected
                .filter(|_| idx + 1 == thought.len())
                .map(|(period, repeats)| LoopGuardTrigger::ThoughtCycle { period, repeats });
            assert_eq!(trigger, want.as_ref(), "after byte {idx} of {thought:?}");
        }
        assert_eq!(emitted, thought);
        assert_eq!(guard.thought_tokens(), thought.len());
        if expected.is_some() {
            assert!(guard.drain_forced_close(0).is_empty());
            assert!(guard.has_pending_forced_close());
            let close = guard.drain_forced_close(1);
            assert_eq!(close, [vocab.id("</think>")]);
            decoder.push_token(&vocab.tok, &[], close[0]).unwrap();
            for token in guard.drain_forced_close(128) {
                decoder.push_token(&vocab.tok, &[], token).unwrap();
            }
            assert!(matches!(guard.phase(), GuardPhase::AnswerOnly { .. }));
            assert_eq!(
                decoder
                    .push_token(&vocab.tok, &[], u32::from(b'A'))
                    .unwrap()
                    .content_delta,
                "A"
            );
        }
    }
}

#[test]
fn cycle_prefers_the_shortest_overlap_and_checks_the_max_period_after_wrap() {
    let mut detector = CycleDetector::new();
    assert_eq!(detector.detect_suffix_cycle(), None);
    assert_eq!(CycleDetector::min_repeats_for_period(0), None);
    for idx in 0..32 {
        let want = (idx >= 15).then_some((2, 8));
        assert_eq!(detector.push(idx % 2), want);
    }

    for (period, changed) in [(64, false), (64, true), (65, false)] {
        detector.clear();
        for id in 0..CYCLE_RING_CAP as u32 - 1 {
            assert_eq!(detector.push(id), None);
        }
        for idx in 0..2 * period {
            let last = idx + 1 == 2 * period;
            let id = if last && changed {
                2000
            } else {
                1000 + idx % period
            };
            let want = (last && period == 64 && !changed).then_some((64, 2));
            assert_eq!(
                detector.push(id),
                want,
                "period {period}, changed={changed}, token {idx}"
            );
        }
        assert_eq!(detector.ring_len(), CYCLE_RING_CAP);
    }
}

#[test]
fn chunked_tool_calls_dedup_escaped_nested_objects_without_coercing_numbers() {
    let vocab = Vocab::new(&[], &[], None);
    let mut guard = LoopGuardState::new(
        LoopGuardConfig::default(),
        ThoughtProtocol::XmlThink {
            prefilled_open: false,
        },
        &vocab.tok,
        &[],
        128,
        None,
        None,
    )
    .unwrap();
    let mut parser = ToolStreamParser::new(true, ToolFamily::QwenJson, Vec::new(), 17);

    let malformed = r#"<tool_call>{"name":"lookup","arguments":{"n":}}</tool_call>"#;
    let mut plain = String::new();
    for scalar in malformed.chars() {
        let (text, deltas) = parser.push(scalar.encode_utf8(&mut [0; 4]));
        plain.push_str(&text);
        assert!(deltas.is_empty());
    }
    assert_eq!(plain, malformed);
    assert!(parser.completed_calls().is_empty());

    for (idx, (value, object)) in [
        ("1", r#"{"city":"漢🙂","a":true}"#),
        ("1.0", r#"{"city":"漢🙂","a":true}"#),
        (r#""1""#, r#"{"city":"漢🙂","a":true}"#),
        ("1", r#"{"a":true,"city":"\u6f22\ud83d\ude42"}"#),
    ]
    .into_iter()
    .enumerate()
    {
        let nested = format!("{}{object}{}", "[".repeat(16), "]".repeat(16));
        let wire = format!(
            r#"<tool_call>{{"name":"lookup","arguments":{{"n":{value},"nested":{nested}}}}}</tool_call>"#
        );
        let mut last_deltas = Vec::new();
        for (off, scalar) in wire.char_indices() {
            let (text, deltas) = parser.push(scalar.encode_utf8(&mut [0; 4]));
            assert!(text.is_empty(), "{text:?}");
            if off + scalar.len_utf8() < wire.len() {
                assert!(deltas.is_empty(), "premature tool delta at {off}");
                assert_eq!(parser.completed_calls().len(), idx);
            } else {
                last_deltas = deltas;
            }
        }
        assert_eq!(last_deltas.len(), 2, "name and argument deltas");
        let call = parser.completed_calls().last().unwrap();
        let duplicate = (idx == 3).then(|| LoopGuardTrigger::DuplicateToolCall {
            name: "lookup".into(),
            cross_turn: false,
        });
        assert_eq!(guard.on_completed_tool_call(call), duplicate);
        if duplicate.is_some() {
            assert_eq!(parser.pop_last_call().unwrap().name, "lookup");
        }
    }
    assert_eq!(parser.completed_calls().len(), 3);
    assert!(guard.is_halted());
}
