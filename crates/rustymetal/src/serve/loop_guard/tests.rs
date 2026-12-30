use super::*;
use crate::gguf::{ArrayValue, Header, Value};
use crate::serve::stream::TokenStreamDecoder;
use crate::sha256::sha256;

fn gpt2_byte_char(b: u8) -> char {
    let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if direct {
        b as char
    } else {
        let mut idx = 0u32;
        for prev in 0..b {
            let p_dir = (33..=126).contains(&prev) || (161..=172).contains(&prev) || prev >= 174;
            if !p_dir {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap_or('\u{fffd}')
    }
}

pub(in crate::serve) fn build_test_tokenizer(specials: &[&str], pieces: &[&str]) -> Result<Tokenizer> {
    build_test_tokenizer_with_merges(specials, pieces, &[])
}

fn build_test_tokenizer_with_merges(
    specials: &[&str],
    pieces: &[&str],
    merges: &[(&str, &str)],
) -> Result<Tokenizer> {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for (list, ty) in [(specials, 3i32), (pieces, 1i32)] {
        for &s in list {
            tokens.push(s.bytes().map(gpt2_byte_char).collect());
            types.push(ty);
        }
    }
    let merge_strs: Vec<String> = merges
        .iter()
        .map(|(a, b)| {
            let lhs: String = a.bytes().map(gpt2_byte_char).collect();
            let rhs: String = b.bytes().map(gpt2_byte_char).collect();
            format!("{lhs} {rhs}")
        })
        .collect();
    let metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(merge_strs))),
    ];
    let h = Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 };
    Tokenizer::from_gguf_header(&h)
}

fn tok_id(tok: &Tokenizer, s: &str) -> Result<u32> {
    tok.token_to_id(s)
        .ok_or_else(|| Error::InvalidArgument(format!("missing test token {s:?}")))
}

#[test]
fn config_validation_and_budget_tokens_refusal() -> Result<()> {
    LoopGuardConfig::default().validate()?;
    for ratio in [0.50, 0.80, 0.85, 0.95] {
        LoopGuardConfig { close_ratio: ratio, ..Default::default() }.validate()?;
    }
    for bad in [0.0, 0.49, 0.951, 1.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = LoopGuardConfig { close_ratio: bad, ..Default::default() }.validate();
        assert!(
            matches!(&err, Err(Error::InvalidArgument(msg)) if msg.contains("--loop-guard-close-ratio") && msg.contains("[0.50, 0.95]")),
            "expected InvalidArgument for close_ratio={bad:?}, got {err:?}"
        );
    }
    assert!(LoopGuardConfig { max_same_turn_dups: 0, ..Default::default() }.validate().is_err());
    assert!(LoopGuardConfig { max_cross_turn_dups: 0, ..Default::default() }.validate().is_err());
    assert!(LoopGuardConfig { max_history_dups: 0, ..Default::default() }.validate().is_err());

    validate_budget_tokens(false, Some(0))?;
    validate_budget_tokens(true, None)?;
    validate_budget_tokens(true, Some(1))?;
    let err = validate_budget_tokens(true, Some(0));
    assert!(matches!(err, Err(Error::InvalidArgument(msg)) if msg.contains("thinking.budget_tokens")));
    Ok(())
}

#[test]
fn effort_level_parser_accepts_pinned_strings_and_rejects_unknown() -> Result<()> {
    let cases = [
        ("none", EffortLevel::None, "none", true),
        ("OFF", EffortLevel::None, "none", true),
        ("Minimal", EffortLevel::Minimal, "minimal", false),
        ("low", EffortLevel::Low, "low", false),
        ("MEDIUM", EffortLevel::Medium, "medium", false),
        ("high", EffortLevel::High, "high", false),
        ("Max", EffortLevel::Max, "max", false),
    ];
    for (input, want, canonical, disabled) in cases {
        let parsed = EffortLevel::parse(input)?;
        assert_eq!(parsed, want);
        assert_eq!(input.parse::<EffortLevel>()?, want);
        assert_eq!(parsed.as_str(), canonical);
        assert_eq!(parsed.is_disabled(), disabled);
    }
    for bogus in ["", "xhigh", "ultra", "auto", "low "] {
        let err = EffortLevel::parse(bogus);
        assert!(
            matches!(&err, Err(Error::InvalidArgument(msg)) if msg.contains(VALID_EFFORT_STRINGS)),
            "expected valid-effort list in error for {bogus:?}, got {err:?}"
        );
    }
    Ok(())
}

#[test]
fn thought_ceiling_table_and_tiny_max_new_guard() {
    // Tiny max_new < 32 skips forced-close injection entirely.
    for tiny in [0usize, 1, 15, 31] {
        assert_eq!(thought_ceiling(tiny, None, None, 0.85), None);
        assert_eq!(thought_ceiling(tiny, Some(EffortLevel::Low), None, 0.85), None);
        assert_eq!(thought_ceiling(tiny, Some(EffortLevel::None), Some(10), 0.85), None);
    }

    // Boundary max_new = 32 (< 128 -> no floor applied; reserve_cap = floor(32 * 0.85) = 27).
    assert_eq!(thought_ceiling(32, Some(EffortLevel::None), None, 0.85), Some(0));
    assert_eq!(thought_ceiling(32, Some(EffortLevel::Minimal), None, 0.85), Some(6));
    assert_eq!(thought_ceiling(32, Some(EffortLevel::Low), None, 0.85), Some(6));
    assert_eq!(thought_ceiling(32, Some(EffortLevel::Medium), None, 0.85), Some(16));
    assert_eq!(thought_ceiling(32, Some(EffortLevel::High), None, 0.85), Some(24));
    assert_eq!(thought_ceiling(32, Some(EffortLevel::Max), None, 0.85), Some(27));
    assert_eq!(thought_ceiling(32, None, None, 0.85), Some(27));

    // max_new = 100 (< 128 -> pure fractions).
    assert_eq!(thought_ceiling(100, Some(EffortLevel::Low), None, 0.85), Some(20));
    assert_eq!(thought_ceiling(100, Some(EffortLevel::Medium), None, 0.85), Some(50));
    assert_eq!(thought_ceiling(100, Some(EffortLevel::High), None, 0.85), Some(75));
    assert_eq!(thought_ceiling(100, Some(EffortLevel::Max), None, 0.85), Some(85));

    // max_new = 128 (>= 128 -> min floors 64 / 128 apply, clamped to reserve_cap = 108).
    assert_eq!(thought_ceiling(128, Some(EffortLevel::None), None, 0.85), Some(0));
    assert_eq!(thought_ceiling(128, Some(EffortLevel::Low), None, 0.85), Some(64));
    assert_eq!(thought_ceiling(128, Some(EffortLevel::Medium), None, 0.85), Some(108));
    assert_eq!(thought_ceiling(128, Some(EffortLevel::High), None, 0.85), Some(108));
    assert_eq!(thought_ceiling(128, Some(EffortLevel::Max), None, 0.85), Some(108));

    // max_new = 1000 (>= 128 -> above floors; exact ratios).
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::None), None, 0.85), Some(0));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Minimal), None, 0.85), Some(200));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Low), None, 0.85), Some(200));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Medium), None, 0.85), Some(500));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::High), None, 0.85), Some(750));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Max), None, 0.85), Some(850));
    assert_eq!(thought_ceiling(1000, None, None, 0.80), Some(800));

    // close_ratio cap clamps high effort when ratio < 0.75.
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::High), None, 0.50), Some(500));
    // budget_tokens has highest precedence over effort and clamps to reserve_cap.
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::High), Some(120), 0.85), Some(120));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Low), Some(950), 0.85), Some(850));
    // Non-finite close_ratio falls back defensively to DEFAULT_CLOSE_RATIO (0.85).
    assert_eq!(thought_ceiling(1000, None, None, f64::NAN), Some(850));
}

#[test]
fn cycle_detector_covers_all_period_bands_and_wraparound() {
    // 1. Short periods L in 1..=15: require >= 4 repeats AND span >= 16.
    for (period, want_repeats) in [(1usize, 16usize), (2, 8), (3, 6), (4, 4), (5, 4), (8, 4), (15, 4)] {
        assert_eq!(CycleDetector::min_repeats_for_period(period), Some(want_repeats));
        let mut det = CycleDetector::new();
        // Distinct noise prefix before the cycle.
        for n in 0..7u32 {
            assert_eq!(det.push(10_000 + n), None);
        }
        let pattern: Vec<u32> = (0..period as u32).map(|i| 100 + i).collect();
        let total_cycle_toks = period * want_repeats;
        for step in 0..total_cycle_toks {
            let hit = det.push(pattern[step % period]);
            if step + 1 < total_cycle_toks {
                assert_eq!(hit, None, "premature hit at period={period} step={step}");
            } else {
                assert_eq!(hit, Some((period, want_repeats)), "expected hit at period={period}");
            }
        }
    }

    // 2. Standard periods L in 16..=31: require 3 repeats.
    for period in [16usize, 20, 31] {
        assert_eq!(CycleDetector::min_repeats_for_period(period), Some(3));
        let mut det = CycleDetector::new();
        let pattern: Vec<u32> = (0..period as u32).map(|i| 500 + i).collect();
        for step in 0..(period * 3) {
            let hit = det.push(pattern[step % period]);
            if step + 1 < period * 3 {
                assert_eq!(hit, None, "premature hit at period={period} step={step}");
            } else {
                assert_eq!(hit, Some((period, 3)));
            }
        }
    }

    // 3. Long periods L in 32..=64: require 2 repeats.
    for period in [32usize, 48, 64] {
        assert_eq!(CycleDetector::min_repeats_for_period(period), Some(2));
        let mut det = CycleDetector::new();
        let pattern: Vec<u32> = (0..period as u32).map(|i| 1000 + i).collect();
        for step in 0..(period * 2) {
            let hit = det.push(pattern[step % period]);
            if step + 1 < period * 2 {
                assert_eq!(hit, None, "premature hit at period={period} step={step}");
            } else {
                assert_eq!(hit, Some((period, 2)));
            }
        }
    }

    // 4. Period > 64 is outside detector window.
    assert_eq!(CycleDetector::min_repeats_for_period(0), None);
    assert_eq!(CycleDetector::min_repeats_for_period(65), None);
    let mut det65 = CycleDetector::new();
    let pat65: Vec<u32> = (0..65u32).map(|i| 2000 + i).collect();
    for step in 0..(65 * 2) {
        assert_eq!(det65.push(pat65[step % 65]), None);
    }

    // 5. Wrap-around past 512-token ring capacity (600 unique tokens + 64-token cycle).
    let mut wrap = CycleDetector::new();
    for i in 0..600u32 {
        assert_eq!(wrap.push(50_000 + i), None);
    }
    assert_eq!(wrap.ring_len(), CYCLE_RING_CAP);
    assert_eq!(wrap.total_tokens(), 600);
    let pat64: Vec<u32> = (0..64u32).map(|i| 90_000 + i).collect();
    for step in 0..128 {
        let hit = wrap.push(pat64[step % 64]);
        if step < 127 {
            assert_eq!(hit, None);
        } else {
            assert_eq!(hit, Some((64, 2)));
        }
    }
}

#[test]
fn cycle_detector_rejects_hash_collisions_with_exact_slice_check() {
    let mut det = CycleDetector::new();
    // Push two completely distinct 32-token blocks: [100..132] then [200..232].
    for t in 100..132u32 {
        assert_eq!(det.push(t), None);
    }
    for t in 200..232u32 {
        assert_eq!(det.push(t), None);
    }
    let h0 = det.range_hash_for_test(0, 32);
    let h1 = det.range_hash_for_test(32, 32);
    assert_ne!(h0, h1);

    // Manufacture an exact 64-bit hash collision: force range_hash(32, 32) == range_hash(0, 32).
    let h_mid = det.hash_at_for_test(32);
    let colliding_end = h_mid.wrapping_mul(CycleDetector::pow_for_test(32)).wrapping_add(h0);
    det.set_hash_at_for_test(64, colliding_end);
    assert_eq!(det.range_hash_for_test(32, 32), h0, "manufactured hash collision must match");

    // Exact u32 slice verification must reject the collision cleanly.
    assert_eq!(det.detect_suffix_cycle(), None);
}

#[test]
fn resolve_protocol_tokens_and_decoder_is_in_thought_channel_all_6_protocols() -> Result<()> {
    // 1a. XmlThink with single `</think>` token + merged `\n\n` token.
    {
        let tok = build_test_tokenizer_with_merges(&["<think>", "</think>", "<|im_end|>"], &["\n\n"], &[("\n", "\n")])?;
        let open = tok_id(&tok, "<think>")?;
        let close = tok_id(&tok, "</think>")?;
        let nl2_ids = tok.encode("\n\n", false)?;
        assert_eq!(nl2_ids.len(), 1);
        let nl2 = nl2_ids[0];
        let im_end = tok_id(&tok, "<|im_end|>")?;
        let proto = ThoughtProtocol::XmlThink { prefilled_open: false };
        let resolved = resolve_protocol_tokens(proto, &tok, &[im_end]);
        assert_eq!(resolved.close_seq, vec![close, nl2]);
        assert_eq!(resolved.ban_open_ids, vec![open]);
        assert_eq!(resolved.hard_stop_id, Some(im_end));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        dec.push_token(&tok, &[im_end], open)?;
        assert!(dec.is_in_thought_channel());
        dec.push_token(&tok, &[im_end], u32::from(b'x'))?;
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[im_end], id)?;
            assert!(step.content_delta.is_empty(), "close tag must not leak into content");
        }
        assert!(!dec.is_in_thought_channel());
        let mut content = String::new();
        for &b in b"OK" {
            content.push_str(&dec.push_token(&tok, &[im_end], u32::from(b))?.content_delta);
        }
        assert_eq!(content, "OK");
        assert!(dec.is_in_answer_channel());
    }

    // 1b. XmlThink fallback when `</think>` is not a single vocab token.
    {
        let tok = build_test_tokenizer(&["<|im_end|>"], &[])?;
        let im_end = tok_id(&tok, "<|im_end|>")?;
        let proto = ThoughtProtocol::XmlThink { prefilled_open: true };
        let resolved = resolve_protocol_tokens(proto, &tok, &[im_end]);
        assert_eq!(resolved.close_seq, tok.encode("\n</think>\n\n", false)?);
        assert!(resolved.ban_open_ids.is_empty());
        assert_eq!(resolved.hard_stop_id, Some(im_end));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[im_end], id)?;
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        let step = dec.push_token(&tok, &[im_end], u32::from(b'A'))?;
        assert_eq!(step.content_delta, "A");
    }

    // 2. BracketThink (`[THINK]...[/THINK]`).
    {
        let tok = build_test_tokenizer(&["[THINK]", "[/THINK]", "</s>"], &[])?;
        let open = tok_id(&tok, "[THINK]")?;
        let close = tok_id(&tok, "[/THINK]")?;
        let eos = tok_id(&tok, "</s>")?;
        let proto = ThoughtProtocol::BracketThink { prefilled_open: false };
        let resolved = resolve_protocol_tokens(proto, &tok, &[eos]);
        assert_eq!(resolved.close_seq, vec![close]);
        assert_eq!(resolved.ban_open_ids, vec![open]);
        assert_eq!(resolved.hard_stop_id, Some(eos));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        dec.push_token(&tok, &[eos], open)?;
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[eos], id)?;
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        let step = dec.push_token(&tok, &[eos], u32::from(b'Z'))?;
        assert_eq!(step.content_delta, "Z");
        assert!(dec.is_in_answer_channel());
    }

    // 3. GemmaChannel (`<|channel>thought\n...<channel|>`).
    {
        let tok = build_test_tokenizer(&["<|channel>", "<channel|>", "<turn|>"], &[])?;
        let open = tok_id(&tok, "<|channel>")?;
        let close = tok_id(&tok, "<channel|>")?;
        let turn = tok_id(&tok, "<turn|>")?;
        let proto = ThoughtProtocol::GemmaChannel { open_id: open, close_id: close };
        let resolved = resolve_protocol_tokens(proto, &tok, &[turn]);
        assert_eq!(resolved.close_seq, vec![close]);
        assert_eq!(resolved.ban_open_ids, vec![open]);
        assert_eq!(resolved.hard_stop_id, Some(turn));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        dec.push_token(&tok, &[turn], open)?;
        assert!(dec.is_in_thought_channel());
        for &b in b"thought\nhmm" {
            dec.push_token(&tok, &[turn], u32::from(b))?;
        }
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[turn], id)?;
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        assert!(dec.is_in_answer_channel());
        assert_eq!(dec.push_token(&tok, &[turn], u32::from(b'4'))?.content_delta, "4");
    }

    // 4. MuseAtem (`to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`).
    {
        let tok = build_test_tokenizer(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"], &[])?;
        let start = tok_id(&tok, "<|start|>")?;
        let msg = tok_id(&tok, "<|message|>")?;
        let eom = tok_id(&tok, "<|eom|>")?;
        let eot = tok_id(&tok, "<|eot|>")?;
        let proto = ThoughtProtocol::MuseAtem { msg_id: msg, eot_id: eot, eom_id: Some(eom) };
        let resolved = resolve_protocol_tokens(proto, &tok, &[eot]);
        assert_eq!(resolved.close_seq.first().copied(), Some(eom));
        assert_eq!(resolved.close_seq.get(1).copied(), Some(start));
        assert_eq!(resolved.close_seq.last().copied(), Some(msg));
        assert!(resolved.ban_open_ids.is_empty());
        assert_eq!(resolved.hard_stop_id, Some(eot));

        // Also check fallback when eom_id is None (uses eot_id).
        let proto_no_eom = ThoughtProtocol::MuseAtem { msg_id: msg, eot_id: eot, eom_id: None };
        let resolved_no_eom = resolve_protocol_tokens(proto_no_eom, &tok, &[eot]);
        assert_eq!(resolved_no_eom.close_seq.first().copied(), Some(eot));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        for &b in b" to=self" {
            dec.push_token(&tok, &[eot], u32::from(b))?;
        }
        dec.push_token(&tok, &[eot], msg)?;
        assert!(dec.is_in_thought_channel());
        dec.push_token(&tok, &[eot], u32::from(b't'))?;
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[eot], id)?;
            assert!(!step.stopped);
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        assert!(dec.is_in_answer_channel());
        assert_eq!(dec.push_token(&tok, &[eot], u32::from(b'Y'))?.content_delta, "Y");
    }

    // 5. Harmony (`<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>`).
    {
        let tok = build_test_tokenizer(
            &["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>", "<|constrain|>"],
            &["analysis", "assistant", "final"],
        )?;
        let start = tok_id(&tok, "<|start|>")?;
        let channel = tok_id(&tok, "<|channel|>")?;
        let message = tok_id(&tok, "<|message|>")?;
        let end = tok_id(&tok, "<|end|>")?;
        let ret = tok_id(&tok, "<|return|>")?;
        let constrain = tok_id(&tok, "<|constrain|>")?;
        let ana = tok_id(&tok, "analysis")?;
        let asst = tok_id(&tok, "assistant")?;
        let fin = tok_id(&tok, "final")?;
        let proto = ThoughtProtocol::Harmony {
            start_id: start,
            channel_id: channel,
            message_id: message,
            end_id: end,
            constrain_id: constrain,
            drop_reasoning: false,
        };
        let resolved = resolve_protocol_tokens(proto, &tok, &[ret]);
        assert_eq!(resolved.close_seq, vec![end, start, asst, channel, fin, message]);
        assert!(resolved.ban_open_ids.is_empty());
        assert_eq!(resolved.hard_stop_id, Some(ret));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        for id in [channel, ana, message] {
            dec.push_token(&tok, &[ret], id)?;
        }
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[ret], id)?;
            assert!(!step.stopped);
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        assert!(dec.is_in_answer_channel());
        assert_eq!(dec.push_token(&tok, &[ret], u32::from(b'!'))?.content_delta, "!");
    }

    // 6. Inkling2 (`<|message_thought|>...<|end_message|><|message_model|><|content_text|>`).
    {
        let tok = build_test_tokenizer(
            &["<|message_thought|>", "<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"],
            &[],
        )?;
        let thought = tok_id(&tok, "<|message_thought|>")?;
        let model = tok_id(&tok, "<|message_model|>")?;
        let content = tok_id(&tok, "<|content_text|>")?;
        let end_msg = tok_id(&tok, "<|end_message|>")?;
        let end_sample = tok_id(&tok, "<|content_model_end_sampling|>")?;
        let proto = ThoughtProtocol::Inkling2 {
            thought_id: thought,
            model_id: model,
            content_id: Some(content),
            end_msg_id: end_msg,
            end_sample_id: Some(end_sample),
        };
        let resolved = resolve_protocol_tokens(proto, &tok, &[end_sample]);
        assert_eq!(resolved.close_seq, vec![end_msg, model, content]);
        assert_eq!(resolved.ban_open_ids, vec![thought]);
        assert_eq!(resolved.hard_stop_id, Some(end_sample));

        let proto_min = ThoughtProtocol::Inkling2 {
            thought_id: thought,
            model_id: model,
            content_id: None,
            end_msg_id: end_msg,
            end_sample_id: None,
        };
        let resolved_min = resolve_protocol_tokens(proto_min, &tok, &[]);
        assert_eq!(resolved_min.close_seq, vec![end_msg, model]);
        assert_eq!(resolved_min.hard_stop_id, Some(end_msg));

        let mut dec = TokenStreamDecoder::new(proto, true, Vec::new());
        assert!(!dec.is_in_thought_channel());
        dec.push_token(&tok, &[end_sample], thought)?;
        assert!(dec.is_in_thought_channel());
        dec.push_token(&tok, &[end_sample], u32::from(b'p'))?;
        assert!(dec.is_in_thought_channel());
        for &id in &resolved.close_seq {
            let step = dec.push_token(&tok, &[end_sample], id)?;
            assert!(!step.stopped);
            assert!(step.content_delta.is_empty());
        }
        assert!(!dec.is_in_thought_channel());
        assert!(dec.is_in_answer_channel());
        assert_eq!(dec.push_token(&tok, &[end_sample], u32::from(b'K'))?.content_delta, "K");
    }

    Ok(())
}

#[test]
fn canonical_tool_ast_hash_matches_domain_spec_and_canonicalizes_json() {
    let h1 = canonical_tool_call_hash("check_build", r#"{"b": 2, "a": 1}"#);
    let h2 = canonical_tool_call_hash("check_build", r#"{"a":1,"b":2}"#);
    assert_eq!(h1, h2);

    // Exact domain-prefixed SHA-256 verification.
    let mut raw = Vec::new();
    raw.extend_from_slice(b"rmx-tool-ast-v1\0");
    raw.extend_from_slice(b"check_build");
    raw.push(0);
    raw.extend_from_slice(br#"{"a":1,"b":2}"#);
    assert_eq!(h1, sha256(&raw));

    // Nested objects also canonicalize deterministically.
    let nested_a = canonical_tool_call_hash("fn", r#"{"outer": {"z": true, "a": [1, {"d": 4, "c": 3}]}}"#);
    let nested_b = canonical_tool_call_hash("fn", r#"{"outer":{"a":[1,{"c":3,"d":4}],"z":true}}"#);
    assert_eq!(nested_a, nested_b);

    // Distinct tool names or argument values produce distinct digests.
    assert_ne!(h1, canonical_tool_call_hash("other_tool", r#"{"a":1,"b":2}"#));
    assert_ne!(h1, canonical_tool_call_hash("check_build", r#"{"a":1,"b":3}"#));

    // Malformed non-JSON falls back cleanly without panicking.
    let mal1 = canonical_tool_call_hash("broken", "  {not json  ");
    let mal2 = canonical_tool_call_hash("broken", "{not json");
    assert_eq!(mal1, mal2);
}

#[test]
fn tool_dedup_same_turn_and_addendum_stateful_polling_safety() {
    // 1. Same-turn duplicate catches reordered JSON immediately.
    let mut same = ToolCallDedupTracker::new(1, 1, 2);
    assert_eq!(same.record_call("get_weather", r#"{"b": 2, "a": 1}"#), None);
    assert_eq!(same.record_call("get_weather", r#"{"a": 1, "b": 99}"#), None);
    assert_eq!(
        same.record_call("get_weather", r#"{"a":1,"b":2}"#),
        Some(LoopGuardTrigger::DuplicateToolCall { name: "get_weather".into(), cross_turn: false })
    );

    // 2. Addendum §2 stateful polling safety: progressing tool outputs NEVER false-trip.
    let mut polling = ToolCallDedupTracker::new(1, 1, 2);
    let turns = vec![
        vec![HistoricalToolCall {
            name: "check_build_status".into(),
            arguments_json: r#"{"id": 42}"#.into(),
            output: Some("status: building 10%".into()),
        }],
        vec![HistoricalToolCall {
            name: "check_build_status".into(),
            arguments_json: r#"{"id":42}"#.into(),
            output: Some("status: building 50%".into()),
        }],
        vec![HistoricalToolCall {
            name: "check_build_status".into(),
            arguments_json: r#"{"id": 42}"#.into(),
            output: Some("status: building 90%".into()),
        }],
    ];
    polling.seed_history_turns(&turns);
    assert_eq!(polling.record_call("check_build_status", r#"{"id":42}"#), None);

    // 3. Stalled polling (identical output twice in a row) DOES trip cross-turn dedup.
    let mut stalled = ToolCallDedupTracker::new(1, 1, 2);
    let stalled_turns = vec![
        vec![HistoricalToolCall {
            name: "check_build_status".into(),
            arguments_json: r#"{"id": 42}"#.into(),
            output: Some("status: building 50%".into()),
        }],
        vec![HistoricalToolCall {
            name: "check_build_status".into(),
            arguments_json: r#"{"id":42}"#.into(),
            output: Some("status: building 50%".into()),
        }],
    ];
    stalled.seed_history_turns(&stalled_turns);
    assert_eq!(
        stalled.record_call("check_build_status", r#"{ "id" : 42 }"#),
        Some(LoopGuardTrigger::DuplicateToolCall {
            name: "check_build_status".into(),
            cross_turn: true,
        })
    );

    // 4. Non-consecutive oscillation with unchanged output trips via max_history_dups.
    let mut osc = ToolCallDedupTracker::new(1, 1, 2);
    let osc_turns = vec![
        vec![HistoricalToolCall { name: "a".into(), arguments_json: "{}".into(), output: Some("same".into()) }],
        vec![HistoricalToolCall { name: "a".into(), arguments_json: "{}".into(), output: Some("same".into()) }],
        vec![HistoricalToolCall { name: "b".into(), arguments_json: "{}".into(), output: Some("other".into()) }],
        vec![HistoricalToolCall { name: "a".into(), arguments_json: "{}".into(), output: Some("same".into()) }],
        vec![HistoricalToolCall { name: "b".into(), arguments_json: "{}".into(), output: Some("other".into()) }],
    ];
    osc.seed_history_turns(&osc_turns);
    assert_eq!(
        osc.record_call("a", "{}"),
        Some(LoopGuardTrigger::DuplicateToolCall { name: "a".into(), cross_turn: true })
    );

    // 5. Missing output (None) trips on immediate consecutive repeat.
    let mut no_out = ToolCallDedupTracker::new(1, 1, 2);
    no_out.seed_history_turns(&[vec![HistoricalToolCall {
        name: "ping".into(),
        arguments_json: r#"{"x":1}"#.into(),
        output: None,
    }]]);
    assert_eq!(
        no_out.record_call("ping", r#"{"x": 1}"#),
        Some(LoopGuardTrigger::DuplicateToolCall { name: "ping".into(), cross_turn: true })
    );

    // 6. History cap bounds stored entries at HISTORY_HASH_CAP (256).
    let mut capped = ToolCallDedupTracker::new(1, 1, 2);
    let many: Vec<Vec<HistoricalToolCall>> = (0..300)
        .map(|i| {
            vec![HistoricalToolCall {
                name: "step".into(),
                arguments_json: format!(r#"{{"i":{i}}}"#),
                output: Some(format!("out-{i}")),
            }]
        })
        .collect();
    capped.seed_history_turns(&many);
    assert_eq!(capped.history_len(), HISTORY_HASH_CAP);
}

#[test]
fn loop_guard_state_transitions_grammar_safety_and_header_tags() -> Result<()> {
    let tok = build_test_tokenizer_with_merges(&["<think>", "</think>", "<|im_end|>"], &["\n\n"], &[("\n", "\n")])?;
    let open = tok_id(&tok, "<think>")?;
    let close = tok_id(&tok, "</think>")?;
    let nl2_ids = tok.encode("\n\n", false)?;
    assert_eq!(nl2_ids.len(), 1);
    let nl2 = nl2_ids[0];
    let im_end = tok_id(&tok, "<|im_end|>")?;
    let proto = ThoughtProtocol::XmlThink { prefilled_open: true };

    // 1. Untriggered monitoring: zero side effects, header_tag == "none".
    let mut lg = LoopGuardState::new(
        LoopGuardConfig::default(),
        proto,
        &tok,
        &[im_end],
        200,
        None,
        None,
    )?;
    assert_eq!(lg.header_tag(), "none");
    assert!(!lg.has_pending_forced_close());
    assert!(!lg.is_halted());
    assert!(lg.ban_open_ids().is_empty());
    assert_eq!(lg.thought_ceiling(), Some(170));
    for t in 10..20u32 {
        assert_eq!(lg.on_token(t, true, false), None);
    }
    assert_eq!(lg.header_tag(), "none");
    assert_eq!(lg.thought_tokens(), 10);
    assert_eq!(lg.completion_tokens(), 10);

    // 2. ThoughtCycle trigger + single-token graph-safe draining -> AnswerOnly with ban_open_ids.
    let mut cyc = LoopGuardState::new(LoopGuardConfig::default(), proto, &tok, &[im_end], 200, None, None)?;
    // Grammar safety: even a 16-token repeat does NOT inject close while grammar_engaged == true.
    for _ in 0..16 {
        assert_eq!(cyc.on_token(42, true, true), None);
    }
    assert_eq!(cyc.phase(), &GuardPhase::Monitoring);
    assert_eq!(cyc.header_tag(), "none");
    // Once grammar_engaged == false, the cycle triggers immediately.
    let trig = cyc.on_token(42, true, false).cloned();
    assert_eq!(trig, Some(LoopGuardTrigger::ThoughtCycle { period: 1, repeats: 16 }));
    assert_eq!(cyc.header_tag(), "thought_cycle");
    assert!(cyc.has_pending_forced_close());
    assert_eq!(cyc.drain_forced_close(0), Vec::<u32>::new());
    assert_eq!(cyc.drain_forced_close(1), vec![close]);
    assert!(cyc.has_pending_forced_close());
    assert_eq!(cyc.drain_forced_close(1), vec![nl2]);
    assert!(!cyc.has_pending_forced_close());
    assert_eq!(cyc.ban_open_ids(), &[open]);

    // 3. EffortBudget trigger via explicit effort_elasticity = true.
    let cfg_eff = LoopGuardConfig { effort_elasticity: true, ..Default::default() };
    let mut eff = LoopGuardState::new(cfg_eff, proto, &tok, &[im_end], 100, Some(EffortLevel::Low), None)?;
    assert_eq!(eff.thought_ceiling(), Some(20));
    for i in 0..19u32 {
        assert_eq!(eff.on_token(100 + i, true, false), None);
    }
    let trig = eff.on_token(119, true, false).cloned();
    assert_eq!(trig, Some(LoopGuardTrigger::EffortBudget { thought_tokens: 20, ceiling: 20 }));
    assert_eq!(eff.header_tag(), "effort_budget");
    assert_eq!(eff.drain_forced_close(8), vec![close, nl2]);
    assert_eq!(eff.ban_open_ids(), &[open]);

    // 4. MaxTokensReserve trigger when effort is unspecified.
    let mut res = LoopGuardState::new(LoopGuardConfig::default(), proto, &tok, &[im_end], 40, None, None)?;
    assert_eq!(res.thought_ceiling(), Some(34)); // floor(40 * 0.85) = 34
    for i in 0..33u32 {
        assert_eq!(res.on_token(500 + i, true, false), None);
    }
    let trig = res.on_token(533, true, false).cloned();
    assert_eq!(trig, Some(LoopGuardTrigger::MaxTokensReserve { completion_tokens: 34, max_new: 40 }));
    assert_eq!(res.header_tag(), "max_tokens_reserve");

    // 5. DuplicateToolCall trigger transitions to Halted with header_tag == "dup_tool_call".
    let mut dup = LoopGuardState::new(LoopGuardConfig::default(), proto, &tok, &[im_end], 200, None, None)?;
    let c1 = ParsedToolCall { id: "c0".into(), name: "search".into(), arguments_json: r#"{"q":"rust","n":3}"#.into() };
    let c2 = ParsedToolCall { id: "c1".into(), name: "search".into(), arguments_json: r#"{"n":3,"q":"rust"}"#.into() };
    assert_eq!(dup.on_completed_tool_call(&c1), None);
    assert_eq!(
        dup.on_completed_tool_call(&c2),
        Some(LoopGuardTrigger::DuplicateToolCall { name: "search".into(), cross_turn: false })
    );
    assert!(dup.is_halted());
    assert_eq!(dup.header_tag(), "dup_tool_call");

    // 6. Tiny max_new < 32 leaves LoopGuard completely dormant.
    let mut tiny = LoopGuardState::new(LoopGuardConfig::default(), proto, &tok, &[im_end], 31, Some(EffortLevel::Low), None)?;
    assert_eq!(tiny.thought_ceiling(), None);
    for _ in 0..25 {
        assert_eq!(tiny.on_token(7, true, false), None);
    }
    assert_eq!(tiny.header_tag(), "none");
    assert_eq!(tiny.phase(), &GuardPhase::Monitoring);

    Ok(())
}

#[test]
fn loop_guard_close_queue_respects_step_capacity_and_hard_stops_when_out_of_room() -> Result<()> {
    let tok = build_test_tokenizer(&["<think>", "</think>", "<|im_end|>"], &[])?;
    let open = tok_id(&tok, "<think>")?;
    let close = tok_id(&tok, "</think>")?;
    let stop = tok_id(&tok, "<|im_end|>")?;
    let protocol = ThoughtProtocol::XmlThink { prefilled_open: true };
    let make = || LoopGuardState::new(LoopGuardConfig::default(), protocol, &tok, &[stop], 32, None, Some(1));
    let mut guard = make()?;
    assert!(guard.on_token(u32::from(b'x'), true, false).is_some());
    assert!(guard.close_run(20, 0).is_empty());
    assert!(guard.has_pending_forced_close());
    assert_eq!(guard.close_run(20, 1), [close]);
    assert!(!guard.accept_close(close));
    assert!(guard.has_pending_forced_close());
    for token in guard.close_run(19, 8) {
        assert!(!guard.accept_close(token));
    }
    assert!(!guard.has_pending_forced_close());
    assert_eq!(guard.ban_open_ids(), [open]);

    let mut guard = make()?;
    assert!(guard.on_token(u32::from(b'x'), true, false).is_some());
    assert_eq!(guard.close_run(1, 2), [stop]);
    assert!(guard.accept_close(stop));
    assert!(!guard.has_pending_forced_close());
    Ok(())
}

#[test]
fn loop_guard_tracks_unsplit_thoughts_and_consumes_forced_tags() -> Result<()> {
    let tok = build_test_tokenizer(&["<think>", "</think>"], &[])?;
    let protocol = ThoughtProtocol::XmlThink { prefilled_open: false };
    let mut decoder = TokenStreamDecoder::new(protocol, false, Vec::new());
    decoder.track_thoughts();
    assert_eq!(decoder.push_token(&tok, &[], tok_id(&tok, "<think>")?)?.content_delta, "<think>");
    assert!(decoder.is_in_thought_channel());
    assert_eq!(decoder.push_token(&tok, &[], u32::from(b'x'))?.content_delta, "x");
    decoder.prepare_thought_close();
    for token in resolve_protocol_tokens(protocol, &tok, &[]).close_seq {
        assert!(decoder.push_token(&tok, &[], token)?.content_delta.is_empty());
    }
    assert!(!decoder.is_in_thought_channel());
    assert_eq!(decoder.push_token(&tok, &[], u32::from(b'Z'))?.content_delta, "Z");
    Ok(())
}
