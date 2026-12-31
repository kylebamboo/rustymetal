//! CPU killer tests for `LoopGuard` graph-capture 1-token `[B=2, 1]` drain preserving
//! `mirostat_mu`, `> 8` eager latch, and `max_swa_append_tokens()` cap handling.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{
    ForceGraphCaptureDecodeGuard, GuardPhase, LoopGuardConfig, LoopGuardState,
    MAX_CAPTURE_FORCED_CLOSE_LEN, ProtocolCloseTokens, graph_capture_decode_active,
};
use crate::random::{DryBreakers, SamplerChainParams, SamplerState};
use crate::serve::chat::ThoughtProtocol;
use crate::tokenizer::Tokenizer;

fn tiny_tokenizer() -> Tokenizer {
    super::tests::build_test_tokenizer(
        &["<think>", "</think>", "</s>"],
        &["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "ans"],
    )
    .unwrap()
}

fn make_state_with_close_seq(tok: &Tokenizer, close_seq: Vec<u32>, max_new: usize) -> LoopGuardState {
    let cfg = LoopGuardConfig { close_ratio: 0.50, ..Default::default() };
    let mut st = LoopGuardState::new(
        cfg,
        ThoughtProtocol::XmlThink { prefilled_open: true },
        tok,
        &[2],
        max_new,
        None,
        None,
    )
    .unwrap();
    st.protocol_tokens = ProtocolCloseTokens {
        close_seq,
        ban_open_ids: vec![3],
        hard_stop_id: Some(2),
    };
    st
}

#[test]
fn loop_guard_four_forced_tokens_replay_four_b2_t1_steps() {
    let tok = tiny_tokenizer();
    let close_seq = vec![4, 5, 6, 7]; // 4-token forced close (<= 8 -> capture-eligible)

    // Compare Capture mode (`graph_capture_decode_active = true`) vs Eager mode (`false`)
    // on a `[B = 2, 1]` batch (slot 0 triggers 4-token close; slot 1 sibling decodes normally).
    let run_sim = |capture_mode: bool| -> (Vec<Vec<usize>>, Vec<u32>, Vec<u32>, u32, usize) {
        let _guard = ForceGraphCaptureDecodeGuard::enter(capture_mode);
        assert_eq!(graph_capture_decode_active(), capture_mode);

        let mut g0 = make_state_with_close_seq(&tok, close_seq.clone(), 64);
        let params = SamplerChainParams {
            mirostat: 2,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            ..Default::default()
        };
        let mut sampler0 = SamplerState::new(&params, DryBreakers::default(), &[]);

        // Prime thought tokens until a 3-repeat cycle triggers on the trigger step.
        // Push [5, 6, 5, 6, 5, 6, 5, 6] — trigger fires once cycle detector matches.
        let mut triggered = false;
        let mut emitted0: Vec<u32> = Vec::new();
        let mut emitted1: Vec<u32> = Vec::new();
        let mut step_shapes: Vec<Vec<usize>> = Vec::new();
        let mut forced_count = 0usize;

        for step in 0..32 {
            let tok0 = if step % 2 == 0 { 5 } else { 6 };
            sampler0.accept(tok0);
            emitted0.push(tok0);
            emitted1.push(10 + (step as u32 % 4));
            if g0.observe_token(tok0, true, true, false).is_some() {
                triggered = true;
                let rem = 64 - emitted0.len();
                let forced = g0.close_run_for_decode(rem, rem, graph_capture_decode_active());
                let mut slot0_tokens = 1usize;
                for &ft in &forced {
                    assert!(g0.has_pending_forced_close());
                    assert!(!g0.accept_close(ft));
                    emitted0.push(ft);
                    forced_count += 1;
                    slot0_tokens += 1;
                }
                step_shapes.push(vec![slot0_tokens, 1]);
                break;
            }
        }
        assert!(triggered, "cycle trigger must fire");

        // Drain any remaining queued close tokens one `[B=2, 1]` tick at a time.
        let mut extra_ticks = 0usize;
        while g0.has_pending_forced_close() {
            let rem = 64 - emitted0.len();
            let (ft, hard_stop) = g0.drain_capture_close_step(rem, Some(4)).unwrap();
            assert!(!hard_stop);
            // Protocol close skips sampler & mirostat update (preserving `mirostat_mu` bit-exact).
            sampler0.accept(ft);
            emitted0.push(ft);
            emitted1.push(14);
            forced_count += 1;
            extra_ticks += 1;
            step_shapes.push(vec![1, 1]);
        }
        assert!(matches!(g0.phase(), GuardPhase::AnswerOnly { .. }));
        if capture_mode {
            assert_eq!(extra_ticks, 4, "4-token close must replay exactly 4 [B=2, 1] steps");
        } else {
            assert_eq!(extra_ticks, 0, "eager mode drains all 4 tokens on the trigger step");
        }
        (step_shapes, emitted0, emitted1, sampler0.mirostat_mu.to_bits(), forced_count)
    };

    let (cap_shapes, cap_toks0, cap_toks1, cap_mu_bits, cap_forced) = run_sim(true);
    let (eager_shapes, eager_toks0, _eager_toks1, eager_mu_bits, eager_forced) = run_sim(false);

    // Capture emits 1 trigger `[1, 1]` + 4 forced `[1, 1]` steps; eager emits `[5, 1]`.
    assert_eq!(cap_shapes, vec![vec![1, 1], vec![1, 1], vec![1, 1], vec![1, 1], vec![1, 1]]);
    assert_eq!(eager_shapes, vec![vec![5, 1]]);
    // Slot 0 emitted tokens, forced count, and `mirostat_mu` bits are 100% identical!
    assert_eq!(cap_toks0, eager_toks0);
    assert_eq!(cap_forced, 4);
    assert_eq!(cap_forced, eager_forced);
    assert_eq!(cap_mu_bits, eager_mu_bits);
    // Sibling slot 1 progressed through all 4 captured steps.
    assert!(cap_toks1.ends_with(&[14, 14, 14, 14]));
}

#[test]
fn loop_guard_nine_tokens_stays_eager_until_empty() {
    assert_eq!(MAX_CAPTURE_FORCED_CLOSE_LEN, 8);
    let tok = tiny_tokenizer();
    let nine_toks: Vec<u32> = vec![4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut g = make_state_with_close_seq(&tok, nine_toks.clone(), 64);

    // Trigger via reserve ceiling (max_new=64, close_ratio=0.50 -> reserve=32).
    for step in 0..32 {
        let _ = g.observe_token(5 + (step % 5) as u32, true, true, false);
    }
    assert!(g.has_pending_forced_close());
    assert_eq!(g.pending_forced_close_len(), 9);
    assert!(g.is_eager_close_latched(), ">8 close sequence must latch eager bypass");
    assert!(!g.is_capture_eligible_close());

    // Drain first chunk of 3 tokens (e.g. capped by SWA window) -> 6 tokens remain (<= 8),
    // yet the latched eager decision MUST NOT switch midway to capture!
    let chunk1 = g.close_run_for_decode(32, 3, true);
    assert_eq!(chunk1, &nine_toks[..3]);
    for &t in &chunk1 {
        assert!(!g.accept_close(t));
    }
    assert_eq!(g.pending_forced_close_len(), 6);
    assert!(g.is_eager_close_latched(), "remaining tail of 6 must stay latched eager until empty");
    assert!(!g.is_capture_eligible_close());

    // Drain remaining 6 tokens eagerly even with `graph_capture_active = true`.
    let chunk2 = g.close_run_for_decode(29, 29, true);
    assert_eq!(chunk2, &nine_toks[3..]);
    for &t in &chunk2 {
        assert!(!g.accept_close(t));
    }
    assert!(!g.has_pending_forced_close());
    assert!(!g.is_eager_close_latched(), "latch resets cleanly once queue empties");
}

#[test]
fn loop_guard_close_respects_swa_append_cap() {
    let tok = tiny_tokenizer();
    let close_seq = vec![4, 5, 6, 7];
    let mut g = make_state_with_close_seq(&tok, close_seq.clone(), 64);

    for step in 0..32 {
        let _ = g.observe_token(5 + (step % 5) as u32, true, true, false);
    }
    assert_eq!(g.pending_forced_close_len(), 4);

    // SWA append cap == Some(0) refuses advancing this tick without mutating the queue.
    assert_eq!(g.drain_capture_close_step(32, Some(0)), None);
    assert_eq!(g.pending_forced_close_len(), 4);

    // SWA append cap == Some(1) pops exactly one token via `drain_forced_close(1)`.
    assert_eq!(g.drain_capture_close_step(32, Some(1)), Some((4, false)));
    assert_eq!(g.pending_forced_close_len(), 3);

    // Eager chunk respects `max_run = swa_cap - 1 = 2`.
    let eager_chunk = g.close_run_for_decode(31, 2, false);
    assert_eq!(eager_chunk, vec![5, 6]);
    for &t in &eager_chunk {
        assert!(!g.accept_close(t));
    }
    assert_eq!(g.pending_forced_close_len(), 1);

    // Final token drains cleanly into AnswerOnly.
    assert_eq!(g.drain_capture_close_step(29, Some(1)), Some((7, false)));
    assert!(matches!(g.phase(), GuardPhase::AnswerOnly { .. }));
}
