//! Unit tests for batch-adaptive MTP depth selection.

use super::{effective_batch_mtp_k, slot_batch_mtp_k, slot_batch_mtp_k_ewma};

#[test]
fn effective_batch_mtp_k_caps_single_and_disables_batched() {
    assert_eq!(effective_batch_mtp_k(0, 3), 3);
    assert_eq!(effective_batch_mtp_k(1, 0), 0);
    assert_eq!(effective_batch_mtp_k(1, 1), 1);
    assert_eq!(effective_batch_mtp_k(1, 3), 3);
    assert_eq!(effective_batch_mtp_k(1, 5), 3);
    assert_eq!(effective_batch_mtp_k(2, 3), 0);
    assert_eq!(effective_batch_mtp_k(4, 3), 0);
    assert_eq!(effective_batch_mtp_k(8, 3), 0);
    assert_eq!(effective_batch_mtp_k(4, 0), 0);
    assert_eq!(super::super::MAX_DECODE_BATCH, 16);
}

#[test]
fn adaptive_batch_mtp_tiers_by_grammar_and_rolling_acceptance() {
    assert_eq!(slot_batch_mtp_k(false, 0, None, 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.90), 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.70), 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.40), 0, 3), 0);
    assert_eq!(slot_batch_mtp_k(true, 0, None, 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.88), 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.50), 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.34), 0, 3), 0);
    assert_eq!(slot_batch_mtp_k(true, 8, None, 0, 3), 0);
    // Short burst of 3 consecutive 0/3 rejections after a 94% run must not kill MTP.
    let mut st = crate::qwen4::MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 3);
    }
    for _ in 0..3 {
        st.record_step(3, 0);
    }
    assert!(slot_batch_mtp_k(true, st.draft_steps, st.rolling_accept_rate(), st.undrafted_tokens, 3) >= 2);
}

/// A backed-off batched slot (`K = 0` after a rejecting warmup) probes one token again every
/// `MTP_REPROBE_INTERVAL` undrafted tokens, and accepted probes bring drafting back.
#[test]
fn adaptive_batch_mtp_reprobes_after_backoff() {
    use crate::mtp::MTP_REPROBE_INTERVAL;
    for grammar in [false, true] {
        let mut st = crate::qwen4::MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(2, 0);
        }
        let k = |st: &crate::qwen4::MtpRequestStats| slot_batch_mtp_k(grammar, st.draft_steps, st.rolling_accept_rate(), st.undrafted_tokens, 3);
        assert_eq!(k(&st), 0, "backed off after a rejecting warmup (grammar={grammar})");
        for _ in 0..MTP_REPROBE_INTERVAL - 1 {
            st.note_undrafted_token();
            assert_eq!(k(&st), 0, "no probe before {MTP_REPROBE_INTERVAL} undrafted tokens");
        }
        st.note_undrafted_token();
        assert_eq!(k(&st), 1, "one-token probe after {MTP_REPROBE_INTERVAL} undrafted tokens (grammar={grammar})");
        // a rejected probe backs off again for another interval
        st.record_step(1, 0);
        assert_eq!(k(&st), 0);
        let (mut probes, mut drafted_tail) = (0, 0);
        for i in 0..(16 * MTP_REPROBE_INTERVAL) {
            match k(&st) {
                0 => st.note_undrafted_token(),
                d => {
                    probes += 1;
                    drafted_tail += usize::from(i >= 15 * MTP_REPROBE_INTERVAL);
                    st.record_step(d, d);
                }
            }
        }
        assert!(probes >= 2, "must keep probing (grammar={grammar})");
        assert!(k(&st) >= 1, "accepted probes must bring drafting back (grammar={grammar}): {st:?}");
        assert!(drafted_tail > 2, "recovered slot drafts every step again (grammar={grammar})");
    }
}

#[test]
fn slot_batch_mtp_k_ewma_enforces_ctx_concurrency_and_nan_caps() {
    use crate::mtp::DEFAULT_MTP_MIN_ACCEPT;

    let mut st = crate::mtp::MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 3);
    }
    // Healthy slot at B=2, short ctx -> 3.
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 2048, 2), 3);
    // High concurrency caps k down (B=4 -> <=2, B=8 -> <=1, B=9 -> 0).
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 2048, 4), 2);
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 2048, 8), 1);
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 2048, 9), 0);
    // Long context caps k down (>=64k -> <=2, >=128k -> <=1).
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 65_536, 2), 2);
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 131_072, 2), 1);
    // NaN fails closed to 0 until reprobe interval.
    st.depth_accept_ema[1] = Some(f32::NAN);
    assert_eq!(slot_batch_mtp_k_ewma(&mut st, 3, DEFAULT_MTP_MIN_ACCEPT, 2048, 2), 0);
}

#[test]
fn slot_batch_mtp_k_ewma_honors_warmup_and_nonzero_reprobes() {
    use crate::mtp::{DEFAULT_MTP_MIN_ACCEPT, MTP_REPROBE_INTERVAL, MTP_WARMUP_STEPS};

    // 1. Two short-context non-grammar slots configured at K=3 must NOT drop to K=0 after 4
    // rejected verifies while EWMA is still in its 16-verify warmup.
    let mut warmup_st = crate::mtp::MtpRequestStats::default();
    for step in 0..MTP_WARMUP_STEPS {
        assert_eq!(
            slot_batch_mtp_k_ewma(&mut warmup_st, 3, DEFAULT_MTP_MIN_ACCEPT, 1024, 2),
            3,
            "batched EWMA warmup step {step} must keep cap=3 even after rejected verifies"
        );
        warmup_st.record_step(3, 0);
    }
    // After 16 rejected warmup steps, EWMA backs off to 0 cleanly.
    assert_eq!(slot_batch_mtp_k_ewma(&mut warmup_st, 3, DEFAULT_MTP_MIN_ACCEPT, 1024, 2), 0);

    // 2. A slot tapered from K=3 to K=2 (rolling accept ~0.67 < legacy 0.85) must still receive
    // its scheduled K+1=3 reprobe every MTP_REPROBE_INTERVAL steps without being clamped to 2.
    let mut reprobe_st = crate::mtp::MtpRequestStats::default();
    for _ in 0..MTP_WARMUP_STEPS {
        reprobe_st.record_step(3, 2); // d=0,1 accept; d=2 rejects -> ema[2] = 0.0
        let _ = slot_batch_mtp_k_ewma(&mut reprobe_st, 3, DEFAULT_MTP_MIN_ACCEPT, 1024, 2);
    }
    // Step down 3 -> 2 at step 16.
    assert_eq!(slot_batch_mtp_k_ewma(&mut reprobe_st, 3, DEFAULT_MTP_MIN_ACCEPT, 1024, 2), 2);
    let mut saw_k3_reprobe = false;
    for _ in 0..(MTP_REPROBE_INTERVAL + 2) {
        let k = slot_batch_mtp_k_ewma(&mut reprobe_st, 3, DEFAULT_MTP_MIN_ACCEPT, 1024, 2);
        if k == 3 {
            saw_k3_reprobe = true;
            break;
        }
        reprobe_st.record_step(k, k);
    }
    assert!(saw_k3_reprobe, "batched EWMA must deliver scheduled K+1=3 reprobe without legacy clamp");
}
