use super::*;

#[test]
fn adaptive_single_mtp_k_warmup_and_backoff() {
    assert_eq!(adaptive_single_mtp_k(0, None, 0, 3), 3);
    assert_eq!(adaptive_single_mtp_k(15, Some(0.05), 0, 3), 3);
    assert_eq!(adaptive_single_mtp_k(16, Some(0.60), 0, 3), 3);
    assert_eq!(adaptive_single_mtp_k(16, Some(0.30), 0, 3), 2);
    assert_eq!(adaptive_single_mtp_k(16, Some(0.15), 0, 3), 1);
    assert_eq!(adaptive_single_mtp_k(16, Some(0.05), 0, 3), 0);
    assert_eq!(adaptive_single_mtp_k(20, Some(0.90), 0, 0), 0);
}

/// A backed-off request probes again and recovers once its drafts are accepted.
#[test]
fn adaptive_single_mtp_k_reprobes_after_backoff() {
    let mut st = MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 0);
    }
    assert_eq!(st.adaptive_k(3), 0, "backed off after a rejecting warmup");
    let mut probes = 0;
    for _ in 0..(8 * MTP_REPROBE_INTERVAL) {
        match st.adaptive_k(3) {
            0 => st.note_undrafted_token(),
            k => {
                probes += 1;
                st.record_step(k, k);
            }
        }
    }
    assert!(probes > 0, "must probe again after {MTP_REPROBE_INTERVAL} undrafted tokens");
    assert!(st.adaptive_k(3) >= 1, "accepted probes must bring drafting back: {st:?}");
}

#[test]
fn mtp_request_stats_mean_accept_len_and_suffix() {
    let mut st = MtpRequestStats::default();
    assert_eq!(st.mean_accept_len(), None);
    assert!(st.log_suffix().is_empty());
    for _ in 0..4 {
        st.record_step(3, 2);
    }
    st.forced_tokens = 5;
    assert!((st.mean_accept_len().unwrap() - 3.0).abs() < 1e-6);
    let s = st.log_suffix();
    assert!(s.contains("mtp=8/12 (66.7%, steps=4, forced=5)"));
    assert!(s.contains("avg_len=3.00"));
}

#[test]
fn adaptive_single_mtp_k_with_min_accept_thresholds_and_reprobe() {
    // Warmup (< 16 steps) always keeps configured_k regardless of min_accept.
    for min_accept in [0.0f32, DEFAULT_MTP_MIN_ACCEPT, 0.50, 1.0] {
        assert_eq!(adaptive_single_mtp_k_with_min_accept(0, None, 0, 3, min_accept), 3);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(15, Some(0.0), 0, 3, min_accept), 3);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(20, Some(1.0), 0, 0, min_accept), 0);
    }

    // min_accept = 0.0: never pauses for any finite non-negative rate; keeps existing ladder.
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.0), 0, 3, 0.0), 1);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.24), 0, 3, 0.0), 1);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.25), 0, 3, 0.0), 2);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.45), 0, 3, 0.0), 3);

    // NaN rate or NaN threshold fails closed to periodic reprobe.
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(f32::NAN), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 0);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(f32::NAN), MTP_REPROBE_INTERVAL, 3, DEFAULT_MTP_MIN_ACCEPT), 1);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.80), 0, 3, f32::NAN), 0);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.80), MTP_REPROBE_INTERVAL, 3, f32::NAN), 1);

    // min_accept = 0.12 (DEFAULT_MTP_MIN_ACCEPT): exact equivalence with adaptive_single_mtp_k.
    for r in [None, Some(0.0), Some(0.119), Some(0.12), Some(0.249), Some(0.25), Some(0.449), Some(0.45), Some(1.0), Some(f32::NAN)] {
        for undrafted in [0, MTP_REPROBE_INTERVAL - 1, MTP_REPROBE_INTERVAL] {
            assert_eq!(
                adaptive_single_mtp_k(16, r, undrafted, 3),
                adaptive_single_mtp_k_with_min_accept(16, r, undrafted, 3, DEFAULT_MTP_MIN_ACCEPT)
            );
        }
    }
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.119), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 0);
    assert_eq!(
        adaptive_single_mtp_k_with_min_accept(16, Some(0.119), MTP_REPROBE_INTERVAL - 1, 3, DEFAULT_MTP_MIN_ACCEPT),
        0
    );
    assert_eq!(
        adaptive_single_mtp_k_with_min_accept(16, Some(0.119), MTP_REPROBE_INTERVAL, 3, DEFAULT_MTP_MIN_ACCEPT),
        1
    );
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.12), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 1);

    // min_accept = 0.50: pauses below 0.50 (even above 0.45), full k at >= 0.50, reprobe preserved.
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.49), 0, 3, 0.50), 0);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.49), MTP_REPROBE_INTERVAL, 3, 0.50), 1);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.50), 0, 3, 0.50), 3);

    // min_accept = 1.0: pauses below 1.0, full k at 1.0, periodic reprobe preserved.
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.99), 0, 3, 1.0), 0);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.99), MTP_REPROBE_INTERVAL, 3, 1.0), 1);
    assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(1.0), 0, 3, 1.0), 3);

    // MtpRequestStats::adaptive_k_with_min_accept backs off at 0.50 and recovers via reprobing.
    let mut st = MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 1); // 0.333 < 0.50
    }
    assert_eq!(st.adaptive_k_with_min_accept(3, 0.50), 0);
    let mut probes = 0usize;
    for _ in 0..(12 * MTP_REPROBE_INTERVAL) {
        match st.adaptive_k_with_min_accept(3, 0.50) {
            0 => st.note_undrafted_token(),
            k => {
                probes += 1;
                st.record_step(k, k);
            }
        }
    }
    assert!(probes > 0, "periodic reprobe must fire at min_accept = 0.50");
    assert_eq!(st.adaptive_k_with_min_accept(3, 0.50), 3, "accepted probes must recover drafting");
}

#[test]
fn depth_accept_ema_right_censored_updates() {
    assert_eq!(DEPTH_EMA_ALPHA, 0.125);
    let mut st = MtpRequestStats::default();
    assert_eq!(st.depth_accept_ema, [None; 8]);

    // Step 1: proposed=4, accepted=1 -> d=0 observes 1.0, d=1 observes 0.0, d=2..4 censored.
    st.record_step(4, 1);
    assert_eq!(st.depth_accept_ema, [Some(1.0), Some(0.0), None, None, None, None, None, None]);
    assert_eq!(st.depth_observations, [1, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(st.depth_accepted, [1, 0, 0, 0, 0, 0, 0, 0]);

    // Step 2: proposed=4, accepted=0 -> d=0 observes 0.0 (0.875 * 1.0 = 0.875 exact), d=1..4 censored!
    st.record_step(4, 0);
    assert_eq!(st.depth_accept_ema[0], Some(0.875));
    assert_eq!(st.depth_accept_ema[1], Some(0.0), "d=1 must stay censored when accepted=0");
    assert_eq!(st.depth_accept_ema[2], None);
    assert_eq!(st.depth_accept_ema[3], None);
    assert_eq!(st.depth_observations, [2, 1, 0, 0, 0, 0, 0, 0]);

    // Step 3: proposed=4, accepted=4 -> d=0..4 all observe 1.0.
    st.record_step(4, 4);
    assert_eq!(st.depth_accept_ema[0], Some(0.125 + 0.875 * 0.875));
    assert_eq!(st.depth_accept_ema[1], Some(0.125));
    assert_eq!(st.depth_accept_ema[2], Some(1.0));
    assert_eq!(st.depth_accept_ema[3], Some(1.0));
    assert_eq!(st.depth_observations, [3, 2, 1, 1, 0, 0, 0, 0]);

    // Step 4: proposed=6, accepted=5 (depths 5 and 6 are reached).
    st.record_step(6, 5);
    assert_eq!(st.depth_observations, [4, 3, 2, 2, 1, 1, 0, 0]);
}

#[test]
fn effective_depth_ewma_warmup_hysteresis_dwell_and_taper() {
    let mut st = MtpRequestStats::default();
    let floor = 0.50f32;
    let min_acc = 0.0f32; // isolate depth_floor tapering from aggregate min_accept

    // 1. 16-step warmup stays at configured_k=4 even when depth 3 fails.
    for i in 0..15 {
        st.record_step(4, 4);
        assert_eq!(
            st.effective_depth_ewma(4, min_acc, floor, 1024, 1),
            4,
            "warmup step {i} must stay at 4"
        );
    }
    st.record_step(4, 4);
    assert_eq!(st.effective_depth_ewma(4, min_acc, floor, 1024, 1), 4);

    // 2. Drive depth 3 below floor=0.50: 1.0 * 0.875^6 = 0.4488 < 0.50 on the 6th reject.
    // Must stay at 4 until 8 consecutive reached updates are below 0.50!
    let mut below_count = 0usize;
    let mut stepped_at = None;
    for step in 0..20 {
        st.record_step(4, 3); // d=0,1,2 -> 1.0, d=3 -> 0.0
        let ema3 = st.depth_accept_ema[3].unwrap();
        if ema3 < floor {
            below_count += 1;
        }
        let k = st.effective_depth_ewma(4, min_acc, floor, 1024, 1);
        if below_count < MTP_HYSTERESIS_UPDATES as usize {
            assert_eq!(k, 4, "must hold 4 before 8 below-floor updates (below={below_count}, step={step})");
        } else if stepped_at.is_none() {
            assert_eq!(k, 3, "must taper 4 -> 3 on 8th below-floor update");
            stepped_at = Some(step);
            break;
        }
    }
    assert!(stepped_at.is_some(), "must have tapered 4 -> 3");

    // 3. 32-step dwell: immediately make depth 2 fail every step. Depth MUST hold at 3 for
    // 32 steps before stepping down 3 -> 2!
    for step in 1..MTP_DWELL_STEPS {
        st.record_step(3, 2);
        let k = st.effective_depth_ewma(4, min_acc, floor, 1024, 1);
        assert_eq!(k, 3, "must dwell at 3 during step {step}/{MTP_DWELL_STEPS}");
    }
    st.record_step(3, 2);
    assert_eq!(
        st.effective_depth_ewma(4, min_acc, floor, 1024, 1),
        2,
        "after 32-step dwell with >=8 below-floor updates at d=2, must taper 3 -> 2"
    );

    // 4. Continue tapering 2 -> 1 -> 0 across successive 32-step dwells.
    for (from_k, to_k) in [(2usize, 1usize), (1, 0)] {
        for _ in 1..MTP_DWELL_STEPS {
            st.record_step(from_k, from_k - 1);
            assert_eq!(st.effective_depth_ewma(4, min_acc, floor, 1024, 1), from_k);
        }
        st.record_step(from_k, from_k - 1);
        assert_eq!(st.effective_depth_ewma(4, min_acc, floor, 1024, 1), to_k);
    }

    // 5. Right-censored earlier-depth collapse: at k=4, if depth 1 collapses while depths 2 & 3
    // are right-censored, it still tapers cleanly down rather than getting stuck at 4.
    let mut rc = MtpRequestStats::default();
    for _ in 0..16 {
        rc.record_step(4, 4);
        assert_eq!(rc.effective_depth_ewma(4, min_acc, floor, 1024, 1), 4);
    }
    let mut tapered = false;
    for _ in 0..24 {
        rc.record_step(4, 1); // d=1 fails, d=2 and d=3 are right-censored!
        assert_eq!(rc.depth_observations[3], 16, "d=3 must stay right-censored");
        if rc.effective_depth_ewma(4, min_acc, floor, 1024, 1) == 3 {
            tapered = true;
            break;
        }
    }
    assert!(tapered, "earlier-depth collapse must taper even when deeper depths are censored");
}

#[test]
fn effective_depth_ewma_reprobe_from_zero_and_nonzero() {
    // Part A: Reprobe from k = 0 every 32 undrafted tokens and recover to k >= 1.
    let mut st = MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 0);
        let _ = st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1);
    }
    assert_eq!(st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1), 0);

    for u in 1..MTP_REPROBE_INTERVAL {
        st.note_undrafted_token();
        assert_eq!(
            st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1),
            0,
            "no reprobe before {MTP_REPROBE_INTERVAL} undrafted tokens (u={u})"
        );
    }
    st.note_undrafted_token();
    assert_eq!(
        st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1),
        1,
        "must reprobe k=1 from k=0 at undrafted_tokens == {MTP_REPROBE_INTERVAL}"
    );
    // Feed accepted probes until depth 0 crosses depth_floor * 1.15 for 8 updates and promotes 0 -> 1.
    let mut probes = 0usize;
    let mut recovered = false;
    for _ in 0..(16 * MTP_REPROBE_INTERVAL) {
        match st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1) {
            0 => st.note_undrafted_token(),
            k => {
                probes += 1;
                st.record_step(k, k);
                if st.undrafted_tokens == 0
                    && st.effective_depth_ewma(3, DEFAULT_MTP_MIN_ACCEPT, 0.35, 1024, 1) >= 1
                {
                    recovered = true;
                    break;
                }
            }
        }
    }
    assert!(probes >= 8, "reprobes must accumulate above-floor streak (probes={probes})");
    assert!(recovered, "accepted reprobes from k=0 must restore persistent drafting k>=1");

    // Part B: Reprobe from k = 2 < cap = 4 every 32 steps and promote 2 -> 3 after 8 updates > 1.15x floor.
    let mut up = MtpRequestStats::default();
    let floor = 0.50f32;
    for _ in 0..16 {
        up.record_step(3, 2); // d=2 observes 0.0 during warmup -> ema[2] = 0.0
        let _ = up.effective_depth_ewma(3, 0.0, floor, 1024, 1);
    }
    // Step down 3 -> 2.
    assert_eq!(up.effective_depth_ewma(3, 0.0, floor, 1024, 1), 2);
    let mut reprobes_at_3 = 0usize;
    let mut promoted_to_3 = false;
    for _ in 0..(20 * MTP_REPROBE_INTERVAL) {
        let k = up.effective_depth_ewma(3, 0.0, floor, 1024, 1);
        if k == 3 {
            reprobes_at_3 += 1;
        }
        up.record_step(k, k); // accept everything proposed!
        if k == 3 && up.effective_depth_ewma(3, 0.0, floor, 1024, 1) == 3 {
            // Persistent k=3 (not just a single-step reprobe) on the very next step!
            promoted_to_3 = true;
            break;
        }
    }
    assert!(reprobes_at_3 >= 8, "must reprobe depth 3 periodically (got {reprobes_at_3})");
    assert!(promoted_to_3, "accepted reprobes above depth_floor * 1.15 must promote 2 -> 3");
}

#[test]
fn effective_depth_ewma_nan_guard() {
    for case in 0..4 {
        let mut st = MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(3, 3);
        }
        let (min_acc, floor) = match case {
            0 => (f32::NAN, 0.25),
            1 => (0.12, f32::NAN),
            2 => {
                st.rolling_accept_ema = Some(f32::NAN);
                (0.12, 0.25)
            }
            _ => {
                st.depth_accept_ema[2] = Some(f32::NAN);
                (0.12, 0.25)
            }
        };
        assert_eq!(
            st.effective_depth_ewma(3, min_acc, floor, 1024, 1),
            0,
            "NaN case {case} must fail closed to 0"
        );
        for _ in 0..MTP_REPROBE_INTERVAL - 1 {
            st.note_undrafted_token();
            assert_eq!(st.effective_depth_ewma(3, min_acc, floor, 1024, 1), 0);
        }
        st.note_undrafted_token();
        assert_eq!(
            st.effective_depth_ewma(3, min_acc, floor, 1024, 1),
            1,
            "NaN case {case} must reprobe 1 at undrafted_tokens == {MTP_REPROBE_INTERVAL}"
        );
    }
}

#[test]
fn effective_depth_ewma_ctx_and_concurrency_caps() {
    // Hard cap k <= 4 even when configured_k > 4.
    assert_eq!(ewma_depth_cap(0, 1024, 1), 0);
    assert_eq!(ewma_depth_cap(8, 1024, 1), 4);
    assert_eq!(ewma_depth_cap(3, 1024, 1), 3);

    // Context-length tapering.
    assert_eq!(ewma_depth_cap(4, 32_767, 1), 4);
    assert_eq!(ewma_depth_cap(4, 32_768, 1), 3);
    assert_eq!(ewma_depth_cap(4, 65_536, 1), 2);
    assert_eq!(ewma_depth_cap(4, 131_072, 1), 1);

    // Concurrency tapering.
    assert_eq!(ewma_depth_cap(4, 1024, 1), 4);
    assert_eq!(ewma_depth_cap(4, 1024, 2), 3);
    assert_eq!(ewma_depth_cap(4, 1024, 4), 2);
    assert_eq!(ewma_depth_cap(4, 1024, 8), 1);
    assert_eq!(ewma_depth_cap(4, 1024, 9), 0);

    // Enforced inside effective_depth_ewma even during warmup and healthy runs.
    let mut st = MtpRequestStats::default();
    assert_eq!(st.effective_depth_ewma(8, 0.12, 0.25, 1024, 1), 4);
    assert_eq!(st.effective_depth_ewma(4, 0.12, 0.25, 65_536, 1), 2);
    assert_eq!(st.effective_depth_ewma(4, 0.12, 0.25, 1024, 4), 2);
    assert_eq!(st.effective_depth_ewma(4, 0.12, 0.25, 1024, 10), 0);
}

#[test]
fn speculative_depth_tapers_at_context_boundaries_and_recovers_after_step_aside() {
    for (ctx, k) in [(32767, 8), (32768, 3), (65535, 3), (65536, 2), (131071, 2), (131072, 1)] {
        assert_eq!(bounded_depth_cap(8, ctx, 1, 131072, 2), k);
    }
    for (slots, k) in [(1, 8), (2, 3), (3, 2), (4, 2), (5, 1)] {
        assert_eq!(bounded_depth_cap(8, 32767, slots, 131072, 8), k);
    }
    for (ctx, k) in [(32767, 4), (32768, 3), (65536, 2), (131072, 1)] {
        assert_eq!(bounded_depth_cap(4, ctx, 1, 131072, 2), k);
    }
    assert_eq!(bounded_depth_cap(8, 131073, 1, 131072, 2), 0);
    assert_eq!(bounded_depth_cap(8, 65536, 3, 131072, 2), 0);
    assert_eq!(bounded_depth_cap(8, 65536, 2, 131072, 2), 2);
    assert_eq!(bounded_depth_cap(8, 0, 1, 0, 2), 0);
}
