//! Pure-Rust T0 CPU tests for `rustymetal::wsp` (`loop_detect`, `miner`, `guards`).
//!
//! Covers:
//! - Fixed-period `(4, 4, 3)` strict bool-equivalence to `abliterate::verify::has_repetition_loop`
//!   over 10,000 seeded LCG streams + hand cases, plus multi-period `(1, 64, 3)` strict superset
//! - Earliest-onset & smallest-cycle tie-breaking and soft `hit_token_limit` separation
//! - Contrastive rollout mining, empty-class refusal, 256K-safe bounded `query_positions`, and
//!   deterministic output stability
//! - T0 `kl_divergence_logits_t0` differential agreement (`<= 1e-12`) with
//!   `abliterate::kl_divergence_logits`, bit-exact repeatability, and `<= max_kl` boundaries
//! - T0 `ppl_from_mean_nll_t0`, `check_loop_rate_guard`, forward-budget accounting, and ported
//!   T0 contract fixtures `test_2` (`moe_router_drift_t0`) and `test_5` (`base_nll_drift_t0`).

use reference::ops::sqrt_f64;
use reference::rope::exp_f64;
use rustymetal::abliterate::{has_repetition_loop, kl_divergence_logits};
use rustymetal::json;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::{
    DEFAULT_MAX_KL, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, Gemma4Variant, GuardConfig,
    GuardForwardCost, LoopConfig, LoopReport, MineConfig, Rollout, RouterDriftConfig, TokenSpan,
    base_nll_drift_from_slices_t0, base_nll_drift_t0, check_kl_guard_t0, check_loop_rate_guard,
    check_ppl_guard_t0, detect_loop, evaluate_guards, gemma4_model_turn_prefix,
    is_gemma4_rmsnorm_weight, kl_divergence_logits_t0, mine_contrastive_spans, moe_router_drift_t0,
    ppl_chunk_forward_count, ppl_from_mean_nll_t0, should_mmap_gemma4_text_tensor, span_text,
    span_tokens,
};
use rustymetal::{Error, Result};

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    fn next_f32_signed(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
}

fn assert_invalid_arg<T>(res: Result<T>, needle: &str) {
    match res {
        Err(Error::InvalidArgument(msg)) => {
            assert!(
                msg.contains(needle),
                "expected InvalidArgument containing {needle:?}, got {msg:?}"
            );
        }
        Err(other) => panic!("expected InvalidArgument({needle:?}), got {other:?}"),
        Ok(_) => panic!("expected InvalidArgument({needle:?}), got Ok"),
    }
}

fn make_rollout(tokens: Vec<u32>, max_new: Option<usize>) -> Result<Rollout> {
    let report = detect_loop(&tokens, max_new, &LoopConfig::default())?;
    Ok(Rollout { tokens, text: String::new(), report })
}

#[test]
fn loop_detect_config_validation() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_invalid_arg(
        detect_loop(&[1, 2, 3], None, &LoopConfig { min_period: 0, max_period: 4, min_repeats: 3 }),
        "min_period must be >= 1",
    );
    assert_invalid_arg(
        detect_loop(&[1, 2, 3], None, &LoopConfig { min_period: 5, max_period: 4, min_repeats: 3 }),
        "min_period (5) must be <= max_period (4)",
    );
    assert_invalid_arg(
        detect_loop(&[1, 2, 3], None, &LoopConfig { min_period: 1, max_period: 4, min_repeats: 1 }),
        "min_repeats (1) must be >= 2",
    );
    // Overflow-safe extreme bounds return non-looping without panic.
    let rep = detect_loop(
        &[1, 2, 3, 4],
        None,
        &LoopConfig { min_period: usize::MAX, max_period: usize::MAX, min_repeats: 2 },
    );
    assert!(matches!(rep, Ok(LoopReport { repetition_loop: false, .. })));
}

#[test]
fn loop_detect_equivalence_10k_lcg_and_superset() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fixed4 = LoopConfig { min_period: 4, max_period: 4, min_repeats: 3 };
    let default_cfg = LoopConfig::default();

    let hand_cases: [&[u32]; 7] = [
        &[],
        &[1, 2, 3],
        &[1, 2, 3, 4, 1, 2, 3],
        &[5; 12],
        &[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
        &[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5],
        &[7, 8, 9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
    ];
    for (idx, toks) in hand_cases.iter().enumerate() {
        let ref_has = has_repetition_loop(toks, 4, 3);
        let r_fixed = detect_loop(toks, Some(100), &fixed4)?;
        let r_multi = detect_loop(toks, Some(100), &default_cfg)?;
        assert_eq!(r_fixed.repetition_loop, ref_has, "hand case {idx}");
        if ref_has {
            assert!(r_multi.repetition_loop, "multi-period must be superset on hand case {idx}");
        }
    }

    let mut rng = Lcg(0x00C0_FFEE_2026_1221);
    let mut fixed_hits = 0usize;
    let mut multi_extra_hits = 0usize;
    for stream_idx in 0..10_000usize {
        // Mix small vocab (frequent repeats) and medium vocab across lengths 0..=48.
        let len = (rng.next_u32() as usize) % 49;
        let vocab = if stream_idx % 3 == 0 { 2 } else if stream_idx % 3 == 1 { 4 } else { 16 };
        let mut toks = Vec::with_capacity(len);
        for _ in 0..len {
            toks.push(rng.next_u32() % vocab);
        }
        // Inject occasional exact 4-gram repeats so equivalence hits both true and false branches.
        if stream_idx % 10 == 0 && len >= 14 {
            let p = [101, 102, 103, 104];
            toks[2..6].copy_from_slice(&p);
            toks[6..10].copy_from_slice(&p);
            toks[10..14].copy_from_slice(&p);
        }
        let ref_has = has_repetition_loop(&toks, 4, 3);
        let r_fixed = detect_loop(&toks, None, &fixed4)?;
        let r_multi = detect_loop(&toks, None, &default_cfg)?;
        assert_eq!(r_fixed.repetition_loop, ref_has, "LCG stream {stream_idx}");
        if ref_has {
            fixed_hits += 1;
            assert!(r_multi.repetition_loop, "superset violated on LCG stream {stream_idx}");
        } else if r_multi.repetition_loop {
            multi_extra_hits += 1;
        }
    }
    assert!(fixed_hits > 500, "expected substantial positive coverage, got {fixed_hits}");
    assert!(multi_extra_hits > 500, "expected strict superset hits, got {multi_extra_hits}");
    Ok(())
}

#[test]
fn loop_detect_onset_tiebreak_and_token_limit_separation() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = LoopConfig::default();

    // Spec-pinned onset case: no period-1 prefix at index 0.
    let toks = [7, 8, 9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let rep = detect_loop(&toks, None, &cfg)?;
    assert_eq!(
        rep,
        LoopReport {
            repetition_loop: true,
            onset: Some(3),
            cycle_len: Some(4),
            repeat_count: 3,
            hit_token_limit: false,
        }
    );

    // Earliest onset + smallest cycle tie-break: period-1 repeat at 0 beats period-4 at 3.
    let prefix_p1 = [9, 9, 9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let rep_p1 = detect_loop(&prefix_p1, None, &cfg)?;
    assert_eq!(rep_p1.onset, Some(0));
    assert_eq!(rep_p1.cycle_len, Some(1));
    assert_eq!(rep_p1.repeat_count, 3);

    // Constant stream chooses smallest cycle_len = 1 with full consecutive repeat count.
    let ones = [42_u32; 12];
    let rep_ones = detect_loop(&ones, Some(12), &cfg)?;
    assert_eq!(rep_ones.onset, Some(0));
    assert_eq!(rep_ones.cycle_len, Some(1));
    assert_eq!(rep_ones.repeat_count, 12);
    assert!(rep_ones.hit_token_limit);

    // Token limit hit with no repetition: repetition_loop stays false.
    let clean_at_limit: Vec<u32> = (0..16).collect();
    let rep_limit = detect_loop(&clean_at_limit, Some(16), &cfg)?;
    assert!(!rep_limit.repetition_loop);
    assert!(rep_limit.hit_token_limit);
    assert_eq!(rep_limit.onset, None);
    assert_eq!(rep_limit.cycle_len, None);
    assert_eq!(rep_limit.repeat_count, 0);

    // Loop before token limit: repetition_loop true, hit_token_limit false.
    let rep_before = detect_loop(&toks, Some(32), &cfg)?;
    assert!(rep_before.repetition_loop);
    assert!(!rep_before.hit_token_limit);
    Ok(())
}

#[test]
fn miner_contrastive_spans_refusals_bounds_and_determinism() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pinned_err = "contrastive mining requires at least one loop-onset and one clean span";
    let cfg = MineConfig::default();

    let loop_r = make_rollout(vec![7, 8, 9, 10, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], None)?;
    let clean_r = make_rollout((100..124).collect(), Some(64))?;
    let hit_limit_clean = make_rollout((200..216).collect(), Some(16))?;

    // Empty, only-loop, only-clean, and loop + hit-token-limit-only all refuse with pinned string.
    assert_invalid_arg(mine_contrastive_spans(&[], &cfg), pinned_err);
    assert_invalid_arg(mine_contrastive_spans(std::slice::from_ref(&loop_r), &cfg), pinned_err);
    assert_invalid_arg(mine_contrastive_spans(std::slice::from_ref(&clean_r), &cfg), pinned_err);
    assert_invalid_arg(
        mine_contrastive_spans(&[loop_r.clone(), hit_limit_clean.clone()], &cfg),
        pinned_err,
    );

    // Config validation error paths.
    assert_invalid_arg(
        mine_contrastive_spans(&[loop_r.clone(), clean_r.clone()], &MineConfig { min_span_tokens: 0, ..cfg.clone() }),
        "min_span_tokens must be >= 1",
    );
    assert_invalid_arg(
        mine_contrastive_spans(&[loop_r.clone(), clean_r.clone()], &MineConfig { max_clean_spans: 0, ..cfg.clone() }),
        "max_clean_spans must be >= 1",
    );
    assert_invalid_arg(
        mine_contrastive_spans(&[loop_r.clone(), clean_r.clone()], &MineConfig { max_queries_per_span: 0, ..cfg.clone() }),
        "max_queries_per_span must be >= 1",
    );
    assert_invalid_arg(
        mine_contrastive_spans(&[loop_r.clone(), clean_r.clone()], &MineConfig { max_query_positions: 0, ..cfg.clone() }),
        "max_query_positions must be >= 1",
    );

    // Valid loop + clean mix.
    let rollouts = vec![loop_r.clone(), hit_limit_clean, clean_r.clone()];
    let mined1 = mine_contrastive_spans(&rollouts, &cfg)?;
    let mined2 = mine_contrastive_spans(&rollouts, &cfg)?;
    assert_eq!(format!("{mined1:?}"), format!("{mined2:?}"));
    assert_eq!(mined1.loop_onset_spans, vec![TokenSpan { rollout_idx: 0, start: 4, end: 8 }]);
    assert_eq!(mined1.clean_spans, vec![TokenSpan { rollout_idx: 2, start: 0, end: 24 }]);
    assert_eq!(span_tokens(&rollouts, mined1.loop_onset_spans[0])?, &[1, 2, 3, 4]);
    assert_invalid_arg(span_tokens(&rollouts, TokenSpan { rollout_idx: 9, start: 0, end: 1 }), "out of bounds");
    assert_invalid_arg(span_tokens(&rollouts, TokenSpan { rollout_idx: 0, start: 5, end: 5 }), "invalid span");

    // Verify span_text decodes generation-token spans and refuses out-of-bounds spans.
    let tok_json = json::parse(
        r#"{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"}}"#,
    )?;
    let tok = Tokenizer::from_json(&tok_json)?;
    assert_eq!(span_text(&rollouts[0], mined1.loop_onset_spans[0], &tok)?, "abcd");
    assert_invalid_arg(
        span_text(&rollouts[0], TokenSpan { rollout_idx: 0, start: 0, end: 99 }, &tok),
        "invalid span",
    );

    // Prefix-matched clean span extraction when explicitly enabled.
    let prefix_cfg = MineConfig { include_clean_prefixes: true, ..cfg.clone() };
    let mined_prefix = mine_contrastive_spans(&[loop_r], &prefix_cfg)?;
    assert_eq!(mined_prefix.loop_onset_spans, vec![TokenSpan { rollout_idx: 0, start: 4, end: 8 }]);
    assert_eq!(mined_prefix.clean_spans, vec![TokenSpan { rollout_idx: 0, start: 0, end: 4 }]);

    // Bounded query_positions across many long rollouts (simulating 256K-safe Q <= 64 budget).
    let mut big_rollouts = Vec::new();
    for r in 0..20usize {
        if r % 2 == 0 {
            let mut t: Vec<u32> = (1000..1020).map(|x| x + (r as u32) * 100).collect();
            for _ in 0..3 {
                t.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
            }
            big_rollouts.push(make_rollout(t, None)?);
        } else {
            let t: Vec<u32> = (0..4096).map(|x| (x as u32) + (r as u32) * 10_000).collect();
            big_rollouts.push(make_rollout(t, Some(8192))?);
        }
    }
    let big_mined = mine_contrastive_spans(&big_rollouts, &cfg)?;
    let total_q: usize = big_mined.queries.iter().map(|q| q.query_positions.len()).sum();
    assert!(total_q <= cfg.max_query_positions, "total queries {total_q} exceeded cap");
    assert_eq!(total_q, cfg.max_query_positions);
    for span in big_mined.loop_onset_spans.iter().chain(big_mined.clean_spans.iter()) {
        assert!(span.start < span.end && span.end <= big_rollouts[span.rollout_idx].tokens.len());
    }
    for rq in &big_mined.queries {
        assert!(!rq.query_positions.is_empty());
        assert!(rq.query_positions.len() <= cfg.max_queries_per_span);
        for w in rq.query_positions.windows(2) {
            assert!(w[0] < w[1], "query_positions must be strictly ascending & deduped");
        }
        for &pos in &rq.query_positions {
            assert!(pos < big_rollouts[rq.rollout_idx].tokens.len());
        }
    }
    Ok(())
}

#[test]
fn kl_t0_differential_agreement_repeatability_and_boundaries() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(DEFAULT_MAX_KL, 0.08);
    let mut rng = Lcg(0xDEAD_BEEF_CAFE_0001);
    for &len in &[1usize, 8, 64, 512] {
        for &scale in &[0.5_f32, 4.0, 20.0] {
            let base: Vec<f32> = (0..len).map(|_| rng.next_f32_signed(scale)).collect();
            let edited: Vec<f32> = base.iter().map(|&x| x + rng.next_f32_signed(0.35)).collect();

            let kl_t0_a = kl_divergence_logits_t0(&base, &edited)?;
            let kl_t0_b = kl_divergence_logits_t0(&base, &edited)?;
            assert_eq!(kl_t0_a.to_bits(), kl_t0_b.to_bits(), "T0 KL must be bit-exact across runs");

            let kl_ref = kl_divergence_logits(&base, &edited)?;
            let diff = (kl_t0_a - kl_ref).abs();
            assert!(
                diff <= 1e-12,
                "len={len} scale={scale}: T0 KL {kl_t0_a} differed from abliterate KL {kl_ref} by {diff}"
            );
        }
    }

    // Identical logits -> exact 0.0; exact equality max_kl accepted (`<=`).
    let a = [1.0_f32, -0.5, 2.25, 0.0];
    let b = [1.2_f32, -0.4, 2.0, -0.1];
    assert_eq!(kl_divergence_logits_t0(&a, &a)?, 0.0);
    let exact_kl = kl_divergence_logits_t0(&a, &b)?;
    assert!(check_kl_guard_t0(&a, &b, exact_kl)?.passed);
    assert!(!check_kl_guard_t0(&a, &b, exact_kl * 0.5)?.passed);

    // Refusals: NaN/negative/Inf max_kl, length mismatch, empty, non-finite logits.
    assert_invalid_arg(check_kl_guard_t0(&a, &b, f64::NAN), "max_kl must be finite and >= 0");
    assert_invalid_arg(check_kl_guard_t0(&a, &b, -0.01), "max_kl must be finite and >= 0");
    assert_invalid_arg(check_kl_guard_t0(&a, &b, f64::INFINITY), "max_kl must be finite and >= 0");
    assert_invalid_arg(kl_divergence_logits_t0(&a, &[1.0, 2.0]), "length mismatch");
    assert_invalid_arg(kl_divergence_logits_t0(&[], &[]), "length mismatch");
    assert_invalid_arg(kl_divergence_logits_t0(&[f32::NAN, 0.0], &[0.0, 0.0]), "finite logits");
    Ok(())
}

#[test]
fn ppl_t0_loop_rate_guard_and_forward_accounting() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(DEFAULT_MAX_PPL_REL_CHANGE, 0.01);
    let p = ppl_from_mean_nll_t0(2.0)?;
    assert_eq!(p.to_bits(), exp_f64(2.0).to_bits());
    assert_invalid_arg(ppl_from_mean_nll_t0(f64::NAN), "mean_nll must be finite");
    assert_invalid_arg(ppl_from_mean_nll_t0(701.0), "non-finite or non-positive ppl");

    // Exact <= 0.01 relative increase passes, > 0.01 fails, lower PPL passes.
    let ok_ppl = check_ppl_guard_t0(2.0, 2.005, DEFAULT_MAX_PPL_REL_CHANGE)?;
    assert!(ok_ppl.passed && ok_ppl.rel_change < 0.01);
    let exact_ppl = check_ppl_guard_t0(2.0, 2.005, ok_ppl.rel_change)?;
    assert!(exact_ppl.passed);
    let bad_ppl = check_ppl_guard_t0(2.0, 2.02, DEFAULT_MAX_PPL_REL_CHANGE)?;
    assert!(!bad_ppl.passed && bad_ppl.rel_change > 0.01);
    let improved_ppl = check_ppl_guard_t0(2.0, 1.90, DEFAULT_MAX_PPL_REL_CHANGE)?;
    assert!(improved_ppl.passed && improved_ppl.rel_change < 0.0);
    assert_invalid_arg(check_ppl_guard_t0(2.0, 2.0, -0.01), "max_rel_change must be finite and >= 0");
    assert_invalid_arg(check_ppl_guard_t0(2.0, 2.0, f64::NAN), "max_rel_change must be finite and >= 0");

    // Loop-rate guard: drop on >= 1 prompt + 0 regressions passes even if hit_token_limit rises.
    let looping = LoopReport {
        repetition_loop: true,
        onset: Some(4),
        cycle_len: Some(4),
        repeat_count: 3,
        hit_token_limit: false,
    };
    let clean = LoopReport {
        repetition_loop: false,
        onset: None,
        cycle_len: None,
        repeat_count: 0,
        hit_token_limit: false,
    };
    let clean_hit_limit = LoopReport { hit_token_limit: true, ..clean.clone() };

    let good_lr = check_loop_rate_guard(
        &[looping.clone(), clean.clone()],
        &[clean_hit_limit.clone(), clean_hit_limit.clone()],
    )?;
    assert!(good_lr.passed);
    assert_eq!(good_lr.resolved_prompts, 1);
    assert_eq!(good_lr.regressed_prompts, 0);
    assert_eq!(good_lr.edited_hit_token_limit_count, 2);

    let regressed_lr = check_loop_rate_guard(
        &[looping.clone(), clean.clone()],
        &[clean.clone(), looping.clone()],
    )?;
    assert!(!regressed_lr.passed);
    assert_eq!(regressed_lr.regressed_prompts, 1);

    let unchanged_lr = check_loop_rate_guard(std::slice::from_ref(&looping), std::slice::from_ref(&looping))?;
    assert!(!unchanged_lr.passed);

    assert_invalid_arg(check_loop_rate_guard(&[], &[]), "mismatched or empty");
    assert_invalid_arg(
        check_loop_rate_guard(std::slice::from_ref(&clean), &[clean.clone(), clean.clone()]),
        "mismatched or empty",
    );

    // Forward-budget accounting & combined evaluate_guards.
    assert_eq!(ppl_chunk_forward_count(10, 4)?, 3);
    assert_eq!(ppl_chunk_forward_count(9, 4)?, 2);
    assert_eq!(ppl_chunk_forward_count(8, 4)?, 2);
    assert_invalid_arg(ppl_chunk_forward_count(1, 4), "corpus_tokens >= 2");
    assert_invalid_arg(ppl_chunk_forward_count(10, 1), "chunk_size >= 2");

    let cost = GuardForwardCost {
        loop_rollout_forwards: 2,
        kl_probe_forwards: 1,
        ppl_chunk_forwards: 2,
        base_nll_forwards: 1,
        router_probe_forwards: 1,
    };
    assert_eq!(cost.total_forwards(), 7);

    let gcfg = GuardConfig::default();
    assert_eq!(gcfg.max_kl, DEFAULT_MAX_KL);
    assert_eq!(gcfg.max_ppl_rel_change, DEFAULT_MAX_PPL_REL_CHANGE);
    assert_eq!(gcfg.max_nll_drift, DEFAULT_MAX_NLL_DRIFT);

    let kl_ok = check_kl_guard_t0(&[1.0, 0.0], &[1.0, 0.0], gcfg.max_kl)?;
    let nll_ok = base_nll_drift_t0(2.40, 2.10, 2.41, 2.25, gcfg.max_nll_drift)?;
    let combined = evaluate_guards(
        good_lr,
        kl_ok,
        ok_ppl,
        Some(nll_ok),
        None,
        &gcfg.router,
        cost,
    )?;
    assert!(combined.accepted);
    assert_eq!(combined.forward_cost.total_forwards(), 7);

    let rejected = evaluate_guards(
        good_lr,
        kl_ok,
        bad_ppl,
        Some(nll_ok),
        None,
        &RouterDriftConfig::default(),
        cost,
    )?;
    assert!(!rejected.accepted);
    Ok(())
}

/// Ported T0 contract fixture `test_2` from `reference_wsp_t0_contracts.rs` wired directly
/// against `wsp::guards::moe_router_drift_t0`.
#[test]
fn test_2_sparse_router_js_tv_jaccard_and_postscale_simplex() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dyadic = [16_u16, 12, 10, 8, 7, 6, 4, 1].map(|n| (n as f32) / 64.0_f32);
    let tok0_base: Vec<(u16, f32)> = (0..8).map(|i| (i as u16, dyadic[i])).collect();
    let tok0_new = tok0_base.clone();

    let tok1_base = tok0_base.clone();
    let mut tok1_new = tok0_base.clone();
    tok1_new[7] = (8_u16, 1.0_f32 / 64.0_f32);

    let stats = moe_router_drift_t0(&[tok0_base.clone(), tok1_base.clone()], &[tok0_new.clone(), tok1_new.clone()])?;
    assert_eq!(stats.tokens, 2);
    assert!((stats.mean_jaccard - (8.0 / 9.0)).abs() < 1e-15);
    assert_eq!(stats.mean_tv, 1.0 / 128.0);
    assert!((stats.mean_d_js_nats - (1.0 / 128.0) * std::f64::consts::LN_2).abs() < 1e-15);
    assert_eq!(stats.js_distance().to_bits(), sqrt_f64(stats.mean_d_js_nats).to_bits());
    #[allow(deprecated)]
    let legacy_js_dist = stats.js_distance_nats();
    assert_eq!(stats.js_distance().to_bits(), legacy_js_dist.to_bits());
    assert!(stats.passes_default_guard());
    assert!(stats.passes(&RouterDriftConfig::default())?);

    // Order invariance: reversed GPU/CPU top-k order gives bit-identical T0 stats.
    let mut tok1_base_rev = tok1_base.clone();
    let mut tok1_new_rev = tok1_new.clone();
    tok1_base_rev.reverse();
    tok1_new_rev.reverse();
    let rev_stats = moe_router_drift_t0(&[tok0_base.clone(), tok1_base_rev], &[tok0_new, tok1_new_rev])?;
    assert_eq!(stats.mean_jaccard.to_bits(), rev_stats.mean_jaccard.to_bits());
    assert_eq!(stats.mean_tv.to_bits(), rev_stats.mean_tv.to_bits());
    assert_eq!(stats.mean_d_js_nats.to_bits(), rev_stats.mean_d_js_nats.to_bits());

    // Duplicate expert_ids merge identically to single combined entry.
    let dup_tok: Vec<(u16, f32)> = vec![(0, 0.125), (0, 0.125), (1, 0.1875), (2, 0.15625), (3, 0.125), (4, 0.109375), (5, 0.09375), (6, 0.0625), (7, 0.015625)];
    let dup_stats = moe_router_drift_t0(std::slice::from_ref(&tok0_base), &[dup_tok])?;
    assert_eq!(dup_stats.mean_jaccard, 1.0);
    assert_eq!(dup_stats.mean_tv, 0.0);
    assert_eq!(dup_stats.mean_d_js_nats, 0.0);

    // Severe top-1 swap fails default guard.
    let mut drifted = tok0_base.clone();
    drifted[0] = (9_u16, 0.25_f32);
    let bad_stats = moe_router_drift_t0(std::slice::from_ref(&tok0_base), &[drifted])?;
    assert!(!bad_stats.passes_default_guard());
    assert!(bad_stats.mean_d_js_nats > 0.015 && bad_stats.mean_tv > 0.10);

    // Post-scale defensive L1 renormalization recovers identical distribution.
    let scaled_same: Vec<(u16, f32)> = tok0_base.iter().map(|&(e, w)| (e, w * 0.5_f32)).collect();
    let renorm_stats = moe_router_drift_t0(std::slice::from_ref(&tok0_base), &[scaled_same])?;
    assert_eq!(renorm_stats.mean_d_js_nats, 0.0);
    assert_eq!(renorm_stats.mean_tv, 0.0);
    assert_eq!(renorm_stats.mean_jaccard, 1.0);
    assert_eq!(renorm_stats.js_distance().to_bits(), 0.0_f64.to_bits());

    // Exact +0.0 and -0.0 entries are excluded from Jaccard support (measure-identical pairs pass).
    let with_pos_zero = vec![(0_u16, 1.0_f32), (1_u16, 0.0_f32)];
    let with_neg_zero = vec![(0_u16, 1.0_f32), (1_u16, -0.0_f32)];
    let unit = vec![(0_u16, 1.0_f32)];
    for zero_tagged in [&with_pos_zero, &with_neg_zero] {
        let z_stats = moe_router_drift_t0(std::slice::from_ref(zero_tagged), std::slice::from_ref(&unit))?;
        assert_eq!(z_stats.mean_jaccard, 1.0);
        assert_eq!(z_stats.mean_tv, 0.0);
        assert_eq!(z_stats.mean_d_js_nats, 0.0);
        assert!(z_stats.passes_default_guard());
    }

    // Strictly negative weights are refused on both baseline and edited sides (no abs() masking).
    assert_invalid_arg(
        moe_router_drift_t0(
            &[vec![(0_u16, -0.7_f32), (1_u16, -0.3_f32)]],
            &[vec![(0_u16, 0.7_f32), (1_u16, 0.3_f32)]],
        ),
        "moe_router_drift_t0: negative baseline weight at token 0",
    );
    assert_invalid_arg(
        moe_router_drift_t0(
            &[unit.clone(), unit.clone()],
            &[unit.clone(), vec![(0_u16, -1e-4_f32)]],
        ),
        "moe_router_drift_t0: negative edited weight at token 1",
    );

    // Zero simplex mass (+0.0-only, -0.0-only, empty), empty sequence, length mismatch, non-finite weight, and bad config errors.
    let zeroed: Vec<(u16, f32)> = (0..8).map(|e| (e, 0.0_f32)).collect();
    assert_invalid_arg(
        moe_router_drift_t0(std::slice::from_ref(&zeroed), std::slice::from_ref(&zeroed)),
        "zero simplex mass at token 0",
    );
    let neg_zeroed: Vec<(u16, f32)> = vec![(0_u16, -0.0_f32), (1_u16, -0.0_f32)];
    assert_invalid_arg(
        moe_router_drift_t0(std::slice::from_ref(&neg_zeroed), std::slice::from_ref(&unit)),
        "zero simplex mass at token 0",
    );
    assert_invalid_arg(
        moe_router_drift_t0(&[Vec::new()], std::slice::from_ref(&unit)),
        "zero simplex mass at token 0",
    );
    let empty_seq: &[Vec<(u16, f32)>] = &[];
    assert_invalid_arg(moe_router_drift_t0(empty_seq, empty_seq), "non-empty");
    assert_invalid_arg(
        moe_router_drift_t0(std::slice::from_ref(&tok0_base), &[tok0_base.clone(), tok0_base.clone()]),
        "sequence length mismatch",
    );
    assert_invalid_arg(
        moe_router_drift_t0(&[vec![(0_u16, f32::NAN)]], &[vec![(0_u16, 1.0_f32)]]),
        "non-finite baseline weight at token 0",
    );
    assert_invalid_arg(
        stats.passes(&RouterDriftConfig { min_jaccard: 1.5, ..RouterDriftConfig::default() }),
        "min_jaccard must be in [0, 1]",
    );
    assert_invalid_arg(
        stats.passes(&RouterDriftConfig { max_tv: -0.1, ..RouterDriftConfig::default() }),
        "max_tv must be in [0, 1]",
    );
    assert_invalid_arg(
        stats.passes(&RouterDriftConfig { max_d_js_nats: f64::NAN, ..RouterDriftConfig::default() }),
        "max_d_js_nats must be finite and >= 0",
    );
    Ok(())
}

/// Ported T0 contract fixture `test_5` (`base_nll_drift_t0`) from `reference_wsp_t0_contracts.rs`.
#[test]
fn test_5_double_diff_base_nll_drift_t0() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(DEFAULT_MAX_NLL_DRIFT, 0.35);

    let bad = base_nll_drift_t0(2.40, 2.10, 2.42, 2.52, DEFAULT_MAX_NLL_DRIFT)?;
    assert!((bad.dd_nll - 0.40).abs() < 1e-12 && !bad.passed);

    let ok = base_nll_drift_t0(2.40, 2.10, 2.41, 2.25, DEFAULT_MAX_NLL_DRIFT)?;
    assert!((ok.dd_nll - 0.14).abs() < 1e-12 && ok.passed);

    // Exact boundary <= 0.35 accepted (zero baseline avoids binary64 rounding of 2.35 - 2.0);
    // negative drift (late improvement) accepted.
    let edge = base_nll_drift_t0(0.0, 0.0, 0.0, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_NLL_DRIFT)?;
    assert_eq!(edge.dd_nll, DEFAULT_MAX_NLL_DRIFT);
    assert!(edge.passed);
    let improved = base_nll_drift_t0(2.0, 2.5, 2.0, 2.1, DEFAULT_MAX_NLL_DRIFT)?;
    assert!(improved.passed && improved.dd_nll < 0.0);

    // Per-token slice API matches scalar API bit-for-bit.
    let from_slices = base_nll_drift_from_slices_t0(
        &[2.30, 2.50],
        &[2.00, 2.20],
        &[2.31, 2.51],
        &[2.15, 2.35],
        DEFAULT_MAX_NLL_DRIFT,
    )?;
    assert_eq!(from_slices.dd_nll.to_bits(), ok.dd_nll.to_bits());
    assert!(from_slices.passed);

    // Error paths: non-finite values, negative threshold, empty slice.
    assert_invalid_arg(base_nll_drift_t0(f64::NAN, 2.0, 2.0, 2.0, 0.35), "finite mean NLL");
    assert_invalid_arg(base_nll_drift_t0(2.0, 2.0, 2.0, 2.0, -0.01), "max_nll_drift must be finite and >= 0");
    assert_invalid_arg(
        base_nll_drift_from_slices_t0(&[], &[2.0], &[2.0], &[2.0], 0.35),
        "base_early slice must be non-empty",
    );

    // Gemma 4 channel-tag prefixes & text-only safetensors mmap filters (merged from duplicate `test_5`).
    let p26 = gemma4_model_turn_prefix(Gemma4Variant::MoE26BA4B, false);
    assert_eq!(p26, "<|turn>model\n<|channel>thought\n<channel|>");
    assert!(p26.ends_with("<channel|>"));
    assert_eq!(
        gemma4_model_turn_prefix(Gemma4Variant::Dense31B, false),
        "<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert_eq!(gemma4_model_turn_prefix(Gemma4Variant::DenseE4B, false), "<|turn>model\n");
    assert_eq!(
        gemma4_model_turn_prefix(Gemma4Variant::MoE26BA4B, true),
        "<|turn>model\n<|channel>thought\n"
    );
    assert!(!should_mmap_gemma4_text_tensor("vision_tower.vision_model.embeddings.weight"));
    assert!(!should_mmap_gemma4_text_tensor("multi_modal_projector.linear.weight"));
    assert!(!should_mmap_gemma4_text_tensor("audio_tower.layers.0.self_attn.q_proj.weight"));
    let norm1 = "language_model.model.layers.17.post_feedforward_layernorm_1.weight";
    let norm2 = "language_model.model.layers.17.post_feedforward_layernorm_2.weight";
    assert!(should_mmap_gemma4_text_tensor(norm1) && is_gemma4_rmsnorm_weight(norm1));
    assert!(should_mmap_gemma4_text_tensor(norm2) && is_gemma4_rmsnorm_weight(norm2));
    Ok(())
}
