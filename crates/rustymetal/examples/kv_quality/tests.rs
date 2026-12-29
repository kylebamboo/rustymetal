use super::metrics::{
    KlStats, LazyStoredLogits, StoredLogits, is_decision_token, json_float, parse_arm_spec,
    percentile, row_kl_nll_f64, row_nll_f64, score_chunk_against_stored, score_chunk_parallel,
};
use super::*;

fn ref_log_softmax(row: &[u32], dt: Dtype) -> Vec<f64> {
    let x: Vec<f64> = row.iter().map(|&b| dt.load(b) as f64).collect();
    let mut m = f64::NEG_INFINITY;
    for &v in &x {
        assert!(v.is_finite(), "non-finite logit in ref_log_softmax");
        if v > m {
            m = v;
        }
    }
    let lse = m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - lse).collect()
}

#[test]
fn centered_f64_kl_and_nll_match_reference_log_softmax_to_1e15() {
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let vocab = 257usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 40.0 + 100.0 // shifted far from 0 to test cancellation immunity
        };
        let ra: Vec<u32> = (0..vocab).map(|_| dt.store(next_f())).collect();
        let rb: Vec<u32> = (0..vocab).map(|_| dt.store(next_f())).collect();
        let la = ref_log_softmax(&ra, dt);
        let lb = ref_log_softmax(&rb, dt);
        let ref_kl: f64 = la.iter().zip(&lb).map(|(x, y)| x.exp() * (x - y)).sum();
        let next = 42usize;
        let got = row_kl_nll_f64(&ra, &rb, dt, next);
        assert!((got.kl - ref_kl).abs() <= 1e-13, "{dt:?}: kl diff {}", (got.kl - ref_kl).abs());
        assert!((got.nll_a - (-la[next])).abs() <= 1e-13, "{dt:?}: nll_a diff");
        assert!((got.nll_b - (-lb[next])).abs() <= 1e-13, "{dt:?}: nll_b diff");
        let nll_only = row_nll_f64(&rb, dt, next);
        assert!((nll_only - (-lb[next])).abs() <= 1e-13, "{dt:?}: row_nll_f64 diff");

        // Verify parallel & compact StoredLogits paths produce bit-identical results.
        let mut all_a = Vec::new();
        let mut all_b = Vec::new();
        for _ in 0..8 {
            all_a.extend_from_slice(&ra);
            all_b.extend_from_slice(&rb);
        }
        let nexts = vec![next as u32; 8];
        let par = score_chunk_parallel(&all_a, &all_b, dt, vocab, &nexts);
        let mut stored = StoredLogits::new(dt, all_a.len());
        stored.push_bits(&all_a);
        let par_stored = score_chunk_against_stored(&stored, 0, &all_b, dt, vocab, &nexts);
        for i in 0..8 {
            assert_eq!(par[i].kl.to_bits(), got.kl.to_bits());
            assert_eq!(par_stored[i].kl.to_bits(), got.kl.to_bits());
            assert_eq!(par_stored[i].nll_b.to_bits(), got.nll_b.to_bits());
        }
    }
}

#[test]
fn arm_spec_parsing_and_validation() -> std::result::Result<(), String> {
    let a0 = parse_arm_spec("tq4", None)?;
    assert_eq!((a0.quant, a0.sparse), (Some(KvQuant::Tq4), None));
    let a1 = parse_arm_spec("tq-k4v2:sparse=32:diag", None)?;
    assert_eq!(a1.quant, Some(KvQuant::TqK4V2));
    assert_eq!(a1.sparse.map(|s| (s.top_k, s.delta_mode())), Some((32, DyadicDeltaMode::DiagClamped)));
    let a1_def = parse_arm_spec("tq4:sparse=32", None)?;
    assert_eq!(
        a1_def.sparse.map(|s| (s.top_k, s.delta_mode(), s.router_mode())),
        Some((32, DyadicDeltaMode::Off, rustymetal::kvcache::DyadicRouterMode::Sub16)),
    );
    let a2 = parse_arm_spec("tq-k3v2:sparse=16:phase-smooth", Some(0.05))?;
    assert_eq!(a2.sparse.map(|s| (s.top_k, s.delta_mode(), s.tau_mass().to_bits())), Some((16, DyadicDeltaMode::PhaseSmooth, 0.05f32.to_bits())));
    assert!(parse_arm_spec("tq4:bad=1", None).is_err());
    assert!(parse_arm_spec("tq4:sparse=0", None).is_err());
    assert!(parse_arm_spec("tq4:sparse=8:bogus", None).is_err());
    assert!(parse_args(["model.gguf", "text", "--arm", "tq4"]).is_err()); // requires --fast
    assert_eq!(
        parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", "--compare-exact"]).err().as_deref(),
        Some("kv_quality: --arm cannot be combined with --compare-exact"),
    );
    assert_eq!(
        parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", "--sinks", "4"]).err().as_deref(),
        Some("--kv-sinks requires --kv-window"),
    );
    assert_eq!(
        parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", "--group", "64"]).err().as_deref(),
        Some("kv_quality: --arm cannot be combined with --quant/--kv-quant/--group/--kv-sparse-top-k/--kv-sparse-delta"),
    );
    for bad_tau in ["NaN", "0", "-0.1", "inf"] {
        assert_eq!(
            parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", &format!("--kv-sparse-tau-mass={bad_tau}")]).err().as_deref(),
            Some("--kv-sparse-tau-mass: expected a finite positive f32"),
        );
    }
    assert_eq!(
        parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", "--kv-sparse-tau-mass=0.05"]).err().as_deref(),
        Some("kv_quality: --kv-sparse-tau-mass requires an --arm with phase-smooth"),
    );
    assert_eq!(
        parse_args(["model.gguf", "text", "--fast", "--arm", "tq4:sparse=16:diag", "--kv-sparse-tau-mass=0.05"]).err().as_deref(),
        Some("kv_quality: --kv-sparse-tau-mass requires an --arm with phase-smooth"),
    );
    let parsed_tau = parse_args([
        "model.gguf", "text", "--fast", "--arm", "tq4", "--arm", "tq-k4v2:sparse=16:phase-smooth",
        "--kv-sparse-tau-mass=0.05",
    ])?.ok_or("expected parsed args")?;
    assert_eq!(
        parsed_tau.arms[1].sparse.map(|s| (s.delta_mode(), s.tau_mass().to_bits())),
        Some((DyadicDeltaMode::PhaseSmooth, 0.05f32.to_bits())),
    );
    let parsed = parse_args(["model.gguf", "text", "--fast", "--arm", "tq4", "--arm=tq-k4v2:sparse=16:off"])?
        .ok_or("expected parsed args")?;
    assert_eq!(parsed.arms.len(), 2);
    assert_eq!(parsed.arms[1].raw, "tq-k4v2:sparse=16:off");
    Ok(())
}

#[test]
fn lazy_stored_logits_captures_f32_on_chunk_zero_and_scores_chunks() {
    let vocab = 16usize;
    let row0_a: Vec<u32> = (0..vocab).map(|i| Dtype::F32.store(i as f32 * 0.25 - 2.0)).collect();
    let row1_a: Vec<u32> = (0..vocab).map(|i| Dtype::F32.store(i as f32 * -0.15 + 3.0)).collect();
    let row0_b: Vec<u32> = (0..vocab).map(|i| Dtype::F32.store(i as f32 * 0.20 - 1.5)).collect();
    let row1_b: Vec<u32> = (0..vocab).map(|i| Dtype::F32.store(i as f32 * -0.10 + 2.5)).collect();

    let mut lazy = LazyStoredLogits::new(2 * vocab);
    assert_eq!(lazy.dtype(), None);
    assert!(lazy.storage().is_none());
    lazy.push_chunk(Dtype::F32, &row0_a);
    assert_eq!(lazy.dtype(), Some(Dtype::F32));
    assert!(matches!(lazy.storage(), Some(StoredLogits::U32(_))));
    lazy.push_chunk(Dtype::F32, &row1_a);

    let store = lazy.storage().unwrap_or_else(|| unreachable!("initialized on chunk 0"));
    let r0 = score_chunk_against_stored(store, 0, &row0_b, Dtype::F32, vocab, &[5]);
    let r1 = score_chunk_against_stored(store, 1, &row1_b, Dtype::F32, vocab, &[9]);
    let ref0 = row_kl_nll_f64(&row0_a, &row0_b, Dtype::F32, 5);
    let ref1 = row_kl_nll_f64(&row1_a, &row1_b, Dtype::F32, 9);
    assert_eq!(r0[0].kl.to_bits(), ref0.kl.to_bits());
    assert_eq!(r0[0].nll_b.to_bits(), ref0.nll_b.to_bits());
    assert_eq!(r1[0].kl.to_bits(), ref1.kl.to_bits());
    assert_eq!(r1[0].nll_b.to_bits(), ref1.nll_b.to_bits());
}

#[test]
#[should_panic(expected = "logits dtype")]
fn lazy_stored_logits_panics_on_subsequent_dtype_mismatch() {
    let mut lazy = LazyStoredLogits::new(8);
    lazy.push_chunk(Dtype::F32, &[Dtype::F32.store(1.0)]);
    lazy.push_chunk(Dtype::BF16, &[Dtype::BF16.store(1.0)]);
}

#[test]
fn flash_arm_skip_reason_skips_incompatible_q4_and_allows_sealed_and_exact() {
    let q4 = KvCacheConfig { quant: Some(KvQuant::Q4), ..Default::default() };
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    let sealed = KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..Default::default() };
    assert!(sweep::flash_arm_skip_reason(AttnImpl::Flash, &q4).is_some_and(|m| m.contains("8-bit")));
    assert!(sweep::flash_arm_skip_reason(AttnImpl::Exact, &q4).is_none());
    assert!(sweep::flash_arm_skip_reason(AttnImpl::Flash, &q8).is_none());
    assert!(sweep::flash_arm_skip_reason(AttnImpl::Flash, &sealed).is_none());
}

#[test]
fn t2_attn_and_nan_guards() -> std::result::Result<(), String> {
    let a = parse_args(["model.gguf", "text", "--fast", "--t2", "--attn=flash"])?.ok_or("expected args")?;
    assert!(!a.fast);
    assert_eq!(a.attn, Some(AttnImpl::Flash));
    assert_eq!(parse_args(["model.gguf", "text", "--attn", "auto"])?.ok_or("expected args")?.attn, None);
    assert!(safe_tok_per_sec(0, Duration::ZERO).is_nan());
    assert!(safe_ppl(0.0, 0).is_nan());
    assert!(safe_delta_kl(&KlStats::default(), &KlStats::default()).is_nan());
    assert!(percentile(&[], 0.95).is_nan());
    assert!((percentile(&[0.0, 1.0, 2.0, 3.0, 4.0], 0.95) - 3.8).abs() <= 1e-12);
    Ok(())
}

#[test]
fn sparse_ablation_selects_delta_and_single_token_batches() -> std::result::Result<(), String> {
    let base = ["model", "text", "--fast", "--quant=tq4", "--kv-sparse-top-k=32"];
    for (mode, expected) in [
        ("off", DyadicDeltaMode::Off), ("diag", DyadicDeltaMode::DiagClamped),
        ("phase-smooth", DyadicDeltaMode::PhaseSmooth),
    ] {
        let tau = (expected == DyadicDeltaMode::PhaseSmooth).then_some("--kv-sparse-tau-mass=0.02");
        let args = parse_args(base.into_iter().chain([
            "--decode-after=3", "--kv-sparse-delta", mode, "--compare-exact",
        ]).chain(tau))?.ok_or("expected parsed arguments")?;
        let sparse = args.mode.dyadic_sparse.ok_or("expected sparse config")?;
        assert_eq!(sparse.delta_mode(), expected);
        assert_eq!(sparse.tau_mass().to_bits(), if tau.is_some() { 0.02_f32 } else { 0.01_f32 }.to_bits());
        assert!(args.compare_exact && args.fast);
        assert_eq!(teacher_batches(&[0, 1, 2, 3, 4], 2, args.decode_after).map(<[u32]>::len).collect::<Vec<_>>(), [2, 1, 1, 1]);
    }
    let args = parse_args(base)?.ok_or("expected defaults")?;
    assert_eq!(args.mode.dyadic_sparse.ok_or("expected sparse defaults")?.tau_mass().to_bits(), 0.01_f32.to_bits());
    assert!(parse_args(["model", "text", "--fast", "--exact"])?.is_some_and(|a| !a.fast));
    for flag in ["--decode-after <pos>", "--kv-sparse-delta <off|diag|phase-smooth>", "--kv-sparse-tau-mass <f32>", "--compare-exact"] {
        assert!(USAGE.contains(flag));
    }
    Ok(())
}

#[test]
fn sparse_ablation_refuses_invalid_settings() {
    let base = ["model", "text", "--fast", "--quant=tq4", "--kv-sparse-top-k=32"];
    for (flags, error) in [
        (&["--decode-after"][..], "--decode-after: missing value"),
        (&["--decode-after=bad"][..], "--decode-after: expected a nonnegative integer, got \"bad\""),
        (&["--kv-sparse-delta=bad"][..], "--kv-sparse-delta: expected off, diag, or phase-smooth"),
        (&["--kv-sparse-delta=phase-smooth", "--kv-sparse-tau-mass=NaN"][..], "--kv-sparse-tau-mass: expected a finite positive f32"),
        (&["--kv-sparse-delta=phase-smooth", "--kv-sparse-tau-mass=0"][..], "--kv-sparse-tau-mass: expected a finite positive f32"),
    ] {
        assert_eq!(parse_args(base.into_iter().chain(flags.iter().copied())).err().as_deref(), Some(error));
    }
    for delta in [None, Some("--kv-sparse-delta=diag"), Some("--kv-sparse-delta=off")] {
        let args = base.into_iter().chain(delta).chain(["--kv-sparse-tau-mass=0.05"]);
        assert_eq!(
            parse_args(args).err().as_deref(),
            Some("kv_quality: --kv-sparse-tau-mass requires --kv-sparse-delta phase-smooth")
        );
    }
    let missing_top_k = parse_args(["model", "text", "--fast", "--kv-sparse-delta=off"]).err();
    assert_eq!(missing_top_k.as_deref(), Some("kv_quality: sparse ablation flags require --kv-sparse-top-k"));
}

#[test]
fn sparse_kv_quality_requires_fast_and_accepts_both_value_forms() -> std::result::Result<(), String> {
    let base = ["model", "text", "--fast", "--quant=tq-k4v2"];
    for flags in [&["--kv-sparse-top-k=8"][..], &["--kv-sparse-top-k", "8"][..]] {
        let args = parse_args(base.into_iter().chain(flags.iter().copied()))?
            .ok_or("expected parsed arguments")?;
        assert!(args.fast);
        assert_eq!(args.mode.dyadic_sparse.map(|s| s.top_k), Some(8));
    }
    for (flags, expected) in [
        (&["--quant=tq-k4v2", "--kv-sparse-top-k=8"][..], "kv_quality: --kv-sparse-top-k requires --fast"),
        (&["--fast", "--quant=tq-k4v2", "--kv-sparse-top-k=0"], "--kv-sparse-top-k must be >= 1"),
        (&["--fast", "--quant=q8", "--kv-sparse-top-k=8"], "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2"),
    ] {
        assert_eq!(parse_args(["model", "text"].into_iter().chain(flags.iter().copied())).err().as_deref(), Some(expected));
    }
    Ok(())
}

#[test]
fn parse_args_accepts_reporting_and_value_flags() -> std::result::Result<(), String> {
    for (flags, quant) in [(["--quant=tq4"], KvQuant::Tq4), (["--kv-quant=tq-k4v2"], KvQuant::TqK4V2)] {
        let args = parse_args(["model", "text", "--decision-tokens", "--json"].into_iter().chain(flags))?
            .ok_or("expected parsed arguments")?;
        assert!(args.decision_tokens && args.json);
        assert_eq!((args.n_tok, args.new, args.mode.quant), (4096, 100, Some(quant)));
    }
    for flags in [
        &["--quant", "q4", "--group", "32", "--window", "384", "--sinks", "16", "--new", "50"][..],
        &["--quant=q4", "--group=32", "--window=384", "--sinks=16", "--new=50"],
    ] {
        let args = parse_args(flags.iter().copied().chain(["model", "text", "1200"]))?
            .ok_or("expected parsed arguments")?;
        assert_eq!((args.n_tok, args.new, args.mode.window, args.mode.sinks), (1200, 50, Some(384), 16));
        assert_eq!(args.mode.quant, Some(KvQuant::affine(4, 32)));
    }
    Ok(())
}

#[test]
fn parse_args_refuses_bad_flags_and_positionals() {
    for (extra, expected) in [
        (&["--decision-token"][..], "unknown flag --decision-token"),
        (&["--json=true"][..], "unknown flag --json=true"),
        (&["--new"][..], "--new: missing value"),
        (&["--window=bad"][..], "--window: expected a nonnegative integer, got \"bad\""),
        (&["4000", "extra"][..], "too many positional arguments"),
        (&["bogus"][..], "tokens: expected a nonnegative integer, got \"bogus\""),
    ] {
        assert_eq!(parse_args(["model", "text"].into_iter().chain(extra.iter().copied())).err().as_deref(), Some(expected));
    }
    let bad_quant = parse_args(["model", "text", "--quant=bogus"]).err();
    assert!(bad_quant.is_some_and(|msg| msg.starts_with("--quant: ") && msg.contains("KV storage \"bogus\"")));
}

#[test]
fn parse_args_help_respects_end_of_options() -> std::result::Result<(), String> {
    for help in ["-h", "--help"] {
        assert!(parse_args([help])?.is_none());
        let args = parse_args(["--", help, "-text"])?.ok_or("expected parsed arguments")?;
        assert_eq!((args.dir, args.text), (help, "-text"));
    }
    Ok(())
}

#[test]
fn decision_tokens_classify_comparisons_and_lexical_starts() {
    for piece in [">", ">=", "<", "<=", "==", "!=", "true", "false", " not", "\nreturn", " 12", " _state"] {
        assert!(is_decision_token(" ", piece, "\n"), "{piece:?}");
    }
    assert!(is_decision_token("x", "=", "=1"));
    assert!(is_decision_token("x", ">", "=1"));
    assert!(is_decision_token("x", " value", ")"));
    assert!(is_decision_token("(", "β", ")"));
    for (before, piece, after) in [
        ("", " ", "return"), ("", "", "return"), ("", "{", " return"),
        ("x", "=", "1"), ("x", ">", ">1"), ("<", "=", "1"),
        ("re", "turn", "("), ("value_", "42", ";"),
    ] {
        assert!(!is_decision_token(before, piece, after), "{before:?}, {piece:?}, {after:?}");
    }
}

#[test]
fn kl_summary_json_reports_exact_metrics_and_empty_groups() {
    let mut stats = KlStats::default();
    assert_eq!(stats.json(), r#"{"count":0,"mean_kl":null,"max_kl":null,"argmax_agree_pct":null}"#);
    stats.add(0.25, true);
    stats.add(0.75, false);
    assert_eq!(stats.json(), r#"{"count":2,"mean_kl":0.5,"max_kl":0.75,"argmax_agree_pct":50}"#);
    assert_eq!(json_float(f64::INFINITY), "null");
}

#[test]
fn tail_distribution_reports_quantiles_and_the_first_maximum_position() {
    let values = [0.5, 3.0, 1.0, 3.0, 0.0];
    let mut stats = KlStats::default();
    for kl in values {
        stats.add(kl, true);
    }
    let distribution = TailDistribution::new(&stats, &values, 1024);
    assert_eq!(distribution.json(),
        r#"{"count":5,"mean_kl":1.5,"max_kl":3,"argmax_agree_pct":100,"p95_kl":3,"p99_kl":3,"count_kl_gt_1":2,"max_kl_pos":1025}"#
    );

    let distribution = TailDistribution::new(&KlStats::default(), &[], 2048).json();
    assert_eq!(distribution,
        r#"{"count":0,"mean_kl":null,"max_kl":null,"argmax_agree_pct":null,"p95_kl":null,"p99_kl":null,"count_kl_gt_1":0,"max_kl_pos":null}"#
    );
}

#[test]
fn parse_args_supports_snapshot_ablation_and_diag_flags() -> std::result::Result<(), String> {
    let args = parse_args([
        "model", "text", "131072", "--fast", "--kv-quant", "tq4", "--kv-sparse-top-k", "32",
        "--load-snapshot", "/tmp/snap", "--rebuild-summaries", "--ablation", "sub16:g4:lse:noforest",
        "--diagnose-pos", "131056,131060", "--diagnose-out", "/tmp/d.jsonl", "--dump-kl", "/tmp/k.jsonl",
    ])?
    .ok_or("expected parsed args")?;
    assert_eq!(args.snap.load_dir.as_deref(), Some(std::path::Path::new("/tmp/snap")));
    assert_eq!(args.snap.summary_mode, snapshot::SummaryMode::Rebuild);
    assert_eq!(args.snap.diag_positions, vec![131056, 131060]);
    let ab = args.snap.ablation.ok_or("expected ablation")?;
    assert!(ab.drop_forest);
    assert_eq!(
        parse_args(["model", "text", "--fast", "--save-snapshot", "/tmp/a", "--load-snapshot", "/tmp/b"]).err().as_deref(),
        Some("kv_quality: --save-snapshot and --load-snapshot are mutually exclusive"),
    );
    assert_eq!(
        parse_args(["model", "text", "--fast", "--save-snapshot", "/tmp/a"]).err().as_deref(),
        Some("kv_quality: --save-snapshot requires --decode-after <pos>"),
    );
    Ok(())
}
