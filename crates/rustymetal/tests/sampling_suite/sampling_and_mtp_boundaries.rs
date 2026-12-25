//! Boundary cases through the array sampler, host chain, and speculative/MTP entry points.

#[path = "../deepseek2/fixture.rs"]
mod fixture;
use super::sampler_chain::tmp_path;

use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgufLoadOptions, Header, Value};
use rustymetal::grammar::{GrammarActivation, GrammarSession, HostMaskStep, VocabByteTrie, compile_gbnf};
use rustymetal::lora::base_arrays;
use rustymetal::mtp::{
    DEFAULT_MTP_DEPTH_FLOOR, DraftPolicy, MTP_REPROBE_INTERVAL, MtpHeadRef, MtpRequestStats, PrunedDraftHead,
    adaptive_single_mtp_k_with_min_accept, encode_rmvf, ewma_depth_cap, parse_rmvf,
};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::random::{
    DRY_MAX_BREAKER_CHARS, DryBreakers, Key, SamplerChainParams, SamplerState, SamplingParams,
    dry_breakers_from_tokenizer, sample, sample_chain, sample_chain_f32, sample_chain_f32_in_place,
};
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::spec::{AdaptiveK, DraftProposal, MAX_SPEC_DRAFT_K, verify_draft_logits};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Error, MatmulImpl, Result};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

fn assert_invalid<T>(result: Result<T>, diagnostic: &str) {
    match result {
        Err(Error::InvalidArgument(message)) => assert!(message.contains(diagnostic), "{message}"),
        Err(error) => panic!("expected invalid argument containing {diagnostic:?}, got {error}"),
        Ok(_) => panic!("expected invalid argument containing {diagnostic:?}"),
    }
}

fn sampler_state(params: &SamplerChainParams, history: &[u32]) -> SamplerState {
    SamplerState::new(params, DryBreakers::default(), history)
}

#[test]
fn empty_logits_are_refused_across_sampler_entry_points() -> Result<()> {
    let params = SamplerChainParams::default();
    let key = Key::new(17);
    let mut state = sampler_state(&params, &[2]);
    for shape in [&[0][..], &[1, 0]] {
        let empty = Array::from_slice(&[], shape, Device::Cpu)?;
        assert_invalid(
            sample(&empty, &SamplingParams::default(), key),
            "non-empty last axis",
        );
        assert_invalid(sample_chain(&empty, &params, &mut state, key), "V >= 1");
    }
    assert_invalid(sample_chain_f32(&[], &params, &mut state, key), "V >= 1");
    assert_invalid(
        sample_chain_f32_in_place(&mut [], &params, &mut state, key),
        "V >= 1",
    );
    assert_eq!(state.history, [2]);
    Ok(())
}

#[test]
fn non_finite_logits_have_exact_token_ids_with_and_without_filters() -> Result<()> {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let cases = [
        ([nan, nan, nan, nan], 0, 0),
        ([inf, inf, inf, inf], 0, 0),
        ([-inf, -inf, -inf, -inf], 0, 0),
        ([-inf, inf, -inf, inf], 1, 1),
        ([-inf, 1.0, nan, inf], 2, 3),
        ([1.0, nan, -inf, 8.0], 1, 3),
    ];
    for (row, unfiltered, filtered) in cases {
        let logits = Array::from_slice(&row, &[1, 4], Device::Cpu)?;
        for (temperature, top_k, top_p, expected) in [
            (-0.0, 1, 0.0, unfiltered),
            (1.0, 0, 1.0, unfiltered),
            (1.0, 1, 1.0, filtered),
            (1.0, 0, 0.0, filtered),
        ] {
            let base = SamplingParams {
                temperature,
                top_k,
                top_p,
            };
            let chain = base.into();
            let key = Key::new(29);
            let mut state = sampler_state(&chain, &[]);
            assert_eq!(
                sample(&logits, &base, key)?.to_bits()?,
                [expected],
                "{row:?}, {base:?}"
            );
            assert_eq!(
                sample_chain_f32(&row, &chain, &mut state, key)?,
                expected,
                "{row:?}, {base:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn extreme_temperature_and_top_k_keep_the_expected_support() -> Result<()> {
    let row = [-f32::MAX, 0.0, f32::MAX];
    let logits = Array::from_slice(&row, &[3], Device::Cpu)?;
    let scaled = Array::from_slice(&[-1.0, 0.0, 1.0], &[3], Device::Cpu)?;
    let flat = SamplingParams {
        temperature: 1.0,
        ..Default::default()
    };
    for step in 0..16 {
        let key = Key::new(79).fold_in(step);
        let expected = sample(&scaled, &flat, key)?.to_bits()?;
        for top_k in [0, row.len(), usize::MAX] {
            let base = SamplingParams {
                temperature: f32::MAX,
                top_k,
                top_p: 1.0,
            };
            let chain = base.into();
            assert_eq!(sample(&logits, &base, key)?.to_bits()?, expected);
            assert_eq!(
                sample_chain(&logits, &chain, &mut sampler_state(&chain, &[]), key)?,
                expected[0]
            );
        }
    }
    for temperature in [-f32::MIN_POSITIVE, f32::NAN, f32::INFINITY] {
        let base = SamplingParams {
            temperature,
            ..Default::default()
        };
        let chain = base.into();
        assert_invalid(sample(&logits, &base, Key::new(0)), "temperature");
        assert_invalid(
            sample_chain_f32(&row, &chain, &mut sampler_state(&chain, &[]), Key::new(0)),
            "temperature",
        );
    }
    Ok(())
}

#[test]
fn filter_endpoints_select_single_expected_tokens() -> Result<()> {
    let baseline = SamplerChainParams {
        temperature: 1.0,
        ..Default::default()
    };
    for (params, row, expected) in [
        (
            SamplerChainParams {
                top_p: 0.0,
                min_keep: 0,
                ..baseline.clone()
            },
            [-2.0, 4.0, 1.0],
            1,
        ),
        (
            SamplerChainParams {
                min_p: 1.0,
                ..baseline.clone()
            },
            [-2.0, 4.0, 1.0],
            1,
        ),
        (
            SamplerChainParams {
                typical_p: f32::MIN_POSITIVE,
                ..baseline.clone()
            },
            [-80.0, 4.0, -80.0],
            1,
        ),
        (
            SamplerChainParams {
                xtc_probability: 1.0,
                xtc_threshold: 0.0,
                ..baseline.clone()
            },
            [2.0, 4.0, 1.0],
            2,
        ),
        (
            SamplerChainParams {
                xtc_probability: 1.0,
                xtc_threshold: 1.0,
                min_p: 1.0,
                ..baseline
            },
            [2.0, 4.0, 1.0],
            1,
        ),
    ] {
        let mut state = sampler_state(&params, &[]);
        for step in 0..16 {
            assert_eq!(
                sample_chain_f32(&row, &params, &mut state, Key::new(41).fold_in(step))?,
                expected,
                "{params:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn invalid_filter_and_penalty_parameters_leave_inputs_unchanged() {
    let defaults = SamplerChainParams::default();
    let cases = [
        (
            SamplerChainParams {
                top_p: -0.01,
                ..defaults.clone()
            },
            "top_p",
        ),
        (
            SamplerChainParams {
                top_p: f32::NAN,
                ..defaults.clone()
            },
            "top_p",
        ),
        (
            SamplerChainParams {
                min_p: 1.01,
                ..defaults.clone()
            },
            "min_p",
        ),
        (
            SamplerChainParams {
                typical_p: 0.0,
                ..defaults.clone()
            },
            "typical_p",
        ),
        (
            SamplerChainParams {
                typical_p: f32::from_bits(1),
                ..defaults.clone()
            },
            "typical_p",
        ),
        (
            SamplerChainParams {
                xtc_probability: f32::NAN,
                ..defaults.clone()
            },
            "xtc_probability",
        ),
        (
            SamplerChainParams {
                xtc_threshold: 1.01,
                ..defaults.clone()
            },
            "xtc_threshold",
        ),
        (
            SamplerChainParams {
                dry_multiplier: -1.0,
                ..defaults.clone()
            },
            "dry_multiplier",
        ),
        (
            SamplerChainParams {
                dry_multiplier: 1.0,
                dry_base: 0.99,
                ..defaults.clone()
            },
            "dry_base",
        ),
        (
            SamplerChainParams {
                repeat_penalty: f32::from_bits(1),
                ..defaults.clone()
            },
            "repeat_penalty",
        ),
        (
            SamplerChainParams {
                presence_penalty: f32::INFINITY,
                ..defaults.clone()
            },
            "presence_penalty",
        ),
        (
            SamplerChainParams {
                frequency_penalty: f32::NEG_INFINITY,
                ..defaults
            },
            "frequency_penalty",
        ),
    ];
    for (params, diagnostic) in cases {
        let mut state = sampler_state(&params, &[0, 2]);
        let mut row = [-0.0, 1.0, f32::MAX];
        let bits = row.map(f32::to_bits);
        let mu = state.mirostat_mu.to_bits();
        assert_invalid(
            sample_chain_f32_in_place(&mut row, &params, &mut state, Key::new(0)),
            diagnostic,
        );
        assert_eq!(row.map(f32::to_bits), bits);
        assert_eq!(state.history, [0, 2]);
        assert_eq!(state.mirostat_mu.to_bits(), mu);
    }
}

#[test]
fn overflowing_finite_penalties_deselect_only_the_repeated_id() -> Result<()> {
    let defaults = SamplerChainParams {
        repeat_last_n: -1,
        ..Default::default()
    };
    for (params, mut row, history) in [
        (
            SamplerChainParams {
                repeat_penalty: f32::MAX,
                ..defaults.clone()
            },
            [-2.0, -3.0, -4.0],
            &[0, u32::MAX][..],
        ),
        (
            SamplerChainParams {
                frequency_penalty: f32::MAX,
                ..defaults.clone()
            },
            [3.0, -3.0, -4.0],
            &[0, 0, u32::MAX],
        ),
        (
            SamplerChainParams {
                frequency_penalty: f32::MAX,
                presence_penalty: f32::MAX,
                ..defaults.clone()
            },
            [3.0, -3.0, -4.0],
            &[0],
        ),
        (
            SamplerChainParams {
                dry_multiplier: f32::MAX,
                dry_base: 2.0,
                dry_allowed_length: 1,
                ..defaults
            },
            [3.0, -3.0, -4.0],
            &[0, 0, 0],
        ),
    ] {
        let mut state = sampler_state(&params, history);
        assert_eq!(
            sample_chain_f32_in_place(&mut row, &params, &mut state, Key::new(0))?,
            1
        );
        assert_eq!(
            row.map(f32::to_bits),
            [f32::NEG_INFINITY, -3.0, -4.0].map(f32::to_bits)
        );
        assert_eq!(state.history, history);
    }
    Ok(())
}

fn tokenizer() -> Result<Tokenizer> {
    let tokens = (b'!'..=b'`').map(|b| char::from(b).to_string()).collect();
    Tokenizer::from_gguf_header(&Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(tokens)),
            ),
            (
                "tokenizer.ggml.merges".into(),
                Value::Array(ArrayValue::String(vec![])),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(0)),
        ],
        tensors: vec![],
        data_start: 32,
    })
}

#[test]
fn dry_breaker_limit_counts_unicode_scalars() -> Result<()> {
    let tok = tokenizer()?;
    let at_limit = "界".repeat(DRY_MAX_BREAKER_CHARS);
    dry_breakers_from_tokenizer(&tok, &[String::new(), at_limit.clone()])?;
    assert_invalid(
        dry_breakers_from_tokenizer(&tok, &[format!("{at_limit}界")]),
        "exceeds 40 characters",
    );
    Ok(())
}

#[test]
fn grammar_dead_ends_fail_closed_and_live_masks_preserve_logit_bits() -> Result<()> {
    let tok = tokenizer()?;
    let trie = VocabByteTrie::build(&tok, &[0], tok.vocab_size())?;
    let mut row = vec![f32::INFINITY; tok.vocab_size()];
    let a = tok.encode("A", false)?[0];
    let b = tok.encode("B", false)?[0];
    row[a as usize] = -0.0;
    row[b as usize] = f32::from_bits(0x7fc0_0042);
    let logits = Array::from_slice(&row, &[1, row.len()], Device::Cpu)?;
    let grammar = compile_gbnf(r#"root ::= "A" | "B""#)?;
    let mut session = GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, row.len())?;
    let HostMaskStep::Sparse(allowed) = session.mask_evaluated_row(&logits, &trie)? else {
        panic!("grammar must leave exactly the A and B tokens");
    };
    let bits: Vec<_> = allowed.iter().map(|&(id, logit)| (id, logit.to_bits())).collect();
    assert_eq!(
        bits,
        [(a, row[a as usize].to_bits()), (b, row[b as usize].to_bits())]
    );

    let grammar = compile_gbnf(r#"root ::= "A" "界""#)?;
    let mut session = GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, row.len())?;
    assert!(matches!(session.mask_evaluated_row(&logits, &trie)?, HostMaskStep::Forced(id) if id == a));
    session.accept_token(&trie, a)?;
    assert_invalid(session.mask_logits(&logits, &trie), "0 allowed vocabulary tokens");
    assert_invalid(
        session.mask_evaluated_row(&logits, &trie),
        "0 allowed vocabulary tokens",
    );
    Ok(())
}

#[test]
fn speculative_verifier_checks_row_counts_and_corrects_across_vocab_sizes() -> Result<()> {
    let mut rng = Rng::new(391);
    let empty = DraftProposal {
        tokens: vec![],
        draft_probs: vec![],
    };
    let bonus = [f32::NEG_INFINITY, 0.0];
    let out = verify_draft_logits(&[&bonus], &empty, 1.0, &mut rng)?;
    assert_eq!((out.accepted, out.emitted), (0, vec![1]));
    assert_invalid(
        verify_draft_logits(&[], &empty, 0.0, &mut rng),
        "expects 1 target rows",
    );

    let missing = DraftProposal {
        tokens: vec![0],
        draft_probs: vec![],
    };
    assert_invalid(
        verify_draft_logits(&[&bonus], &missing, 0.0, &mut rng),
        "expects 2 target rows",
    );
    assert_invalid(
        verify_draft_logits(&[&bonus, &bonus], &missing, 1.0, &mut rng),
        "requires draft_probs",
    );

    // A smaller draft vocab lacks the correction ID. A larger one can propose an ID absent from the target.
    for (id, draft_probs) in [(0, vec![1.0]), (2, vec![0.0, 0.0, 1.0])] {
        let proposal = DraftProposal {
            tokens: vec![id],
            draft_probs: vec![draft_probs],
        };
        let target = [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0];
        let row = if id == 0 { &target[..] } else { &bonus[..] };
        let out = verify_draft_logits(&[row, &bonus], &proposal, 1.0, &mut rng)?;
        assert_eq!(
            (out.accepted, out.emitted),
            (0, vec![if id == 0 { 2 } else { 1 }])
        );
    }
    let mut adaptive = AdaptiveK::new(0, 0);
    let initial = adaptive.ema_alpha().to_bits();
    adaptive.update(0, 0);
    assert_eq!((adaptive.current(), adaptive.ema_alpha().to_bits()), (1, initial));
    assert_eq!(AdaptiveK::new(usize::MAX, usize::MAX).current(), MAX_SPEC_DRAFT_K);
    Ok(())
}

#[test]
fn mtp_policy_checks_threshold_edges_and_censors_unreached_depths() {
    let below_half = f32::from_bits(0.5_f32.to_bits() - 1);
    let policy = DraftPolicy::Adaptive {
        min_temp: 0.5,
        min_accept_rate: 0.5,
        allow_under_grammar: false,
    };
    assert!(policy.use_stochastic(0.5, false, Some(0.5)));
    assert!(!policy.use_stochastic(below_half, false, Some(0.5)));
    assert!(!policy.use_stochastic(0.5, false, Some(below_half)));
    assert!(!policy.use_stochastic(0.5, false, Some(f32::NAN)));
    assert!(!policy.use_stochastic(0.5, true, Some(0.5)));
    assert!(!DraftPolicy::CoupledStochastic.use_stochastic(f32::INFINITY, false, None));

    for (steps, rate, wait, configured, floor, want) in [
        (15, Some(0.0), 0, 4, 0.5, 4),
        (16, Some(below_half), MTP_REPROBE_INTERVAL - 1, 4, 0.5, 0),
        (16, Some(below_half), MTP_REPROBE_INTERVAL, 4, 0.5, 1),
        (16, Some(0.5), 0, 4, 0.5, 4),
        (16, Some(1.0), 0, 4, f32::NAN, 0),
        (16, Some(1.0), MTP_REPROBE_INTERVAL, 0, 0.0, 0),
    ] {
        assert_eq!(
            adaptive_single_mtp_k_with_min_accept(steps, rate, wait, configured, floor),
            want
        );
    }

    for (ctx, slots, want) in [
        (32_767, 1, 4),
        (32_768, 1, 3),
        (65_535, 2, 3),
        (65_536, 2, 2),
        (131_071, 4, 2),
        (131_072, 4, 1),
        (0, 5, 1),
        (0, 8, 1),
        (0, 9, 0),
    ] {
        assert_eq!(ewma_depth_cap(usize::MAX, ctx, slots), want);
    }
    let mut stats = MtpRequestStats::default();
    stats.record_step(0, 0);
    assert_eq!(stats.depth_observations, [0; 8]);
    stats.record_step(usize::from(u16::MAX), 1);
    assert_eq!(stats.depth_observations, [1, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(stats.depth_accepted, [1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        stats.depth_accept_ema.map(|ema| ema.map(f32::to_bits)),
        [Some(1.0_f32.to_bits()), Some(0), None, None, None, None, None, None]
    );
    assert_eq!(
        stats.effective_depth_ewma(4, f32::NAN, DEFAULT_MTP_DEPTH_FLOOR, 0, 1),
        0
    );
    for _ in 0..MTP_REPROBE_INTERVAL {
        stats.note_undrafted_token();
    }
    assert_eq!(
        stats.effective_depth_ewma(4, f32::NAN, DEFAULT_MTP_DEPTH_FLOOR, 0, 1),
        1
    );
    assert_eq!(
        stats.effective_depth_ewma(4, f32::NAN, DEFAULT_MTP_DEPTH_FLOOR, 0, 9),
        0
    );
}

fn tiny_mtp() -> Result<LlamaModel> {
    let bytes = fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 2, true, true, 64)?;
    fixture::load(
        "sampler-boundaries",
        &bytes,
        Device::Cpu,
        GgufLoadOptions::default(),
    )
}

#[test]
fn mtp_generation_refuses_invalid_threshold_without_touching_state() -> Result<()> {
    let model = tiny_mtp()?;
    let head = model.mtp_head().expect("synthetic model must have MTP");
    let mut cache = model.new_cache();
    let mut state = head.new_state(*cache.config())?;
    let params = SamplerChainParams::default();
    let mut sampler = sampler_state(&params, &[2, 3]);
    let mut emitted = Vec::new();
    for threshold in [
        -f32::MIN_POSITIVE,
        f32::from_bits(1.0_f32.to_bits() + 1),
        f32::NAN,
        f32::INFINITY,
    ] {
        assert_invalid(
            head.generate_with_sampler_min_accept_in(
                &model,
                &mut cache,
                &mut state,
                &[2, 3],
                1,
                &[],
                &params,
                &mut sampler,
                Key::new(0),
                3,
                threshold,
                &mut |id| emitted.push(id),
            ),
            "--mtp-min-accept must be in [0, 1]",
        );
        assert!(cache.is_empty());
        assert_eq!(state.block_lens(), [0, 0]);
        assert_eq!(sampler.history, [2, 3]);
        assert!(emitted.is_empty());
    }
    for threshold in [0.0, 1.0] {
        let out = head.generate_with_sampler_min_accept_in(
            &model,
            &mut cache,
            &mut state,
            &[2, 3],
            0,
            &[],
            &params,
            &mut sampler,
            Key::new(0),
            0,
            threshold,
            &mut |id| emitted.push(id),
        )?;
        assert_eq!(out, (vec![], 0, 0));
    }
    assert!(cache.is_empty());
    assert_eq!(state.block_lens(), [0, 0]);
    assert_eq!(sampler.history, [2, 3]);
    assert!(emitted.is_empty());
    Ok(())
}

#[test]
fn mtp_zero_draft_commits_only_the_verified_anchor_and_tracks_head_weights() -> Result<()> {
    let model = tiny_mtp()?;
    let head = model.mtp_head().expect("synthetic model must have MTP");
    let MtpHeadRef::DeepSeek2(deepseek) = head else {
        panic!("expected DeepSeek2 MTP")
    };
    let weights = base_arrays(&model);
    for (i, block) in deepseek.blocks.iter().enumerate() {
        let norm = &block
            .head_norm
            .as_ref()
            .expect("fixture includes shared head norm")
            .weight;
        let bits = norm.to_bits()?;
        let mut hits = 0;
        for root in &weights {
            if root.shape() == norm.shape() && root.dtype() == norm.dtype() && root.to_bits()? == bits {
                hits += 1;
            }
        }
        assert_eq!(hits, 1, "MTP block {i} shared head norm");
    }

    let mut state = head.new_state(*model.new_cache().config())?;
    let hidden = Array::from_slice(&[0.25; 64], &[1, 1, 64], Device::Cpu)?;
    assert!(
        head.propose_draft_with_grammar(&model, &hidden, 2, &mut state, &[], 0, None, 0.0)?
            .is_empty()
    );
    assert_eq!(state.block_lens(), [1, 0]);
    assert!(
        head.propose_draft_with_grammar(&model, &hidden, 3, &mut state, &[], 0, None, 0.0)?
            .is_empty()
    );
    assert_eq!(state.block_lens(), [2, 1]);
    state.truncate(1);
    assert_eq!(state.block_lens(), [1, 0]);
    assert!(state.needs_rebuild());
    assert!(!state.rewind_for_rebuild(2));
    assert!(state.needs_rebuild());
    assert!(state.rewind_for_rebuild(0));
    assert_eq!(state.block_lens(), [0, 0]);
    assert!(!state.needs_rebuild());
    head.propose_draft_with_grammar(&model, &hidden, 2, &mut state, &[], 0, None, 0.0)?;
    state.truncate(0);
    assert_eq!(state.block_lens(), [0, 0]);
    assert!(state.arrays().is_empty());
    assert!(!state.needs_rebuild());
    Ok(())
}

#[test]
fn pruned_mtp_head_rejects_bad_tables_and_preserves_gathered_row_order() -> Result<()> {
    let path = Path::new("mtp_vocab_freq.bin");
    let hash = [0x42; 32];
    let valid = encode_rmvf(3, hash, &[2, 0, 1]);
    assert_eq!(parse_rmvf(path, &valid, 3, &hash)?.token_ids, [2, 0, 1]);
    for (bytes, vocab, expected_hash, diagnostic) in [
        (&valid[..47], 3, hash, "header truncated"),
        (&valid[..valid.len() - 1], 3, hash, "byte length"),
        (&valid[..], 4, hash, "vocab_size 3 != expected 4"),
        (&valid[..], 3, [0x41; 32], "tokenizer_sha256"),
        (&encode_rmvf(3, hash, &[]), 3, hash, "count is 0"),
        (&encode_rmvf(3, hash, &[1, 1]), 3, hash, "duplicate token_id 1"),
        (&encode_rmvf(3, hash, &[3]), 3, hash, "token_id 3 >= vocab_size 3"),
    ] {
        assert!(
            matches!(parse_rmvf(path, bytes, vocab, &expected_hash), Err(Error::Format(msg)) if msg.contains(diagnostic)),
            "expected RMVF diagnostic {diagnostic}"
        );
    }
    let linear = Linear::Dense {
        w: Array::from_slice(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0], &[3, 2], Device::Cpu)?,
        bias: Some(Array::from_slice(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?),
    };
    for blocks in [255, 513] {
        assert_invalid(PrunedDraftHead::from_linear(&linear, blocks, &[2, 0]), "outside");
    }
    for blocks in [256, 512] {
        let head = PrunedDraftHead::from_linear(&linear, blocks, &[2, 0])?;
        let x = Array::from_slice(&[2.0, 1.0], &[1, 2], Device::Cpu)?;
        assert_eq!(
            head.forward_with(&x, MatmulImpl::Exact)?.to_bits()?,
            [67.0_f32.to_bits(), 5.0_f32.to_bits()]
        );
        assert_eq!([head.remap_token(0)?, head.remap_token(1)?], [2, 0]);
        assert!(
            matches!(head.remap_token(2), Err(Error::Internal(msg)) if msg.contains("subset index 2 out of range"))
        );
    }
    Ok(())
}

#[test]
fn completions_reject_out_of_vocab_logit_bias_in_object_and_pair_forms() -> Result<()> {
    let model = tiny_mtp()?;
    let tok = tokenizer()?;
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        prefill_chunk: 16,
        mtp_draft_k: Some(0),
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel();
    let server = std::thread::spawn(move || serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
    let handle = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("CPU server ready");
    let responses: Vec<_> = [r#"{"64":1}"#, "[[64,1]]", r#"{"-1":1}"#, r#"{"63":101}"#]
        .into_iter().map(|bias| -> std::io::Result<String> {
            let body = format!(r#"{{"prompt":"AB","max_tokens":1,"logit_bias":{bias}}}"#);
            let timeout = Duration::from_secs(5);
            let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
            stream.set_read_timeout(Some(timeout))?;
            stream.set_write_timeout(Some(timeout))?;
            write!(stream, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
            let mut response = String::new();
            stream.read_to_string(&mut response)?;
            Ok(response)
        }).collect();
    handle.shutdown();
    server.join().expect("CPU server thread")?.1?;
    for (response, diagnostic) in responses.into_iter().zip([
        "token id in 0..64",
        "token id in 0..64",
        "token id in 0..64",
        "number in [-100, 100]",
    ]) {
        let response = response.expect("HTTP response");
        let (headers, body) = response.split_once("\r\n\r\n").expect("HTTP headers and body");
        assert_eq!(headers.split_whitespace().nth(1), Some("400"), "{response}");
        assert!(body.contains(diagnostic), "{body}");
    }
    Ok(())
}
