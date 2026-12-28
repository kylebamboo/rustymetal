#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Slice 1 addressing & `EngramContextCursor` tests (`approved-spec.md` §3 Slice 1):
//! - 36-byte `Copy` `EngramContextCursor` chunked-prefill == full-sequence parity and $O(1)$ MTP
//!   draft rejection rollback.
//! - Direct delegation of `AddressingScheme::Qwen4Native` to `reference::qwen4::ple_ngram_rows`.
//! - Fail-closed `UnknownTable`, odd-multiplier, prime-modulus, disjoint head-range, `TokenOutOfVocab`,
//!   `Direct1Gram` OOV -> `None` -> `+0.0`, and `parse_engram_metadata` (`engram.vocab_map` required).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::ple_store::{
    AddressingError, AddressingScheme, EngramContextCursor, HashedNgramConfig, PleAddressResolver,
    parse_engram_metadata,
};
use rustymetal::qwen4::PleConfig;
use rustymetal::Device;
use std::collections::BTreeMap;
use tmp_path::TmpPath;

fn limits(pairs: &[(u16, usize)]) -> BTreeMap<u16, usize> {
    pairs.iter().copied().collect()
}

fn sample_engram_cfg() -> HashedNgramConfig {
    // ngram_size = 4 -> n_heads = (4 - 1) * 2 = 6 disjoint prime slices in a 256-row table.
    let mut map: Vec<u32> = (0..32).map(|t| (t * 3) % 19).collect();
    map[15] = u32::MAX; // unmapped OOV token -> None (+0.0)
    HashedNgramConfig {
        table_id: 2,
        ngram_size: 4,
        heads_per_ngram: 2,
        compressed_vocab_size: 19,
        compression_map: map,
        multipliers: vec![
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
            0xd6e8_feb8_6659_fd93,
        ],
        head_offsets: vec![0, 17, 36, 59, 88, 119],
        head_vocab_sizes: vec![17, 19, 23, 29, 31, 37],
    }
}

fn sample_qwen4_ple_cfg() -> PleConfig {
    PleConfig {
        layer: 1,
        ngram_size: 4,
        heads_per_ngram: 2,
        head_dim: 32,
        conv_kernel: 4,
        eos_token_id: 3,
        layer_multipliers: vec![
            4354685564936845355,
            1609587929392839161,
            10847521540075878493,
            0xd6e8_feb8_6659_fd93,
        ],
        head_offsets: vec![0, 32, 64, 96, 128, 160],
        head_vocab_sizes: vec![32, 32, 32, 32, 32, 32],
    }
}

#[test]
fn chunked_ngram_cursor_matches_full_sequence_and_supports_mtp_rollback() {
    assert_eq!(core::mem::size_of::<EngramContextCursor>(), 36);

    let lim = limits(&[(0, 256), (2, 256)]);
    let eng_res =
        PleAddressResolver::new_validated(AddressingScheme::HashedNgram(sample_engram_cfg()), &lim)
            .unwrap();
    let q4_res = PleAddressResolver::new_validated(
        AddressingScheme::Qwen4Native(sample_qwen4_ple_cfg()),
        &lim,
    )
    .unwrap();

    // Sequence includes BOS boundary, regular tokens, EOS token 3, and OOV token 15 (`u32::MAX` in Engram).
    let seq = [
        4u32, 7, 11, 3, 19, 15, 5, 13, 23, 29, 2, 3, 8, 17, 21, 6, 12, 30, 1,
    ];
    let full_eng = eng_res.resolve_with_prev(&[], &seq, 1).unwrap();
    let full_q4 = q4_res.resolve_with_prev(&[], &seq, 1).unwrap();

    // Irregular chunk sizes across prompt prefill + single-token decode steps must match full sequence 100%.
    for chunks in [
        vec![&seq[..1], &seq[1..4], &seq[4..9], &seq[9..10], &seq[10..16], &seq[16..]],
        vec![&seq[..5], &seq[5..6], &seq[6..8], &seq[8..15], &seq[15..]],
    ] {
        let mut c_eng = EngramContextCursor::new();
        let mut c_q4 = EngramContextCursor::new();
        let mut got_eng = Vec::new();
        let mut got_q4 = Vec::new();
        for ch in chunks {
            got_eng.extend(eng_res.resolve_cursor(&mut c_eng, ch, 1).unwrap());
            got_q4.extend(q4_res.resolve_cursor(&mut c_q4, ch, 1).unwrap());
        }
        assert_eq!(got_eng, full_eng, "HashedNgram chunked cursor != full sequence");
        assert_eq!(got_q4, full_q4, "Qwen4Native chunked cursor != full sequence");
    }

    // O(1) Copy snapshot & rollback on MTP speculative draft rejection (3 drafted, only 1 accepted).
    let mut cur = EngramContextCursor::new();
    let _ = eng_res.resolve_cursor(&mut cur, &seq[..7], 1).unwrap();
    let snapshot: EngramContextCursor = cur; // Copy (36 bytes, zero heap)

    // Speculative draft proposes [28, 27, 26]; verify rejects tokens 27 and 26, accepting [seq[7], seq[8]] instead.
    let _draft_rows = eng_res.resolve_cursor(&mut cur, &[seq[7], 27, 26], 1).unwrap();
    cur = snapshot; // O(1) rollback
    let mut tail_rows = eng_res.resolve_cursor(&mut cur, &seq[7..9], 1).unwrap();
    tail_rows.extend(eng_res.resolve_cursor(&mut cur, &seq[9..], 1).unwrap());

    let hpt = eng_res.heads_per_token();
    assert_eq!(tail_rows, full_eng[7 * hpt..], "MTP cursor rollback diverged from ground truth");
}

#[test]
fn qwen4_native_and_engram_addressing_validation_and_0ulp_row_parity() {
    let qcfg = sample_qwen4_ple_cfg();
    // Missing table_id in table_row_limits fails closed with UnknownTable (never silently clips).
    let empty_lim = BTreeMap::new();
    assert_eq!(
        PleAddressResolver::new_validated(AddressingScheme::Qwen4Native(qcfg.clone()), &empty_lim)
            .unwrap_err(),
        AddressingError::UnknownTable { table_id: 0 }
    );
    assert_eq!(
        PleAddressResolver::new_validated(
            AddressingScheme::Direct1Gram { table_id: 7, vocab_size: 16 },
            &empty_lim,
        )
        .unwrap_err(),
        AddressingError::UnknownTable { table_id: 7 }
    );

    // Qwen4Native delegates directly to reference::qwen4::ple_ngram_rows across B=1 (with prev) and B=2.
    let lim = limits(&[(0, 192), (2, 256), (5, 32)]);
    let q4_res =
        PleAddressResolver::new_validated(AddressingScheme::Qwen4Native(qcfg.clone()), &lim)
            .unwrap();
    let prev = [9u32, 3, 14];
    let toks_b1 = [5u32, 11, 3, 7, 2];
    let got_b1 = q4_res.resolve_with_prev(&prev, &toks_b1, 1).unwrap();
    let ref_b1 = reference::qwen4::ple_ngram_rows(
        &prev,
        &toks_b1,
        1,
        qcfg.ngram_size,
        qcfg.heads_per_ngram,
        qcfg.eos_token_id,
        &qcfg.layer_multipliers,
        &qcfg.head_offsets,
        &qcfg.head_vocab_sizes,
    );
    assert_eq!(
        got_b1,
        ref_b1.into_iter().map(|r| (0u16, Some(r as u64))).collect::<Vec<_>>()
    );

    let toks_b2 = [1u32, 2, 3, 4, 10, 20, 3, 30];
    let got_b2 = q4_res.resolve_with_prev(&prev, &toks_b2, 2).unwrap();
    let ref_b2 = reference::qwen4::ple_ngram_rows(
        &prev,
        &toks_b2,
        2,
        qcfg.ngram_size,
        qcfg.heads_per_ngram,
        qcfg.eos_token_id,
        &qcfg.layer_multipliers,
        &qcfg.head_offsets,
        &qcfg.head_vocab_sizes,
    );
    assert_eq!(
        got_b2,
        ref_b2.into_iter().map(|r| (0u16, Some(r as u64))).collect::<Vec<_>>()
    );

    // Direct1Gram maps in-vocab token -> Some(tok) and OOV token >= vocab_size -> None (+0.0 fill).
    let d1 = PleAddressResolver::new_validated(
        AddressingScheme::Direct1Gram { table_id: 5, vocab_size: 16 },
        &lim,
    )
    .unwrap();
    assert_eq!(
        d1.resolve_with_prev(&[], &[0, 15, 16, u32::MAX], 1).unwrap(),
        vec![(5, Some(0)), (5, Some(15)), (5, None), (5, None)]
    );

    // HashedNgram upfront invariant validation: even multiplier, non-prime modulus, overlapping ranges, OOV token.
    let mut bad_even = sample_engram_cfg();
    bad_even.multipliers[2] = 0x1234_5678;
    let err = PleAddressResolver::new_validated(AddressingScheme::HashedNgram(bad_even), &lim)
        .unwrap_err();
    assert_eq!(err, AddressingError::EvenMultiplier { index: 2, value: 0x1234_5678 });
    assert!(err.to_string().contains("must be odd"));

    let mut bad_prime = sample_engram_cfg();
    bad_prime.head_vocab_sizes[1] = 21; // composite
    let err = PleAddressResolver::new_validated(AddressingScheme::HashedNgram(bad_prime), &lim)
        .unwrap_err();
    assert_eq!(err, AddressingError::NonPrimeHeadModulus { head: 1, modulus: 21 });
    assert!(err.to_string().contains("is not prime"));

    let mut bad_overlap = sample_engram_cfg();
    bad_overlap.head_offsets[1] = 16; // overlaps [0, 17)
    let err = PleAddressResolver::new_validated(AddressingScheme::HashedNgram(bad_overlap), &lim)
        .unwrap_err();
    assert_eq!(err, AddressingError::OverlappingHeadRanges { head_a: 0, head_b: 1 });
    assert!(err.to_string().contains("overlap"));

    let eng_res =
        PleAddressResolver::new_validated(AddressingScheme::HashedNgram(sample_engram_cfg()), &lim)
            .unwrap();
    // Unmapped compressed token 15 (`u32::MAX` in vocab_map) yields `None` for every N-gram containing it;
    // raw token >= compression_map.len() (32) fails closed with TokenOutOfVocab.
    let oov_mapped = eng_res.resolve_with_prev(&[], &[2, 15, 4], 1).unwrap();
    assert!(oov_mapped[..6].iter().all(|&(_, r)| r.is_some()), "token 2 has no OOV ancestor");
    assert!(oov_mapped[6..12].iter().all(|&(_, r)| r.is_none()), "token 15 is OOV -> all heads None");
    // For token 4 (pos 2), 2-gram=[4, 15] and 3-gram=[4, 15, 2] and 4-gram=[4, 15, 2, BOS] all include 15 -> None!
    assert!(oov_mapped[12..18].iter().all(|&(_, r)| r.is_none()));
    assert_eq!(
        eng_res.resolve_with_prev(&[], &[99], 1).unwrap_err(),
        AddressingError::TokenOutOfVocab { token: 99, vocab_size: 32 }
    );

    // Engram GGUF metadata schema parsing: missing `engram.vocab_map` is a hard refusal.
    let dir = TmpPath::dir("rustymetal-engram-md", "schema");
    let p_missing = dir.join("no_vocab_map.gguf");
    let specs = vec![TensorSpec {
        name: "engram.token_embd.weight".into(),
        ty: GgmlType::F16,
        dims: vec![8, 36],
    }];
    let base_md = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("engram.token_vocab_size".into(), Value::U32(7)),
        ("engram.ngram_size".into(), Value::U32(3)),
        ("engram.heads_per_ngram".into(), Value::U32(1)),
        ("engram.embedding_length".into(), Value::U32(16)),
        ("engram.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![17, 19]))),
        ("engram.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 17]))),
    ];
    {
        let mut w = GgufWriter::new(std::fs::File::create(&p_missing).unwrap(), &base_md, specs.clone()).unwrap();
        w.write_tensor(&vec![0u8; 36 * 8 * 2]).unwrap();
        w.finish().unwrap();
    }
    let g_missing = Gguf::open(&p_missing, Device::Cpu).unwrap();
    let msg = parse_engram_metadata(&g_missing, 0).unwrap_err().to_string();
    assert!(
        msg.contains("engram: missing compressed-vocab table \"engram.vocab_map\"; refusing to guess a Unicode normalisation"),
        "got: {msg}"
    );

    // Entry >= engram.token_vocab_size (and != u32::MAX) is refused; valid vocab_map succeeds.
    let mut bad_md = base_md.clone();
    bad_md.push(("engram.vocab_map".into(), Value::Array(ArrayValue::U32(vec![0, 7, u32::MAX]))));
    let p_bad = dir.join("bad_vocab_map.gguf");
    {
        let mut w = GgufWriter::new(std::fs::File::create(&p_bad).unwrap(), &bad_md, specs.clone()).unwrap();
        w.write_tensor(&vec![0u8; 36 * 8 * 2]).unwrap();
        w.finish().unwrap();
    }
    let g_bad = Gguf::open(&p_bad, Device::Cpu).unwrap();
    assert!(parse_engram_metadata(&g_bad, 0).unwrap_err().to_string().contains(">= compressed vocab size 7"));

    let mut ok_md = base_md;
    ok_md.push(("engram.vocab_map".into(), Value::Array(ArrayValue::U32(vec![0, 6, u32::MAX, 3]))));
    let p_ok = dir.join("ok_vocab_map.gguf");
    {
        let mut w = GgufWriter::new(std::fs::File::create(&p_ok).unwrap(), &ok_md, specs).unwrap();
        w.write_tensor(&vec![0u8; 36 * 8 * 2]).unwrap();
        w.finish().unwrap();
    }
    let g_ok = Gguf::open(&p_ok, Device::Cpu).unwrap();
    let (parsed_cfg, emb_len) = parse_engram_metadata(&g_ok, 0).unwrap();
    assert_eq!(emb_len, 16);
    assert_eq!(parsed_cfg.compression_map, vec![0, 6, u32::MAX, 3]);
    let _validated =
        PleAddressResolver::new_validated(AddressingScheme::HashedNgram(parsed_cfg), &limits(&[(0, 36)])).unwrap();

    // Hostile `u64::MAX` head_vocab_sizes entry must fail fast at the range check without O(2^32) primality loop.
    let mut bad_huge = sample_engram_cfg();
    bad_huge.head_vocab_sizes[0] = u64::MAX;
    assert!(matches!(
        PleAddressResolver::new_validated(AddressingScheme::HashedNgram(bad_huge), &lim),
        Err(AddressingError::InvalidConfig(_))
    ));
}

#[test]
fn hashed_ngram_matches_independent_hand_computed_golden_with_bos_and_partial_mid_oov() {
    // Pin `FP_CONTRACT_SSD_OFFLOAD.md` §3 formula:
    //   BOS sentinel = compressed_vocab_size (19)
    //   mixed(n) = (0..n).fold(0, |acc, j| acc ^ ctx[j].wrapping_mul(m[j]))
    //   head h = (n - 2) * H + g -> Some((mixed % p_h) + off_h), or None if any ctx[0..n] is None.
    let cfg = sample_engram_cfg();
    let lim = limits(&[(2, 256)]);
    let res = PleAddressResolver::new_validated(AddressingScheme::HashedNgram(cfg.clone()), &lim).unwrap();

    // Sequence: [t0=4 (cid=12), t1=15 (cid=None/OOV), t2=7 (cid=2), t3=9 (cid=8)]
    let seq = [4u32, 15, 7, 9];
    let got = res.resolve_with_prev(&[], &seq, 1).unwrap();
    assert_eq!(got.len(), 4 * 6);

    let m = &cfg.multipliers;
    let p = &cfg.head_vocab_sizes;
    let off = &cfg.head_offsets;
    let bos = u64::from(cfg.compressed_vocab_size); // 19
    let hand_heads = |ctx: [Option<u64>; 4]| -> Vec<(u16, Option<u64>)> {
        let mut v = Vec::with_capacity(6);
        for n in 2..=4 {
            if ctx[..n].iter().any(Option::is_none) {
                v.push((2, None));
                v.push((2, None));
            } else {
                let mut mix = 0u64;
                for j in 0..n {
                    mix ^= ctx[j].unwrap().wrapping_mul(m[j]);
                }
                for g in 0..2 {
                    let h = (n - 2) * 2 + g;
                    v.push((2, Some((mix % p[h]) + off[h])));
                }
            }
        }
        v
    };

    let mut expected = Vec::new();
    // pos 0 (tok 4 -> 12): ctx = [12, BOS=19, BOS=19, BOS=19]
    expected.extend(hand_heads([Some(12), Some(bos), Some(bos), Some(bos)]));
    // pos 1 (tok 15 -> OOV None): ctx = [None, 12, BOS, BOS] -> all 6 heads None
    expected.extend(hand_heads([None, Some(12), Some(bos), Some(bos)]));
    // pos 2 (tok 7 -> 2): ctx = [2, None, 12, BOS] -> all 6 heads None (every n>=2 includes ctx[1]=None)
    expected.extend(hand_heads([Some(2), None, Some(12), Some(bos)]));
    // pos 3 (tok 9 -> 8): ctx = [8, 2, None, 12] -> 2-gram (heads 0,1) is Some, 3-gram & 4-gram (heads 2..6) are None!
    let pos3 = hand_heads([Some(8), Some(2), None, Some(12)]);
    assert!(pos3[0].1.is_some() && pos3[1].1.is_some(), "2-gram must survive OOV at t-2");
    assert!(pos3[2..].iter().all(|x| x.1.is_none()), "3-gram and 4-gram must zero out on OOV at t-2");
    expected.extend(pos3);

    assert_eq!(got, expected, "HashedNgram diverged from hand-computed contract §3 golden");
}

// ============================================================================
// Slice 3 (`ssd-offload-lookahead`) Contract Tests (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7)
// ============================================================================

#[test]
fn schedule_resolver_wraps_inkling_loops_and_skips_pinned_layers() {
    use rustymetal::moe_store::{
        DEFAULT_MAX_HOP_DISTANCE, LookaheadTarget, build_logical_schedule,
        resolve_lookahead_target,
    };
    use std::collections::BTreeSet;

    // Inkling 2 looped schedule: 7 physical layers, core [2..5) repeated 3x (passes 0, 1, 2),
    // with phys layer 0 dense (non-MoE) and phys layers 1..=6 MoE.
    let moe_layers: BTreeSet<u16> = (1..=6).collect();
    let sched = build_logical_schedule(7, &moe_layers, Some((2, 5, 3)));
    // Logical steps: 0:p0, 1:p1, [2:p2, 3:p3, 4:p4], [5:p2, 6:p3, 7:p4], [8:p2, 9:p3, 10:p4], 11:p5, 12:p6
    assert_eq!(sched.len(), 13);
    assert_eq!(
        sched.iter().map(|s| s.phys_layer).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6]
    );
    let no_pinned = BTreeSet::new();
    // End of pass 0 (logical 4, phys 4) wraps back to phys 2 at logical 5 (hop 1).
    assert_eq!(
        resolve_lookahead_target(&sched, 4, &no_pinned, DEFAULT_MAX_HOP_DISTANCE),
        Some(LookaheadTarget { target_logical_step: 5, target_phys_layer: 2, hop_distance: 1 })
    );
    // End of pass 1 (logical 7, phys 4) wraps to phys 2 at logical 8 (hop 1).
    assert_eq!(
        resolve_lookahead_target(&sched, 7, &no_pinned, DEFAULT_MAX_HOP_DISTANCE),
        Some(LookaheadTarget { target_logical_step: 8, target_phys_layer: 2, hop_distance: 1 })
    );
    // End of pass 2 (logical 10, phys 4) advances to coda phys 5 at logical 11 (hop 1).
    assert_eq!(
        resolve_lookahead_target(&sched, 10, &no_pinned, DEFAULT_MAX_HOP_DISTANCE),
        Some(LookaheadTarget { target_logical_step: 11, target_phys_layer: 5, hop_distance: 1 })
    );
    // Last logical step (12) never wraps across tokens.
    assert_eq!(resolve_lookahead_target(&sched, 12, &no_pinned, DEFAULT_MAX_HOP_DISTANCE), None);

    // Pinning phys layer 2 forces resolver at end of pass 0 (logical 4) to skip logical 5 (phys 2)
    // and target logical 6 (phys 3, hop 2).
    let pinned_2: BTreeSet<u16> = [2].into_iter().collect();
    assert_eq!(
        resolve_lookahead_target(&sched, 4, &pinned_2, DEFAULT_MAX_HOP_DISTANCE),
        Some(LookaheadTarget { target_logical_step: 6, target_phys_layer: 3, hop_distance: 2 })
    );
    // Pinning both phys 2 and phys 3 exceeds max_hop_distance=2 -> None.
    let pinned_23: BTreeSet<u16> = [2, 3].into_iter().collect();
    assert_eq!(resolve_lookahead_target(&sched, 4, &pinned_23, DEFAULT_MAX_HOP_DISTANCE), None);

    // Hybrid non-MoE blocks (e.g. Nemotron-H Mamba/Attn between MoEs): skips 1 non-MoE (hop 2),
    // stops when 2 consecutive non-MoEs push next MoE to hop 3 (> max_hop_distance=2).
    let sparse_moe: BTreeSet<u16> = [0, 2, 5].into_iter().collect();
    let hybrid = build_logical_schedule(6, &sparse_moe, None);
    assert_eq!(
        resolve_lookahead_target(&hybrid, 0, &no_pinned, 2),
        Some(LookaheadTarget { target_logical_step: 2, target_phys_layer: 2, hop_distance: 2 })
    );
    assert_eq!(resolve_lookahead_target(&hybrid, 2, &no_pinned, 2), None);
}

#[test]
fn group_limited_post_gate_bias_and_adaptive_bitmask_throttle() {
    use rustymetal::moe_store::{
        AccuracyRegime, LookaheadRouterWeights, LookaheadRoutingActivation, StepAccuracyTracker,
        TransitionAccuracyMeter, fold_gemma4_router_scale,
    };
    use rustymetal::offload::{ExpertKey, MoeSlotDirectory};

    // 1. Pre-folded Gemma 4 router.scale / sqrt(d_model) + T0 f64 RMSNorm + pre_gate_bias.
    let scale = [2.0f32, 4.0, 6.0, 8.0];
    let folded = fold_gemma4_router_scale(&scale);
    assert_eq!(folded, vec![1.0, 2.0, 3.0, 4.0]); // sqrt(4) == 2.0 exact
    let mut g4_router = LookaheadRouterWeights::from_f32(
        4, 4,
        vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    g4_router.rms_norm_weight = Some(folded);
    g4_router.pre_gate_bias = Some(vec![0.0, 0.0, 0.0, 10.0]);
    let cands = g4_router.predict_candidates_t0(&[1.0, 1.0, 1.0, 2.0], 2).unwrap();
    assert_eq!(cands, vec![3, 1]);

    // 2. Group-limited top-topk_group with sigmoid + post_gate_bias (`exp_probs_b`):
    //    E=8, n_group=4 (size 2 each), topk_group=1.
    //    Logits give group 0 highest single raw logit (e0=5.0, e1=-5.0 -> sigmoid ~ [0.993, 0.007], sum=1.0),
    //    while post_gate_bias boosts group 2 (e4, e5) to [0.5+0.4, 0.5+0.4] -> top2 sum = 1.8 > 1.0!
    let mut grp_router = LookaheadRouterWeights::from_f32(
        8, 2,
        vec![5.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, -2.0, 0.0],
    );
    grp_router.activation = LookaheadRoutingActivation::Sigmoid;
    grp_router.post_gate_bias = Some(vec![0.0, 0.0, 0.0, 0.0, 0.45, 0.40, 0.0, 0.0]);
    grp_router.n_group = 4;
    grp_router.topk_group = 1;
    grp_router.group_top2 = true;
    assert_eq!(grp_router.predict_candidates_t0(&[1.0, 0.0], 2).unwrap(), vec![4, 5]);

    // 3. Float-free u16 TransitionAccuracyMeter: >=10/16 Boost, 4..=9/16 Sustain, <4/16 Throttled + recovery probe.
    let mut m = TransitionAccuracyMeter::with_probe_interval(4);
    assert_eq!(m.regime(), AccuracyRegime::Sustain);
    assert_eq!(m.next_budget(2, 4), 2);
    for _ in 0..10 { m.record(true); }
    assert_eq!(m.hits_in_window(), 10);
    assert_eq!(m.regime(), AccuracyRegime::Boost);
    assert_eq!(m.next_budget(2, 4), 4);
    // Push 13 misses -> 3 hits left in 16-bit window (bits 15..13) -> Throttled!
    for _ in 0..13 { m.record(false); }
    assert_eq!(m.hits_in_window(), 3);
    assert_eq!(m.regime(), AccuracyRegime::Throttled);
    assert_eq!(m.next_budget(2, 4), 0);
    assert_eq!(m.next_budget(2, 4), 0);
    assert_eq!(m.next_budget(2, 4), 0);
    assert_eq!(m.next_budget(2, 4), 1, "4th throttled step must emit 1-expert recovery probe");
    // Flush the 3 aging top bits with 3 more misses (0/16), then 4 recovery probe hits restore Sustain (4/16)!
    for _ in 0..3 { m.record(false); }
    assert_eq!(m.hits_in_window(), 0);
    assert_eq!(m.regime(), AccuracyRegime::Throttled);
    for _ in 0..4 { m.record(true); }
    assert_eq!(m.hits_in_window(), 4);
    assert_eq!(m.regime(), AccuracyRegime::Sustain);
    assert_eq!(m.next_budget(2, 4), 2);

    // 4. Keyed by logical_step_idx: looped MoE Pass 1 (logical 2) vs Pass 2 (logical 5) throttle
    //    independently even though both execute phys_layer=2 and share MoeSlotDirectory slots.
    let mut tracker = StepAccuracyTracker::new(4);
    let mut dir = MoeSlotDirectory::new(4);
    for _ in 0..16 {
        tracker.meter_mut(2).record(true);  // Pass 1 accurate -> Boost
        tracker.meter_mut(5).record(false); // Pass 2 inaccurate -> Throttled
    }
    assert_eq!(tracker.meter(2).unwrap().regime(), AccuracyRegime::Boost);
    assert_eq!(tracker.meter(5).unwrap().regime(), AccuracyRegime::Throttled);
    assert_eq!(tracker.next_budget(2, 2, 4), 4);
    assert_eq!(tracker.next_budget(5, 2, 4), 0);
    // MoeSlotDirectory stays keyed by phys_layer=2 so Pass 2 reuses Pass 1's cached expert slot.
    let p1 = dir.acquire_layer_batch(&[ExpertKey { layer: 2, expert: 1 }]).unwrap();
    let p2 = dir.acquire_layer_batch(&[ExpertKey { layer: 2, expert: 1 }]).unwrap();
    assert_eq!(p1.slot_ids, p2.slot_ids);
    assert!(p2.misses_to_load.is_empty());
}

#[test]
fn nan_scores_filtered_before_group_top2_sum() {
    use rustymetal::moe_store::{LookaheadRouterWeights, LookaheadRoutingActivation};

    // Case A: Group 0 has NaN & +Inf alongside small finite scores; Group 1 has clean finite scores.
    let mut r = LookaheadRouterWeights::from_f32(8, 2, vec![0.0; 16]);
    r.activation = LookaheadRoutingActivation::Logits;
    r.post_gate_bias = Some(vec![f32::NAN, f32::INFINITY, 0.1, 0.2, 0.8, 0.7, -1.0, -2.0]);
    (r.n_group, r.topk_group, r.group_top2) = (2, 1, true);
    assert_eq!(r.predict_candidates_t0(&[1.0, 1.0], 2).unwrap(), vec![4, 5]);
    // Case B: Group 0 has [NaN, 5.0, 4.0, 0.1] -> finite top2 = 9.0 beats Group 1 = 3.0, never returns NaN expert 0.
    r.post_gate_bias = Some(vec![f32::NAN, 5.0, 4.0, 0.1, 2.0, 1.0, 0.0, 0.0]);
    assert_eq!(r.predict_candidates_t0(&[1.0, 1.0], 2).unwrap(), vec![1, 2]);
    // Case C: Group 0 all NaN/Inf, Group 1 all negative finite -> Group 1 still wins.
    r.post_gate_bias = Some(vec![f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -10.0, -20.0, -30.0, -40.0]);
    assert_eq!(r.predict_candidates_t0(&[1.0, 1.0], 2).unwrap(), vec![4, 5]);
}

#[test]
fn num_experts_over_u16_max_rejected() {
    use rustymetal::moe_store::LookaheadRouterWeights;

    let n = usize::from(u16::MAX) + 1; // 65536
    let bad = LookaheadRouterWeights::from_f32(n, 1, vec![0.0; n]);
    let err = bad.validate().unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("invalid argument: moe_lookahead: num_experts ({n}) exceeds u16::MAX")
    );
    let err2 = bad.predict_candidates_t0(&[1.0], 2).unwrap_err();
    assert!(
        err2.to_string().contains(&format!("moe_lookahead: num_experts ({n}) exceeds u16::MAX")),
        "got: {err2}"
    );

    // Other invalid router dimensions fail closed.
    assert!(LookaheadRouterWeights::from_f32(0, 4, vec![]).validate().is_err());
    assert!(LookaheadRouterWeights::from_f32(4, 4, vec![0.0; 15]).validate().is_err());
    let mut bad_grp = LookaheadRouterWeights::from_f32(6, 2, vec![0.0; 12]);
    bad_grp.n_group = 4;
    bad_grp.topk_group = 2;
    assert!(bad_grp.validate().is_err());
    let mut bad_eps = LookaheadRouterWeights::from_f32(4, 2, vec![0.0; 8]);
    bad_eps.rms_norm_eps = f64::NAN;
    assert!(bad_eps.validate().is_err());
}

#[test]
fn lookahead_staging_never_mutates_2q_directory_on_false_positives() {
    use rustymetal::moe_store::{
        ComponentPoolAllocation, ComponentRole, ComponentSource, ComponentSpec, LookaheadConfig,
        LookaheadRouterWeights, MoeOffloadStore, MoeTopologyKind, PartitionedMoePlan,
        PhysicalMoeLayerDesc, PrefillStagingMode, build_logical_schedule, dispatch_arch,
    };
    use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
    use rustymetal::ple_store::RandomAccessBlob;
    use rustymetal::{Array, Dtype, GgufFormat, MatmulImpl};
    use std::collections::BTreeSet;
    use std::sync::Arc;

    struct MemBlob(Vec<u8>);
    impl RandomAccessBlob for MemBlob {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> rustymetal::Result<()> {
            let s = usize::try_from(offset).map_err(|_| rustymetal::Error::Io("off".into()))?;
            let e = s.checked_add(buf.len()).ok_or_else(|| rustymetal::Error::Io("eof".into()))?;
            if e > self.0.len() { return Err(rustymetal::Error::Io("eof".into())); }
            buf.copy_from_slice(&self.0[s..e]);
            Ok(())
        }
    }

    let synth_bytes = |fmt: OffloadWeightFormat, raw_dt: Option<Dtype>, e: usize, rows: usize, cols: usize, seed: u64| -> Vec<u8> {
        let mut s = seed;
        let mut next = || -> u32 { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 32) as u32 };
        match (fmt, raw_dt) {
            (OffloadWeightFormat::Dense(Dtype::BF16), Some(Dtype::F32)) | (OffloadWeightFormat::Dense(Dtype::F32), _) => {
                (0..e * rows * cols).flat_map(|_| (((next() as i32 as f32) / (i32::MAX as f32)) * 0.25).to_le_bytes()).collect()
            }
            (OffloadWeightFormat::Dense(Dtype::BF16), None) => {
                (0..e * rows * cols).flat_map(|_| {
                    let v = ((next() as i32 as f32) / (i32::MAX as f32)) * 0.25;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                }).collect()
            }
            (OffloadWeightFormat::Gguf(gf), _) => {
                let spec = ComponentSpec::from_format("t", fmt, rows, cols).unwrap();
                let rb = spec.raw_expert_bytes / rows;
                let (bpr, bs) = (cols / gf.block_elems(), gf.block_bytes());
                let mut out = vec![0u8; e * rows * rb];
                for r in 0..e * rows {
                    for b in 0..bpr {
                        let off = r * rb + b * bs;
                        for i in 0..bs { out[off + i] = ((next() & 0x3f) as u8) | 1; }
                        let d_b = 0x3000u16.to_le_bytes();
                        match gf {
                            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL => out[off..off + 2].copy_from_slice(&d_b),
                            GgufFormat::Q4K => { out[off..off + 2].copy_from_slice(&d_b); out[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes()); }
                            _ => {}
                        }
                    }
                }
                out
            }
            _ => unreachable!(),
        }
    };

    // Cover verbatim (BF16, Q4_K, Q8_0), repacked single-plane (Q4_0), repacked split-plane + coalesced
    // split gate_up (IQ4_NL), and dense float cast (F32 on disk -> BF16 arena) on both CPU & GPU!
    let cases: &[(OffloadWeightFormat, Option<Dtype>, bool)] = &[
        (OffloadWeightFormat::Dense(Dtype::BF16), None, false),
        (OffloadWeightFormat::Dense(Dtype::BF16), Some(Dtype::F32), false),
        (OffloadWeightFormat::Gguf(GgufFormat::Q4K), None, false),
        (OffloadWeightFormat::Gguf(GgufFormat::Q4_0), None, false),
        (OffloadWeightFormat::Gguf(GgufFormat::Q8_0), None, true),  // verbatim coalesced 1-pread split gate_up!
        (OffloadWeightFormat::Gguf(GgufFormat::IQ4NL), None, true), // planar coalesced 1-pread split gate_up!
    ];
    let (e, top_k, d, inter) = (6usize, 2usize, 256usize, 256usize);
    let make_store = |fmt: OffloadWeightFormat, raw_dt: Option<Dtype>, coalesced: bool, dev: Device, with_la: bool| -> Arc<MoeOffloadStore> {
        let mk_spec = |rows, cols| match raw_dt {
            Some(rd) => ComponentSpec::from_dense_cast("c", rd, Dtype::BF16, rows, cols).unwrap(),
            None => ComponentSpec::from_format("c", fmt, rows, cols).unwrap(),
        };
        let (s_gu, s_dn) = (mk_spec(inter, d), mk_spec(d, inter));
        let mut layers = Vec::new();
        for pl in 0..2u16 {
            let comps = if coalesced {
                let raw_gu = synth_bytes(fmt, raw_dt, e, 2 * inter, d, 100 + pl as u64);
                let b_gu: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(raw_gu));
                let b_dn: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(synth_bytes(fmt, raw_dt, e, d, inter, 200 + pl as u64)));
                vec![
                    ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&b_gu), source_id: pl as usize * 3 + 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes * 2, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: b_gu, source_id: pl as usize * 3 + 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes * 2, expert_inner_offset_bytes: s_gu.raw_expert_bytes, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: b_dn, source_id: pl as usize * 3 + 2, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                ]
            } else {
                let bg: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(synth_bytes(fmt, raw_dt, e, inter, d, 10 + pl as u64)));
                let bu: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(synth_bytes(fmt, raw_dt, e, inter, d, 20 + pl as u64)));
                let bd: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(synth_bytes(fmt, raw_dt, e, d, inter, 30 + pl as u64)));
                vec![
                    ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: bg, source_id: pl as usize * 3 + 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: bu, source_id: pl as usize * 3 + 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: bd, source_id: pl as usize * 3 + 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: raw_dt, extent_segments: Vec::new() },
                ]
            };
            layers.push(PhysicalMoeLayerDesc { phys_layer: pl, topology: MoeTopologyKind::SplitGateUpDown, visit_count_per_forward: 1, num_experts: e, top_k, components: comps });
        }
        let bank_bytes = layers[0].aligned_bank_bytes().unwrap();
        let mut pools = BTreeMap::new();
        for s in [s_gu, s_dn] {
            pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 6, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
        }
        let plan = PartitionedMoePlan {
            resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
            component_pools: pools, max_layer_arena_bytes: bank_bytes,
            prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes }, total_pool_bytes: 0,
        };
        let la_cfg = with_la.then(|| {
            // Router for layer 1 strongly predicts experts [4, 5] when h[0] > 0 (false positive on step 0,
            // true hit on step 1!).
            let mut w = vec![0.0f32; e * d];
            w[4 * d] = 10.0;
            w[5 * d] = 8.0;
            let mut routers = BTreeMap::new();
            routers.insert(1u16, LookaheadRouterWeights::from_f32(e, d, w));
            let sched = build_logical_schedule(2, &[0u16, 1].into_iter().collect(), None);
            let mut cfg = LookaheadConfig::new(sched, routers);
            cfg.staging_budget_bytes = 8 * 1024 * 1024;
            cfg
        });
        MoeOffloadStore::new_with_lookahead(OffloadRung::HybridMoePool, layers, &plan, dev, la_cfg).unwrap()
    };

    for &(fmt, raw_dt, coalesced) in cases {
        for dev in [Device::Cpu, Device::Gpu] {
            let s_off = make_store(fmt, raw_dt, coalesced, dev, false);
            let s_on = make_store(fmt, raw_dt, coalesced, dev, true);
            // Step 0 (false positive: lookahead predicts [4, 5], actual picks [0, 1]) +
            // Step 1 (true hit: lookahead predicts [4, 5], actual picks [4, 5]) + Step 2 (mixed [1, 4]).
            let seq: &[([u32; 2], [u32; 2])] = &[([0, 1], [0, 1]), ([2, 3], [4, 5]), ([0, 2], [1, 4])];
            for (step, &(i0, i1)) in seq.iter().enumerate() {
                let mut h_vals = vec![0.05f32; top_k * d];
                for k in 0..top_k { h_vals[k * d] = 1.0 + step as f32 * 0.1; }
                let hb = Array::from_slice(&h_vals, &[1, top_k, d], dev).unwrap().astype(Dtype::BF16);
                let idx0 = Array::from_indices(&i0, &[1, top_k], dev).unwrap();
                let idx1 = Array::from_indices(&i1, &[1, top_k], dev).unwrap();

                let y0_off = dispatch_arch::run_sparse_moe(&s_off.handle_for(0, ComponentRole::Down).unwrap(), &hb, &idx0, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                let y0_on = dispatch_arch::run_sparse_moe(&s_on.handle_for(0, ComponentRole::Down).unwrap(), &hb, &idx0, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                assert_eq!(y0_on.to_bits().unwrap(), y0_off.to_bits().unwrap(), "L0 0-ULP mismatch ({fmt:?}, {dev:?})");
                // Allow background lookahead worker to stage predictions before layer 1 runs.
                std::thread::sleep(std::time::Duration::from_millis(5));
                let y1_off = dispatch_arch::run_sparse_moe(&s_off.handle_for(1, ComponentRole::Down).unwrap(), &y0_off, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                let y1_on = dispatch_arch::run_sparse_moe(&s_on.handle_for(1, ComponentRole::Down).unwrap(), &y0_on, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                assert_eq!(y1_on.to_bits().unwrap(), y1_off.to_bits().unwrap(), "L1 0-ULP mismatch ({fmt:?}, {dev:?}, step={step})");
                assert_eq!(
                    s_on.directory_snapshot(),
                    s_off.directory_snapshot(),
                    "MoeSlotDirectory state diverged with lookahead ON vs OFF ({fmt:?}, {dev:?}, step={step})"
                );
            }
            let st = s_on.lookahead_stats().unwrap();
            assert!(st.predictions_dispatched >= 4, "lookahead must have dispatched predictions: {st:?}");
            assert!(st.staged_hits >= 2 && st.staged_misses >= 2, "expected both hits & false positives: {st:?}");
            assert!(st.cold_misses_hidden >= 1, "expected at least one cold miss hidden by staging: {st:?}");
        }
    }
}

#[test]
fn lookahead_worker_panic_no_deadlock_and_drop_joins() {
    use rustymetal::moe_store::{
        ComponentRole, ComponentSource, ComponentSpec, LookaheadStagingPool, MoeTopologyKind,
        PhysicalMoeLayerDesc,
    };
    use rustymetal::offload::OffloadWeightFormat;
    use rustymetal::ple_store::RandomAccessBlob;
    use rustymetal::Dtype;
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    struct PanicBlob(Arc<Barrier>);
    impl RandomAccessBlob for PanicBlob {
        fn read_exact_at(&self, _offset: u64, _buf: &mut [u8]) -> rustymetal::Result<()> {
            self.0.wait();
            std::thread::sleep(Duration::from_millis(10));
            panic!("simulated background lookahead worker panic");
        }
    }

    let panic_entered = Arc::new(Barrier::new(2));
    let spec = ComponentSpec::from_format("p", OffloadWeightFormat::Dense(Dtype::BF16), 8, 8).unwrap();
    let desc_panic = PhysicalMoeLayerDesc {
        phys_layer: 1, topology: MoeTopologyKind::UpDownOnly, visit_count_per_forward: 1, num_experts: 4, top_k: 1,
        components: vec![ComponentSource { role: ComponentRole::Down, spec, blob: Arc::new(PanicBlob(Arc::clone(&panic_entered))), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() }],
    };
    let pool = LookaheadStagingPool::new(8 * 1024 * 1024);
    assert_eq!(pool.stage_predictions(&desc_panic, &[0]), 1);
    panic_entered.wait(); // Worker is actively inside read_exact_at for expert 0 and about to panic.
    // Calling fulfill_true_misses on the active panicking expert enters done_cv.wait() and MUST wake promptly via RAII PanicGuard.
    let t0 = Instant::now();
    let (fulfilled, _) = pool.fulfill_true_misses(1, &[0]);
    assert!(t0.elapsed() < Duration::from_secs(2), "fulfill_true_misses deadlocked on worker panic");
    assert!(fulfilled.is_empty());
    assert!(pool.worker_panicked(), "PanicGuard must record worker panic");
    assert_eq!(pool.stage_predictions(&desc_panic, &[1]), 0, "panicked pool must fail-safe to no-op");
    drop(pool); // Drop must join panicked thread cleanly without double-panic!

    // Non-blocking false-positive abandon: worker blocks on expert 0 (false positive); fulfill for expert 1
    // MUST return immediately without waiting on expert 0's barrier, then Drop joins once barrier releases.
    struct BlockingBlob { entered: Arc<Barrier>, release: Arc<Barrier> }
    impl RandomAccessBlob for BlockingBlob {
        fn read_exact_at(&self, _offset: u64, buf: &mut [u8]) -> rustymetal::Result<()> {
            self.entered.wait();
            self.release.wait();
            buf.fill(0x11);
            Ok(())
        }
    }
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let desc_block = PhysicalMoeLayerDesc {
        phys_layer: 2, topology: MoeTopologyKind::UpDownOnly, visit_count_per_forward: 1, num_experts: 4, top_k: 1,
        components: vec![ComponentSource { role: ComponentRole::Down, spec, blob: Arc::new(BlockingBlob { entered: Arc::clone(&entered), release: Arc::clone(&release) }), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() }],
    };
    let pool2 = LookaheadStagingPool::new(8 * 1024 * 1024);
    assert_eq!(pool2.stage_predictions(&desc_block, &[0, 2]), 2);
    entered.wait(); // Worker is now actively blocked inside read_exact_at for false positive expert 0.
    let t1 = Instant::now();
    let (fulfilled2, abandoned2) = pool2.fulfill_true_misses(2, &[1]); // True miss is expert 1 != 0!
    assert!(t1.elapsed() < Duration::from_millis(500), "fulfill_true_misses stalled on false positive!");
    assert!(fulfilled2.is_empty());
    assert_eq!(abandoned2, 1, "queued false positive expert 2 must be abandoned immediately");
    release.wait(); // Unblock worker so Drop can join cleanly.
    drop(pool2);
}
