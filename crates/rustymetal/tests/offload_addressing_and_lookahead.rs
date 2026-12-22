#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Slice 1 addressing & `EngramContextCursor` tests (`approved-spec.md` §3 Slice 1):
//! - 36-byte `Copy` `EngramContextCursor` chunked-prefill == full-sequence parity and $O(1)$ MTP
//!   draft rejection rollback.
//! - Direct delegation of `AddressingScheme::Qwen4Native` to `reference::qwen4::ple_ngram_rows`.
//! - Fail-closed `UnknownTable`, odd-multiplier, prime-modulus, disjoint head-range, `TokenOutOfVocab`,
//!   `Direct1Gram` OOV -> `None` -> `+0.0`, and `parse_engram_metadata` (`engram.vocab_map` required).

#[path = "support/tmp_path.rs"]
mod tmp_path;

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
