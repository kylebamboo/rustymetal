#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verification tests for T0 `MXFP8` (`E4M3FN` + `UE8M0`), `FP8 + F32` block-scale (`block_m > 1`),
//! and `BF16` frozen-scale subspace rounding-error feedback (`crates/reference/src/mxfp8.rs`).

use reference::fp::{CANONICAL_NAN_F32, bf16_to_f32, f32_to_bf16};
use reference::mxfp8::{
    E4M3FN_MAX_FINITE, Mxfp8FeedbackOpts, apply_mxfp8_low_rank_feedback_t0, decode_e4m3fn,
    decode_mxfp8_block32, decode_ue8m0, encode_e4m3fn_rne, encode_e4m3fn_rne_saturating,
    normalize_factor_to_dim_by_r, patch_bf16_in_place, patch_fp8_bf16scale_in_place,
    patch_fp8_f32scale_in_place,
};
use reference::rng::Rng;

#[test]
fn e4m3fn_exhaustive_roundtrip_ties_subnormals_and_ue8m0_exactness() {
    // 1. Exhaustive u8 (0..=255) round-trip of decode_e4m3fn / encode_e4m3fn_rne.
    for b in 0..=u8::MAX {
        let f = decode_e4m3fn(b);
        if b == 0x7f || b == 0xff {
            assert_eq!(f.to_bits(), CANONICAL_NAN_F32, "byte {b:#04x} must decode to canonical NaN");
            assert!(encode_e4m3fn_rne(f).is_err(), "encode_e4m3fn_rne must reject NaN");
            assert!(encode_e4m3fn_rne_saturating(f).is_err(), "saturating encoder must reject NaN");
        } else {
            assert!(f.is_finite(), "byte {b:#04x} must be finite");
            assert!(f.abs() <= E4M3FN_MAX_FINITE, "byte {b:#04x} exceeds 448.0");
            let enc = encode_e4m3fn_rne(f).unwrap();
            let enc_sat = encode_e4m3fn_rne_saturating(f).unwrap();
            assert_eq!(enc, b, "round-trip mismatch at {b:#04x} (val={f})");
            assert_eq!(enc_sat, b, "saturating round-trip mismatch at {b:#04x} (val={f})");
            assert_ne!(enc, 0x7f);
            assert_ne!(enc, 0xff);
        }
    }

    // 2. Max finite +-448.0, overflow rejection vs saturating clamp, Inf rejection.
    assert_eq!(decode_e4m3fn(0x7e), 448.0);
    assert_eq!(decode_e4m3fn(0xfe), -448.0);
    assert_eq!(encode_e4m3fn_rne(448.0).unwrap(), 0x7e);
    assert_eq!(encode_e4m3fn_rne(-448.0).unwrap(), 0xfe);
    assert!(encode_e4m3fn_rne(448.5).is_err());
    assert!(encode_e4m3fn_rne(-500.0).is_err());
    assert!(encode_e4m3fn_rne(f32::INFINITY).is_err());
    assert!(encode_e4m3fn_rne(f32::NEG_INFINITY).is_err());
    assert!(encode_e4m3fn_rne_saturating(f32::INFINITY).is_err());
    assert!(encode_e4m3fn_rne_saturating(f32::NEG_INFINITY).is_err());
    assert_eq!(encode_e4m3fn_rne_saturating(448.5).unwrap(), 0x7e);
    assert_eq!(encode_e4m3fn_rne_saturating(1.0e9).unwrap(), 0x7e);
    assert_eq!(encode_e4m3fn_rne_saturating(-1.0e9).unwrap(), 0xfe);

    // 3. Exact RNE tie-to-even midpoints (normal & subnormal).
    // Normal: 1.0 (0x38, even) vs 1.125 (0x39, odd) -> midpoint 1.0625 ties to even (0x38).
    assert_eq!(encode_e4m3fn_rne(1.0625).unwrap(), 0x38);
    // 1.125 (0x39, odd) vs 1.25 (0x3a, even) -> midpoint 1.1875 ties to even (0x3a).
    assert_eq!(encode_e4m3fn_rne(1.1875).unwrap(), 0x3a);
    // Subnormal: 0 (0x00, even) vs 2^-9 (0x01, odd) -> midpoint 2^-10 ties to even (0x00).
    let half_min_sub = f32::from_bits(0x3a80_0000); // 2^-10
    assert_eq!(encode_e4m3fn_rne(half_min_sub).unwrap(), 0x00);
    assert_eq!(encode_e4m3fn_rne(-half_min_sub).unwrap(), 0x80);
    assert_eq!(encode_e4m3fn_rne(f32::from_bits(0x3a80_0001)).unwrap(), 0x01);
    // Subnormal 1*2^-9 (odd) vs 2*2^-9 (even) -> midpoint 1.5*2^-9 ties to 0x02.
    assert_eq!(encode_e4m3fn_rne(1.5 / 512.0).unwrap(), 0x02);
    // Subnormal 7*2^-9 (0x07, odd) vs min normal 8*2^-9 = 1/64 (0x08, even) -> midpoint 7.5/512 -> 0x08.
    assert_eq!(encode_e4m3fn_rne(7.5 / 512.0).unwrap(), 0x08);

    // 4. Exact UE8M0 scale decoding (`e == 0` -> exact 2^-127 subnormal 0x0040_0000; 0xff -> Err).
    assert_eq!(decode_ue8m0(0xff), Err("UE8M0 NaN scale 0xff"));
    let s0 = decode_ue8m0(0x00).unwrap();
    assert_eq!(s0.to_bits(), 0x0040_0000);
    assert_eq!(f64::from(s0), f64::from_bits(0x3800_0000_0000_0000)); // exact 2^-127 in f64
    assert_eq!(decode_ue8m0(127).unwrap().to_bits(), 1.0_f32.to_bits());
    assert_eq!(decode_ue8m0(128).unwrap().to_bits(), 2.0_f32.to_bits());
    assert_eq!(decode_ue8m0(254).unwrap().to_bits(), (254u32 << 23));

    // 5. decode_mxfp8_block32 exact decode and NaN rejections.
    let mut blk = [0x38u8; 32]; // 1.0
    blk[1] = 0xb8; // -1.0
    let dec = decode_mxfp8_block32(&blk, 128).unwrap(); // scale 2.0
    assert_eq!(dec[0], 2.0);
    assert_eq!(dec[1], -2.0);
    assert_eq!(decode_mxfp8_block32(&blk, 0xff), Err("UE8M0 NaN scale 0xff"));
    blk[5] = 0x7f;
    assert!(decode_mxfp8_block32(&blk, 127).is_err());
}

fn make_synthetic_mxfp8(m: usize, n: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let blocks_per_row = n / 32;
    let mut w_bytes = vec![0u8; m * n];
    let mut scales = vec![0u8; m * blocks_per_row];
    for i in 0..m {
        for b in 0..blocks_per_row {
            // Realistic block scale near 2^-4 .. 2^-2 (UE8M0 123..=125), giving E4M3 values
            // well inside +-448 so almost all blocks stay frozen without bumping.
            let e = 123u8 + ((i * 7 + b * 13) % 3) as u8;
            scales[i * blocks_per_row + b] = e;
            let s = f64::from(decode_ue8m0(e).unwrap());
            for j in 0..32 {
                let val = rng.uniform(-16.0, 16.0) as f64 * s;
                let qb = encode_e4m3fn_rne_saturating((val / s) as f32).unwrap();
                w_bytes[i * n + b * 32 + j] = qb;
            }
        }
    }
    (w_bytes, scales)
}

fn decode_full_mxfp8(w_bytes: &[u8], scales: &[u8], m: usize, n: usize) -> Vec<f64> {
    let bpr = n / 32;
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for b in 0..bpr {
            let s = f64::from(decode_ue8m0(scales[i * bpr + b]).unwrap());
            for j in 0..32 {
                let wb = w_bytes[i * n + b * 32 + j];
                assert_ne!(wb, 0x7f);
                assert_ne!(wb, 0xff);
                out[i * n + b * 32 + j] = f64::from(decode_e4m3fn(wb)) * s;
            }
        }
    }
    out
}

#[test]
fn mxfp8_4round_feedback_beats_naive_1round_rtn_on_256x512_rank4() {
    let (m, n, r) = (256usize, 512usize, 4usize);
    let (w0_bytes, s0_bytes) = make_synthetic_mxfp8(m, n, 0x51a7_4201);
    let w0_f64 = decode_full_mxfp8(&w0_bytes, &s0_bytes, m, n);

    // Build rank-4 distributed update ΔW = P Q^T with per-entry magnitude ~0.32 of an E4M3 step
    // (below half a step, so naive 1-round RTN loses > 25% of target gain while 4-round frozen-scale
    // feedback recovers [0.985, 1.015] with < 2% blocks bumped).
    let mut rng = Rng::new(0x9e37_79b9);
    let mut q = vec![0.0_f64; n * r];
    for x in &mut q {
        *x = rng.uniform(-1.0, 1.0) as f64;
    }
    let mut p = vec![0.0_f64; m * r];
    for x in &mut p {
        *x = (rng.uniform(-1.0, 1.0) as f64) * 0.035;
    }

    // Naive 1-round RTN.
    let mut w1 = w0_bytes.clone();
    let mut s1 = s0_bytes.clone();
    let audit1 = apply_mxfp8_low_rank_feedback_t0(
        &mut w1,
        &mut s1,
        m,
        n,
        &p,
        &q,
        r,
        Mxfp8FeedbackOpts { rounds: 1, max_scale_bump: 1 },
    )
    .unwrap();
    assert!(
        audit1.gain_ratio.is_finite() && audit1.gain_ratio < 0.75,
        "expected naive 1-round RTN to lose > 25% gain, got gain_ratio={}",
        audit1.gain_ratio
    );
    assert!(
        audit1.target_gain_max.is_finite() && audit1.target_gain_max < 0.75,
        "expected naive 1-round RTN target_gain_max < 0.75, got {}",
        audit1.target_gain_max
    );

    // 4-round frozen-scale subspace error feedback.
    let mut w4 = w0_bytes.clone();
    let mut s4 = s0_bytes.clone();
    let audit4 = apply_mxfp8_low_rank_feedback_t0(
        &mut w4,
        &mut s4,
        m,
        n,
        &p,
        &q,
        r,
        Mxfp8FeedbackOpts::default(),
    )
    .unwrap();
    assert!(
        audit4.target_gain_min.is_finite() && audit4.target_gain_min >= 0.985,
        "4-round target_gain_min {} < 0.985",
        audit4.target_gain_min
    );
    assert!(
        audit4.target_gain_max.is_finite() && audit4.target_gain_max <= 1.015,
        "4-round target_gain_max {} > 1.015",
        audit4.target_gain_max
    );
    assert!(
        audit4.gain_ratio >= 0.985 && audit4.gain_ratio <= 1.015,
        "4-round gain_ratio {} outside [0.985, 1.015]",
        audit4.gain_ratio
    );
    assert_eq!(audit4.total_blocks, m * (n / 32));
    assert!(
        (audit4.blocks_bumped as f64) / (audit4.total_blocks as f64) < 0.02,
        "blocks_bumped {}/{} >= 2%",
        audit4.blocks_bumped,
        audit4.total_blocks
    );
    assert!(!w4.iter().any(|&b| b == 0x7f || b == 0xff), "emitted E4M3FN NaN byte");
    assert!(!s4.contains(&0xff), "emitted UE8M0 NaN scale");

    // Independently verify gain_ratio directly from reloaded MXFP8 bytes.
    let w4_f64 = decode_full_mxfp8(&w4, &s4, m, n);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let mut dw_tgt = 0.0_f64;
            for a in 0..r {
                dw_tgt += p[i * r + a] * q[j * r + a];
            }
            let dw_got = w4_f64[i * n + j] - w0_f64[i * n + j];
            num += dw_got * dw_tgt;
            den += dw_tgt * dw_tgt;
        }
    }
    let reloaded_gain = num / den;
    assert!(
        (reloaded_gain - audit4.gain_ratio).abs() <= 1e-12,
        "reloaded gain {reloaded_gain} != audit.gain_ratio {}",
        audit4.gain_ratio
    );
}

#[test]
fn mxfp8_fail_closed_refusals_and_factor_normalization() {
    let (m, n, r) = (8usize, 64usize, 2usize);
    let (w_orig, s_orig) = make_synthetic_mxfp8(m, n, 7);
    let p_ok = vec![0.01_f64; m * r];
    let mut q_ok = vec![0.0_f64; n * r];
    for j in 0..n {
        q_ok[j * r] = if j < 32 { 1.0 } else { 0.0 };
        q_ok[j * r + 1] = if j >= 32 { 1.0 } else { 0.0 };
    }

    // 1. Rank-deficient Q (duplicate columns).
    let mut q_collinear = vec![0.0_f64; n * r];
    for j in 0..n {
        q_collinear[j * r] = 1.0;
        q_collinear[j * r + 1] = 2.0;
    }
    let (mut w, mut s) = (w_orig.clone(), s_orig.clone());
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &p_ok, &q_collinear, r, Mxfp8FeedbackOpts::default())
            .is_err()
    );
    assert_eq!(w, w_orig);
    assert_eq!(s, s_orig);

    // 2. NaN and Inf in P / Q.
    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p_bad = p_ok.clone();
        p_bad[0] = bad_val;
        assert!(
            apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &p_bad, &q_ok, r, Mxfp8FeedbackOpts::default())
                .is_err()
        );
        let mut q_bad = q_ok.clone();
        q_bad[1] = bad_val;
        assert!(
            apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &p_ok, &q_bad, r, Mxfp8FeedbackOpts::default())
                .is_err()
        );
    }

    // 3. 0xff scale & 0x7f/0xff weight byte.
    let mut s_nan = s_orig.clone();
    s_nan[3] = 0xff;
    let err_s = apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s_nan, m, n, &p_ok, &q_ok, r, Mxfp8FeedbackOpts::default())
        .unwrap_err();
    assert_eq!(err_s, "UE8M0 NaN scale 0xff");

    let mut w_nan = w_orig.clone();
    w_nan[17] = 0x7f;
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w_nan, &mut s, m, n, &p_ok, &q_ok, r, Mxfp8FeedbackOpts::default())
            .is_err()
    );

    // 4. n % 32 != 0 and invalid rank / rounds.
    let mut w_bad_n = vec![0x38u8; m * 48];
    let mut s_bad_n = vec![127u8; m];
    let q_bad_n = vec![1.0_f64; 48];
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w_bad_n, &mut s_bad_n, m, 48, &vec![0.01; m], &q_bad_n, 1, Mxfp8FeedbackOpts::default())
            .is_err()
    );
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &[], &[], 0, Mxfp8FeedbackOpts::default())
            .is_err()
    );
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &vec![0.0; m * 33], &vec![1.0; n * 33], 33, Mxfp8FeedbackOpts::default())
            .is_err()
    );
    assert!(
        apply_mxfp8_low_rank_feedback_t0(&mut w, &mut s, m, n, &p_ok, &q_ok, r, Mxfp8FeedbackOpts { rounds: 0, max_scale_bump: 1 })
            .is_err()
    );

    // 5. normalize_factor_to_dim_by_r handles both [dim, r] and transposed [r, dim].
    let raw_r_by_d = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
    let (norm, rank) = normalize_factor_to_dim_by_r(&raw_r_by_d, &[2, 3], 3).unwrap();
    assert_eq!(rank, 2);
    assert_eq!(norm, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let (same, rank2) = normalize_factor_to_dim_by_r(&norm, &[3, 2], 3).unwrap();
    assert_eq!(rank2, 2);
    assert_eq!(same, norm);
    assert!(normalize_factor_to_dim_by_r(&raw_r_by_d, &[2, 3], 4).is_err());
}

#[test]
fn fp8_f32scale_block_m_gt_1_bumped_tile_reencodes_zero_edit_row_without_snowballing() {
    let (m, n, block_m, block_n, r) = (256usize, 256usize, 128usize, 128usize, 1usize);
    let mut rng = Rng::new(0x1234_5678);
    let mut w_bytes = vec![0u8; m * n];
    let orig_scales = vec![0.01_f32; 4]; // 2x2 grid of [128, 128] tiles; max representable = 4.48
    for i in 0..m {
        for j in 0..n {
            let val = rng.uniform(-2.0, 2.0);
            w_bytes[i * n + j] = encode_e4m3fn_rne_saturating(val / 0.01_f32).unwrap();
        }
    }
    // Place explicit values near +4.16 (0x7d = 416 * 0.01) on row 0 col 0 and row 2 col 0
    // (both inside tile (0, 0)), and deterministic non-zero values on zero-edit row 1.
    w_bytes[0] = 0x7d; // 416 * 0.01 = 4.16
    w_bytes[2 * n] = 0x7d; // 416 * 0.01 = 4.16
    let row1_orig_tile0: Vec<f64> = (0..128)
        .map(|j| f64::from(decode_e4m3fn(w_bytes[n + j])) * 0.01_f64)
        .collect();
    let row1_orig_tile1_bytes = w_bytes[n + 128..n + 256].to_vec();

    // Two nonzero rows inside tile (0, 0):
    // - row 0 pushes 4.16 + 2.5 = 6.66 (needs scale >= 6.66 / 448 = 0.014866)
    // - row 2 pushes 4.16 + 3.5 = 7.66 (needs scale >= 7.66 / 448 = 0.017098)
    // Row 1 has p[1] == 0.0! If row 2 erroneously decoded using row 0's bumped scale instead of
    // orig_scales[0], it would see 416 * 0.01487 + 3.5 = 9.69 and snowball to cap 0.02!
    let mut p = vec![0.0_f64; m * r];
    p[0] = 2.5;
    p[2] = 3.5;
    let mut q = vec![0.0_f64; n * r];
    q[0] = 1.0;

    let mut scales = orig_scales.clone();
    let audit = patch_fp8_f32scale_in_place(
        &mut w_bytes,
        &mut scales,
        m,
        n,
        block_m,
        block_n,
        &p,
        &q,
        r,
        Mxfp8FeedbackOpts { rounds: 4, max_scale_bump: 1 },
    )
    .unwrap();

    // Guard 1 & 2: exact bumped tile count (1 of 4), final scale matches row 2 peak without snowballing.
    let expected_min_scale = (7.66_f64 / 448.0_f64) as f32;
    assert_eq!(audit.total_blocks, 4);
    assert_eq!(audit.blocks_bumped, 1, "expected exactly 1 bumped tile, got {}", audit.blocks_bumped);
    assert!(
        scales[0] >= expected_min_scale && scales[0] < 0.0175_f32,
        "expected tile (0,0) scale near {expected_min_scale} (not snowballed to 0.02), got {}",
        scales[0]
    );
    assert_eq!(scales[1..4], orig_scales[1..4]);

    // Guard 3: zero-edit row 1 in bumped tile (0, 0) MUST be re-encoded against scales[0]
    // (if skipped, its decoded values would be silently inflated by scales[0]/0.01 ~= 1.49x!).
    let mut max_rel = 0.0_f64;
    for j in 0..128 {
        let orig_v = row1_orig_tile0[j];
        let new_v = f64::from(decode_e4m3fn(w_bytes[n + j])) * f64::from(scales[0]);
        assert!(new_v.is_finite());
        if orig_v.abs() > 0.25 {
            let rel = (new_v - orig_v).abs() / orig_v.abs();
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }
    assert!(
        max_rel < 0.08,
        "zero-edit row 1 in bumped tile (0,0) drifted too much (max_rel={max_rel}; would be ~0.49 if skipped)"
    );
    // Unbumped tile (0, 1) of zero-edit row 1 stays 0-ULP bit-identical.
    assert_eq!(w_bytes[n + 128..n + 256], row1_orig_tile1_bytes);
}

#[test]
fn bf16_1round_exact_single_rdt_and_2round_feedback() {
    let (m, n, r) = (64usize, 256usize, 2usize);
    let mut rng = Rng::new(0xbeef_cafe);
    let orig: Vec<u16> = (0..m * n).map(|_| f32_to_bf16(rng.uniform(-2.0, 2.0))).collect();
    let p: Vec<f64> = (0..m * r).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.015).collect();
    let q: Vec<f64> = (0..n * r).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();

    // 1-round exact single-R_bf16 matches direct f64 -> single_rdt 0-ULP.
    let mut w1 = orig.clone();
    let audit1 = patch_bf16_in_place(&mut w1, m, n, &p, &q, r, 1).unwrap();
    assert_eq!(audit1.blocks_bumped, 0);
    assert_eq!(audit1.total_blocks, 0);
    for i in 0..m {
        for j in 0..n {
            let mut delta = 0.0_f64;
            for a in 0..r {
                delta += p[i * r + a] * q[j * r + a];
            }
            let want = f32_to_bf16((f64::from(bf16_to_f32(orig[i * n + j])) + delta) as f32);
            assert_eq!(w1[i * n + j], want, "0-ULP BF16 mismatch at ({i}, {j})");
        }
    }

    // 2-round BF16 feedback achieves tight subspace gain.
    let mut w2 = orig.clone();
    let audit2 = patch_bf16_in_place(&mut w2, m, n, &p, &q, r, 2).unwrap();
    assert!(
        audit2.target_gain_min >= 0.99 && audit2.target_gain_max <= 1.01,
        "2-round BF16 gain [{}, {}] outside [0.99, 1.01]",
        audit2.target_gain_min,
        audit2.target_gain_max
    );
}

#[test]
fn fp8_bf16scale_prequantizes_scale_before_feedback_and_audit() {
    // Witness: 1-element edit pushing max E4M3FN (+448.0 * s0) slightly above the ceiling by less
    // than half a BF16 ULP of scale. Fitting an F32 scale and post-rounding to BF16 would drop
    // the bump and reload gain ~0 while reporting gain ~1. Pre-freezing the BF16 scale guarantees
    // reloaded bytes and reported audit agree to <= 1e-12.
    let (m, n, bm, bn, r) = (4usize, 4usize, 4usize, 4usize, 1usize);
    let s0_bf16 = f32_to_bf16(1.0_f32); // 0x3f80 = 1.0, next BF16 is 0x3f81 = 1.0078125
    let s0 = f64::from(bf16_to_f32(s0_bf16));
    let mut w_bytes = vec![0x00u8; m * n];
    w_bytes[0] = 0x7e; // +448.0 * 1.0 = 448.0
    let w_orig: Vec<f64> = w_bytes.iter().map(|&b| f64::from(decode_e4m3fn(b)) * s0).collect();

    // Push element (0, 0) from 448.0 to 449.0 (needs scale 449/448 = 1.00223 < midpoint 1.00390625
    // of BF16 1.0 and 1.0078125).
    let mut p = vec![0.0_f64; m * r];
    p[0] = 1.0;
    let mut q = vec![0.0_f64; n * r];
    q[0] = 1.0;

    let mut scales_bf16 = vec![s0_bf16];
    let audit = patch_fp8_bf16scale_in_place(
        &mut w_bytes,
        &mut scales_bf16,
        m,
        n,
        bm,
        bn,
        &p,
        &q,
        r,
        Mxfp8FeedbackOpts { rounds: 4, max_scale_bump: 1 },
    )
    .unwrap();

    assert_eq!(audit.blocks_bumped, 1);
    assert_eq!(scales_bf16[0], s0_bf16 + 1, "scale must bump to exact next BF16 step 1.0078125");

    let s1 = f64::from(bf16_to_f32(scales_bf16[0]));
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let tgt = p[i] * q[j];
            let got = f64::from(decode_e4m3fn(w_bytes[i * n + j])) * s1 - w_orig[i * n + j];
            num += got * tgt;
            den += tgt * tgt;
        }
    }
    let reloaded_gain = num / den;
    assert!(
        (reloaded_gain - audit.gain_ratio).abs() <= 1e-12,
        "reloaded gain {reloaded_gain} != reported audit.gain_ratio {}",
        audit.gain_ratio
    );
    assert!(reloaded_gain > 0.0, "reloaded BF16 sidecar edit must not vanish");
}
