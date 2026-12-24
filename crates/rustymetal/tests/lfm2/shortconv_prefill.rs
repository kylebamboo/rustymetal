//! Prefill (`T >= 2`) contract tests for `Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_prefill`,
//! `docs/FP_CONTRACT_LFM2.md` §5.1): parity matrix across `B`, `T`, `K`, `D`, `T < K - 1` bit-exact
//! `uint` `PAST` copy, `K > MAX_K_LOCAL (8)` global fallback, `t1_lfm2_canon_f32` NaN canonicalization,
//! repeat-run GPU `to_bits()` determinism, and multi-step prefill -> decode state chaining.

use super::fast_decode::prim_count;
use super::*;
use rustymetal::{Array, BinaryOp};

fn f32_ulp_diff(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) {
        return 0;
    }
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_sign_negative() != b.is_sign_negative() {
        return u32::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn lfm2_shortconv_prefill_parity_matrix_nan_and_chaining() {
    let _g = serial();
    let mut rng = Rng::new(0x1f22_9ef1);

    let check_case = |rng: &mut Rng, b: usize, t: usize, k: usize, d: usize, check_mutation: bool| {
        let mut proj_v = vec![0.0f32; b * t * 3 * d];
        for bi in 0..b {
            for ti in 0..t {
                let base = (bi * t + ti) * 3 * d;
                for di in 0..d {
                    let idx = (bi * t + ti) * d + di;
                    let (bv, cv, xv) = match idx & 15 {
                        0 => (f32::from_bits(1 + (idx as u32 & 0x7ff)), rng.uniform(0.2, 2.0), rng.uniform(-3.0, 3.0)),
                        1 => (-0.0f32, f32::from_bits(0x8000_0000 | (1 + (idx as u32 & 0xff))), rng.uniform(0.1, 4.0)),
                        2 => (2.0f32.powi(-63), rng.uniform(-2.0, 2.0), rng.uniform(-1.5, 1.5) * 2.0f32.powi(-63)),
                        3..=10 => (rng.uniform(0.05, 2.5), rng.uniform(0.05, 2.5), rng.uniform(0.05, 2.5)),
                        _ => (rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0)),
                    };
                    proj_v[base + di] = bv;
                    proj_v[base + d + di] = cv;
                    proj_v[base + 2 * d + di] = xv;
                }
            }
        }
        let mut past_v = vec![0.0f32; b * (k - 1) * d];
        for (i, slot) in past_v.iter_mut().enumerate() {
            *slot = match i & 7 {
                0 => f32::from_bits(0x0000_0123 + (i as u32 & 0xfff)),
                1 => -0.0f32,
                2..=5 => rng.uniform(0.05, 2.5),
                _ => rng.uniform(-2.5, 2.5),
            };
        }
        let mut w_v = vec![0.0f32; d * k];
        for (i, slot) in w_v.iter_mut().enumerate() {
            *slot = if (i / k) & 1 == 0 { rng.uniform(0.05, 2.0) } else { rng.uniform(-2.0, 2.0) };
        }

        let proj = Array::from_slice(&proj_v, &[b, t, 3 * d], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[b, k - 1, d], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[d, k], Device::Gpu).unwrap();

        let (y_fast, next_fast) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        assert_eq!(prim_count(&[&y_fast, &next_fast], "FastLfm2ShortConv"), 1);
        assert_eq!(y_fast.shape(), &[b, t, d]);
        assert_eq!(next_fast.shape(), &[b, k - 1, d]);

        let part = |i: usize| proj.try_slice(-1, i * d, (i + 1) * d).unwrap();
        let bx_ref = part(0).try_binary(&part(2), BinaryOp::Mul).unwrap();
        let xp_ref = Array::try_concatenate(&[&past, &bx_ref], 1).unwrap();
        let next_ref = xp_ref.try_slice(1, t, t + k - 1).unwrap().try_copy().unwrap();
        let y_ref = part(1)
            .try_binary(&rustymetal::linear::causal_conv(&xp_ref, &conv_w).unwrap(), BinaryOp::Mul)
            .unwrap();

        // 1. Persistent `next` state MUST be 0-ULP bit-identical (`to_bits()`), including `T < K - 1` PAST copy.
        let next_fast_bits = next_fast.to_bits().unwrap();
        let next_ref_bits = next_ref.to_bits().unwrap();
        assert_eq!(
            next_fast_bits, next_ref_bits,
            "B={b} T={t} K={k} D={d}: next conv state must be 0-ULP bit-identical"
        );

        // 2. `y = c * conv`: <= 4 ULP on non-cancelling channels, tap-magnitude bound under cancellation.
        let yf = y_fast.to_vec().unwrap();
        let yr = y_ref.to_vec().unwrap();
        let bx_vec = bx_ref.to_vec().unwrap();
        let km1 = k - 1;
        for bi in 0..b {
            for ti in 0..t {
                for di in 0..d {
                    let flat = (bi * t + ti) * d + di;
                    let cv = proj_v[(bi * t + ti) * 3 * d + d + di];
                    let mut all_nonneg = cv >= 0.0;
                    let mut all_normal_taps = true;
                    let mut tap_abs_sum = 0.0f32;
                    for j in 0..k {
                        let pos = ti + j;
                        let tap = if pos < km1 {
                            past_v[(bi * km1 + pos) * d + di]
                        } else {
                            bx_vec[(bi * t + (pos - km1)) * d + di]
                        };
                        let prod = tap * w_v[di * k + j];
                        if prod < 0.0 {
                            all_nonneg = false;
                        }
                        if prod != 0.0 && prod.abs() < f32::MIN_POSITIVE {
                            all_normal_taps = false;
                        }
                        tap_abs_sum += prod.abs();
                    }
                    let non_cancelling = all_nonneg && all_normal_taps && yr[flat].abs() >= f32::MIN_POSITIVE;
                    if non_cancelling {
                        let ulp = f32_ulp_diff(yf[flat], yr[flat]);
                        assert!(
                            ulp <= 4,
                            "B={b} T={t} K={k} D={d} ({bi},{ti},{di}): fused {} vs unfused {} ({ulp} ULP > 4)",
                            yf[flat],
                            yr[flat]
                        );
                    } else {
                        let diff = (yf[flat] - yr[flat]).abs();
                        let allow = 4.0 * f32::EPSILON * (cv.abs() * tap_abs_sum).max(yr[flat].abs())
                            + (cv.abs() * (k as f32) + 1.0) * f32::MIN_POSITIVE;
                        assert!(
                            diff <= allow,
                            "B={b} T={t} K={k} D={d} ({bi},{ti},{di}): |{} - {}| = {diff} > {allow}",
                            yf[flat],
                            yr[flat]
                        );
                    }
                }
            }
        }

        // 3. Repeat-run `to_bits()` determinism.
        let (y_fast2, next_fast2) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        assert_eq!(y_fast.to_bits().unwrap(), y_fast2.to_bits().unwrap(), "B={b} T={t} K={k} D={d}: y determinism");
        assert_eq!(next_fast_bits, next_fast2.to_bits().unwrap(), "B={b} T={t} K={k} D={d}: next determinism");

        if check_mutation {
            let mut w_rev_v = vec![0.0f32; d * k];
            for di in 0..d {
                for j in 0..k {
                    w_rev_v[di * k + j] = w_v[di * k + (k - 1 - j)];
                }
            }
            let conv_w_rev = Array::from_slice(&w_rev_v, &[d, k], Device::Gpu).unwrap();
            let (y_mut, _) = proj.try_fast_lfm2_shortconv(&past, &conv_w_rev).unwrap();
            let ym = y_mut.to_vec().unwrap();
            assert!(
                ym.iter().zip(&yr).any(|(a, b)| (a - b).abs() > 1.0),
                "B={b} T={t} K={k} D={d}: tap-reversal mutation was not caught"
            );
        }
    };

    // Full cartesian matrix over B in {1, 2}, T in {1, 2, 3, 7, 64, 65}, K in {2, 3, 4, 9}, D in {32, 37}.
    for &b in &[1usize, 2] {
        for &t in &[1usize, 2, 3, 7, 64, 65] {
            for &k in &[2usize, 3, 4, 9] {
                for &d in &[32usize, 37] {
                    check_case(&mut rng, b, t, k, d, b == 1 && t == 65 && k == 3 && d == 37);
                }
            }
        }
    }
    // Realistic LFM2-8B-A1B prefill geometry: D = 2048, T = 512 (K = 3 SRAM + K = 9 fallback), B = 2.
    check_case(&mut rng, 1, 512, 3, 2048, false);
    check_case(&mut rng, 2, 65, 3, 2048, false);
    check_case(&mut rng, 1, 65, 9, 2048, false);
    check_case(&mut rng, 1, 512, 9, 37, false);

    // Explicit NaN canonicalization (`t1_lfm2_canon_f32` -> 0x7fc00000) and bit-exact uint PAST copy when T < K - 1.
    for &(k, t) in &[(4usize, 2usize), (9usize, 3usize)] {
        let (b, d) = (2usize, 37usize);
        let mut proj_v = vec![0.5f32; b * t * 3 * d];
        let mut past_v = vec![0.25f32; b * (k - 1) * d];
        let w_v = vec![1.0f32; d * k];

        // Non-canonical NaN payloads in PAST rows that WILL be copied into `next` (r >= t, since t < k - 1).
        let custom_nan_1 = 0x7fc0_1234u32;
        let custom_nan_2 = 0xffc0_0055u32;
        past_v[t * d + 5] = f32::from_bits(custom_nan_1);
        past_v[(k - 1 + t) * d + 33] = f32::from_bits(custom_nan_2);
        // Non-canonical NaN / 0*inf in PROJ b/x/c to test canonicalization to 0x7fc00000.
        proj_v[0] = f32::from_bits(0x7fc0_abcd); // b[0,0,0] -> bx[0,0,0] NaN
        proj_v[d + 1] = f32::from_bits(0xffc0_cafe); // c[0,0,1] -> y[0,0,1] NaN
        proj_v[(t - 1) * 3 * d + 2] = 0.0; // b[0,t-1,2] * inf -> bx NaN
        proj_v[(t - 1) * 3 * d + 2 * d + 2] = f32::INFINITY;

        let proj = Array::from_slice(&proj_v, &[b, t, 3 * d], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[b, k - 1, d], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[d, k], Device::Gpu).unwrap();
        let (y_fast, next_fast) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        let y_bits = y_fast.to_bits().unwrap();
        let next_bits = next_fast.to_bits().unwrap();

        // Borrowed PAST rows preserve raw 32-bit payload bits (uint copy).
        assert_eq!(next_bits[5], custom_nan_1, "K={k} T={t}: borrowed PAST row must preserve raw uint bits");
        assert_eq!(
            next_bits[(k - 1) * d + 33],
            custom_nan_2,
            "K={k} T={t}: batch-1 borrowed PAST row must preserve raw uint bits"
        );
        // Computed bx and y NaNs canonicalize to quiet NaN 0x7fc00000.
        assert_eq!(y_bits[0], 0x7fc0_0000, "K={k} T={t}: y[0,0,0] must canonicalize NaN");
        assert_eq!(y_bits[1], 0x7fc0_0000, "K={k} T={t}: y[0,0,1] must canonicalize NaN");
        let last_next_row = (k - 2) * d;
        assert_eq!(next_bits[last_next_row + 2], 0x7fc0_0000, "K={k} T={t}: bx NaN in next must canonicalize");
        assert_eq!(y_bits[(t - 1) * d + 2], 0x7fc0_0000, "K={k} T={t}: y from 0*inf must canonicalize");
    }

    // Multi-step chaining: prefill (T=65) -> decode (T=1) -> short prefill (T=3) with non-zero-offset state slices.
    for &k in &[3usize, 9usize] {
        let (b, d) = (2usize, 37usize);
        let w_v: Vec<f32> = (0..d * k).map(|_| rng.uniform(-0.8, 0.8)).collect();
        let conv_w = Array::from_slice(&w_v, &[d, k], Device::Gpu).unwrap();
        let past0_v: Vec<f32> = (0..b * (k - 1) * d).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut st_fast = Array::from_slice(&past0_v, &[b, k - 1, d], Device::Gpu).unwrap();
        let mut st_ref = st_fast.clone();
        for &step_t in &[65usize, 1, 3] {
            let pv: Vec<f32> = (0..b * step_t * 3 * d).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let proj = Array::from_slice(&pv, &[b, step_t, 3 * d], Device::Gpu).unwrap();
            let (yf, nf) = proj.try_fast_lfm2_shortconv(&st_fast, &conv_w).unwrap();
            let part = |i: usize| proj.try_slice(-1, i * d, (i + 1) * d).unwrap();
            let bx_r = part(0).try_binary(&part(2), BinaryOp::Mul).unwrap();
            let xp_r = Array::try_concatenate(&[&st_ref, &bx_r], 1).unwrap();
            let nr = xp_r.try_slice(1, step_t, step_t + k - 1).unwrap().try_copy().unwrap();
            let yr = part(1)
                .try_binary(&rustymetal::linear::causal_conv(&xp_r, &conv_w).unwrap(), BinaryOp::Mul)
                .unwrap();
            assert_eq!(nf.to_bits().unwrap(), nr.to_bits().unwrap(), "K={k} step_t={step_t}: chained next bits");
            for (a, b) in yf.to_vec().unwrap().iter().zip(yr.to_vec().unwrap().iter()) {
                assert!((a - b).abs() < 1e-4, "K={k} step_t={step_t}: chained y {a} vs {b}");
            }
            st_fast = nf;
            st_ref = nr;
        }
    }
}
