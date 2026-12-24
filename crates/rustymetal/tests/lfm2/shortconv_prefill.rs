//! Prefill (`T >= 2`) contract tests for `Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_prefill`,
//! `docs/FP_CONTRACT_LFM2.md` §5.1): 0-ULP bit-exact parity vs T2 across `B`, `T`, `K`, `D`,
//! FMA/overflow counterexample regression tests, ascending-vs-reversed rounding-order mutation test,
//! `T < K - 1` bit-exact `uint` `PAST` copy, `K = 8` (`MAX_K_LOCAL`) edge and `K > 8` global fallback,
//! `t1_lfm2_canon_f32` NaN canonicalization, `-0.0`/`±Inf` `y` bits, strided/broadcast inputs,
//! repeat-run GPU `to_bits()` determinism, and multi-step prefill -> decode state chaining.

use super::fast_decode::prim_count;
use super::*;
use reference::ops::{add as ref_add, mul as ref_mul};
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

fn ref_unfused_shortconv(proj: &Array, past: &Array, conv_w: &Array, t: usize, k: usize, d: usize) -> (Array, Array) {
    let part = |i: usize| proj.try_slice(-1, i * d, (i + 1) * d).unwrap();
    let bx_ref = part(0).try_binary(&part(2), BinaryOp::Mul).unwrap();
    let xp_ref = Array::try_concatenate(&[past, &bx_ref], 1).unwrap();
    let next_ref = xp_ref.try_slice(1, t, t + k - 1).unwrap().try_copy().unwrap();
    let y_ref = part(1)
        .try_binary(&rustymetal::linear::causal_conv(&xp_ref, conv_w).unwrap(), BinaryOp::Mul)
        .unwrap();
    (y_ref, next_ref)
}

#[test]
fn lfm2_shortconv_prefill_parity_matrix_nan_and_chaining() {
    let _g = serial();
    let mut rng = Rng::new(0x1f22_9ef1);

    let check_case = |rng: &mut Rng, b: usize, t: usize, k: usize, d: usize| {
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

        let (y_ref, next_ref) = ref_unfused_shortconv(&proj, &past, &conv_w, t, k, d);

        // 1. Persistent `next` state MUST be 0-ULP bit-identical (`to_bits()`), including `T < K - 1` PAST copy.
        let next_fast_bits = next_fast.to_bits().unwrap();
        let next_ref_bits = next_ref.to_bits().unwrap();
        assert_eq!(
            next_fast_bits, next_ref_bits,
            "B={b} T={t} K={k} D={d}: next conv state must be 0-ULP bit-identical"
        );

        // 2. `y = c * conv`:
        //    - T >= 2 (`t1_lfm2_shortconv_prefill`, `math_mode(safe)` + `contract(off)`): 0-ULP bit-exact (`to_bits()`)!
        //    - T == 1 (`t1_lfm2_shortconv_decode`, untouched `math_mode(fast)` + `contract(on)`): <= 4 ULP on non-cancelling.
        let y_fast_bits = y_fast.to_bits().unwrap();
        let y_ref_bits = y_ref.to_bits().unwrap();
        if t >= 2 {
            assert_eq!(
                y_fast_bits, y_ref_bits,
                "B={b} T={t} K={k} D={d}: prefill y must be 0-ULP bit-identical to T2"
            );
        } else {
            let yf = y_fast.to_vec().unwrap();
            let yr = y_ref.to_vec().unwrap();
            let bx_vec = proj
                .try_slice(-1, 0, d)
                .unwrap()
                .try_binary(&proj.try_slice(-1, 2 * d, 3 * d).unwrap(), BinaryOp::Mul)
                .unwrap()
                .to_vec()
                .unwrap();
            let km1 = k - 1;
            for bi in 0..b {
                for di in 0..d {
                    let flat = bi * d + di;
                    let cv = proj_v[bi * 3 * d + d + di];
                    let mut all_nonneg = cv >= 0.0;
                    let mut all_normal_taps = true;
                    let mut tap_abs_sum = 0.0f32;
                    for j in 0..k {
                        let tap = if j < km1 {
                            past_v[(bi * km1 + j) * d + di]
                        } else {
                            bx_vec[flat]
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
                            "B={b} T=1 K={k} D={d} ({bi},{di}): fused {} vs unfused {} ({ulp} ULP > 4)",
                            yf[flat],
                            yr[flat]
                        );
                    } else {
                        let diff = (yf[flat] - yr[flat]).abs();
                        let allow = 4.0 * f32::EPSILON * (cv.abs() * tap_abs_sum).max(yr[flat].abs())
                            + (cv.abs() * (k as f32) + 1.0) * f32::MIN_POSITIVE;
                        assert!(
                            diff <= allow,
                            "B={b} T=1 K={k} D={d} ({bi},{di}): |{} - {}| = {diff} > {allow}",
                            yf[flat],
                            yr[flat]
                        );
                    }
                }
            }
        }

        // 3. Repeat-run `to_bits()` determinism.
        let (y_fast2, next_fast2) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        assert_eq!(y_fast_bits, y_fast2.to_bits().unwrap(), "B={b} T={t} K={k} D={d}: y determinism");
        assert_eq!(next_fast_bits, next_fast2.to_bits().unwrap(), "B={b} T={t} K={k} D={d}: next determinism");
    };

    // Full cartesian matrix over B in {1, 2}, T in {1, 2, 3, 7, 64, 65}, K in {2, 3, 4, 8, 9}, D in {32, 37}.
    for &b in &[1usize, 2] {
        for &t in &[1usize, 2, 3, 7, 64, 65] {
            for &k in &[2usize, 3, 4, 8, 9] {
                for &d in &[32usize, 37] {
                    check_case(&mut rng, b, t, k, d);
                }
            }
        }
    }
    // Realistic LFM2-8B-A1B prefill geometry: D = 2048, T = 512 (K = 3 SRAM + K = 9 fallback), B = 2.
    check_case(&mut rng, 1, 512, 3, 2048);
    check_case(&mut rng, 2, 65, 3, 2048);
    check_case(&mut rng, 1, 65, 9, 2048);
    check_case(&mut rng, 1, 512, 9, 37);

    // Explicit NaN canonicalization (`t1_lfm2_canon_f32` -> 0x7fc00000), bit-exact uint PAST copy when T < K - 1,
    // and explicit -0.0 / +0.0 / +Inf / -Inf `y` bit checks on both SRAM (K <= 8) and global fallback (K > 8).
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
        // Explicit -0.0, +0.0, +Inf, -Inf `y` channels at ti = 0:
        // di = 10: c = -0.0, positive conv -> y = -0.0 (0x8000_0000)
        proj_v[d + 10] = -0.0;
        // di = 11: c = +0.0, positive conv -> y = +0.0 (0x0000_0000)
        proj_v[d + 11] = 0.0;
        // di = 12: c = +Inf, positive conv -> y = +Inf (0x7f80_0000)
        proj_v[d + 12] = f32::INFINITY;
        // di = 13: c = -Inf, positive conv -> y = -Inf (0xff80_0000)
        proj_v[d + 13] = f32::NEG_INFINITY;

        let proj = Array::from_slice(&proj_v, &[b, t, 3 * d], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[b, k - 1, d], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[d, k], Device::Gpu).unwrap();
        let (y_fast, next_fast) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        let (y_ref, next_ref) = ref_unfused_shortconv(&proj, &past, &conv_w, t, k, d);
        let y_bits = y_fast.to_bits().unwrap();
        let next_bits = next_fast.to_bits().unwrap();

        assert_eq!(y_bits, y_ref.to_bits().unwrap(), "K={k} T={t}: special-value y must match T2 bit-for-bit");
        assert_eq!(next_bits, next_ref.to_bits().unwrap(), "K={k} T={t}: special-value next must match T2 bit-for-bit");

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
        // Signed zero & signed infinity `y` bit pins.
        assert_eq!(y_bits[10], 0x8000_0000, "K={k} T={t}: y[0,0,10] must be -0.0");
        assert_eq!(y_bits[11], 0x0000_0000, "K={k} T={t}: y[0,0,11] must be +0.0");
        assert_eq!(y_bits[12], 0x7f80_0000, "K={k} T={t}: y[0,0,12] must be +Inf");
        assert_eq!(y_bits[13], 0xff80_0000, "K={k} T={t}: y[0,0,13] must be -Inf");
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
            let (yr, nr) = ref_unfused_shortconv(&proj, &st_ref, &conv_w, step_t, k, d);
            assert_eq!(nf.to_bits().unwrap(), nr.to_bits().unwrap(), "K={k} step_t={step_t}: chained next bits");
            if step_t >= 2 {
                assert_eq!(yf.to_bits().unwrap(), yr.to_bits().unwrap(), "K={k} step_t={step_t}: chained prefill y bits");
            } else {
                for (a, b) in yf.to_vec().unwrap().iter().zip(yr.to_vec().unwrap().iter()) {
                    assert!((a - b).abs() < 1e-4, "K={k} step_t={step_t}: chained decode y {a} vs {b}");
                }
            }
            st_fast = nf;
            st_ref = nr;
        }
    }

    // Strided / broadcast input views exercising `.try_contiguous()` materialization in `eval/fast_shortconv.rs`.
    for &k in &[3usize, 9usize] {
        let (b, t, d) = (2usize, 5usize, 37usize);
        let proj_base = Array::from_slice(&rand(t * 3 * d, 501 + k as u64, -1.5, 1.5), &[1, t, 3 * d], Device::Gpu).unwrap();
        let proj_bcast = proj_base.try_broadcast_to(&[b, t, 3 * d]).unwrap();
        let past_base = Array::from_slice(&rand((k - 1) * d, 601 + k as u64, -1.0, 1.0), &[1, k - 1, d], Device::Gpu).unwrap();
        let past_bcast = past_base.try_broadcast_to(&[b, k - 1, d]).unwrap();
        let w_t = Array::from_slice(&rand(k * d, 701 + k as u64, -0.8, 0.8), &[k, d], Device::Gpu).unwrap();
        let conv_w_strided = w_t.try_transpose(&[1, 0]).unwrap();
        let (yf, nf) = proj_bcast.try_fast_lfm2_shortconv(&past_bcast, &conv_w_strided).unwrap();
        assert_eq!(prim_count(&[&yf, &nf], "Copy"), 3, "K={k}: strided/broadcast inputs must materialize via try_contiguous");
        let (yr, nr) = ref_unfused_shortconv(&proj_bcast, &past_bcast, &conv_w_strided, t, k, d);
        assert_eq!(yf.to_bits().unwrap(), yr.to_bits().unwrap(), "K={k}: strided/broadcast y bits");
        assert_eq!(nf.to_bits().unwrap(), nr.to_bits().unwrap(), "K={k}: strided/broadcast next bits");
    }
}

#[test]
fn lfm2_shortconv_prefill_fma_overflow_and_rounding_order_mutants() {
    let _g = serial();

    // 1. FMA vs separate-rounding positive-normal counterexample (`K=8` SRAM and `K=9` global fallback):
    //    tap[0]=1.0, w[0]=1.0; remaining taps 0x3f800001, weights 0x337fffff.
    //    Separate RNE yields 0x3f800000 (each half-ULP product ties back to 1.0); FMA yields 0x3f800007 / 0x3f800008.
    for &k in &[8usize, 9usize] {
        let tap_hi = f32::from_bits(0x3f80_0001);
        let w_tiny = f32::from_bits(0x337f_ffff);
        let mut past_v = vec![tap_hi; k - 1];
        past_v[0] = 1.0;
        let mut w_v = vec![w_tiny; k];
        w_v[0] = 1.0;
        // B=1, T=2, D=1: token 0 has b=1, c=1, x=tap_hi; token 1 has b=1, c=1, x=1.
        let proj_v = vec![1.0f32, 1.0, tap_hi, 1.0, 1.0, 1.0];

        let proj = Array::from_slice(&proj_v, &[1, 2, 3], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[1, k - 1, 1], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[1, k], Device::Gpu).unwrap();
        let (yf, nf) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        let (yr, nr) = ref_unfused_shortconv(&proj, &past, &conv_w, 2, k, 1);

        let yf_bits = yf.to_bits().unwrap();
        let yr_bits = yr.to_bits().unwrap();
        assert_eq!(yr_bits[0], 0x3f80_0000, "K={k}: T2 separate rounding oracle must equal 0x3f800000");
        assert_eq!(yf_bits[0], 0x3f80_0000, "K={k}: prefill must match separate rounding (not FMA 0x3f800007/8)");
        assert_eq!(yf_bits, yr_bits, "K={k}: prefill y must match T2 bit-for-bit");
        assert_eq!(nf.to_bits().unwrap(), nr.to_bits().unwrap(), "K={k}: prefill next must match T2 bit-for-bit");
    }

    // 2. Intermediate overflow counterexample (`K=2` SRAM and `K=9` global fallback):
    //    c=1, tap[0]*w[0] = -2^127 * 1.0, tap[1]*w[1] = 2^127 * 2.0 (trailing taps 0).
    //    Separate rounding overflows product 1 to +Inf -> (-2^127) + (+Inf) = +Inf (0x7f800000);
    //    FMA computes fma(2^127, 2.0, -2^127) = +2^127 (0x7f000000).
    for &k in &[2usize, 9usize] {
        let big = 2.0f32.powi(127);
        let mut past_v = vec![0.0f32; k - 1];
        past_v[0] = -big;
        let mut w_v = vec![0.0f32; k];
        w_v[0] = 1.0;
        w_v[1] = 2.0;
        let proj_v = if k == 2 {
            // tap[1] is bx[0] = b[0] * x[0] = 1.0 * 2^127
            vec![1.0f32, 1.0, big, 0.0, 1.0, 0.0]
        } else {
            past_v[1] = big;
            vec![0.0f32, 1.0, 0.0, 0.0, 1.0, 0.0]
        };

        let proj = Array::from_slice(&proj_v, &[1, 2, 3], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[1, k - 1, 1], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[1, k], Device::Gpu).unwrap();
        let (yf, nf) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        let (yr, nr) = ref_unfused_shortconv(&proj, &past, &conv_w, 2, k, 1);

        let yf_bits = yf.to_bits().unwrap();
        let yr_bits = yr.to_bits().unwrap();
        assert_eq!(yr_bits[0], 0x7f80_0000, "K={k}: T2 separate rounding must yield +Inf");
        assert_eq!(yf_bits[0], 0x7f80_0000, "K={k}: prefill must yield +Inf (not FMA +2^127)");
        assert_eq!(yf_bits, yr_bits, "K={k}: overflow prefill y must match T2 bit-for-bit");
        assert_eq!(nf.to_bits().unwrap(), nr.to_bits().unwrap(), "K={k}: overflow prefill next must match T2 bit-for-bit");
    }

    // 3. Rounding-order-sensitive fixture + reversed-accumulation mutant (docs/FP_CONTRACT.md:387-388):
    //    K=3 (SRAM) and K=9 (global fallback), c=1.0, tap/weight pairs fixed with products [2^25, -2^25, 1.0, (0...)].
    //    Ascending order: ((2^25 + (-2^25)) + 1.0) = 1.0 (0x3f800000).
    //    Reversed-accumulation mutant (j = K-1..0 on the exact same (tap_j, w_j) pairs):
    //    ((1.0 + (-2^25)) + 2^25) = 0.0 (0x00000000) — caught by the exact-bit check!
    for &k in &[3usize, 9usize] {
        let big = 2.0f32.powi(25);
        let mut taps = vec![0.0f32; k];
        taps[0] = big;
        taps[1] = -big;
        taps[2] = 1.0;
        let w_v = vec![1.0f32; k];
        let past_v = taps[..k - 1].to_vec();
        let bx0 = taps[k - 1];
        let proj_v = vec![1.0f32, 1.0, bx0, 1.0, 1.0, 0.0];

        let proj = Array::from_slice(&proj_v, &[1, 2, 3], Device::Gpu).unwrap();
        let past = Array::from_slice(&past_v, &[1, k - 1, 1], Device::Gpu).unwrap();
        let conv_w = Array::from_slice(&w_v, &[1, k], Device::Gpu).unwrap();
        let (yf, _) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
        let (yr, _) = ref_unfused_shortconv(&proj, &past, &conv_w, 2, k, 1);

        let yf_bits = yf.to_bits().unwrap();
        let yr_bits = yr.to_bits().unwrap();
        assert_eq!(yr_bits[0], 0x3f80_0000, "K={k}: T2 ascending fold must equal 1.0 (0x3f800000)");
        assert_eq!(yf_bits[0], 0x3f80_0000, "K={k}: prefill ascending fold must equal 1.0 (0x3f800000)");
        assert_eq!(yf_bits, yr_bits, "K={k}: prefill must match T2 bit-for-bit on order-sensitive fixture");

        // Reversed-accumulation mutant keeping tap/weight pairs fixed and summing j = K-1..0:
        let mut mutant_acc = ref_mul(taps[k - 1], w_v[k - 1]);
        for j in (0..k - 1).rev() {
            mutant_acc = ref_add(mutant_acc, ref_mul(taps[j], w_v[j]));
        }
        let mutant_bits = ref_mul(1.0, mutant_acc).to_bits();
        assert_eq!(mutant_bits, 0x0000_0000, "K={k}: reversed-accumulation mutant must collapse to 0.0 (0x00000000)");
        assert_ne!(yf_bits[0], mutant_bits, "K={k}: exact-bit check must reject reversed-accumulation mutant");
    }
}
