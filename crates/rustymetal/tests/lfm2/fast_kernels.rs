//! Kernel-level Fast-tier decode contract, ULP tolerance, non-equivalent mutation, fallback, and
//! refusal-string tests for `Prim::FastLfm2ShortConv`, `Prim::FastAddRmsNorm`,
//! `Prim::FastMoeRouteV3TopK`, and `Prim::FastMoeCombineSigmoid` (`docs/FP_CONTRACT_LFM2.md` §5).

use super::fast_decode::prim_count;
use super::*;
use rustymetal::lfm2::ShortConv;
use rustymetal::moe::{Experts, SharedExpert, SparseMoe, V3RoutingConfig, combine, route_v3};
use rustymetal::nn::{Linear, Mlp, Projections};
use rustymetal::{Array, BinaryOp, Dtype, Error, MatmulImpl};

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
fn lfm2_shortconv_next_state_bit_exact_and_y_tolerance_1m_probe() {
    let _g = serial();
    // >= 1,048,576 channels (`B = 256, D = 4096 = 1,048,576`, `K = 3`):
    // Inject subnormals, `-0.0`, `+0.0`, near-`2^-126` underflow products, and arbitrary signed normals.
    let (b, d, k) = (256usize, 4096usize, 3usize);
    assert_eq!(b * d, 1_048_576);
    let mut rng = Rng::new(0x1f22_c047);

    let mut proj_v = vec![0.0f32; b * 3 * d];
    for bi in 0..b {
        let base = bi * 3 * d;
        for di in 0..d {
            let idx = bi * d + di;
            let (bv, cv, xv) = match idx & 15 {
                0 => (f32::from_bits(1 + (idx as u32 & 0x7ff)), rng.uniform(0.2, 2.0), rng.uniform(-3.0, 3.0)),
                1 => (-0.0f32, f32::from_bits(0x8000_0000 | (1 + (idx as u32 & 0xff))), rng.uniform(0.1, 4.0)),
                2 => (2.0f32.powi(-63), rng.uniform(-2.0, 2.0), rng.uniform(-1.5, 1.5) * 2.0f32.powi(-63)),
                3..=10 => (rng.uniform(0.05, 3.0), rng.uniform(0.05, 3.0), rng.uniform(0.05, 3.0)),
                _ => (rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0)),
            };
            proj_v[base + di] = bv;
            proj_v[base + d + di] = cv;
            proj_v[base + 2 * d + di] = xv;
        }
    }
    let mut past_v = vec![0.0f32; b * (k - 1) * d];
    for (i, slot) in past_v.iter_mut().enumerate() {
        *slot = match i & 7 {
            0 => f32::from_bits(0x0000_0123 + (i as u32 & 0xfff)),
            1 => -0.0f32,
            2..=5 => rng.uniform(0.05, 3.0),
            _ => rng.uniform(-3.0, 3.0),
        };
    }
    let mut w_v = vec![0.0f32; d * k];
    for (i, slot) in w_v.iter_mut().enumerate() {
        *slot = if (i / k) & 1 == 0 { rng.uniform(0.05, 2.5) } else { rng.uniform(-2.5, 2.5) };
    }

    let proj = Array::from_slice(&proj_v, &[b, 1, 3 * d], Device::Gpu).unwrap();
    let past = Array::from_slice(&past_v, &[b, k - 1, d], Device::Gpu).unwrap();
    let conv_w = Array::from_slice(&w_v, &[d, k], Device::Gpu).unwrap();

    let (y_fast, next_fast) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
    assert_eq!(prim_count(&[&y_fast, &next_fast], "FastLfm2ShortConv"), 1);

    let part = |i: usize| proj.try_slice(-1, i * d, (i + 1) * d).unwrap();
    let bx_ref = part(0).try_binary(&part(2), BinaryOp::Mul).unwrap();
    let xp_ref = Array::try_concatenate(&[&past, &bx_ref], 1).unwrap();
    let next_ref = xp_ref.try_slice(1, 1, k).unwrap().try_copy().unwrap();
    let y_ref = part(1)
        .try_binary(&rustymetal::linear::causal_conv(&xp_ref, &conv_w).unwrap(), BinaryOp::Mul)
        .unwrap();

    // 1. Persistent `next` state rows (`copy` rows + `bx = b * x`) MUST be 0-ULP `to_bits()` bit-identical!
    let next_fast_bits = next_fast.to_bits().unwrap();
    let next_ref_bits = next_ref.to_bits().unwrap();
    assert_eq!(next_fast_bits.len(), b * (k - 1) * d);
    assert_eq!(next_fast_bits, next_ref_bits, "next conv state must be 0-ULP bit-identical");

    // 2. `y = c * conv`: <= 4 ULP on non-cancelling channels, bounded relative to tap magnitude sum on signed channels.
    let yf = y_fast.to_vec().unwrap();
    let yr = y_ref.to_vec().unwrap();
    let bx_vec = bx_ref.to_vec().unwrap();
    let mut worst_noncancel_ulp = 0u32;
    for bi in 0..b {
        for di in 0..d {
            let flat = bi * d + di;
            let cv = proj_v[bi * 3 * d + d + di];
            let t0 = past_v[bi * (k - 1) * d + di] * w_v[di * k];
            let t1 = past_v[(bi * (k - 1) + 1) * d + di] * w_v[di * k + 1];
            let t2 = bx_vec[flat] * w_v[di * k + 2];
            let mag_sum = cv.abs() * (t0.abs() + t1.abs() + t2.abs());
            let non_cancelling = t0 >= 0.0 && t1 >= 0.0 && t2 >= 0.0 && cv >= 0.0 && yr[flat].abs() >= f32::MIN_POSITIVE;
            if non_cancelling {
                let ulp = f32_ulp_diff(yf[flat], yr[flat]);
                assert!(
                    ulp <= 4,
                    "non-cancelling channel ({bi},{di}): fused {} vs unfused {} ({ulp} ULP > 4)",
                    yf[flat],
                    yr[flat]
                );
                worst_noncancel_ulp = worst_noncancel_ulp.max(ulp);
            } else {
                let diff = (yf[flat] - yr[flat]).abs();
                let allow = 4.0 * f32::EPSILON * mag_sum.max(yr[flat].abs());
                assert!(
                    diff <= allow,
                    "signed channel ({bi},{di}): |{} - {}| = {diff} > {allow}",
                    yf[flat],
                    yr[flat]
                );
            }
        }
    }
    assert!(worst_noncancel_ulp <= 4);

    // 3. Repeat-run `to_bits()` determinism + multi-step chaining with non-zero-offset `next_fast` slice.
    let (y_fast2, next_fast2) = proj.try_fast_lfm2_shortconv(&past, &conv_w).unwrap();
    assert_eq!(y_fast.to_bits().unwrap(), y_fast2.to_bits().unwrap());
    assert_eq!(next_fast_bits, next_fast2.to_bits().unwrap());

    let (y_step2, next_step2) = proj.try_fast_lfm2_shortconv(&next_fast, &conv_w).unwrap();
    let xp_step2_ref = Array::try_concatenate(&[&next_ref, &bx_ref], 1).unwrap();
    let next_step2_ref = xp_step2_ref.try_slice(1, 1, k).unwrap().try_copy().unwrap();
    assert_eq!(next_step2.to_bits().unwrap(), next_step2_ref.to_bits().unwrap());
    let _ = y_step2.to_vec().unwrap();

    // 4. Non-equivalent mutation check: reversing tap weights (`K-1..0`) must fail!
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
        "non-equivalent tap-reversal mutation was not caught"
    );

    // 5. Fusion & fallback guards on `ShortConv::forward`:
    //    `T >= 1` and `F32`/`BF16`/`F16` on `Gpu + Fast` fuse; `ExecMode::Exact` and `Device::Cpu` fall back.
    let ds = 16usize;
    let mk_lin_dev = |rows: usize, cols: usize, s: u64, dev: Device, dt: Dtype| {
        let w = Array::from_slice(&rand(rows * cols, s, -0.3, 0.3), &[rows, cols], dev)
            .unwrap()
            .try_astype(dt)
            .unwrap();
        Linear::Dense { w, bias: None }
    };
    let cw_s = Array::from_slice(&rand(ds * k, 71, -0.4, 0.4), &[ds, k], Device::Gpu).unwrap();
    let sc_gpu = ShortConv::new(
        mk_lin_dev(3 * ds, ds, 72, Device::Gpu, Dtype::F32),
        mk_lin_dev(ds, ds, 73, Device::Gpu, Dtype::F32),
        &cw_s,
    )
    .unwrap();
    let h_t2 = Array::from_slice(&rand(2 * ds, 74, -1.0, 1.0), &[1, 2, ds], Device::Gpu).unwrap();
    let (o_t2, s_t2) = sc_gpu.forward(&h_t2, None, MatmulImpl::Fast).unwrap();
    assert_eq!(prim_count(&[&o_t2, &s_t2.conv], "FastLfm2ShortConv"), 1, "T=2 Fast GPU must fuse");
    let (o_t2_ex, s_t2_ex) = sc_gpu.forward(&h_t2, None, MatmulImpl::Exact).unwrap();
    assert_eq!(prim_count(&[&o_t2_ex, &s_t2_ex.conv], "FastLfm2ShortConv"), 0, "T=2 Exact must fall back");
    assert_eq!(o_t2.dtype(), Dtype::F32);
    assert_eq!(s_t2.conv.dtype(), Dtype::F32);
    for (a, b) in o_t2.to_vec().unwrap().iter().zip(o_t2_ex.to_vec().unwrap().iter()) {
        assert!((a - b).abs() < 1e-4, "T=2 ShortConv Fast vs Exact mismatch: {a} vs {b}");
    }

    let h_t1 = Array::from_slice(&rand(ds, 75, -1.0, 1.0), &[1, 1, ds], Device::Gpu).unwrap();
    let (o_ex, s_ex) = sc_gpu.forward(&h_t1, None, MatmulImpl::Exact).unwrap();
    assert_eq!(prim_count(&[&o_ex, &s_ex.conv], "FastLfm2ShortConv"), 0, "Exact must fall back");

    for (dt, seed_base) in [(Dtype::BF16, 76u64), (Dtype::F16, 86u64)] {
        let sc_lo = ShortConv::new(
            mk_lin_dev(3 * ds, ds, seed_base, Device::Gpu, dt),
            mk_lin_dev(ds, ds, seed_base + 1, Device::Gpu, dt),
            &cw_s,
        )
        .unwrap();
        for (h_src, label) in [(&h_t1, "T=1"), (&h_t2, "T=2")] {
            let h_lo = h_src.try_astype(dt).unwrap();
            let (o_lo, s_lo) = sc_lo.forward(&h_lo, None, MatmulImpl::Fast).unwrap();
            assert_eq!(
                prim_count(&[&o_lo, &s_lo.conv], "FastLfm2ShortConv"),
                1,
                "{dt:?} {label} Fast GPU must fuse"
            );
            assert_eq!(o_lo.dtype(), dt, "{dt:?} {label} output dtype must match h.dtype()");
            assert_eq!(s_lo.conv.dtype(), Dtype::F32, "{dt:?} {label} state dtype must remain F32");
            let (o_lo_ex, s_lo_ex) = sc_lo.forward(&h_lo, None, MatmulImpl::Exact).unwrap();
            let tol = if dt == Dtype::BF16 { 5e-2 } else { 5e-3 };
            for (a, b) in o_lo
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap()
                .iter()
                .zip(o_lo_ex.try_astype(Dtype::F32).unwrap().to_vec().unwrap().iter())
            {
                assert!((a - b).abs() < tol, "{dt:?} {label} ShortConv Fast vs Exact: {a} vs {b}");
            }
            for (a, b) in s_lo.conv.to_vec().unwrap().iter().zip(s_lo_ex.conv.to_vec().unwrap().iter()) {
                assert!((a - b).abs() < tol, "{dt:?} {label} ShortConv state Fast vs Exact: {a} vs {b}");
            }
        }
    }

    let cw_cpu = cw_s.on(Device::Cpu);
    let sc_cpu = ShortConv::new(
        mk_lin_dev(3 * ds, ds, 78, Device::Cpu, Dtype::F32),
        mk_lin_dev(ds, ds, 79, Device::Cpu, Dtype::F32),
        &cw_cpu,
    )
    .unwrap();
    for h_src in [&h_t1, &h_t2] {
        let (o_cpu, s_cpu) = sc_cpu.forward(&h_src.on(Device::Cpu), None, MatmulImpl::Fast).unwrap();
        assert_eq!(prim_count(&[&o_cpu, &s_cpu.conv], "FastLfm2ShortConv"), 0, "CPU must fall back");
        let _ = o_cpu.to_vec().unwrap();
    }
}

#[test]
fn lfm2_add_rms_norm_s_bit_exact_h_within_8_ulp_and_fallbacks() {
    let _g = serial();
    let n = 2048usize;
    let mut rng = Rng::new(0xa11d_4021);
    let mk_vals = |rng: &mut Rng, len: usize, scale: f32, outlier: f32, special: bool| -> Vec<f32> {
        (0..len)
            .map(|i| {
                if special && i % 257 == 0 {
                    f32::from_bits(1 + (i as u32 & 0x3ff))
                } else if special && i % 509 == 0 {
                    -0.0f32
                } else if i % n == 19 || i % n == 1531 {
                    rng.uniform(-scale, scale) * outlier
                } else {
                    rng.uniform(-scale, scale)
                }
            })
            .collect()
    };

    for (dt, ulp_scale, max_ulp) in [
        (Dtype::F32, 2.0f32.powi(-23), 8.0f32),
        (Dtype::BF16, 2.0f32.powi(-8), 3.0f32),
        (Dtype::F16, 2.0f32.powi(-11), 3.0f32),
    ] {
        for f32_w in [false, true] {
            if dt == Dtype::F32 && f32_w {
                continue;
            }
            let wdt = if f32_w { Dtype::F32 } else { dt };
            for rows in [1usize, 7, 16] {
                let xv = mk_vals(&mut rng, rows * n, 120.0, 8.0, true);
                let ov = mk_vals(&mut rng, rows * n, 15.0, 10.0, true);
                let wv: Vec<f32> = (0..n).map(|_| rng.uniform(0.3, 2.5)).collect();
                let x = Array::from_slice(&xv, &[rows, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let out = Array::from_slice(&ov, &[rows, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let w = Array::from_slice(&wv, &[n], Device::Gpu).unwrap().try_astype(wdt).unwrap();

                let (s, h) = x.try_fast_add_rms_norm(&out, &w, 1e-5).unwrap();
                assert_eq!(prim_count(&[&s, &h], "FastAddRmsNorm"), 1);

                let s_ref = x.try_binary(&out, BinaryOp::Add).unwrap();
                let h_ref = if wdt == dt {
                    s_ref.try_rms_norm(&w, 1e-5).unwrap()
                } else {
                    s_ref.try_astype(wdt).unwrap().try_rms_norm(&w, 1e-5).unwrap().try_astype(dt).unwrap()
                };

                assert_eq!(
                    s.to_bits().unwrap(),
                    s_ref.to_bits().unwrap(),
                    "{dt:?} w={wdt:?} rows={rows}: s must be 0-ULP bit-identical to x + out"
                );

                let hf = h.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let hr = h_ref.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                for (i, (&p, &q)) in hf.iter().zip(&hr).enumerate() {
                    if dt == Dtype::F32 && p.abs() >= f32::MIN_POSITIVE && q.abs() >= f32::MIN_POSITIVE {
                        let u = f32_ulp_diff(p, q);
                        assert!(u <= 8, "F32 rows={rows} h[{i}]: {p} vs {q} ({u} ULP > 8)");
                    } else {
                        let allow = max_ulp * ulp_scale * p.abs().max(q.abs());
                        assert!(
                            (p - q).abs() <= allow,
                            "{dt:?} w={wdt:?} rows={rows} h[{i}]: {p} vs {q} (allow {allow})"
                        );
                    }
                }
            }
        }
    }

    let w = Array::from_slice(&vec![1.0f32; 64], &[64], Device::Gpu).unwrap();
    for (rows, want) in [(16usize, 1usize), (17, 0)] {
        let x = Array::from_slice(&rand(rows * 64, 91, -2.0, 2.0), &[rows, 64], Device::Gpu).unwrap();
        let o = Array::from_slice(&rand(rows * 64, 92, -2.0, 2.0), &[rows, 64], Device::Gpu).unwrap();
        let (s, h) = x.try_fast_add_rms_norm(&o, &w, 1e-5).unwrap();
        assert_eq!(prim_count(&[&s, &h], "FastAddRmsNorm"), want, "rows={rows}");
        if want == 0 {
            let sr = x.try_binary(&o, BinaryOp::Add).unwrap();
            let hr = sr.try_rms_norm(&w, 1e-5).unwrap();
            assert_eq!(s.to_bits().unwrap(), sr.to_bits().unwrap());
            assert_eq!(h.to_bits().unwrap(), hr.to_bits().unwrap());
        }
    }

    let x_cpu = Array::from_slice(&rand(64, 93, -2.0, 2.0), &[1, 64], Device::Cpu).unwrap();
    let o_cpu = Array::from_slice(&rand(64, 94, -2.0, 2.0), &[1, 64], Device::Cpu).unwrap();
    let w_cpu = Array::from_slice(&vec![1.0f32; 64], &[64], Device::Cpu).unwrap();
    let (sc, hc) = x_cpu.try_fast_add_rms_norm(&o_cpu, &w_cpu, 1e-5).unwrap();
    assert_eq!(prim_count(&[&sc, &hc], "FastAddRmsNorm"), 0);
    assert_eq!(sc.to_bits().unwrap(), x_cpu.try_binary(&o_cpu, BinaryOp::Add).unwrap().to_bits().unwrap());

    let x_f32 = Array::from_slice(&[1.0f32; 64], &[1, 64], Device::Gpu).unwrap();
    let o_bf16 = x_f32.try_astype(Dtype::BF16).unwrap();
    assert!(x_f32.try_fast_add_rms_norm(&o_bf16, &w, 1e-5).is_err());
}

#[test]
fn lfm2_moe_route_v3_topk_and_combine_sigmoid_contract_and_fallbacks() {
    let _g = serial();
    let mut rng = Rng::new(0x7094_c0b1);

    for (vals, k, want) in [
        (vec![0.1f32, 0.5, 0.2, 0.5], 2usize, vec![1u32, 3]),
        (vec![0.1, 0.3, 0.2, 0.5], 2, vec![1, 3]),
        (vec![0.3, 0.3, 0.3, 0.3], 2, vec![0, 1]),
        (vec![-0.0, 0.0, f32::from_bits(1), -1.0], 2, vec![0, 1]),
        (vec![f32::NAN, -2.0, f32::NAN, 1.0], 3, vec![0, 1, 3]),
        (vec![f32::NAN; 4], 2, vec![0, 1]),
    ] {
        let l = Array::from_slice(&vals, &[1, vals.len()], Device::Gpu).unwrap();
        let got = l.try_fast_moe_route_v3_topk(k, None).unwrap().to_bits().unwrap();
        assert_eq!(got, want, "tie/order case {vals:?} k={k}");
    }

    for &(e, top_k, norm, scale, with_bias) in &[
        (32usize, 4usize, true, 1.0f32, true),
        (32, 4, false, 1.0, false),
        (256, 8, true, 2.5, true),
        (512, 16, true, 1.0, true),
    ] {
        let t = 5usize;
        let d = 96usize;
        let mut lv = vec![0.0f32; t * (e + 1)];
        for r in 0..t {
            for col in 0..e {
                let perm = ((col * 73 + r * 19) % e) as f32;
                lv[r * (e + 1) + col] = -2.5 + 5.0 * (perm / (e as f32)) + rng.uniform(-1e-4, 1e-4);
            }
            lv[r * (e + 1) + e] = 0.75;
        }
        let logits_wide = Array::from_slice(&lv, &[t, e + 1], Device::Gpu).unwrap();
        let logits = logits_wide.try_slice(1, 0, e).unwrap();
        let bias = with_bias.then(|| {
            let bv: Vec<f32> = (0..e).map(|i| ((i * 17) % 13) as f32 * 0.01 - 0.06).collect();
            Array::from_slice(&bv, &[e], Device::Gpu).unwrap()
        });
        let cfg = V3RoutingConfig {
            sigmoid_routing: true,
            routed_scaling_factor: scale,
            n_group: 1,
            topk_group: 1,
        };

        let idx_fast = logits.try_fast_moe_route_v3_topk(top_k, bias.as_ref()).unwrap();
        let (idx_ref, w_ref) = route_v3(&logits, top_k, norm, &cfg, bias.as_ref(), Dtype::F32).unwrap();
        assert_eq!(
            idx_fast.to_bits().unwrap(),
            idx_ref.to_bits().unwrap(),
            "E={e} top_k={top_k}: selected expert IDs must match route_v3 in ascending order"
        );

        for d_test in [d, 99usize] {
            let yv: Vec<f32> = (0..t * top_k * d_test).map(|_| rng.uniform(0.05, 3.0)).collect();
            let y = Array::from_slice(&yv, &[t, top_k, d_test], Device::Gpu).unwrap();
            let out_fast = y.try_fast_moe_combine_sigmoid(&logits, &idx_fast, norm, scale).unwrap();
            let out_ref = combine(&w_ref, &y).unwrap();
            let of = out_fast.to_vec().unwrap();
            let or = out_ref.to_vec().unwrap();
            for (i, (&a, &b)) in of.iter().zip(&or).enumerate() {
                let u = f32_ulp_diff(a, b);
                assert!(
                    u <= 8,
                    "E={e} top_k={top_k} d={d_test} norm={norm} scale={scale} out[{i}]: {a} vs {b} ({u} ULP > 8)"
                );
            }
        }
    }

    let l_oob = Array::from_slice(&[0.2f32, -0.4, 0.7, 0.1], &[1, 4], Device::Gpu).unwrap();
    let y_oob = Array::from_slice(&[1.0f32; 10], &[1, 2, 5], Device::Gpu).unwrap();
    let idx_oob = Array::from_indices(&[1u32, 4], &[1, 2], Device::Gpu).unwrap();
    let out_oob = y_oob.try_fast_moe_combine_sigmoid(&l_oob, &idx_oob, true, 1.0).unwrap();
    assert_eq!(out_oob.to_bits().unwrap(), vec![0x7fc0_0000u32; 5]);

    // Non-equivalent mutation: reversing slot accumulation order changes FMA rounding bits!
    let l4 = Array::from_slice(&[0.13f32, 0.71, -0.37, 1.19], &[1, 4], Device::Gpu).unwrap();
    let idx4 = Array::from_indices(&[0u32, 1, 2, 3], &[1, 4], Device::Gpu).unwrap();
    let idx4_rev = Array::from_indices(&[3u32, 2, 1, 0], &[1, 4], Device::Gpu).unwrap();
    let y4_v: Vec<f32> = (0..4 * 64)
        .map(|i| {
            let slot = i / 64;
            let mag = [1.0e3f32, 1.0e-4, -1.0e3, 2.7539063][slot];
            mag * (1.0 + ((i % 64) as f32) * 0.0137)
        })
        .collect();
    let mut y4_rev_v = vec![0.0f32; 4 * 64];
    for s in 0..4 {
        y4_rev_v[s * 64..(s + 1) * 64].copy_from_slice(&y4_v[(3 - s) * 64..(4 - s) * 64]);
    }
    let y4 = Array::from_slice(&y4_v, &[1, 4, 64], Device::Gpu).unwrap();
    let y4_rev = Array::from_slice(&y4_rev_v, &[1, 4, 64], Device::Gpu).unwrap();
    let bits_asc = y4.try_fast_moe_combine_sigmoid(&l4, &idx4, true, 1.0).unwrap().to_bits().unwrap();
    let bits_rev = y4_rev.try_fast_moe_combine_sigmoid(&l4, &idx4_rev, true, 1.0).unwrap().to_bits().unwrap();
    assert_ne!(bits_asc, bits_rev, "ascending-slot FMA combine must distinguish reversed slot order");

    let build_moe = |e: usize, top_k: usize, cfg: V3RoutingConfig, with_shared: bool, dev: Device| -> SparseMoe {
        let d = 16usize;
        let fe = 16usize;
        let lin = |r: usize, c: usize, s: u64| Linear::Dense {
            w: Array::from_slice(&rand(r * c, s, -0.3, 0.3), &[r, c], dev).unwrap(),
            bias: None,
        };
        let exp = |r: usize, c: usize, s: u64| Experts::Dense {
            w: Array::from_slice(&rand(e * r * c, s, -0.3, 0.3), &[e, r, c], dev).unwrap(),
        };
        let shared = with_shared.then(|| SharedExpert {
            mlp: Mlp {
                gate_up: Projections::new(vec![lin(fe, d, 810), lin(fe, d, 811)]).unwrap(),
                down: lin(d, fe, 812),
            },
            gate: Some(lin(1, d, 813)),
        });
        SparseMoe {
            router: lin(e, d, 801),
            gate: exp(fe, d, 802),
            up: exp(fe, d, 803),
            down: exp(d, fe, 804),
            top_k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: cfg,
            exp_probs_b: Some(Array::from_slice(&rand(e, 805, -0.1, 0.1), &[e], dev).unwrap()),
            shared,
        }
    };
    let x16 = Array::from_slice(&rand(16, 820, -1.0, 1.0), &[1, 16], Device::Gpu).unwrap();

    let m_sh = build_moe(
        32,
        4,
        V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.5, n_group: 1, topk_group: 1 },
        true,
        Device::Gpu,
    );
    let y_sh = m_sh.forward_with(&x16, MatmulImpl::Fast).unwrap();
    assert_eq!(prim_count(&[&y_sh], "FastMoeRouteV3TopK"), 1);
    assert_eq!(prim_count(&[&y_sh], "FastMoeCombineSigmoid"), 1);
    let _ = y_sh.to_vec().unwrap();
    let tr = m_sh.forward_traced_with(&x16, MatmulImpl::Fast).unwrap();
    assert_eq!(tr.weights.to_vec().unwrap().len(), 4);

    for (label, e, tk, cfg) in [
        ("n_group=2", 32, 4, V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 2, topk_group: 1 }),
        ("softmax", 32, 4, V3RoutingConfig { sigmoid_routing: false, routed_scaling_factor: 1.0, n_group: 1, topk_group: 1 }),
        ("E=513>512", 513, 4, V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 1, topk_group: 1 }),
        ("top_k=17>16", 32, 17, V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 1, topk_group: 1 }),
    ] {
        let m_fb = build_moe(e, tk, cfg, false, Device::Gpu);
        let y_fb = m_fb.forward_with(&x16, MatmulImpl::Fast).unwrap();
        assert_eq!(prim_count(&[&y_fb], "FastMoeRouteV3TopK"), 0, "{label} must fall back");
        assert_eq!(prim_count(&[&y_fb], "FastMoeCombineSigmoid"), 0, "{label} must fall back");
        let _ = y_fb.to_vec().unwrap();
    }

    let m_cpu = build_moe(
        16,
        4,
        V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 1, topk_group: 1 },
        false,
        Device::Cpu,
    );
    let y_cpu = m_cpu.forward_with(&x16.on(Device::Cpu), MatmulImpl::Fast).unwrap();
    assert_eq!(prim_count(&[&y_cpu], "FastMoeRouteV3TopK"), 0, "CPU must fall back");
    let _ = y_cpu.to_vec().unwrap();
}

#[test]
fn lfm2_moe_route_v3_and_combine_sigmoid_16bit_dtype_cells_and_edge_cases() {
    let _g = serial();
    let mut rng = Rng::new(0x16b1_7c0b);
    let v3_default = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 1, topk_group: 1 };

    // 1. 16-bit `t1_moe_route_v3_topk_{bf16,f16}` edge cases: ties, ascending-ID order, ±0/subnormals, NaNs.
    for (ldt, qnan_u16, neg_nan_u16, sub_hi_u16, neg_sub_u16, neg_one_u16) in [
        (Dtype::BF16, 0x7fc0u16, 0xffc1u16, 0x007fu16, 0x8001u16, 0xbf80u16),
        (Dtype::F16, 0x7e00u16, 0xfe01u16, 0x03ffu16, 0x83ffu16, 0xbc00u16),
    ] {
        for (vals, k, want) in [
            (vec![0.125f32, 0.5, 0.25, 0.5], 2usize, vec![1u32, 3]),
            (vec![0.125, 0.375, 0.25, 0.5], 2, vec![1, 3]),
            (vec![0.375, 0.375, 0.375, 0.375], 2, vec![0, 1]),
        ] {
            let l = Array::from_slice(&vals, &[1, vals.len()], Device::Gpu).unwrap().try_astype(ldt).unwrap();
            let got = l.try_fast_moe_route_v3_topk(k, None).unwrap().to_bits().unwrap();
            let (idx_ref, _) = route_v3(&l, k, true, &v3_default, None, ldt).unwrap();
            assert_eq!(got, want, "{ldt:?} tie/order {vals:?} k={k}");
            assert_eq!(got, idx_ref.to_bits().unwrap(), "{ldt:?} route_v3 tie parity");
        }
        let pos_one_u16 = if ldt == Dtype::BF16 { 0x3f80u16 } else { 0x3c00u16 };
        let want_sub_hi = if ldt == Dtype::BF16 { vec![0u32, 1] } else { vec![0u32, 2] };
        for (label, raw, k, want) in [
            ("-0/+0/min_sub", [0x8000u16, 0x0000, 0x0001, neg_one_u16], 2usize, vec![0u32, 1]),
            ("max_subnormal", [0x8000, 0x0000, sub_hi_u16, neg_sub_u16], 2, want_sub_hi),
            ("nan_last", [qnan_u16, neg_one_u16, neg_nan_u16, pos_one_u16], 3, vec![0, 1, 3]),
            ("all_nan_ties", [qnan_u16, neg_nan_u16, qnan_u16, neg_nan_u16], 2, vec![0, 1]),
        ] {
            let l = Array::from_bits16(&raw, &[1, 4], ldt, Device::Gpu).unwrap();
            let got = l.try_fast_moe_route_v3_topk(k, None).unwrap().to_bits().unwrap();
            let (idx_ref, _) = route_v3(&l, k, true, &v3_default, None, ldt).unwrap();
            assert_eq!(got, want, "{ldt:?} {label}");
            assert_eq!(got, idx_ref.to_bits().unwrap(), "{ldt:?} {label} route_v3 parity");
        }
    }

    // 2. All 4 remaining `(logits_dt, y_dt)` kernel pairs: `(BF16, BF16)`, `(F16, F16)`, `(F32, BF16)`, `(F32, F16)`.
    for (ldt, ydt, half_ulp, qnan_bits, sub_floor) in [
        (Dtype::BF16, Dtype::BF16, 2.0f32.powi(-8), 0x7fc0u32, 0.0f32),
        (Dtype::F16, Dtype::F16, 2.0f32.powi(-11), 0x7e00u32, 2.0f32.powi(-24)),
        (Dtype::F32, Dtype::BF16, 2.0f32.powi(-8), 0x7fc0u32, 0.0f32),
        (Dtype::F32, Dtype::F16, 2.0f32.powi(-11), 0x7e00u32, 2.0f32.powi(-24)),
    ] {
        for &(e, top_k, norm, scale, with_bias) in &[
            (32usize, 4usize, true, 1.0f32, true),
            (32, 4, false, 1.75, false),
            (128, 8, true, 2.5, true),
            (512, 16, true, 1.0, true),
        ] {
            let t = 5usize;
            let mut lv = vec![0.0f32; t * (e + 1)];
            for r in 0..t {
                for col in 0..e {
                    let perm = ((col * 73 + r * 19) % e) as f32;
                    lv[r * (e + 1) + col] = -2.5 + 5.0 * (perm / (e as f32));
                }
                lv[r * (e + 1) + e] = 0.75;
            }
            let logits = Array::from_slice(&lv, &[t, e + 1], Device::Gpu)
                .unwrap()
                .try_astype(ldt)
                .unwrap()
                .try_slice(1, 0, e)
                .unwrap();
            let bias = with_bias.then(|| {
                let bv: Vec<f32> = (0..e).map(|i| ((i * 97 + 13) % e) as f32 * (0.12 / (e as f32)) - 0.06).collect();
                Array::from_slice(&bv, &[e], Device::Gpu).unwrap()
            });
            let cfg = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: scale, n_group: 1, topk_group: 1 };
            let idx_fast = logits.try_fast_moe_route_v3_topk(top_k, bias.as_ref()).unwrap();
            let (idx_ref, w_ref) = route_v3(&logits, top_k, norm, &cfg, bias.as_ref(), ydt).unwrap();
            assert_eq!(idx_fast.to_bits().unwrap(), idx_ref.to_bits().unwrap(), "({ldt:?},{ydt:?}) E={e} k={top_k}");
            let wf = w_ref.try_astype(Dtype::F32).unwrap().to_vec().unwrap();

            for (d_test, signed) in [(96usize, false), (99usize, true)] {
                let yv: Vec<f32> = (0..t * top_k * d_test)
                    .map(|_| if signed { rng.uniform(-3.0, 3.0) } else { rng.uniform(0.05, 3.0) })
                    .collect();
                let y = Array::from_slice(&yv, &[t, top_k, d_test], Device::Gpu).unwrap().try_astype(ydt).unwrap();
                let y_f32 = y.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let out_fast = y.try_fast_moe_combine_sigmoid(&logits, &idx_fast, norm, scale).unwrap();
                let out_fast2 = y.try_fast_moe_combine_sigmoid(&logits, &idx_fast, norm, scale).unwrap();
                assert_eq!(out_fast.to_bits().unwrap(), out_fast2.to_bits().unwrap());
                let out_ref = combine(&w_ref, &y).unwrap();
                let of = out_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let or = out_ref.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                for row in 0..t {
                    for col in 0..d_test {
                        let flat = row * d_test + col;
                        let (a, b) = (of[flat], or[flat]);
                        let slot_mag: f32 = (0..top_k)
                            .map(|j| (wf[row * top_k + j] * y_f32[(row * top_k + j) * d_test + col]).abs())
                            .sum();
                        let ref_scale = if signed { slot_mag.max(a.abs().max(b.abs())) } else { a.abs().max(b.abs()) };
                        let allow = 3.0 * half_ulp * ref_scale + 2.0 * sub_floor;
                        assert!(
                            (a - b).abs() <= allow,
                            "({ldt:?},{ydt:?}) E={e} k={top_k} d={d_test} signed={signed} scale={scale} [{row},{col}]: {a} vs {b} (allow {allow})"
                        );
                    }
                }
            }
        }

        // Edge cases on `(ldt, ydt)`: OOB `idx >= E`, NaN selected logit, and NaN/±0/subnormal `y` (`scale != 1.0`).
        let l_oob = Array::from_slice(&[0.25f32, -0.5, 0.75, 0.125], &[1, 4], Device::Gpu).unwrap().try_astype(ldt).unwrap();
        let y_oob = Array::from_slice(&[1.0f32; 10], &[1, 2, 5], Device::Gpu).unwrap().try_astype(ydt).unwrap();
        let idx_oob = Array::from_indices(&[1u32, 4], &[1, 2], Device::Gpu).unwrap();
        assert_eq!(y_oob.try_fast_moe_combine_sigmoid(&l_oob, &idx_oob, true, 1.5).unwrap().to_bits().unwrap(), vec![qnan_bits; 5]);

        let l_nan_sel = Array::from_slice(&[0.25f32, f32::NAN, -0.5, 0.75], &[1, 4], Device::Gpu).unwrap().try_astype(ldt).unwrap();
        let idx_nan_sel = Array::from_indices(&[0u32, 1], &[1, 2], Device::Gpu).unwrap();
        assert_eq!(y_oob.try_fast_moe_combine_sigmoid(&l_nan_sel, &idx_nan_sel, true, 1.25).unwrap().to_bits().unwrap(), vec![qnan_bits; 5]);

        let (y_qnan_u16, y_sub_u16, y_one_u16) = if ydt == Dtype::BF16 {
            (0x7fc0u16, 0x007fu16, 0x3f80u16)
        } else {
            (0x7e00u16, 0x03ffu16, 0x3c00u16)
        };
        let y_special = Array::from_bits16(
            &[0x8000, 0x0000, y_sub_u16, y_qnan_u16, y_one_u16, 0x0001, 0x8000, y_sub_u16, y_one_u16, y_one_u16],
            &[1, 2, 5],
            ydt,
            Device::Gpu,
        )
        .unwrap();
        let cfg_sc = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.75, n_group: 1, topk_group: 1 };
        let idx_sp = l_oob.try_fast_moe_route_v3_topk(2, None).unwrap();
        let (idx_sp_ref, w_sp_ref) = route_v3(&l_oob, 2, true, &cfg_sc, None, ydt).unwrap();
        assert_eq!(idx_sp.to_bits().unwrap(), idx_sp_ref.to_bits().unwrap());
        let out_sp = y_special.try_fast_moe_combine_sigmoid(&l_oob, &idx_sp, true, 1.75).unwrap();
        let out_sp_ref = combine(&w_sp_ref, &y_special).unwrap();
        assert_eq!(out_sp.to_bits().unwrap()[3], qnan_bits);
        assert_eq!(out_sp_ref.to_bits().unwrap()[3], qnan_bits);
        let sp_f = out_sp.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let sp_r = out_sp_ref.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        for col in [0usize, 1, 2, 4] {
            let allow = 3.0 * half_ulp * sp_f[col].abs().max(sp_r[col].abs()) + 2.0 * sub_floor;
            assert!((sp_f[col] - sp_r[col]).abs() <= allow, "({ldt:?},{ydt:?}) special y col={col}: {} vs {}", sp_f[col], sp_r[col]);
        }
    }

    // 3. End-to-end shared `SparseMoe::forward_with` in `BF16` and `F16` (`ExecMode::Fast`).
    for dt in [Dtype::BF16, Dtype::F16] {
        let (e, d, fe, top_k) = (32usize, 16usize, 16usize, 4usize);
        let lin = |r: usize, c: usize, s: u64| Linear::Dense {
            w: Array::from_slice(&rand(r * c, s, -0.3, 0.3), &[r, c], Device::Gpu).unwrap().try_astype(dt).unwrap(),
            bias: None,
        };
        let exp = |r: usize, c: usize, s: u64| Experts::Dense {
            w: Array::from_slice(&rand(e * r * c, s, -0.3, 0.3), &[e, r, c], Device::Gpu).unwrap().try_astype(dt).unwrap(),
        };
        let moe = SparseMoe {
            router: lin(e, d, 901),
            gate: exp(fe, d, 902),
            up: exp(fe, d, 903),
            down: exp(d, fe, 904),
            top_k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.5, n_group: 1, topk_group: 1 },
            exp_probs_b: Some(Array::from_slice(&rand(e, 905, -0.05, 0.05), &[e], Device::Gpu).unwrap()),
            shared: None,
        };
        let x = Array::from_slice(&rand(2 * d, 906, -1.0, 1.0), &[2, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let y1 = moe.forward_with(&x, MatmulImpl::Fast).unwrap();
        let y2 = moe.forward_with(&x, MatmulImpl::Fast).unwrap();
        assert_eq!(prim_count(&[&y1], "FastMoeRouteV3TopK"), 1, "{dt:?} SparseMoe must fuse route_v3");
        assert_eq!(prim_count(&[&y1], "FastMoeCombineSigmoid"), 1, "{dt:?} SparseMoe must fuse combine");
        assert_eq!(y1.dtype(), dt);
        assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "{dt:?} SparseMoe repeat-run determinism");
    }
}

#[test]
fn lfm2_fast_prims_cpu_and_autodiff_refusal_strings() {
    let _g = serial();
    for t in [1usize, 4] {
        let proj_cpu = Array::from_slice(&vec![1.0f32; t * 12], &[1, t, 12], Device::Cpu).unwrap();
        let past_cpu = Array::from_slice(&[0.5f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let cw_cpu = Array::from_slice(&[0.25f32; 12], &[4, 3], Device::Cpu).unwrap();
        let (sc_y, _) = proj_cpu.try_fast_lfm2_shortconv(&past_cpu, &cw_cpu).unwrap();
        assert!(
            matches!(sc_y.to_vec(), Err(Error::Unsupported(ref m)) if m == "FastLfm2ShortConv is GPU-only (ExecMode::Fast)"),
            "T={t}: FastLfm2ShortConv CPU error mismatch"
        );

        let proj_gpu = proj_cpu.on(Device::Gpu);
        let past_gpu = past_cpu.on(Device::Gpu);
        let cw_gpu = cw_cpu.on(Device::Gpu);
        let e1 = rustymetal::grad::value_and_grad(
            |p| p[0].try_fast_lfm2_shortconv(&past_gpu, &cw_gpu)?.0.try_sum_axes(&[0, 1, 2], false),
            std::slice::from_ref(&proj_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&e1, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "T={t}: FastLfm2ShortConv autodiff error mismatch: {e1:?}"
        );
    }

    let logits_cpu = Array::from_slice(&[0.1f32, 0.5, -0.2, 0.9], &[1, 4], Device::Cpu).unwrap();
    let route_cpu = logits_cpu.try_fast_moe_route_v3_topk(2, None).unwrap();
    assert!(
        matches!(route_cpu.to_bits(), Err(Error::Unsupported(ref m)) if m == "FastMoeRouteV3TopK is GPU-only (ExecMode::Fast)"),
        "FastMoeRouteV3TopK CPU error mismatch"
    );

    let y_cpu = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
    let idx_cpu = Array::from_indices(&[1u32, 3], &[1, 2], Device::Cpu).unwrap();
    let comb_cpu = y_cpu.try_fast_moe_combine_sigmoid(&logits_cpu, &idx_cpu, true, 1.0).unwrap();
    assert!(
        matches!(comb_cpu.to_vec(), Err(Error::Unsupported(ref m)) if m == "FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)"),
        "FastMoeCombineSigmoid CPU error mismatch"
    );

    let x_gpu = Array::from_slice(&[1.0f32; 64], &[1, 64], Device::Gpu).unwrap();
    let o_gpu = Array::from_slice(&[0.5f32; 64], &[1, 64], Device::Gpu).unwrap();
    let w_gpu = Array::from_slice(&[1.0f32; 64], &[64], Device::Gpu).unwrap();
    let e2 = rustymetal::grad::value_and_grad(
        |p| p[0].try_fast_add_rms_norm(&o_gpu, &w_gpu, 1e-5)?.1.try_sum_axes(&[0, 1], false),
        std::slice::from_ref(&x_gpu),
    )
    .unwrap_err();
    assert!(matches!(&e2, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"));

    let logits_gpu = logits_cpu.on(Device::Gpu);
    let e3 = rustymetal::grad::value_and_grad(
        |p| {
            let idx = p[0].try_fast_moe_route_v3_topk(2, None)?;
            p[0].try_gather_last(&idx)?.try_sum_axes(&[0, 1], false)
        },
        std::slice::from_ref(&logits_gpu),
    )
    .unwrap_err();
    assert!(matches!(&e3, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"));

    let y_gpu = y_cpu.on(Device::Gpu);
    let idx_gpu = idx_cpu.on(Device::Gpu);
    let e4 = rustymetal::grad::value_and_grad(
        |p| {
            p[0].try_fast_moe_combine_sigmoid(&logits_gpu, &idx_gpu, true, 1.0)?
                .try_sum_axes(&[0, 1], false)
        },
        std::slice::from_ref(&y_gpu),
    )
    .unwrap_err();
    assert!(matches!(&e4, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"));
}
