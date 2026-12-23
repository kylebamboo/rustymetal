#![allow(clippy::unwrap_used, clippy::expect_used)]

//! `v050-perf-gemma4-norms` integration tests:
//! - Fused MoE combine + `post_ffw_norm_2` + closing Gemma 4 post-FFN norm chain
//!   (`try_fast_gemma4_combine_post_ffn_norms`) across `rows = 1` (`tg64`), `rows = 16`, and
//!   `rows = 512` (`pp512`), all 5 `(dt, wt)` pairs, all `(has_scale, has_next)` modes, with &
//!   without `down_scale`, and distinct `eps_y2 != eps1`.
//! - 0-ULP bit-identity vs the two-dispatch Fast pair (`try_fast_moe_combine_rms_norm` followed
//!   by `try_fast_gemma4_post_ffn_norms`), T2 Exact unfused parity, `to_bits()` determinism,
//!   `e >= E` canonical quiet NaN propagation to both `z` and `h_nxt`, silent fallbacks
//!   (`rows = 4097`, `top_k = 17`, `d = 4128`, CPU, `force_no_fast_fusion`), and
//!   `FAST_NORM_PAIR_MAX_ROWS = 16` isolation for non-Gemma4 norm pairs.

use rustymetal::{Array, BinaryOp, Device, Dtype};

fn stat_count(roots: &[&Array], name: &str) -> usize {
    rustymetal::graph_stats(roots)
        .into_iter()
        .find(|(n, _)| n == name)
        .map_or(0, |(_, c)| c)
}

fn ulp_distance(dt: Dtype, a: u32, b: u32) -> u32 {
    match dt {
        Dtype::BF16 | Dtype::F16 => {
            let ord16 = |u: u32| -> i32 {
                let u = (u & 0xffff) as i32;
                if (u & 0x8000) != 0 { -(u & 0x7fff) } else { u }
            };
            (ord16(a) - ord16(b)).unsigned_abs()
        }
        Dtype::F32 => {
            let ord32 = |u: u32| -> i64 {
                if (u & 0x8000_0000) != 0 { -((u & 0x7fff_ffff) as i64) } else { u as i64 }
            };
            (ord32(a) - ord32(b)).unsigned_abs() as u32
        }
        Dtype::U32 => a.abs_diff(b),
    }
}

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

#[test]
fn fast_gemma4_combine_post_ffn_norms_parity_tg64_pp512_nan_and_fallbacks() {
    let mk_pos = |len: usize, row_len: usize, seed: u64, scale: f32, outlier: f32| -> Vec<f32> {
        synth_vals(len, seed, scale)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if i % row_len == 19 || i % row_len == 2111 {
                    v.abs() * outlier + 0.1
                } else {
                    v.abs() + 0.1
                }
            })
            .collect()
    };
    let arr = |v: &[f32], shape: &[usize], dt: Dtype| {
        Array::from_slice(v, shape, Device::Gpu).unwrap().try_astype(dt).unwrap()
    };
    let norm = |a: &Array, w: &Array, e: f32| -> Array {
        if w.dtype() == a.dtype() {
            a.try_rms_norm(w, e).unwrap()
        } else {
            a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(a.dtype()).unwrap()
        }
    };

    let (d, top_k, n_exp) = (2816usize, 8usize, 128usize);
    let sc = Array::from_slice(&[0.875f32], &[1], Device::Gpu).unwrap();
    let ds = Array::from_slice(&(0..n_exp).map(|i| 0.65 + 0.01 * i as f32).collect::<Vec<_>>(), &[n_exp], Device::Gpu)
        .unwrap();

    for (dt, max_ulps) in [(Dtype::BF16, 3u32), (Dtype::F16, 3u32), (Dtype::F32, 16u32)] {
        for f32_weights in [false, true] {
            if dt == Dtype::F32 && f32_weights {
                continue;
            }
            let wdt = if f32_weights { Dtype::F32 } else { dt };
            let w1 = arr(&mk_pos(d, d, 401, 2.0, 2.0).into_iter().map(|v| v + 1.0).collect::<Vec<_>>(), &[d], wdt);
            let wn2 = arr(&mk_pos(d, d, 409, 1.7, 2.5).into_iter().map(|v| v + 1.1).collect::<Vec<_>>(), &[d], wdt);
            let w2 = arr(&mk_pos(d, d, 419, 1.5, 2.0).into_iter().map(|v| v + 0.8).collect::<Vec<_>>(), &[d], wdt);
            let wn = arr(&mk_pos(d, d, 431, 1.2, 2.0).into_iter().map(|v| v + 0.9).collect::<Vec<_>>(), &[d], wdt);

            for rows in [1usize, 16, 512] {
                let yd1 = arr(&mk_pos(rows * d, d, 11 + rows as u64, 5.0, 10.0), &[rows, d], dt);
                let d_exp = arr(&mk_pos(rows * top_k * d, d, 71 + rows as u64, 4.0, 9.0), &[rows, top_k, d], dt);
                let u = arr(&mk_pos(rows * d, d, 47 + rows as u64, 150.0, 6.0), &[rows, d], dt);
                let mut wr = vec![0.0f32; rows * top_k];
                for r in 0..rows {
                    let mut s = 0.0f32;
                    for k in 0..top_k {
                        let v = 0.1 + ((r * 7 + k * 3) % 11) as f32 * 0.09;
                        wr[r * top_k + k] = v;
                        s += v;
                    }
                    for k in 0..top_k {
                        wr[r * top_k + k] /= s;
                    }
                }
                let w_route = arr(&wr, &[rows, top_k], dt);
                let idx_v: Vec<u32> = (0..rows * top_k).map(|i| ((i * 5 + 3) % n_exp) as u32).collect();
                let idx = Array::from_indices(&idx_v, &[rows, top_k], Device::Gpu).unwrap();
                let (e1, e_y2, e2, e3) = (1e-6f32, 3e-6f32, 1e-5f32, 2e-6f32);

                let modes: &[(bool, bool, bool)] = if rows == 512 {
                    &[(true, true, true), (false, false, false)]
                } else {
                    &[
                        (true, false, false),
                        (true, true, false),
                        (true, false, true),
                        (true, true, true),
                        (false, true, true),
                    ]
                };
                for &(has_ds, has_scale, has_next) in modes {
                    let ds_opt = has_ds.then_some(&ds);
                    let sc_opt = has_scale.then_some(&sc);
                    let wn_opt = has_next.then_some(&wn);
                    let (z, h_nxt) = yd1
                        .try_fast_gemma4_combine_post_ffn_norms(
                            &w1, &d_exp, &w_route, &idx, &wn2, ds_opt, &w2, &u, sc_opt, wn_opt, e1, e_y2, e2, e3,
                        )
                        .unwrap();
                    assert_eq!(stat_count(&[&z], "FastGemma4PostFfnNorms"), 1);
                    assert_eq!(stat_count(&[&z], "FastMoeCombineRmsNorm"), 0);
                    assert_eq!(h_nxt.is_some(), has_next);

                    let (z_rep, h_rep) = yd1
                        .try_fast_gemma4_combine_post_ffn_norms(
                            &w1, &d_exp, &w_route, &idx, &wn2, ds_opt, &w2, &u, sc_opt, wn_opt, e1, e_y2, e2, e3,
                        )
                        .unwrap();
                    let zb = z.to_bits().unwrap();
                    assert_eq!(zb, z_rep.to_bits().unwrap(), "repeat z determinism rows={rows}");
                    if let (Some(h1), Some(h2)) = (&h_nxt, &h_rep) {
                        assert_eq!(h1.to_bits().unwrap(), h2.to_bits().unwrap(), "repeat h determinism rows={rows}");
                    }

                    // (1) Exact 0-ULP bit-identity vs the two-dispatch Fast pair
                    // (`try_fast_moe_combine_rms_norm` -> `try_fast_gemma4_post_ffn_norms`).
                    let y2_fast = d_exp
                        .try_fast_moe_combine_rms_norm(&w_route, &idx, &wn2, ds_opt, e_y2)
                        .unwrap();
                    let (z_2disp, h_2disp) = yd1
                        .try_fast_gemma4_post_ffn_norms(&w1, &y2_fast, &w2, &u, sc_opt, wn_opt, e1, e2, e3)
                        .unwrap();
                    assert_eq!(
                        zb,
                        z_2disp.to_bits().unwrap(),
                        "fused combine+post_ffn z must be 0-ULP bit-identical to 2-dispatch Fast pair ({dt:?} f32w={f32_weights} rows={rows} ds={has_ds} sc={has_scale} nxt={has_next})"
                    );
                    if let (Some(h1), Some(h2)) = (&h_nxt, &h_2disp) {
                        assert_eq!(
                            h1.to_bits().unwrap(),
                            h2.to_bits().unwrap(),
                            "fused combine+post_ffn h must be 0-ULP bit-identical to 2-dispatch Fast pair ({dt:?} f32w={f32_weights} rows={rows} ds={has_ds} sc={has_scale})"
                        );
                    }

                    // (2) Parity vs unfused T2 Exact chain: composing two `<= 3 ULP` (BF16/F16) T1 norm steps
                    // (including folded `f32` `down_scale` when `has_ds`) stays within `<= 6 ULP` (BF16/F16) /
                    // `<= 16 ULP` (`F32`, `<= 32 ULP` with `has_ds`).
                    let mut d_ref = d_exp.clone();
                    if has_ds {
                        let idx_flat = idx.try_reshape(&[rows * top_k]).unwrap();
                        let s_exp = ds
                            .try_reshape(&[n_exp, 1])
                            .unwrap()
                            .try_take_rows(&idx_flat)
                            .unwrap()
                            .try_reshape(&[rows, top_k, 1])
                            .unwrap();
                        d_ref = d_ref
                            .try_astype(Dtype::F32)
                            .unwrap()
                            .try_binary(&s_exp, BinaryOp::Mul)
                            .unwrap()
                            .try_astype(dt)
                            .unwrap();
                    }
                    let comb_ref = rustymetal::moe::combine(&w_route, &d_ref).unwrap();
                    let y2_ref = norm(&comb_ref, &wn2, e_y2);
                    let y1_ref = norm(&yd1, &w1, e1);
                    let y12_ref = y1_ref.try_binary(&y2_ref, BinaryOp::Add).unwrap();
                    let yffn_ref = norm(&y12_ref, &w2, e2);
                    let mut z_ref = u.try_binary(&yffn_ref, BinaryOp::Add).unwrap();
                    if has_scale {
                        z_ref = z_ref
                            .try_astype(Dtype::F32)
                            .unwrap()
                            .try_binary(&sc, BinaryOp::Mul)
                            .unwrap()
                            .try_astype(dt)
                            .unwrap();
                    }
                    let h_ref = has_next.then(|| norm(&z_ref, &wn, e3));

                    let cap = if dt == Dtype::F32 {
                        if has_ds { 32 } else { max_ulps }
                    } else if has_ds {
                        6
                    } else {
                        max_ulps
                    };
                    for (i, (&pa, &qb)) in zb.iter().zip(&z_ref.to_bits().unwrap()).enumerate() {
                        let dist = ulp_distance(dt, pa, qb);
                        assert!(
                            dist <= cap,
                            "combine_post_ffn z {dt:?} f32w={f32_weights} rows={rows} ds={has_ds} sc={has_scale} nxt={has_next} [{i}]: {dist} > {cap}"
                        );
                    }
                    if let (Some(h), Some(hr)) = (&h_nxt, &h_ref) {
                        for (i, (&pa, &qb)) in h.to_bits().unwrap().iter().zip(&hr.to_bits().unwrap()).enumerate() {
                            let dist = ulp_distance(dt, pa, qb);
                            assert!(
                                dist <= cap,
                                "combine_post_ffn h {dt:?} f32w={f32_weights} rows={rows} ds={has_ds} sc={has_scale} [{i}]: {dist} > {cap}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Out-of-range `e >= E` when `has_down_scale`: canonical qNaN in BOTH `z` and `h_nxt`, even if `w_route == 0.0`.
    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let yd1 = arr(&mk_pos(2 * 128, 128, 501, 2.0, 5.0), &[2, 128], dt);
        let d_exp = arr(&mk_pos(2 * 4 * 128, 128, 503, 2.0, 5.0), &[2, 4, 128], dt);
        let u = arr(&mk_pos(2 * 128, 128, 509, 5.0, 5.0), &[2, 128], dt);
        let w_route = arr(&[0.25, 0.25, 0.5, 0.0, 0.25, 0.25, 0.25, 0.25], &[2, 4], dt);
        let idx = Array::from_indices(&[0, 1, 2, n_exp as u32, 1, 2, 3, 4], &[2, 4], Device::Gpu).unwrap();
        let wn = arr(&vec![1.2f32; 128], &[128], Dtype::F32);
        let (z, h_nxt) = yd1
            .try_fast_gemma4_combine_post_ffn_norms(
                &wn, &d_exp, &w_route, &idx, &wn, Some(&ds), &wn, &u, Some(&sc), Some(&wn), 1e-6, 1e-6, 1e-6, 1e-6,
            )
            .unwrap();
        assert_eq!(stat_count(&[&z], "FastGemma4PostFfnNorms"), 1);
        let zb = z.to_bits().unwrap();
        let hb = h_nxt.unwrap().to_bits().unwrap();
        assert!(zb[..128].iter().all(|&b| b == qnan_bits), "{dt:?} z row 0 must be canonical qNaN");
        assert!(zb[128..].iter().all(|&b| b != qnan_bits), "{dt:?} z row 1 must stay finite");
        assert!(hb[..128].iter().all(|&b| b == qnan_bits), "{dt:?} h row 0 must be canonical qNaN");
        assert!(hb[128..].iter().all(|&b| b != qnan_bits), "{dt:?} h row 1 must stay finite");
    }

    // Silent deterministic fallbacks: rows > 4096, top_k > 16, d > 4096, Device::Cpu, force_no_fast_fusion(true).
    let check_unfused = |rows: usize, tk: usize, dim: usize, dev: Device| {
        let yd1 = Array::from_slice(&vec![1.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let d_exp = Array::from_slice(&vec![0.75f32; rows * tk * dim], &[rows, tk, dim], dev).unwrap();
        let w_route = Array::from_slice(&vec![1.0 / tk as f32; rows * tk], &[rows, tk], dev).unwrap();
        let idx = Array::from_indices(&vec![0u32; rows * tk], &[rows, tk], dev).unwrap();
        let u = Array::from_slice(&vec![2.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let w = Array::from_slice(&vec![1.2f32; dim], &[dim], dev).unwrap();
        let s = Array::from_slice(&[0.9f32], &[1], dev).unwrap();
        let ds_d = Array::from_slice(&[0.8f32, 1.1], &[2], dev).unwrap();
        let (z, h) = yd1
            .try_fast_gemma4_combine_post_ffn_norms(
                &w, &d_exp, &w_route, &idx, &w, Some(&ds_d), &w, &u, Some(&s), Some(&w), 1e-6, 1e-6, 1e-6, 1e-6,
            )
            .unwrap();
        assert_eq!(stat_count(&[&z], "FastGemma4PostFfnNorms"), 0, "({rows},{tk},{dim},{dev:?}) must unfuse");
        assert!(h.is_some());
        assert!(z.to_vec().unwrap().iter().all(|v| v.is_finite()));
        assert!(h.unwrap().to_vec().unwrap().iter().all(|v| v.is_finite()));
    };
    check_unfused(4097, 4, 64, Device::Gpu);
    check_unfused(1, 17, 64, Device::Gpu);
    check_unfused(1, 4, 4128, Device::Gpu);
    check_unfused(1, 4, 64, Device::Cpu);
    rustymetal::force_no_fast_fusion(true);
    check_unfused(1, 4, 64, Device::Gpu);
    rustymetal::force_no_fast_fusion(false);

    // `FAST_NORM_PAIR_MAX_ROWS = 16` remains strictly isolated for non-Gemma4 norm pairs:
    // `rows = 17` still unfuses `FastNormAddNorm` and `FastAddRmsNorm` while Gemma 4 norms fuse up to 4096.
    let yo17 = Array::from_slice(&vec![1.0f32; 17 * 64], &[17, 64], Device::Gpu).unwrap();
    let x17 = Array::from_slice(&vec![2.0f32; 17 * 64], &[17, 64], Device::Gpu).unwrap();
    let w64 = Array::from_slice(&vec![1.0f32; 64], &[64], Device::Gpu).unwrap();
    let (s_pair, _) = yo17.try_fast_norm_add_norm(&w64, &x17, &w64, 1e-6, 1e-6).unwrap();
    assert_eq!(stat_count(&[&s_pair], "FastNormAddNorm"), 0, "FastNormAddNorm must keep max_rows=16");
    let (s_add, _) = x17.try_fast_add_rms_norm(&yo17, &w64, 1e-6).unwrap();
    assert_eq!(stat_count(&[&s_add], "FastAddRmsNorm"), 0, "FastAddRmsNorm must keep max_rows=16");
}
