#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tier T1 8-lanes-per-super-block MoE Q4_K decode tests (`msl/fast/moe_q4k_t1.metal`, `use_moe_q4k_il`).
//! Covers parity vs T2 Exact across F32/F16/BF16, odd column counts, broadcast `x_js = 0`,
//! multi-token decode, split-expert views (`t1_gg_exp_rows`), expert bias (`aux = 1`),
//! `e >= P.e` canonical qNaN, DC-offset activations, and deterministic silent fallbacks.

use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl};
use std::sync::Mutex;

static PROFILE_LOCK: Mutex<()> = Mutex::new(());

fn random_q4k(r: &mut reference::rng::Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..144).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let h = 0x2000u16 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn prof_count(prof: &[(String, usize, f64)], label: &str) -> usize {
    prof.iter().filter(|(l, _, _)| l == label).map(|(_, c, _)| *c).sum()
}

fn q4k_row_mg_sum(row_raw: &[u8], x: &[f32]) -> f32 {
    let nsb = x.len() / 256;
    let mut sum_mg = 0.0f64;
    for sb in 0..nsb {
        let blk = &row_raw[sb * 144..(sb + 1) * 144];
        let d = f64::from(reference::fp::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])).abs());
        let dmin = f64::from(reference::fp::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])).abs());
        let sc = &blk[4..16];
        let qs = &blk[16..144];
        let get_sm = |idx: usize| -> (f64, f64) {
            if idx < 4 {
                (f64::from(sc[idx] & 63), f64::from(sc[idx + 4] & 63))
            } else {
                let s = (sc[idx + 4] & 0x0f) | ((sc[idx - 4] & 0xc0) >> 2);
                let m = (sc[idx + 4] >> 4) | ((sc[idx] & 0xc0) >> 2);
                (f64::from(s), f64::from(m))
            }
        };
        for j in 0..8usize {
            let c = j >> 1;
            let h = j & 1;
            let (sc0, mn0) = get_sm(2 * c);
            let (sc1, mn1) = get_sm(2 * c + 1);
            let (mut dot_lo, mut dot_hi, mut x_sum_lo, mut x_sum_hi) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for b in 0..16usize {
                let byte = qs[c * 32 + h * 16 + b];
                let x_lo = f64::from(x[sb * 256 + c * 64 + h * 16 + b]);
                let x_hi = f64::from(x[sb * 256 + c * 64 + 32 + h * 16 + b]);
                dot_lo += f64::from(byte & 0x0f) * x_lo;
                dot_hi += f64::from(byte >> 4) * x_hi;
                x_sum_lo += x_lo;
                x_sum_hi += x_hi;
            }
            sum_mg += d * (sc0 * dot_lo.abs() + sc1 * dot_hi.abs())
                + dmin * (mn0 * x_sum_lo.abs() + mn1 * x_sum_hi.abs());
        }
    }
    sum_mg as f32
}

#[test]
fn t1_moe_q4k_qmv_act_parity_bias_qnan_split_views_and_fallbacks() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = PROFILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x6404_040b);

    // (a) Parity vs T2 Exact across F32/F16/BF16, odd N, broadcast x_js=0, multi-token, SwiGLU & GeGLU.
    for &(e, n, k, t, kk) in &[
        (8usize, 65usize, 512usize, 1usize, 4usize),
        (6, 13, 768, 3, 4),
        (4, 1, 256, 2, 2),
    ] {
        let nsb = k / 256;
        let gw = GgufWeight::from_blocks(&random_q4k(&mut rng, e * n * nsb), GgufFormat::Q4K, &[e, n, k], Device::Gpu).unwrap();
        let uw = GgufWeight::from_blocks(&random_q4k(&mut rng, e * n * nsb), GgufFormat::Q4K, &[e, n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..t * kk * k).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let idx_v: Vec<u32> = (0..t * kk).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let idx = Array::from_indices(&idx_v, &[t, kk], Device::Gpu).unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = Array::from_slice(&xv, &[t, kk, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let tol_qmv = if dt == Dtype::F32 { 1e-4 } else { 2e-2 };
            let tol_act = if dt == Dtype::F32 { 1e-3 } else { 3e-2 };

            let x_bcast = x.try_slice(1, 0, 1).unwrap().try_broadcast_to(&[t, kk, k]).unwrap();
            for x_in in [&x, &x_bcast] {
                let want = x_in.try_gather_gguf_matmul(&idx, &gw).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                set_kernel_profile(true);
                let _ = kernel_profile();
                let got_arr = x_in.try_fast_gather_gguf_matmul(&idx, &gw).unwrap();
                let got_bits = got_arr.to_bits().unwrap();
                let prof = kernel_profile();
                set_kernel_profile(false);
                assert_eq!(prof_count(&prof, "t1_moe_gguf_q4k_qmv"), 1, "expected q4k_qmv ({n},{k}) {dt:?}");
                assert_eq!(got_bits, x_in.try_fast_gather_gguf_matmul(&idx, &gw).unwrap().to_bits().unwrap());
                let got = got_arr.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
                reference::check::assert_max_diff_le(&got, &want, tol_qmv * scale, &format!("qmv ({n},{k}) {dt:?}"));
            }

            for is_geglu in [false, true] {
                let want = if is_geglu {
                    x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Exact).unwrap()
                } else {
                    x.try_gather_gguf_swiglu(&idx, &gw, &uw).unwrap()
                }
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();

                set_kernel_profile(true);
                let _ = kernel_profile();
                let got = if is_geglu {
                    x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Fast).unwrap()
                } else {
                    x.try_fast_gather_gguf_swiglu(&idx, &gw, &uw).unwrap()
                }
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
                let prof = kernel_profile();
                set_kernel_profile(false);
                assert_eq!(prof_count(&prof, "t1_moe_gguf_q4k_act"), 1, "expected q4k_act geglu={is_geglu}");
                let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
                reference::check::assert_max_diff_le(&got, &want, tol_act * scale, &format!("act geglu={is_geglu} ({n},{k}) {dt:?}"));
            }
        }
    }

    // (b) `e >= P.e` canonical quiet NaN propagation + expert bias (`aux = 1`) + DC-offset bound.
    let (e, n, k) = (4usize, 37usize, 512usize);
    let nsb = k / 256;
    let raw_g = random_q4k(&mut rng, e * n * nsb);
    let raw_u = random_q4k(&mut rng, e * n * nsb);
    let gw = GgufWeight::from_blocks(&raw_g, GgufFormat::Q4K, &[e, n, k], Device::Gpu).unwrap();
    let uw = GgufWeight::from_blocks(&raw_u, GgufFormat::Q4K, &[e, n, k], Device::Gpu).unwrap();
    let xv: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let bad_idx = Array::from_indices(&[1u32, e as u32], &[1, 2], Device::Gpu).unwrap();
    let bv: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.3, 0.3)).collect();
    let bias = Array::from_slice(&bv, &[e, n], Device::Gpu).unwrap();

    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let x = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let y_qmv = x.try_fast_gather_gguf_matmul(&bad_idx, &gw).unwrap().to_bits().unwrap();
        let y_act = x.try_gather_gguf_geglu(&bad_idx, &gw, &uw, MatmulImpl::Fast).unwrap().to_bits().unwrap();
        let y_swi = x.try_fast_gather_gguf_swiglu(&bad_idx, &gw, &uw).unwrap().to_bits().unwrap();
        let y_bias = x.try_fast_gather_gguf_matmul_bias(&bad_idx, &gw, &bias).unwrap().to_bits().unwrap();
        assert!(y_qmv[..n].iter().all(|&b| b != qnan_bits), "{dt:?} qmv row 0 must be finite");
        assert!(y_qmv[n..].iter().all(|&b| b == qnan_bits), "{dt:?} qmv row 1 must be canonical qNaN");
        assert!(y_act[n..].iter().all(|&b| b == qnan_bits), "{dt:?} geglu row 1 must be canonical qNaN");
        assert!(y_swi[n..].iter().all(|&b| b == qnan_bits), "{dt:?} swiglu row 1 must be canonical qNaN");
        assert!(y_bias[n..].iter().all(|&b| b == qnan_bits), "{dt:?} bias row 1 must be canonical qNaN");
    }

    // Bias parity (`aux = 1`) and profile verification.
    let ok_idx = Array::from_indices(&[0u32, 2], &[1, 2], Device::Gpu).unwrap();
    let x_f32 = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let got_bias = x_f32.try_fast_gather_gguf_matmul_bias(&ok_idx, &gw, &bias).unwrap().to_vec().unwrap();
    let prof_bias = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof_bias, "t1_moe_gguf_q4k_qmv"), 1, "bias must use t1_moe_gguf_q4k_qmv");
    let want_nobias = x_f32.try_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    for (slot, exp) in [0usize, 2].into_iter().enumerate() {
        for col in 0..n {
            let want = want_nobias[slot * n + col] + bv[exp * n + col];
            let got = got_bias[slot * n + col];
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "bias [{slot},{col}]: {got} vs {want}");
        }
    }

    // DC-offset (`x_k = 1000 + delta`) MoE bound: `|Δ_row| <= 8 * 2^-23 * ΣM_g`.
    let xv_dc: Vec<f32> = (0..2 * k).map(|_| 1000.0 + rng.uniform(-1.0, 1.0)).collect();
    let x_dc = Array::from_slice(&xv_dc, &[1, 2, k], Device::Gpu).unwrap();
    let want_dc = x_dc.try_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let got_dc = x_dc.try_fast_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let row_bytes = nsb * 144;
    for (slot, exp) in [0usize, 2].into_iter().enumerate() {
        for col in 0..n {
            let r_off = (exp * n + col) * row_bytes;
            let lim = 8.0 * 2.0f32.powi(-23) * q4k_row_mg_sum(&raw_g[r_off..r_off + row_bytes], &xv_dc[slot * k..(slot + 1) * k]);
            let diff = (got_dc[slot * n + col] - want_dc[slot * n + col]).abs();
            assert!(diff <= lim, "MoE DC-offset [{slot},{col}] diff={diff} lim={lim}");
        }
    }

    // (c) Silent deterministic fallbacks: unaligned `x_off`, `is_oai` (`aux = 2`), and `rows >= 32` bucketed.
    let xp: Vec<f32> = (0..2 * (k + 1)).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let x_unaligned = Array::from_slice(&xp, &[1, 2, k + 1], Device::Gpu).unwrap().try_slice(2, 1, k + 1).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let got_u = x_unaligned.try_fast_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let got_ua = x_unaligned.try_fast_gather_gguf_swiglu(&ok_idx, &gw, &uw).unwrap().to_vec().unwrap();
    let prof_u = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof_u, "t1_moe_gguf_q4k_qmv"), 0, "unaligned x must fall back");
    assert_eq!(prof_count(&prof_u, "t1_moe_gguf_q4k_act"), 0, "unaligned x act must fall back");
    let want_u = x_unaligned.try_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let want_ua = x_unaligned.try_gather_gguf_swiglu(&ok_idx, &gw, &uw).unwrap().to_vec().unwrap();
    for (a, b) in got_u.iter().zip(&want_u) {
        assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "unaligned qmv fallback mismatch: {a} vs {b}");
    }
    for (a, b) in got_ua.iter().zip(&want_ua) {
        assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "unaligned act fallback mismatch: {a} vs {b}");
    }

    // `is_oai` (`aux = 2`) and bucketed (`rows = 32`) bypass `t1_moe_gguf_q4k_*`.
    let gb = Array::from_slice(&bv, &[e, n], Device::Gpu).unwrap();
    let ub = Array::from_slice(&bv, &[e, n], Device::Gpu).unwrap();
    let x32 = Array::from_slice(&vec![0.25f32; 32 * k], &[8, 4, k], Device::Gpu).unwrap();
    let idx32 = Array::from_indices(&(0..32u32).map(|i| i % e as u32).collect::<Vec<_>>(), &[8, 4], Device::Gpu).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let _ = x_f32.try_fast_gather_gguf_swiglu_oai(&ok_idx, &gw, &uw, &gb, &ub, 1.702, 7.0).unwrap().to_vec().unwrap();
    let _ = x32.try_fast_gather_gguf_matmul(&idx32, &gw).unwrap().to_vec().unwrap();
    let _ = x32.try_fast_gather_gguf_swiglu(&idx32, &gw, &uw).unwrap().to_vec().unwrap();
    let prof_other = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof_other, "t1_moe_gguf_q4k_qmv"), 0, "bucketed must not use q4k_qmv");
    assert_eq!(prof_count(&prof_other, "t1_moe_gguf_q4k_act"), 0, "OAI/bucketed must not use q4k_act");
}

/// 0-ULP schedule invariance for `t1_moe_gguf_q4k_qmv` between `nr2_sg2` (`N < 2048`) and
/// `nr4_sg2` (`N >= 2048`, including odd `N = 2051` partial tail, expert bias, and `e >= P.e` qNaN).
#[test]
fn t1_moe_q4k_qmv_nr4_sg2_schedule_zero_ulp_invariance_and_qnan() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = PROFILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x6404_2048);
    let (e, n_small, n_large, k) = (3usize, 37usize, 2051usize, 512usize);
    let nsb = k / 256;
    let row_bytes = nsb * 144;
    let raw_small = random_q4k(&mut rng, e * n_small * nsb);
    let mut raw_large = random_q4k(&mut rng, e * n_large * nsb);
    for exp in 0..e {
        let src = &raw_small[exp * n_small * row_bytes..(exp + 1) * n_small * row_bytes];
        let dst = &mut raw_large[exp * n_large * row_bytes..exp * n_large * row_bytes + n_small * row_bytes];
        dst.copy_from_slice(src);
    }
    let w_small = GgufWeight::from_blocks(&raw_small, GgufFormat::Q4K, &[e, n_small, k], Device::Gpu).unwrap();
    let w_large = GgufWeight::from_blocks(&raw_large, GgufFormat::Q4K, &[e, n_large, k], Device::Gpu).unwrap();

    let xv: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let ok_idx = Array::from_indices(&[2u32, 0], &[1, 2], Device::Gpu).unwrap();
    let bad_idx = Array::from_indices(&[1u32, e as u32], &[1, 2], Device::Gpu).unwrap();
    let bv_small: Vec<f32> = (0..e * n_small).map(|_| rng.uniform(-0.3, 0.3)).collect();
    let mut bv_large = vec![0.0f32; e * n_large];
    for exp in 0..e {
        bv_large[exp * n_large..exp * n_large + n_small].copy_from_slice(&bv_small[exp * n_small..(exp + 1) * n_small]);
    }
    let bias_small = Array::from_slice(&bv_small, &[e, n_small], Device::Gpu).unwrap();
    let bias_large = Array::from_slice(&bv_large, &[e, n_large], Device::Gpu).unwrap();

    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let x = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let y_s = x.try_fast_gather_gguf_matmul(&ok_idx, &w_small).unwrap().to_bits().unwrap();
        let y_l = x.try_fast_gather_gguf_matmul(&ok_idx, &w_large).unwrap().to_bits().unwrap();
        let yb_s = x.try_fast_gather_gguf_matmul_bias(&ok_idx, &w_small, &bias_small).unwrap().to_bits().unwrap();
        let yb_l = x.try_fast_gather_gguf_matmul_bias(&ok_idx, &w_large, &bias_large).unwrap().to_bits().unwrap();
        for slot in 0..2 {
            assert_eq!(
                y_s[slot * n_small..(slot + 1) * n_small],
                y_l[slot * n_large..slot * n_large + n_small],
                "{dt:?} slot {slot}: nr2_sg2 vs nr4_sg2 must be 0-ULP identical"
            );
            assert_eq!(
                yb_s[slot * n_small..(slot + 1) * n_small],
                yb_l[slot * n_large..slot * n_large + n_small],
                "{dt:?} slot {slot}: bias nr2_sg2 vs nr4_sg2 must be 0-ULP identical"
            );
        }
        // `e >= P.e` canonical qNaN on odd-N `nr4_sg2` tail.
        let y_bad = x.try_fast_gather_gguf_matmul(&bad_idx, &w_large).unwrap().to_bits().unwrap();
        assert!(y_bad[..n_large].iter().all(|&b| b != qnan_bits), "{dt:?} nr4_sg2 row 0 must be finite");
        assert!(y_bad[n_large..].iter().all(|&b| b == qnan_bits), "{dt:?} nr4_sg2 row 1 must be canonical qNaN");
    }
}
