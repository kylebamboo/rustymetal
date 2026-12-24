#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Standalone acceptance tests for Slice A1 (`single-pass-verify-kv`):
//! 1. MLA `t1_attn_mla_decode_mm` (`tq in 1..=4`, flattened `H*Tq` rows, SLC grid, 2-phase causal
//!    diagonal epilogue): parity vs T2 `Exact`, `0-ULP` repeat determinism, odd `H`, chunking,
//!    unaligned views, `offset == 0` & split-boundary empty Phase A, and causal NaN isolation
//!    (`NaN @ offset + 1`: `qi == 0` finite, `qi >= 1` canonical qNaN).
//! 2. Dense GQA/MHA `t1_attn_flash_decode_mq` (`tq in 2..=4`, `D in {64, 128, 256, 512}`, all 5
//!    KV dtags): parity vs T2 `Exact`, `0-ULP` repeat determinism, `g in {1, 3, 4, 8, 12}`,
//!    `direct_out` & multi-split, `None`/`Causal`/sliding-window/`window == 1`/empty-window,
//!    unaligned views, causal + sliding-window NaN isolation, and `T2 Exact` `0-ULP` GPU == CPU.

use reference::rng::Rng;
use rustymetal::{Array, AttnMask, Device, Dtype};

fn canonical_qnan_bits(dt: Dtype) -> u32 {
    match dt {
        Dtype::F32 => 0x7fc0_0000,
        Dtype::F16 => 0x7e00,
        Dtype::BF16 => 0x7fc0,
        _ => unreachable!(),
    }
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn copy_to_cpu(a: &Array) -> Array {
    match a.dtype() {
        Dtype::F32 => Array::from_slice(&a.to_vec().unwrap(), a.shape(), Device::Cpu).unwrap(),
        dt @ (Dtype::F16 | Dtype::BF16) => {
            let bits16: Vec<u16> = a.to_bits().unwrap().into_iter().map(|b| b as u16).collect();
            Array::from_bits16(&bits16, a.shape(), dt, Device::Cpu).unwrap()
        }
        _ => unreachable!(),
    }
}

fn make_tensor(rng: &mut Rng, shape: &[usize], dt: Dtype, dev: Device) -> Array {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| rng.uniform(-0.8, 0.8)).collect();
    Array::from_slice(&v, shape, dev)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_contiguous()
        .unwrap()
}

/// Dense GQA/MHA `t1_attn_flash_decode_mq` (`tq in 2..=4`) parity vs T2 `Exact`, repeat `0-ULP`,
/// `T2` GPU == CPU `0-ULP`, across `D in {64, 128, 256, 512}`, all 5 KV dtags, `g in {1, 3, 4, 8, 12}`,
/// `direct_out` (`tk=32`) & multi-split (`tk=512`), `None`/`Causal`/sliding-window/`window=1`, and unaligned views.
#[test]
fn flash_decode_mq_parity_determinism_dtags_masks_and_unaligned_views() {
    let mut rng = Rng::new(0x51a1_f001);
    let dtags = [
        (Dtype::F32, Dtype::F32, 2e-3f32, 2e-3f32),
        (Dtype::F16, Dtype::F16, 4e-3, 4e-3),
        (Dtype::BF16, Dtype::BF16, 2.5e-2, 2e-2),
        (Dtype::F32, Dtype::F16, 2e-3, 2e-3),
        (Dtype::F32, Dtype::BF16, 2e-3, 2e-3),
    ];

    // 1. All 4 D values x all 5 KV dtags x both direct_out (tk=32) and multi-split (tk=512)
    for (di, &d) in [64usize, 128, 256, 512].iter().enumerate() {
        let scale = 1.0 / (d as f32).sqrt();
        for &(q_dt, kv_dt, atol, rtol) in &dtags {
            let tq = 2 + ((di + q_dt as usize + kv_dt as usize) % 3); // exercises 2, 3, 4
            let (b, h, hkv) = if d == 512 { (1, 8, 2) } else { (1, 12, 3) }; // g = 4
            for tk in [32usize, 512] {
                let q = make_tensor(&mut rng, &[b, h, tq, d], q_dt, Device::Gpu);
                let k = make_tensor(&mut rng, &[b, hkv, tk, d], kv_dt, Device::Gpu);
                let v = make_tensor(&mut rng, &[b, hkv, tk, d], kv_dt, Device::Gpu);
                let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
                let fast1 = Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap();
                let fast2 = Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap();
                let exact = Array::try_flash_attention(&q, &k, &v, scale, mask).unwrap();
                assert_eq!(
                    fast1.to_bits().unwrap(),
                    fast2.to_bits().unwrap(),
                    "MQ repeat 0-ULP d={d} tq={tq} tk={tk} {q_dt:?}/{kv_dt:?}"
                );
                let got = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                check_close(&got, &want, atol, rtol, &format!("MQ d={d} tq={tq} tk={tk} {q_dt:?}/{kv_dt:?}"));
            }
        }
    }

    // 2. GQA ratios g in {1, 3, 4, 8, 12} (incl. partial tiles nr < RT), tq in {2, 3, 4}, B=2,
    //    mask modes (None, Causal, window=16, window=1 degenerate core-empty), and T2 GPU == CPU 0-ULP.
    let masks_for = |tk: usize, tq: usize| {
        [
            AttnMask::None,
            AttnMask::Causal { offset: (tk - tq) as u32, window: 0 },
            AttnMask::Causal { offset: (tk - tq) as u32, window: 16 },
            AttnMask::Causal { offset: (tk - tq) as u32, window: 1 },
            AttnMask::Causal { offset: 0, window: 0 },
        ]
    };
    for &(b, h, hkv, d, tq, tk) in &[
        (1usize, 1usize, 1usize, 64usize, 3usize, 128usize), // g=1, nr=3 < RT=4
        (2, 6, 2, 128, 3, 256),                              // g=3, g*tq=9 -> tiles 4,4,1
        (1, 16, 2, 128, 4, 600),                             // g=8, multi-split
        (1, 24, 2, 256, 2, 400),                             // g=12, tq=2
        (1, 4, 2, 512, 3, 64),                               // D=512 RT=2, g*tq=6
        (1, 3, 3, 512, 3, 512),                              // D=512 RT=2, g=1, g*tq=3 -> partial tile nr=1
    ] {
        let scale = 1.0 / (d as f32).sqrt();
        let q = make_tensor(&mut rng, &[b, h, tq, d], Dtype::F16, Device::Gpu);
        let k = make_tensor(&mut rng, &[b, hkv, tk, d], Dtype::F16, Device::Gpu);
        let v = make_tensor(&mut rng, &[b, hkv, tk, d], Dtype::F16, Device::Gpu);
        for mask in masks_for(tk, tq) {
            let fast = Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap();
            let exact = Array::try_flash_attention(&q, &k, &v, scale, mask).unwrap();
            check_close(
                &fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                4e-3,
                4e-3,
                &format!("MQ b={b} h={h} hkv={hkv} d={d} tq={tq} tk={tk} {mask:?}"),
            );
        }
    }

    // 3. Unaligned Q/K/V slice offsets (exercises scalar fallback inside flash_decode_mq) + T2 GPU==CPU 0-ULP
    for d in [64usize, 128, 512] {
        let (b, h, hkv, tq, tk) = (1usize, 4usize, 2usize, 4usize, 300usize);
        let scale = 1.0 / (d as f32).sqrt();
        let q_big = make_tensor(&mut rng, &[b * h * tq * d + 5], Dtype::F32, Device::Gpu);
        let k_big = make_tensor(&mut rng, &[b * hkv * tk * d + 7], Dtype::F16, Device::Gpu);
        let v_big = make_tensor(&mut rng, &[b * hkv * tk * d + 9], Dtype::F16, Device::Gpu);
        let q = q_big.try_slice(0, 1, 1 + b * h * tq * d).unwrap().try_reshape(&[b, h, tq, d]).unwrap();
        let k = k_big.try_slice(0, 3, 3 + b * hkv * tk * d).unwrap().try_reshape(&[b, hkv, tk, d]).unwrap();
        let v = v_big.try_slice(0, 5, 5 + b * hkv * tk * d).unwrap().try_reshape(&[b, hkv, tk, d]).unwrap();
        let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 64 };
        let fast = Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap();
        let exact = Array::try_flash_attention(&q, &k, &v, scale, mask).unwrap();
        check_close(
            &fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            2e-3,
            2e-3,
            &format!("MQ unaligned d={d}"),
        );
        if d == 128 {
            let q_c = copy_to_cpu(&q);
            let k_c = copy_to_cpu(&k);
            let v_c = copy_to_cpu(&v);
            let exact_c = Array::try_flash_attention(&q_c, &k_c, &v_c, scale, mask).unwrap();
            assert_eq!(exact.to_bits().unwrap(), exact_c.to_bits().unwrap(), "T2 Exact GPU==CPU 0-ULP");
        }
    }
}

/// Causal + sliding-window NaN isolation and empty-window canonical qNaN (`0x7fc00000`/`0x7e00`/`0x7fc0`)
/// on `t1_attn_flash_decode_mq` across both `direct_out` (`splits == 1`) and multi-split (`splits > 1`).
#[test]
fn flash_decode_mq_causal_window_nan_isolation_and_empty_window_qnan() {
    let mut rng = Rng::new(0x51a1_0a00);
    for (dt, d) in [(Dtype::F32, 128usize), (Dtype::F16, 64), (Dtype::BF16, 256), (Dtype::F16, 512)] {
        let qnan = canonical_qnan_bits(dt);
        let scale = 1.0 / (d as f32).sqrt();
        let (b, h, hkv, tq) = (1usize, 4usize, 2usize, 4usize);

        for (tk, offset, window) in [(32usize, 28u32, 0u32), (512, 508, 0), (512, 508, 32)] {
            let q = make_tensor(&mut rng, &[b, h, tq, d], dt, Device::Gpu);
            let k_clean_v: Vec<f32> = (0..b * hkv * tk * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let v_clean_v: Vec<f32> = (0..b * hkv * tk * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let k_clean = Array::from_slice(&k_clean_v, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
            let v_clean = Array::from_slice(&v_clean_v, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
            let mask = AttnMask::Causal { offset, window };
            let clean_ref = Array::try_fast_flash_attention(&q, &k_clean, &v_clean, scale, mask)
                .unwrap()
                .to_bits()
                .unwrap();

            // Poison K AND V at key `offset + 1` (invisible to qi==0, visible to qi>=1),
            // and when `window > 0` ALSO poison key `offset + 1 - window - 1` (before window of ALL qi!).
            for poison_v_only in [false, true] {
                let mut kv_k = k_clean_v.clone();
                let mut kv_v = v_clean_v.clone();
                let poison_k = (offset + 1) as usize;
                for hh in 0..hkv {
                    let base = (hh * tk + poison_k) * d;
                    for dd in 0..d {
                        if poison_v_only {
                            kv_v[base + dd] = f32::NAN;
                        } else {
                            kv_k[base + dd] = f32::NAN;
                        }
                    }
                    if window > 0 {
                        let pre_win = (offset as usize + 1).saturating_sub(window as usize + 1);
                        let pbase = (hh * tk + pre_win) * d;
                        for dd in 0..d {
                            kv_k[pbase + dd] = f32::NAN;
                            kv_v[pbase + dd] = f32::NAN;
                        }
                    }
                }
                let kp = Array::from_slice(&kv_k, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
                let vp = Array::from_slice(&kv_v, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
                let out = Array::try_fast_flash_attention(&q, &kp, &vp, scale, mask).unwrap();
                let bits = out.to_bits().unwrap();
                for hh in 0..h {
                    for qi in 0..tq {
                        let off = (hh * tq + qi) * d;
                        if qi == 0 {
                            assert_eq!(
                                &bits[off..off + d],
                                &clean_ref[off..off + d],
                                "dt={dt:?} d={d} tk={tk} win={window} v_only={poison_v_only} h={hh} qi=0 must be 0-ULP immune to NaN@offset+1"
                            );
                        } else {
                            assert!(
                                bits[off..off + d].iter().all(|&b| b == qnan),
                                "dt={dt:?} d={d} tk={tk} win={window} v_only={poison_v_only} h={hh} qi={qi} must be canonical qNaN ({qnan:#x}), got {:x?}",
                                &bits[off..off + 4]
                            );
                        }
                    }
                }
            }

            // Single-column (`dd == 0`) V[offset + 1] NaN: qi==0 is 0-ULP clean across all columns,
            // qi>=1 poisons ONLY `dd == 0` to canonical qNaN while sibling columns `1..d` stay 0-ULP finite.
            if window == 0 {
                let mut kv_v_col0 = v_clean_v.clone();
                let poison_k = (offset + 1) as usize;
                for hh in 0..hkv {
                    kv_v_col0[(hh * tk + poison_k) * d] = f32::NAN;
                }
                let vp_col0 = Array::from_slice(&kv_v_col0, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
                let bits = Array::try_fast_flash_attention(&q, &k_clean, &vp_col0, scale, mask).unwrap().to_bits().unwrap();
                for hh in 0..h {
                    for qi in 0..tq {
                        let off = (hh * tq + qi) * d;
                        if qi == 0 {
                            assert_eq!(
                                &bits[off..off + d],
                                &clean_ref[off..off + d],
                                "col0-V NaN dt={dt:?} d={d} tk={tk} h={hh} qi=0 must be 0-ULP clean"
                            );
                        } else {
                            assert_eq!(
                                bits[off], qnan,
                                "col0-V NaN dt={dt:?} d={d} tk={tk} h={hh} qi={qi} col 0 must be canonical qNaN ({qnan:#x}), got {:#x}",
                                bits[off]
                            );
                            assert_eq!(
                                &bits[off + 1..off + d],
                                &clean_ref[off + 1..off + d],
                                "col0-V NaN dt={dt:?} d={d} tk={tk} h={hh} qi={qi} sibling cols 1..{d} must remain 0-ULP finite"
                            );
                        }
                    }
                }
            }

            // Empty visible window (`offset + 1 - window >= tk`): all rows canonical qNaN (`direct_out` & multi-split)
            let empty_mask = AttnMask::Causal { offset: (tk + 20) as u32, window: 4 };
            let empty_bits = Array::try_fast_flash_attention(&q, &k_clean, &v_clean, scale, empty_mask)
                .unwrap()
                .to_bits()
                .unwrap();
            assert!(
                empty_bits.iter().all(|&b| b == qnan),
                "empty window dt={dt:?} d={d} tk={tk} must emit canonical qNaN ({qnan:#x})"
            );

            // Mixed empty & non-empty rows inside the SAME tile:
            // offset = tk, window = 2 -> qi=0 sees [tk-1, tk) (1 key!), qi=1..3 see [tk, tk) (empty -> qNaN!)
            let mixed_mask = AttnMask::Causal { offset: tk as u32, window: 2 };
            let mixed = Array::try_fast_flash_attention(&q, &k_clean, &v_clean, scale, mixed_mask).unwrap();
            let mixed_bits = mixed.to_bits().unwrap();
            let mixed_f32 = mixed.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            for hh in 0..h {
                let off0 = (hh * tq) * d;
                assert!(mixed_f32[off0..off0 + d].iter().all(|x| x.is_finite()), "mixed qi=0 must be finite");
                for qi in 1..tq {
                    let off = (hh * tq + qi) * d;
                    assert!(
                        mixed_bits[off..off + d].iter().all(|&b| b == qnan),
                        "mixed qi={qi} empty row must be canonical qNaN ({qnan:#x})"
                    );
                }
            }
        }

        // Multi-split (`tk = 2048, window = 1024`, `vis_est = 1024 -> splits = 16 -> direct_out == false`)
        // forces `t1_attn_flash_decode_reduce` on both an all-empty window (`offset = 4096`) and a
        // mixed-tile finite/empty control (`offset = 3070`: qi=0 sees key 2047, qi=1..3 empty).
        {
            let tk = 2048usize;
            let q = make_tensor(&mut rng, &[b, h, tq, d], dt, Device::Gpu);
            let k = make_tensor(&mut rng, &[b, hkv, tk, d], dt, Device::Gpu);
            let v = make_tensor(&mut rng, &[b, hkv, tk, d], dt, Device::Gpu);
            let all_empty_mask = AttnMask::Causal { offset: 4096, window: 1024 };
            let all_empty_bits = Array::try_fast_flash_attention(&q, &k, &v, scale, all_empty_mask)
                .unwrap()
                .to_bits()
                .unwrap();
            assert!(
                all_empty_bits.iter().all(|&b| b == qnan),
                "multi-split all-empty window dt={dt:?} d={d} must emit canonical qNaN ({qnan:#x})"
            );

            let mixed_ms_mask = AttnMask::Causal { offset: 3070, window: 1024 };
            let mixed_ms = Array::try_fast_flash_attention(&q, &k, &v, scale, mixed_ms_mask).unwrap();
            let mixed_ms_bits = mixed_ms.to_bits().unwrap();
            let mixed_ms_f32 = mixed_ms.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact_ms_f32 = Array::attention(&q, &k, &v, scale, mixed_ms_mask)
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            for hh in 0..h {
                let off0 = (hh * tq) * d;
                assert!(
                    mixed_ms_f32[off0..off0 + d].iter().all(|x| x.is_finite()),
                    "multi-split mixed control dt={dt:?} d={d} h={hh} qi=0 must be finite"
                );
                let tol = if dt == Dtype::BF16 { 2.5e-2 } else if dt == Dtype::F16 { 8e-3 } else { 2e-3 };
                check_close(
                    &mixed_ms_f32[off0..off0 + d],
                    &exact_ms_f32[off0..off0 + d],
                    tol,
                    tol,
                    &format!("multi-split mixed control dt={dt:?} d={d} h={hh} qi=0"),
                );
                for qi in 1..tq {
                    let off = (hh * tq + qi) * d;
                    assert!(
                        mixed_ms_bits[off..off + d].iter().all(|&b| b == qnan),
                        "multi-split mixed control dt={dt:?} d={d} h={hh} qi={qi} must be canonical qNaN ({qnan:#x})"
                    );
                }
            }
        }
    }
}

/// MLA `t1_attn_mla_decode_mm` (`tq in 1..=4`) at real `MIN_KEYS = 4096` (no env override):
/// parity vs T2 `Exact`, `0-ULP` repeat determinism, odd `H`, and causal NaN isolation at `offset + 1`.
#[test]
fn mla_decode_mm_tq1_to_4_at_default_min_keys_4096_and_nan_isolation() {
    let mut rng = Rng::new(0x51a1_4096);
    let (h, dk, dv, tk) = (9usize, 128usize, 64usize, 4096usize); // odd H=9 -> 9*4=36 rows (5 tiles, last nr=4)
    let scale = 1.0 / (dk as f32).sqrt();
    let kv_clean_v: Vec<f32> = (0..tk * dk).map(|_| rng.uniform(-0.4, 0.4)).collect();
    let kv_f16 = Array::from_slice(&kv_clean_v, &[1, 1, tk, dk], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap()
        .try_contiguous()
        .unwrap();

    for tq in 1usize..=4 {
        for (q_dt, atol, rtol) in [(Dtype::F16, 4e-3f32, 4e-3f32), (Dtype::F32, 2e-3, 2e-3)] {
            let q = make_tensor(&mut rng, &[1, h, tq, dk], q_dt, Device::Gpu);
            let offset = tk - tq;
            let fast1 = q.try_fast_mla_attention(&kv_f16, dv, scale, offset, true).unwrap();
            let fast2 = q.try_fast_mla_attention(&kv_f16, dv, scale, offset, true).unwrap();
            let exact = q.try_mla_attention(&kv_f16, dv, scale, offset, true).unwrap();
            assert_eq!(
                fast1.to_bits().unwrap(),
                fast2.to_bits().unwrap(),
                "MLA decode_mm repeat 0-ULP tq={tq} {q_dt:?}"
            );
            check_close(
                &fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                atol,
                rtol,
                &format!("MLA decode_mm tk=4096 tq={tq} {q_dt:?}"),
            );
        }
    }

    // Causal NaN isolation at `offset + 1` on `t1_attn_mla_decode_mm` (both latent value col 0 and RoPE tail col dv+3)
    let tq = 4usize;
    let offset = tk - tq; // 4092; offset + 1 = 4093 (in Phase B)
    let q = make_tensor(&mut rng, &[1, h, tq, dk], Dtype::F16, Device::Gpu);
    let clean_bits = q.try_fast_mla_attention(&kv_f16, dv, scale, offset, true).unwrap().to_bits().unwrap();
    for poison_col in [0usize, dv + 3] {
        let mut kv_p = kv_clean_v.clone();
        kv_p[(offset + 1) * dk + poison_col] = f32::NAN;
        let kv_p_arr = Array::from_slice(&kv_p, &[1, 1, tk, dk], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap()
            .try_contiguous()
            .unwrap();
        let bits = q.try_fast_mla_attention(&kv_p_arr, dv, scale, offset, true).unwrap().to_bits().unwrap();
        let qnan = canonical_qnan_bits(Dtype::F16);
        for hh in 0..h {
            for qi in 0..tq {
                let off = (hh * tq + qi) * dv;
                if qi == 0 {
                    assert_eq!(
                        &bits[off..off + dv],
                        &clean_bits[off..off + dv],
                        "MLA NaN@offset+1 col={poison_col} h={hh} qi=0 must stay 0-ULP identical"
                    );
                } else {
                    assert!(
                        bits[off..off + dv].iter().all(|&b| b == qnan),
                        "MLA NaN@offset+1 col={poison_col} h={hh} qi={qi} must be canonical qNaN ({qnan:#x})"
                    );
                }
            }
        }
    }
}

/// Subprocess child driven with `RUSTYMETAL_MLA_MM_MIN_KEYS=1` to exercise `t1_attn_mla_decode_mm`
/// on short edge-case shapes (empty Phase A at `offset + 1 == 256`, `offset == 0`, non-causal,
/// `dk=576/dv=512` GLM shape, `B=2`, `BF16` native matrix if supported, unaligned `q_off`/`kv_off`,
/// and `T2 Exact` GPU == CPU `0-ULP`).
#[test]
fn mla_decode_mm_min_keys_1_edge_cases_subprocess() {
    if std::env::var("RX_SINGLE_PASS_MLA_CHILD").as_deref() == Ok("1") {
        run_mla_mm_edge_cases();
    } else {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .env("RX_SINGLE_PASS_MLA_CHILD", "1")
            .env("RUSTYMETAL_MLA_MM_MIN_KEYS", "1")
            .args(["--exact", "mla_decode_mm_min_keys_1_edge_cases_subprocess", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "child failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }
}

fn run_mla_mm_edge_cases() {
    let mut rng = Rng::new(0x51a1_0001);
    let dtypes: &[(Dtype, Dtype, f32, f32)] = &[
        (Dtype::F16, Dtype::F16, 4e-3, 4e-3),
        (Dtype::F32, Dtype::F16, 2e-3, 2e-3),
        (Dtype::BF16, Dtype::BF16, 2.5e-2, 2e-2),
        (Dtype::F32, Dtype::BF16, 2e-3, 2e-3),
    ];

    // 1. Split-boundary empty Phase A (`tk = 259, offset = 255, tq = 4`: split 0 is [0,256) Phase A,
    //    split 1 is [256,259) with EMPTY Phase A and 3 Phase B diagonal keys!) + `offset = 0` + non-causal.
    for &(b, h, dk, dv, tq, tk, offset, causal) in &[
        (1usize, 20usize, 576usize, 512usize, 4usize, 259usize, 255usize, true), // GLM shape + empty Phase A split 1!
        (1, 5, 128, 64, 4, 4, 0, true),                                         // offset=0: 1 Phase A key + 3 Phase B keys
        (2, 7, 320, 256, 3, 260, 257, true),                                    // B=2, odd H=7, Mistral shape
        (1, 9, 128, 64, 4, 300, 296, false),                                    // non-causal
        (1, 3, 128, 64, 4, 64, 63, true),                                       // offset + 1 >= tk (Phase B empty)
    ] {
        let scale = 1.0 / (dk as f32).sqrt();
        for &(q_dt, kv_dt, atol, rtol) in dtypes {
            let q = make_tensor(&mut rng, &[b, h, tq, dk], q_dt, Device::Gpu);
            let kv = make_tensor(&mut rng, &[b, 1, tk, dk], kv_dt, Device::Gpu);
            let fast1 = q.try_fast_mla_attention(&kv, dv, scale, offset, causal).unwrap();
            let fast2 = q.try_fast_mla_attention(&kv, dv, scale, offset, causal).unwrap();
            let exact = q.try_mla_attention(&kv, dv, scale, offset, causal).unwrap();
            assert_eq!(fast1.to_bits().unwrap(), fast2.to_bits().unwrap());
            check_close(
                &fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                atol,
                rtol,
                &format!("MLA edge b={b} h={h} dk={dk} dv={dv} tq={tq} tk={tk} off={offset} causal={causal} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }

    // 2. Causal NaN isolation specifically on the empty-Phase-A split (`tk = 259, offset = 255, tq = 4`, NaN @ 256)
    let (h, dk, dv, tq, tk, offset) = (5usize, 128usize, 64usize, 4usize, 259usize, 255usize);
    let scale = 1.0 / (dk as f32).sqrt();
    let kv_v: Vec<f32> = (0..tk * dk).map(|_| rng.uniform(-0.4, 0.4)).collect();
    for (q_dt, kv_dt) in [(Dtype::F16, Dtype::F16), (Dtype::F32, Dtype::F16), (Dtype::BF16, Dtype::BF16)] {
        let q = make_tensor(&mut rng, &[1, h, tq, dk], q_dt, Device::Gpu);
        let kv_clean = Array::from_slice(&kv_v, &[1, 1, tk, dk], Device::Gpu).unwrap().try_astype(kv_dt).unwrap().try_contiguous().unwrap();
        let clean_bits = q.try_fast_mla_attention(&kv_clean, dv, scale, offset, true).unwrap().to_bits().unwrap();
        let mut kv_p = kv_v.clone();
        kv_p[(offset + 1) * dk + 7] = f32::NAN;
        let kv_poison = Array::from_slice(&kv_p, &[1, 1, tk, dk], Device::Gpu).unwrap().try_astype(kv_dt).unwrap().try_contiguous().unwrap();
        let bits = q.try_fast_mla_attention(&kv_poison, dv, scale, offset, true).unwrap().to_bits().unwrap();
        let qnan = canonical_qnan_bits(q_dt);
        for hh in 0..h {
            for qi in 0..tq {
                let off = (hh * tq + qi) * dv;
                if qi == 0 {
                    assert_eq!(&bits[off..off + dv], &clean_bits[off..off + dv], "empty-Phase-A split qi=0 must be 0-ULP immune");
                } else {
                    assert!(bits[off..off + dv].iter().all(|&b| b == qnan), "empty-Phase-A split qi={qi} must be canonical qNaN");
                }
            }
        }
    }

    // 3. Unaligned Q view + aligned vs unaligned KV offset (fallback cleanly) + T2 GPU == CPU 0-ULP
    let q_big = make_tensor(&mut rng, &[h * tq * dk + 3], Dtype::F32, Device::Gpu);
    let q_unaligned = q_big.try_slice(0, 3, 3 + h * tq * dk).unwrap().try_reshape(&[1, h, tq, dk]).unwrap();
    let kv_big = make_tensor(&mut rng, &[tk * dk + 16], Dtype::F16, Device::Gpu);
    for kv_off in [8usize, 4usize] {
        let kv_view = kv_big.try_slice(0, kv_off, kv_off + tk * dk).unwrap().try_reshape(&[1, 1, tk, dk]).unwrap();
        let fast = q_unaligned.try_fast_mla_attention(&kv_view, dv, scale, offset, true).unwrap();
        let exact = q_unaligned.try_mla_attention(&kv_view, dv, scale, offset, true).unwrap();
        check_close(
            &fast.to_vec().unwrap(),
            &exact.to_vec().unwrap(),
            2e-3,
            2e-3,
            &format!("MLA unaligned q_off=3 kv_off={kv_off}"),
        );
        if kv_off == 8 {
            let exact_c = copy_to_cpu(&q_unaligned)
                .try_mla_attention(&copy_to_cpu(&kv_view), dv, scale, offset, true)
                .unwrap();
            assert_eq!(exact.to_bits().unwrap(), exact_c.to_bits().unwrap(), "MLA T2 Exact GPU==CPU 0-ULP");
        }
    }
}
