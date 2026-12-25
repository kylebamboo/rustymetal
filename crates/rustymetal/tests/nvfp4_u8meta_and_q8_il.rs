#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verification suite for `nvfp4-u8meta-and-q8-qmv-il`:
//! 1. Compact `NVFP4` `META: U32 [N, 1 + K/64]` (`4.508 bpw`):
//!    - T2 (`Exact`) `0-ULP` GPU == CPU == `reference::gguf::dequant_f32` across scalar `.scale`,
//!      subnormal-range `weight_scale_2 = 1e-4` (zero FP16 underflow), stacked `QKV` (`3` scales),
//!      stacked `gate/up` (`2` scales), per-row scales (`N` scales), and 3-D MoE (`from_nvfp4_planes`).
//! 2. Dedicated T1 `M == 1` `il_kernel` (`gguf_q80_t1.metal`, `gguf_nvfp4_t1.metal`) and updated
//!    `T1DeqTile<T1GgufNVFP4, 32u|64u>` / `T1GgufNVFP4::seg`:
//!    - `qmv` across all schedule regimes (`N < 4096` -> `(2,2)`, `N >= 4096` -> `(4,2)`,
//!      `N >= 65536` -> `(3,4)`), `qmv_add` (`0-ULP` vs unfused Fast), fused `act` (SwiGLU & GeGLU,
//!      distinct gate/up NVFP4 scales), `mm32`/`mm64`/`mm16_sk` (split-K `k_start > 0`), `mm64_act`,
//!      and gathered MoE (`moe_qmv` & `moe_mm`), plus `0-ULP` repeat determinism and massive-activation
//!      non-cancellation across `{F32, F16, BF16}`.

use reference::gguf::{GgufFormat, KVALUES_MXFP4, apply_nvfp4_scales, dequant_f32, repack, ue4m3_to_f32};
use reference::rng::Rng;
use rustymetal::nn::Linear;
use rustymetal::{Array, Device, Dtype, GgufWeight};

fn make_nvfp4_raw(n: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(64));
    let mut rng = Rng::new(seed);
    let ue_pool: [u8; 10] = [0x00, 0x01, 0x07, 0x20, 0x38, 0x40, 0x48, 0x50, 0x7f, 0xff];
    let n_blks = n * (k / 64);
    let mut raw = Vec::with_capacity(n_blks * 36);
    for b in 0..n_blks {
        for s in 0..4usize {
            let idx = (rng.next_u32() as usize + b + s) % ue_pool.len();
            raw.push(ue_pool[idx]);
        }
        for _ in 0..32 {
            raw.push((rng.next_u32() & 0xff) as u8);
        }
    }
    raw
}

fn make_q80_raw(n: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(32));
    let mut rng = Rng::new(seed);
    let scales: [u16; 6] = [0x1800, 0x1c00, 0x2000, 0x2400, 0x9c00, 0x2200]; // +-0.002..0.016 (weights ~[-1, 1])
    let n_blks = n * (k / 32);
    let mut raw = Vec::with_capacity(n_blks * 34);
    for b in 0..n_blks {
        let d = scales[(rng.next_u32() as usize + b) % scales.len()];
        raw.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            // signed int8 in [-64, 63]
            let q = ((rng.next_u32() % 127) as i32 - 64) as i8;
            raw.push(q as u8);
        }
    }
    raw
}

fn make_weight(raw: &[u8], fmt: GgufFormat, shape: &[usize], scales: Option<&[f32]>, dev: Device) -> GgufWeight {
    match scales {
        Some(sc) => GgufWeight::from_blocks_scaled(raw, fmt, shape, dev, sc).unwrap(),
        None => GgufWeight::from_blocks(raw, fmt, shape, dev).unwrap(),
    }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{ctx}[{i}]: non-finite {a} vs {b}");
        let lim = tol * b.abs().max(1.0);
        assert!(
            (a - b).abs() <= lim,
            "{ctx}[{i}]: got={a} want={b} diff={} > lim={lim}",
            (a - b).abs()
        );
    }
}

#[test]
fn nvfp4_compact_meta_t2_exact_zero_ulp_scalar_qkv_gateup_perrow_moe_and_tiny_scale() {
    let mut rng = Rng::new(0x4e56_0001);
    let k = 128usize;

    // 1. Scalar + tiny weight_scale_2 = 1e-4 (would underflow FP16 if pre-multiplied with UE4M3 2^-10)
    for (tag, n, scales) in [
        ("scalar_normal", 8usize, vec![0.375f32]),
        ("tiny_1e_4", 8usize, vec![1e-4f32]),
        ("per_row", 8usize, vec![1e-4, 0.05, 0.25, 0.5, 1.0, 1.5, 2.25, 0.125]),
    ] {
        let raw = make_nvfp4_raw(n, k, 0x101 + scales.len() as u64);
        let mut planes = repack(GgufFormat::NVFP4, &raw, n, k).unwrap();
        assert_eq!(planes.meta.len(), n * (1 + k / 64), "{tag}: compact meta word count");
        apply_nvfp4_scales(&mut planes.meta, n, k, &scales).unwrap();

        let wg = make_weight(&raw, GgufFormat::NVFP4, &[n, k], Some(&scales), Device::Gpu);
        let wc = make_weight(&raw, GgufFormat::NVFP4, &[n, k], Some(&scales), Device::Cpu);
        assert_eq!(wg.planes().1.shape(), &[n, 1 + k / 64]);

        // Dequantize 0-ULP GPU == CPU == reference::gguf::dequant_f32
        let dg = wg.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap();
        let dc = wc.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap();
        assert_eq!(dg, dc, "{tag}: dequant GPU != CPU");
        for r in 0..n {
            for c in 0..k {
                let want = dequant_f32(GgufFormat::NVFP4, &planes, k, r, c).to_bits();
                assert_eq!(dg[r * k + c], want, "{tag}: dequant ({r},{c}) != reference");
            }
        }

        // Exact T2 matmul 0-ULP GPU == CPU across F32/F16/BF16 and M in {1, 4}
        for m in [1usize, 4] {
            let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
            for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
                let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
                assert_eq!(
                    xg.try_gguf_matmul(&wg).unwrap().to_bits().unwrap(),
                    xc.try_gguf_matmul(&wc).unwrap().to_bits().unwrap(),
                    "{tag} T2 M={m} {dt:?} GPU != CPU"
                );
            }
        }
    }

    // 2. Stacked QKV (3 distinct scales via Linear::fuse) & Gate/Up (2 distinct scales):
    //    row word 0 carries each slice's scale cleanly across concatenation!
    let make_lin = |n: usize, sc: f32, seed: u64, dev: Device| {
        let raw = make_nvfp4_raw(n, k, seed);
        Linear::Gguf {
            w: GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[n, k], dev, &[sc]).unwrap(),
            bias: None,
        }
    };
    let q_g = make_lin(8, 1e-4, 0x201, Device::Gpu);
    let k_g = make_lin(4, 0.25, 0x202, Device::Gpu);
    let v_g = make_lin(4, 1.75, 0x203, Device::Gpu);
    let qkv_g = Linear::fuse(&[&q_g, &k_g, &v_g]).unwrap().unwrap();
    let q_c = make_lin(8, 1e-4, 0x201, Device::Cpu);
    let k_c = make_lin(4, 0.25, 0x202, Device::Cpu);
    let v_c = make_lin(4, 1.75, 0x203, Device::Cpu);
    let qkv_c = Linear::fuse(&[&q_c, &k_c, &v_c]).unwrap().unwrap();
    let xv: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let xg = Array::from_slice(&xv, &[2, k], Device::Gpu).unwrap();
    let xc = Array::from_slice(&xv, &[2, k], Device::Cpu).unwrap();
    assert_eq!(
        qkv_g.forward(&xg).unwrap().to_bits().unwrap(),
        qkv_c.forward(&xc).unwrap().to_bits().unwrap(),
        "stacked QKV NVFP4 T2 GPU != CPU"
    );

    let g_g = make_lin(12, 0.015, 0x301, Device::Gpu);
    let u_g = make_lin(12, 3.25, 0x302, Device::Gpu);
    let gu_g = Linear::fuse(&[&g_g, &u_g]).unwrap().unwrap();
    let g_c = make_lin(12, 0.015, 0x301, Device::Cpu);
    let u_c = make_lin(12, 3.25, 0x302, Device::Cpu);
    let gu_c = Linear::fuse(&[&g_c, &u_c]).unwrap().unwrap();
    assert_eq!(
        gu_g.forward(&xg).unwrap().to_bits().unwrap(),
        gu_c.forward(&xc).unwrap().to_bits().unwrap(),
        "stacked gate/up NVFP4 T2 GPU != CPU"
    );

    // 3. 3-D MoE `from_nvfp4_planes` with distinct per-expert scales including 1e-4: T2 GPU == CPU 0-ULP!
    let (e, n_e) = (4usize, 8usize);
    let exp_scales = [1e-4f32, 0.125, 0.75, 2.5];
    let raw_e = make_nvfp4_raw(e * n_e, k, 0x401);
    let mut p_e = repack(GgufFormat::NVFP4, &raw_e, e * n_e, k).unwrap();
    apply_nvfp4_scales(&mut p_e.meta, e * n_e, k, &exp_scales).unwrap();
    let qs_c = Array::from_indices(&p_e.qs, &[e * n_e, k / 8], Device::Cpu).unwrap();
    let mt_c = Array::from_indices(&p_e.meta, &[e * n_e, 1 + k / 64], Device::Cpu).unwrap();
    let w_moe_c = GgufWeight::from_nvfp4_planes(vec![e, n_e, k], qs_c.clone(), mt_c.clone()).unwrap();
    let w_moe_g = GgufWeight::from_nvfp4_planes(vec![e, n_e, k], qs_c.on(Device::Gpu), mt_c.on(Device::Gpu)).unwrap();

    let x_m: Vec<f32> = (0..6 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let idx_v = [0u32, 3, 1, 2, 0, 2];
    let xm_g = Array::from_slice(&x_m, &[6, 1, k], Device::Gpu).unwrap();
    let xm_c = Array::from_slice(&x_m, &[6, 1, k], Device::Cpu).unwrap();
    let ix_g = Array::from_indices(&idx_v, &[6, 1], Device::Gpu).unwrap();
    let ix_c = Array::from_indices(&idx_v, &[6, 1], Device::Cpu).unwrap();
    assert_eq!(
        xm_g.try_gather_gguf_matmul(&ix_g, &w_moe_g).unwrap().to_bits().unwrap(),
        xm_c.try_gather_gguf_matmul(&ix_c, &w_moe_c).unwrap().to_bits().unwrap(),
        "3-D MoE from_nvfp4_planes T2 GPU != CPU 0-ULP"
    );
}

#[test]
fn t1_q80_and_nvfp4_il_qmv_add_act_gemm_splitk_and_moe_parity() {
    let mut rng = Rng::new(0x8844_0002);

    // 1. Q8_0 and NVFP4 across all three M==1 schedule regimes:
    //    N=17 (odd tail -> (2,2)), N=4097 (odd tail -> (4,2)), plus N=65536 ((3,4) in F16 for speed),
    //    covering qmv, qmv_add (0-ULP vs unfused Fast), and repeat determinism.
    for fmt in [GgufFormat::Q8_0, GgufFormat::NVFP4] {
        for &(n, k, dtypes) in &[
            (17usize, 128usize, &[Dtype::F32, Dtype::F16, Dtype::BF16][..]),
            (4097usize, 128usize, &[Dtype::F32, Dtype::BF16][..]),
            (65536usize, 64usize, &[Dtype::F16][..]),
        ] {
            let raw = if fmt == GgufFormat::Q8_0 {
                make_q80_raw(n, k, 0x500 + n as u64)
            } else {
                make_nvfp4_raw(n, k, 0x600 + n as u64)
            };
            let sc = [0.25f32];
            let scales = (fmt == GgufFormat::NVFP4).then_some(&sc[..]);
            let wg = make_weight(&raw, fmt, &[n, k], scales, Device::Gpu);
            let wc = make_weight(&raw, fmt, &[n, k], scales, Device::Cpu);

            let xv: Vec<f32> = (0..k).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let rv: Vec<f32> = (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect();
            for &dt in dtypes {
                let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
                let rg = Array::from_slice(&rv, &[1, n], Device::Gpu).unwrap().try_astype(dt).unwrap();

                let y1 = xg.try_fast_gguf_matmul(&wg).unwrap();
                let y2 = xg.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "{fmt:?} N={n} {dt:?} qmv repeat 0-ULP");

                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = xc.try_gguf_matmul(&wc).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = match (fmt, dt) {
                    (GgufFormat::Q8_0, Dtype::F32) => 5e-5,
                    // `make_nvfp4_raw` mixes 0xff (240.0 * 12 = 2880) with 0x01 (2^-10), yielding ~1500x cancellation in F32.
                    (GgufFormat::NVFP4, Dtype::F32) => 5e-4,
                    (_, Dtype::F16) => 3e-3,
                    (_, Dtype::BF16) => 2e-2,
                    _ => unreachable!(),
                };
                assert_close(&got, &want, tol, &format!("{fmt:?} qmv N={n} {dt:?}"));

                // Fused qmv_add must match unfused Fast `y1 + rg` 0-ULP!
                let fused_add = xg.try_fast_gguf_matmul_add(&wg, &rg).unwrap();
                let unfused_add = &y1 + &rg;
                assert_eq!(
                    fused_add.to_bits().unwrap(),
                    unfused_add.to_bits().unwrap(),
                    "{fmt:?} N={n} {dt:?} qmv_add != unfused Fast 0-ULP"
                );
            }
        }
    }

    // 2. Fused `act` (SwiGLU & GeGLU) for Q8_0 and NVFP4 (with distinct gate/up scales on NVFP4!)
    //    for both M=1 (`il_kernel` `act_nr2_sg4`) and M=64 (`mm64_act`), plus mm32 (M=24) & split-K mm16_sk (M=16, K=1024).
    for fmt in [GgufFormat::Q8_0, GgufFormat::NVFP4] {
        let (n, k) = (25usize, 128usize);
        let raw_gu = if fmt == GgufFormat::Q8_0 {
            make_q80_raw(2 * n, k, 0x701)
        } else {
            make_nvfp4_raw(2 * n, k, 0x702)
        };
        let mut gu_scales = vec![0.001f32; n];
        gu_scales.extend(std::iter::repeat_n(0.002f32, n)); // distinct gate vs up scale!
        let scales = (fmt == GgufFormat::NVFP4).then_some(gu_scales.as_slice());
        let w_gu_g = make_weight(&raw_gu, fmt, &[2 * n, k], scales, Device::Gpu);
        let w_gu_c = make_weight(&raw_gu, fmt, &[2 * n, k], scales, Device::Cpu);

        for m in [1usize, 64] {
            let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
            for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
                let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
                let dense_gu = xc.try_gguf_matmul(&w_gu_c).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                for is_geglu in [false, true] {
                    let y1 = xg.try_fast_gguf_act(&w_gu_g, is_geglu).unwrap();
                    let y2 = xg.try_fast_gguf_act(&w_gu_g, is_geglu).unwrap();
                    assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "{fmt:?} act M={m} geglu={is_geglu} {dt:?} repeat");
                    let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    let mut want = Vec::with_capacity(m * n);
                    for row in 0..m {
                        for col in 0..n {
                            let g = dense_gu[row * 2 * n + col];
                            let u = dense_gu[row * 2 * n + n + col];
                            let a = if is_geglu {
                                let inner = 0.797_884_6_f32 * (g + 0.044715f32 * g * g * g);
                                0.5 * g * (1.0 + inner.clamp(-15.0, 15.0).tanh())
                            } else {
                                g / (1.0 + (-g).exp())
                            };
                            want.push(a * u);
                        }
                    }
                    let tol = match (m, dt) {
                        (1, Dtype::F32) => 5e-4,
                        (1, Dtype::F16) => 6e-3,
                        (1, Dtype::BF16) => 3e-2,
                        (_, Dtype::F32) => 1.5e-2,
                        (_, Dtype::F16) => 2e-2,
                        (_, Dtype::BF16) => 4e-2,
                        _ => unreachable!(),
                    };
                    assert_close(&got, &want, tol, &format!("{fmt:?} act M={m} geglu={is_geglu} {dt:?}"));
                }
            }
        }

        // mm32 (M=24, K=512 -> skips split-K since K < 1024)
        let (n_mm32, k_mm32) = (32usize, 512usize);
        let raw_mm32 = if fmt == GgufFormat::Q8_0 {
            make_q80_raw(n_mm32, k_mm32, 0x7f1)
        } else {
            make_nvfp4_raw(n_mm32, k_mm32, 0x7f2)
        };
        let mm32_scales: Vec<f32> = (0..n_mm32).map(|r| 0.0005 + 0.0001 * (r as f32)).collect();
        let mm32_sc = (fmt == GgufFormat::NVFP4).then_some(mm32_scales.as_slice());
        let w_mm32_g = make_weight(&raw_mm32, fmt, &[n_mm32, k_mm32], mm32_sc, Device::Gpu);
        let w_mm32_c = make_weight(&raw_mm32, fmt, &[n_mm32, k_mm32], mm32_sc, Device::Cpu);
        let xv_mm32: Vec<f32> = (0..24 * k_mm32).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let xg_mm32 = Array::from_slice(&xv_mm32, &[24, k_mm32], Device::Gpu).unwrap();
        let xc_mm32 = Array::from_slice(&xv_mm32, &[24, k_mm32], Device::Cpu).unwrap();
        let got_mm32 = xg_mm32.try_fast_gguf_matmul(&w_mm32_g).unwrap().to_vec().unwrap();
        let want_mm32 = xc_mm32.try_gguf_matmul(&w_mm32_c).unwrap().to_vec().unwrap();
        assert_close(&got_mm32, &want_mm32, 1.5e-2, &format!("{fmt:?} GEMM mm32 M=24 K={k_mm32}"));

        // split-K mm16_sk (M=16, M=24 at K=1024 -> exercises non-zero k_start in T1DeqTile!) & mm64 (M=64)
        let (n_sk, k_sk) = (32usize, 1024usize);
        let raw_sk = if fmt == GgufFormat::Q8_0 {
            make_q80_raw(n_sk, k_sk, 0x801)
        } else {
            make_nvfp4_raw(n_sk, k_sk, 0x802)
        };
        let sk_scales: Vec<f32> = (0..n_sk).map(|r| 0.0005 + 0.0001 * (r as f32)).collect();
        let sc_opt = (fmt == GgufFormat::NVFP4).then_some(sk_scales.as_slice());
        let w_sk_g = make_weight(&raw_sk, fmt, &[n_sk, k_sk], sc_opt, Device::Gpu);
        let w_sk_c = make_weight(&raw_sk, fmt, &[n_sk, k_sk], sc_opt, Device::Cpu);
        for m in [16usize, 24, 64] {
            let xv: Vec<f32> = (0..m * k_sk).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let xg = Array::from_slice(&xv, &[m, k_sk], Device::Gpu).unwrap();
            let xc = Array::from_slice(&xv, &[m, k_sk], Device::Cpu).unwrap();
            let got = xg.try_fast_gguf_matmul(&w_sk_g).unwrap().to_vec().unwrap();
            let want = xc.try_gguf_matmul(&w_sk_c).unwrap().to_vec().unwrap();
            assert_close(&got, &want, 1.5e-2, &format!("{fmt:?} GEMM M={m} K={k_sk}"));
        }
    }

    // 3. T1 Gathered MoE on NVFP4 (decode M=1 + bucketed prefill M=48 exercising moe_qmv & moe_mm)
    let (e, n_e, k_e) = (4usize, 32usize, 128usize);
    let exp_scales = [0.002f32, 0.005, 0.008, 0.012];
    let raw_moe = make_nvfp4_raw(e * n_e, k_e, 0x901);
    let w_moe_g = make_weight(&raw_moe, GgufFormat::NVFP4, &[e, n_e, k_e], Some(&exp_scales), Device::Gpu);
    let w_moe_c = make_weight(&raw_moe, GgufFormat::NVFP4, &[e, n_e, k_e], Some(&exp_scales), Device::Cpu);
    for m in [1usize, 48] {
        let xv: Vec<f32> = (0..m * k_e).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let idx: Vec<u32> = (0..m).map(|i| (i % e) as u32).collect();
        let xg = Array::from_slice(&xv, &[m, 1, k_e], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[m, 1, k_e], Device::Cpu).unwrap();
        let ig = Array::from_indices(&idx, &[m, 1], Device::Gpu).unwrap();
        let ic = Array::from_indices(&idx, &[m, 1], Device::Cpu).unwrap();
        let got = xg.try_fast_gather_gguf_matmul(&ig, &w_moe_g).unwrap().to_vec().unwrap();
        let want = xc.try_gather_gguf_matmul(&ic, &w_moe_c).unwrap().to_vec().unwrap();
        assert_close(&got, &want, if m == 1 { 1e-4 } else { 1.5e-2 }, &format!("NVFP4 MoE M={m}"));
    }

    // 4. Non-cancellation on massive activation spike (1e5) for Q8_0 and NVFP4 il_kernels
    for fmt in [GgufFormat::Q8_0, GgufFormat::NVFP4] {
        let (n, k) = (8usize, 64usize);
        let raw = if fmt == GgufFormat::Q8_0 { make_q80_raw(n, k, 0xa01) } else { make_nvfp4_raw(n, k, 0xa02) };
        let sc = [0.25f32];
        let scales = (fmt == GgufFormat::NVFP4).then_some(&sc[..]);
        let wg = make_weight(&raw, fmt, &[n, k], scales, Device::Gpu);
        let wc = make_weight(&raw, fmt, &[n, k], scales, Device::Cpu);
        let mut xv = vec![0.01f32; k];
        xv[3] = 1e5;
        let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap();
        let got = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let want = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
        assert_close(&got, &want, 1e-5, &format!("{fmt:?} massive activation spike"));
    }
}

/// Build a single 64-weight NVFP4 raw block (`36 B`: 4 UE4M3 scales + 32 nibble bytes)
/// with one active element at index `elem` (`0..64`, sub-block `elem / 16`) and all other nibbles `0`.
fn nvfp4_onehot_block(elem: usize, nib: u8, d_byte: u8) -> [u8; 36] {
    assert!(elem < 64 && nib < 16);
    let mut blk = [0u8; 36];
    let sb = elem / 16;
    let j = elem % 16;
    blk[sb] = d_byte;
    // In GGUF NVFP4, each 16-weight group packs j in 0..8 as low nibble of byte j, j+8 as high nibble.
    let byte_off = 4 + sb * 8 + (j % 8);
    blk[byte_off] = if j < 8 { nib } else { nib << 4 };
    blk
}

#[test]
fn t1_nvfp4_ue4m3_shift_matches_all_scale_bytes() {
    let raw: Vec<u8> = (0..=u8::MAX)
        .flat_map(|d| nvfp4_onehot_block(usize::from(d) % 64, 1, d))
        .collect();
    let w = GgufWeight::from_blocks(&raw, GgufFormat::NVFP4, &[256, 64], Device::Gpu).unwrap();
    let x = Array::from_slice(&[1.0f32; 64], &[1, 64], Device::Gpu).unwrap();
    let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
    for d in 0..=u8::MAX {
        assert_eq!(got[usize::from(d)].to_bits(), ue4m3_to_f32(d).to_bits(), "UE4M3 byte {d:#04x}");
    }
}

#[test]
fn t1_nvfp4_swar_half2_matches_every_nibble_at_every_position() {
    let raw: Vec<u8> = (0..64)
        .flat_map(|elem| (0..16).flat_map(move |nib| nvfp4_onehot_block(elem, nib, 0x40)))
        .collect();
    let w = GgufWeight::from_blocks(&raw, GgufFormat::NVFP4, &[64 * 16, 64], Device::Gpu).unwrap();
    let xv: Vec<f32> = (1..=64).map(|val| val as f32).collect();
    let x = Array::from_slice(&xv, &[1, 64], Device::Gpu).unwrap();
    let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
    for (elem, &val) in xv.iter().enumerate() {
        for (nib, &quant) in KVALUES_MXFP4.iter().enumerate() {
            let want = val * f32::from(quant);
            assert_eq!(got[16 * elem + nib].to_bits(), want.to_bits(), "E2M1 nibble {nib:#x} at element {elem}");
        }
    }
}

#[test]
fn t1_nvfp4_zero_and_ftz_scale_propagate_nan() {
    let row_s2 = f32::MIN_POSITIVE;
    let raw = [0x00, 0x38].map(|d| nvfp4_onehot_block(19, 1, d)).concat();
    let wg = GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[2, 64], Device::Gpu, &[row_s2]).unwrap();
    let wc = GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[2, 64], Device::Cpu, &[row_s2]).unwrap();
    let mut xv = [0.0f32; 64];
    xv[19] = f32::from_bits(0x7fc0_0000);
    let xg = Array::from_slice(&xv, &[1, 64], Device::Gpu).unwrap();
    let xc = Array::from_slice(&xv, &[1, 64], Device::Cpu).unwrap();
    let want = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
    let residual = Array::from_slice(&[0.25f32; 2], &[1, 2], Device::Gpu).unwrap();
    let qmv = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
    let add = xg.try_fast_gguf_matmul_add(&wg, &residual).unwrap().to_vec().unwrap();
    assert_eq!(want.into_iter().map(f32::to_bits).collect::<Vec<_>>(), [0x7fc0_0000; 2]);
    for (scale, (&qmv, &add)) in ["zero", "FTZ"].into_iter().zip(qmv.iter().zip(&add)) {
        assert_eq!(qmv.to_bits(), 0x7fc0_0000, "{scale} scale qmv");
        assert_eq!(add.to_bits(), 0x7fc0_0000, "{scale} scale qmv_add");
    }
}

/// Build a 64-weight (2-block) Q8_0 raw row (`68 B`: two 34-byte blocks) with one active element
/// at index `elem` (`0..64`, block `elem / 32`) and all other quants `0`.
fn q80_onehot_row64(elem: usize, q: i8, d_f16_bits: u16) -> [u8; 68] {
    assert!(elem < 64);
    let mut row = [0u8; 68];
    let b = elem / 32;
    let off = b * 34;
    row[off..off + 2].copy_from_slice(&d_f16_bits.to_le_bytes());
    row[off + 2 + (elem % 32)] = q as u8;
    row
}

#[test]
fn t1_nvfp4_and_q80_prescale_ftz_and_overflow_witnesses_qmv_add_and_act() {
    let k = 64usize;

    // 1. NVFP4 FTZ boundary witness:
    //    K=64, x[0]=2^126, nib=0x1 (1.0), d_byte=0x38 (0.5), row_scale_2=2^-126 ->
    //    sc = 0.5 * 2^-126 flushes to 0.0f under T2 FTZ (must yield 0.0, never 0.5).
    {
        let blk = nvfp4_onehot_block(0, 0x1, 0x38);
        let row_s2 = f32::from_bits(0x0080_0000); // 2^-126
        let wg = GgufWeight::from_blocks_scaled(&blk, GgufFormat::NVFP4, &[1, k], Device::Gpu, &[row_s2]).unwrap();
        let wc = GgufWeight::from_blocks_scaled(&blk, GgufFormat::NVFP4, &[1, k], Device::Cpu, &[row_s2]).unwrap();

        let mut xv = vec![0.0f32; k];
        xv[0] = 2.0f32.powi(126);
        let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap();

        let exact = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
        assert_eq!(exact[0].to_bits(), 0x0000_0000, "NVFP4 FTZ Exact oracle must be +0.0");
        let got_qmv = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        assert_eq!(got_qmv[0].to_bits(), 0x0000_0000, "NVFP4 FTZ qmv must flush to +0.0");

        let rg = Array::from_slice(&[0.25f32], &[1, 1], Device::Gpu).unwrap();
        let got_add = xg.try_fast_gguf_matmul_add(&wg, &rg).unwrap().to_vec().unwrap();
        assert_eq!(got_add[0].to_bits(), 0.25f32.to_bits(), "NVFP4 FTZ qmv_add must equal residual 0.25");

        // Fused act (`SwiGLU` & `GeGLU`): row 0 tests gate=FTZ (up=1.0 at k=16), row 1 tests up=FTZ (gate=1.0 at k=16).
        let unit_blk = nvfp4_onehot_block(16, 0x1, 0x40); // nib=1.0, byte=0x40 -> ue4m3=1.0, row_s2=1.0 -> w=1.0
        let mut raw_gu = Vec::with_capacity(4 * 36);
        raw_gu.extend_from_slice(&blk); // gate row 0: FTZ
        raw_gu.extend_from_slice(&unit_blk); // gate row 1: 1.0
        raw_gu.extend_from_slice(&unit_blk); // up row 0: 1.0
        raw_gu.extend_from_slice(&blk); // up row 1: FTZ
        let gu_scales = [row_s2, 1.0f32, 1.0f32, row_s2];
        let w_gu = GgufWeight::from_blocks_scaled(&raw_gu, GgufFormat::NVFP4, &[4, k], Device::Gpu, &gu_scales).unwrap();
        let mut xv_act = vec![0.0f32; k];
        xv_act[0] = 2.0f32.powi(126);
        xv_act[16] = 1.0f32;
        let xg_act = Array::from_slice(&xv_act, &[1, k], Device::Gpu).unwrap();
        for is_geglu in [false, true] {
            let got = xg_act.try_fast_gguf_act(&w_gu, is_geglu).unwrap().to_vec().unwrap();
            assert_eq!(got, vec![0.0f32, 0.0f32], "NVFP4 FTZ act(geglu={is_geglu}) must flush both gate & up to 0.0");
        }
    }

    // 2. NVFP4 finite pre-scale overflow range witnesses:
    //    (a) x=2^118, nib=0x7 (12.0), byte=0xff (240.0), row_scale_2 in {2^-10, 2^-20}
    //        (late row_s2 overflows 2^118 * 12 * 240 = 9.57e38 -> Inf; Exact returns finite 9.346134e35 / 9.127084e32)
    //    (b) x=2^125, nib=0x7 (12.0), byte=0x38 (0.5), row_scale_2 = 2^-10
    //        (factoring sc out of dot overflows 2^125 * 12 = 5.10e38 -> Inf; Exact returns finite 2.4923024e35)
    for &(tag, x_exp, d_byte, row_s2) in &[
        ("x2p118_s2m10", 118i32, 0xffu8, 2.0f32.powi(-10)),
        ("x2p118_s2m20", 118i32, 0xffu8, 2.0f32.powi(-20)),
        ("x2p125_prescale", 125i32, 0x38u8, 2.0f32.powi(-10)),
    ] {
        let blk = nvfp4_onehot_block(0, 0x7, d_byte);
        let wg = GgufWeight::from_blocks_scaled(&blk, GgufFormat::NVFP4, &[1, k], Device::Gpu, &[row_s2]).unwrap();
        let wc = GgufWeight::from_blocks_scaled(&blk, GgufFormat::NVFP4, &[1, k], Device::Cpu, &[row_s2]).unwrap();

        let mut xv = vec![0.0f32; k];
        xv[0] = 2.0f32.powi(x_exp);
        let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap();

        let exact = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
        assert!(exact[0].is_finite() && exact[0] > 0.0, "NVFP4 {tag}: Exact must be positive finite");
        let got_qmv = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        assert_eq!(
            got_qmv[0].to_bits(),
            exact[0].to_bits(),
            "NVFP4 {tag} qmv got={} want={}",
            got_qmv[0],
            exact[0]
        );

        let res = 1.0e30f32;
        let rg = Array::from_slice(&[res], &[1, 1], Device::Gpu).unwrap();
        let got_add = xg.try_fast_gguf_matmul_add(&wg, &rg).unwrap().to_vec().unwrap();
        assert_eq!(
            got_add[0].to_bits(),
            (exact[0] + res).to_bits(),
            "NVFP4 {tag} qmv_add mismatch"
        );

        // Fused act (`SwiGLU` & `GeGLU`): row 0 gate=witness / up=1.0, row 1 gate=1.0 / up=witness
        let unit_blk = nvfp4_onehot_block(16, 0x1, 0x40);
        let mut raw_gu = Vec::with_capacity(4 * 36);
        raw_gu.extend_from_slice(&blk);
        raw_gu.extend_from_slice(&unit_blk);
        raw_gu.extend_from_slice(&unit_blk);
        raw_gu.extend_from_slice(&blk);
        let gu_scales = [row_s2, 1.0f32, 1.0f32, row_s2];
        let w_gu = GgufWeight::from_blocks_scaled(&raw_gu, GgufFormat::NVFP4, &[4, k], Device::Gpu, &gu_scales).unwrap();
        let mut xv_act = vec![0.0f32; k];
        xv_act[0] = 2.0f32.powi(x_exp);
        xv_act[16] = 1.0f32;
        let xg_act = Array::from_slice(&xv_act, &[1, k], Device::Gpu).unwrap();
        for is_geglu in [false, true] {
            let got = xg_act.try_fast_gguf_act(&w_gu, is_geglu).unwrap().to_vec().unwrap();
            let act1 = if is_geglu {
                let inner = 0.797_884_6_f32 * (1.0f32 + 0.044715f32);
                0.5f32 * (1.0f32 + inner.tanh())
            } else {
                1.0f32 / (1.0f32 + (-1.0f32).exp())
            };
            // Row 0: silu(g)*1.0 == g (for SwiGLU; GeGLU clamps inner to 15 -> 0.5*g*2 == g)
            // Row 1: act(1.0)*u (exercises up-row pre-scale without overflow)
            assert!(got[1].is_finite(), "NVFP4 {tag} act(geglu={is_geglu}) up row overflowed: {}", got[1]);
            assert_close(&[got[1]], &[act1 * exact[0]], 1e-5, &format!("NVFP4 {tag} act(geglu={is_geglu}) up"));
            if !is_geglu {
                assert!(got[0].is_finite(), "NVFP4 {tag} act(swiglu) gate row overflowed: {}", got[0]);
                assert_close(&[got[0]], &[exact[0]], 1e-5, &format!("NVFP4 {tag} act(swiglu) gate"));
            }
        }
    }

    // 3. Q8_0 finite pre-scale overflow witness:
    //    K=64, q[0]=127, d=2^-10 (0x1400), x[0]=2^122 ->
    //    unscaled q*x = 127 * 2^122 = 6.752e38 overflows to Inf; pre-scaled (127 * 2^-10) * 2^122 = 6.594217e35.
    {
        let row = q80_onehot_row64(0, 127, 0x1400);
        let wg = GgufWeight::from_blocks(&row, GgufFormat::Q8_0, &[1, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&row, GgufFormat::Q8_0, &[1, k], Device::Cpu).unwrap();

        let mut xv = vec![0.0f32; k];
        xv[0] = 2.0f32.powi(122);
        let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap();

        let exact = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
        assert!(exact[0].is_finite() && exact[0] > 6.5e35, "Q8_0 witness Exact must be ~6.594e35, got {}", exact[0]);
        let got_qmv = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        assert_eq!(got_qmv[0].to_bits(), exact[0].to_bits(), "Q8_0 witness qmv got={} want={}", got_qmv[0], exact[0]);

        let res = 1.0e30f32;
        let rg = Array::from_slice(&[res], &[1, 1], Device::Gpu).unwrap();
        let got_add = xg.try_fast_gguf_matmul_add(&wg, &rg).unwrap().to_vec().unwrap();
        assert_eq!(got_add[0].to_bits(), (exact[0] + res).to_bits(), "Q8_0 witness qmv_add mismatch");

        // Fused act (`SwiGLU` & `GeGLU`): row 0 gate=witness / up=1.0 at k=32, row 1 gate=1.0 at k=32 / up=witness
        let unit_row = q80_onehot_row64(32, 1, 0x3c00); // block 1: q=1, d=1.0 -> w=1.0
        let mut raw_gu = Vec::with_capacity(4 * 68);
        raw_gu.extend_from_slice(&row);
        raw_gu.extend_from_slice(&unit_row);
        raw_gu.extend_from_slice(&unit_row);
        raw_gu.extend_from_slice(&row);
        let w_gu = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q8_0, &[4, k], Device::Gpu).unwrap();
        let mut xv_act = vec![0.0f32; k];
        xv_act[0] = 2.0f32.powi(122);
        xv_act[32] = 1.0f32;
        let xg_act = Array::from_slice(&xv_act, &[1, k], Device::Gpu).unwrap();
        for is_geglu in [false, true] {
            let got = xg_act.try_fast_gguf_act(&w_gu, is_geglu).unwrap().to_vec().unwrap();
            let act1 = if is_geglu {
                let inner = 0.797_884_6_f32 * (1.0f32 + 0.044715f32);
                0.5f32 * (1.0f32 + inner.tanh())
            } else {
                1.0f32 / (1.0f32 + (-1.0f32).exp())
            };
            assert!(got[1].is_finite(), "Q8_0 witness act(geglu={is_geglu}) up row overflowed: {}", got[1]);
            assert_close(&[got[1]], &[act1 * exact[0]], 1e-5, &format!("Q8_0 witness act(geglu={is_geglu}) up"));
            if !is_geglu {
                assert!(got[0].is_finite(), "Q8_0 witness act(swiglu) gate row overflowed: {}", got[0]);
                assert_close(&[got[0]], &[exact[0]], 1e-5, "Q8_0 witness act(swiglu) gate");
            }
        }
    }
}
