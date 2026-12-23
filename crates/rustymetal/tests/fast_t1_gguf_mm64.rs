#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T1 `t1_gguf_mm64` (`BM=64, BN=64, BK=32, NSG=4`, `10,240 B` SRAM, 2-pass `Cs_sg[4][16][36]`),
//! fused `t1_gguf_mm64_act` (`BM=64, BN=32` gate+up, `BK=32, NSG=4`, `10,240 B` SRAM, 2-pass
//! `c_sg.{g,u}[4][8][36]`), `T1DeqTile<T1GgufQ4K, 32u|64u>` (exact-f32 `d*sc`/`dmin*m` FMA with
//! single `half4` narrowing), and vectorized `T1GgufQ4_0` parity, tail, special-value, and MLP fusion tests.

use rustymetal::gguf::GgmlType;
use rustymetal::nn::{Linear, Mlp, Projections};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl};

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn nan_poisoned_2d(vals: &[f32], m: usize, k: usize, r_off: usize, c_off: usize, dt: Dtype) -> Array {
    let mp = m + r_off + 3;
    let kp = k + c_off + 5;
    let mut buf = vec![f32::NAN; mp * kp];
    for r in 0..m {
        for c in 0..k {
            buf[(r + r_off) * kp + (c + c_off)] = vals[r * k + c];
        }
    }
    Array::from_slice(&buf, &[mp, kp], Device::Gpu)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_slice(0, r_off, r_off + m)
        .unwrap()
        .try_slice(1, c_off, c_off + k)
        .unwrap()
}

/// Build a single 144-byte `Q4_K` super-block with explicit f16 `d` / `dmin` bit patterns,
/// 6-bit sub-block `(sc[8], m[8])` arrays, and 128 quant nibble bytes `qs[128]`.
fn make_q4k_block(d_bits: u16, dmin_bits: u16, sc: [u8; 8], mn: [u8; 8], qs: [u8; 128]) -> [u8; 144] {
    let mut blk = [0u8; 144];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    // Encode 6-bit scales/mins into llama.cpp `get_scale_min_k4` 12-byte layout (`docs/fp-contract/quant.md`).
    for j in 0..4 {
        let sc_lo = sc[j] & 63;
        let mn_lo = mn[j] & 63;
        let sc_hi = sc[j + 4] & 63;
        let mn_hi = mn[j + 4] & 63;
        blk[4 + j] = sc_lo | ((sc_hi >> 4) << 6);
        blk[8 + j] = mn_lo | ((mn_hi >> 4) << 6);
        blk[12 + j] = (sc_hi & 0x0f) | ((mn_hi & 0x0f) << 4);
    }
    blk[16..144].copy_from_slice(&qs);
    blk
}

/// Prefill `M = 512` (`t1_gguf_mm64` `BK=32, NSG=4` + 2-pass `Cs_sg[4][16][36]`) parity and `0-ULP`
/// repeat determinism across `Q4_K`, `Q4_0`, `Q6_K`, `Q8_0` in `F32`, `F16`, `BF16` vs T2 Exact.
#[test]
fn t1_gguf_mm64_m512_parity_and_determinism_q4k_q40_q6k_q80() {
    let mut r = reference::rng::Rng::new(0x5120_6432);
    let m = 512usize;
    let max_k = 512usize;
    let max_n = 256usize;
    let xv: Vec<f32> = (0..m * max_k).map(|_| r.uniform(-0.6, 0.6)).collect();
    let wv: Vec<f32> = (0..max_n * max_k).map(|_| r.uniform(-0.6, 0.6)).collect();

    for (fmt, ty, shapes) in [
        (GgufFormat::Q4K, GgmlType::Q4_K, &[(256usize, 512usize), (71, 512), (129, 256)][..]),
        (GgufFormat::Q4_0, GgmlType::Q4_0, &[(256, 512), (71, 512), (71, 96)][..]),
        (GgufFormat::Q6K, GgmlType::Q6_K, &[(256, 512), (71, 512)][..]),
        (GgufFormat::Q8_0, GgmlType::Q8_0, &[(256, 512), (71, 512)][..]),
    ] {
        for &(n, k) in shapes {
            let raw = rustymetal::gguf_quantize::encode(ty, &wv[..n * k], k, 1, None).unwrap();
            let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 1.5e-2f32, 5e-3f32),
                (Dtype::F16, 1.5e-2, 5e-3),
                (Dtype::BF16, 3.5e-2, 2.5e-2),
            ] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let y1 = x.try_fast_gguf_matmul(&wg).unwrap();
                let y2 = x.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(
                    y1.to_bits().unwrap(),
                    y2.to_bits().unwrap(),
                    "mm64 M=512 det {fmt:?} {dt:?} N={n} K={k}"
                );
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = x
                    .try_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                check_close(
                    &got,
                    &want,
                    abs_tol,
                    rel_tol,
                    &format!("mm64 M=512 {fmt:?} {dt:?} N={n} K={k}"),
                );
            }
        }
    }
}

/// `t1_gguf_mm64` (`BK=32, NSG=4`, 2-pass `Cs_sg[4][16][36]`) edge shapes: non-multiple `M`/`N`,
/// misaligned `c_off`, non-contiguous `a_cs != 1`, `NaN`-poisoned guard bands, batched 3D `[2, 65, K]`,
/// and `T2` Exact `0-ULP` GPU==CPU preservation.
#[test]
fn t1_gguf_mm64_tails_batched_strided_and_nan_guards() {
    let mut r = reference::rng::Rng::new(0x6432_7a11);
    let xv: Vec<f32> = (0..2 * 65 * 512).map(|_| r.uniform(-0.7, 0.7)).collect();
    let wv: Vec<f32> = (0..65 * 512).map(|_| r.uniform(-0.7, 0.7)).collect();

    for (fmt, ty) in [
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
    ] {
        for k in [256usize, 512] {
            for n in [1usize, 31, 63, 64, 65] {
                let raw = rustymetal::gguf_quantize::encode(ty, &wv[..n * k], k, 1, None).unwrap();
                let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                for m in [32usize, 33, 63, 64, 65] {
                    // Alternate aligned (`a_vec4`) and misaligned (`c_off = 1`, scalar `As` path on SGs 4..7).
                    let c_off = usize::from((m + n) % 2 == 1);
                    let x = nan_poisoned_2d(&xv[..m * k], m, k, 1, c_off, Dtype::F16);
                    let got = x
                        .try_fast_gguf_matmul(&wg)
                        .unwrap()
                        .try_astype(Dtype::F32)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    let want = x
                        .try_gguf_matmul(&wg)
                        .unwrap()
                        .try_astype(Dtype::F32)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    check_close(
                        &got,
                        &want,
                        1.5e-2,
                        5e-3,
                        &format!("mm64 tail {fmt:?} F16 M={m} N={n} K={k} c_off={c_off}"),
                    );
                }
            }
        }

        // Non-contiguous `A` (`a_cs != 1` via transpose) + batched 3D `[2, 65, 512]` + T2 Exact GPU==CPU lock.
        let (n, k) = (65usize, 512usize);
        let raw = rustymetal::gguf_quantize::encode(ty, &wv[..n * k], k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();

        let a_col_major = Array::from_slice(&xv[..k * 65], &[k, 65], Device::Gpu)
            .unwrap()
            .try_transpose(&[1, 0])
            .unwrap();
        let got_nc = a_col_major.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let want_nc = a_col_major.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        check_close(&got_nc, &want_nc, 1.5e-2, 5e-3, &format!("mm64 non-contig A {fmt:?}"));

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1.5e-2f32, 5e-3f32),
            (Dtype::F16, 1.5e-2, 5e-3),
            (Dtype::BF16, 3.5e-2, 2.5e-2),
        ] {
            let xg = Array::from_slice(&xv[..2 * 65 * k], &[2, 65, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let xc = Array::from_slice(&xv[..2 * 65 * k], &[2, 65, k], Device::Cpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let exact_g = xg.try_gguf_matmul(&wg).unwrap();
            let exact_c = xc.try_gguf_matmul(&wc).unwrap();
            assert_eq!(
                exact_g.to_bits().unwrap(),
                exact_c.to_bits().unwrap(),
                "T2 Exact GPU==CPU 0-ULP must remain intact for {fmt:?} {dt:?}"
            );
            let fast = xg
                .try_fast_gguf_matmul(&wg)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact = exact_c.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("mm64 batched {fmt:?} {dt:?}"));
        }
    }
}

/// Adversarial `Q4_K` scale/min edge cases verifying exact-f32 `d*sc`/`dmin*m` FMA with single
/// `half4` narrowing (`t1_q4k_store_half4`) across BOTH `T1DeqTile<T1GgufQ4K, 64u>` (`mm64`,
/// `mm16`, `mm16_sk`, `mm16_act`, and `t1_moe_gguf_mm64`) and `T1DeqTile<T1GgufQ4K, 32u>` (`mm32`):
/// - FP16 overflow cancellation (`d1 = 80000 > 65504, m1 = 80000 > 65504, q = 1 -> w = 0`, would NaN if pre-narrowed to FP16)
/// - FP16 overflow with `q = 0` (`d1 = 80000, m1 = 0, q = 0 -> w = 0`, would `0 * inf = NaN` if pre-narrowed to FP16)
/// - Intermediate-product overflow boundary (`d1 = 5000 > 2048, m1 = 50000 > 32768, q = 10 -> w = 0`)
/// - FP16 subnormal `d1` clipping (`d = 2^-16, sc = 1, q = 15 -> w = 15 * 2^-16`, normal FP16, must NOT flush to 0)
/// - FP16 subnormal `m1` (`d = 2^-14, sc = 2, dmin = 2^-18, m = 1`)
/// - Zero / `-0.0` `d`/`dmin` and `sc = 0`/`m = 0` (exact 0.0, no signed-zero/NaN issues)
/// - Large finite boundary (`d1 = 2048, m1 = 32256, q = 15 -> w = -1536`, stays finite)
#[test]
fn t1_gguf_q4k_extreme_scale_min_overflow_and_subnormal_guard() {
    // 8 distinct adversarial block archetypes placed across rows (each with distinct lo/hi sub-blocks j=0..7).
    let mut qs_q1 = [0x11u8; 128]; // lo=1, hi=1
    let qs_q0 = [0x00u8; 128]; // lo=0, hi=0
    let qs_q10 = [0xaau8; 128]; // lo=10, hi=10
    let qs_q15 = [0xffu8; 128]; // lo=15, hi=15
    let mut qs_ramp = [0u8; 128];
    for (i, b) in qs_ramp.iter_mut().enumerate() {
        let lo = (i & 0x0f) as u8;
        let hi = ((i * 5 + 3) & 0x0f) as u8;
        *b = lo | (hi << 4);
    }
    // Mix q=1 on even chunks and q=1 on odd chunks (all 8 sub-blocks active).
    qs_q1[0] = 0x11;

    // f16 bit patterns:
    // 2000.0 = 0x67d0, 250.0 = 0x5bd0, 1000.0 = 0x63d0, 64.0 = 0x5400, 512.0 = 0x6000
    // 2^-14  = 0x0400, 2^-16 = 0x0100, 2^-18  = 0x0040, 2^-20 = 0x0010, -0.0 = 0x8000
    let blocks: [[u8; 144]; 8] = [
        // 0: d1 = 2000 * 40 = 80000 (>65504), m1 = 2000 * 40 = 80000 (>65504), q = 1 -> w = 0.0
        make_q4k_block(0x67d0, 0x67d0, [40; 8], [40; 8], qs_q1),
        // 1: d1 = 2000 * 40 = 80000 (>65504), m1 = 0, q = 0 -> w = 0.0 (no 0 * inf = NaN)
        make_q4k_block(0x67d0, 0x0000, [40; 8], [0; 8], qs_q0),
        // 2: d1 = 250 * 20 = 5000 (>2048), m1 = 1000 * 50 = 50000 (>32768), q = 10 -> w = 0.0
        make_q4k_block(0x5bd0, 0x63d0, [20; 8], [50; 8], qs_q10),
        // 3: subnormal d1 = 2^-16 * 1 (<2^-14), m1 = 0, q = 15 -> w = 15 * 2^-16 (normal FP16!)
        make_q4k_block(0x0100, 0x0000, [1; 8], [0; 8], qs_q15),
        // 4: subnormal d1 = 2^-20 * 3 (<2^-14), subnormal m1 = 2^-18 * 1 (<2^-14), ramp q
        make_q4k_block(0x0010, 0x0040, [3, 5, 7, 9, 11, 13, 15, 17], [1; 8], qs_ramp),
        // 5: normal d1 = 2^-14 * 2, subnormal m1 = 2^-18 * 1 (<2^-14), ramp q
        make_q4k_block(0x0400, 0x0040, [2; 8], [1; 8], qs_ramp),
        // 6: zero / -0.0 d & dmin + mixed zero sc/m (exact 0.0 weights)
        make_q4k_block(0x8000, 0x8000, [0, 12, 0, 34, 0, 56, 0, 63], [10, 0, 20, 0, 30, 0, 40, 0], qs_ramp),
        // 7: safe upper boundary d1 = 64 * 32 = 2048, m1 = 512 * 63 = 32256, q = 15 -> w = -1536
        make_q4k_block(0x5400, 0x6000, [32; 8], [63; 8], qs_q15),
    ];

    // Assemble N = 64 rows x K = 1024 (4 super-blocks/row) cycling through all 8 archetypes across
    // both rows and super-block positions (exercising mm64, mm32, mm16, mm16_sk, and mm16_act).
    let (n, k) = (64usize, 1024usize);
    let nsb = k / 256;
    let mut raw = Vec::with_capacity(n * nsb * 144);
    for row in 0..n {
        for sb in 0..nsb {
            // Keep rows 0..8 pure (one archetype per row across all SBs) so subnormal rows aren't swamped
            // by large-magnitude rows, and mix archetypes across rows 8..64.
            let idx = if row < 8 { row } else { (row + sb) % 8 };
            raw.extend_from_slice(&blocks[idx]);
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();

    // Small activation `x` keeps row 7 (`w = -1536`) well within finite f32/f16 sums while keeping
    // row 3 (`w = 15 * 2^-16`) clearly non-zero (`1024 * 15 * 2^-16 * 0.25 = 0.05859375`).
    let mut r = reference::rng::Rng::new(0x4b99_0001);
    let x_base: Vec<f32> = (0..64 * k)
        .map(|i| {
            if i / k == 0 {
                0.25f32
            } else {
                0.25 + r.uniform(-0.05, 0.05)
            }
        })
        .collect();

    // Exercise:
    // - M = 8  -> t1_gguf_mm16_sk (`K=1024`, `BK=64`)
    // - M = 17 -> t1_gguf_mm16_sk (`base_tgs = 2 * 2 = 4 < 128`, `BK=64`)
    // - M = 32 -> t1_gguf_mm16_sk (`BK=64`)
    // - M = 64 -> t1_gguf_mm64 (`BK=64`, `few_tiles = false` since `K < 4096`)
    for m in [8usize, 17, 32, 64] {
        let x = Array::from_slice(&x_base[..m * k], &[m, k], Device::Gpu).unwrap();
        let fast = x.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        // Check pure archetype rows 0..8 strictly:
        // Row 0, 1, 2, 6 must be exact 0.0 (never NaN or Inf!).
        // Row 3 (subnormal d1 = 2^-16, q = 15) must match exact (~0.05859375, never clipped to 0.0!).
        for row_m in 0..m {
            for col in [0usize, 1, 2, 6] {
                let g = fast[row_m * n + col];
                assert!(
                    g.is_finite() && g == 0.0,
                    "M={m} row={row_m} col={col}: expected exact 0.0 (no NaN/overflow), got {g}"
                );
            }
            let g3 = fast[row_m * n + 3];
            let w3 = exact[row_m * n + 3];
            assert!(
                w3 > 0.04 && (g3 - w3).abs() <= 1e-4 * w3.abs(),
                "M={m} row={row_m} col=3 (subnormal d1): got={g3} want={w3} (clipped?)"
            );
        }
        check_close(&fast, &exact, 1e-3, 2e-3, &format!("Q4K extreme guard M={m} K={k}"));
    }

    // Also test K = 256 (disables mm16_sk so M=8 hits `t1_gguf_mm16` BK=64, M=17 hits `t1_gguf_mm32` BK=32,
    // M=32 and M=64 hit `t1_gguf_mm64` BK=64, and M=8 `try_fast_gguf_act` hits `t1_gguf_mm16_act` BK=64!).
    let k256 = 256usize;
    let mut raw256 = Vec::with_capacity(n * 144);
    for row in 0..n {
        raw256.extend_from_slice(&blocks[row % 8]);
    }
    let wg256 = GgufWeight::from_blocks(&raw256, GgufFormat::Q4K, &[n, k256], Device::Gpu).unwrap();
    for m in [8usize, 17, 32, 64] {
        let x = Array::from_slice(&x_base[..m * k256], &[m, k256], Device::Gpu).unwrap();
        let fast = x.try_fast_gguf_matmul(&wg256).unwrap().to_vec().unwrap();
        let exact = x.try_gguf_matmul(&wg256).unwrap().to_vec().unwrap();
        for row_m in 0..m {
            for col in [0usize, 1, 2, 6] {
                let g = fast[row_m * n + col];
                assert!(
                    g.is_finite() && g == 0.0,
                    "K=256 M={m} row={row_m} col={col}: expected exact 0.0, got {g}"
                );
            }
            let g3 = fast[row_m * n + 3];
            let w3 = exact[row_m * n + 3];
            assert!(
                w3 > 0.01 && (g3 - w3).abs() <= 1e-4 * w3.abs(),
                "K=256 M={m} row={row_m} col=3 (subnormal d1): got={g3} want={w3}"
            );
        }
        check_close(&fast, &exact, 1e-3, 2e-3, &format!("Q4K extreme guard K=256 M={m}"));
    }

    // Fused `t1_gguf_mm16_act` (M=8, BK=64) and `t1_gguf_mm64_act` (M=64, BK=32): keep row 7 out of
    // exp/sigmoid saturation by scaling x by 1e-3.
    for m_act in [8usize, 64] {
        let x_act_v: Vec<f32> = (0..m_act * k256).map(|_| 1e-3f32).collect();
        let x_act = Array::from_slice(&x_act_v, &[m_act, k256], Device::Gpu).unwrap();
        let got_act = x_act.try_fast_gguf_act(&wg256, false).unwrap().to_vec().unwrap();
        let gu = x_act.try_gguf_matmul(&wg256).unwrap();
        let half_n = n / 2;
        let want_act = Array::try_swiglu(
            &gu.try_slice(-1, 0, half_n).unwrap(),
            &gu.try_slice(-1, half_n, n).unwrap(),
        )
        .unwrap()
        .to_vec()
        .unwrap();
        check_close(&got_act, &want_act, 1e-3, 2e-3, &format!("Q4K extreme guard act M={m_act} K=256"));
    }

    // MoE `t1_moe_gguf_mm64` (BK=64, `rows=520 > E*256=512`):
    let mut moe_raw = Vec::with_capacity(2 * n * 144);
    moe_raw.extend_from_slice(&raw256);
    moe_raw.extend_from_slice(&raw256);
    let w_moe = GgufWeight::from_blocks(&moe_raw, GgufFormat::Q4K, &[2, n, k256], Device::Gpu).unwrap();
    let ids = vec![0u32; 520];
    let idx = Array::from_indices(&ids, &[260, 2], Device::Gpu).unwrap();
    let x_moe_v = vec![0.125f32; 520 * k256];
    let x_moe = Array::from_slice(&x_moe_v, &[260, 2, k256], Device::Gpu).unwrap();
    let fast_moe = x_moe.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
    let exact_moe = x_moe.try_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
    check_close(&fast_moe, &exact_moe, 1e-3, 2e-3, "Q4K extreme guard MoE mm64 BK=64");
}

/// Vectorized `T1GgufQ4_0::deq_word_half4` nibble-order lock (distinct weights at every position
/// `e = 0..31` catching any even/odd lane swap) + FP16 subnormal scale `d = 2^-15, 2^-16` check
/// across `mm64` (`M=32, 64`), `mm32` (`M=17`), and `mm16` (`M=8`).
#[test]
fn t1_gguf_q4_0_vectorized_nibble_order_and_subnormal_scale() {
    let (n, k) = (64usize, 256usize);
    let blocks_per_row = k / 32;
    let mut raw = Vec::with_capacity(n * blocks_per_row * 18);
    for row in 0..n {
        for blk in 0..blocks_per_row {
            // Rows 0..4 use subnormal f16 scales (2^-15 = 0x0200, 2^-16 = 0x0100); rest use 0.25 (0x3400).
            let d_bits: u16 = match row {
                0 | 1 => 0x0200, // 2^-15 (subnormal FP16)
                2 | 3 => 0x0100, // 2^-16 (subnormal FP16)
                _ => 0x3400,     // 0.25
            };
            raw.extend_from_slice(&d_bits.to_le_bytes());
            // GGUF Q4_0 raw layout: byte j holds elem j in lo nibble and elem j+16 in hi nibble.
            // Assign distinct nibbles across all 32 positions so any even/odd or lo/hi swap fails loudly.
            for j in 0..16usize {
                let lo = ((j + row + blk * 3) & 0x0f) as u8;
                let hi = ((15 - j + row * 3 + blk) & 0x0f) as u8;
                raw.push(lo | (hi << 4));
            }
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();

    // Probe each individual element index `pos = 0..31` (isolated one-hot activation rows!) plus random rows.
    let m = 64usize;
    let mut xv = vec![0.0f32; m * k];
    for pos in 0..32 {
        // Row `pos` has 1.0 ONLY at column `pos` (isolates nibble `pos` of block 0 — catches any permutation!).
        xv[pos * k + pos] = 1.0;
    }
    let mut r = reference::rng::Rng::new(0x0040_1234);
    for row in 32..m {
        for c in 0..k {
            xv[row * k + c] = r.uniform(-1.0, 1.0);
        }
    }

    for &mm in &[8usize, 17, 32, 64] {
        let x = Array::from_slice(&xv[..mm * k], &[mm, k], Device::Gpu).unwrap();
        let fast = x.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        // On one-hot rows (0..min(mm, 32)), every output is a single exact weight: must match tightly!
        let probe_rows = mm.min(32);
        for pr in 0..probe_rows {
            for col in 0..n {
                let g = fast[pr * n + col];
                let w = exact[pr * n + col];
                assert!(
                    (g - w).abs() <= 1e-6 * w.abs().max(1e-7),
                    "Q4_0 nibble-probe M={mm} pos={pr} col={col}: got={g} want={w}"
                );
            }
        }
        check_close(&fast, &exact, 1e-2, 5e-3, &format!("Q4_0 vectorized M={mm} K={k}"));
    }
}

fn raw_blocks_any(fmt: GgufFormat, ty: GgmlType, w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    if let Ok(raw) = rustymetal::gguf_quantize::encode(ty, w_f32, k, 1, None) {
        return raw;
    }
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        if matches!(
            fmt,
            GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ2S | GgufFormat::IQ3XXS | GgufFormat::IQ3S
        ) {
            blk[0] = 0x00;
            blk[1] = 0x20; // 2^-7
        } else {
            blk[0] = 0x00;
            blk[1] = 0x30; // 0.125
        }
        if bsz >= 4 {
            blk[2] = 0x00;
            blk[3] = 0x2c; // 0.0625
        }
        for (j, byte) in blk.iter_mut().enumerate().skip(4) {
            *byte = ((bi * 37 + j * 13 + 7) & 0xff) as u8;
        }
        if matches!(fmt, GgufFormat::Q3K | GgufFormat::Q6K) {
            blk[bsz - 2] = 0x00;
            blk[bsz - 1] = 0x2c;
        }
    }
    out
}

fn exact_act(x: &Array, wg: &GgufWeight, n: usize, is_geglu: bool) -> Vec<f32> {
    let gu = x.try_gguf_matmul(wg).unwrap().try_astype(Dtype::F32).unwrap();
    let g = gu.try_slice(-1, 0, n).unwrap();
    let u = gu.try_slice(-1, n, 2 * n).unwrap();
    let y = if is_geglu {
        rustymetal::gemma4::geglu(&g, &u).unwrap()
    } else {
        Array::try_swiglu(&g, &u).unwrap()
    };
    y.to_vec().unwrap()
}

/// Fused `t1_gguf_mm64_act` (`BM=64, BN=32`, `BK=32, NSG=4`, `10,240 B` SRAM) across all 22 T1
/// GGUF formats, `F32`/`F16`/`BF16`, SwiGLU & GeGLU, aligned (`N=64` vec4) & unaligned (`N=37`
/// scalar) epilogues, all Lock 2 tail shapes `M in {4, 5, 16, 17, 31, 32, 63, 64, 65, 512}`,
/// `NaN`-poisoned guard bands, `0-ULP` repeat determinism, and error/autodiff refusals.
#[test]
fn t1_gguf_mm64_act_all_22_formats_tails_and_determinism() {
    let all_22 = [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q4_1, GgmlType::Q4_1),
        (GgufFormat::Q5_0, GgmlType::Q5_0),
        (GgufFormat::Q5_1, GgmlType::Q5_1),
        (GgufFormat::Q2K, GgmlType::Q2_K),
        (GgufFormat::Q3K, GgmlType::Q3_K),
        (GgufFormat::Q5K, GgmlType::Q5_K),
        (GgufFormat::IQ4NL, GgmlType::IQ4_NL),
        (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
        (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
        (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
        (GgufFormat::IQ2S, GgmlType::IQ2_S),
        (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
        (GgufFormat::IQ3S, GgmlType::IQ3_S),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
        (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
    ];

    let mut r = reference::rng::Rng::new(0x64ac_7022);
    let k = 256usize;
    let w_base: Vec<f32> = (0..128 * k).map(|_| r.uniform(-0.35, 0.35)).collect();
    let x_base: Vec<f32> = (0..512 * k).map(|_| r.uniform(-0.35, 0.35)).collect();

    // 1. All 22 formats on `t1_gguf_mm64_act` across aligned vec4 (`N=64, M=32`) and unaligned
    //    scalar (`N=37, M=65`) epilogues, both SwiGLU and GeGLU, all 3 dtypes.
    for (fmt, ty) in all_22 {
        for &(m, n) in &[(32usize, 64usize), (65, 37)] {
            let raw = raw_blocks_any(fmt, ty, &w_base[..2 * n * k], 2 * n, k);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k], Device::Gpu).unwrap();
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 2e-2f32, 1.5e-2f32),
                (Dtype::F16, 2.5e-2, 1.5e-2),
                (Dtype::BF16, 6e-2, 4e-2),
            ] {
                let x = Array::from_slice(&x_base[..m * k], &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                for is_geglu in [false, true] {
                    let y1 = x.try_fast_gguf_act(&wg, is_geglu).unwrap();
                    let y2 = x.try_fast_gguf_act(&wg, is_geglu).unwrap();
                    assert_eq!(
                        y1.to_bits().unwrap(),
                        y2.to_bits().unwrap(),
                        "mm64_act det {fmt:?} {dt:?} M={m} N={n} geglu={is_geglu}"
                    );
                    let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    let want = exact_act(&x, &wg, n, is_geglu);
                    check_close(
                        &got,
                        &want,
                        abs_tol,
                        rel_tol,
                        &format!("mm64_act {fmt:?} {dt:?} M={m} N={n} geglu={is_geglu}"),
                    );
                }
            }
        }
    }

    // 2. Full Lock 2 row-count sweep (`M = 4, 5, 16, 17, 31, 32, 63, 64, 65, 512`) across key
    //    formats (including odd `K=96` on Q4_0/Q8_0/MXFP4) and NaN-poisoned misaligned `A` views.
    for (fmt, ty, k_case) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0, 96usize),
        (GgufFormat::Q4K, GgmlType::Q4_K, 256),
        (GgufFormat::Q6K, GgmlType::Q6_K, 256),
        (GgufFormat::Q4_0, GgmlType::Q4_0, 96),
        (GgufFormat::Q5K, GgmlType::Q5_K, 256),
        (GgufFormat::MXFP4, GgmlType::MXFP4, 96),
        (GgufFormat::NVFP4, GgmlType::NVFP4, 256),
    ] {
        for n in [64usize, 37] {
            let raw = raw_blocks_any(fmt, ty, &w_base[..2 * n * k_case], 2 * n, k_case);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k_case], Device::Gpu).unwrap();
            for &m in &[4usize, 5, 16, 17, 31, 32, 63, 64, 65, 512] {
                let x = Array::from_slice(&x_base[..m * k_case], &[m, k_case], Device::Gpu)
                    .unwrap()
                    .try_astype(Dtype::F16)
                    .unwrap();
                for is_geglu in [false, true] {
                    let got = x
                        .try_fast_gguf_act(&wg, is_geglu)
                        .unwrap()
                        .try_astype(Dtype::F32)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    let want = exact_act(&x, &wg, n, is_geglu);
                    check_close(
                        &got,
                        &want,
                        2.5e-2,
                        1.5e-2,
                        &format!("sweep {fmt:?} F16 M={m} N={n} K={k_case} geglu={is_geglu}"),
                    );
                }
            }
            // Contiguous misaligned-offset `A` (`a_off == 1`, scalar `As` path in `mm64_act`) and
            // NaN-poisoned guard band (`M = 65`).
            let mut flat = vec![f32::NAN; 1 + 65 * k_case + 3];
            flat[1..1 + 65 * k_case].copy_from_slice(&x_base[..65 * k_case]);
            let x_mis = Array::from_slice(&flat, &[flat.len()], Device::Gpu)
                .unwrap()
                .try_astype(Dtype::F16)
                .unwrap()
                .try_slice(0, 1, 1 + 65 * k_case)
                .unwrap()
                .try_reshape(&[65, k_case])
                .unwrap();
            assert_eq!(x_mis.offset(), 1, "must exercise scalar As path with a_off % 4 != 0");
            let got_mis = x_mis
                .try_fast_gguf_act(&wg, false)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let want_mis = exact_act(&x_mis, &wg, n, false);
            check_close(&got_mis, &want_mis, 2.5e-2, 1.5e-2, &format!("misaligned a_off=1 {fmt:?} N={n}"));
            let x_p = nan_poisoned_2d(&x_base[..65 * k_case], 65, k_case, 1, 1, Dtype::F16);
            let got = x_p
                .try_fast_gguf_act(&wg, false)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let want = exact_act(&x_p, &wg, n, false);
            check_close(&got, &want, 2.5e-2, 1.5e-2, &format!("poison {fmt:?} N={n}"));
        }
    }

    // 3. Verbatim error paths & autodiff refusal on lifted `try_fast_gguf_act`.
    const WANT_ERR: &str = "fast_gguf_act shape/device/format unsupported";
    let raw_q8 = raw_blocks_any(GgufFormat::Q8_0, GgmlType::Q8_0, &w_base[..64 * 64], 64, 64);
    let wg_q8 = GgufWeight::from_blocks(&raw_q8, GgufFormat::Q8_0, &[64, 64], Device::Gpu).unwrap();
    let wc_q8 = GgufWeight::from_blocks(&raw_q8, GgufFormat::Q8_0, &[64, 64], Device::Cpu).unwrap();
    let raw_odd = raw_blocks_any(GgufFormat::Q8_0, GgmlType::Q8_0, &w_base[..33 * 64], 33, 64);
    let wg_odd = GgufWeight::from_blocks(&raw_odd, GgufFormat::Q8_0, &[33, 64], Device::Gpu).unwrap();
    let raw_tq = vec![0u8; 16 * GgufFormat::TQ2_0.block_bytes()];
    let wg_tq = GgufWeight::from_blocks(&raw_tq, GgufFormat::TQ2_0, &[16, 256], Device::Gpu).unwrap();

    let x_cpu = Array::from_slice(&vec![0.1f32; 64 * 64], &[64, 64], Device::Cpu).unwrap();
    let x_gpu = Array::from_slice(&vec![0.1f32; 64 * 64], &[64, 64], Device::Gpu).unwrap();
    let x_zero = Array::from_slice(&[], &[0, 64], Device::Gpu).unwrap();
    let x_256 = Array::from_slice(&vec![0.1f32; 64 * 256], &[64, 256], Device::Gpu).unwrap();
    for err in [
        x_cpu.try_fast_gguf_act(&wc_q8, false).unwrap_err(),
        x_gpu.try_fast_gguf_act(&wc_q8, false).unwrap_err(),
        x_gpu.try_fast_gguf_act(&wg_odd, false).unwrap_err(),
        x_zero.try_fast_gguf_act(&wg_q8, false).unwrap_err(),
        x_256.try_fast_gguf_act(&wg_tq, false).unwrap_err(),
    ] {
        match err {
            rustymetal::Error::InvalidArgument(msg) => assert_eq!(msg, WANT_ERR),
            other => panic!("expected InvalidArgument({WANT_ERR:?}), got {other:?}"),
        }
    }
    let err_ad = rustymetal::grad::value_and_grad(
        |xs| xs[0].try_fast_gguf_act(&wg_q8, false)?.try_sum_axes(&[0, 1], false),
        std::slice::from_ref(&x_gpu),
    )
    .unwrap_err();
    assert!(
        matches!(&err_ad, rustymetal::Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
        "unexpected autodiff error: {err_ad:?}"
    );
}

/// Special-value boundary checks (`-0.0`, `1e-40` subnormal, `NaN`, `+Inf`, `-Inf`) on both
/// `t1_gguf_mm64` and `t1_gguf_mm64_act` (vec4 `N=64` and scalar `N=37`, SwiGLU & GeGLU), plus
/// real `nn::Mlp` prefill fusion verification and T2 `0-ULP` preservation.
#[test]
fn t1_gguf_mm64_and_mm64_act_special_values_and_mlp_fusion() {
    let k = 64usize;
    let m = 64usize;
    for n in [64usize, 37] {
        // Positive constant weight (+1.0 everywhere) so sign of gate/up sums matches `x`.
        let w_pos = vec![1.0f32; 2 * n * k];
        let raw_gu = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w_pos, k, 1, None).unwrap();
        let wg_gu = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q8_0, &[2 * n, k], Device::Gpu).unwrap();
        let raw_m = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w_pos[..n * k], k, 1, None).unwrap();
        let wg_m = GgufWeight::from_blocks(&raw_m, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();

        // Rows 0..6 carry distinct special inputs across all K columns:
        //   row 0: -0.0, row 1: 1e-40 (f32 subnormal -> 0.0h), row 2: NaN, row 3: +Inf,
        //   row 4: -Inf, row 5: -2.0 (finite g = -128 < -80 -> SwiGLU clamps to 0.0 without exp overflow).
        // Remaining rows: finite 0.125.
        let mut xv = vec![0.125f32; m * k];
        xv[0..k].fill(-0.0f32);
        xv[k..2 * k].fill(1e-40f32);
        xv[2 * k..3 * k].fill(f32::NAN);
        xv[3 * k..4 * k].fill(f32::INFINITY);
        xv[4 * k..5 * k].fill(f32::NEG_INFINITY);
        xv[5 * k..6 * k].fill(-2.0f32);
        let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();

        let ym = x.try_fast_gguf_matmul(&wg_m).unwrap().to_vec().unwrap();
        for c in 0..n {
            assert_eq!(ym[c], 0.0, "mm64 N={n} -0.0 row col {c}");
            assert_eq!(ym[n + c], 0.0, "mm64 N={n} subnormal row col {c}");
            assert!(ym[2 * n + c].is_nan(), "mm64 N={n} NaN row col {c}");
            assert!(!ym[3 * n + c].is_finite(), "mm64 N={n} +Inf row col {c}");
            assert!(!ym[4 * n + c].is_finite(), "mm64 N={n} -Inf row col {c}");
            assert!(ym[6 * n + c].is_finite() && ym[6 * n + c] > 0.0, "mm64 N={n} finite row col {c}");
        }

        for is_geglu in [false, true] {
            let ya = x.try_fast_gguf_act(&wg_gu, is_geglu).unwrap().to_vec().unwrap();
            for c in 0..n {
                assert_eq!(ya[c], 0.0, "mm64_act N={n} geglu={is_geglu} -0.0 col {c}");
                assert_eq!(ya[n + c], 0.0, "mm64_act N={n} geglu={is_geglu} subnormal col {c}");
                assert!(
                    ya[2 * n + c].is_nan(),
                    "mm64_act N={n} geglu={is_geglu} NaN must propagate (never silenced by g < -80), got {}",
                    ya[2 * n + c]
                );
                assert!(!ya[3 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} +Inf col {c}");
                assert!(!ya[4 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} -Inf col {c}");
                if !is_geglu {
                    assert_eq!(ya[5 * n + c], 0.0, "mm64_act N={n} SwiGLU g=-128 < -80 must yield 0.0 col {c}");
                } else {
                    assert!(ya[5 * n + c].is_finite(), "mm64_act N={n} GeGLU g=-128 must stay finite col {c}");
                }
                assert!(ya[6 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} finite row col {c}");
            }
        }
    }

    // Real `nn::Mlp` prefill fusion (`M = 1, 16, 32, 64`) + T2 Exact `0-ULP` GPU==CPU.
    let mut r = reference::rng::Rng::new(0x0000_64f1);
    let (d_model, d_ff) = (256usize, 256usize);
    let w_gu_f: Vec<f32> = (0..2 * d_ff * d_model).map(|_| r.uniform(-0.2, 0.2)).collect();
    let w_dn_f: Vec<f32> = (0..d_model * d_ff).map(|_| r.uniform(-0.2, 0.2)).collect();
    let raw_gu = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_gu_f, d_model, 1, None).unwrap();
    let raw_dn = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_dn_f, d_ff, 1, None).unwrap();
    let w_gu_g = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4K, &[2 * d_ff, d_model], Device::Gpu).unwrap();
    let w_dn_g = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4K, &[d_model, d_ff], Device::Gpu).unwrap();
    let w_gu_c = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4K, &[2 * d_ff, d_model], Device::Cpu).unwrap();
    let w_dn_c = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4K, &[d_model, d_ff], Device::Cpu).unwrap();

    let mlp_g = Mlp {
        gate_up: Projections::Fused {
            layer: Linear::Gguf { w: w_gu_g, bias: None },
            sizes: vec![d_ff, d_ff],
        },
        down: Linear::Gguf { w: w_dn_g, bias: None },
    };
    let mlp_c = Mlp {
        gate_up: Projections::Fused {
            layer: Linear::Gguf { w: w_gu_c, bias: None },
            sizes: vec![d_ff, d_ff],
        },
        down: Linear::Gguf { w: w_dn_c, bias: None },
    };

    for m_rows in [1usize, 16, 32, 64] {
        let xv: Vec<f32> = (0..m_rows * d_model).map(|_| r.uniform(-0.25, 0.25)).collect();
        let xg = Array::from_slice(&xv, &[1, m_rows, d_model], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, m_rows, d_model], Device::Cpu).unwrap();

        let y_fast = mlp_g.forward_with(&xg, MatmulImpl::Fast).unwrap();
        let fast_v = y_fast.to_vec().unwrap();
        let y_exact_g = mlp_g.forward(&xg).unwrap();
        let y_exact_c = mlp_c.forward(&xc).unwrap();
        assert_eq!(
            y_exact_g.to_bits().unwrap(),
            y_exact_c.to_bits().unwrap(),
            "M={m_rows}: Exact MLP must remain 0-ULP GPU==CPU"
        );
        check_close(
            &fast_v,
            &y_exact_c.to_vec().unwrap(),
            2e-2,
            1.5e-2,
            &format!("Mlp Fast vs Exact M={m_rows}"),
        );
    }
}
