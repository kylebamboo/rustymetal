#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T1 `T1DeqTile<F, 64u|32u>` specializations (`Q5_K`, `Q8_0`, `Q4_0`, `MXFP4`, `NVFP4`, `Q1_0`) and
//! vectorized SWAR `T1GgufLowBit::deq_word_half4` (`Q2_0`, `PTQ1_0`) parity, 0-ULP weight
//! decode, odd `K % 64 == 32` tail-guard, subnormal/overflow scale, dense (`mm16`/`mm32`/`mm64`/
//! `mm16_act`/`mm16_sk`) and MoE (`moe_mm32`/`moe_mm64`) tests.

use reference::fp::{f16_to_f32, f32_to_f16};
use rustymetal::gguf::GgmlType;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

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

fn synthetic_blocks(fmt: GgufFormat, ty: GgmlType, rng: &mut reference::rng::Rng, n: usize, k: usize) -> Vec<u8> {
    let w_f32: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.7, 0.7)).collect();
    if let Ok(raw) = rustymetal::gguf_quantize::encode(ty, &w_f32, k, 1, None) {
        return raw;
    }
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        match fmt {
            GgufFormat::MXFP4 => {
                // E8M0 exponents around 122..129 (moderate scales 2^-6 .. 2^1)
                blk[0] = 122u8 + (rng.next_u32() % 8) as u8;
                for b in &mut blk[1..] {
                    *b = rng.next_u32() as u8;
                }
            }
            GgufFormat::NVFP4 => {
                // UE4M3 scales in 0x18..=0x3f (finite positive, never 0x7f)
                for s in &mut blk[0..4] {
                    *s = 0x18u8 + (rng.next_u32() % 40) as u8;
                }
                for b in &mut blk[4..] {
                    *b = rng.next_u32() as u8;
                }
            }
            GgufFormat::PTQ1_0 => {
                for b in &mut blk[..26] {
                    *b = rng.next_u32() as u8;
                }
                let d = 0x2c00u16 | (rng.next_u32() & 0x3ff) as u16; // ~0.0625..0.125
                blk[26..28].copy_from_slice(&d.to_le_bytes());
            }
            _ => {
                let d = 0x2c00u16 | (rng.next_u32() & 0x3ff) as u16;
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = rng.next_u32() as u8;
                }
            }
        }
    }
    out
}

/// Build a 176-byte raw `Q5_K` super-block (`d`, `dmin`, 12-byte packed 6-bit scales/mins,
/// 32-byte `qh` high-bit plane, 128-byte `qs` nibble plane).
fn make_q5k_block(
    d_bits: u16,
    dmin_bits: u16,
    sc: [u8; 8],
    mn: [u8; 8],
    qh: [u8; 32],
    qs: [u8; 128],
) -> [u8; 176] {
    let mut blk = [0u8; 176];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for j in 0..4 {
        let sc_lo = sc[j] & 63;
        let mn_lo = mn[j] & 63;
        let sc_hi = sc[j + 4] & 63;
        let mn_hi = mn[j + 4] & 63;
        blk[4 + j] = sc_lo | ((sc_hi >> 4) << 6);
        blk[8 + j] = mn_lo | ((mn_hi >> 4) << 6);
        blk[12 + j] = (sc_hi & 0x0f) | ((mn_hi & 0x0f) << 4);
    }
    blk[16..48].copy_from_slice(&qh);
    blk[48..176].copy_from_slice(&qs);
    blk
}

/// All 8 newly specialized/vectorized formats (`Q5_K`, `Q8_0`, `Q4_0`, `MXFP4`, `NVFP4`,
/// `Q1_0`, `Q2_0`, `PTQ1_0`) across BOTH `BK = 64u` (`mm16`, `mm64`, `mm16_act`, `mm16_sk`,
/// `moe_mm64`) and `BK = 32u` (`mm32`, `moe_mm32`) in `F32`/`F16`/`BF16`, plus `0-ULP` repeat
/// determinism and `T2` Exact `0-ULP` GPU == CPU preservation.
#[test]
fn t1_deq_tiles_bk64_and_bk32_dense_and_moe_all_specialized_formats() {
    let mut rng = reference::rng::Rng::new(0x51a1_de07);
    let formats = [
        (GgufFormat::Q5K, GgmlType::Q5_K),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
        (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
    ];

    let (n, k) = (71usize, 512usize); // odd N, 2x 256-elem super-blocks
    let xv: Vec<f32> = (0..520 * k).map(|_| rng.uniform(-0.6, 0.6)).collect();

    for (fmt, ty) in formats {
        let raw = synthetic_blocks(fmt, ty, &mut rng, n, k);
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();

        // T2 Exact 0-ULP GPU == CPU untouched
        let x_chk_g = Array::from_slice(&xv[..8 * k], &[8, k], Device::Gpu).unwrap();
        let x_chk_c = Array::from_slice(&xv[..8 * k], &[8, k], Device::Cpu).unwrap();
        assert_eq!(
            x_chk_g.try_gguf_matmul(&wg).unwrap().to_bits().unwrap(),
            x_chk_c.try_gguf_matmul(&wc).unwrap().to_bits().unwrap(),
            "T2 Exact GPU == CPU must remain 0-ULP for {fmt:?}"
        );

        // Dense BK=64 (`mm16` M=8, `mm64` M=65) and BK=32 (`mm32` M=17) across F32/F16/BF16
        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1.5e-2f32, 5e-3f32),
            (Dtype::F16, 1.5e-2, 5e-3),
            (Dtype::BF16, 3.5e-2, 2.5e-2),
        ] {
            let abs_tol = match (fmt, dt) {
                (GgufFormat::Q1_0, Dtype::BF16) => 3e-2,
                (GgufFormat::Q1_0, _) => 1e-2,
                _ => abs_tol,
            };
            for m in [8usize, 17, 65] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let y1 = x.try_fast_gguf_matmul(&wg).unwrap();
                let y2 = x.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(
                    y1.to_bits().unwrap(),
                    y2.to_bits().unwrap(),
                    "repeat determinism failed for {fmt:?} {dt:?} M={m}"
                );
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = x
                    .try_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                check_close(&got, &want, abs_tol, rel_tol, &format!("dense {fmt:?} {dt:?} M={m} N={n} K={k}"));
            }
        }

        // Dense `mm16_act` (BK=64, M=8, SwiGLU + GeGLU)
        let n_act = 37usize;
        let raw_act = synthetic_blocks(fmt, ty, &mut rng, 2 * n_act, k);
        let w_act = GgufWeight::from_blocks(&raw_act, fmt, &[2 * n_act, k], Device::Gpu).unwrap();
        let x_act = Array::from_slice(&xv[..8 * k], &[8, k], Device::Gpu).unwrap();
        let gu = x_act.try_gguf_matmul(&w_act).unwrap();
        let (g, u) = (
            gu.try_slice(-1, 0, n_act).unwrap(),
            gu.try_slice(-1, n_act, 2 * n_act).unwrap(),
        );
        for is_geglu in [false, true] {
            let want = if is_geglu {
                rustymetal::gemma4::geglu(&g, &u).unwrap()
            } else {
                Array::try_swiglu(&g, &u).unwrap()
            }
            .to_vec()
            .unwrap();
            let got = x_act.try_fast_gguf_act(&w_act, is_geglu).unwrap().to_vec().unwrap();
            check_close(&got, &want, 2e-2, 1e-2, &format!("mm16_act {fmt:?} geglu={is_geglu}"));
        }

        // Dense `mm16_sk` (BK=64 split-K on 256-elem SB boundaries: M=8, N=37, K=1024)
        let k_sk = 1024usize;
        let raw_sk = synthetic_blocks(fmt, ty, &mut rng, 37, k_sk);
        let w_sk = GgufWeight::from_blocks(&raw_sk, fmt, &[37, k_sk], Device::Gpu).unwrap();
        let x_sk_v: Vec<f32> = (0..8 * k_sk).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let x_sk = Array::from_slice(&x_sk_v, &[8, k_sk], Device::Gpu).unwrap();
        let got_sk = x_sk.try_fast_gguf_matmul(&w_sk).unwrap().to_vec().unwrap();
        let want_sk = x_sk.try_gguf_matmul(&w_sk).unwrap().to_vec().unwrap();
        check_close(&got_sk, &want_sk, 2e-2, 5e-3, &format!("mm16_sk {fmt:?} M=8 N=37 K={k_sk}"));

        // MoE `moe_mm32` (BK=32: E=2, rows=48 <= E*256) and `moe_mm64` (BK=64: E=2, rows=520 > E*256=512)
        let e = 2usize;
        let raw_moe = synthetic_blocks(fmt, ty, &mut rng, e * n, k);
        let w_moe = GgufWeight::from_blocks(&raw_moe, fmt, &[e, n, k], Device::Gpu).unwrap();
        let moe_bounds: &[(Dtype, f32, f32)] = if fmt == GgufFormat::Q1_0 {
            &[(Dtype::F32, 2e-2, 1e-2), (Dtype::BF16, 6e-2, 3e-2)]
        } else {
            &[(Dtype::F32, 1.5e-2, 5e-3)]
        };
        for (rows, label) in [(48usize, "moe_mm32"), (520, "moe_mm64")] {
            let xm = Array::from_slice(&xv[..rows * k], &[rows, 1, k], Device::Gpu).unwrap();
            let idx_v: Vec<u32> = (0..rows).map(|r| (r % e) as u32).collect();
            let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu).unwrap();
            for &(dt, abs_tol, rel_tol) in moe_bounds {
                let x = xm.astype(dt);
                let got_m = x.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
                let want_m = x.try_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
                check_close(&got_m, &want_m, abs_tol, rel_tol, &format!("{label} {fmt:?} {dt:?} rows={rows}"));
            }
        }
    }
}

/// Lock 1 tail guards for 32-element block formats (`Q8_0`, `Q4_0`, `MXFP4`) when `K % 64 == 32`:
/// exercises `K in {32, 96, 160, 224}`, odd `N in {1, 31, 65, 71}`, NaN-poisoned activation guard
/// bands, dense `mm16`/`mm32`/`mm64`, and MoE `moe_mm32`/`moe_mm64`.
#[test]
fn t1_deq_tiles_odd_k_mod64_eq_32_tail_guards_q80_q40_mxfp4() {
    let mut rng = reference::rng::Rng::new(0x6432_0dd3);
    for (fmt, ty) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
    ] {
        for k in [32usize, 96, 160, 224] {
            for n in [1usize, 31, 65, 71] {
                let raw = synthetic_blocks(fmt, ty, &mut rng, n, k);
                let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                for m in [8usize, 17, 65] {
                    let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.7, 0.7)).collect();
                    let c_off = usize::from((m + n) % 2 == 1);
                    let x = nan_poisoned_2d(&xv, m, k, 2, c_off, Dtype::F16);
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
                        &format!("odd-K {fmt:?} M={m} N={n} K={k} c_off={c_off}"),
                    );
                }
            }
            // MoE odd-K (`moe_mm32` BK=32 rows=48 <= E*256 & `moe_mm64` BK=64 rows=770 > E*256=768) with odd E*N = 3*35
            let (e, n_m) = (3usize, 35usize);
            let raw_m = synthetic_blocks(fmt, ty, &mut rng, e * n_m, k);
            let w_m = GgufWeight::from_blocks(&raw_m, fmt, &[e, n_m, k], Device::Gpu).unwrap();
            for (rows, label) in [(48usize, "moe_mm32"), (770, "moe_mm64")] {
                let xv: Vec<f32> = (0..rows * k).map(|_| rng.uniform(-0.7, 0.7)).collect();
                let xm = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu).unwrap();
                let idx_v: Vec<u32> = (0..rows).map(|r| (r % e) as u32).collect();
                let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu).unwrap();
                let got = xm.try_fast_gather_gguf_matmul(&idx, &w_m).unwrap().to_vec().unwrap();
                let want = xm.try_gather_gguf_matmul(&idx, &w_m).unwrap().to_vec().unwrap();
                check_close(&got, &want, 1.5e-2, 5e-3, &format!("odd-K {label} {fmt:?} rows={rows} K={k}"));
            }
        }
    }
}

/// Exact `0-ULP` (`to_bits()`) verification of `T1DeqTile<T1GgufQ8_0, 64u|32u>` native
/// `half4(char4) * ha` vs `half(float(c) * float(ha))` across all 256 `i8` codes (`-128..=127`)
/// paired with subnormal (`0x0001`, `0x0003`, `0x0155`, `0x03ff`), normal, negative, and large
/// `f16` scales, including odd `K = 96` (`K % 64 == 32`).
#[test]
fn t1_deq_tiles_q80_subnormal_and_exact_zero_ulp_vs_f32_narrow() {
    let scales: [u16; 8] = [
        0x0001, // smallest f16 subnormal (2^-24)
        0x0003, // subnormal
        0x0155, // mid subnormal
        0x03ff, // largest f16 subnormal
        0x0400, // smallest f16 normal (2^-14)
        0x3c00, // 1.0
        0xb800, // -0.5
        0x4300, // 3.5
    ];
    // K = 96 (3 blocks of 32: even blk 0, odd blk 1 cached in BK=32 `st.d1`, odd trailing blk 2)
    // N = 64 rows: covers all 8 scales x 8 groups of 32 `i8` codes = all 256 `i8` values per scale.
    let (n, k) = (64usize, 96usize);
    let mut raw = Vec::with_capacity(n * 3 * 34);
    for row in 0..n {
        let sc_idx = row % scales.len();
        let grp = (row / scales.len()) as i8; // 0..8
        for blk in 0..3usize {
            let d_bits = scales[(sc_idx + blk) % scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32usize {
                let q = (-128i32 + (grp as i32) * 32 + j as i32) as i8;
                raw.push(q as u8);
            }
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
    let w_exact = wg.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();

    // Identity-basis probes at M = 96 (`mm64`, BK=64) and sliced M = 24 (`mm32`, BK=32)
    // so output `[m, col]` equals the exact `half` value staged into `Bs[col][m]`!
    let mut eye = vec![0.0f32; k * k];
    for i in 0..k {
        eye[i * k + i] = 1.0;
    }
    let x_mm64 = Array::from_slice(&eye, &[k, k], Device::Gpu).unwrap();
    let y_mm64 = x_mm64.try_fast_gguf_matmul(&wg).unwrap().to_bits().unwrap();
    let want_mma_bits = |v: f32| -> u32 {
        let h = f16_to_f32(f32_to_f16(v));
        if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() }
    };
    for m_idx in 0..k {
        for col in 0..n {
            let want_bits = want_mma_bits(w_exact[col * k + m_idx]);
            let got_bits = y_mm64[m_idx * n + col];
            assert_eq!(
                got_bits, want_bits,
                "Q8_0 BK=64 0-ULP mismatch at row={col} k={m_idx}: got=0x{got_bits:08x} want=0x{want_bits:08x}"
            );
        }
    }
    // Exercise BK=32 (`mm32`, M=24 in 17..=31) over all 4 slices of K=96 (covering blk 0, blk 1, blk 2).
    for chunk in 0..4usize {
        let m0 = chunk * 24;
        let x_mm32 = Array::from_slice(&eye[m0 * k..(m0 + 24) * k], &[24, k], Device::Gpu).unwrap();
        let y_mm32 = x_mm32.try_fast_gguf_matmul(&wg).unwrap().to_bits().unwrap();
        for r in 0..24 {
            let m_idx = m0 + r;
            for col in 0..n {
                let want_bits = want_mma_bits(w_exact[col * k + m_idx]);
                let got_bits = y_mm32[r * n + col];
                assert_eq!(
                    got_bits, want_bits,
                    "Q8_0 BK=32 0-ULP mismatch at row={col} k={m_idx}: got=0x{got_bits:08x} want=0x{want_bits:08x}"
                );
            }
        }
    }
}

/// Exact `0-ULP` verification of `t1_decode_mxfp4_x4` (all 16 E2M1 nibbles), `MXFP4` `e < 2u`
/// two-factor split + subnormal `f16` range + NO extra `0.5f` scale error, and `NVFP4` (`f32` `MT`,
/// NO extra `0.5f`), across BOTH `BK = 64u` (`mm64`) and `BK = 32u` (`mm32`).
#[test]
fn t1_deq_tiles_mxfp4_nvfp4_exact_zero_ulp_all_16_nibbles_and_subnormal_e_lt_2() {
    // --- MXFP4 ---
    // K = 96 (3 blocks of 32 -> tests odd K % 64 == 32 & BK=32 `st.e1` + `mp[0]` tail).
    // Row `r` cycles exponents including e = 0, 1 (subnormal f32 two-factor split),
    // e = 2 (min normal f32), e = 104, 108, 113 (f16 subnormal range), e = 127 (exact E2M1),
    // and e = 128 (2 * E2M1).
    let exps: [u8; 8] = [0, 1, 2, 104, 108, 113, 127, 128];
    let (n, k) = (16usize, 96usize);
    let mut raw_mx = Vec::with_capacity(n * 3 * 17);
    for row in 0..n {
        for blk in 0..3usize {
            raw_mx.push(exps[(row + blk) % exps.len()]);
            // Pack all 16 nibbles `0..=15` in low half (elem 0..16) and reversed `15..=0` in high half (elem 16..32)
            for j in 0..16u8 {
                let lo = (j + row as u8) & 0xf;
                let hi = (15u8.wrapping_sub(j) + blk as u8) & 0xf;
                raw_mx.push(lo | (hi << 4));
            }
        }
    }
    let w_mx = GgufWeight::from_blocks(&raw_mx, GgufFormat::MXFP4, &[n, k], Device::Gpu).unwrap();
    let exact_mx = w_mx.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();

    let mut eye = vec![0.0f32; k * k];
    for i in 0..k {
        eye[i * k + i] = 1.0;
    }
    let x_mm64 = Array::from_slice(&eye, &[k, k], Device::Gpu).unwrap();
    let y_mx_64 = x_mm64.try_fast_gguf_matmul(&w_mx).unwrap().to_bits().unwrap();
    let mut saw_nonzero_e127 = false;
    let mut saw_zero = false;
    for m_idx in 0..k {
        for col in 0..n {
            let want = f16_to_f32(f32_to_f16(exact_mx[col * k + m_idx]));
            let got_bits = y_mx_64[m_idx * n + col];
            if want == 0.0 {
                assert_eq!(
                    got_bits,
                    0.0f32.to_bits(),
                    "MXFP4 BK=64 zero bits mismatch at ({col},{m_idx}): got=0x{got_bits:08x}"
                );
                saw_zero = true;
            } else {
                // Non-zero values must match 0-ULP (rules out any erroneous extra * 0.5f!)
                assert_eq!(
                    got_bits,
                    want.to_bits(),
                    "MXFP4 BK=64 0-ULP mismatch at ({col},{m_idx}): got=0x{got_bits:08x} want=0x{:08x}",
                    want.to_bits()
                );
                assert_ne!(f32::from_bits(got_bits), want * 0.5, "MXFP4 must not apply extra 0.5f");
                saw_nonzero_e127 = true;
            }
        }
    }
    assert!(saw_nonzero_e127 && saw_zero);

    for chunk in 0..4usize {
        let m0 = chunk * 24;
        let x_mm32 = Array::from_slice(&eye[m0 * k..(m0 + 24) * k], &[24, k], Device::Gpu).unwrap();
        let y_mx_32 = x_mm32.try_fast_gguf_matmul(&w_mx).unwrap().to_bits().unwrap();
        for r in 0..24 {
            let m_idx = m0 + r;
            for col in 0..n {
                let want = f16_to_f32(f32_to_f16(exact_mx[col * k + m_idx]));
                let got_bits = y_mx_32[r * n + col];
                let want_bits = if want == 0.0 { 0.0f32.to_bits() } else { want.to_bits() };
                assert_eq!(
                    got_bits, want_bits,
                    "MXFP4 BK=32 0-ULP mismatch at ({col},{m_idx}): got=0x{got_bits:08x} want=0x{want_bits:08x}"
                );
            }
        }
    }

    // --- NVFP4 ---
    // K = 64 (1 block of 64 = 4 sub-blocks of 16 weights, each with distinct UE4M3 scale)
    let (n_nv, k_nv) = (8usize, 64usize);
    let mut raw_nv = Vec::with_capacity(n_nv * 36);
    for row in 0..n_nv {
        // 4 distinct scales per 64-elem block (incl. subnormal UE4M3 0x01, 0x04, normal 0x38=1.0, 0x40=2.0)
        raw_nv.extend_from_slice(&[0x01u8, 0x04, 0x38, 0x40]);
        for s in 0..4u8 {
            for j in 0..8u8 {
                let lo = (j + s + row as u8) & 0xf;
                let hi = (j + 8 + s + row as u8) & 0xf;
                raw_nv.push(lo | (hi << 4));
            }
        }
    }
    let w_nv = GgufWeight::from_blocks(&raw_nv, GgufFormat::NVFP4, &[n_nv, k_nv], Device::Gpu).unwrap();
    let exact_nv = w_nv.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    let mut eye_nv = vec![0.0f32; k_nv * k_nv];
    for i in 0..k_nv {
        eye_nv[i * k_nv + i] = 1.0;
    }
    // M = 64 (`mm64`, BK=64) and M = 24 slices (`mm32`, BK=32) covering all 64 indices including `k0 = 32` (`32..56`, `40..64`)
    let x_nv_64 = Array::from_slice(&eye_nv, &[k_nv, k_nv], Device::Gpu).unwrap();
    let y_nv_64 = x_nv_64.try_fast_gguf_matmul(&w_nv).unwrap().to_bits().unwrap();
    for m_idx in 0..k_nv {
        for col in 0..n_nv {
            let want = f16_to_f32(f32_to_f16(exact_nv[col * k_nv + m_idx]));
            let got_bits = y_nv_64[m_idx * n_nv + col];
            if want == 0.0 {
                assert_eq!(
                    got_bits,
                    0.0f32.to_bits(),
                    "NVFP4 BK=64 zero bits mismatch ({col},{m_idx}): got=0x{got_bits:08x}"
                );
            } else {
                assert_eq!(got_bits, want.to_bits(), "NVFP4 BK=64 0-ULP ({col},{m_idx})");
                assert_ne!(f32::from_bits(got_bits), want * 0.5, "NVFP4 must not apply extra 0.5f");
            }
        }
    }
    for m0 in [0usize, 24, 32, 40] {
        let x_nv_32 = Array::from_slice(&eye_nv[m0 * k_nv..(m0 + 24) * k_nv], &[24, k_nv], Device::Gpu).unwrap();
        let y_nv_32 = x_nv_32.try_fast_gguf_matmul(&w_nv).unwrap().to_bits().unwrap();
        for r in 0..24 {
            let m_idx = m0 + r;
            for col in 0..n_nv {
                let want = f16_to_f32(f32_to_f16(exact_nv[col * k_nv + m_idx]));
                let want_bits = if want == 0.0 { 0.0f32.to_bits() } else { want.to_bits() };
                assert_eq!(
                    y_nv_32[r * n_nv + col],
                    want_bits,
                    "NVFP4 BK=32 0-ULP ({col},{m_idx}) m0={m0}"
                );
            }
        }
    }
}

/// Exact `0-ULP` weight-decode tests for `T1DeqTile<T1GgufQ5K, 64u|32u>` (all 32 5-bit codes
/// verifying `t1_unpack_nib4_bytes` `x & 0xffffu` mask + carry-free `t1_unpack_q5k_hi4_bytes` +
/// `44ul` stride across 2 super-blocks + extreme `d*sc > 65504` overflow & subnormal `d` guards)
/// and vectorized SWAR `T1GgufLowBit::deq_word_half4` (`Q2_0` all 2-bit codes + subnormal `d`).
#[test]
fn t1_deq_tiles_q5k_extreme_subnormal_overflow_and_lowbit_swar_exact() {
    // --- Q5_K exact 0-ULP across 2 super-blocks (K = 512, stride 44ul) + extreme/subnormal scales ---
    let (n_q5, k_q5) = (4usize, 512usize);
    let mut raw_q5 = Vec::with_capacity(n_q5 * 2 * 176);
    for row in 0..n_q5 {
        for sb in 0..2usize {
            let (d_bits, dmin_bits, sc, mn) = match row {
                // Row 0: normal scales, distinct per sub-block (j = 0..8)
                0 => (
                    0x2c00u16, // 0.0625
                    0x2800u16, // 0.03125
                    [1, 7, 15, 31, 42, 51, 58, 63],
                    [2, 5, 11, 19, 29, 37, 49, 61],
                ),
                // Row 1: extreme overflow guard (`d * sc = 2048 * 60 = 122880 > 65504`, `q = 1` stays finite
                // when FMA runs in f32 before single half4 narrow, whereas half(d1) overflows to Inf/NaN!)
                1 => (
                    0x6800u16, // 2048.0
                    0x6800u16, // 2048.0
                    [60, 48, 36, 40, 52, 44, 56, 60],
                    [60, 48, 36, 40, 52, 44, 56, 60],
                ),
                // Row 2: subnormal `d = 2^-18` (`0x0040`), `dmin = 2^-17` (`0x0080`)
                2 => (
                    0x0040u16,
                    0x0080u16,
                    [17, 23, 31, 45, 53, 59, 61, 63],
                    [3, 9, 13, 21, 27, 33, 41, 55],
                ),
                // Row 3: mixed sub-block 0..7 patterns with dense upper bits in every `qs` byte
                _ => (
                    0x3000u16, // 0.125
                    0x2c00u16, // 0.0625
                    [63, 1, 55, 3, 47, 7, 39, 15],
                    [0, 62, 4, 54, 8, 46, 12, 38],
                ),
            };
            let mut qh = [0u8; 32];
            let mut qs = [0u8; 128];
            if row == 1 {
                // `sc = 60, mn = 59, q = 1`: `d1 = 122880` overflows `f16`, but `f32` `fma(1, d1, -m1) = 2048.0`
                // stays exact and finite when narrowed once to `half4`.
                let mut mn_adj = mn;
                for m_slot in &mut mn_adj {
                    *m_slot -= 1;
                }
                qs.fill(0x11);
                raw_q5.extend_from_slice(&make_q5k_block(d_bits, dmin_bits, sc, mn_adj, qh, qs));
                continue;
            }
            for (i, slot) in qh.iter_mut().enumerate() {
                *slot = ((i * 37 + row * 19 + sb * 73 + 0xa5) & 0xff) as u8;
            }
            for (i, slot) in qs.iter_mut().enumerate() {
                // Cover all 16 lo and 16 hi nibble values with non-zero upper bits in every word
                let lo = ((i + row * 5 + sb * 3) & 0xf) as u8;
                let hi = ((15 - (i & 0xf) + row * 7 + sb * 11) & 0xf) as u8;
                *slot = lo | (hi << 4);
            }
            raw_q5.extend_from_slice(&make_q5k_block(d_bits, dmin_bits, sc, mn, qh, qs));
        }
    }
    let w_q5 = GgufWeight::from_blocks(&raw_q5, GgufFormat::Q5K, &[n_q5, k_q5], Device::Gpu).unwrap();
    let exact_q5 = w_q5.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();

    // Probe ALL 512 elements across all 8 sub-blocks `j = 0..8` of BOTH super-blocks (`sb = 0, 1`)
    // using M = 512 (`mm64`, BK=64) and M = 24 slices (`mm32`, BK=32) to verify cached-`SB` reuse
    // (`(k0 & 255u) != 0u`), `k_seg & 16u`, and `sc_hi`/`mn_hi` (`j = 4..7`) at 0-ULP.
    let mut eye_q5 = vec![0.0f32; k_q5 * k_q5];
    for ki in 0..k_q5 {
        eye_q5[ki * k_q5 + ki] = 1.0;
    }
    let y_q5_64 = Array::from_slice(&eye_q5, &[k_q5, k_q5], Device::Gpu)
        .unwrap()
        .try_fast_gguf_matmul(&w_q5)
        .unwrap()
        .to_bits()
        .unwrap();
    for ki in 0..k_q5 {
        for col in 0..n_q5 {
            let h = f16_to_f32(f32_to_f16(exact_q5[col * k_q5 + ki]));
            let want_bits = if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() };
            assert_eq!(
                y_q5_64[ki * n_q5 + col],
                want_bits,
                "Q5_K BK=64 0-ULP mismatch row={col} k={ki} (sb={} j={})",
                ki / 256,
                (ki % 256) / 32
            );
        }
    }
    // Cover every single element `0..512` via `M = 24` (`mm32`, BK=32) chunks.
    let mut m0 = 0usize;
    while m0 < k_q5 {
        let start = m0.min(k_q5 - 24);
        let y_q5_32 = Array::from_slice(&eye_q5[start * k_q5..(start + 24) * k_q5], &[24, k_q5], Device::Gpu)
            .unwrap()
            .try_fast_gguf_matmul(&w_q5)
            .unwrap()
            .to_bits()
            .unwrap();
        for r in 0..24 {
            let ki = start + r;
            for col in 0..n_q5 {
                let h = f16_to_f32(f32_to_f16(exact_q5[col * k_q5 + ki]));
                let want_bits = if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() };
                assert_eq!(
                    y_q5_32[r * n_q5 + col],
                    want_bits,
                    "Q5_K BK=32 0-ULP mismatch row={col} k={ki} (sb={} j={})",
                    ki / 256,
                    (ki % 256) / 32
                );
            }
        }
        m0 += 24;
    }

    // --- Vectorized SWAR `T1GgufLowBit::deq_word_half4` (`Q2_0`, all 4 codes in all 16 lanes + subnormal `d`) ---
    let (n_lb, k_lb) = (4usize, 64usize);
    let lb_scales: [u16; 4] = [0x0001, 0x03ff, 0x3c00, 0xbc00]; // subnormal min/max, +1.0, -1.0
    let mut raw_q2 = Vec::with_capacity(n_lb * 18);
    for (row, &d_bits) in lb_scales.iter().enumerate() {
        raw_q2.extend_from_slice(&d_bits.to_le_bytes());
        for j in 0..16usize {
            // Distinct 2-bit code patterns per byte (all 4 codes {0,1,2,3} across all 4 lane positions)
            raw_q2.push(((j * 0x1b + row * 0x55 + 0xe4) & 0xff) as u8);
        }
    }
    let w_q2 = GgufWeight::from_blocks(&raw_q2, GgufFormat::Q2_0, &[n_lb, k_lb], Device::Gpu).unwrap();
    let exact_q2 = w_q2.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    let mut eye_lb = vec![0.0f32; k_lb * k_lb];
    for i in 0..k_lb {
        eye_lb[i * k_lb + i] = 1.0;
    }
    let y_q2_64 = Array::from_slice(&eye_lb, &[k_lb, k_lb], Device::Gpu)
        .unwrap()
        .try_fast_gguf_matmul(&w_q2)
        .unwrap()
        .to_bits()
        .unwrap();
    for m_idx in 0..k_lb {
        for col in 0..n_lb {
            let h = f16_to_f32(f32_to_f16(exact_q2[col * k_lb + m_idx]));
            let want_bits = if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() };
            assert_eq!(y_q2_64[m_idx * n_lb + col], want_bits, "Q2_0 SWAR BK=64 0-ULP ({col},{m_idx})");
        }
    }
    for m0 in [0usize, 24, 32, 40] {
        let y_q2_32 = Array::from_slice(&eye_lb[m0 * k_lb..(m0 + 24) * k_lb], &[24, k_lb], Device::Gpu)
            .unwrap()
            .try_fast_gguf_matmul(&w_q2)
            .unwrap()
            .to_bits()
            .unwrap();
        for r in 0..24 {
            let m_idx = m0 + r;
            for col in 0..n_lb {
                let h = f16_to_f32(f32_to_f16(exact_q2[col * k_lb + m_idx]));
                let want_bits = if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() };
                assert_eq!(
                    y_q2_32[r * n_lb + col],
                    want_bits,
                    "Q2_0 SWAR BK=32 0-ULP ({col},{m_idx}) m0={m0}"
                );
            }
        }
    }
}

/// Compact odd-`K = 96` (`K % 64 == 32`) `0-ULP` identity probe for `T1DeqTile<T1GgufQ4_0, 64u|32u>`,
/// covering all 16 nibble codes, subnormal/normal `f16` scales, `BK=32` `st.d1` caching (`pair + 5ul`),
/// and the trailing 32-element block (`k_seg < K` guard on `BK=64`).
#[test]
fn t1_deq_tiles_q40_odd_k96_exact_zero_ulp() {
    let scales: [u16; 8] = [0x0001, 0x0200, 0x03ff, 0x0400, 0x3400, 0x3c00, 0xb800, 0x4300];
    let (n, k) = (16usize, 96usize);
    let mut raw = Vec::with_capacity(n * 3 * 18);
    for row in 0..n {
        for blk in 0..3usize {
            let d_bits = scales[(row + blk) % scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..16u8 {
                let lo = (j + row as u8 + blk as u8 * 3) & 0xf;
                let hi = (15u8.wrapping_sub(j) + row as u8 * 3 + blk as u8) & 0xf;
                raw.push(lo | (hi << 4));
            }
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
    let w_exact = wg.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();

    let mut eye = vec![0.0f32; k * k];
    for i in 0..k {
        eye[i * k + i] = 1.0;
    }
    let want_mma_bits = |v: f32| -> u32 {
        let h = f16_to_f32(f32_to_f16(v));
        if h == 0.0 { 0.0f32.to_bits() } else { h.to_bits() }
    };

    let y_64 = Array::from_slice(&eye, &[k, k], Device::Gpu)
        .unwrap()
        .try_fast_gguf_matmul(&wg)
        .unwrap()
        .to_bits()
        .unwrap();
    for m_idx in 0..k {
        for col in 0..n {
            assert_eq!(
                y_64[m_idx * n + col],
                want_mma_bits(w_exact[col * k + m_idx]),
                "Q4_0 odd-K=96 BK=64 0-ULP ({col},{m_idx})"
            );
        }
    }
    for chunk in 0..4usize {
        let m0 = chunk * 24;
        let y_32 = Array::from_slice(&eye[m0 * k..(m0 + 24) * k], &[24, k], Device::Gpu)
            .unwrap()
            .try_fast_gguf_matmul(&wg)
            .unwrap()
            .to_bits()
            .unwrap();
        for r in 0..24 {
            let m_idx = m0 + r;
            for col in 0..n {
                assert_eq!(
                    y_32[r * n + col],
                    want_mma_bits(w_exact[col * k + m_idx]),
                    "Q4_0 odd-K=96 BK=32 0-ULP ({col},{m_idx})"
                );
            }
        }
    }
}

#[test]
fn q1_0_t1_identity_matmul_both_tile_widths_match_exact_subnormals() {
    let (n, k) = (3, 384);
    let scales = [0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0xbc00, 0x3c00, 0x03ff, 0x8001];
    let mut raw = Vec::new();
    for (block, d) in scales.into_iter().enumerate() {
        raw.extend(d.to_le_bytes());
        for segment in 0..8 {
            raw.extend(0x96e1u16.rotate_left((block + segment * 3) as u32).to_le_bytes());
        }
    }
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q1_0, &[n, k], Device::Gpu).unwrap();
    let exact = w.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap();
    // M=8 selects the BK=64 mm16 path. M=24 in F16 selects the BK=32 mm32 path.
    for (m, dt) in [(8, Dtype::F32), (24, Dtype::F16)] {
        for start in (0..k).step_by(m) {
            let mut eye = vec![0.0; m * k];
            for row in 0..m {
                eye[row * k + start + row] = 1.0;
            }
            let x = Array::from_slice(&eye, &[m, k], Device::Gpu).unwrap().astype(dt);
            let got = x.try_fast_gguf_matmul(&w).unwrap().astype(Dtype::F32).to_bits().unwrap();
            for row in 0..m {
                for col in 0..n {
                    // Accumulating a zero weight with positive zero may yield positive zero.
                    // The raw staging probe separately pins the sign bits of both zeros.
                    let bits = exact[col * k + start + row];
                    let want = if bits & 0x7fff_ffff == 0 { 0 } else { bits };
                    assert_eq!(got[row * n + col], want, "{dt:?}, row {}, col {col}", start + row);
                }
            }
        }
    }
}
