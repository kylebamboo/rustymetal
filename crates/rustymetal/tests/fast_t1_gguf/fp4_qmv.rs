//! Dense T1 FP4 (`MXFP4` & `NVFP4`) branchless `half2` QMV verification:
//! - Dense `MXFP4` QMV (`m1`, `m1_add`, `m4`, `m7`, `act` SwiGLU/GeGLU) across `K in {2880, 4096}`,
//!   `{F32, F16, BF16}`, odd `N`, unaligned activation slice, `0-ULP` repeat determinism, and
//!   `m1_add == unfused Fast 0-ULP`.
//! - Cross-gen underflow & edge-scale canary: all 16 `E2M1` nibbles (including `±0.5` at
//!   `|x| = 5e-4`) × `E8M0` `e in {0, 1, 2, 127, 240, 241, 254, 255}` at `K = 2880` vs T2 Exact.
//! - Dense `NVFP4` generic QMV (`m4`, `m7`, unaligned `m1`) parity + FTZ/NaN guard + T2 Exact
//!   `0-ULP` GPU == CPU preservation.

use reference::gguf::{KVALUES_MXFP4, mxfp4_value};
use reference::rng::Rng;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{label}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn make_mxfp4_raw(n: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(32));
    let mut rng = Rng::new(seed);
    let n_blks = n * (k / 32);
    let mut raw = Vec::with_capacity(n_blks * 17);
    for _ in 0..n_blks {
        // Mid-range E8M0 exponents (2^-10 .. 2^-3) keep dot products well-conditioned across K=4096.
        raw.push(118 + (rng.next_u32() % 8) as u8);
        for _ in 0..16 {
            raw.push((rng.next_u32() & 0xff) as u8);
        }
    }
    raw
}

fn mxfp4_onehot_row(k: usize, elem: usize, nib: u8, e: u8) -> Vec<u8> {
    assert!(k.is_multiple_of(32) && elem < k && nib < 16);
    let n_blks = k / 32;
    let mut row = vec![0u8; n_blks * 17];
    let blk = elem / 32;
    let j = elem % 32;
    let base = blk * 17;
    row[base] = e;
    if j < 16 {
        row[base + 1 + j] = nib;
    } else {
        row[base + 1 + (j - 16)] = nib << 4;
    }
    row
}

fn make_nvfp4_raw(n: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(64));
    let mut rng = Rng::new(seed);
    let ue_pool: [u8; 8] = [0x00, 0x01, 0x07, 0x20, 0x38, 0x40, 0x48, 0x50];
    let n_blks = n * (k / 64);
    let mut raw = Vec::with_capacity(n_blks * 36);
    for b in 0..n_blks {
        for s in 0..4usize {
            raw.push(ue_pool[(rng.next_u32() as usize + b + s) % ue_pool.len()]);
        }
        for _ in 0..32 {
            raw.push((rng.next_u32() & 0xff) as u8);
        }
    }
    raw
}

fn nvfp4_onehot_block(elem: usize, nib: u8, d_byte: u8) -> [u8; 36] {
    assert!(elem < 64 && nib < 16);
    let mut blk = [0u8; 36];
    let sb = elem / 16;
    let j = elem % 16;
    blk[sb] = d_byte;
    let byte_off = 4 + sb * 8 + (j % 8);
    blk[byte_off] = if j < 8 { nib } else { nib << 4 };
    blk
}

#[test]
fn t1_dense_mxfp4_qmv_m1_add_m4_m7_act_k2880_and_k4096_match_t2_exact() {
    let mut rng = Rng::new(0x4d58_2880);
    let n = 25usize; // odd N exercises `has1 == false` tail lane

    for k in [2880usize, 4096usize] {
        let raw = make_mxfp4_raw(n, k, 0x100 + k as u64);
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[n, k], Device::Cpu).unwrap();

        // T2 Exact preservation check (0-ULP GPU == CPU at K=2880/4096).
        let xv_t2: Vec<f32> = (0..k).map(|_| rng.uniform(-0.7, 0.7)).collect();
        let xg_t2 = Array::from_slice(&xv_t2, &[1, k], Device::Gpu).unwrap();
        let xc_t2 = Array::from_slice(&xv_t2, &[1, k], Device::Cpu).unwrap();
        assert_eq!(
            xg_t2.try_gguf_matmul(&wg).unwrap().to_bits().unwrap(),
            xc_t2.try_gguf_matmul(&wc).unwrap().to_bits().unwrap(),
            "MXFP4 T2 Exact GPU != CPU at K={k}"
        );

        for (dt, qmv_tol, act_tol) in [
            (Dtype::F32, 5e-4f32, 5e-4f32),
            (Dtype::F16, 3e-3, 6e-3),
            (Dtype::BF16, 2e-2, 3e-2),
        ] {
            // m1, m4 (M=3), m7 (M=6)
            for m in [1usize, 3, 6] {
                let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
                let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap().try_astype(dt).unwrap();

                let y1 = xg.try_fast_gguf_matmul(&wg).unwrap();
                let y2 = xg.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(
                    y1.to_bits().unwrap(),
                    y2.to_bits().unwrap(),
                    "MXFP4 K={k} M={m} {dt:?} repeat 0-ULP"
                );
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = xc.try_gguf_matmul(&wc).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                check_close(&got, &want, qmv_tol, qmv_tol, &format!("MXFP4 qmv K={k} M={m} {dt:?}"));

                if m == 1 {
                    let rv: Vec<f32> = (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect();
                    let rg = Array::from_slice(&rv, &[1, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                    let fused = xg.try_fast_gguf_matmul_add(&wg, &rg).unwrap();
                    let unfused = &y1 + &rg;
                    assert_eq!(
                        fused.to_bits().unwrap(),
                        unfused.to_bits().unwrap(),
                        "MXFP4 K={k} {dt:?} m1_add != unfused Fast 0-ULP"
                    );
                }
            }

            // Unaligned activation slice (`a_off = 1`, exercises `!aligned4` branch of `t1_qmv_load_x16`)
            if dt == Dtype::F32 {
                let xv_pad: Vec<f32> = (0..k + 4).map(|_| rng.uniform(-0.6, 0.6)).collect();
                let x_pad_g = Array::from_slice(&xv_pad, &[1, k + 4], Device::Gpu).unwrap();
                let x_pad_c = Array::from_slice(&xv_pad, &[1, k + 4], Device::Cpu).unwrap();
                let xg_u = x_pad_g.try_slice(1, 1, k + 1).unwrap();
                let xc_u = x_pad_c.try_slice(1, 1, k + 1).unwrap();
                let got = xg_u.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
                let want = xc_u.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();
                check_close(&got, &want, qmv_tol, qmv_tol, &format!("MXFP4 unaligned K={k}"));
            }

            // Fused dense `t1_gguf_qmv_act` (SwiGLU & GeGLU, M=1)
            let raw_gu = make_mxfp4_raw(2 * n, k, 0x200 + k as u64);
            let w_gu_g = GgufWeight::from_blocks(&raw_gu, GgufFormat::MXFP4, &[2 * n, k], Device::Gpu).unwrap();
            let w_gu_c = GgufWeight::from_blocks(&raw_gu, GgufFormat::MXFP4, &[2 * n, k], Device::Cpu).unwrap();
            let xv: Vec<f32> = (0..k).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
            let exact_gu = xc.try_gguf_matmul(&w_gu_c).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();

            for is_geglu in [false, true] {
                let y1 = xg.try_fast_gguf_act(&w_gu_g, is_geglu).unwrap();
                let y2 = xg.try_fast_gguf_act(&w_gu_g, is_geglu).unwrap();
                assert_eq!(
                    y1.to_bits().unwrap(),
                    y2.to_bits().unwrap(),
                    "MXFP4 act K={k} geglu={is_geglu} {dt:?} repeat 0-ULP"
                );
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let mut want = Vec::with_capacity(n);
                for col in 0..n {
                    let g = exact_gu[col];
                    let u = exact_gu[n + col];
                    let a = if is_geglu {
                        let inner = 0.797_884_6_f32 * (g + 0.044715f32 * g * g * g);
                        0.5 * g * (1.0 + inner.clamp(-15.0, 15.0).tanh())
                    } else {
                        g / (1.0 + (-g).exp())
                    };
                    want.push(a * u);
                }
                check_close(
                    &got,
                    &want,
                    act_tol,
                    act_tol,
                    &format!("MXFP4 act K={k} geglu={is_geglu} {dt:?}"),
                );
            }
        }
    }
}

#[test]
fn t1_dense_mxfp4_canary_all_16_nibbles_e8m0_edges_and_small_x_k2880() {
    // Cross-gen (Apple7..Apple10) canary at GPT-OSS K=2880 (90 blocks, non-power-of-2):
    // All 16 E2M1 nibbles (especially +-0.5 = 0x1/0x9) x E8M0 edge exponents at |x| = 5e-4
    // (catches half2*half2 subnormal underflow) and |x| = 1.0 (locks e={0,1,240,241,254,255} parity).
    let k = 2880usize;
    let exps: [u8; 8] = [0, 1, 2, 127, 240, 241, 254, 255];
    let n_rows = exps.len() * 16;

    // Place each nibble at a distinct position across `0..15` inside the last block (k_off = 2848)
    // so both `q0`/`q1` words, all 4 `half2` pairs (`h04..h37`), and non-power-of-2 row strides are hit.
    let mut raw = Vec::with_capacity(n_rows * (k / 32) * 17);
    let mut row_meta = Vec::with_capacity(n_rows);
    for (ei, &e) in exps.iter().enumerate() {
        for nib in 0u8..16u8 {
            let elem = 2848 + ((ei * 3 + usize::from(nib)) % 32);
            raw.extend_from_slice(&mxfp4_onehot_row(k, elem, nib, e));
            row_meta.push((e, nib, elem));
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[n_rows, k], Device::Gpu).unwrap();
    let wc = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[n_rows, k], Device::Cpu).unwrap();

    for &(tag, x_mag) in &[("small_x_5e_4", 5e-4f32), ("unit_x_1p0", 1.0f32)] {
        let mut xv = vec![0.0f32; k];
        for (idx, v) in xv.iter_mut().enumerate().skip(2848) {
            *v = if idx % 2 == 0 { x_mag } else { -x_mag };
        }
        let xg = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, k], Device::Cpu).unwrap();

        let fast = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let exact = xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap();

        for (r, &(e, nib, elem)) in row_meta.iter().enumerate() {
            let kv = KVALUES_MXFP4[usize::from(nib)];
            let w_t2 = mxfp4_value(e, kv);
            let x_val = xv[elem];
            if w_t2.is_finite() {
                assert_eq!(
                    fast[r].to_bits(),
                    exact[r].to_bits(),
                    "{tag} e={e} nib={nib:#x} elem={elem}: fast={} ({:#010x}) != exact={} ({:#010x})",
                    fast[r],
                    fast[r].to_bits(),
                    exact[r],
                    exact[r].to_bits()
                );
            } else if x_mag == 1.0f32 {
                // At |x| = 1.0, overflowing weights overflow identically in T1 and T2.
                assert_eq!(
                    fast[r].to_bits(),
                    exact[r].to_bits(),
                    "{tag} e={e} nib={nib:#x}: overflow mismatch fast={} vs exact={}",
                    fast[r],
                    exact[r]
                );
            } else {
                // Documented factored-scaling window: at e >= 254 with |x| = 5e-4, T2 overflows weight
                // before multiplying x while T1 keeps `kv * 2^(e-128) * x` exact and finite.
                let want_f64 = f64::from(kv) * (2.0f64).powi(i32::from(e) - 128) * f64::from(x_val);
                assert_eq!(
                    fast[r].to_bits(),
                    (want_f64 as f32).to_bits(),
                    "{tag} e={e} nib={nib:#x}: expected exact finite factored result"
                );
            }
        }
    }
}

#[test]
fn t1_dense_nvfp4_generic_qmv_m4_m7_and_unaligned_m1_parity_and_ftz() {
    let mut rng = Rng::new(0x4e56_0407);
    let (n, k) = (19usize, 2880usize);
    let raw = make_nvfp4_raw(n, k, 0x901);
    let scales: Vec<f32> = (0..n).map(|r| 0.005 + 0.002 * (r as f32)).collect();
    let wg = GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[n, k], Device::Gpu, &scales).unwrap();
    let wc = GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[n, k], Device::Cpu, &scales).unwrap();

    // Multi-row M=3 (m4) and M=6 (m7) route through `gguf_qmv_t1.metal` (not `il_kernel`)
    for m in [3usize, 6] {
        let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap();
        let y1 = xg.try_fast_gguf_matmul(&wg).unwrap();
        let y2 = xg.try_fast_gguf_matmul(&wg).unwrap();
        assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "NVFP4 M={m} repeat 0-ULP");
        check_close(
            &y1.to_vec().unwrap(),
            &xc.try_gguf_matmul(&wc).unwrap().to_vec().unwrap(),
            5e-4,
            5e-4,
            &format!("NVFP4 dense M={m} K={k}"),
        );
    }

    // Unaligned M=1 (`a_off = 1`) falls back to `t1_gguf_qmv_m1_nvfp4_f32`: check FTZ & 0*NaN parity.
    let blk_ftz = nvfp4_onehot_block(0, 0x1, 0x38); // ue4m3=0.5, row_s2=2^-126 -> FTZ
    let blk_zero = nvfp4_onehot_block(0, 0x1, 0x00);
    let mut raw2 = Vec::with_capacity(2 * 36);
    raw2.extend_from_slice(&blk_ftz);
    raw2.extend_from_slice(&blk_zero);
    let row_s2 = f32::MIN_POSITIVE;
    let wg2 = GgufWeight::from_blocks_scaled(&raw2, GgufFormat::NVFP4, &[2, 64], Device::Gpu, &[row_s2, row_s2]).unwrap();
    let mut xv_ftz = vec![0.0f32; 65];
    xv_ftz[1] = 2.0f32.powi(126);
    let x_ftz = Array::from_slice(&xv_ftz, &[1, 65], Device::Gpu).unwrap().try_slice(1, 1, 65).unwrap();
    let got_ftz = x_ftz.try_fast_gguf_matmul(&wg2).unwrap().to_vec().unwrap();
    assert_eq!(got_ftz[0].to_bits(), 0x0000_0000, "unaligned NVFP4 m1 FTZ must flush to +0.0");

    let mut xv_nan = vec![0.0f32; 65];
    xv_nan[1] = f32::from_bits(0x7fc0_0000);
    let x_nan = Array::from_slice(&xv_nan, &[1, 65], Device::Gpu).unwrap().try_slice(1, 1, 65).unwrap();
    let got_nan = x_nan.try_fast_gguf_matmul(&wg2).unwrap().to_vec().unwrap();
    assert!(got_nan[0].is_nan() && got_nan[1].is_nan(), "unaligned NVFP4 m1 FTZ/zero must preserve NaN");
}
