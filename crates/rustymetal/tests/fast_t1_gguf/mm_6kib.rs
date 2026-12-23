#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Sprint A (`gguf-mm-6kib-tile`) tail, `NaN`-guard, `0-ULP` determinism, and MoE `gx`/qNaN
//! locking tests across `gguf_mm_t1.metal`, `moe_mm_t1.metal`, `dense_matmul_t1.metal`, and
//! `gguf_deq_tile_t1.metal` (flat bank-conflict-free `STRIDE = BK + 8u` unioned SRAM across
//! `64x64 NSG=8` `mm64` + `mm32`/`mm16`, `T1DeqTile<T1GgufQ6K, 64u|32u>`, and generic
//! `T1DeqTile<F, BK>`).

use rustymetal::gguf::GgmlType;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};
use std::collections::HashMap;

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn raw_blocks_for(fmt: GgufFormat, ty: GgmlType, w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    if let Ok(raw) = rustymetal::gguf_quantize::encode(ty, w_f32, k, 1, None) {
        return raw;
    }
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        blk[0] = 0x00;
        blk[1] = 0x30; // 0.125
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

/// Build a `[m, k]` view sliced from a larger `[m + r_off + 3, k + c_off + 5]` GPU buffer whose
/// out-of-bounds rows and columns are poisoned with `f32::NAN`, catching any OOB read or missing
/// `0.0h` tail zero-fill (`0 * NaN = NaN`) in flat-padded unioned SRAM staging.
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

/// Non-multiple `(M, N, K)` tail sweep + `NaN`-poisoned guard + `0-ULP` repeat `to_bits()`
/// determinism across `T1DeqTile<T1GgufQ6K, 64u|32u>`, generic `T1DeqTile<T1GgufQ8_0, BK>` (incl.
/// `K in {32, 64, 96, 160, 192}` tails), `Q4_K`/`Q4_0` (`PER <= 8`), and
/// `Q2_K`/`Q2_0` (`PER == 16`, 16-half `t1_zero_half16` tail zeroing).
#[test]
fn t1_mm64_6kib_gguf_tails_nan_guards_and_determinism() {
    let mut r = reference::rng::Rng::new(0x61b0_0001);
    let ms = [1usize, 3, 4, 7, 8, 31, 32, 33, 63, 64, 65];
    let ns = [1usize, 3, 7, 15, 31, 32, 33, 63, 65, 260];
    let xv: Vec<f32> = (0..65 * 768).map(|_| r.uniform(-0.75, 0.75)).collect();
    let wv: Vec<f32> = (0..260 * 768).map(|_| r.uniform(-0.75, 0.75)).collect();

    let mut x_cache: HashMap<(usize, usize, usize, Dtype), Array> = HashMap::new();
    let mut x_for = |m: usize, k: usize, c_off: usize, dt: Dtype| -> Array {
        x_cache
            .entry((m, k, c_off, dt))
            .or_insert_with(|| nan_poisoned_2d(&xv[..m * k], m, k, 1, c_off, dt))
            .clone()
    };

    for (fmt, ty) in [
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q2K, GgmlType::Q2_K),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
    ] {
        let ks: &[usize] = match fmt {
            GgufFormat::Q6K | GgufFormat::Q8_0 => &[256, 512, 768],
            _ => &[256, 768],
        };
        for &k in ks {
            for &n in &ns {
                if !matches!(fmt, GgufFormat::Q6K | GgufFormat::Q8_0 | GgufFormat::Q2K)
                    && !matches!(n, 1 | 31 | 33 | 65 | 260)
                {
                    continue;
                }
                let raw = raw_blocks_for(fmt, ty, &wv[..n * k], n, k);
                let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                for (dt, abs_tol, rel_tol) in [
                    (Dtype::F32, 1.5e-2, 5e-3),
                    (Dtype::F16, 1.5e-2, 5e-3),
                    (Dtype::BF16, 3.5e-2, 2.5e-2),
                ] {
                    let m_sweep: &[usize] = if matches!(n, 1 | 31 | 33 | 65) && dt == Dtype::F32 {
                        &ms
                    } else {
                        &[8, 31, 32, 33, 63, 64, 65]
                    };
                    for &m in m_sweep {
                        let c_off = if (m + n) % 2 == 0 { 0 } else { 1 };
                        let x = x_for(m, k, c_off, dt);
                        let y1 = x.try_fast_gguf_matmul(&wg).unwrap();
                        let y2 = x.try_fast_gguf_matmul(&wg).unwrap();
                        assert_eq!(
                            y1.to_bits().unwrap(),
                            y2.to_bits().unwrap(),
                            "determinism {fmt:?} {dt:?} M={m} N={n} K={k}"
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
                            &format!("6KiB GGUF {fmt:?} {dt:?} M={m} N={n} K={k}"),
                        );
                    }
                }
            }
        }
    }

    // Sub-128 and non-128-multiple K={32, 64, 96, 160, 192} on Q8_0 (`T1DeqTile<T1GgufQ8_0, BK>`).
    for k in [32usize, 64, 96, 160, 192] {
        for n in [1usize, 31, 33, 65] {
            let raw = raw_blocks_for(GgufFormat::Q8_0, GgmlType::Q8_0, &wv[..n * k], n, k);
            let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
            for m in [8usize, 17, 33, 65] {
                let x = x_for(m, k, 0, Dtype::F16);
                let y1 = x.try_fast_gguf_matmul(&wg).unwrap();
                assert_eq!(y1.to_bits().unwrap(), x.try_fast_gguf_matmul(&wg).unwrap().to_bits().unwrap());
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = x.try_gguf_matmul(&wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                check_close(&got, &want, 1.5e-2, 5e-3, &format!("Q8_0 scale-tail M={m} N={n} K={k}"));
            }
        }
    }
}

/// Dense `t1_dense_mm{64,32,16}` flat-padded (`A_STRIDE = BK + 8u`, `B_STRIDE = BN + 8u`) unioned
/// SRAM + `BN` shift/`static_assert` guards across non-multiple `K in {1, 7, 31, 33}`,
/// `M in {1..65}`, `N in {1..260}`, `F32`/`F16`/`BF16`, row-major `[K, N]` and transposed
/// `[N, K].t()` weights, and `NaN`-poisoned guard bands.
#[test]
fn t1_mm64_6kib_dense_tails_nan_guards_and_determinism() {
    let mut r = reference::rng::Rng::new(0x61b0_0002);
    let ms = [1usize, 3, 4, 7, 8, 31, 32, 33, 63, 64, 65];
    let ns = [1usize, 3, 7, 15, 31, 32, 33, 63, 65, 260];
    let ks = [1usize, 7, 31, 33];
    let xv: Vec<f32> = (0..65 * 33).map(|_| r.uniform(-0.8, 0.8)).collect();
    let wv: Vec<f32> = (0..260 * 33).map(|_| r.uniform(-0.8, 0.8)).collect();

    let mut a_cache: HashMap<(usize, usize, Dtype), Array> = HashMap::new();
    for &k in &ks {
        for &n in &ns {
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 2e-3, 2e-3),
                (Dtype::F16, 1e-2, 5e-3),
                (Dtype::BF16, 3.5e-2, 2.5e-2),
            ] {
                let b_row = nan_poisoned_2d(&wv[..k * n], k, n, 1, 0, dt);
                let b_col = nan_poisoned_2d(&wv[..n * k], n, k, 1, 0, dt).try_transpose(&[1, 0]).unwrap();
                let m_list: &[usize] = if dt == Dtype::F32 && matches!(n, 1 | 31 | 32 | 33 | 65) {
                    &ms
                } else {
                    &[8, 19, 31, 32, 33, 64, 65]
                };
                for &m in m_list {
                    let a = a_cache
                        .entry((m, k, dt))
                        .or_insert_with(|| nan_poisoned_2d(&xv[..m * k], m, k, 1, 0, dt))
                        .clone();
                    for (btag, b) in [("row", &b_row), ("col_t", &b_col)] {
                        let y1 = a.try_fast_matmul(b).unwrap();
                        let y2 = a.try_fast_matmul(b).unwrap();
                        assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "dense det {btag} {dt:?} {m}x{n}x{k}");
                        let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                        let want = a.try_matmul(b).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                        check_close(&got, &want, abs_tol, rel_tol, &format!("6KiB dense {btag} {dt:?} {m}x{n}x{k}"));
                    }
                }
            }
        }
    }
}

/// MoE `t1_moe_gguf_mm{64,32}` and `t1_moe_dense_mm{64,32}` flat-padded (`STRIDE = BK + 8u`)
/// unioned SRAM (`18,944 / 10,752 / 7,936 B` incl. `row_base[BM]` outside the union):
/// - `COLS_PER_SG = BN / NSG` (`8` on `mm64`, `16` on `mm32`) on `len < 4` vs `len >= 4`,
///   parameterized `t1_moe_fill_nan<OutT, BN>`,
/// - `moe_bucket` indirect `gx[2..4] = div_ceil(T1_MM64_BN)` shared across `gate [E, 96, 160]` +
///   `up [E, 96, 160]` + `down [E, 160, 96]`,
/// - `NaN`-poisoned `x` slice, aliased `Cs_sg` barrier, `0-ULP` repeat `to_bits()` determinism,
///   and canonical `0x7fc00000u` qNaN on `e >= P.e`.
#[test]
fn t1_mm64_6kib_moe_gguf_and_dense_tails_indirect_gx_and_oob_qnan() {
    let mut r = reference::rng::Rng::new(0x61b0_0003);
    // `e = 2, t = 260, s = 2` -> `rows = 520 > e * 256 = 512` forces `mm64` (`BM=64, BN=64, NSG=8`).
    // Expert 0 gets 516 rows (`len >= 4`), expert 1 gets 3 rows (`len < 4`, `COLS_PER_SG = 8`), and row 0 is OOB (`e = 2 >= P.e`).
    let (e, t, s) = (2usize, 260usize, 2usize);
    let rows = t * s;
    let mut ids = vec![0u32; rows];
    ids[0] = e as u32;
    for &ri in &[19usize, 211, 519] {
        ids[ri] = 1;
    }
    let idx = Array::from_indices(&ids, &[t, s], Device::Gpu).unwrap();

    // 1. GGUF MoE `mm64` (`Q6_K`, `Q8_0`, `Q2_K`) across non-multiple N={1, 31, 33, 65}, K=256, F32/F16/BF16.
    let k_gg = 256usize;
    let mut x_buf = vec![f32::NAN; (t + 2) * s * (k_gg + 4)];
    let x_clean: Vec<f32> = (0..rows * k_gg).map(|_| r.uniform(-0.5, 0.5)).collect();
    for ti in 0..t {
        for si in 0..s {
            for c in 0..k_gg {
                x_buf[((ti + 1) * s + si) * (k_gg + 4) + c] = x_clean[(ti * s + si) * k_gg + c];
            }
        }
    }
    let x_gg_base = Array::from_slice(&x_buf, &[t + 2, s, k_gg + 4], Device::Gpu)
        .unwrap()
        .try_slice(0, 1, 1 + t)
        .unwrap()
        .try_slice(2, 0, k_gg)
        .unwrap();

    let w_pool: Vec<f32> = (0..e * 65 * k_gg).map(|_| r.uniform(-0.5, 0.5)).collect();
    for (fmt, ty) in [
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q2K, GgmlType::Q2_K),
    ] {
        for n in [1usize, 31, 33, 65] {
            let raw = raw_blocks_for(fmt, ty, &w_pool[..e * n * k_gg], e * n, k_gg);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[e, n, k_gg], Device::Gpu).unwrap();
            for (dt, qnan_bits, abs_tol, rel_tol) in [
                (Dtype::F32, 0x7fc0_0000u32, 2e-2f32, 1e-2f32),
                (Dtype::F16, 0x7e00u32, 2e-2, 1e-2),
                (Dtype::BF16, 0x7fc0u32, 5e-2, 3e-2),
            ] {
                let x = x_gg_base.try_astype(dt).unwrap();
                let y1 = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap();
                let y2 = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap();
                let b1 = y1.to_bits().unwrap();
                assert_eq!(b1, y2.to_bits().unwrap(), "MoE GGUF mm64 det {fmt:?} {dt:?} N={n}");
                assert!(
                    b1[..n].iter().all(|&b| b == qnan_bits),
                    "MoE GGUF mm64 OOB row must be canonical qNaN ({qnan_bits:#x}), got {:?}",
                    &b1[..n.min(4)]
                );
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = x.try_gather_gguf_matmul(&idx, &wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                check_close(&got[n..], &want[n..], abs_tol, rel_tol, &format!("MoE GGUF mm64 {fmt:?} {dt:?} N={n}"));
            }
        }
    }

    // Shared `moe_bucket` indirect dispatch across `gate [2, 96, 160]` + `up [2, 96, 160]`
    // (`gx[2] = ceil(96/64) = 2`) and `down [2, 160, 96]` (`gx[3] = ceil(160/64) = 3`) in a single `eval()`.
    let (n_im, k_hid) = (96usize, 160usize);
    let mut valid_ids = ids.clone();
    valid_ids[0] = 0;
    let idx_valid = Array::from_indices(&valid_ids, &[t, s], Device::Gpu).unwrap();
    let x160_vals: Vec<f32> = (0..rows * k_hid).map(|_| r.uniform(-0.4, 0.4)).collect();
    let x160 = Array::from_slice(&x160_vals, &[t, s, k_hid], Device::Gpu).unwrap();
    let wgu_vals: Vec<f32> = (0..e * n_im * k_hid).map(|_| r.uniform(-0.4, 0.4)).collect();
    let wd_vals: Vec<f32> = (0..e * k_hid * n_im).map(|_| r.uniform(-0.4, 0.4)).collect();
    let wg96 = GgufWeight::from_blocks(
        &raw_blocks_for(GgufFormat::Q8_0, GgmlType::Q8_0, &wgu_vals, e * n_im, k_hid),
        GgufFormat::Q8_0, &[e, n_im, k_hid], Device::Gpu,
    ).unwrap();
    let wu96 = GgufWeight::from_blocks(
        &raw_blocks_for(GgufFormat::Q8_0, GgmlType::Q8_0, &wd_vals, e * n_im, k_hid),
        GgufFormat::Q8_0, &[e, n_im, k_hid], Device::Gpu,
    ).unwrap();
    let wd160 = GgufWeight::from_blocks(
        &raw_blocks_for(GgufFormat::Q8_0, GgmlType::Q8_0, &wd_vals, e * k_hid, n_im),
        GgufFormat::Q8_0, &[e, k_hid, n_im], Device::Gpu,
    ).unwrap();
    let h_fast = x160.try_fast_gather_gguf_swiglu(&idx_valid, &wg96, &wu96).unwrap();
    let down_fast = h_fast.try_fast_gather_gguf_matmul(&idx_valid, &wd160).unwrap();
    let h_ex = x160.try_gather_gguf_swiglu(&idx_valid, &wg96, &wu96).unwrap();
    let down_ex = h_ex.try_gather_gguf_matmul(&idx_valid, &wd160).unwrap();
    assert_eq!(down_fast.to_bits().unwrap(), h_fast.try_fast_gather_gguf_matmul(&idx_valid, &wd160).unwrap().to_bits().unwrap());
    check_close(&down_fast.to_vec().unwrap(), &down_ex.to_vec().unwrap(), 3e-2, 2e-2, "MoE mm64 shared moe_bucket gate+up+down 96x160");

    // 2. Dense MoE `t1_moe_dense_mm64` (`rows = 520 > 512`) and `t1_moe_dense_mm32` (`E = 4, T = 10, s = 4 -> rows = 40 <= 1024`)
    //    across non-multiple `K in {7, 31, 33}` and `N in {31, 33, 65}` with OOB canonical qNaN.
    let mut ids32 = vec![0u32; 40];
    ids32[0] = 4; // OOB
    ids32[1] = 1;
    ids32[2] = 1; // len == 2 (< 4)
    let idx32 = Array::from_indices(&ids32, &[10, 4], Device::Gpu).unwrap();
    for (label, e_cur, t_cur, s_cur, ix) in [("mm64", e, t, s, &idx), ("mm32", 4usize, 10usize, 4usize, &idx32)] {
        let r_cur = t_cur * s_cur;
        for k_d in [7usize, 31, 33] {
            let xd_vals: Vec<f32> = (0..r_cur * k_d).map(|_| r.uniform(-0.6, 0.6)).collect();
            let x_d = Array::from_slice(&xd_vals, &[t_cur, s_cur, k_d], Device::Gpu).unwrap();
            for n_d in [31usize, 33, 65] {
                let wd_vals: Vec<f32> = (0..e_cur * n_d * k_d).map(|_| r.uniform(-0.6, 0.6)).collect();
                let w_d = Array::from_slice(&wd_vals, &[e_cur, n_d, k_d], Device::Gpu).unwrap();
                for (dt, qnan_bits, tol) in [
                    (Dtype::F32, 0x7fc0_0000u32, 5e-3f32),
                    (Dtype::F16, 0x7e00u32, 1.5e-2),
                    (Dtype::BF16, 0x7fc0u32, 4e-2),
                ] {
                    let xd_dt = x_d.try_astype(dt).unwrap();
                    let wd_dt = w_d.try_astype(dt).unwrap();
                    let yf1 = xd_dt.try_fast_gather_matmul(ix, &wd_dt).unwrap();
                    let yf2 = xd_dt.try_fast_gather_matmul(ix, &wd_dt).unwrap();
                    let bf = yf1.to_bits().unwrap();
                    assert_eq!(bf, yf2.to_bits().unwrap(), "MoE dense {label} det {dt:?} N={n_d} K={k_d}");
                    assert!(bf[..n_d].iter().all(|&b| b == qnan_bits), "MoE dense {label} OOB canonical qNaN");
                    let got = yf1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    let want = xd_dt.try_gather_matmul(ix, &wd_dt).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    check_close(&got[n_d..], &want[n_d..], tol, tol, &format!("MoE dense {label} {dt:?} N={n_d} K={k_d}"));
                }
            }
        }
    }
}

/// Regression lock for `M in {32, 40, 64}` (`t1_dense_mm64_*`, `BM=64, BN=64, BK=32, NSG=8`, `256T`)
/// on 4-element-aligned (`a_vec4`, `b_row_vec4`, `b_col_vec4`) ModernBERT (`D=128, inter=192`) and
/// EmbeddingGemma (`D=256, H*hd=512, inter=256`) single-sequence `[M, K]` and batched `[2, M, K]`
/// projections across `F32`, `F16`, and `BF16`.
#[test]
fn t1_mm64_6kib_dense_m40_aligned_vec4_row_and_transposed_regression() {
    let mut r = reference::rng::Rng::new(0x61b0_0040);
    let xv: Vec<f32> = (0..2 * 64 * 512).map(|_| r.uniform(-0.75, 0.75)).collect();
    let wv: Vec<f32> = (0..512 * 512).map(|_| r.uniform(-0.75, 0.75)).collect();

    for &(k, n) in &[
        (128usize, 128usize),
        (128, 384),
        (192, 128),
        (256, 256),
        (256, 512),
        (512, 256),
    ] {
        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1e-4f32, 1e-4f32),
            (Dtype::F16, 1e-2, 5e-3),
            (Dtype::BF16, 3.5e-2, 2.5e-2),
        ] {
            let b_row = Array::from_slice(&wv[..k * n], &[k, n], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let b_col = Array::from_slice(&wv[..n * k], &[n, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap()
                .try_transpose(&[1, 0])
                .unwrap();
            for m in [32usize, 40, 64] {
                for batch in [1usize, 2] {
                    let a_shape: &[usize] = if batch == 1 { &[m, k] } else { &[batch, m, k] };
                    let a = Array::from_slice(&xv[..batch * m * k], a_shape, Device::Gpu)
                        .unwrap()
                        .try_astype(dt)
                        .unwrap();
                    for (btag, b) in [("b_row_vec4", &b_row), ("b_col_vec4", &b_col)] {
                        let y1 = a.try_fast_matmul(b).unwrap();
                        let y2 = a.try_fast_matmul(b).unwrap();
                        assert_eq!(
                            y1.to_bits().unwrap(),
                            y2.to_bits().unwrap(),
                            "m40 aligned det {btag} {dt:?} B={batch} M={m} N={n} K={k}"
                        );
                        let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                        let want = a.try_matmul(b).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                        check_close(
                            &got,
                            &want,
                            abs_tol,
                            rel_tol,
                            &format!("m40 aligned {btag} {dt:?} B={batch} M={m} N={n} K={k}"),
                        );
                    }
                }
            }
        }
    }
}
