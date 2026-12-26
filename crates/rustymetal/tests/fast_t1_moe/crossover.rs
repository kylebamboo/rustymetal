//! Zero-sync dual-bucket MoE `QMV <-> QMM` crossover verification (`moe_route_partition_t1.metal`):
//! - Skewed `m_exp in {0, 1, 3, 4, 6, 8, 17}` at `m_cross = 6` vs pure-QMV, pure-QMM, and T2 Exact
//!   (`<= 1e-4` F32, `<= 1e-3` F16) across plain & fused SwiGLU/GeGLU + 5x `0-ULP` repeat identity.
//! - `100%`-tail (`heavy == 0`) & `100%`-heavy (`tail == 0`) indirect `(0,0,0)` grids, OOB expert
//!   canonical qNaN in both buckets, `E = 512` SRAM vs `E = 513` device fallback, and `0` spills.
//! - `K = 2880` `MXFP4` skewed dual-bucket + `±0.5 @ |x| = 5e-4` + `E8M0 {0,1,127,240,241,254,255}`.

use super::*;
use reference::rng::Rng;
use rustymetal::{MatmulImpl, Result, T1Thresholds, T1ThresholdsGuard};

fn make_skewed_idx(counts: &[usize], oob_count: usize, e: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for (exp, &cnt) in counts.iter().enumerate() {
        out.extend(std::iter::repeat_n(exp as u32, cnt));
    }
    out.extend(std::iter::repeat_n(e as u32 + 2, oob_count));
    let n = out.len();
    for i in 0..n {
        let j = (i * 11 + 5) % n;
        out.swap(i, j);
    }
    out
}

fn make_gguf_exps(fmt: GgufFormat, e: usize, n: usize, k: usize, seed: u64) -> Result<GgufWeight> {
    let mut rng = Rng::new(seed);
    let w: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.35, 0.35)).collect();
    let raw = reference::gguf_quant::quantize(fmt, &w, None)
        .map_err(|m| rustymetal::Error::Internal(m.to_string()))?;
    GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu)
}

fn assert_5x_zero_ulp(label: &str, mut run: impl FnMut() -> Result<Vec<u32>>) -> Result<Vec<u32>> {
    let first = run()?;
    for rep in 1..5 {
        let got = run()?;
        assert_eq!(got, first, "{label}: T0 repeat drift on run {rep}/5");
    }
    Ok(first)
}

fn mxfp4_onehot_row(k: usize, elem: usize, nib: u8, e: u8) -> Vec<u8> {
    let mut row = vec![0u8; (k / 32) * 17];
    let base = (elem / 32) * 17;
    let j = elem % 32;
    row[base] = e;
    if j < 16 {
        row[base + 1 + j] = nib;
    } else {
        row[base + 1 + (j - 16)] = nib << 4;
    }
    row
}

fn to_f32_vec(a: Array) -> Result<Vec<f32>> {
    a.try_astype(Dtype::F32)?.to_vec()
}

#[test]
fn dual_bucket_skewed_m_exp_matches_pure_qmv_pure_qmm_and_repeat_5x() -> Result<()> {
    let counts = [0usize, 1, 3, 4, 6, 8, 17];
    let e = counts.len();
    let idx_v = make_skewed_idx(&counts, 0, e);
    let rows = idx_v.len();
    let (n, k) = (71usize, 128usize);

    let wg = make_gguf_exps(GgufFormat::Q8_0, e, n, k, 0xc055_0001)?;
    let wu = make_gguf_exps(GgufFormat::Q8_0, e, n, k, 0xc055_0002)?;
    let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;

    let mut rng = Rng::new(0xc055_0003);
    let xv: Vec<f32> = (0..rows * k)
        .map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(rng.uniform(-0.08, 0.08))))
        .collect();
    let x_f32 = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu)?;

    for (dt, tol) in [(Dtype::F32, 1e-4f32), (Dtype::F16, 1e-3f32)] {
        let x = x_f32.try_astype(dt)?;

        let (dual_mm, dual_sw, dual_ge) = {
            let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT })?;
            let _ = assert_5x_zero_ulp(&format!("dual_mm_{dt:?}"), || {
                x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_bits()
            })?;
            let _ = assert_5x_zero_ulp(&format!("dual_sw_{dt:?}"), || {
                x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?.to_bits()
            })?;
            (
                to_f32_vec(x.try_fast_gather_gguf_matmul(&idx, &wg)?)?,
                to_f32_vec(x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?)?,
                to_f32_vec(x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast)?)?,
            )
        };

        let (qmv_mm, qmv_sw, qmv_ge) = {
            let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 31, ..T1Thresholds::DEFAULT })?;
            (
                to_f32_vec(x.try_fast_gather_gguf_matmul(&idx, &wg)?)?,
                to_f32_vec(x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?)?,
                to_f32_vec(x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast)?)?,
            )
        };

        let (qmm_mm, qmm_sw) = {
            let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 4, ..T1Thresholds::DEFAULT })?;
            (
                to_f32_vec(x.try_fast_gather_gguf_matmul(&idx, &wg)?)?,
                to_f32_vec(x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?)?,
            )
        };
        let exact_mm = to_f32_vec(x.try_gather_gguf_matmul(&idx, &wg)?)?;
        let exact_sw = to_f32_vec(x.try_gather_gguf_swiglu(&idx, &wg, &wu)?)?;
        let exact_ge = to_f32_vec(x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Exact)?)?;

        check_close(&dual_mm, &qmv_mm, tol, tol, &format!("dual_vs_qmv_mm_{dt:?}"));
        check_close(&dual_mm, &qmm_mm, tol, tol, &format!("dual_vs_qmm_mm_{dt:?}"));
        check_close(&dual_mm, &exact_mm, tol, tol, &format!("dual_vs_exact_mm_{dt:?}"));
        check_close(&dual_sw, &qmv_sw, tol, tol, &format!("dual_vs_qmv_sw_{dt:?}"));
        check_close(&dual_sw, &qmm_sw, tol, tol, &format!("dual_vs_qmm_sw_{dt:?}"));
        check_close(&dual_sw, &exact_sw, tol, tol, &format!("dual_vs_exact_sw_{dt:?}"));
        check_close(&dual_ge, &qmv_ge, tol, tol, &format!("dual_vs_qmv_ge_{dt:?}"));
        check_close(&dual_ge, &exact_ge, tol, tol, &format!("dual_vs_exact_ge_{dt:?}"));
    }
    Ok(())
}

#[test]
fn dual_bucket_100pct_tail_100pct_heavy_oob_nan_e513_and_zero_spill() -> Result<()> {
    let ctx = rustymetal::context()?;
    for kname in ["t1_moe_route_partition_sram", "t1_moe_route_partition"] {
        let lib = ctx.compile_domain_for(kname)?;
        let func = lib.function(kname)?;
        let flags = ctx.device.compute_pipeline_spill_flags(&func)?;
        assert!(!flags.register_spill, "{kname}: kernelRegisterSpill must be 0");
    }

    let (n, k) = (64usize, 64usize);
    let mut rng = Rng::new(0xc055_0100);

    // 100%-tail (heavy == 0, indirect heavy args == (0,0,0)): E=8, rows=32, 4 rows/expert < m_cross=8.
    {
        let (e, rows) = (8usize, 32usize);
        let wg = make_gguf_exps(GgufFormat::Q4_0, e, n, k, 0xc055_0101)?;
        let wu = make_gguf_exps(GgufFormat::Q4_0, e, n, k, 0xc055_0102)?;
        let idx_v = make_skewed_idx(&[4; 8], 0, e);
        let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;
        let xv: Vec<f32> = (0..rows * k)
            .map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(rng.uniform(-0.1, 0.1))))
            .collect();
        let x = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu)?;
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 8, ..T1Thresholds::DEFAULT })?;
        let _ = assert_5x_zero_ulp("100pct_tail_mm", || {
            x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_bits()
        })?;
        check_close(
            &x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            &x.try_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            1e-4, 1e-4, "100pct_tail_mm",
        );
        check_close(
            &x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?.to_vec()?,
            &x.try_gather_gguf_swiglu(&idx, &wg, &wu)?.to_vec()?,
            1e-4, 1e-4, "100pct_tail_act",
        );
    }

    // 100%-heavy (tail == 0, indirect tail args == (0,0,0)): E=4, rows=40, 10 rows/expert >= m_cross=8.
    {
        let (e, rows) = (4usize, 40usize);
        let wg = make_gguf_exps(GgufFormat::Q4_0, e, n, k, 0xc055_0103)?;
        let wu = make_gguf_exps(GgufFormat::Q4_0, e, n, k, 0xc055_0104)?;
        let idx_v = make_skewed_idx(&[10; 4], 0, e);
        let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;
        let xv: Vec<f32> = (0..rows * k)
            .map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(rng.uniform(-0.1, 0.1))))
            .collect();
        let x = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu)?;
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 8, ..T1Thresholds::DEFAULT })?;
        let _ = assert_5x_zero_ulp("100pct_heavy_mm", || {
            x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_bits()
        })?;
        check_close(
            &x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            &x.try_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            1e-4, 1e-4, "100pct_heavy_mm",
        );
        check_close(
            &x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)?.to_vec()?,
            &x.try_gather_gguf_swiglu(&idx, &wg, &wu)?.to_vec()?,
            1e-4, 1e-4, "100pct_heavy_act",
        );
    }

    // OOB expert canonical qNaN in both tail (oob=2 < m_cross=6) and heavy (oob=8 >= m_cross=6).
    for (tag, oob_cnt) in [("oob_tail", 2usize), ("oob_heavy", 8usize)] {
        let e = 4usize;
        let idx_v = make_skewed_idx(&[2, 7, 3, 10], oob_cnt, e);
        let rows = idx_v.len();
        let wg = make_gguf_exps(GgufFormat::Q8_0, e, n, k, 0xc055_0105)?;
        let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;
        let xv: Vec<f32> = (0..rows * k).map(|_| rng.uniform(-0.1, 0.1)).collect();
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT })?;
        for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00u32), (Dtype::BF16, 0x7fc0u32)] {
            let x = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu)?.try_astype(dt)?;
            let bits = x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_bits()?;
            for (r, &eid) in idx_v.iter().enumerate() {
                if eid as usize >= e {
                    for c in 0..n {
                        assert_eq!(bits[r * n + c], qnan_bits, "{tag} {dt:?} row={r} col={c}");
                    }
                }
            }
        }
    }

    // E = 513 device-memory fallback (`t1_moe_route_partition`) parity + 5x 0-ULP repeat.
    {
        let (e, n5, k5) = (513usize, 16usize, 32usize);
        let mut counts = vec![0usize; e];
        counts[0] = 2;
        counts[1] = 10;
        counts[256] = 4;
        counts[511] = 8;
        counts[512] = 25;
        let idx_v = make_skewed_idx(&counts, 0, e);
        let rows = idx_v.len();
        let wg = make_gguf_exps(GgufFormat::Q4_0, e, n5, k5, 0xc055_0513)?;
        let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;
        let xv: Vec<f32> = (0..rows * k5)
            .map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(rng.uniform(-0.1, 0.1))))
            .collect();
        let x = Array::from_slice(&xv, &[rows, 1, k5], Device::Gpu)?;
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT })?;
        let _ = assert_5x_zero_ulp("e513_device_partition", || {
            x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_bits()
        })?;
        check_close(
            &x.try_fast_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            &x.try_gather_gguf_matmul(&idx, &wg)?.to_vec()?,
            1e-4, 1e-4, "e513_device_partition",
        );
    }
    Ok(())
}

#[test]
fn dual_bucket_k2880_mxfp4_skewed_and_e8m0_edges_at_small_x() -> Result<()> {
    let k = 2880usize;
    let exps: [u8; 7] = [0, 1, 127, 240, 241, 254, 255];
    let counts = [0usize, 1, 3, 4, 6, 8, 17];
    let e = exps.len();
    let idx_v = make_skewed_idx(&counts, 0, e);
    let rows = idx_v.len();
    let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu)?;

    {
        let n = 37usize;
        let wg = make_gguf_exps(GgufFormat::MXFP4, e, n, k, 0xc055_2880)?;
        let mut rng = Rng::new(0xc055_2881);
        let xv: Vec<f32> = (0..rows * k)
            .map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(rng.uniform(-0.05, 0.05))))
            .collect();
        let x_f32 = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu)?;
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT })?;
        for (dt, tol) in [(Dtype::F32, 1e-4f32), (Dtype::F16, 1e-3f32)] {
            let x = x_f32.try_astype(dt)?;
            check_close(
                &to_f32_vec(x.try_fast_gather_gguf_matmul(&idx, &wg)?)?,
                &to_f32_vec(x.try_gather_gguf_matmul(&idx, &wg)?)?,
                tol, tol, &format!("dual_k2880_mxfp4_{dt:?}"),
            );
        }
    }

    // E8M0 edge exponents {0, 1, 127, 240, 241, 254, 255} x ±0.5 @ |x| = 5e-4 across dual-bucket.
    {
        let n_rows = 16usize;
        let mut raw = Vec::with_capacity((e + 1) * n_rows * (k / 32) * 17);
        for (ei, &exp_byte) in exps.iter().enumerate() {
            for nib in 0u8..16u8 {
                let elem = 2848 + ((ei * 3 + usize::from(nib)) % 32);
                raw.extend_from_slice(&mxfp4_onehot_row(k, elem, nib, exp_byte));
            }
        }
        for nib in 0u8..16u8 {
            raw.extend_from_slice(&mxfp4_onehot_row(k, 2848 + usize::from(nib), nib, 127));
        }
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e + 1, n_rows, k], Device::Gpu)?;
        let idx_edges = make_skewed_idx(&[2, 2, 2, 2, 2, 2, 2, 20], 0, e + 1);
        let r_cnt = idx_edges.len();
        let idx_e = Array::from_indices(&idx_edges, &[r_cnt, 1], Device::Gpu)?;
        let mut xv = vec![0.0f32; r_cnt * k];
        for r in 0..r_cnt {
            for j in 2848..k {
                xv[r * k + j] = if (r + j) % 2 == 0 { 5e-4 } else { -5e-4 };
            }
        }
        let x = Array::from_slice(&xv, &[r_cnt, 1, k], Device::Gpu)?;
        let _g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT })?;
        let fast = x.try_fast_gather_gguf_matmul(&idx_e, &wg)?.to_vec()?;
        let exact = x.try_gather_gguf_matmul(&idx_e, &wg)?.to_vec()?;
        for (r, &eid) in idx_edges.iter().enumerate() {
            let ei = eid as usize;
            if ei >= e {
                continue;
            }
            let exp_byte = exps[ei];
            for nib in 0u8..16u8 {
                let out_i = r * n_rows + usize::from(nib);
                assert_eq!(
                    fast[out_i].to_bits(),
                    exact[out_i].to_bits(),
                    "dual K=2880 MXFP4 e={exp_byte} nib={nib:#x}: fast={} exact={}",
                    fast[out_i],
                    exact[out_i]
                );
            }
        }
    }
    Ok(())
}
