use super::gguf_mm64_act::{check_close, exact_act, nan_poisoned_2d};
use super::tq_blocks::{FORMATS, blocks, set_scale};
use reference::fp::{f16_to_f32, f32_to_f16};
use reference::rng::Rng;
use rustymetal::{Array, BinaryOp, Device, Dtype, GgufFormat, GgufWeight, Result};

#[test]
fn t1_tq_dense_qmv_gemm_and_split_k_match_exact_and_repeat() -> Result<()> {
    let n = 71;
    let mut rng = Rng::new(0x7e01);
    for fmt in FORMATS {
        for (k, rows) in [(512, &[1, 3, 17, 65][..]), (1024, &[17][..])] {
            let mut raw = blocks(fmt, (n + 1) * k / 256, 0x7e02);
            let guard = n * (k / 256) * fmt.block_bytes();
            for block in raw[guard..].chunks_exact_mut(fmt.block_bytes()) {
                set_scale(block, 0x7e00);
            }
            let wg = GgufWeight::from_blocks(&raw, fmt, &[n + 1, k], Device::Gpu)?
                .try_slice_rows(0, n)?;
            let wc = wg.on(Device::Cpu);
            let weights = wc.try_dequantize(Dtype::F32)?.to_vec()?;
            for &m in rows {
                let values: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
                for (dt, qmv_tol, abs, rel) in [
                    (Dtype::F32, 2e-5, 1.5e-2, 5e-3),
                    (Dtype::F16, 2e-3, 1.5e-2, 5e-3),
                    (Dtype::BF16, 1.6e-2, 3.5e-2, 2.5e-2),
                ] {
                    let label = format!("{fmt:?} {dt:?} M={m} N={n} K={k}");
                    let xg = nan_poisoned_2d(&values, m, k, 1, 1, dt);
                    let xc = Array::from_slice(&values, &[m, k], Device::Cpu)?.try_astype(dt)?;
                    let exact = xg.try_gguf_matmul(&wg)?;
                    assert_eq!(
                        exact.to_bits()?,
                        xc.try_gguf_matmul(&wc)?.to_bits()?,
                        "{label} Exact GPU vs CPU"
                    );
                    let fast = xg.try_fast_gguf_matmul(&wg)?;
                    assert_eq!(
                        fast.to_bits()?,
                        xg.try_fast_gguf_matmul(&wg)?.to_bits()?,
                        "{label} Fast repeat"
                    );
                    let got = fast.try_astype(Dtype::F32)?.to_vec()?;
                    let want = exact.try_astype(Dtype::F32)?.to_vec()?;
                    if m <= 4 {
                        let x = xc.try_astype(Dtype::F32)?.to_vec()?;
                        for (r, row) in x.chunks_exact(k).enumerate() {
                            for (c, w) in weights.chunks_exact(k).enumerate() {
                                let scale = row
                                    .iter()
                                    .zip(w)
                                    .map(|(x, w)| (x * w).abs())
                                    .sum::<f32>()
                                    .max(1e-3);
                                let i = r * n + c;
                                assert!(
                                    (got[i] - want[i]).abs() <= qmv_tol * scale,
                                    "{label} QMV ({r}, {c})"
                                );
                            }
                        }
                    } else {
                        check_close(&got, &want, abs, rel, &label);
                    }
                    if m == 1 {
                        let res = Array::from_slice(&vec![0.125; n], &[1, n], Device::Gpu)?
                            .try_astype(dt)?;
                        let fused = xg.try_fast_gguf_matmul_add(&wg, &res)?;
                        assert_eq!(
                            fused.to_bits()?,
                            fast.try_binary(&res, BinaryOp::Add)?.to_bits()?,
                            "{label} QMV add"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_tq_act_matches_exact_with_odd_tails_and_nan_guards() -> Result<()> {
    let (n, k) = (37, 512);
    let mut rng = Rng::new(0x7e03);
    let vals: Vec<f32> = (0..65 * k).map(|_| rng.uniform(-0.25, 0.25)).collect();
    for fmt in FORMATS {
        let raw = blocks(fmt, 2 * n * k / 256, 0x7e04);
        let w = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k], Device::Gpu)?;
        for (dt, abs, rel) in [
            (Dtype::F32, 2e-2, 1.5e-2),
            (Dtype::F16, 2.5e-2, 1.5e-2),
            (Dtype::BF16, 6e-2, 4e-2),
        ] {
            for m in [3, 17, 65] {
                let x = nan_poisoned_2d(&vals[..m * k], m, k, 1, 1, dt);
                for geglu in [false, true] {
                    let label = format!("{fmt:?} {dt:?} M={m} GeGLU={geglu}");
                    let fast = x.try_fast_gguf_act(&w, geglu)?;
                    assert_eq!(
                        fast.to_bits()?,
                        x.try_fast_gguf_act(&w, geglu)?.to_bits()?,
                        "{label}"
                    );
                    check_close(
                        &fast.try_astype(Dtype::F32)?.to_vec()?,
                        &exact_act(&x, &w, n, geglu),
                        abs,
                        rel,
                        &label,
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_tq_swar_identity_decodes_signed_subnormals_and_finite_extrema_at_zero_ulp() -> Result<()> {
    let scales: Vec<u16> = (0..=0x03ff)
        .chain(0x8000..=0x83ff)
        .chain([0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7800])
        .collect();
    let (n, k) = (scales.len(), 512);
    let mut eye = vec![0.0f32; k * k];
    for r in 0..k {
        eye[r * k + r] = 1.0;
    }
    for fmt in FORMATS {
        let mut raw = blocks(fmt, 2 * n, 0x7e05);
        let bytes = fmt.block_bytes();
        for (i, block) in raw.chunks_exact_mut(bytes).enumerate() {
            if fmt == GgufFormat::TQ2_0 {
                for byte in &mut block[..bytes - 2] {
                    // Clear the high bit of each 11 pair to keep codes in 0..=2.
                    *byte &= !(((*byte & (*byte >> 1)) & 0x55) << 1);
                }
            }
            set_scale(block, scales[(i / 2 + (i % 2) * 513) % n]);
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu)?;
        let exact = w.try_dequantize(Dtype::F32)?.to_vec()?;
        // M=512 exercises BK=64. M=17 exercises the same policy in the BK=32 tile.
        for (start, rows) in [(0, k), (11, 17), (251, 17), (495, 17)] {
            let x =
                Array::from_slice(&eye[start * k..(start + rows) * k], &[rows, k], Device::Gpu)?;
            let bits = x.try_fast_gguf_matmul(&w)?.to_bits()?;
            for (r, got) in bits.chunks_exact(n).enumerate() {
                for (c, &bits) in got.iter().enumerate() {
                    let half = f16_to_f32(f32_to_f16(exact[c * k + start + r]));
                    let want = (0.0 + half).to_bits();
                    assert_eq!(
                        bits,
                        want,
                        "{fmt:?} M={rows} K index {} N index {c}",
                        start + r
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_tq2_code_three_overflows_half_staging_but_qmv_and_exact_are_finite() -> Result<()> {
    let mut raw = [0xff; 66];
    set_scale(&mut raw, 0x7800); // d = 32768, code 3 -> 65536 in F32
    let w = GgufWeight::from_blocks(&raw, GgufFormat::TQ2_0, &[1, 256], Device::Gpu)?;
    for m in [1, 17, 65] {
        let x = Array::from_slice(&vec![1.0 / 256.0; m * 256], &[m, 256], Device::Gpu)?;
        assert_eq!(
            x.try_gguf_matmul(&w)?.to_bits()?,
            vec![65536.0f32.to_bits(); m]
        );
        let expected = if m > 1 && ::kernels::Context::new()?.caps.simdgroup_f16_f32 {
            f32::INFINITY
        } else {
            65536.0
        };
        assert_eq!(
            x.try_fast_gguf_matmul(&w)?.to_bits()?,
            vec![expected.to_bits(); m],
            "M={m}"
        );
    }
    Ok(())
}

#[test]
fn t1_tq_qmv_retains_small_products_next_to_massive_activation() -> Result<()> {
    let (n, k) = (9, 512);
    let mut rng = Rng::new(0x7e06);
    let mut vals: Vec<f32> = (0..k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    vals[0] = 2.0e4;
    let x = Array::from_slice(&vals, &[1, k], Device::Gpu)?;
    for fmt in FORMATS {
        let mut raw = blocks(fmt, n * k / 256, 0x7e07);
        for row in raw.chunks_exact_mut(2 * fmt.block_bytes()) {
            match fmt {
                GgufFormat::TQ1_0 => row[0] = 86, // first base-3 digit is 1
                GgufFormat::TQ2_0 => row[0] = (row[0] & !3) | 1,
                _ => unreachable!(),
            }
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu)?;
        let weights = w.try_dequantize(Dtype::F32)?.to_vec()?;
        let want = x.try_gguf_matmul(&w)?.to_vec()?;
        let got = x.try_fast_gguf_matmul(&w)?.to_vec()?;
        for (c, row) in weights.chunks_exact(k).enumerate() {
            assert_eq!(row[0], 0.0);
            let scale = row
                .iter()
                .zip(&vals)
                .map(|(w, x)| (w * x).abs())
                .sum::<f32>()
                .max(1e-3);
            assert!(
                (got[c] - want[c]).abs() <= 2e-6 * scale,
                "{fmt:?} massive activation at column {c}"
            );
        }
    }
    Ok(())
}

#[test]
fn t1_tq_straddles_odd_block_and_output_tile_tails() -> Result<()> {
    let (n, k) = (65, 768);
    for fmt in FORMATS {
        let bytes = fmt.block_bytes();
        let mut raw = blocks(fmt, (n + 2) * 3, 0x7e08);
        // Poison both rows outside a nonzero-offset view. Each visible row has three
        // distinct scales so a stride or K-block error changes the one-hot result.
        for (i, block) in raw.chunks_exact_mut(bytes).enumerate() {
            let scale = if i / 3 == 0 || i / 3 == n + 1 {
                0x7e00
            } else {
                [0x3400, 0xb800, 0x3c00][i % 3]
            };
            set_scale(block, scale);
        }
        assert!(matches!(
            GgufWeight::from_blocks(&raw, fmt, &[n + 2, k - 1], Device::Gpu),
            Err(rustymetal::Error::InvalidArgument(msg))
                if msg.contains("K = 767 must be a positive multiple of 256")
        ));
        let w = GgufWeight::from_blocks(&raw, fmt, &[n + 2, k], Device::Gpu)?
            .try_slice_rows(1, n + 1)?;
        let weights = w.on(Device::Cpu).try_dequantize(Dtype::F32)?.to_vec()?;
        let columns = [255, 256, 511, 512, 767];
        for m in [1, 4, 5, 31, 32, 65] {
            let mut values = vec![0.0; m * k];
            for r in 0..m {
                values[r * k + columns[(r + m) % columns.len()]] = 1.0;
            }
            let x = nan_poisoned_2d(&values, m, k, 1, 1, Dtype::F32);
            let got = x.try_fast_gguf_matmul(&w)?;
            assert_eq!(got.shape(), [m, n]);
            let want: Vec<_> = (0..m)
                .flat_map(|r| {
                    let col = columns[(r + m) % columns.len()];
                    weights
                        .chunks_exact(k)
                        .map(move |row| (0.0 + row[col]).to_bits())
                })
                .collect();
            assert_eq!(got.to_bits()?, want, "{fmt:?} M={m} N={n} K={k}");
        }
    }
    Ok(())
}
