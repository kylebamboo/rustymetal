use reference::fp::{f16_to_f32, f32_to_f16};
use reference::gguf::IQ1S_GRID;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, Result};

use super::gguf_core::check_close;

use super::iq1_blocks::{iq1_blocks, set_iq1_scale};

#[test]
fn t1_iq1_dense_qmv_and_gemm_match_exact_and_repeat() -> Result<()> {
    let n = 71;
    for fmt in [GgufFormat::IQ1S, GgufFormat::IQ1M] {
        for k in [256, 512] {
            let raw = iq1_blocks(fmt, n * k / 256, 0x7121);
            let gpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu)?;
            let cpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu)?;
            let weights = cpu.try_dequantize(Dtype::F32)?.to_vec()?;
            for (dt, abs, rel, qmv_tol) in [
                (Dtype::F32, 1e-2, 5e-3, 2e-5),
                (Dtype::F16, 1e-2, 5e-3, 2e-3),
                (Dtype::BF16, 3e-2, 2.5e-2, 1.6e-2),
            ] {
                for m in [1, 4, 8, 17, 32, 65] {
                    let vals: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.071 + 0.3).cos() * 0.5).collect();
                    let xg = Array::from_slice(&vals, &[m, k], Device::Gpu)?.try_astype(dt)?;
                    let xc = Array::from_slice(&vals, &[m, k], Device::Cpu)?.try_astype(dt)?;
                    let exact = xg.try_gguf_matmul(&gpu)?;
                    assert_eq!(exact.to_bits()?, xc.try_gguf_matmul(&cpu)?.to_bits()?);
                    assert_eq!(exact.to_bits()?, xc.try_fast_gguf_matmul(&cpu)?.to_bits()?, "CPU Exact fallback");

                    let fast = xg.try_fast_gguf_matmul(&gpu)?;
                    assert_eq!(fast.to_bits()?, xg.try_fast_gguf_matmul(&gpu)?.to_bits()?, "Fast repeatability");
                    let got = fast.try_astype(Dtype::F32)?.to_vec()?;
                    let want = exact.try_astype(Dtype::F32)?.to_vec()?;
                    let label = format!("{fmt:?} {dt:?} M={m} K={k}");
                    check_close(&got, &want, abs, rel, &label);
                    if m <= 4 {
                        let x = xc.try_astype(Dtype::F32)?.to_vec()?;
                        for (r, row) in x.chunks_exact(k).enumerate() {
                            for (c, w) in weights.chunks_exact(k).enumerate() {
                                let scale = row.iter().zip(w).map(|(x, w)| (x * w).abs()).sum::<f32>().max(1e-3);
                                let i = r * n + c;
                                assert!((got[i] - want[i]).abs() <= qmv_tol * scale, "{label} QMV at ({r}, {c})");
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_iq1_tile_narrows_after_large_word_scale() -> Result<()> {
    let zero_grid = IQ1S_GRID.iter().position(|&g| g == 0x5555).unwrap() as u16;
    let hi = zero_grid >> 8;
    let mut x = vec![0.0; 16 * 256];
    for (row, vals) in x.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        vals[row] = 1.0;
    }
    let x = Array::from_slice(&x, &[16, 256], Device::Gpu)?;
    for fmt in [GgufFormat::IQ1S, GgufFormat::IQ1M] {
        let mut block = vec![0; fmt.block_bytes()];
        if fmt == GgufFormat::IQ1S {
            block[2..34].fill(zero_grid as u8);
            for header in block[34..].as_chunks_mut::<2>().0 {
                header.copy_from_slice(&(0x7000 | (hi * 0x249)).to_le_bytes());
            }
        } else {
            block[..32].fill(zero_grid as u8);
            block[32..48].fill((hi * 0x11) as u8);
            block[48..].fill(0xff);
        }
        // s = 7, g = 0, delta = +1/8. The word scale exceeds the half range.
        set_iq1_scale(fmt, &mut block, 0x7015);
        let w = GgufWeight::from_blocks(&block, fmt, &[1, 256], Device::Gpu)?;
        let weight = 15675.0f32;
        assert_eq!(x.try_gguf_matmul(&w)?.to_bits()?, vec![weight.to_bits(); 16]);
        let expected = if kernels::Context::new()?.caps.simdgroup_f16_f32 {
            f16_to_f32(f32_to_f16(weight))
        } else {
            weight
        };
        assert_eq!(x.try_fast_gguf_matmul(&w)?.to_bits()?, vec![expected.to_bits(); 16], "{fmt:?}");
    }
    Ok(())
}
