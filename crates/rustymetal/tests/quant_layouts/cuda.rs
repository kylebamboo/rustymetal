use rustymetal::{Array, Device, Dtype, GgufFormat, Result};
#[path = "../support/cuda_quant.rs"]
mod fixtures;

fn values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 29 % 31) as f32 - 15.0) / 31.0)
        .collect()
}

#[test]
fn exact_quant_layouts_and_transpose() -> Result<()> {
    const K: usize = 512;
    const N: usize = 33;
    for fmt in fixtures::FORMATS {
        let w = fixtures::weights(Device::Gpu, fmt, &[N, K], false)?;
        let wc = fixtures::weights(Device::Cpu, fmt, &[N, K], false)?;
        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for m in [1, 3, 17, 193] {
                let compare = |transpose| -> Result<()> {
                    let in_dim = if transpose { N } else { K };
                    let data = values(m * in_dim);
                    let g =
                        Array::from_slice(&data, &[m, in_dim], Device::Gpu)?.try_astype(dtype)?;
                    let c =
                        Array::from_slice(&data, &[m, in_dim], Device::Cpu)?.try_astype(dtype)?;
                    let (want, got) = if transpose {
                        (
                            c.try_gguf_matmul_t_weight(&wc)?,
                            g.try_gguf_matmul_t_weight(&w)?,
                        )
                    } else {
                        (c.try_gguf_matmul(&wc)?, g.try_gguf_matmul(&w)?)
                    };
                    assert_eq!(
                        got.to_bits()?,
                        want.to_bits()?,
                        "{fmt:?} {dtype:?} m={m} transpose={transpose}"
                    );
                    Ok(())
                };
                compare(false)?;
                compare(true)?;
            }
        }
    }

    let m = 513; // Q6_K stages F32 weights above 512 rows.
    let data = values(m * K);
    let g = Array::from_slice(&data, &[m, K], Device::Gpu)?;
    let c = Array::from_slice(&data, &[m, K], Device::Cpu)?;
    let w = fixtures::weights(Device::Gpu, GgufFormat::Q6K, &[N, K], false)?;
    let wc = fixtures::weights(Device::Cpu, GgufFormat::Q6K, &[N, K], false)?;
    assert_eq!(
        g.try_gguf_matmul(&w)?.to_bits()?,
        c.try_gguf_matmul(&wc)?.to_bits()?
    );
    Ok(())
}

#[test]
fn exact_gathered_quant_layouts_and_transpose() -> Result<()> {
    const K: usize = 512;
    const N: usize = 33;
    for fmt in fixtures::FORMATS {
        let w = fixtures::weights(Device::Gpu, fmt, &[2, N, K], false)?;
        let wc = fixtures::weights(Device::Cpu, fmt, &[2, N, K], false)?;
        for (rows, transpose) in [
            (3, false),
            (33, false),
            (513, false),
            (17, true),
            (513, true),
        ] {
            let in_dim = if transpose { N } else { K };
            let data = values(rows * in_dim);
            let choices: Vec<u32> = (0..rows as u32).map(|r| r % 3).collect();
            let idx = Array::from_indices(&choices, &[rows, 1], Device::Gpu)?;
            let idxc = Array::from_indices(&choices, &[rows, 1], Device::Cpu)?;
            let x = Array::from_slice(&data, &[rows, 1, in_dim], Device::Gpu)?
                .try_astype(Dtype::BF16)?;
            let xc = Array::from_slice(&data, &[rows, 1, in_dim], Device::Cpu)?
                .try_astype(Dtype::BF16)?;
            let (got, want) = if transpose {
                (
                    x.try_gather_gguf_matmul_t(&idx, &w)?,
                    xc.try_gather_gguf_matmul_t(&idxc, &wc)?,
                )
            } else {
                (
                    x.try_gather_gguf_matmul(&idx, &w)?,
                    xc.try_gather_gguf_matmul(&idxc, &wc)?,
                )
            };
            assert_eq!(
                got.to_bits()?,
                want.to_bits()?,
                "{fmt:?} rows={rows} transpose={transpose}"
            );
        }
    }
    Ok(())
}
