use super::{Array, DTYPES, Device, Dtype, GgufFormat, GgufWeight, Result};
#[path = "../support/cuda_quant.rs"]
mod fixtures;

#[test]
fn admitted_formats_match_reference() -> Result<()> {
    for fmt in fixtures::FORMATS {
        let (n, k) = if fmt == GgufFormat::NVFP4 {
            (3, 128)
        } else {
            (3, 512)
        };
        let g = fixtures::weights(Device::Gpu, fmt, &[n, k], true)?;
        let c = fixtures::weights(Device::Cpu, fmt, &[n, k], true)?;
        for dt in DTYPES {
            let want = c.try_dequantize(dt)?.to_bits()?;
            let got = g.try_dequantize(dt)?.to_bits()?;
            assert_eq!(got, want, "{fmt:?} {dt:?} odd block / scales");
        }
    }
    for fmt in GgufFormat::ALL
        .into_iter()
        .filter(|fmt| !fixtures::FORMATS.contains(fmt))
    {
        let k = fmt.block_elems();
        let raw = vec![0; fmt.block_bytes()];
        let w = GgufWeight::from_blocks(&raw, fmt, &[1, k], Device::Gpu)?;
        let x = Array::from_slice(&vec![1.0; k], &[1, k], Device::Gpu)?;
        let expected = format!("CUDA T2 quant kernel unavailable for format {}", fmt.name());
        for op in [w.try_dequantize(Dtype::F32)?, x.try_gguf_matmul(&w)?] {
            let err = op.to_bits().unwrap_err();
            assert!(matches!(err, rustymetal::Error::Unsupported(message) if message == expected));
        }
    }
    Ok(())
}
