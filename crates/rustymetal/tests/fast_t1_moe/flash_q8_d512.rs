use super::check_close;
use rustymetal::{Array, AttnMask, Device, Dtype, kvcache::KvQuant};

#[test]
fn t1_flash_decode_q8_d512_reflection() {
    let ctx = ::kernels::Context::new().unwrap();
    let lib = ctx.compile_domain_for("t1_attn_flash_decode_q8_d512_bf16").unwrap();
    let mut spilling = Vec::new();
    for dtype in ["bf16", "f16", "f32"] {
        let name = format!("t1_attn_flash_decode_q8_d512_{dtype}");
        let func = lib.function(&name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
        let pso = ctx.device.new_compute_pipeline(&func).unwrap();
        let sram = pso.static_threadgroup_memory_length();
        let max_threads = pso.max_total_threads_per_threadgroup();
        let width = pso.thread_execution_width();
        let bits = u8::from(flags.register_spill) | (u8::from(flags.thread_invariant_register_spill) << 4);
        println!("{name}: {bits:#04x}, {flags:?}, SRAM={sram}, max_threads={max_threads}, width={width}");
        if flags.register_spill {
            spilling.push(name.clone());
        }
        assert!(sram <= 16_384, "{name}: static SRAM exceeds 16384 bytes");
        assert!(max_threads >= 128, "{name}: requires 128 threads per threadgroup");
        assert_eq!(width, 32, "{name}: requires 32 lanes per simdgroup");
    }
    assert!(spilling.is_empty(), "attention decode: ordinary register spill remains in {spilling:?}");
}

fn flash_q8_padded(
    shape: [usize; 3], dtype: Dtype, start: usize, seed: usize, poison_last: bool,
) -> rustymetal::Result<Array> {
    use reference::fp::{f32_to_bf16, f32_to_f16};

    let [b, hkv, tk] = shape;
    let cap = tk + 4;
    let words = KvQuant::Q8.row_words(512, dtype);
    let mut packed = vec![0u32; b * hkv * cap * words];
    for (i, row) in packed.chunks_exact_mut(words).enumerate() {
        for (j, w) in row[..128].iter_mut().enumerate() {
            *w = u32::from_le_bytes(std::array::from_fn(|byte| ((i * 31 + seed + j * 17 + byte * 59) % 251) as u8));
        }
        for g in 0..8 {
            let scale = if poison_last && i % cap == start + tk - 1 { f32::NAN } else { (1 + (i + g) % 3) as f32 / 512.0 };
            let bias = (g as f32 - 4.0) / 16.0;
            match dtype {
                Dtype::F32 => {
                    row[128 + 2 * g] = scale.to_bits();
                    row[129 + 2 * g] = bias.to_bits();
                }
                Dtype::F16 => row[128 + g] = u32::from(f32_to_f16(scale)) | (u32::from(f32_to_f16(bias)) << 16),
                Dtype::BF16 => row[128 + g] = u32::from(f32_to_bf16(scale)) | (u32::from(f32_to_bf16(bias)) << 16),
                _ => unreachable!(),
            }
        }
    }
    Array::from_indices(&packed, &[b, hkv, cap, words], Device::Gpu)?.try_slice(2, start, start + tk)
}

#[test]
fn t1_flash_decode_q8_d512_boundary_matrix() -> rustymetal::Result<()> {
    // The dispatch counter includes every GPU evaluation in the process.
    const CHILD: &str = "RUSTYMETAL_TEST_FLASH_Q8_D512_BOUNDARY_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return check_flash_q8_d512_boundaries();
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "flash_q8_d512::t1_flash_decode_q8_d512_boundary_matrix"])
        .env(CHILD, "1").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    Ok(())
}

fn check_flash_q8_d512_boundaries() -> rustymetal::Result<()> {
    use rustymetal::{T1Thresholds, T1ThresholdsGuard};

    assert_eq!(KvQuant::Q8.affine_params(), Some((8, 64)));
    let _thresholds = T1ThresholdsGuard::new(T1Thresholds::DEFAULT)?;
    for (dt, tol, nan) in [
        (Dtype::F32, 3e-3, 0x7fc0_0000),
        (Dtype::F16, 6e-3, 0x7e00),
        (Dtype::BF16, 2e-2, 0x7fc0),
    ] {
        // 16 query rows split at Tk=32 and 17 rows split at Tk=128. Tk=33
        // and Tk=127 also exercise split tails that do not fill a simdgroup wave.
        for (b, h, hkv, tq, tk, full_dispatches) in [
            (1, 4, 1, 4, 31, Some(1)), (1, 4, 1, 4, 32, Some(2)), (1, 4, 1, 4, 33, Some(2)), (1, 4, 1, 4, 127, Some(2)),
            (2, 2, 2, 1, 33, None), (2, 4, 1, 15, 128, None), (1, 17, 1, 1, 127, Some(1)), (1, 17, 1, 1, 128, Some(2)),
        ] {
            let n = b * h * tq * 512;
            let qv: Vec<f32> = (0..=n).map(|i| ((i * 131 % 251) as f32 - 125.0) / 256.0).collect();
            let q = Array::from_slice(&qv, &[n + 1], Device::Gpu)?.try_astype(dt)?
                .try_slice(0, 1, n + 1)?.try_reshape(&[b, h, tq, 512])?;
            let k = flash_q8_padded([b, hkv, tk], dt, 1, 7, false)?;
            let v = flash_q8_padded([b, hkv, tk], dt, 3, 19, false)?;
            assert_eq!((q.offset(), k.offset(), v.offset()), (1, k.shape()[3], 3 * k.shape()[3]));
            assert_eq!(k.strides()[1] as usize, (tk + 4) * k.shape()[3]);
            rustymetal::eval(&[&q, &k, &v])?;
            let kd = Array::try_kv_dequantize(&k, 512, KvQuant::Q8, dt)?;
            let vd = Array::try_kv_dequantize(&v, 512, KvQuant::Q8, dt)?;
            let causal = |window| AttnMask::Causal { offset: (tk - tq) as u32, window };
            for mask in [AttnMask::None, causal(0), causal(1), causal(35), AttnMask::Causal { offset: tk as u32 + 1, window: 1 }] {
                let run = || Array::try_fast_flash_attention_q8(&q, &k, &v, 0.0625, mask);
                let got = run()?;
                let before = rustymetal::alloc::dispatches();
                let bits = got.to_bits()?;
                let label = format!("D512 {dt:?} B={b} H={h} Hkv={hkv} Tq={tq} Tk={tk} {mask:?}");
                if let (AttnMask::None, Some(expected)) = (mask, full_dispatches) {
                    assert_eq!(rustymetal::alloc::dispatches() - before, expected, "{label}: dispatch count");
                }
                assert_eq!(bits, run()?.to_bits()?, "{label}: repeated decode differs");
                if matches!(mask, AttnMask::Causal { offset, .. } if offset > tk as u32) {
                    assert!(bits.iter().all(|&x| x == nan), "{label}: expected canonical NaNs");
                } else {
                    let exact = Array::try_attention(&q, &kd, &vd, 0.0625, mask)?;
                    check_close(&got.to_vec()?, &exact.to_vec()?, tol, tol, &label);
                }
            }
            // The final key is visible only to the last query. Lower query rows
            // must retain every clean output bit with NaN metadata in K or V.
            let clean = Array::try_fast_flash_attention_q8(&q, &k, &v, 0.0625, causal(0))?.to_bits()?;
            let bad_k = flash_q8_padded([b, hkv, tk], dt, 1, 7, true)?;
            let bad_v = flash_q8_padded([b, hkv, tk], dt, 3, 19, true)?;
            for (keys, values) in [(&bad_k, &v), (&k, &bad_v)] {
                let full = Array::try_fast_flash_attention_q8(&q, keys, values, 0.0625, causal(0))?;
                let bits = full.to_bits()?;
                let floats = full.to_vec()?;
                for (i, row) in bits.as_chunks::<512>().0.iter().enumerate() {
                    let start = i * 512;
                    if i % tq == tq - 1 {
                        assert!(floats[start..start + 512].iter().all(|x| x.is_nan()), "{dt:?}, Tk={tk}: visible NaN");
                    } else {
                        assert_eq!(row, &clean[start..start + 512], "{dt:?}, Tk={tk}: masked NaN");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_flash_decode_q8_d512_fuses_affine_value() -> rustymetal::Result<()> {
    let q = Array::from_slice(&[0.0; 512], &[1, 1, 1, 512], Device::Gpu)?;
    let words = KvQuant::Q8.row_words(512, Dtype::F32);
    let k = Array::from_indices(&vec![0; words], &[1, 1, 1, words], Device::Gpu)?;
    let mut packed = vec![0x0303_0303; words];
    for metadata in packed[128..].as_chunks_mut::<2>().0 {
        *metadata = [0x3f80_0001, (-3.0f32).to_bits()];
    }
    let v = Array::from_indices(&packed, &[1, 1, 1, words], Device::Gpu)?;
    let out = Array::try_fast_flash_attention_q8(&q, &k, &v, 1.0, AttnMask::None)?;
    // A single visible key returns its dequantized value (0x35000000 with separate rounding).
    assert_eq!(out.to_bits()?, vec![0x34c0_0000; 512]);
    Ok(())
}
