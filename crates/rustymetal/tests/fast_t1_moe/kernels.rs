use super::*;
use rustymetal::{Error, kvcache::KvQuant};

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
        .args(["--exact", "kernels::t1_flash_decode_q8_d512_boundary_matrix"])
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

#[test]
fn t1_gguf_qmv_and_moe_qmv_act_match_t2_exact() {
    let (e, n, k, slots) = (4usize, 71usize, 256usize, 2usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.123).sin() * 0.6).collect();
    let e_gate_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.097).sin() * 0.5).collect();
    let e_up_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.131).cos() * 0.5).collect();

    for (fmt, ty) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
    ] {
        let raw_w = rustymetal::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
        let w = GgufWeight::from_blocks(&raw_w, fmt, &[n, k], Device::Gpu).unwrap();

        for (m, dt, abs_tol, rel_tol) in [
            (1usize, Dtype::F32, 1e-4, 1e-4),
            (4usize, Dtype::F32, 1e-4, 1e-4),
            (7usize, Dtype::F16, 4e-3, 4e-3),
            (1usize, Dtype::BF16, 2e-2, 2e-2),
        ] {
            let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.047).cos() * 0.5).collect();
            let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let fast = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("T1 QMV {fmt:?} {dt:?} M={m}"));
        }

        let raw_g = rustymetal::gguf_quantize::encode(ty, &e_gate_f32, k, 1, None).unwrap();
        let raw_u = rustymetal::gguf_quantize::encode(ty, &e_up_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw_g, fmt, &[e, n, k], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&raw_u, fmt, &[e, n, k], Device::Gpu).unwrap();

        let x_vals: Vec<f32> = (0..slots * k).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
        let idx_vals = vec![2u32, e as u32 + 1]; // slot 1 out-of-bounds -> NaN
        let x = Array::from_slice(&x_vals, &[1, slots, k], Device::Gpu).unwrap();
        let idx = Array::from_indices(&idx_vals, &[1, slots], Device::Gpu).unwrap();

        let fast_mv = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        let exact_mv = x.try_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        check_close(&fast_mv, &exact_mv, 1e-4, 1e-4, &format!("T1 MoE QMV {fmt:?}"));

        let fast_swi = x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().to_vec().unwrap();
        let exact_swi = x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().to_vec().unwrap();
        check_close(&fast_swi, &exact_swi, 1e-3, 1e-3, &format!("T1 MoE QMV SwiGLU {fmt:?}"));

        let fast_geg = x.try_gather_gguf_geglu(&idx, &wg, &wu, rustymetal::MatmulImpl::Fast).unwrap().to_vec().unwrap();
        let exact_geg = x.try_gather_gguf_geglu(&idx, &wg, &wu, rustymetal::MatmulImpl::Exact).unwrap().to_vec().unwrap();
        check_close(&fast_geg, &exact_geg, 1e-3, 1e-3, &format!("T1 MoE QMV GeGLU {fmt:?}"));

        // Dense fused [gate; up] + SwiGLU / GeGLU (Phase 1D)
        let gu_f32: Vec<f32> = w_f32.iter().chain(w_f32.iter().rev()).copied().collect();
        let raw_gu = rustymetal::gguf_quantize::encode(ty, &gu_f32, k, 1, None).unwrap();
        let w_gu = GgufWeight::from_blocks(&raw_gu, fmt, &[2 * n, k], Device::Gpu).unwrap();
        let x1_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.043).sin() * 0.5).collect();
        let x1 = Array::from_slice(&x1_vals, &[1, 1, k], Device::Gpu).unwrap();
        let gu_exact = x1.try_gguf_matmul(&w_gu).unwrap();
        let g_ex = gu_exact.try_slice(-1, 0, n).unwrap();
        let u_ex = gu_exact.try_slice(-1, n, 2 * n).unwrap();

        let fast_d_swi = x1.try_fast_gguf_act(&w_gu, false).unwrap().to_vec().unwrap();
        let exact_d_swi = Array::try_swiglu(&g_ex, &u_ex).unwrap().to_vec().unwrap();
        check_close(&fast_d_swi, &exact_d_swi, 1e-3, 1e-3, &format!("T1 Dense QMV SwiGLU {fmt:?}"));

        let fast_d_geg = x1.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
        let exact_d_geg = rustymetal::gemma4::geglu(&g_ex, &u_ex).unwrap().to_vec().unwrap();
        check_close(&fast_d_geg, &exact_d_geg, 1e-3, 1e-3, &format!("T1 Dense QMV GeGLU {fmt:?}"));

        // Multi-row fused `t1_gguf_mm16_act` (M = 7 partial tile and M = 16 full tile)
        for m_rows in [7usize, 16usize, 20usize] {
            let xm_vals: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
            let xm = Array::from_slice(&xm_vals, &[1, m_rows, k], Device::Gpu).unwrap();
            let gum_exact = xm.try_gguf_matmul(&w_gu).unwrap();
            let gm_ex = gum_exact.try_slice(-1, 0, n).unwrap();
            let um_ex = gum_exact.try_slice(-1, n, 2 * n).unwrap();
            let fast_m_swi = xm.try_fast_gguf_act(&w_gu, false).unwrap().to_vec().unwrap();
            let exact_m_swi = Array::try_swiglu(&gm_ex, &um_ex).unwrap().to_vec().unwrap();
            check_close(&fast_m_swi, &exact_m_swi, 1e-2, 1e-2, &format!("T1 MM16 Act SwiGLU M={m_rows} {fmt:?}"));
            let fast_m_geg = xm.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
            let exact_m_geg = rustymetal::gemma4::geglu(&gm_ex, &um_ex).unwrap().to_vec().unwrap();
            check_close(&fast_m_geg, &exact_m_geg, 1e-2, 1e-2, &format!("T1 MM16 Act GeGLU M={m_rows} {fmt:?}"));
            if m_rows == 16 {
                let gum_t1 = xm.try_fast_gguf_matmul(&w_gu).unwrap();
                let gm_t1 = gum_t1.try_slice(-1, 0, n).unwrap();
                let um_t1 = gum_t1.try_slice(-1, n, 2 * n).unwrap();
                let unfused_swi = Array::try_swiglu(&gm_t1, &um_t1).unwrap().to_vec().unwrap();
                check_close(&fast_m_swi, &unfused_swi, 1e-4, 1e-4, &format!("T1 MM16 Act vs unfused MM16 SwiGLU {fmt:?}"));
                let unfused_geg = rustymetal::gemma4::geglu(&gm_t1, &um_t1).unwrap().to_vec().unwrap();
                check_close(&fast_m_geg, &unfused_geg, 1e-4, 1e-4, &format!("T1 MM16 Act vs unfused MM16 GeGLU {fmt:?}"));
            }
        }

        // Regression test: large |g| (> 10.67 -> inner > 44.36) must never NaN under MathMode::Fast
        // fast::tanh (Gemma 4 26B long-context GeGLU overflow regression).
        let x_big_vals = vec![50.0f32; k];
        let x_big1 = Array::from_slice(&x_big_vals, &[1, 1, k], Device::Gpu).unwrap();
        let big_d_geg = x_big1.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
        let big_gu = x_big1.try_gguf_matmul(&w_gu).unwrap();
        let big_d_exact = rustymetal::gemma4::geglu(
            &big_gu.try_slice(-1, 0, n).unwrap(),
            &big_gu.try_slice(-1, n, 2 * n).unwrap(),
        )
        .unwrap()
        .to_vec()
        .unwrap();
        check_close(&big_d_geg, &big_d_exact, 1e-1, 1e-3, &format!("T1 Dense QMV GeGLU large-g {fmt:?}"));

        let x_big_moe = Array::from_slice(&vec![50.0f32; slots * k], &[1, slots, k], Device::Gpu).unwrap();
        let idx_valid = Array::from_indices(&[0u32, 2u32], &[1, slots], Device::Gpu).unwrap();
        let big_m_geg = x_big_moe
            .try_gather_gguf_geglu(&idx_valid, &wg, &wu, rustymetal::MatmulImpl::Fast)
            .unwrap()
            .to_vec()
            .unwrap();
        let big_m_exact = x_big_moe
            .try_gather_gguf_geglu(&idx_valid, &wg, &wu, rustymetal::MatmulImpl::Exact)
            .unwrap()
            .to_vec()
            .unwrap();
        check_close(&big_m_geg, &big_m_exact, 1e-1, 1e-3, &format!("T1 MoE QMV GeGLU large-g {fmt:?}"));
    }
}

#[test]
fn t1_flash_decode_dense_and_q8_kv_match_exact() {
    let (b, h, hkv, tk) = (1usize, 8usize, 2usize, 512usize);
    for d in [64usize, 128usize, 256usize, 512usize] {
        let scale = (d as f32).recip().sqrt();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.1).cos() * 0.6).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.6).collect();
        let q_vals: Vec<f32> = (0..b * h * d).map(|i| ((i as f32) * 0.037).sin() * 0.6).collect();
        let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 3e-3, 3e-3),
            (Dtype::F16, 6e-3, 6e-3),
            (Dtype::BF16, 2e-2, 2e-2),
        ] {
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let q = Array::from_slice(&q_vals, &[b, h, 1, d], Device::Gpu).unwrap().try_astype(dt).unwrap();

            // 1. Dense KV: T1 FlashDecoding vs T2 exact
            let fast_dense = Array::try_fast_flash_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact_dense = Array::try_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_dense, &exact_dense, abs_tol, rel_tol, &format!("T1 Dense FlashDecode D={d} {dt:?}"));

            // 2. Packed Q8 KV: T1 FlashDecoding directly over U32 Q8 rows vs dequantized exact
            let k_q8 = k.try_kv_quantize(KvQuant::Q8).unwrap();
            let v_q8 = v.try_kv_quantize(KvQuant::Q8).unwrap();
            let fast_q8 = Array::try_fast_flash_attention_q8(&q, &k_q8, &v_q8, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let k_deq = Array::try_kv_dequantize(&k_q8, d, KvQuant::Q8, dt).unwrap();
            let v_deq = Array::try_kv_dequantize(&v_q8, d, KvQuant::Q8, dt).unwrap();
            let exact_q8 = Array::try_attention(&q, &k_deq, &v_deq, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_q8, &exact_q8, abs_tol, rel_tol, &format!("T1 Q8 FlashDecode D={d} {dt:?}"));
        }
    }
    // Split-K NaN propagation: a NaN key in a later split must not be skipped by flash_decode_reduce.
    {
        let (b, h, hkv, tk, d) = (1usize, 4usize, 1usize, 320usize, 128usize);
        let q = Array::from_slice(&vec![0.25f32; b * h * d], &[b, h, 1, d], Device::Gpu).unwrap();
        let mut kv = vec![0.1f32; b * hkv * tk * d];
        kv[200 * d] = f32::NAN;
        let k = Array::from_slice(&kv, &[b, hkv, tk, d], Device::Gpu).unwrap();
        let v = Array::from_slice(&vec![0.2f32; b * hkv * tk * d], &[b, hkv, tk, d], Device::Gpu).unwrap();
        let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };
        let out = Array::try_fast_flash_attention(&q, &k, &v, 0.125, mask).unwrap().to_vec().unwrap();
        assert!(out.iter().all(|x| x.is_nan()), "Split-K FlashDecode must propagate NaN from any split");
    }
}

#[test]
fn t1_flash_decode_q8_rejects_non_float_q_and_causal_u32_overflow() {
    let (b, h, hkv, tk, d) = (1usize, 4usize, 1usize, 16usize, 64usize);
    let scale = (d as f32).recip().sqrt();
    let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.1).cos() * 0.5).collect();
    let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.5).collect();
    let k_q8 = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu)
        .unwrap()
        .try_kv_quantize(KvQuant::Q8)
        .unwrap();
    let v_q8 = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu)
        .unwrap()
        .try_kv_quantize(KvQuant::Q8)
        .unwrap();

    // 1. Non-float Q (Dtype::U32) fails upfront with Error::Unsupported before row_words.
    let q_u32 = Array::from_indices(&vec![0u32; b * h * d], &[b, h, 1, d], Device::Gpu).unwrap();
    let err = Array::try_fast_flash_attention_q8(&q_u32, &k_q8, &v_q8, scale, AttnMask::None).unwrap_err();
    match err {
        Error::Unsupported(msg) => {
            assert!(
                msg.contains("fast Q8 flash decode on a U32 array"),
                "unexpected U32 error message: {msg}"
            );
        }
        other => panic!("expected Error::Unsupported for U32 Q, got {other:?}"),
    }

    // 2. Causal u32 overflow: offset = u32::MAX (tq = 1) and offset = u32::MAX - 1 (tq = 2).
    let q1_vals: Vec<f32> = (0..b * h * d).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
    let q1 = Array::from_slice(&q1_vals, &[b, h, 1, d], Device::Gpu).unwrap();
    let expected_words = KvQuant::Q8.row_words(d, Dtype::F32);
    let short_k = k_q8.try_slice(3, 0, expected_words - 1).unwrap();
    let short_v = v_q8.try_slice(3, 0, expected_words - 1).unwrap();
    assert!(matches!(Array::try_fast_flash_attention_q8(&q1, &short_k, &short_v, scale, AttnMask::None),
        Err(Error::InvalidArgument(msg)) if msg == format!("fast Q8 flash decode row_words {} != expected {expected_words}", expected_words - 1)));
    let q16 = Array::from_slice(&vec![0.0; b * h * 16 * d], &[b, h, 16, d], Device::Gpu).unwrap();
    assert!(matches!(Array::try_fast_flash_attention_q8(&q16, &k_q8, &v_q8, scale, AttnMask::None),
        Err(Error::InvalidArgument(msg)) if msg == "fast Q8 flash decode requires Tq <= 15"));

    let err_max = Array::try_fast_flash_attention_q8(
        &q1,
        &k_q8,
        &v_q8,
        scale,
        AttnMask::Causal { offset: u32::MAX, window: 0 },
    )
    .unwrap_err();
    match err_max {
        Error::InvalidArgument(msg) => {
            assert_eq!(msg, format!("fast Q8 flash decode mask offset {} + Tq 1 exceeds 2^32-1", u32::MAX));
        }
        other => panic!("expected Error::InvalidArgument for offset=u32::MAX, got {other:?}"),
    }

    let q2_vals: Vec<f32> = (0..b * h * 2 * d).map(|i| ((i as f32) * 0.041).cos() * 0.5).collect();
    let q2 = Array::from_slice(&q2_vals, &[b, h, 2, d], Device::Gpu).unwrap();
    let err_tq2 = Array::try_fast_flash_attention_q8(
        &q2,
        &k_q8,
        &v_q8,
        scale,
        AttnMask::Causal { offset: u32::MAX - 1, window: 0 },
    )
    .unwrap_err();
    match err_tq2 {
        Error::InvalidArgument(msg) => {
            assert!(msg.contains("exceeds 2^32-1"), "unexpected overflow error (tq=2): {msg}");
        }
        other => panic!("expected Error::InvalidArgument for offset=u32::MAX-1, tq=2, got {other:?}"),
    }

    // 3. Both ends of the headroom band fit u32 but are unsupported by T1.
    let t1_limit = u32::MAX - 1024;
    for endpoint in [t1_limit + 1, u32::MAX] {
        let err = Array::try_fast_flash_attention_q8(
            &q1,
            &k_q8,
            &v_q8,
            scale,
            AttnMask::Causal { offset: endpoint - 1, window: 0 },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(msg)
            if msg == format!("attention logical endpoint {endpoint} exceeds T1 limit {t1_limit}")));
    }

    // 4. At the T1 limit, every stored row is visible and the output matches AttnMask::None.
    let boundary = Array::try_fast_flash_attention_q8(
        &q1,
        &k_q8,
        &v_q8,
        scale,
        AttnMask::Causal { offset: t1_limit - 1, window: 0 },
    )
    .unwrap()
    .to_vec()
    .unwrap();
    let unmasked = Array::try_fast_flash_attention_q8(&q1, &k_q8, &v_q8, scale, AttnMask::None)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(boundary.len(), b * h * d);
    assert!(boundary.iter().all(|v| v.is_finite()), "T1 endpoint limit produced non-finite output");
    check_close(&boundary, &unmasked, 1e-6, 1e-6, "T1 Q8 FlashDecode at the T1 endpoint limit");
}

#[test]
fn t1_bucketed_act_epilogue_has_zero_lane_register_spills() -> rustymetal::Result<()> {
    let ctx = ::kernels::Context::new()?;
    let names = [
        "t1_moe_gguf_bucket_qmv_act_iq2_xs_f16",
        "t1_moe_gguf_bucket_qmv_act_iq3_s_f16",
        "t1_moe_gguf_bucket_qmv_act_iq3_xxs_f16",
        "t1_moe_gguf_bucket_qmv_act_ptq1_0_f32",
        "t1_moe_gguf_bucket_qmv_act_q2_0_f32",
    ];
    let lib = ctx.compile_domain_for(names[0])?;
    for name in names {
        let func = lib.function(name)?;
        let flags = ctx.device.compute_pipeline_spill_flags(&func)?;
        assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
        let pso = ctx.device.new_compute_pipeline(&func)?;
        assert_eq!(pso.static_threadgroup_memory_length(), 0, "{name}: static SRAM");
    }
    Ok(())
}

/// Sparse-batch bucketed T1 MoE GGUF QMV (`rows = 128` across `E = 64` experts, `33 <= 128 <= E*4`):
/// verifies `t1_moe_gguf_bucket_qmv_act` (SwiGLU + GeGLU) and `t1_moe_gguf_bucket_qmv` (`down`)
/// match T2 Exact across GGUF formats and produce `NaN` on out-of-bounds expert indices.
#[test]
fn t1_moe_gguf_bucket_qmv_and_act_match_t2_exact() {
    use rustymetal::{T1Thresholds, T1ThresholdsGuard};

    let _thresholds = T1ThresholdsGuard::new(T1Thresholds {
        t1_moe_mm_min_rows: 16,
        ..T1Thresholds::DEFAULT
    }).unwrap();
    let (e, t, kk, n, k) = (64usize, 16usize, 8usize, 64usize, 256usize);
    let x_f32: Vec<f32> = (0..t * kk * k).map(|i| ((i as f32) * 0.053).cos() * 0.25).collect();
    let idx_u32: Vec<u32> = (0..t * kk)
        .map(|i| if i == 5 { e as u32 + 3 } else { ((i * 7 + (i / 11) * 3) % e) as u32 })
        .collect();
    let idx = Array::from_indices(&idx_u32, &[t, kk], Device::Gpu).unwrap();
    let wg_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.137).sin() * 0.25).collect();
    let wu_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.091).cos() * 0.25).collect();

    for (fmt, ty) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
    ] {
        let raw_g = rustymetal::gguf_quantize::encode(ty, &wg_f32, k, 1, None).unwrap();
        let raw_u = rustymetal::gguf_quantize::encode(ty, &wu_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw_g, fmt, &[e, n, k], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&raw_u, fmt, &[e, n, k], Device::Gpu).unwrap();
        for dt in [Dtype::F32, Dtype::BF16] {
            let x = Array::from_slice(&x_f32, &[t, kk, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let (abs_tol, rel_tol) = if dt == Dtype::F32 { (2e-2, 1e-2) } else { (6e-2, 3e-2) };

            let y_fast = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let y_exact = x.try_gather_gguf_matmul(&idx, &wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            for c in 0..n {
                assert!(y_fast[5 * n + c].is_nan(), "expected NaN for OOB expert in bucket_qmv {fmt:?}");
            }
            let (mut vf, mut ve) = (Vec::new(), Vec::new());
            for row in 0..t * kk {
                if row == 5 { continue; }
                vf.extend_from_slice(&y_fast[row * n..(row + 1) * n]);
                ve.extend_from_slice(&y_exact[row * n..(row + 1) * n]);
            }
            check_close(&vf, &ve, abs_tol, rel_tol, &format!("T1 bucket_qmv {fmt:?} {dt:?}"));

            // Fused SwiGLU (`try_fast_gather_gguf_swiglu`) vs T2 Exact
            let s_fast = x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let s_exact = x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let (mut sf, mut se) = (Vec::new(), Vec::new());
            for row in 0..t * kk {
                if row == 5 {
                    assert!(s_fast[row * n].is_nan(), "expected NaN for OOB expert in bucket_qmv_act {fmt:?}");
                    continue;
                }
                sf.extend_from_slice(&s_fast[row * n..(row + 1) * n]);
                se.extend_from_slice(&s_exact[row * n..(row + 1) * n]);
            }
            check_close(&sf, &se, abs_tol, rel_tol, &format!("T1 bucket_qmv_act swiglu {fmt:?} {dt:?}"));
        }
    }

    // Also test the `rows == 32` (`T=4, kk=8`) boundary with odd `n = 37`, `F16`, GeGLU, and
    // shared `moe_bucket` indirect dispatch (`gate+up` slot 0 + `down` slot 1 with swapped `(n, k)`).
    let (e2, t2, kk2, n2, k2) = (32usize, 4usize, 8usize, 37usize, 128usize);
    let x2_f32: Vec<f32> = (0..t2 * kk2 * k2).map(|i| ((i as f32) * 0.041).sin() * 0.25).collect();
    // Mix bucket lengths 1, 2, 3 across experts.
    let idx2_u32: Vec<u32> = (0..t2 * kk2).map(|i| ((i * 5 + (i / 7)) % e2) as u32).collect();
    let idx2 = Array::from_indices(&idx2_u32, &[t2, kk2], Device::Gpu).unwrap();
    let wg2_f32: Vec<f32> = (0..e2 * n2 * k2).map(|i| ((i as f32) * 0.113).cos() * 0.25).collect();
    let wu2_f32: Vec<f32> = (0..e2 * n2 * k2).map(|i| ((i as f32) * 0.077).sin() * 0.25).collect();
    let wd2_f32: Vec<f32> = (0..e2 * k2 * 64).map(|i| ((i as f32) * 0.063).cos() * 0.25).collect();
    let wg2 = GgufWeight::from_blocks(
        &rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &wg2_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, n2, k2], Device::Gpu,
    ).unwrap();
    let wu2 = GgufWeight::from_blocks(
        &rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &wu2_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, n2, k2], Device::Gpu,
    ).unwrap();
    let wd2 = GgufWeight::from_blocks(
        &rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &wd2_f32, 64, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, k2, 64], Device::Gpu,
    ).unwrap();
    let x2 = Array::from_slice(&x2_f32, &[t2, kk2, k2], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let g_fast = x2.try_gather_gguf_geglu(&idx2, &wg2, &wu2, rustymetal::MatmulImpl::Fast).unwrap();
    let g_exact = x2.try_gather_gguf_geglu(&idx2, &wg2, &wu2, rustymetal::MatmulImpl::Exact).unwrap();
    check_close(
        &g_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &g_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        6e-2, 3e-2, "T1 bucket_qmv_act geglu rows=32 odd-n F16",
    );
    // Shared moe_bucket across `gate+up` (N=64, K=128) and `down` (N=128, K=64) in one eval.
    let w64_f32: Vec<f32> = (0..e2 * 64 * k2).map(|i| ((i as f32) * 0.089).sin() * 0.25).collect();
    let w64 = GgufWeight::from_blocks(
        &rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w64_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, 64, k2], Device::Gpu,
    ).unwrap();
    let h_fast = x2.try_fast_gather_gguf_swiglu(&idx2, &w64, &w64).unwrap();
    let d_fast = h_fast.try_fast_gather_gguf_matmul(&idx2, &wd2).unwrap();
    let h_exact = x2.try_gather_gguf_swiglu(&idx2, &w64, &w64).unwrap();
    let d_exact = h_exact.try_gather_gguf_matmul(&idx2, &wd2).unwrap();
    check_close(
        &d_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &d_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        6e-2, 3e-2, "T1 bucket_qmv shared moe_bucket gate_up+down rows=32 F16",
    );
}

#[test]
fn t1_gguf_mm16_splitk_matches_t2_exact_across_narrow_n_and_dtypes() {
    use rustymetal::gguf::GgmlType;
    use rustymetal::{GgufFormat, GgufWeight};

    // Narrow N=260 (Qwen4 HcMixer shape) with K=2048 (n_sb=8, divides splits=8) and K=1536
    // (n_sb=6, non-dividing splits=4 where split 3 executes 0 K-tiles); exercises partial M=9,
    // full M=16, non-collapsible batch=2 (`a_bs != m * a_rs`), and F32/BF16/F16 dtypes.
    let n = 260usize;
    for k in [2048usize, 1536usize] {
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.013).sin() * 0.4).collect();
        for (ty, fmt) in [
            (GgmlType::Q6_K, GgufFormat::Q6K),
            (GgmlType::Q4_K, GgufFormat::Q4K),
            (GgmlType::Q8_0, GgufFormat::Q8_0),
        ] {
            let raw = rustymetal::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
            let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            for (m, dt) in [(16usize, Dtype::F32), (9, Dtype::BF16), (20, Dtype::F16)] {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.019).cos() * 0.3).collect();
                let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let exact = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = if dt == Dtype::F32 { 2e-2 } else { 5e-2 };
                check_close(&fast, &exact, tol, tol, &format!("T1 MM16 SplitK {fmt:?} K={k} M={m} {dt:?}"));
            }
            // Non-collapsible batch=2 view (slice axis 1 of [2, 20, K] -> [2, 10, K]) so
            // `collapse_contiguous_batch` preserves `batch=2, m=10` and exercises `tg.z = b*splits + s`.
            let xb_vals: Vec<f32> = (0..2 * 20 * k).map(|i| ((i as f32) * 0.023).sin() * 0.3).collect();
            let xb = Array::from_slice(&xb_vals, &[2, 20, k], Device::Gpu)
                .unwrap()
                .try_astype(Dtype::F16)
                .unwrap()
                .try_slice(1, 3, 13)
                .unwrap();
            let fast_b = xb.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact_b = xb.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast_b, &exact_b, 5e-2, 5e-2, &format!("T1 MM16 SplitK {fmt:?} K={k} B=2 M=10 F16"));
        }
    }
}

#[test]
fn t1_dense_mm16_splitk_matches_t2_exact_across_narrow_n_and_dtypes() {
    // Narrow N=257 (Qwen4 MoE router gate) with K=2048 and non-multiple-of-32 K=525;
    // covers partial M=9, full M=16, transposed W.t(), batch=2, and F32/BF16/F16 dtypes.
    let n = 257usize;
    for k in [2048usize, 525usize] {
        let w_vals: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017).sin() * 0.3).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let wt = Array::from_slice(&w_vals, &[n, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap()
                .try_transpose(&[1, 0])
                .unwrap();
            for (b, m) in [(1usize, 16usize), (1, 9), (1, 20), (2, 10)] {
                let x_vals: Vec<f32> = (0..b * m * k).map(|i| ((i as f32) * 0.029).cos() * 0.25).collect();
                let x = Array::from_slice(&x_vals, &[b, m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x.try_fast_matmul(&wt).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let exact = x.try_matmul(&wt).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = if dt == Dtype::F32 { 2e-3 } else { 5e-2 };
                check_close(&fast, &exact, tol, tol, &format!("T1 Dense SplitK K={k} B={b} M={m} {dt:?}"));
            }
        }
    }
}

#[test]
fn t1_dense_mv_kc_mr_matches_t2_exact_and_is_deterministic() {
    // Exercises `t1_dense_mv_kc_m4_*` (M in 2..=4) and `t1_dense_mv_kc_m8_*` (M in 5..=8) across
    // all 5 dtype tags (`f32`, `f16`, `f16_f32`, `bf16`, `bf16_f32`), narrow & wide N (including
    // odd N where `col0 + 1 == N`), and the ultra-narrow Split-K crossover (`N=129, K=2048`),
    // asserting T1 vs T2 Exact tolerances and 0-ULP repeat-run GPU determinism (`to_bits()`).
    let dtype_cases: &[(Dtype, bool, f32, f32)] = &[
        (Dtype::F32, false, 2e-3, 2e-3),
        (Dtype::F16, false, 5e-3, 5e-3),
        (Dtype::F16, true, 5e-3, 5e-3),
        (Dtype::BF16, false, 5e-2, 5e-2),
        (Dtype::BF16, true, 5e-2, 5e-2),
    ];

    // (n, k, ms): single-col + partial-lane K=8, narrow odd N (all M -> mv_kc_mr), partial-256-wave
    // K=520 (asymmetric lane iterations, all M -> mv_kc_mr), wide odd N (all M -> mv_kc_mr),
    // ultra-narrow N=129 K=2048 (M=2,3 -> mv_kc_m4; M=4..=8 -> mm16_sk), wide N=1024 K=2048.
    let shape_cases: &[(usize, usize, &[usize])] = &[
        (1, 8, &[2, 4, 8]),
        (13, 256, &[2, 3, 4, 5, 7, 8]),
        (13, 520, &[2, 3, 4, 5, 7, 8]),
        (305, 512, &[2, 3, 4, 5, 7, 8]),
        (129, 2048, &[2, 3, 4, 5, 7, 8]),
        (1024, 2048, &[2, 4, 8]),
    ];

    for &(n, k, ms) in shape_cases {
        let w_vals: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017 + 0.1).sin() * 0.25).collect();
        for &(in_dt, out_f32, abs_tol, rel_tol) in dtype_cases {
            let wt = Array::from_slice(&w_vals, &[n, k], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap()
                .try_transpose(&[1, 0])
                .unwrap();
            for &m in ms {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.029 - 0.05).cos() * 0.25).collect();
                let x = Array::from_slice(&x_vals, &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(in_dt)
                    .unwrap();
                let (fast1, fast2, exact) = if out_f32 {
                    (
                        x.try_fast_matmul_f32(&wt).unwrap(),
                        x.try_fast_matmul_f32(&wt).unwrap(),
                        x.try_matmul_f32(&wt).unwrap(),
                    )
                } else {
                    (
                        x.try_fast_matmul(&wt).unwrap(),
                        x.try_fast_matmul(&wt).unwrap(),
                        x.try_matmul(&wt).unwrap(),
                    )
                };
                let tag = if out_f32 { format!("{in_dt:?}->F32") } else { format!("{in_dt:?}") };
                let kernel = if m >= 4 && n.div_ceil(8) < 32 && k >= 2048 {
                    "dense_mm16_sk (split-K crossover)"
                } else if m <= 4 {
                    "dense_mv_kc_m4"
                } else {
                    "dense_mv_kc_m8"
                };
                let label = format!("T1 {kernel} {tag} M={m} N={n} K={k}");
                assert_eq!(fast1.to_bits().unwrap(), fast2.to_bits().unwrap(), "{label}: non-deterministic GPU bits");
                let got = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                check_close(&got, &want, abs_tol, rel_tol, &label);
            }
        }
    }

    // Batched & strided 4-aligned views covering both `m4` (`B=2, M=3, N=13, K=256`) and `m8`
    // (`B=2, M=5, N=33, K=256`), sliced from `[2, 8, 264]`: verifies `tg.z = batch`, `a_bs`, `a_rs`,
    // `a_off`, `b_bs`, `b_cs`, `b_off`, and odd `N`.
    for (b, m, n, k, kernel) in [
        (2usize, 3usize, 13usize, 256usize, "dense_mv_kc_m4"),
        (2, 5, 33, 256, "dense_mv_kc_m8"),
    ] {
        let x_full: Vec<f32> = (0..b * 8 * 264).map(|i| ((i as f32) * 0.023).sin() * 0.25).collect();
        let w_full: Vec<f32> = (0..b * n * 264).map(|i| ((i as f32) * 0.019).cos() * 0.25).collect();
        for &(in_dt, out_f32, abs_tol, rel_tol) in dtype_cases {
            let x = Array::from_slice(&x_full, &[b, 8, 264], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap()
                .try_slice(1, 2, 2 + m)
                .unwrap()
                .try_slice(2, 4, 4 + k)
                .unwrap();
            let wt = Array::from_slice(&w_full, &[b, n, 264], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap()
                .try_slice(2, 4, 4 + k)
                .unwrap()
                .try_transpose(&[0, 2, 1])
                .unwrap();
            let (fast1, fast2, exact) = if out_f32 {
                (
                    x.try_fast_matmul_f32(&wt).unwrap(),
                    x.try_fast_matmul_f32(&wt).unwrap(),
                    x.try_matmul_f32(&wt).unwrap(),
                )
            } else {
                (
                    x.try_fast_matmul(&wt).unwrap(),
                    x.try_fast_matmul(&wt).unwrap(),
                    x.try_matmul(&wt).unwrap(),
                )
            };
            let tag = if out_f32 { format!("{in_dt:?}->F32") } else { format!("{in_dt:?}") };
            let label = format!("T1 {kernel} batched strided {tag} B={b} M={m} N={n} K={k}");
            assert_eq!(fast1.to_bits().unwrap(), fast2.to_bits().unwrap(), "{label}: non-deterministic GPU bits");
            let got = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let want = exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&got, &want, abs_tol, rel_tol, &label);
        }
    }

    // Broadcast `A` (`a_bs == 0`, `B = 2, M = 5, N = 33, K = 256`): `x` broadcast from `[1, 5, 256]`
    // to `[2, 5, 256]` against batched `[2, 33, 256].t()`.
    let (b, m, n, k) = (2usize, 5usize, 33usize, 256usize);
    let x_single: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.031 + 0.07).sin() * 0.25).collect();
    let w_batched: Vec<f32> = (0..b * n * k).map(|i| ((i as f32) * 0.013 - 0.03).cos() * 0.25).collect();
    for &(in_dt, out_f32, abs_tol, rel_tol) in dtype_cases {
        let x = Array::from_slice(&x_single, &[1, m, k], Device::Gpu)
            .unwrap()
            .try_astype(in_dt)
            .unwrap()
            .try_broadcast_to(&[b, m, k])
            .unwrap();
        assert_eq!(x.strides()[0], 0, "expected a_bs == 0 broadcast stride");
        let wt = Array::from_slice(&w_batched, &[b, n, k], Device::Gpu)
            .unwrap()
            .try_astype(in_dt)
            .unwrap()
            .try_transpose(&[0, 2, 1])
            .unwrap();
        let (fast1, fast2, exact) = if out_f32 {
            (
                x.try_fast_matmul_f32(&wt).unwrap(),
                x.try_fast_matmul_f32(&wt).unwrap(),
                x.try_matmul_f32(&wt).unwrap(),
            )
        } else {
            (
                x.try_fast_matmul(&wt).unwrap(),
                x.try_fast_matmul(&wt).unwrap(),
                x.try_matmul(&wt).unwrap(),
            )
        };
        let tag = if out_f32 { format!("{in_dt:?}->F32") } else { format!("{in_dt:?}") };
        let label = format!("T1 dense_mv_kc_m8 broadcast a_bs=0 {tag} B={b} M={m} N={n} K={k}");
        assert_eq!(fast1.to_bits().unwrap(), fast2.to_bits().unwrap(), "{label}: non-deterministic GPU bits");
        let got = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let want = exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        check_close(&got, &want, abs_tol, rel_tol, &label);
    }
}
