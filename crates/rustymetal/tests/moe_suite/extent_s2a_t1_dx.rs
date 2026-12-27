#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 2a GPU & CPU tests for T1 `simdgroup_matrix` quantized `dX` VJP kernels
//! (`t1_gguf_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}` and
//! `t1_moe_gguf_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}`), non-multiple shapes, OOB `u32::MAX`
//! canonical `NaN`, and RAII `fast_train_quant_dx_guard`.

use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use rustymetal::grad::{fast_train_quant_dx_enabled, fast_train_quant_dx_guard, value_and_grad};
use rustymetal::moe::Experts;
use rustymetal::{Array, Device, Dtype, GgufWeight, MatmulImpl};

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x = x.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((x >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

fn quantize_rows(fmt: GgufFormat, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let vals = det_vec(rows * cols, seed, 0.5);
    let mut raw = Vec::new();
    for r in 0..rows {
        let q = quantize(fmt, &vals[r * cols..(r + 1) * cols], None).unwrap();
        raw.extend_from_slice(&q);
    }
    raw
}

fn sum_all(a: Array) -> rustymetal::Result<Array> {
    let n = a.size();
    a.try_astype(Dtype::F32)?.try_reshape(&[n])?.try_sum(0)
}

fn t1_tol(dt: Dtype) -> (f32, f32) {
    match dt {
        Dtype::F32 => (2e-3, 1e-2),
        Dtype::F16 => (2e-2, 2e-2),
        Dtype::BF16 => (5e-2, 3e-2),
        _ => (1e-2, 1e-2),
    }
}

fn assert_close(got: &[f32], want: &[f32], dt: Dtype, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    let (atol, rtol) = t1_tol(dt);
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{ctx}: non-finite at {i}: got={g} want={w}");
        let diff = (g - w).abs();
        let lim = atol + rtol * w.abs();
        max_abs = max_abs.max(diff);
        if w.abs() > 1e-4 {
            max_rel = max_rel.max(diff / w.abs());
        }
        assert!(
            diff <= lim,
            "{ctx}: elem {i} got={g} want={w} diff={diff} > lim={lim} (max_abs={max_abs}, max_rel={max_rel})"
        );
    }
}

#[test]
fn t1_gguf_mm_t_matches_t2_across_formats_dtypes_and_non_multiples() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let formats = [GgufFormat::Q4K, GgufFormat::Q4_0, GgufFormat::MXFP4];
    let dtypes = [Dtype::BF16, Dtype::F16, Dtype::F32];
    let shapes = [
        (1usize, 1usize, 256usize),
        (7, 17, 256),
        (17, 35, 96),
        (33, 35, 320),
        (65, 67, 512),
    ];

    for &fmt in &formats {
        for &(m, n, k) in &shapes {
            if !k.is_multiple_of(fmt.block_elems()) {
                continue;
            }
            let raw = quantize_rows(fmt, n, k, 100 + (m * 31 + n * 7 + k) as u64);
            let w_gpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            let w_cpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();
            let dy_f32 = det_vec(m * n, 500 + (m * 13 + n) as u64, 0.5);

            for &dt in &dtypes {
                let dy_gpu = Array::from_slice(&dy_f32, &[m, n], Device::Gpu).unwrap().astype(dt);
                let dy_cpu = Array::from_slice(&dy_f32, &[m, n], Device::Cpu).unwrap().astype(dt);

                let t2_gpu = dy_gpu.try_gguf_matmul_t_weight(&w_gpu).unwrap();
                let t2_cpu = dy_cpu.try_gguf_matmul_t_weight(&w_cpu).unwrap();
                let t1_gpu = dy_gpu.try_fast_gguf_matmul_t_weight(&w_gpu).unwrap();
                rustymetal::eval(&[&t2_gpu, &t2_cpu, &t1_gpu]).unwrap();

                // T2 Exact GPU == CPU must be strict 0-ULP (`to_bits()`).
                assert_eq!(
                    t2_gpu.to_bits().unwrap(),
                    t2_cpu.to_bits().unwrap(),
                    "T2 dense dX GPU != CPU 0-ULP for {fmt:?} {dt:?} ({m},{n},{k})"
                );
                // T1 GPU must match T2 within documented T1 simdgroup_matrix tolerance.
                let got = t1_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = t2_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                assert_close(
                    &got,
                    &want,
                    dt,
                    &format!("t1_gguf_mm_t {fmt:?} {dt:?} ({m},{n},{k})"),
                );
            }
        }
    }
}

#[test]
fn t1_moe_gguf_mm_t_matches_t2_and_oob_nan() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let formats = [GgufFormat::Q4K, GgufFormat::Q4_0, GgufFormat::MXFP4];
    let dtypes = [Dtype::BF16, Dtype::F16, Dtype::F32];
    let cases = [
        (3usize, 2usize, 5usize, 19usize, 256usize),
        (9, 2, 4, 33, 96),
        (19, 2, 4, 37, 256),
        (35, 3, 4, 65, 512),
    ];

    for &fmt in &formats {
        for &(t, top_k, e, n, k) in &cases {
            if !k.is_multiple_of(fmt.block_elems()) {
                continue;
            }
            let raw = quantize_rows(fmt, e * n, k, 900 + (t * 17 + n) as u64);
            let w_gpu = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap();
            let w_cpu = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Cpu).unwrap();

            // Inject both `u32::MAX` and `e as u32` OOB slots alongside valid experts.
            let mut idx_vals: Vec<u32> = (0..t * top_k).map(|i| (i % e) as u32).collect();
            idx_vals[0] = u32::MAX;
            if idx_vals.len() > 3 {
                idx_vals[3] = e as u32;
            }
            if idx_vals.len() > 7
                && let Some(last) = idx_vals.last_mut()
            {
                *last = u32::MAX;
            }
            let idx_gpu = Array::from_indices(&idx_vals, &[t, top_k], Device::Gpu).unwrap();
            let idx_cpu = Array::from_indices(&idx_vals, &[t, top_k], Device::Cpu).unwrap();
            let dy_f32 = det_vec(t * top_k * n, 1200 + (t * 11 + n) as u64, 0.4);

            for &dt in &dtypes {
                let dy_gpu = Array::from_slice(&dy_f32, &[t, top_k, n], Device::Gpu).unwrap().astype(dt);
                let dy_cpu = Array::from_slice(&dy_f32, &[t, top_k, n], Device::Cpu).unwrap().astype(dt);

                let t2_gpu = dy_gpu.try_gather_gguf_matmul_t(&idx_gpu, &w_gpu).unwrap();
                let t2_cpu = dy_cpu.try_gather_gguf_matmul_t(&idx_cpu, &w_cpu).unwrap();
                let t1_gpu = dy_gpu.try_fast_gather_gguf_matmul_t(&idx_gpu, &w_gpu).unwrap();
                rustymetal::eval(&[&t2_gpu, &t2_cpu, &t1_gpu]).unwrap();

                assert_eq!(
                    t2_gpu.to_bits().unwrap(),
                    t2_cpu.to_bits().unwrap(),
                    "T2 MoE dX GPU != CPU 0-ULP for {fmt:?} {dt:?} ({t},{top_k},{e},{n},{k})"
                );

                let got = t1_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want = t2_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let mut valid_got = Vec::new();
                let mut valid_want = Vec::new();
                for (slot, &exp_id) in idx_vals.iter().enumerate() {
                    let lo = slot * k;
                    let hi = lo + k;
                    if (exp_id as usize) >= e {
                        assert!(
                            got[lo..hi].iter().all(|v| v.is_nan()),
                            "t1_moe_gguf_mm_t OOB row {slot} (id={exp_id}) must be canonical NaN for {fmt:?} {dt:?}"
                        );
                        assert!(want[lo..hi].iter().all(|v| v.is_nan()));
                    } else {
                        valid_got.extend_from_slice(&got[lo..hi]);
                        valid_want.extend_from_slice(&want[lo..hi]);
                    }
                }
                assert_close(
                    &valid_got,
                    &valid_want,
                    dt,
                    &format!("t1_moe_gguf_mm_t {fmt:?} {dt:?} ({t},{top_k},{e},{n},{k})"),
                );
            }
        }
    }
}

#[test]
fn t1_fast_train_guard_switches_gguf_vjp_and_restores_exact() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(!fast_train_quant_dx_enabled());
    let (m, n, k, e, tk) = (9usize, 19usize, 256usize, 4usize, 2usize);
    let raw_d = quantize_rows(GgufFormat::Q4K, n, k, 2001);
    let w_d_gpu = GgufWeight::from_blocks(&raw_d, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
    let w_d_cpu = GgufWeight::from_blocks(&raw_d, GgufFormat::Q4K, &[n, k], Device::Cpu).unwrap();
    let raw_m = quantize_rows(GgufFormat::MXFP4, e * n, k, 2002);
    let w_m_gpu = Experts::Gguf { w: GgufWeight::from_blocks(&raw_m, GgufFormat::MXFP4, &[e, n, k], Device::Gpu).unwrap() };
    let w_m_cpu = Experts::Gguf { w: GgufWeight::from_blocks(&raw_m, GgufFormat::MXFP4, &[e, n, k], Device::Cpu).unwrap() };

    let x_vals = det_vec(m * k, 2003, 0.3);
    let xm_vals = det_vec(m * tk * k, 2004, 0.3);
    let idx_vals: Vec<u32> = (0..m * tk).map(|i| (i % e) as u32).collect();

    let x_gpu = Array::from_slice(&x_vals, &[m, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let x_cpu = Array::from_slice(&x_vals, &[m, k], Device::Cpu).unwrap().astype(Dtype::BF16);
    let xm_gpu = Array::from_slice(&xm_vals, &[m, tk, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let xm_cpu = Array::from_slice(&xm_vals, &[m, tk, k], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx_gpu = Array::from_indices(&idx_vals, &[m, tk], Device::Gpu).unwrap();
    let idx_cpu = Array::from_indices(&idx_vals, &[m, tk], Device::Cpu).unwrap();

    // T2 Exact VJP GPU == CPU 0-ULP for both dense and MoE GGUF.
    let (_, gd_t2_gpu) = value_and_grad(
        |p| sum_all(p[0].try_gguf_matmul(&w_d_gpu)?),
        std::slice::from_ref(&x_gpu),
    ).unwrap();
    let (_, gd_t2_cpu) = value_and_grad(
        |p| sum_all(p[0].try_gguf_matmul(&w_d_cpu)?),
        &[x_cpu],
    ).unwrap();
    let (_, gm_t2_gpu) = value_and_grad(
        |p| sum_all(w_m_gpu.forward_with(&p[0], &idx_gpu, MatmulImpl::Exact)?),
        std::slice::from_ref(&xm_gpu),
    ).unwrap();
    let (_, gm_t2_cpu) = value_and_grad(
        |p| sum_all(w_m_cpu.forward_with(&p[0], &idx_cpu, MatmulImpl::Exact)?),
        &[xm_cpu],
    ).unwrap();
    rustymetal::eval(&[&gd_t2_gpu[0], &gd_t2_cpu[0], &gm_t2_gpu[0], &gm_t2_cpu[0]]).unwrap();
    assert_eq!(gd_t2_gpu[0].to_bits().unwrap(), gd_t2_cpu[0].to_bits().unwrap());
    assert_eq!(gm_t2_gpu[0].to_bits().unwrap(), gm_t2_cpu[0].to_bits().unwrap());

    // Opt-in RAII T1 guard switches backward onto T1 shaders and restores on drop/unwind.
    let (gd_t1, gm_t1) = {
        let _g = fast_train_quant_dx_guard(true);
        assert!(fast_train_quant_dx_enabled());
        let (_, gd) = value_and_grad(
            |p| sum_all(p[0].try_gguf_matmul(&w_d_gpu)?),
            &[x_gpu],
        ).unwrap();
        let (_, gm) = value_and_grad(
            |p| sum_all(w_m_gpu.forward_with(&p[0], &idx_gpu, MatmulImpl::Exact)?),
            &[xm_gpu],
        ).unwrap();
        rustymetal::eval(&[&gd[0], &gm[0]]).unwrap();
        (gd[0].clone(), gm[0].clone())
    };
    assert!(!fast_train_quant_dx_enabled(), "guard must restore false on normal drop");

    // Unwind safety check.
    let caught = std::panic::catch_unwind(|| {
        let _g = fast_train_quant_dx_guard(true);
        assert!(fast_train_quant_dx_enabled());
        panic!("intentional unwind check");
    });
    assert!(caught.is_err());
    assert!(!fast_train_quant_dx_enabled(), "guard must restore false on unwind");

    assert_close(
        &gd_t1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &gd_t2_gpu[0].try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        Dtype::BF16,
        "vjp dense T1 vs T2",
    );
    assert_close(
        &gm_t1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &gm_t2_gpu[0].try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        Dtype::BF16,
        "vjp moe T1 vs T2",
    );
}

#[test]
fn t1_gguf_mm_t_rejects_cpu_and_unsupported_format() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let raw_q40 = quantize_rows(GgufFormat::Q4_0, 8, 64, 3001);
    let w_cpu = GgufWeight::from_blocks(&raw_q40, GgufFormat::Q4_0, &[8, 64], Device::Cpu).unwrap();
    let dy_cpu = Array::from_slice(&[0.1_f32; 4 * 8], &[4, 8], Device::Cpu).unwrap();
    let err_cpu = dy_cpu.try_fast_gguf_matmul_t_weight(&w_cpu).unwrap_err();
    assert!(err_cpu.to_string().contains("Gpu"), "unexpected err: {err_cpu}");

    let raw_q80 = quantize_rows(GgufFormat::Q8_0, 8, 64, 3002);
    let w_q80 = GgufWeight::from_blocks(&raw_q80, GgufFormat::Q8_0, &[8, 64], Device::Gpu).unwrap();
    let dy_gpu = Array::from_slice(&[0.1_f32; 4 * 8], &[4, 8], Device::Gpu).unwrap();
    let err_fmt = dy_gpu.try_fast_gguf_matmul_t_weight(&w_q80).unwrap_err();
    assert!(err_fmt.to_string().contains("Q4_K/Q4_0/MXFP4"), "unexpected err: {err_fmt}");
}
