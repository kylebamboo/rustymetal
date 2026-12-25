//! Narrow-N / large-K prefill GEMMs (few 64x64 tiles, Qwen4's hyper-connection mixers) take the
//! split-K kernel plus its reduce (two dispatches); wide ones keep the single tiled dispatch.
//! Both match the T2 Exact reference. Dispatch counts are checked under the suite's telemetry lock.

use rustymetal::gguf::GgmlType;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};
use std::sync::Mutex;

static COUNTER: Mutex<()> = Mutex::new(());

#[test]
fn t1_fused_gguf_narrow_prefill_gemm_splits_k() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = COUNTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for (n, m, k, splits) in [
        (65usize, 100usize, 4096usize, true),
        (65, 129, 4096, true),
        (260, 512, 4096, true),
        (512, 512, 4096, true), // 64 coarse tiles
        (1024, 512, 4096, false),
        (65, 100, 4128, false), // Few tiles and K >= 4096, with a partial 256-weight segment.
    ] {
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.0137).sin() * 0.8).collect();
        let raw = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
        let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
        let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        let y = x.try_fast_gguf_matmul(&wg).unwrap();
        let d0 = rustymetal::alloc::dispatches();
        y.eval().unwrap();
        let used = rustymetal::alloc::dispatches() - d0;
        assert_eq!(used, if splits { 2 } else { 1 }, "N={n} M={m} K={k}: dispatches");
        let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let got = y.to_vec().unwrap();
        assert_eq!(got.len(), exact.len());
        for (i, (g, w)) in got.iter().zip(&exact).enumerate() {
            assert!((g - w).abs() <= 2e-2 + 5e-3 * w.abs(), "N={n} M={m} [{i}]: got {g} want {w}");
        }
        if (n, m) == (512, 512) {
            let repeat = x.try_fast_gguf_matmul(&wg).unwrap();
            let d0 = rustymetal::alloc::dispatches();
            let repeat = repeat.to_vec().unwrap();
            assert_eq!(rustymetal::alloc::dispatches() - d0, 2, "N={n} M={m}: repeat dispatches");
            assert_eq!(repeat.len(), got.len());
            for (i, (first, second)) in got.iter().zip(&repeat).enumerate() {
                assert_eq!(first.to_bits(), second.to_bits(), "N={n} M={m} [{i}]: repeat bits");
            }
            for dt in [Dtype::F16, Dtype::BF16] {
                let x = x.try_astype(dt).unwrap();
                x.eval().unwrap();
                let y = x.try_fast_gguf_matmul(&wg).unwrap();
                let d0 = rustymetal::alloc::dispatches();
                y.eval().unwrap();
                assert_eq!(rustymetal::alloc::dispatches() - d0, 2, "{dt:?} N={n} M={m}: split-K priority");
            }
        }
    }
}

#[test]
fn t1_gguf_mm32_crossover_and_mm64_above_crossover_are_deterministic() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, k) = (512usize, 256usize);
    let mut rng = reference::rng::Rng::new(0x5120_3232);
    let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
    let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
    // 512 mm64 tiles at the crossover and 520 above it.
    for n in [4096usize, 4097] {
        let wv: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
        let raw = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &wv, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
        for (dt, abs_tol, rel_tol) in [(Dtype::F16, 1.5e-2, 5e-3), (Dtype::BF16, 3.5e-2, 2.5e-2)] {
            let x = x.try_astype(dt).unwrap();
            x.eval().unwrap();
            let fast = x.try_fast_gguf_matmul(&wg).unwrap();
            let repeat = x.try_fast_gguf_matmul(&wg).unwrap();
            for result in [&fast, &repeat] {
                let d0 = rustymetal::alloc::dispatches();
                result.eval().unwrap();
                assert_eq!(rustymetal::alloc::dispatches() - d0, 1, "{dt:?} N={n}: dispatches");
            }
            assert_eq!(fast.to_bits().unwrap(), repeat.to_bits().unwrap(), "{dt:?} N={n}: repeat bits");

            let got = fast.to_vec().unwrap();
            let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
            assert_eq!(got.len(), exact.len(), "{dt:?} N={n}: length mismatch");
            for (i, (&g, &w)) in got.iter().zip(&exact).enumerate() {
                assert!((g - w).abs() <= abs_tol + rel_tol * w.abs(), "{dt:?} N={n} [{i}]: got {g} want {w}");
            }
        }
    }
}

/// The same for dense prefill GEMMs: `[512, 2048] @ [2048, 1 | 256]` (shared-expert gate, router)
/// fill too few 64x64 tiles and run split-K plus its reduce; a wide one keeps one dispatch.
#[test]
fn t1_dense_narrow_prefill_gemm_splits_k() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = COUNTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (m, k) = (512usize, 2048usize);
    for (n, splits) in [(1usize, true), (256, true), (1024, false)] {
        let wv: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.0137).sin() * 0.05).collect();
        let w = Array::from_slice(&wv, &[k, n], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
        let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        w.eval().unwrap();
        let y = x.try_fast_matmul(&w).unwrap();
        let d0 = rustymetal::alloc::dispatches();
        y.eval().unwrap();
        assert_eq!(rustymetal::alloc::dispatches() - d0, if splits { 2 } else { 1 }, "N={n}: dispatches");
        let exact = x.try_matmul(&w).unwrap().to_vec().unwrap();
        let got = y.to_vec().unwrap();
        for (i, (g, e)) in got.iter().zip(&exact).enumerate() {
            assert!((g - e).abs() <= 2e-2 + 5e-3 * e.abs(), "N={n} [{i}]: got {g} want {e}");
        }
    }
}
