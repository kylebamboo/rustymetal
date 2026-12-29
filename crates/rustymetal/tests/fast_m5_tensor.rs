#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T1 Metal 4.0 tensor-ops (`Domain::FastM5Tensor`, `mpp::tensor_ops::matmul2d`) test suite.
//!
//! Gates on `ctx.caps.metal4` (skipping cleanly on pre-macOS-26 hosts) and runs fail-closed via
//! `M5TensorOverrideGuard::force()` (the thread-local equivalent of `RUSTYMETAL_FORCE_M5_TENSOR=1`),
//! asserting `m5_tensor_dispatch_count()` strictly increments on every covered Fast op and stays
//! unchanged on `ExecMode::Exact` (T2) and `RUSTYMETAL_NO_M5_TENSOR=1`.

use rustymetal::{
    Array, Device, Dtype, GgufFormat, GgufWeight, M5TensorOverrideGuard, context,
    m5_host_guards_check, m5_tensor_dispatch_count,
};
use std::sync::Mutex;

/// Serialize dispatch-count assertions across tests in this binary so concurrent tests cannot
/// skew `m5_tensor_dispatch_count()` deltas.
static SERIAL: Mutex<()> = Mutex::new(());

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        assert!(w.is_finite(), "{label}[{i}]: non-finite want={w} (got={g})");
        let diff = (g - w).abs();
        let bound = abs_tol + rel_tol * w.abs();
        assert!(
            diff <= bound,
            "{label}[{i}]: got={g} want={w} diff={diff} > bound={bound} (abs={abs_tol} rel={rel_tol})"
        );
    }
}

fn nan_poisoned_2d(vals: &[f32], rows: usize, cols: usize, r_off: usize, c_off: usize, dt: Dtype) -> Array {
    let rp = rows + r_off + 3;
    let cp = cols + c_off + 5;
    let mut buf = vec![f32::NAN; rp * cp];
    for r in 0..rows {
        for c in 0..cols {
            buf[(r + r_off) * cp + (c + c_off)] = vals[r * cols + c];
        }
    }
    Array::from_slice(&buf, &[rp, cp], Device::Gpu)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_slice(0, r_off, r_off + rows)
        .unwrap()
        .try_slice(1, c_off, c_off + cols)
        .unwrap()
}

fn to_f32_vec(a: &Array) -> Vec<f32> {
    if a.dtype() == Dtype::F32 {
        a.to_vec().unwrap()
    } else {
        a.try_astype(Dtype::F32).unwrap().to_vec().unwrap()
    }
}

fn raw_bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn make_gguf_weight(fmt: GgufFormat, n: usize, k: usize, seed: u64) -> GgufWeight {
    let mut rng = reference::rng::Rng::new(seed);
    let w: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let raw = reference::gguf_quant::quantize(fmt, &w, None).unwrap();
    GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap()
}

fn dense_tol(in_dt: Dtype, out_dt: Dtype) -> (f32, f32) {
    match (in_dt, out_dt) {
        (Dtype::F32, Dtype::F32) => (1e-4, 2e-4),
        (Dtype::F16, Dtype::F16 | Dtype::F32) => (5e-3, 5e-3),
        (Dtype::BF16, Dtype::BF16 | Dtype::F32) => (2e-2, 2e-2),
        _ => unreachable!(),
    }
}

fn run_dense_fast(a: &Array, b: &Array, out_dt: Dtype) -> Array {
    if out_dt == Dtype::F32 && a.dtype() != Dtype::F32 {
        a.try_fast_matmul_f32(b).unwrap()
    } else {
        a.try_fast_matmul(b).unwrap()
    }
}

fn run_dense_exact(a: &Array, b: &Array, out_dt: Dtype) -> Array {
    if out_dt == Dtype::F32 && a.dtype() != Dtype::F32 {
        a.try_matmul_f32(b).unwrap()
    } else {
        a.try_matmul(b).unwrap()
    }
}

#[test]
fn m5_dense_parity_vs_exact_aligned_and_unaligned() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }
    let _guard = M5TensorOverrideGuard::force();

    let shapes = [(64usize, 64usize, 64usize), (128, 256, 128), (33, 65, 37), (63, 127, 95), (97, 33, 63)];
    let dtypes = [
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F32),
        (Dtype::BF16, Dtype::F32),
    ];

    let mut rng = reference::rng::Rng::new(0x4d35_0001);
    for (m, n, k) in shapes {
        let a_vals: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let b_nn_vals: Vec<f32> = (0..k * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let b_nt_vals: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();

        for (in_dt, out_dt) in dtypes {
            let (abs_tol, rel_tol) = dense_tol(in_dt, out_dt);
            let a = Array::from_slice(&a_vals, &[m, k], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap();

            // NN layout (b_cs == 1)
            let b_nn = Array::from_slice(&b_nn_vals, &[k, n], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap();
            let before = m5_tensor_dispatch_count();
            let got_nn = run_dense_fast(&a, &b_nn, out_dt);
            let got_nn_v = to_f32_vec(&got_nn);
            assert!(
                m5_tensor_dispatch_count() > before,
                "expected M5 dense NN dispatch for {m}x{n}x{k} ({in_dt:?}->{out_dt:?})"
            );
            let want_nn_v = to_f32_vec(&run_dense_exact(&a, &b_nn, out_dt));
            check_close(
                &got_nn_v,
                &want_nn_v,
                abs_tol,
                rel_tol,
                &format!("dense_nn_{m}x{n}x{k}_{in_dt:?}_{out_dt:?}"),
            );

            // NT layout (`W.t()`, b_rs == 1)
            let b_nt = Array::from_slice(&b_nt_vals, &[n, k], Device::Gpu)
                .unwrap()
                .try_astype(in_dt)
                .unwrap()
                .try_transpose(&[1, 0])
                .unwrap();
            let before = m5_tensor_dispatch_count();
            let got_nt = run_dense_fast(&a, &b_nt, out_dt);
            let got_nt_v = to_f32_vec(&got_nt);
            assert!(
                m5_tensor_dispatch_count() > before,
                "expected M5 dense NT dispatch for {m}x{n}x{k} ({in_dt:?}->{out_dt:?})"
            );
            let want_nt_v = to_f32_vec(&run_dense_exact(&a, &b_nt, out_dt));
            check_close(
                &got_nt_v,
                &want_nt_v,
                abs_tol,
                rel_tol,
                &format!("dense_nt_{m}x{n}x{k}_{in_dt:?}_{out_dt:?}"),
            );
        }
    }

    // High-mantissa-sensitivity F32 x F32 check (Guard 6: catches TF32/FP16 input truncation on
    // either operand). Alternating +1/-1 on one operand and 1 + 2^-12 / 1 on the other cancels the
    // leading 1.0 terms along K=64 so the exact dot is 32 * 2^-12 = 2^-7 (0.0078125), whereas
    // reducing the payload operand to binary16/TF32 (10-bit mantissa) collapses the dot to 0.0.
    let (m, n, k) = (64usize, 64usize, 64usize);
    let exact_dot = 2.0f32.powi(-7);
    let payload_k = |j: usize| if j.is_multiple_of(2) { 1.0f32 + 2.0f32.powi(-12) } else { 1.0f32 };
    let sign_k = |j: usize| if j.is_multiple_of(2) { 1.0f32 } else { -1.0f32 };

    for (role_label, a_has_payload) in [("a_payload_b_sign", true), ("a_sign_b_payload", false)] {
        let mut a_hi = vec![0.0f32; m * k];
        let mut b_nn_hi = vec![0.0f32; k * n];
        let mut b_nt_hi = vec![0.0f32; n * k];
        for i in 0..m {
            for j in 0..k {
                a_hi[i * k + j] = if a_has_payload { payload_k(j) } else { sign_k(j) };
            }
        }
        for j in 0..k {
            let b_val = if a_has_payload { sign_k(j) } else { payload_k(j) };
            for col in 0..n {
                b_nn_hi[j * n + col] = b_val;
                b_nt_hi[col * k + j] = b_val;
            }
        }
        let a = Array::from_slice(&a_hi, &[m, k], Device::Gpu).unwrap();

        // NN layout (b_cs == 1)
        let b_nn = Array::from_slice(&b_nn_hi, &[k, n], Device::Gpu).unwrap();
        let before = m5_tensor_dispatch_count();
        let got_nn = a.try_fast_matmul(&b_nn).unwrap().to_vec().unwrap();
        assert!(
            m5_tensor_dispatch_count() > before,
            "expected M5 F32xF32 NN dispatch ({role_label})"
        );
        let want_nn = a.try_matmul(&b_nn).unwrap().to_vec().unwrap();
        assert!(
            want_nn.iter().all(|&v| v == exact_dot),
            "expected exact dot 2^-7 for NN ({role_label})"
        );
        check_close(
            &got_nn,
            &want_nn,
            1e-4,
            2e-4,
            &format!("dense_f32_high_mantissa_nn_{role_label}"),
        );

        // NT layout (b_rs == 1)
        let b_nt = Array::from_slice(&b_nt_hi, &[n, k], Device::Gpu)
            .unwrap()
            .try_transpose(&[1, 0])
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let got_nt = a.try_fast_matmul(&b_nt).unwrap().to_vec().unwrap();
        assert!(
            m5_tensor_dispatch_count() > before,
            "expected M5 F32xF32 NT dispatch ({role_label})"
        );
        let want_nt = a.try_matmul(&b_nt).unwrap().to_vec().unwrap();
        assert!(
            want_nt.iter().all(|&v| v == exact_dot),
            "expected exact dot 2^-7 for NT ({role_label})"
        );
        check_close(
            &got_nt,
            &want_nt,
            1e-4,
            2e-4,
            &format!("dense_f32_high_mantissa_nt_{role_label}"),
        );
    }
}

#[test]
fn m5_gguf_prefill_parity_vs_exact_all_five_formats() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }
    let _guard = M5TensorOverrideGuard::force();

    let formats = [
        GgufFormat::Q4_0,
        GgufFormat::Q4K,
        GgufFormat::Q5K,
        GgufFormat::Q6K,
        GgufFormat::Q8_0,
    ];
    let dtypes = [Dtype::F16, Dtype::BF16, Dtype::F32];
    let shapes = [(33usize, 33usize, 256usize), (64, 64, 256), (97, 130, 512)];

    let mut rng = reference::rng::Rng::new(0x4d35_0002);
    for (si, &(m, n, k)) in shapes.iter().enumerate() {
        let x_vals: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
        for (fi, &fmt) in formats.iter().enumerate() {
            let w = make_gguf_weight(fmt, n, k, 0x4d35_1000 + (si as u64) * 32 + fi as u64);
            for &dt in &dtypes {
                let (abs_tol, rel_tol) = if dt == Dtype::BF16 {
                    (3.5e-2, 2.5e-2)
                } else {
                    (1.5e-2, 5e-3)
                };
                let x = Array::from_slice(&x_vals, &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let before = m5_tensor_dispatch_count();
                let got = x.try_fast_gguf_matmul(&w).unwrap();
                let got_v = to_f32_vec(&got);
                assert!(
                    m5_tensor_dispatch_count() > before,
                    "expected M5 GGUF dispatch for {fmt:?} {dt:?} {m}x{n}x{k}"
                );
                let want_v = to_f32_vec(&x.try_gguf_matmul(&w).unwrap());
                check_close(
                    &got_v,
                    &want_v,
                    abs_tol,
                    rel_tol,
                    &format!("gguf_{fmt:?}_{dt:?}_{m}x{n}x{k}"),
                );
            }
        }
    }

    // Guard 1: verify every M5 GGUF pipeline stays at <= 10,240 B static threadgroup memory (3 TGs/core).
    for fmt in formats {
        for dt in ["f16", "bf16", "f32"] {
            let kname = format!("t1_m5_gguf_mm64_{}_{dt}", fmt.name());
            let pso = ctx.pipeline(&kname).unwrap();
            assert!(
                pso.static_threadgroup_memory_length() <= 10_240,
                "{kname}: static TG memory {} B > 10,240 B (3 TGs/core cap)",
                pso.static_threadgroup_memory_length()
            );
        }
    }
}

#[test]
fn m5_q4_0_pipelines_have_no_register_spills() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4_tensor {
        eprintln!("skipping Q4_0 reflection on a GPU without Metal 4 hardware tensor operations");
        return;
    }
    let _guard = M5TensorOverrideGuard::force();
    let lib = ctx.compile_domain_for("t1_m5_gguf_mm64_q4_0_f32").unwrap();
    for dtype in ["f16", "bf16", "f32"] {
        let name = format!("t1_m5_gguf_mm64_q4_0_{dtype}");
        let func = lib.function(&name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
        assert!(!flags.register_spill && !flags.thread_invariant_register_spill, "{name}: {flags:?}");
    }
}

#[test]
fn m5_nan_guard_band_poisoning_dense_and_gguf() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }
    let _guard = M5TensorOverrideGuard::force();

    let mut rng = reference::rng::Rng::new(0x4d35_0003);
    // Dense NN & NT with NaN guard bands on unaligned edge shape (63 x 65 x 67).
    let (m, n, k) = (63usize, 65usize, 67usize);
    let a_vals: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let b_nn_vals: Vec<f32> = (0..k * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let b_nt_vals: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    for (in_dt, out_dt) in [
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F32),
        (Dtype::BF16, Dtype::F32),
    ] {
        let (abs_tol, rel_tol) = dense_tol(in_dt, out_dt);
        let a = nan_poisoned_2d(&a_vals, m, k, 1, 1, in_dt);
        let b_nn = nan_poisoned_2d(&b_nn_vals, k, n, 1, 1, in_dt);
        let before = m5_tensor_dispatch_count();
        let got_nn = to_f32_vec(&run_dense_fast(&a, &b_nn, out_dt));
        assert!(m5_tensor_dispatch_count() > before);
        let want_nn = to_f32_vec(&run_dense_exact(&a, &b_nn, out_dt));
        check_close(&got_nn, &want_nn, abs_tol, rel_tol, &format!("nan_dense_nn_{in_dt:?}_{out_dt:?}"));

        let b_nt = nan_poisoned_2d(&b_nt_vals, n, k, 1, 1, in_dt)
            .try_transpose(&[1, 0])
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let got_nt = to_f32_vec(&run_dense_fast(&a, &b_nt, out_dt));
        assert!(m5_tensor_dispatch_count() > before);
        let want_nt = to_f32_vec(&run_dense_exact(&a, &b_nt, out_dt));
        check_close(&got_nt, &want_nt, abs_tol, rel_tol, &format!("nan_dense_nt_{in_dt:?}_{out_dt:?}"));
    }

    // GGUF all 5 formats with NaN-poisoned unaligned activations (`M=65, N=67, K=256`).
    let (gm, gn, gk) = (65usize, 67usize, 256usize);
    let gx_vals: Vec<f32> = (0..gm * gk).map(|_| rng.uniform(-0.5, 0.5)).collect();
    for (fi, &fmt) in [
        GgufFormat::Q4_0,
        GgufFormat::Q4K,
        GgufFormat::Q5K,
        GgufFormat::Q6K,
        GgufFormat::Q8_0,
    ]
    .iter()
    .enumerate()
    {
        let w = make_gguf_weight(fmt, gn, gk, 0x4d35_2000 + fi as u64);
        for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            let (abs_tol, rel_tol) = if dt == Dtype::BF16 { (3.5e-2, 2.5e-2) } else { (1.5e-2, 5e-3) };
            let x = nan_poisoned_2d(&gx_vals, gm, gk, 2, 1, dt);
            let before = m5_tensor_dispatch_count();
            let got = to_f32_vec(&x.try_fast_gguf_matmul(&w).unwrap());
            assert!(m5_tensor_dispatch_count() > before);
            let want = to_f32_vec(&x.try_gguf_matmul(&w).unwrap());
            check_close(&got, &want, abs_tol, rel_tol, &format!("nan_gguf_{fmt:?}_{dt:?}"));
        }
    }
}

#[test]
fn m5_t0_repeat_determinism_zero_ulp() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }
    let _guard = M5TensorOverrideGuard::force();

    let mut rng = reference::rng::Rng::new(0x4d35_0004);
    let (m, n, k) = (67usize, 99usize, 256usize);
    let a_vals: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let b_nn_vals: Vec<f32> = (0..k * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let b_nt_vals: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();

    for (in_dt, out_dt) in [
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F32),
        (Dtype::BF16, Dtype::F32),
    ] {
        let a = Array::from_slice(&a_vals, &[m, k], Device::Gpu)
            .unwrap()
            .try_astype(in_dt)
            .unwrap();
        let b_nn = Array::from_slice(&b_nn_vals, &[k, n], Device::Gpu)
            .unwrap()
            .try_astype(in_dt)
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let y1_nn = raw_bits(&run_dense_fast(&a, &b_nn, out_dt));
        let y2_nn = raw_bits(&run_dense_fast(&a, &b_nn, out_dt));
        assert!(m5_tensor_dispatch_count() >= before + 2);
        assert_eq!(y1_nn, y2_nn, "dense NN T0 determinism violated for {in_dt:?}->{out_dt:?}");

        let b_nt = Array::from_slice(&b_nt_vals, &[n, k], Device::Gpu)
            .unwrap()
            .try_astype(in_dt)
            .unwrap()
            .try_transpose(&[1, 0])
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let y1_nt = raw_bits(&run_dense_fast(&a, &b_nt, out_dt));
        let y2_nt = raw_bits(&run_dense_fast(&a, &b_nt, out_dt));
        assert!(m5_tensor_dispatch_count() >= before + 2);
        assert_eq!(y1_nt, y2_nt, "dense NT T0 determinism violated for {in_dt:?}->{out_dt:?}");
    }

    for (fi, &fmt) in [
        GgufFormat::Q4_0,
        GgufFormat::Q4K,
        GgufFormat::Q5K,
        GgufFormat::Q6K,
        GgufFormat::Q8_0,
    ]
    .iter()
    .enumerate()
    {
        let w = make_gguf_weight(fmt, n, k, 0x4d35_3000 + fi as u64);
        for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            let x = Array::from_slice(&a_vals, &[m, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let before = m5_tensor_dispatch_count();
            let y1 = raw_bits(&x.try_fast_gguf_matmul(&w).unwrap());
            let y2 = raw_bits(&x.try_fast_gguf_matmul(&w).unwrap());
            assert!(m5_tensor_dispatch_count() >= before + 2);
            assert_eq!(y1, y2, "gguf T0 determinism violated for {fmt:?} {dt:?}");
        }
    }
}

#[test]
fn m5_t2_exact_isolation_kill_switch_and_host_guards() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }

    let mut rng = reference::rng::Rng::new(0x4d35_0005);
    let (m, n, k) = (64usize, 64usize, 256usize);
    let a_vals: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let b_vals: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let a = Array::from_slice(&a_vals, &[m, k], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let b = Array::from_slice(&b_vals, &[n, k], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap()
        .try_transpose(&[1, 0])
        .unwrap();
    let w = make_gguf_weight(GgufFormat::Q8_0, n, k, 0x4d35_4000);

    // 1. T2 Exact isolation: even under FORCE, ExecMode::Exact increments M5 counter by 0.
    {
        let _force = M5TensorOverrideGuard::force();
        let before = m5_tensor_dispatch_count();
        let _ = to_f32_vec(&a.try_matmul(&b).unwrap());
        let _ = to_f32_vec(&a.try_gguf_matmul(&w).unwrap());
        assert_eq!(
            m5_tensor_dispatch_count(),
            before,
            "ExecMode::Exact must never dispatch M5 tensor ops even when FORCE=1"
        );

        // Read-only self-product `A @ A^T` (`A` and `B` share input buffer, `C` distinct) is legal.
        let before_self = m5_tensor_dispatch_count();
        let at = a.try_transpose(&[1, 0]).unwrap();
        let got_self = to_f32_vec(&a.try_fast_matmul(&at).unwrap());
        assert!(
            m5_tensor_dispatch_count() > before_self,
            "read-only A == B self-product should still dispatch M5"
        );
        let want_self = to_f32_vec(&a.try_matmul(&at).unwrap());
        check_close(&got_self, &want_self, 5e-3, 5e-3, "dense_self_product");
    }

    // 2. Kill switch: `RUSTYMETAL_NO_M5_TENSOR=1` overrides `FORCE=1` (0 M5 dispatches).
    {
        let _kill = M5TensorOverrideGuard::disable();
        let before = m5_tensor_dispatch_count();
        let _ = to_f32_vec(&a.try_fast_matmul(&b).unwrap());
        let _ = to_f32_vec(&a.try_fast_gguf_matmul(&w).unwrap());
        assert_eq!(
            m5_tensor_dispatch_count(),
            before,
            "RUSTYMETAL_NO_M5_TENSOR=1 must override FORCE=1 and emit 0 M5 dispatches"
        );
    }

    // 3. Host stride-overflow guard (`63 * stride + 63 > i32::MAX`) and `C`-aliasing guard.
    let max_safe = ((i32::MAX as u64 - 63) / 63) as i64;
    assert!(m5_host_guards_check(
        [64, 64, 64],
        [max_safe, 1, 64],
        true,
        [(0x4000, 1024), (0x1000, 1024), (0x2000, 1024)],
    ));
    assert!(!m5_host_guards_check(
        [64, 64, 64],
        [max_safe + 1, 1, 64],
        true,
        [(0x4000, 1024), (0x1000, 1024), (0x2000, 1024)],
    ));
    assert!(!m5_host_guards_check(
        [64, 64, 64],
        [64, 1, 64],
        true,
        [(0x1000, 1024), (0x1000, 1024), (0x2000, 1024)],
    ));
    assert!(!m5_host_guards_check(
        [64, 64, 64],
        [64, 1, 64],
        true,
        [(0x2080, 1024), (0x1000, 1024), (0x2000, 1024)],
    ));

    // 4. Batched 3D (`batch = 2` + broadcast batch) and exact M=31/32, N=1/17, K=32 edge boundaries.
    {
        let _force = M5TensorOverrideGuard::force();
        let (bm, bn, bk) = (33usize, 35usize, 37usize);
        let a3_v: Vec<f32> = (0..2 * bm * bk).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let b3_v: Vec<f32> = (0..2 * bn * bk).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let a3 = Array::from_slice(&a3_v, &[2, bm, bk], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let b3 = Array::from_slice(&b3_v, &[2, bn, bk], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap()
            .try_transpose(&[0, 2, 1])
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let got3 = to_f32_vec(&a3.try_fast_matmul(&b3).unwrap());
        assert!(m5_tensor_dispatch_count() > before, "expected batched 3D M5 dense dispatch");
        let want3 = to_f32_vec(&a3.try_matmul(&b3).unwrap());
        check_close(&got3, &want3, 5e-3, 5e-3, "dense_batched_3d_nt");

        // Broadcast B `[bn, bk]^T` across batch=2
        let b2 = Array::from_slice(&b3_v[..bn * bk], &[bn, bk], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap()
            .try_transpose(&[1, 0])
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let got_bc = to_f32_vec(&a3.try_fast_matmul(&b2).unwrap());
        assert!(m5_tensor_dispatch_count() > before, "expected broadcast-batch M5 dense dispatch");
        let want_bc = to_f32_vec(&a3.try_matmul(&b2).unwrap());
        check_close(&got_bc, &want_bc, 5e-3, 5e-3, "dense_bcast_batch_nt");

        // Exact M=31 (below threshold -> 0 dispatches) vs M=32, N=32, K=32 (at threshold -> 1 dispatch).
        let a31 = Array::from_slice(&vec![0.25f32; 31 * 32], &[31, 32], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let b32 = Array::from_slice(&vec![0.25f32; 32 * 32], &[32, 32], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let _ = to_f32_vec(&a31.try_fast_matmul(&b32).unwrap());
        assert_eq!(m5_tensor_dispatch_count(), before, "M=31 must decline M5 dense");

        let a32 = Array::from_slice(&vec![0.25f32; 32 * 32], &[32, 32], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let got32 = to_f32_vec(&a32.try_fast_matmul(&b32).unwrap());
        assert_eq!(m5_tensor_dispatch_count(), before + 1, "M=32,N=32,K=32 must dispatch M5 dense");
        check_close(&got32, &to_f32_vec(&a32.try_matmul(&b32).unwrap()), 5e-3, 5e-3, "dense_32x32x32");

        // GGUF narrow N (N=1, N=17) and minimum K=32 + batched 3D `[2, 33, 32]`.
        for gn in [1usize, 17usize] {
            let w_edge = make_gguf_weight(GgufFormat::Q8_0, gn, 32, 0x4d35_5000 + gn as u64);
            let x_vals: Vec<f32> = (0..2 * 33 * 32).map(|_| rng.uniform(-0.5, 0.5)).collect();
            for dt in [Dtype::F16, Dtype::F32] {
                let x_edge = Array::from_slice(&x_vals, &[2, 33, 32], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let before = m5_tensor_dispatch_count();
                let got_g = to_f32_vec(&x_edge.try_fast_gguf_matmul(&w_edge).unwrap());
                assert!(m5_tensor_dispatch_count() > before, "expected M5 GGUF dispatch for N={gn} K=32");
                let want_g = to_f32_vec(&x_edge.try_gguf_matmul(&w_edge).unwrap());
                check_close(&got_g, &want_g, 1.5e-2, 5e-3, &format!("gguf_edge_b2_n{gn}_{dt:?}"));
            }
        }
    }
}

/// End-to-end process-environment verification: spawns child processes with real
/// `RUSTYMETAL_FORCE_M5_TENSOR=1` and `RUSTYMETAL_NO_M5_TENSOR=1` (no thread-local override).
#[test]
fn m5_real_env_var_precedence_child_process() {
    let ctx = context().unwrap();
    if !ctx.caps.metal4 {
        return;
    }
    if let Ok(mode) = std::env::var("RUSTYMETAL_M5_ENV_CHILD_MODE") {
        let a = Array::from_slice(&vec![0.25f32; 64 * 64], &[64, 64], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let b = Array::from_slice(&vec![0.25f32; 64 * 64], &[64, 64], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let _ = to_f32_vec(&a.try_fast_matmul(&b).unwrap());
        let delta = m5_tensor_dispatch_count() - before;
        if mode == "force" {
            assert_eq!(delta, 1, "RUSTYMETAL_FORCE_M5_TENSOR=1 must dispatch M5 without override guard");
        } else {
            assert_eq!(delta, 0, "RUSTYMETAL_NO_M5_TENSOR=1 must override FORCE=1 without override guard");
        }
    } else {
        let exe = std::env::current_exe().unwrap();
        for (mode, set_no) in [("force", false), ("no_overrides_force", true)] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", "m5_real_env_var_precedence_child_process", "--nocapture"])
                .env("RUSTYMETAL_M5_ENV_CHILD_MODE", mode)
                .env("RUSTYMETAL_FORCE_M5_TENSOR", "1");
            if set_no {
                cmd.env("RUSTYMETAL_NO_M5_TENSOR", "1");
            } else {
                cmd.env_remove("RUSTYMETAL_NO_M5_TENSOR");
            }
            let out = cmd.output().unwrap();
            let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success(), "child ({mode}) failed:\n{so}{se}");
            assert!(so.contains("1 passed"), "child ({mode}) ran no test:\n{so}{se}");
        }
    }
}

#[test]
fn m5_phase2_fp4_ternary_dense_and_grouped_moe_parity_sram_and_e8m0_edges() {
    use reference::gguf::KVALUES_MXFP4;
    use rustymetal::{MatmulImpl, T1Thresholds, T1ThresholdsGuard};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = context().unwrap();
    if !ctx.caps.metal4 { return; }
    let _guard = M5TensorOverrideGuard::force();
    let fmts = [GgufFormat::MXFP4, GgufFormat::NVFP4, GgufFormat::Q2_0, GgufFormat::TQ1_0, GgufFormat::TQ2_0];
    // 1. Static SRAM <= 12 KiB (12,288 B) across all 45 Phase 2 PSOs.
    for fmt in fmts {
        for dt in ["f16", "bf16", "f32"] {
            for prefix in ["t1_m5_fp4_mm32", "t1_m5_moe_fp4_mm32", "t1_m5_moe_fp4_mm32_act"] {
                let kname = format!("{prefix}_{}_{dt}", fmt.name());
                let pso = ctx.pipeline(&kname).unwrap();
                assert!(pso.static_threadgroup_memory_length() <= 12_288, "{kname}: {} B > 12288 B", pso.static_threadgroup_memory_length());
            }
        }
    }
    // 2. Dense prefill: M=15 declines M5 FP4, M=16 and M=33 dispatch M5 FP4 across all 5 formats + 5x 0-ULP repeat.
    let mut rng = reference::rng::Rng::new(0x4d35_0200);
    for (fi, &fmt) in fmts.iter().enumerate() {
        let (n, k) = (65usize, 256usize);
        let w = make_gguf_weight(fmt, n, k, 0x4d35_6000 + fi as u64);
        let x15 = Array::from_slice(&vec![0.1f32; 15 * k], &[15, k], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
        let b0 = m5_tensor_dispatch_count();
        let _ = to_f32_vec(&x15.try_fast_gguf_matmul(&w).unwrap());
        assert_eq!(m5_tensor_dispatch_count(), b0, "M=15 must decline M5 FP4 for {fmt:?}");
        for m in [16usize, 33usize] {
            let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-0.3, 0.3)).collect();
            for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
                let (abs_t, rel_t) = if dt == Dtype::BF16 { (3.5e-2, 2.5e-2) } else { (1.5e-2, 5e-3) };
                let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let before = m5_tensor_dispatch_count();
                let first = raw_bits(&x.try_fast_gguf_matmul(&w).unwrap());
                assert!(m5_tensor_dispatch_count() > before, "expected M5 FP4 dense {fmt:?} M={m} {dt:?}");
                for _ in 1..5 { assert_eq!(raw_bits(&x.try_fast_gguf_matmul(&w).unwrap()), first); }
                check_close(&to_f32_vec(&x.try_fast_gguf_matmul(&w).unwrap()), &to_f32_vec(&x.try_gguf_matmul(&w).unwrap()), abs_t, rel_t, &format!("m5_fp4_dense_{fmt:?}_m{m}_{dt:?}"));
            }
        }
    }
    // 3. MXFP4 K=2880 dense E8M0 {0,1,127,240,241,254,255} x ±0.5 @ |x| = 5e-4.
    {
        let (m, n, k, exps) = (16usize, 16usize, 2880usize, [0u8, 1, 127, 240, 241, 254, 255]);
        let mut raw = Vec::with_capacity(n * (k / 32) * 17);
        for row in 0..n {
            let mut r = vec![0u8; (k / 32) * 17];
            let base = (2848 / 32) * 17;
            r[base] = exps[row % exps.len()];
            r[base + 1 + (row % 16)] = if row % 2 == 0 { 1 } else { 9 };
            raw.extend_from_slice(&r);
        }
        let w = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[n, k], Device::Gpu).unwrap();
        let mut xv = vec![0.0f32; m * k];
        for r in 0..m { for j in 2848..2864 { xv[r * k + j] = 5e-4; } }
        let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
        let before = m5_tensor_dispatch_count();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        assert!(m5_tensor_dispatch_count() > before, "expected M5 MXFP4 K=2880 dispatch");
        for row in 0..n {
            let e_byte = exps[row % exps.len()];
            let kv = KVALUES_MXFP4[if row % 2 == 0 { 1 } else { 9 }];
            let want_raw = (f64::from(kv) * (2.0f64).powi(i32::from(e_byte) - 128) * 5e-4f64) as f32;
            let want = if want_raw.abs() < f32::MIN_POSITIVE { 0.0 } else { want_raw };
            let g = got[row];
            assert!(g.is_finite(), "M5 MXFP4 K=2880 e={e_byte} row={row} non-finite {g}");
            let rel = if want == 0.0 { g.abs() } else { (g - want).abs() / want.abs() };
            assert!(rel <= 2e-3, "M5 MXFP4 K=2880 e={e_byte} row={row}: got={g} want={want} rel={rel}");
        }
    }
    // 4. Grouped MoE heavy bucket (m_exp in {0,1,3,4,6,8,17}, m_cross = 6): plain + SwiGLU + GeGLU.
    let counts = [0usize, 1, 3, 4, 6, 8, 17];
    let e = counts.len();
    let idx_v: Vec<u32> = counts.iter().enumerate().flat_map(|(i, &c)| std::iter::repeat_n(i as u32, c)).collect();
    let rows = idx_v.len();
    let idx = Array::from_indices(&idx_v, &[rows, 1], Device::Gpu).unwrap();
    let _t1g = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: 6, ..T1Thresholds::DEFAULT }).unwrap();
    for (fi, &fmt) in fmts.iter().enumerate() {
        let (n, k) = (65usize, 256usize);
        let mk_moe = |seed: u64| {
            let mut r = reference::rng::Rng::new(seed);
            let wv: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-0.3, 0.3)).collect();
            GgufWeight::from_blocks(&reference::gguf_quant::quantize(fmt, &wv, None).unwrap(), fmt, &[e, n, k], Device::Gpu).unwrap()
        };
        let (wg, wu) = (mk_moe(0x4d35_7000 + fi as u64), mk_moe(0x4d35_8000 + fi as u64));
        let xv: Vec<f32> = (0..rows * k).map(|_| rng.uniform(-0.25, 0.25)).collect();
        for dt in [Dtype::F16, Dtype::F32] {
            let x = Array::from_slice(&xv, &[rows, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let b0 = m5_tensor_dispatch_count();
            let first = raw_bits(&x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap());
            assert!(m5_tensor_dispatch_count() > b0, "expected M5 MoE plain {fmt:?} {dt:?}");
            for _ in 1..5 { assert_eq!(raw_bits(&x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap()), first); }
            check_close(&to_f32_vec(&x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap()), &to_f32_vec(&x.try_gather_gguf_matmul(&idx, &wg).unwrap()), 1.5e-2, 5e-3, &format!("m5_moe_plain_{fmt:?}_{dt:?}"));
            let b1 = m5_tensor_dispatch_count();
            let sw = to_f32_vec(&x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap());
            let ge = to_f32_vec(&x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast).unwrap());
            assert!(m5_tensor_dispatch_count() >= b1 + 2, "expected M5 MoE act {fmt:?} {dt:?}");
            check_close(&sw, &to_f32_vec(&x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap()), 2e-2, 1e-2, &format!("m5_moe_sw_{fmt:?}_{dt:?}"));
            check_close(&ge, &to_f32_vec(&x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Exact).unwrap()), 2e-2, 1e-2, &format!("m5_moe_ge_{fmt:?}_{dt:?}"));
        }
    }
}
