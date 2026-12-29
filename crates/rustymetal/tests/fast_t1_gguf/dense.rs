//! Numerical parity and edge-shape tests for Tier T1 dense `simdgroup_matrix` GEMM (`Prim::FastMatmul`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::{Array, Device, Dtype};

fn deterministic_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        let rel = diff / w.abs().max(1e-3);
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(rel);
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol}, rel_tol={rel_tol})"
        );
    }
    let _ = (max_abs, max_rel);
}

#[test]
fn t1_dense_simdgroup_matrix_matches_t2_exact_across_dtypes_and_edge_shapes() {
    let shapes = [
        (1, 1, 16, 16),
        (1, 7, 13, 17),
        (1, 8, 8, 8),
        (1, 9, 70, 33),
        (1, 16, 64, 64),
        (1, 31, 65, 129),
        (1, 32, 64, 128),
        (1, 64, 64, 64),
        (1, 65, 130, 257),
        (1, 103, 19, 99),
        (2, 33, 71, 96),
        (3, 17, 19, 48),
    ];

    for (dt, abs_tol, rel_tol) in [
        (Dtype::F32, 1e-4, 2e-4),
        (Dtype::F16, 5e-3, 5e-3),
        (Dtype::BF16, 2e-2, 2e-2),
    ] {
        for &(b, m, n, k) in &shapes {
            let a_vals = deterministic_vals(b * m * k, (m * 31 + n * 17 + k) as u64, 0.25);
            let b_vals = deterministic_vals(b * n * k, (m * 13 + n * 29 + k + 7) as u64, 0.25);
            let a_shape = if b == 1 { vec![m, k] } else { vec![b, m, k] };
            let b_shape = if b == 1 { vec![n, k] } else { vec![b, n, k] };

            let a_gpu = Array::from_slice(&a_vals, &a_shape, Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let w_gpu = Array::from_slice(&b_vals, &b_shape, Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let b_t = if b == 1 { w_gpu.try_t().unwrap() } else { w_gpu.try_transpose(&[0, 2, 1]).unwrap() };

            // Standard same-dtype output
            let fast = a_gpu.try_fast_matmul(&b_t).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = a_gpu.try_matmul(&b_t).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("{dt:?} B={b} M={m} N={n} K={k} (transposed B)"));

            // Contiguous B (row-major [K, N])
            let b_contig = b_t.try_contiguous().unwrap();
            let fast_c = a_gpu.try_fast_matmul(&b_contig).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast_c, &exact, abs_tol, rel_tol, &format!("{dt:?} B={b} M={m} N={n} K={k} (contig B)"));

            // Mixed-output `(T_w, T_w) -> F32` (`--f32-residual`)
            if dt != Dtype::F32 {
                let fast_f32 = a_gpu.try_fast_matmul_f32(&b_t).unwrap().to_vec().unwrap();
                let exact_f32 = a_gpu.try_matmul_f32(&b_t).unwrap().to_vec().unwrap();
                check_close(&fast_f32, &exact_f32, abs_tol, rel_tol, &format!("{dt:?}->F32 B={b} M={m} N={n} K={k}"));
            }
        }
    }
}

#[test]
fn t1_dense_autodiff_is_rejected_and_t2_remains_bit_exact() {
    let a = Array::from_slice(&deterministic_vals(16 * 32, 1, 0.2), &[16, 32], Device::Gpu).unwrap();
    let b = Array::from_slice(&deterministic_vals(32 * 16, 2, 0.2), &[32, 16], Device::Gpu).unwrap();
    // FastMatmul must refuse autodiff
    let err = rustymetal::grad::value_and_grad(|xs| xs[0].try_fast_matmul(&xs[1])?.try_sum(-1)?.try_sum(-1), &[a.clone(), b.clone()]);
    assert!(
        matches!(err, Err(rustymetal::Error::Unsupported(ref m)) if m.contains("ExecMode::Exact")),
        "autodiff must refuse Prim::FastMatmul with Unsupported, got {err:?}"
    );

    // T2 Exact matmul remains 0-ULP GPU == CPU
    let g_bits = a.try_matmul(&b).unwrap().to_bits().unwrap();
    let c_bits = a.on(Device::Cpu).try_matmul(&b.on(Device::Cpu)).unwrap().to_bits().unwrap();
    assert_eq!(g_bits, c_bits, "T2 matmul must remain 0-ULP bit-exact");
}

#[test]
fn t1_dense_mv_nc_mixed_w16_0ulp_vs_f32_widened() {
    // Covers GLM-4.7-Flash MLA W_uk ([20,1,192]@[20,192,512]), W_uv ([20,1,512]@[20,512,256]),
    // large-batch ([40,1,64]@[40,64,512]), and tail-K + partial-last-128-col-TG shapes with
    // 4-aligned `a_bs` (`batch=1, K=37, N=132` and padded `batch=4, a_bs=40, K=37, N=132`).
    let shapes = [
        (20usize, 192usize, 512usize),
        (20, 512, 256),
        (40, 64, 512),
    ];
    for w_dt in [Dtype::F16, Dtype::BF16] {
        for &(b, k, n) in &shapes {
            let a_vals = deterministic_vals(b * k, (b * 101 + k * 7 + n) as u64, 0.5);
            let w_vals = deterministic_vals(b * k * n, (b * 53 + k * 13 + n + 3) as u64, 0.25);

            let a_gpu = Array::from_slice(&a_vals, &[b, 1, k], Device::Gpu).unwrap();
            let w_16 = Array::from_slice(&w_vals, &[b, k, n], Device::Gpu)
                .unwrap()
                .try_astype(w_dt)
                .unwrap();
            let w_f32 = w_16.try_astype(Dtype::F32).unwrap();

            let mixed1 = a_gpu.try_fast_matmul(&w_16).unwrap().to_bits().unwrap();
            let mixed2 = a_gpu.try_fast_matmul(&w_16).unwrap().to_bits().unwrap();
            let widened = a_gpu.try_fast_matmul(&w_f32).unwrap().to_bits().unwrap();
            assert_eq!(mixed1, mixed2, "{w_dt:?} B={b} K={k} N={n}: non-deterministic GPU bits");
            assert_eq!(
                mixed1, widened,
                "{w_dt:?} B={b} K={k} N={n}: t1_dense_mv_nc_f32_w16 must be 0-ULP vs F32-widened"
            );

            // Also verify strided q_nope-style slice view (`a_bs = k + 64`, `a_off = 0`).
            let padded_k = k + 64;
            let mut pad_vals = vec![0.0f32; b * padded_k];
            for bi in 0..b {
                pad_vals[bi * padded_k..bi * padded_k + k].copy_from_slice(&a_vals[bi * k..(bi + 1) * k]);
            }
            let a_strided = Array::from_slice(&pad_vals, &[1, b, 1, padded_k], Device::Gpu)
                .unwrap()
                .try_slice(3, 0, k)
                .unwrap();
            let w_4d = w_16.try_reshape(&[1, b, k, n]).unwrap();
            let strided_bits = a_strided.try_fast_matmul(&w_4d).unwrap().to_bits().unwrap();
            assert_eq!(strided_bits, widened, "{w_dt:?} strided q_nope slice must match 0-ULP");
        }

        // Tail-K (K=37: exercises unroll-4 + tail loop) & partial last 128-col TG (N=132 = 128 + 4):
        // (1) batch=1 (`a_bs=0`, 4-aligned) and (2) batch=4 with padded `a_bs=40` (4-aligned).
        let (k, n) = (37usize, 132usize);
        let a1 = Array::from_slice(&deterministic_vals(k, 811, 0.5), &[1, k], Device::Gpu).unwrap();
        let w1 = Array::from_slice(&deterministic_vals(k * n, 812, 0.25), &[k, n], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap();
        let w1_f32 = w1.try_astype(Dtype::F32).unwrap();
        assert_eq!(
            a1.try_fast_matmul(&w1).unwrap().to_bits().unwrap(),
            a1.try_fast_matmul(&w1_f32).unwrap().to_bits().unwrap(),
            "{w_dt:?} batch=1 tail K={k} partial TG N={n} must match F32-widened 0-ULP"
        );

        let a4_pad = Array::from_slice(&deterministic_vals(4 * 40, 821, 0.5), &[4, 1, 40], Device::Gpu)
            .unwrap()
            .try_slice(2, 0, k)
            .unwrap();
        let w4 = Array::from_slice(&deterministic_vals(4 * k * n, 822, 0.25), &[4, k, n], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap();
        let w4_f32 = w4.try_astype(Dtype::F32).unwrap();
        let got4 = a4_pad.try_fast_matmul(&w4).unwrap().to_bits().unwrap();
        let want4 = a4_pad.try_fast_matmul(&w4_f32).unwrap().to_bits().unwrap();
        assert_eq!(got4, want4, "{w_dt:?} batch=4 padded a_bs=40 K={k} N={n} must match F32-widened 0-ULP");
        // Sanity check: must differ in last bits from T2 sequential chain on at least one element (proving
        // `t1_dense_mv_nc` ran rather than falling back to T2).
        let t2_bits = a4_pad.try_matmul(&w4_f32).unwrap().to_bits().unwrap();
        assert_ne!(got4, t2_bits, "{w_dt:?} batch=4 padded K={k} N={n} should execute t1_dense_mv_nc, not T2");
    }
}

#[test]
fn t1_dense_mv_mixed_w16_ineligible_falls_back_to_t2_exact_and_autodiff_refused() {
    for w_dt in [Dtype::F16, Dtype::BF16] {
        // 1. N % 4 != 0 -> exact T2 fallback (0-ULP GPU == exact T2 == CPU).
        let a = Array::from_slice(&deterministic_vals(4 * 32, 11, 0.4), &[4, 1, 32], Device::Gpu).unwrap();
        let w = Array::from_slice(&deterministic_vals(4 * 32 * 18, 12, 0.25), &[4, 32, 18], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap();
        let got = a.try_fast_matmul(&w).unwrap().to_bits().unwrap();
        let want_t2 = a.try_matmul(&w.try_astype(Dtype::F32).unwrap()).unwrap().to_bits().unwrap();
        let want_cpu = a.on(Device::Cpu).try_fast_matmul(&w.on(Device::Cpu)).unwrap().to_bits().unwrap();
        assert_eq!(got, want_t2, "{w_dt:?} N=18 ineligible M=1 must fall back 0-ULP to T2 exact");
        assert_eq!(got, want_cpu, "{w_dt:?} N=18 ineligible M=1 GPU != CPU");

        // 2. K-contiguous B (transposed) -> exact T2 fallback (0-ULP).
        let ak = Array::from_slice(&deterministic_vals(64, 21, 0.4), &[1, 64], Device::Gpu).unwrap();
        let wk = Array::from_slice(&deterministic_vals(32 * 64, 22, 0.25), &[32, 64], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap()
            .try_t()
            .unwrap();
        let got_k = ak.try_fast_matmul(&wk).unwrap().to_bits().unwrap();
        let want_k = ak.try_matmul(&wk.try_astype(Dtype::F32).unwrap()).unwrap().to_bits().unwrap();
        assert_eq!(got_k, want_k, "{w_dt:?} K-contiguous mixed M=1 must fall back 0-ULP to T2 exact");

        // 3. Unaligned offset (b_off = 2) -> exact T2 fallback (0-ULP).
        let au = Array::from_slice(&deterministic_vals(32, 31, 0.4), &[1, 32], Device::Gpu).unwrap();
        let wu = Array::from_slice(&deterministic_vals(32 * 20, 32, 0.25), &[32, 20], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap()
            .try_slice(1, 2, 18)
            .unwrap();
        let got_u = au.try_fast_matmul(&wu).unwrap().to_bits().unwrap();
        let want_u = au.try_matmul(&wu.try_astype(Dtype::F32).unwrap()).unwrap().to_bits().unwrap();
        assert_eq!(got_u, want_u, "{w_dt:?} unaligned offset mixed M=1 must fall back 0-ULP to T2 exact");

        // 4. K == 0 -> exact T2 fallback (0-ULP zeros).
        let az = Array::from_slice(&[], &[2, 1, 0], Device::Gpu).unwrap();
        let wz = Array::from_slice(&[], &[2, 0, 16], Device::Gpu)
            .unwrap()
            .try_astype(w_dt)
            .unwrap();
        let got_z = az.try_fast_matmul(&wz).unwrap().to_bits().unwrap();
        assert_eq!(got_z, vec![0u32; 32], "{w_dt:?} K=0 must produce exact +0.0");

        // 5. M > 1 (prefill / batch decode / MTP verify): widens B to F32 scratch and matches F32-widened Fast 0-ULP.
        for m in [4usize, 16, 36] {
            let am = Array::from_slice(&deterministic_vals(2 * m * 64, 40 + m as u64, 0.25), &[2, m, 64], Device::Gpu).unwrap();
            let wm = Array::from_slice(&deterministic_vals(2 * 64 * 64, 50 + m as u64, 0.25), &[2, 64, 64], Device::Gpu)
                .unwrap()
                .try_astype(w_dt)
                .unwrap();
            let got_m = am.try_fast_matmul(&wm).unwrap().to_bits().unwrap();
            let want_m = am.try_fast_matmul(&wm.try_astype(Dtype::F32).unwrap()).unwrap().to_bits().unwrap();
            assert_eq!(got_m, want_m, "{w_dt:?} M={m} mixed FastMatmul must match F32-widened Fast 0-ULP");
        }

        // 6. Autodiff through mixed FastMatmul is refused with exact pinned message.
        let err = rustymetal::grad::value_and_grad(
            |xs| xs[0].try_fast_matmul(&xs[1])?.try_sum(-1)?.try_sum(-1),
            &[au.clone(), wu.clone()],
        );
        let msg = err.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(msg.contains("autodiff requires ExecMode::Exact (T2)"), "unexpected autodiff error: {msg:?}");

        // 7. T2 `try_matmul` continues to reject mixed dtypes directly.
        assert!(a.try_matmul(&w).is_err(), "{w_dt:?}: T2 try_matmul must still reject mixed dtypes");
    }
}
