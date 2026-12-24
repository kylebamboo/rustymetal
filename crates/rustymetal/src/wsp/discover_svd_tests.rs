//! Unit tests for T0 `f64` streaming incremental QR sketch, weight-aware contrastive SVD,
//! full-width `in_dim = 32,768` (`64 + 64` columns) `< 25 MiB` budget, and 64-bit hex goldens.

use super::*;
use crate::wsp::discover_format::MAX_DISCOVER_ACCUM_BYTES;

#[test]
fn weight_aware_svd_selects_e2_on_diag2_1_with_w_diag1_10_rank1() {
    // Must-fix #2: Sigma_pos = diag(2, 1), W = diag(1, 10), rank = 1.
    // Input covariance leads on e1 (lambda=2 > 1), while W * F_pos = diag(sqrt(2), 10) leads on e2.
    let w = Array::from_slice(&[1.0_f32, 0.0, 0.0, 10.0], &[2, 2], Device::Cpu).unwrap();
    let lin = Linear::Dense { w, bias: None };

    let mut sk = IncrementalContrastSketch::new(2, 8).unwrap();
    // 2 harmful samples: [2, 0] and [0, sqrt(2)] -> (1/2) sum x x^T = diag(2, 1).
    // 2 zero benign samples -> D_+ = diag(2, 1).
    sk.push_harmful(&[2.0, 0.0]).unwrap();
    sk.push_harmful(&[0.0, sqrt_f64(2.0)]).unwrap();
    sk.push_benign(&[0.0, 0.0]).unwrap();
    sk.push_benign(&[0.0, 0.0]).unwrap();

    let (q_pos, pos_evals) = sk.into_positive_basis().unwrap();
    assert_eq!(q_pos.len(), 2, "must retain both positive modes before multiplying by W");

    let (v_cols, svals) =
        weight_aware_contrastive_svd_t0(&q_pos, &pos_evals, &lin, 2, 2, 1, Device::Cpu).unwrap();
    assert!((svals[0] - 10.0).abs() < 1e-12, "expected singular value 10.0, got {}", svals[0]);
    assert!(v_cols[0][0].abs() < 1e-12, "e1 component must be 0, got {}", v_cols[0][0]);
    assert!((v_cols[0][1] - 1.0).abs() < 1e-12, "must select e2=[0,1], got {:?}", v_cols[0]);
}

#[test]
fn contrastive_svd_recovers_exact_rank_r_subspace_cancels_on_span_and_matches_t0_hex_goldens() {
    let (out_dim, in_dim, rank) = (6usize, 8, 3);
    let w_vals: Vec<f32> = (0..(out_dim * in_dim))
        .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let w = Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Cpu).unwrap();
    let lin = Linear::Dense { w, bias: None };

    let mut sk = IncrementalContrastSketch::new(in_dim, 16).unwrap();
    for s in 0..6usize {
        let mut col = vec![0.0_f64; in_dim];
        let a = (s as f64) + 1.0;
        let b = ((s * 3 + 1) % 5) as f64 - 2.0;
        let c = if s % 2 == 0 { 1.5 } else { -1.0 };
        col[0] = a;
        col[1] = 0.5 * a + b;
        col[2] = b - 0.25 * c;
        col[3] = c;
        sk.push_harmful(&col).unwrap();
    }
    sk.push_benign(&vec![0.0_f64; in_dim]).unwrap();

    let (q_pos, pos_evals) = sk.into_positive_basis().unwrap();
    let (v_cols, svals) =
        weight_aware_contrastive_svd_t0(&q_pos, &pos_evals, &lin, in_dim, out_dim, rank, Device::Cpu).unwrap();
    assert!(svals[0] >= svals[1] && svals[1] >= svals[2] && svals[2] > 1e-6);

    // Verify V_r^T V_r == I_r to < 1e-12.
    for i in 0..rank {
        for j in 0..rank {
            let d = dot_f64(&v_cols[i], &v_cols[j]);
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((d - want).abs() < 1e-12, "V^T V [{i},{j}] = {d}");
        }
    }

    // Verify (W + P Q^T) v == 0 on span(V_r) and orthogonal complement untouched.
    let (p_f32, q_f32) = build_pq_factors_exact(&lin, &v_cols, out_dim, in_dim, rank, Device::Cpu).unwrap();
    let mut dw = vec![0.0_f64; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let mut acc = 0.0_f64;
            for k in 0..rank {
                acc += f64::from(p_f32[r * rank + k]) * f64::from(q_f32[c * rank + k]);
            }
            dw[r * in_dim + c] = acc;
        }
    }
    for col in &v_cols {
        for r in 0..out_dim {
            let mut y = 0.0_f64;
            for c in 0..in_dim {
                y += (f64::from(w_vals[r * in_dim + c]) + dw[r * in_dim + c]) * col[c];
            }
            assert!(y.abs() < 1e-5, "expected cancellation on V_r, got {y}");
        }
    }
    let z = [0.0, 0.0, 0.0, 0.0, 1.0, -2.0, 0.5, 3.0];
    for r in 0..out_dim {
        let mut delta_y = 0.0_f64;
        for c in 0..in_dim {
            delta_y += dw[r * in_dim + c] * z[c];
        }
        assert!(delta_y.abs() < 1e-6, "orthogonal complement perturbed by {delta_y}");
    }

    // Verify GPU == CPU 0-ULP on weight_aware_contrastive_svd_t0 & build_pq_factors_exact.
    let w_gpu = Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Gpu).unwrap();
    let lin_gpu = Linear::Dense { w: w_gpu, bias: None };
    let (v_gpu, s_gpu) =
        weight_aware_contrastive_svd_t0(&q_pos, &pos_evals, &lin_gpu, in_dim, out_dim, rank, Device::Gpu).unwrap();
    let (p_gpu, q_gpu) = build_pq_factors_exact(&lin_gpu, &v_gpu, out_dim, in_dim, rank, Device::Gpu).unwrap();
    assert_eq!(
        svals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "T0 singular values must be 0-ULP bit-identical GPU == CPU"
    );
    assert_eq!(
        p_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        p_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "P factors must be 0-ULP bit-identical GPU == CPU"
    );
    assert_eq!(
        q_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        q_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Q factors must be 0-ULP bit-identical GPU == CPU"
    );

    // Pin nontrivial T0 f64 64-bit goldens (locked to exact IEEE-754 hex bits, GPU == CPU 0-ULP).
    let sv_bits: Vec<u64> = svals.iter().map(|v| v.to_bits()).collect();
    let v0_bits: Vec<u64> = v_cols[0][..4].iter().map(|v| v.to_bits()).collect();
    assert_eq!(sv_bits, [0x4017_84ca_09c0_c560, 0x4007_b559_6c44_6133, 0x3ff8_d582_0fc7_cfef]);
    assert_eq!(
        v0_bits,
        [0x3fea_bd75_926b_8e28, 0x3fe0_eada_2263_a031, 0x3fc0_8fc5_c10a_dc6c, 0xbfb2_fa42_e29b_bfc8]
    );
}

#[test]
fn identical_cohorts_cancel_to_zero_and_full_width_32768_64x64_stays_under_25_mib() {
    // 1. Identical harmful & benign distributions cancel cleanly to empty positive basis.
    let mut cols = Vec::new();
    for i in 0..5usize {
        let a = (i as f64) - 2.0;
        let b = ((i * 2 + 1) % 3) as f64 - 1.0;
        cols.push(vec![a, 2.0 * a + b, -b, 0.5 * a - b]);
    }
    let mut sk_eq = IncrementalContrastSketch::new(4, 8).unwrap();
    for c in &cols {
        sk_eq.push_harmful(c).unwrap();
        sk_eq.push_benign(c).unwrap();
    }
    let (q_eq, l_eq) = sk_eq.into_positive_basis().unwrap();
    assert!(q_eq.is_empty() && l_eq.is_empty(), "identical cohorts must cancel to empty");

    // 2. Full-width GLM-5.4 o_proj (`in_dim = 32,768`, 64 harmful + 64 benign columns, q_cap = 20):
    //    must keep live sketch + transient RAM strictly <= 8 MiB (< 25 MiB budget).
    let in_dim = 32_768usize;
    let q_cap = 20usize;
    let peak_est = IncrementalContrastSketch::peak_bytes_for(in_dim, q_cap).unwrap();
    assert!(peak_est <= 8 * 1024 * 1024, "peak_est {peak_est} must be <= 8 MiB");
    assert!(peak_est < MAX_DISCOVER_ACCUM_BYTES);

    let mut sk = IncrementalContrastSketch::new(in_dim, q_cap).unwrap();
    let mut buf = vec![0.0_f64; in_dim];
    let mut max_live = 0usize;
    for p in 0..64usize {
        buf.fill(0.0);
        // Inject 6 distinct harmful modes + shared benign modes across full 32,768 coordinates.
        let m = p % 6;
        let base = m * 512;
        for k in 0..16 {
            buf[base + k] = ((p as f64) + 1.0) * 0.1 * ((k as f64) + 1.0);
        }
        sk.push_harmful(&buf).unwrap();
        max_live = max_live.max(sk.live_bytes());

        buf.fill(0.0);
        let bm = p % 4;
        let bbase = 16_384 + bm * 512;
        for k in 0..16 {
            buf[bbase + k] = ((p as f64) + 1.0) * 0.05;
        }
        sk.push_benign(&buf).unwrap();
        max_live = max_live.max(sk.live_bytes());
    }
    assert!(max_live <= peak_est, "observed live {max_live} exceeded peak_est {peak_est}");
    assert!(max_live < 8 * 1024 * 1024, "live sketch {max_live} must stay < 8 MiB at in_dim=32768");
    let (q_pos, lams) = sk.into_positive_basis().unwrap();
    assert_eq!(q_pos.len(), 6, "must recover all 6 harmful modes across 32,768 width");
    assert!(lams.iter().all(|&v| v > 0.0 && v.is_finite()));
}
