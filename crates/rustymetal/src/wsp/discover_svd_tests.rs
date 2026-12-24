//! Unit tests for exact T0 `f64` feature-strip Gram-space weight-aware contrastive SVD,
//! 33-mode non-truncation, 64+64 identical-cohort cancellation, and 64-bit hex goldens.

use super::*;
use crate::wsp::discover_format::MAX_DISCOVER_ACCUM_BYTES;

struct TestTracker {
    live: usize,
    peak: usize,
}

impl TestTracker {
    fn new() -> Self {
        Self { live: 0, peak: 0 }
    }
}

impl HostBudgetTracker for TestTracker {
    fn reserve_transient(&mut self, bytes: usize) -> Result<()> {
        self.live = self.live.saturating_add(bytes);
        self.peak = self.peak.max(self.live);
        if self.live >= MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::InvalidArgument(format!("test budget exceeded: {}", self.live)));
        }
        Ok(())
    }

    fn release_transient(&mut self, bytes: usize) {
        self.live = self.live.saturating_sub(bytes);
    }
}

#[test]
fn weight_aware_svd_selects_e2_on_diag2_1_with_w_diag1_10_rank1() {
    // Sigma_pos = diag(2, 1), W = diag(1, 10), rank = 1.
    // Input covariance leads on e1 (lambda=2 > 1), while W * F_pos = diag(sqrt(2), 10) leads on e2.
    let w = Array::from_slice(&[1.0_f32, 0.0, 0.0, 10.0], &[2, 2], Device::Cpu).unwrap();
    let lin = Linear::Dense { w, bias: None };
    let harmful = vec![vec![2.0, 0.0], vec![0.0, sqrt_f64(2.0)]];
    let benign = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let batch = StripBatch::HostCols { harmful: &harmful, benign: &benign, carry: &[], in_dim: 2 };
    let mut tr = TestTracker::new();
    let GramSolveOutcome::Final { v_cols, svals } =
        solve_gram_contrastive_t0(&batch, &lin, 2, 1, true, Device::Cpu, &mut tr).unwrap()
    else {
        panic!("expected Final outcome");
    };
    assert!((svals[0] - 10.0).abs() < 1e-6, "expected singular value 10.0, got {}", svals[0]);
    assert!(v_cols[0][0].abs() < 1e-12, "e1 component must be 0, got {}", v_cols[0][0]);
    assert!((v_cols[0][1] - 1.0).abs() < 1e-12, "must select e2=[0,1], got {:?}", v_cols[0]);
}

#[test]
fn weight_aware_gram_selects_e33_among_33_orthogonal_modes_with_w_diag_100() {
    // Must-fix #1a: 33 orthogonal harmful vectors (2*e1..2*e32, e33), zero benign,
    // W = diag(1, ..., 1, 100), rank = 1 -> must NOT truncate e33 before applying W!
    let dim = 33usize;
    let mut harmful = Vec::with_capacity(dim);
    for i in 0..dim {
        let mut v = vec![0.0_f64; dim];
        v[i] = if i < 32 { 2.0_f64 } else { 1.0_f64 };
        harmful.push(v);
    }
    let mut w_vals = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        w_vals[i * dim + i] = if i < 32 { 1.0_f32 } else { 100.0_f32 };
    }
    let lin = Linear::Dense {
        w: Array::from_slice(&w_vals, &[dim, dim], Device::Cpu).unwrap(),
        bias: None,
    };
    let batch = StripBatch::HostCols { harmful: &harmful, benign: &[], carry: &[], in_dim: dim };
    let mut tr = TestTracker::new();
    let GramSolveOutcome::Final { v_cols, svals } =
        solve_gram_contrastive_t0(&batch, &lin, dim, 1, true, Device::Cpu, &mut tr).unwrap()
    else {
        panic!("expected Final outcome");
    };
    let want_sigma = 100.0_f64 / sqrt_f64(33.0);
    assert!(
        (svals[0] - want_sigma).abs() < 1e-5,
        "expected sigma = 100/sqrt(33) = {want_sigma}, got {}",
        svals[0]
    );
    for (i, &val) in v_cols[0].iter().enumerate() {
        let want = if i == 32 { 1.0 } else { 0.0 };
        assert!((val - want).abs() < 1e-12, "V_1[{i}] = {val}, expected {want}");
    }
}

#[test]
fn identical_64x64_width36_dense_cohorts_cancel_identically_to_zero() {
    // Must-fix #1b: 64 harmful then 64 identical centered dense vectors of width 36
    // (state = 7, state = state * 6364136223846793005 + 1, (state >> 56) - 128, feature-mean centered).
    let (n_rows, dim) = (64usize, 36usize);
    let mut state: u64 = 7;
    let mut rows = vec![vec![0.0_f64; dim]; n_rows];
    for row in &mut rows {
        for slot in row.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = ((state >> 56) as f64) - 128.0_f64;
        }
    }
    // Feature-mean center across all 64 rows.
    for c in 0..dim {
        let mean: f64 = rows.iter().map(|r| r[c]).sum::<f64>() / (n_rows as f64);
        for r in &mut rows {
            r[c] -= mean;
        }
    }
    let mut w_vals = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        w_vals[i * dim + i] = 1.0_f32;
    }
    let lin = Linear::Dense {
        w: Array::from_slice(&w_vals, &[dim, dim], Device::Cpu).unwrap(),
        bias: None,
    };

    // Identical order (64 harmful, 64 identical benign) AND reversed benign order must both cancel to 0.
    let mut rev_rows = rows.clone();
    rev_rows.reverse();
    for (tag, benign_slice) in [("same_order", &rows[..]), ("reversed_order", &rev_rows[..])] {
        let batch = StripBatch::HostCols {
            harmful: &rows,
            benign: benign_slice,
            carry: &[],
            in_dim: dim,
        };
        let mut tr = TestTracker::new();
        let GramSolveOutcome::Final { v_cols, svals } =
            solve_gram_contrastive_t0(&batch, &lin, dim, 4, true, Device::Cpu, &mut tr).unwrap()
        else {
            panic!("expected Final outcome");
        };
        assert!(
            svals.iter().all(|&s| s == 0.0),
            "{tag}: identical 64x64 width-36 cohorts must cancel to zero svals, got {svals:?}"
        );
        assert!(
            v_cols.iter().all(|c| c.iter().all(|&v| v == 0.0)),
            "{tag}: identical 64x64 width-36 cohorts must emit exact 0.0 V factors"
        );
    }
}

#[test]
fn contrastive_svd_recovers_exact_rank_r_subspace_cancels_on_span_and_matches_t0_hex_goldens() {
    let (out_dim, in_dim, rank) = (6usize, 8, 3);
    let w_vals: Vec<f32> = (0..(out_dim * in_dim))
        .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let w = Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Cpu).unwrap();
    let lin = Linear::Dense { w, bias: None };

    let mut harmful = Vec::new();
    for s in 0..6usize {
        let mut col = vec![0.0_f64; in_dim];
        let a = (s as f64) + 1.0;
        let b = ((s * 3 + 1) % 5) as f64 - 2.0;
        let c = if s % 2 == 0 { 1.5 } else { -1.0 };
        col[0] = a;
        col[1] = 0.5 * a + b;
        col[2] = b - 0.25 * c;
        col[3] = c;
        harmful.push(col);
    }
    let benign = vec![vec![0.0_f64; in_dim]];
    let batch = StripBatch::HostCols { harmful: &harmful, benign: &benign, carry: &[], in_dim };

    let mut tr_cpu = TestTracker::new();
    let GramSolveOutcome::Final { v_cols, svals } =
        solve_gram_contrastive_t0(&batch, &lin, out_dim, rank, true, Device::Cpu, &mut tr_cpu).unwrap()
    else {
        panic!("expected Final");
    };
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
    let (p_f32, q_f32) =
        build_pq_factors_exact(&lin, &v_cols, out_dim, in_dim, rank, Device::Cpu, &mut tr_cpu).unwrap();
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

    // Verify GPU == CPU 0-ULP on solve_gram_contrastive_t0 & build_pq_factors_exact.
    let w_gpu = Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Gpu).unwrap();
    let lin_gpu = Linear::Dense { w: w_gpu, bias: None };
    let mut tr_gpu = TestTracker::new();
    let GramSolveOutcome::Final { v_cols: v_gpu, svals: s_gpu } =
        solve_gram_contrastive_t0(&batch, &lin_gpu, out_dim, rank, true, Device::Gpu, &mut tr_gpu).unwrap()
    else {
        panic!("expected Final");
    };
    let (p_gpu, q_gpu) =
        build_pq_factors_exact(&lin_gpu, &v_gpu, out_dim, in_dim, rank, Device::Gpu, &mut tr_gpu).unwrap();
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
    assert_eq!(sv_bits, [0x4017_84c9_e065_f528, 0x4007_b559_6a14_053b, 0x3ff8_d582_208f_8da2]);
    assert_eq!(
        v0_bits,
        [0x3fec_1882_cb25_5aa5, 0x3fde_85a3_a286_0b6a, 0x3fa4_8c8e_c856_d460, 0xbf82_3880_d514_e368]
    );
}
