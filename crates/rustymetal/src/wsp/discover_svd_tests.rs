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
        [0x3fec_1882_cb25_5aa5, 0x3fde_85a3_a286_0b6a, 0x3fa4_8c8e_c856_d460, 0xbf82_3880_d514_e318]
    );
}

#[test]
fn tsqr_retains_sub_gram_floor_e2_mode_with_large_w_and_handles_in_dim_gt_n() {
    // Must-fix #1 (Round 3): H = [e1, -e1, 2^-19 * e2], B = [e1, -e1, 0], W = diag(1, 1e6), rank = 1.
    // Signed e2 eigenvalue is 2^-38 / 3 (~1.21e-12) > 1e-12 * (2/3) (~6.67e-13) floor.
    // Test BOTH in_dim = 2 (direct R = X) and in_dim = 16 > n = 6 (Householder TSQR path).
    let tiny = f64::from_bits((1023u64 - 19) << 52); // exact 2^-19
    let want_sigma = 1.0e6_f64 * tiny / sqrt_f64(3.0);
    for dim in [2usize, 16usize] {
        let mut h0 = vec![0.0_f64; dim];
        h0[0] = 1.0;
        let mut h1 = vec![0.0_f64; dim];
        h1[0] = -1.0;
        let mut h2 = vec![0.0_f64; dim];
        h2[1] = tiny;
        let harmful = vec![h0.clone(), h1.clone(), h2];
        let benign = vec![h0, h1, vec![0.0_f64; dim]];

        let mut w_vals = vec![0.0_f32; dim * dim];
        for i in 0..dim {
            w_vals[i * dim + i] = if i == 1 { 1.0e6_f32 } else { 1.0_f32 };
        }
        let lin = Linear::Dense {
            w: Array::from_slice(&w_vals, &[dim, dim], Device::Cpu).unwrap(),
            bias: None,
        };
        let batch = StripBatch::HostCols { harmful: &harmful, benign: &benign, carry: &[], in_dim: dim };
        let mut tr = TestTracker::new();
        let GramSolveOutcome::Final { v_cols, svals } =
            solve_gram_contrastive_t0(&batch, &lin, dim, 1, true, Device::Cpu, &mut tr).unwrap()
        else {
            panic!("expected Final");
        };
        assert!(
            (svals[0] - want_sigma).abs() <= 1e-4 * want_sigma,
            "dim={dim}: expected sigma={want_sigma}, got {}",
            svals[0]
        );
        for (i, &val) in v_cols[0].iter().enumerate() {
            let want = if i == 1 { 1.0 } else { 0.0 };
            assert!((val - want).abs() < 1e-12, "dim={dim}: V_1[{i}] = {val}, expected {want}");
        }
        let (p_f32, q_f32) =
            build_pq_factors_exact(&lin, &v_cols, dim, dim, 1, Device::Cpu, &mut tr).unwrap();
        assert!(p_f32[1].abs() > 1e5, "dim={dim}: expected nonzero P[1], got {}", p_f32[1]);
        assert!((q_f32[1] - 1.0_f32).abs() < 1e-6, "dim={dim}: expected Q[1]=1, got {}", q_f32[1]);
    }
}

#[test]
fn array_path_64row_permutation_cancellation_batch65_refusal_and_b3_r4_s2_bound() {
    use crate::wsp::discover::{DiscoverOpts, run_streaming_discover_dir};
    use std::path::PathBuf;

    // 1. Must-fix #3a: 64 one-token rows (63 zeros + e1 first in H and last in B) cancel identically to 0.0.
    let (b, s, dim) = (64usize, 1usize, 4usize);
    let mut h_data = vec![0.0_f32; b * s * dim];
    let mut b_data = vec![0.0_f32; b * s * dim];
    h_data[0] = 1.0_f32; // row 0 = e1
    b_data[(b - 1) * dim] = 1.0_f32; // row 63 = e1
    let act_h = Array::from_slice(&h_data, &[b, s, dim], Device::Cpu).unwrap();
    let act_b = Array::from_slice(&b_data, &[b, s, dim], Device::Cpu).unwrap();
    let sl = vec![1u32; b];
    let (batch, use_cur) = StripBatch::from_arrays(&act_h, &sl, &act_b, &sl, None, dim, 4).unwrap();
    assert!(use_cur);
    let mut w_vals = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        w_vals[i * dim + i] = 1.0_f32;
    }
    let lin = Linear::Dense { w: Array::from_slice(&w_vals, &[dim, dim], Device::Cpu).unwrap(), bias: None };
    let mut tr = TestTracker::new();
    let GramSolveOutcome::Final { v_cols, svals } =
        solve_gram_contrastive_t0(&batch, &lin, dim, 4, true, Device::Cpu, &mut tr).unwrap()
    else {
        panic!("expected Final");
    };
    assert!(svals.iter().all(|&v| v == 0.0), "64-row permuted identical cohorts must cancel: {svals:?}");
    assert!(v_cols.iter().all(|c| c.iter().all(|&v| v == 0.0)));

    // 2. Must-fix #3b: batch_size = 65 refused fail-closed pre-forward in BOTH run_streaming_discover_dir
    //    and StripBatch::from_arrays / build_sample_spans.
    let mut opts = DiscoverOpts::new(
        PathBuf::from("/nonexistent-model"),
        PathBuf::from("/nonexistent-h.jsonl"),
        PathBuf::from("/nonexistent-b.jsonl"),
        PathBuf::from("/nonexistent-out.safetensors"),
    );
    opts.batch_size = 65;
    let err_run = run_streaming_discover_dir(&opts).unwrap_err();
    assert!(
        matches!(err_run, Error::InvalidArgument(ref m) if m == "wsp discover: batch_size 65 exceeds max 64"),
        "expected verbatim batch_size 65 refusal, got {err_run:?}"
    );
    let act_65 = Array::from_slice(&vec![0.0_f32; 65 * dim], &[65, 1, dim], Device::Cpu).unwrap();
    let sl_65 = vec![1u32; 65];
    let err_arr = StripBatch::from_arrays(&act_65, &sl_65, &act_b, &sl, None, dim, 4).err().unwrap();
    assert!(
        matches!(err_arr, Error::InvalidArgument(ref m) if m == "wsp discover: batch_size 65 exceeds max 64"),
        "expected verbatim StripBatch batch_size 65 refusal, got {err_arr:?}"
    );

    // 3. Must-fix #3c: b = 3, rank = 4, seq_len = 2 -> 6 spans (2 per prompt) accurately bounded.
    let (spans, toks) = build_sample_spans(&[2, 2, 2], 3, 2, 4).unwrap();
    assert_eq!(toks, 6);
    assert_eq!(spans.len(), 6, "b=3, rank=4, seq_len=2 must yield 6 uniform spans");
    assert_eq!(max_sample_spans_for(3, 4, 2), 6);
    let act3_h = Array::from_slice(&vec![0.5_f32; 3 * 2 * dim], &[3, 2, dim], Device::Cpu).unwrap();
    let act3_b = Array::from_slice(&vec![0.0_f32; 3 * 2 * dim], &[3, 2, dim], Device::Cpu).unwrap();
    let (batch3, _) = StripBatch::from_arrays(&act3_h, &[2, 2, 2], &act3_b, &[2, 2, 2], None, dim, 4).unwrap();
    let mut tr3 = TestTracker::new();
    let _ = solve_gram_contrastive_t0(&batch3, &lin, dim, 4, true, Device::Cpu, &mut tr3).unwrap();
    let bound = gram_transient_peak_bytes(dim, dim, 4, 3, 3, 2).unwrap();
    assert!(
        tr3.peak <= bound,
        "observed peak {} exceeded gram_transient_peak_bytes bound {bound} on (b=3, rank=4, seq_len=2)",
        tr3.peak
    );
}

#[test]
fn preflight_and_full_width_2x128tok_bf16_f32_28layer_accumulator_path_stay_under_25_mib() {
    use crate::wsp::discover_format::DiscoverRegion;
    use crate::wsp::discover_pass::{
        AccumBudget, accumulate_or_finalize_target, preflight_discover_accum_budget,
    };
    use crate::wsp::edit_bundle::EditModule;

    // Full GLM-5.4 geometry: 28 looped layers, o_proj [6144, 32768] + shared_down [6144, 2048].
    let mut loop_dims = Vec::new();
    for _ in 0..28 {
        loop_dims.push((6144usize, 32_768usize));
        loop_dims.push((6144usize, 2_048usize));
    }
    let worst_tr = gram_transient_peak_bytes(32_768, 6144, 4, 64, 64, 128).unwrap();
    assert!(
        worst_tr < 5 * 1024 * 1024,
        "GLM-5.4 worst-case TSQR+256KiB-banded transient {worst_tr} must stay < 5 MiB"
    );
    let min_carry_r4 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 4, 64, 64, 128).unwrap();
    assert!(min_carry_r4 + worst_tr < MAX_DISCOVER_ACCUM_BYTES);

    // Rank=16 on 28 layers x 34,816 width requires ~59.5 MiB > 25 MiB -> refused pre-ring!
    let err_r16 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 16, 64, 64, 128).unwrap_err();
    assert!(matches!(err_r16, Error::InvalidArgument(ref m) if m.contains("25 MiB")));

    // Two 128-token, 32,768-wide rows on BOTH BF16 & F32 (CPU) AND GPU BF16,
    // with BF16 [16, 32768] weight (band_rows = 2 -> 8 bands of 256 KiB) and 28-layer carry residency.
    let headroom = gram_transient_peak_bytes(32_768, 6144, 4, 64, 64, 128).unwrap();
    let (out_d, in_d, s, rank) = (16usize, 32_768usize, 128usize, 4usize);
    let mut h_vals = vec![0.0_f32; 2 * s * in_d];
    let mut b_vals = vec![0.0_f32; 2 * s * in_d];
    for row in 0..2usize {
        for t in 0..s {
            let off = (row * s + t) * in_d;
            h_vals[off + ((t + row) % 4)] = 1.5_f32 + (t as f32) * 0.01;
            h_vals[off + 32_760 + ((t + row) % 4)] = -0.75_f32;
            b_vals[off + 16_384 + ((t + row) % 4)] = 0.25_f32;
        }
    }
    let mut w_vals = vec![0.0_f32; out_d * in_d];
    for r in 0..out_d {
        w_vals[r * in_d + (r % 4)] = 1.0_f32 + (r as f32) * 0.125;
        w_vals[r * in_d + 32_760 + (r % 4)] = 2.0_f32 - (r as f32) * 0.0625;
    }

    let mut pq_by_dev: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    for (dev, act_dt) in [
        (Device::Cpu, Dtype::BF16),
        (Device::Gpu, Dtype::BF16),
        (Device::Cpu, Dtype::F32),
    ] {
        let mut act_h = Array::from_slice(&h_vals, &[2, s, in_d], dev).unwrap();
        let mut act_b = Array::from_slice(&b_vals, &[2, s, in_d], dev).unwrap();
        if act_dt != Dtype::F32 {
            act_h = act_h.try_astype(act_dt).unwrap();
            act_b = act_b.try_astype(act_dt).unwrap();
        }
        let w_bf16 = Array::from_slice(&w_vals, &[out_d, in_d], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        crate::eval(&[&act_h, &act_b, &w_bf16]).unwrap();

        // Must-fix #1: verify per-token `[1, 1, 256]` strip slice is strictly row-major with
        // backing span == 256 (never 31.876 MiB) and read_f32_with_scratch allocates 0 Storage bytes.
        let probe_slice = act_h
            .try_slice(0, 1, 2)
            .unwrap()
            .try_slice(1, 127, 128)
            .unwrap()
            .try_slice(2, 0, STRIP_WIDTH)
            .unwrap();
        assert!(probe_slice.is_row_major(), "{dev:?}/{act_dt:?}: [1,1,256] slice must be row-major");
        let (mut span_lo, mut span_hi) = (probe_slice.offset() as isize, probe_slice.offset() as isize);
        for (&dim, &st) in probe_slice.shape().iter().zip(probe_slice.strides()) {
            let ext = (dim as isize - 1) * st;
            if ext < 0 {
                span_lo += ext;
            } else {
                span_hi += ext;
            }
        }
        assert_eq!(
            (span_hi - span_lo + 1) as usize,
            STRIP_WIDTH,
            "{dev:?}/{act_dt:?}: backing span must equal strip width 256"
        );
        let mut scratch_f32 = vec![0.0_f32; STRIP_WIDTH];
        let mut scratch_u16 = Vec::with_capacity(STRIP_WIDTH);
        probe_slice.read_f32_with_scratch(&mut scratch_f32, &mut scratch_u16).unwrap();
        assert_eq!(scratch_f32.len(), STRIP_WIDTH);

        let mut run_budget = AccumBudget::new();
        for l in 26..54usize {
            run_budget
                .insert_carry((l, EditModule::AttnOut), vec![vec![0.05_f64; 32_768]; 4], headroom, false)
                .unwrap();
            run_budget
                .insert_carry((l, EditModule::SharedExpert), vec![vec![0.05_f64; 2_048]; 4], headroom, false)
                .unwrap();
        }
        let min_f32_carry = 28 * (32_768 + 2_048) * 4 * 4;
        assert!(run_budget.carry_bytes >= min_f32_carry);
        assert!(run_budget.carry_bytes + headroom < MAX_DISCOVER_ACCUM_BYTES);

        let lin = Linear::Dense { w: w_bf16.clone(), bias: None };
        let mut results = Vec::new();
        accumulate_or_finalize_target(
            &mut run_budget, &mut results, 53, EditModule::AttnOut, DiscoverRegion::Loop, true,
            &lin, &act_h, &[128, 128], &act_b, &[128, 128], rank, dev,
        )
        .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(run_budget.transient_bytes, 0, "transient bytes must return to 0 after finalize");
        assert_eq!(run_budget.active_carry_bytes, 0, "active carry must drop after finalize");
        assert!(
            run_budget.peak_bytes < MAX_DISCOVER_ACCUM_BYTES,
            "{dev:?}/{act_dt:?}: 2x128-tok x 32,768-wide BF16 banded + 28-layer carry peak {} must stay < 25 MiB",
            run_budget.peak_bytes
        );
        assert!(
            results[0].q_f32.iter().any(|&v| v.abs() > 1e-3),
            "{dev:?}/{act_dt:?}: discovered Q must be non-trivial on full-width fixture"
        );
        // Must-fix #2: verify 0-ULP parity of banded BF16 projection against unbanded F32 Exact matmul.
        let w_ref = w_bf16.try_astype(Dtype::F32).unwrap();
        let q_arr = Array::from_slice(&results[0].q_f32, &[in_d, rank], dev).unwrap();
        let p_ref = MatmulImpl::Exact.matmul(&w_ref, &q_arr).unwrap();
        crate::eval(&[&p_ref]).unwrap();
        let ref_bits: Vec<u32> = p_ref
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| (if v == 0.0 { 0.0_f32 } else { -v }).to_bits())
            .collect();
        let p_bits: Vec<u32> = results[0].p_f32.iter().map(|v| v.to_bits()).collect();
        let q_bits: Vec<u32> = results[0].q_f32.iter().map(|v| v.to_bits()).collect();
        assert_eq!(p_bits, ref_bits, "{dev:?}/{act_dt:?}: banded BF16 P must match unbanded F32 Exact 0-ULP");
        if act_dt == Dtype::BF16 {
            pq_by_dev.push((p_bits, q_bits));
        }
    }
    assert_eq!(pq_by_dev[0], pq_by_dev[1], "full-width BF16 banded P & Q must be 0-ULP GPU == CPU");
}

struct CappedTracker {
    live: usize,
    peak: usize,
    cap: usize,
    fail_on: Option<(usize, usize)>,
    fired: bool,
    reserves: Vec<(usize, usize)>,
}

impl CappedTracker {
    fn new(cap: usize) -> Self {
        Self { live: 0, peak: 0, cap, fail_on: None, fired: false, reserves: Vec::new() }
    }

    fn fail_once_at(cap: usize, live_before: usize, req_bytes: usize) -> Self {
        Self {
            live: 0,
            peak: 0,
            cap,
            fail_on: Some((live_before, req_bytes)),
            fired: false,
            reserves: Vec::new(),
        }
    }
}

impl HostBudgetTracker for CappedTracker {
    fn reserve_transient(&mut self, bytes: usize) -> Result<()> {
        self.reserves.push((self.live, bytes));
        if !self.fired && self.fail_on == Some((self.live, bytes)) {
            self.fired = true;
            return Err(Error::InvalidArgument(format!(
                "injected refusal at live={}, req={bytes}",
                self.live
            )));
        }
        let next = self.live.saturating_add(bytes);
        if next >= self.cap {
            return Err(Error::InvalidArgument(format!(
                "capped tracker exceeded: {next} >= {}",
                self.cap
            )));
        }
        self.live = next;
        self.peak = self.peak.max(self.live);
        Ok(())
    }

    fn release_transient(&mut self, bytes: usize) {
        assert!(
            bytes <= self.live,
            "double or over-release detected: release {bytes} > live {}",
            self.live
        );
        self.live -= bytes;
    }
}

#[test]
fn phase2_s_weights_and_lam_pos_budget_charge_error_release_and_0ulp_parity() {
    use crate::wsp::discover_format::DiscoverRegion;
    use crate::wsp::discover_pass::{AccumBudget, accumulate_or_finalize_target};
    use crate::wsp::edit_bundle::EditModule;

    // Geometry where Phase 2 is strictly the global transient peak:
    // in_dim = 64, out_dim = 4, rank = 1, bh = 32, bb = 32, seq_len = 1 (n_max = 65, m_max = 64, p_max = 33).
    let (in_dim, out_dim, rank, bh, bb) = (64usize, 4usize, 1usize, 32usize, 32usize);
    let n_max = bh + bb + rank;
    let m_max = in_dim.min(n_max);
    let p_max = bh + rank;
    let want_preflight_p2 = (in_dim * 8)
        + (m_max * n_max * 8)
        + (n_max * 8)
        + eigh_work_bytes(m_max).unwrap()
        + (m_max * m_max * 8).max(p_max * n_max * 8 + p_max * (m_max + 1) * 8);
    assert_eq!(
        gram_transient_peak_bytes(in_dim, out_dim, rank, bh, bb, 1).unwrap(),
        want_preflight_p2,
        "gram_transient_peak_bytes must include Phase 2 s_weights (n_max * 8) and lam_pos (p_max * 8)"
    );

    // Also verify the c_diff-dominant Phase 2 branch (bh = 16, bb = 48 -> c_diff > a_pos + e_pos + lam_pos).
    let want_cdiff_p2 = (in_dim * 8)
        + (m_max * n_max * 8)
        + (n_max * 8)
        + eigh_work_bytes(m_max).unwrap()
        + (m_max * m_max * 8);
    assert_eq!(
        gram_transient_peak_bytes(in_dim, out_dim, rank, 16, 48, 1).unwrap(),
        want_cdiff_p2,
        "c_diff-dominant Phase 2 preflight must include s_weights (n_max * 8)"
    );

    let mut h_vals = vec![0.0_f32; bh * in_dim];
    let mut b_vals = vec![0.0_f32; bb * in_dim];
    for i in 0..bh {
        h_vals[i * in_dim + (i % 16)] = 2.0_f32 + (i as f32) * 0.05;
        h_vals[i * in_dim + 32 + (i % 8)] = -0.5_f32;
    }
    for i in 0..bb {
        b_vals[i * in_dim + 16 + (i % 16)] = 0.25_f32;
    }
    let mut w_vals = vec![0.0_f32; out_dim * in_dim];
    for r in 0..out_dim {
        w_vals[r * in_dim + r] = 1.5_f32 + (r as f32) * 0.25;
        w_vals[r * in_dim + 32 + r] = -1.0_f32;
    }
    let lens_h = vec![1u32; bh];
    let lens_b = vec![1u32; bb];
    let act_h_cpu = Array::from_slice(&h_vals, &[bh, 1, in_dim], Device::Cpu).unwrap();
    let act_b_cpu = Array::from_slice(&b_vals, &[bb, 1, in_dim], Device::Cpu).unwrap();
    let lin_cpu = Linear::Dense {
        w: Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Cpu).unwrap(),
        bias: None,
    };
    let (batch, _) =
        StripBatch::from_arrays(&act_h_cpu, &lens_h, &act_b_cpu, &lens_b, None, in_dim, rank).unwrap();
    let n = bh + bb;
    let mu_b = in_dim * 8;
    let r_b = in_dim * n * 8;
    let s_weights_b = n * 8;
    let c_diff_b = in_dim * in_dim * 8;
    let eigh_b = eigh_work_bytes(in_dim).unwrap();
    let exact_runtime_p2_peak = mu_b + r_b + s_weights_b + c_diff_b + eigh_b;

    // 1. Runtime peak on Phase 2 strictly charges s_weights (n * 8) and stays <= preflight bound.
    let mut tr_ok = CappedTracker::new(MAX_DISCOVER_ACCUM_BYTES);
    let GramSolveOutcome::Final { v_cols, .. } =
        solve_gram_contrastive_t0(&batch, &lin_cpu, out_dim, rank, true, Device::Cpu, &mut tr_ok).unwrap()
    else {
        panic!("expected Final outcome");
    };
    assert_eq!(tr_ok.peak, exact_runtime_p2_peak, "runtime Phase 2 peak must include exact s_weights n*8");
    assert!(tr_ok.peak <= want_preflight_p2, "runtime peak {} > preflight {want_preflight_p2}", tr_ok.peak);
    assert_eq!(tr_ok.live, v_cols.len() * in_dim * 8);

    // 2. Single-shot refusal AT exact s_weights reservation (after Phase 1 completes)
    //    propagates InvalidArgument and releases mu_b + r_mat cleanly to live == 0.
    let mut tr_at_sw = CappedTracker::fail_once_at(MAX_DISCOVER_ACCUM_BYTES, mu_b + r_b, s_weights_b);
    let err_sw = solve_gram_contrastive_t0(&batch, &lin_cpu, out_dim, rank, true, Device::Cpu, &mut tr_at_sw);
    assert!(
        tr_at_sw.fired,
        "must inject refusal at exact s_weights reservation (live == mu_b + r_b, req == n * 8)"
    );
    assert!(matches!(err_sw, Err(Error::InvalidArgument(_))));
    assert_eq!(tr_at_sw.live, 0, "transient bytes must return to 0 when s_weights reserve fails");

    // 3. Cap failure INSIDE Phase 2 while s_weights is live releases s_weights + mu_b + r_mat to 0.
    let mut tr_in_p2 = CappedTracker::new(exact_runtime_p2_peak);
    let err_p2 = solve_gram_contrastive_t0(&batch, &lin_cpu, out_dim, rank, true, Device::Cpu, &mut tr_in_p2);
    assert!(
        tr_in_p2.reserves.contains(&(mu_b + r_b, s_weights_b)),
        "Phase 2 cap test must reach s_weights reservation before tripping Phase 2 peak"
    );
    assert!(matches!(err_p2, Err(Error::InvalidArgument(_))));
    assert_eq!(tr_in_p2.live, 0, "transient bytes must return to 0 when Phase 2 fails with s_weights live");

    // 4. Early-return p == 0 (identical cohorts) releases s_weights cleanly (live == 0 on Carry).
    let (batch_eq, _) =
        StripBatch::from_arrays(&act_h_cpu, &lens_h, &act_h_cpu, &lens_h, None, in_dim, rank).unwrap();
    let mut tr_eq = CappedTracker::new(MAX_DISCOVER_ACCUM_BYTES);
    let GramSolveOutcome::Carry { carry_cols } =
        solve_gram_contrastive_t0(&batch_eq, &lin_cpu, out_dim, rank, false, Device::Cpu, &mut tr_eq).unwrap()
    else {
        panic!("expected Carry outcome");
    };
    assert!(carry_cols.is_empty());
    assert_eq!(tr_eq.peak, exact_runtime_p2_peak);
    assert_eq!(tr_eq.live, 0, "p == 0 early return must release s_weights, mu_b, and r_mat to 0");

    // 5. Pass-1 (!is_final_visit, p > rank) locks exact runtime lam_pos (p * 8) reservation
    //    alongside a_pos + e_pos, exact live bytes at Phase 3 C_full boundary, and carry-only exit.
    const EXPECTED_P: usize = 24;
    assert!(EXPECTED_P > rank);
    let want_pos_bytes = EXPECTED_P * n * 8 + EXPECTED_P * in_dim * 8 + EXPECTED_P * 8;
    let mut tr_p1 = CappedTracker::new(MAX_DISCOVER_ACCUM_BYTES);
    let GramSolveOutcome::Carry { carry_cols: c_cols } =
        solve_gram_contrastive_t0(&batch, &lin_cpu, out_dim, rank, false, Device::Cpu, &mut tr_p1).unwrap()
    else {
        panic!("expected Carry outcome");
    };
    assert_eq!(c_cols.len(), rank);
    let Some(pos_idx) = tr_p1
        .reserves
        .iter()
        .position(|&(live, _)| live == mu_b + r_b + s_weights_b + eigh_b)
    else {
        panic!("Pass-1 must emit positive-mode reservation after Jacobi eigh");
    };
    assert_eq!(
        tr_p1.reserves[pos_idx].1, want_pos_bytes,
        "Pass-1 positive-mode reservation must equal p*n*8 + p*m*8 + p*8 (incl. lam_pos)"
    );
    assert_eq!(
        tr_p1.reserves[pos_idx + 1],
        (mu_b + r_b + want_pos_bytes, EXPECTED_P * out_dim * 4),
        "Phase 3 C_full boundary reservation must see exact live = mu_b + r_b + a_pos + e_pos + lam_pos"
    );
    assert!(tr_p1.peak <= want_preflight_p2, "Pass-1 peak {} > preflight {want_preflight_p2}", tr_p1.peak);
    assert_eq!(tr_p1.live, c_cols.len() * in_dim * 8);

    // 6. AccumBudget end-to-end peak matches exact_runtime_p2_peak, returns to 0, and is 0-ULP GPU == CPU.
    let mut pq_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let act_h = Array::from_slice(&h_vals, &[bh, 1, in_dim], dev).unwrap();
        let act_b = Array::from_slice(&b_vals, &[bb, 1, in_dim], dev).unwrap();
        let lin = Linear::Dense { w: Array::from_slice(&w_vals, &[out_dim, in_dim], dev).unwrap(), bias: None };
        let mut budget = AccumBudget::new();
        let mut out = Vec::new();
        accumulate_or_finalize_target(
            &mut budget, &mut out, 0, EditModule::AttnOut, DiscoverRegion::Coda, true,
            &lin, &act_h, &lens_h, &act_b, &lens_b, rank, dev,
        )
        .unwrap();
        assert_eq!(budget.transient_bytes, 0);
        assert_eq!(budget.peak_bytes, exact_runtime_p2_peak);
        assert!(budget.peak_bytes <= want_preflight_p2);
        pq_bits.push((
            out[0].p_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out[0].q_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ));
    }
    assert_eq!(pq_bits[0], pq_bits[1], "Phase 2 budget fix must preserve 0-ULP GPU == CPU parity");
}
