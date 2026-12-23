#![forbid(unsafe_code)]
#![allow(unused_variables)]
use reference::ops::sqrt_f64;
use rustymetal::prune_ridge::{
    accumulate_delta_ridge_microbatch_f32_to_f64, CholeskyError, PackedTileCholesky, NB,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1_u32 << 24) as f32);
        2.0_f32 * u - 1.0_f32
    }
}

fn clone_packed(src: &PackedTileCholesky) -> PackedTileCholesky {
    let n = src.dim();
    let nt = n.div_ceil(NB);
    let mut dst = PackedTileCholesky::new_zeroed(n);
    for bj in 0..nt {
        for bi in bj..nt {
            *dst.tile_mut(bi, bj) = *src.tile(bi, bj);
        }
    }
    dst
}

#[test]
fn t0_thread_invariance_across_ragged_tail_131() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (n_s, n_p, d_model, total_tokens, batch_sz) = (131, 29, 19, 300, 80);
    let mut rng = SplitMix64(0x2026_1221_0001_cafe);

    let z_s: Vec<f32> = (0..total_tokens * n_s).map(|_| rng.next_signed_f32()).collect();
    let z_p: Vec<f32> = (0..total_tokens * n_p).map(|_| rng.next_signed_f32()).collect();
    let w_p: Vec<f32> = (0..d_model * n_p).map(|_| rng.next_signed_f32() * 0.25).collect();

    let mut gram_init = PackedTileCholesky::new_zeroed(n_s);
    let mut rhs_init = vec![0.0_f64; d_model * n_s];

    let mut start = 0;
    while start < total_tokens {
        let b = (total_tokens - start).min(batch_sz);
        let res = accumulate_delta_ridge_microbatch_f32_to_f64(
            &mut gram_init,
            &mut rhs_init,
            &z_s[start * n_s..(start + b) * n_s],
            &z_p[start * n_p..(start + b) * n_p],
            &w_p,
            b,
            d_model,
            n_p,
        );
        assert_eq!(res, Ok(()));
        start += b;
    }
    let lambda_res = gram_init.apply_relative_damping_t0(0.05);
    assert!(matches!(lambda_res, Ok(v) if v > 0.0));

    let mut chol_ref = clone_packed(&gram_init);
    let mut rhs_ref = rhs_init.clone();
    assert_eq!(chol_ref.factorize_t0(1, sqrt_f64), Ok(()));
    assert_eq!(chol_ref.solve_rhs_rows_in_place_t0(&mut rhs_ref, d_model, 1), Ok(()));

    for workers in [2, 7, 24] {
        let mut chol_par = clone_packed(&gram_init);
        let mut rhs_par = rhs_init.clone();
        assert_eq!(chol_par.factorize_t0(workers, sqrt_f64), Ok(()));
        assert_eq!(
            chol_par.solve_rhs_rows_in_place_t0(&mut rhs_par, d_model, workers),
            Ok(())
        );

        for (t_ref, t_par) in chol_ref.raw_tiles().iter().zip(chol_par.raw_tiles().iter()) {
            for (&a, &b) in t_ref.iter().zip(t_par.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "L mismatch at workers={workers}");
            }
        }
        for (&a, &b) in rhs_ref.iter().zip(rhs_par.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "RHS mismatch at workers={workers}");
        }
    }
}

#[test]
fn delta_ridge_normal_equations_and_reconstruction_gain() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rank, n_s, n_p, d_model) = (16, 72, 24, 12);
    let (n_cal, n_val) = (512, 256);
    let mut rng = SplitMix64(0x5eed_c0de_4242_9999);

    let mix_s: Vec<f32> = (0..rank * n_s).map(|_| rng.next_signed_f32()).collect();
    let mix_p: Vec<f32> = (0..rank * n_p).map(|_| rng.next_signed_f32()).collect();
    let w_old_s: Vec<f32> = (0..d_model * n_s).map(|_| rng.next_signed_f32() * 0.3).collect();
    let w_old_p: Vec<f32> = (0..d_model * n_p).map(|_| rng.next_signed_f32() * 0.3).collect();

    let synth_acts = |n_tok: usize, rng: &mut SplitMix64| -> (Vec<f32>, Vec<f32>) {
        let mut zs = vec![0.0_f32; n_tok * n_s];
        let mut zp = vec![0.0_f32; n_tok * n_p];
        for t in 0..n_tok {
            let lat: Vec<f32> = (0..rank).map(|_| rng.next_signed_f32()).collect();
            for j in 0..n_s {
                let mut v = 0.05_f32 * rng.next_signed_f32();
                for r in 0..rank {
                    v += lat[r] * mix_s[r * n_s + j];
                }
                zs[t * n_s + j] = v;
            }
            for j in 0..n_p {
                let mut v = 0.05_f32 * rng.next_signed_f32();
                for r in 0..rank {
                    v += lat[r] * mix_p[r * n_p + j];
                }
                zp[t * n_p + j] = v;
            }
        }
        (zs, zp)
    };

    let (z_cal_s, z_cal_p) = synth_acts(n_cal, &mut rng);
    let (z_val_s, z_val_p) = synth_acts(n_val, &mut rng);

    let mut gram = PackedTileCholesky::new_zeroed(n_s);
    let mut rhs = vec![0.0_f64; d_model * n_s];
    for chunk_idx in 0..4 {
        let s0 = chunk_idx * 128;
        let res = accumulate_delta_ridge_microbatch_f32_to_f64(
            &mut gram,
            &mut rhs,
            &z_cal_s[s0 * n_s..(s0 + 128) * n_s],
            &z_cal_p[s0 * n_p..(s0 + 128) * n_p],
            &w_old_p,
            128,
            d_model,
            n_p,
        );
        assert_eq!(res, Ok(()));
    }
    assert!(gram.apply_relative_damping_t0(0.02).is_ok());

    let mut g_dense = vec![0.0_f64; n_s * n_s];
    let nt = n_s.div_ceil(NB);
    for bj in 0..nt {
        let jb = (n_s - bj * NB).min(NB);
        for bi in bj..nt {
            let ib = (n_s - bi * NB).min(NB);
            let tile = gram.tile(bi, bj);
            for r in 0..ib {
                let c_end = if bi == bj { r + 1 } else { jb };
                for c in 0..c_end {
                    let i = bi * NB + r;
                    let j = bj * NB + c;
                    let val = tile[r * NB + c];
                    g_dense[i * n_s + j] = val;
                    g_dense[j * n_s + i] = val;
                }
            }
        }
    }
    let rhs_orig = rhs.clone();

    let mut delta_w_s = rhs;
    assert_eq!(gram.factorize_t0(4, sqrt_f64), Ok(()));
    assert_eq!(gram.solve_rhs_rows_in_place_t0(&mut delta_w_s, d_model, 4), Ok(()));

    let mut max_res = 0.0_f64;
    let mut rhs_max = 0.0_f64;
    for m in 0..d_model {
        for j in 0..n_s {
            let mut prod = 0.0_f64;
            for k in 0..n_s {
                prod += delta_w_s[m * n_s + k] * g_dense[k * n_s + j];
            }
            let target = rhs_orig[m * n_s + j];
            let err = (prod - target).abs();
            if err > max_res {
                max_res = err;
            }
            if target.abs() > rhs_max {
                rhs_max = target.abs();
            }
        }
    }
    assert!(max_res / rhs_max < 1e-12, "relative normal-eq residual={}", max_res / rhs_max);

    let mut err_uncomp_sq = 0.0_f64;
    let mut err_ridge_sq = 0.0_f64;
    for t in 0..n_val {
        for m in 0..d_model {
            let mut pruned_target = 0.0_f64;
            for p in 0..n_p {
                pruned_target += (w_old_p[m * n_p + p] as f64) * (z_val_p[t * n_p + p] as f64);
            }
            let mut comp = 0.0_f64;
            for s in 0..n_s {
                comp += delta_w_s[m * n_s + s] * (z_val_s[t * n_s + s] as f64);
            }
            err_uncomp_sq += pruned_target * pruned_target;
            let diff = pruned_target - comp;
            err_ridge_sq += diff * diff;
        }
    }
    assert!(
        err_ridge_sq < 0.15 * err_uncomp_sq,
        "expected >6x MSE drop: uncomp={err_uncomp_sq}, ridge={err_ridge_sq}"
    );
}

#[test]
fn delta_ridge_preserves_unexcited_calibration_columns() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (n_s, n_p, d_model, b_tokens) = (8, 4, 3, 16);
    let mut rng = SplitMix64(0x1234_5678_9abc_def0);

    let mut z_s: Vec<f32> = (0..b_tokens * n_s).map(|_| rng.next_signed_f32()).collect();
    for t in 0..b_tokens {
        z_s[t * n_s + 3] = 0.0_f32;
    }
    let z_p: Vec<f32> = (0..b_tokens * n_p).map(|_| rng.next_signed_f32()).collect();
    let w_old_p: Vec<f32> = (0..d_model * n_p).map(|_| rng.next_signed_f32()).collect();
    let w_old_s: Vec<f32> = (0..d_model * n_s).map(|i| 0.5_f32 + (i as f32) * 0.1).collect();

    let mut gram = PackedTileCholesky::new_zeroed(n_s);
    let mut delta_w_s = vec![0.0_f64; d_model * n_s];
    assert_eq!(
        accumulate_delta_ridge_microbatch_f32_to_f64(
            &mut gram, &mut delta_w_s, &z_s, &z_p, &w_old_p, b_tokens, d_model, n_p
        ),
        Ok(())
    );
    assert!(gram.apply_relative_damping_t0(0.05).is_ok());
    assert_eq!(gram.factorize_t0(2, sqrt_f64), Ok(()));
    assert_eq!(gram.solve_rhs_rows_in_place_t0(&mut delta_w_s, d_model, 2), Ok(()));

    for m in 0..d_model {
        assert_eq!(delta_w_s[m * n_s + 3], 0.0_f64);
        let w_orig = w_old_s[m * n_s + 3];
        let w_new = ((w_orig as f64) + delta_w_s[m * n_s + 3]) as f32;
        assert_eq!(w_new.to_bits(), w_orig.to_bits());
    }
}

#[test]
fn non_spd_tail_pivot_reports_exact_global_index() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n = 131;
    let mut chol = PackedTileCholesky::new_zeroed(n);
    let nt = n.div_ceil(NB);
    for k in 0..nt {
        let kb = (n - k * NB).min(NB);
        let tile = chol.tile_mut(k, k);
        for r in 0..kb {
            tile[r * NB + r] = if k * NB + r == 129 { -0.25_f64 } else { 1.0_f64 };
        }
    }

    let err = chol.factorize_t0(7, sqrt_f64);
    assert_eq!(
        err,
        Err(CholeskyError::NotPositiveDefinite {
            index: 129,
            diag: -0.25_f64,
        })
    );
}
