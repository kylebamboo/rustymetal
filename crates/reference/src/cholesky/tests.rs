use super::{
    CholeskyError, NB, PackedTileCholesky, accumulate_delta_ridge_microbatch_f32_to_f64,
    update_trailing_tile_t0,
};
use crate::ops::sqrt_f64;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1_u32 << 24) as f32);
        2.0_f32 * u - 1.0_f32
    }

    fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0_f64 * u - 1.0_f64
    }
}

/// 5-line Ruling #11 scalar T0 Cholesky reference (`A [n, n] -> L [n, n]` lower-tri).
fn scalar_factorize_t0(a: &[f64], n: usize) -> Result<Vec<f64>, CholeskyError> {
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let mut s = a[j * n + j];
        for p in 0..j {
            s -= l[j * n + p] * l[j * n + p];
        }
        if !s.is_finite() || s <= 0.0 {
            return Err(CholeskyError::NotPositiveDefinite { index: j, diag: s });
        }
        let l_jj = sqrt_f64(s);
        l[j * n + j] = l_jj;
        for i in (j + 1)..n {
            let mut si = a[i * n + j];
            for p in 0..j {
                si -= l[i * n + p] * l[j * n + p];
            }
            l[i * n + j] = si / l_jj;
        }
    }
    Ok(l)
}

/// 5-line Ruling #11 scalar T0 forward + descending-`p` backward TRSM returning `(z_fwd, x_bwd)`.
fn scalar_solve_row_t0(l: &[f64], n: usize, b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut z = b.to_vec();
    for i in 0..n {
        let mut s = z[i];
        for p in 0..i {
            s -= l[i * n + p] * z[p];
        }
        z[i] = s / l[i * n + i];
    }
    let mut x = z.clone();
    for i in (0..n).rev() {
        let mut s = x[i];
        for p in ((i + 1)..n).rev() {
            s -= l[p * n + i] * x[p];
        }
        x[i] = s / l[i * n + i];
    }
    (z, x)
}

fn build_spd_packed_and_dense(n: usize, seed: u64) -> (PackedTileCholesky, Vec<f64>) {
    let mut rng = SplitMix64(seed);
    let rank = 20usize;
    let basis: Vec<f64> = (0..rank * n).map(|_| rng.next_f64() * 0.5).collect();
    let mut dense = vec![0.0_f64; n * n];
    let mut packed = PackedTileCholesky::new_zeroed(n);
    let nt = packed.num_tile_blocks();

    for bj in 0..nt {
        let jb = (n - bj * NB).min(NB);
        for bi in bj..nt {
            let ib = (n - bi * NB).min(NB);
            let tile = packed.tile_mut(bi, bj);
            for r in 0..ib {
                let i = bi * NB + r;
                let c_lim = if bi == bj { r + 1 } else { jb };
                for c in 0..c_lim {
                    let j = bj * NB + c;
                    let mut v = if i == j { 2.5_f64 } else { 0.0_f64 };
                    for k in 0..rank {
                        v += basis[k * n + i] * basis[k * n + j];
                    }
                    tile[r * NB + c] = v;
                    dense[i * n + j] = v;
                    dense[j * n + i] = v;
                }
            }
        }
    }
    (packed, dense)
}

#[test]
fn blocked_equals_scalar_ruling11_zero_ulp_and_t3_residual_matrix() {
    for &n in &[1usize, 63, 64, 65, 128, 131, 256, 512, 1024] {
        let (mut packed, a_dense) = build_spd_packed_and_dense(n, 0x2026_1222_0000 ^ (n as u64));
        let mut rng = SplitMix64(0x9988_7766_5544 ^ (n as u64));
        let n_rhs = if n <= 256 { 35 } else { 5 };
        let rhs_orig: Vec<f64> = (0..n_rhs * n).map(|_| rng.next_f64()).collect();

        assert_eq!(packed.factorize_t0(4, sqrt_f64), Ok(()));
        let l_scalar = match scalar_factorize_t0(&a_dense, n) {
            Ok(v) => v,
            Err(e) => panic!("scalar factorize failed at n={n}: {e}"),
        };

        // 0-ULP L == scalar AND untouched upper-tri / ragged-tail padding stays +0.0_f64.
        let nt = packed.num_tile_blocks();
        let mut l_dense = vec![0.0_f64; n * n];
        for bj in 0..nt {
            let jb = (n - bj * NB).min(NB);
            for bi in bj..nt {
                let ib = (n - bi * NB).min(NB);
                let tile = packed.tile(bi, bj);
                for r in 0..NB {
                    for c in 0..NB {
                        let valid = r < ib && c < (if bi == bj { r + 1 } else { jb });
                        if valid {
                            let (i, j) = (bi * NB + r, bj * NB + c);
                            assert_eq!(
                                tile[r * NB + c].to_bits(),
                                l_scalar[i * n + j].to_bits(),
                                "L 0-ULP mismatch at n={n}, ({i}, {j})"
                            );
                            l_dense[i * n + j] = tile[r * NB + c];
                        } else {
                            assert_eq!(
                                tile[r * NB + c].to_bits(),
                                0.0_f64.to_bits(),
                                "non-+0.0 padding/upper slot at n={n} tile=({bi},{bj}) ({r},{c})"
                            );
                        }
                    }
                }
            }
        }

        // T3 factorization sanity: ||L L^T - A||_F <= 1e-12 ||A||_F (for n <= 256 to keep O(n^3) fast).
        if n <= 256 {
            let (mut err_sq, mut a_sq) = (0.0_f64, 0.0_f64);
            for i in 0..n {
                for j in 0..n {
                    let mut p = 0.0_f64;
                    for k in 0..=i.min(j) {
                        p += l_dense[i * n + k] * l_dense[j * n + k];
                    }
                    let d = p - a_dense[i * n + j];
                    err_sq += d * d;
                    a_sq += a_dense[i * n + j] * a_dense[i * n + j];
                }
            }
            assert!(a_sq > 0.0 && sqrt_f64(err_sq) <= 1e-12 * sqrt_f64(a_sq), "n={n} err_sq={err_sq}");
        }

        // 0-ULP solve == scalar across R_BLK in {1, 7, 16, 32} + T3 ||A X - RHS||_F <= 1e-12 ||RHS||_F.
        let mut x_scalar = vec![0.0_f64; n_rhs * n];
        for row in 0..n_rhs {
            let (_z, x) = scalar_solve_row_t0(&l_scalar, n, &rhs_orig[row * n..(row + 1) * n]);
            x_scalar[row * n..(row + 1) * n].copy_from_slice(&x);
        }
        for r_blk in [1usize, 7, 16, 32] {
            let mut rhs_work = rhs_orig.clone();
            assert_eq!(
                packed.solve_rhs_rows_in_place_with_rblk_t0(&mut rhs_work, n_rhs, 4, r_blk),
                Ok(())
            );
            for (idx, (&got, &want)) in rhs_work.iter().zip(&x_scalar).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "TRSM mismatch n={n} r_blk={r_blk} idx={idx}");
            }
        }
        let (mut res_sq, mut rhs_sq) = (0.0_f64, 0.0_f64);
        for row in 0..n_rhs {
            for j in 0..n {
                let mut ax = 0.0_f64;
                for k in 0..n {
                    ax += x_scalar[row * n + k] * a_dense[k * n + j];
                }
                let b = rhs_orig[row * n + j];
                let d = ax - b;
                res_sq += d * d;
                rhs_sq += b * b;
            }
        }
        assert!(rhs_sq > 0.0 && sqrt_f64(res_sq) <= 1e-12 * sqrt_f64(rhs_sq), "n={n} res_sq={res_sq}");
    }
}

#[test]
fn thread_and_rblk_invariance_across_full_worker_set() {
    let (n, n_rhs) = (131usize, 37usize);
    let (base, _) = build_spd_packed_and_dense(n, 0xabcd_ef01_2345_6789);
    let mut rng = SplitMix64(0x1122_3344_5566_7788);
    let rhs_init: Vec<f64> = (0..n_rhs * n).map(|_| rng.next_f64()).collect();

    let mut ref_chol = base.clone();
    let mut ref_rhs = rhs_init.clone();
    assert_eq!(ref_chol.factorize_t0(1, sqrt_f64), Ok(()));
    assert_eq!(ref_chol.solve_rhs_rows_in_place_with_rblk_t0(&mut ref_rhs, n_rhs, 1, 1), Ok(()));

    for &threads in &[1usize, 2, 3, 4, 7, 8, 24] {
        let mut c = base.clone();
        assert_eq!(c.factorize_t0(threads, sqrt_f64), Ok(()));
        for (ta, tb) in ref_chol.raw_tiles().iter().zip(c.raw_tiles()) {
            for (&a, &b) in ta.iter().zip(tb) {
                assert_eq!(a.to_bits(), b.to_bits(), "L thread mismatch at threads={threads}");
            }
        }
        for &r_blk in &[1usize, 7, 16, 32] {
            let mut r = rhs_init.clone();
            assert_eq!(c.solve_rhs_rows_in_place_with_rblk_t0(&mut r, n_rhs, threads, r_blk), Ok(()));
            for (&a, &b) in ref_rhs.iter().zip(&r) {
                assert_eq!(a.to_bits(), b.to_bits(), "RHS mismatch threads={threads} r_blk={r_blk}");
            }
        }
    }

    let mut bad_rhs = rhs_init;
    assert_eq!(
        ref_chol.solve_rhs_rows_in_place_with_rblk_t0(&mut bad_rhs, n_rhs, 1, 0),
        Err(CholeskyError::DimensionMismatch)
    );
    assert_eq!(
        ref_chol.solve_rhs_rows_in_place_with_rblk_t0(&mut bad_rhs, n_rhs, 1, 33),
        Err(CholeskyError::DimensionMismatch)
    );
}

#[test]
fn fma_cancellation_golden_proves_zero_contraction_in_update_trailing_tile() {
    // Exact product of (1 + 2^-27) * (1 - 2^-27) is 1 - 2^-54, which rounds in f64 RNE to 1.0.
    // Separate `*` then `-` gives `1.0 - 1.0 == +0.0` (0x0000_0000_0000_0000), whereas an FMA
    // (`fmls` / `fnmsub`) gives `+2^-54` (0x3c90_0000_0000_0000).
    let a = 1.0_f64 + f64::from_bits(0x3e40_0000_0000_0000); // 1 + 2^-27
    let b = 1.0_f64 - f64::from_bits(0x3e40_0000_0000_0000); // 1 - 2^-27
    assert_eq!((a * b).to_bits(), 1.0_f64.to_bits());

    let mut dst = [0.0_f64; NB * NB];
    let mut l_ik = [0.0_f64; NB * NB];
    let mut l_jk = [0.0_f64; NB * NB];
    // Exercise both the 4-col NEON loop (`c = 0..4`) and scalar tail (`c = 4`, `jb = 5`).
    for c in 0..5 {
        dst[c] = 1.0_f64;
        l_jk[c * NB] = b;
    }
    l_ik[0] = a;

    update_trailing_tile_t0(&mut dst, &l_ik, &l_jk, 1, 5, 1, false);
    for (c, &val) in dst.iter().enumerate().take(5) {
        assert_eq!(val.to_bits(), 0.0_f64.to_bits(), "FMA contraction detected at col {c}");
    }
}

#[test]
fn relative_damping_hex_golden_ascending_trace_and_signed_zero_unexcited_column() {
    // 1. Ascending trace order sensitivity: (1e16 + 1.0) + 1.0 == 1e16 vs (1.0 + 1.0) + 1e16 == 1e16 + 2.0.
    let (mut asc, mut desc) = (PackedTileCholesky::new_zeroed(3), PackedTileCholesky::new_zeroed(3));
    asc.tile_mut(0, 0)[0] = 1.0e16;
    asc.tile_mut(0, 0)[NB + 1] = 1.0;
    asc.tile_mut(0, 0)[2 * NB + 2] = 1.0;
    desc.tile_mut(0, 0)[0] = 1.0;
    desc.tile_mut(0, 0)[NB + 1] = 1.0;
    desc.tile_mut(0, 0)[2 * NB + 2] = 1.0e16;
    let l_asc = asc.apply_relative_damping_t0(0.05).expect("asc damping");
    let l_desc = desc.apply_relative_damping_t0(0.05).expect("desc damping");
    assert_ne!(l_asc.to_bits(), l_desc.to_bits());

    // 2. Association golden: `lambda_0 * (tr / n)` != `(lambda_0 * tr) / n` + pinned 64-bit hex.
    let mut g = PackedTileCholesky::new_zeroed(3);
    // tr = 1.3 + 2.7 + 3.1 = 7.1000000000000005; lambda_0 = 0.03 -> 1-ULP difference vs (lambda_0 * tr) / 3.
    let lambda_0 = (1..200u32)
        .map(|k| 0.01_f64 + (k as f64) * 0.0004_f64)
        .find(|&l0| {
            let tr_test = 1.1_f64 + 2.3_f64 + 3.7_f64;
            (l0 * (tr_test / 3.0_f64)).to_bits() != ((l0 * tr_test) / 3.0_f64).to_bits()
        })
        .expect("association witness");
    for (r, &d) in [1.1_f64, 2.3_f64, 3.7_f64].iter().enumerate() {
        g.tile_mut(0, 0)[r * NB + r] = d;
    }
    let tr = 1.1_f64 + 2.3_f64 + 3.7_f64;
    let want = lambda_0 * (tr / 3.0_f64);
    let wrong = (lambda_0 * tr) / 3.0_f64;
    assert_ne!(want.to_bits(), wrong.to_bits());
    let got = g.apply_relative_damping_t0(lambda_0).expect("damping");
    assert_eq!(got.to_bits(), want.to_bits());

    // Fixed bit-pinned hex golden (`lambda_0 = 0.05`, `n = 4`, `diags = [1.25, 2.5, 3.75, 5.5]`, `tr = 13.0`):
    // `0.05 * (13.0 / 4.0) = 0.05 * 3.25 = 0.1625` -> exact IEEE-754 bits `0x3fc4_cccc_cccc_cccd`.
    let mut g_hex = PackedTileCholesky::new_zeroed(4);
    for (r, &d) in [1.25_f64, 2.5, 3.75, 5.5].iter().enumerate() {
        g_hex.tile_mut(0, 0)[r * NB + r] = d;
    }
    assert_eq!(
        g_hex.apply_relative_damping_t0(0.05_f64).expect("hex damping").to_bits(),
        0x3fc4_cccc_cccc_cccd
    );

    // Invalid damping refusals.
    for bad_l in [0.0, -0.05, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = g.clone();
        assert!(matches!(c.apply_relative_damping_t0(bad_l), Err(CholeskyError::InvalidDamping { .. })));
    }
    let mut zero_g = PackedTileCholesky::new_zeroed(4);
    assert_eq!(
        zero_g.apply_relative_damping_t0(0.05),
        Err(CholeskyError::InvalidDamping { lambda_0: 0.05, trace: 0.0 })
    );

    // 3. Strict `+0.0_f64.to_bits()` signed-zero check on unexcited column even when target < 0.
    let (n_s, n_p, d_model, b_tok) = (8usize, 2usize, 3usize, 8usize);
    let mut rng = SplitMix64(0x5160_0000_cafe_beef);
    let mut z_s: Vec<f32> = (0..b_tok * n_s).map(|_| rng.next_f32()).collect();
    for t in 0..b_tok {
        z_s[t * n_s + 3] = 0.0_f32;
    }
    let z_p = vec![1.0_f32; b_tok * n_p];
    let w_old_p = vec![-2.5_f32; d_model * n_p]; // strictly negative target on every token!
    let mut gram = PackedTileCholesky::new_zeroed(n_s);
    let mut rhs = vec![0.0_f64; d_model * n_s];
    assert_eq!(
        accumulate_delta_ridge_microbatch_f32_to_f64(&mut gram, &mut rhs, &z_s, &z_p, &w_old_p, b_tok, d_model, n_p),
        Ok(())
    );
    for m in 0..d_model {
        assert_eq!(rhs[m * n_s + 3].to_bits(), 0.0_f64.to_bits());
    }
    assert!(gram.apply_relative_damping_t0(0.05).is_ok());
    assert_eq!(gram.factorize_t0(3, sqrt_f64), Ok(()));
    assert_eq!(gram.solve_rhs_rows_in_place_t0(&mut rhs, d_model, 3), Ok(()));
    for m in 0..d_model {
        assert_eq!(rhs[m * n_s + 3].to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn npd_zero_nan_inf_and_subnormal_pivots_report_exact_global_index_and_host_order_golden() {
    for &(n, bad_idx, bad_val) in &[
        (1usize, 0usize, 0.0_f64),
        (64, 63, -1e-15),
        (65, 64, f64::NAN),
        (131, 70, f64::INFINITY),
        (131, 129, f64::NEG_INFINITY),
        (131, 130, -f64::from_bits(1)), // negative subnormal -5e-324
    ] {
        let mut chol = PackedTileCholesky::new_zeroed(n);
        let nt = chol.num_tile_blocks();
        for b in 0..nt {
            let kb = (n - b * NB).min(NB);
            let t = chol.tile_mut(b, b);
            for r in 0..kb {
                let idx = b * NB + r;
                t[r * NB + r] = if idx == bad_idx { bad_val } else { 1.0_f64 };
            }
        }
        match chol.factorize_t0(5, sqrt_f64) {
            Err(CholeskyError::NotPositiveDefinite { index, diag }) => {
                assert_eq!(index, bad_idx, "wrong global pivot index for n={n}");
                if bad_val.is_nan() {
                    assert!(diag.is_nan());
                } else {
                    assert_eq!(diag.to_bits(), bad_val.to_bits());
                }
            }
            other => panic!("expected NPD at {bad_idx} for n={n}, got {other:?}"),
        }
    }

    // Host f64 microbatch accumulation order sensitivity:
    // `big = 94_906_272.0_f32` (`11_863_284 * 8`, exact f32); `big^2 = 9_007_200_464_878_848.0`
    // lies in `[2^53, 2^54)` with an even significand (`ulp = 2.0_f64`), so `(big^2 + 1) + 1`
    // ties to even twice (`== big^2`), whereas `(1 + 1) + big^2 == big^2 + 2` (`+1 ULP`).
    let big = 94_906_272.0_f32;
    let z_s_fwd = [big, 1.0, 1.0, 1.0, 1.0, 1.0];
    let z_s_rev = [1.0, 1.0, 1.0, 1.0, big, 1.0];
    let z_p = [1.0_f32; 3];
    let w_p = [big];
    let (mut g1, mut r1) = (PackedTileCholesky::new_zeroed(2), vec![0.0_f64; 2]);
    let (mut g2, mut r2) = (PackedTileCholesky::new_zeroed(2), vec![0.0_f64; 2]);
    assert_eq!(accumulate_delta_ridge_microbatch_f32_to_f64(&mut g1, &mut r1, &z_s_fwd, &z_p, &w_p, 3, 1, 1), Ok(()));
    assert_eq!(accumulate_delta_ridge_microbatch_f32_to_f64(&mut g2, &mut r2, &z_s_rev, &z_p, &w_p, 3, 1, 1), Ok(()));
    let big_sq = (big as f64) * (big as f64);
    assert_ne!(g1.tile(0, 0)[0].to_bits(), g2.tile(0, 0)[0].to_bits());
    assert_eq!(g1.tile(0, 0)[0].to_bits(), big_sq.to_bits());
    assert_eq!(g2.tile(0, 0)[0].to_bits(), (big_sq + 2.0_f64).to_bits());
    assert_eq!(g1.tile(0, 0)[0].to_bits(), 0x4340_0000_2411_1200);
    assert_eq!(g2.tile(0, 0)[0].to_bits(), 0x4340_0000_2411_1201);
    assert_eq!(r1[0].to_bits(), (big_sq + 2.0 * (big as f64)).to_bits());
    let _ = r2;
}
