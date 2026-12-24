//! Exact feature-strip TSQR contrastive solver (`wsp discover`, `approved-spec.md` Slice 3).
//!
//! 1. Streams feature strips `c0..c1` (`<= 256` features, `<= 256 KiB` host readback) through
//!    streaming T0 `f64` Householder QR (TSQR) to produce upper-triangular `R` (`m x n`,
//!    `R^T R = X^T X` with zero unsigned Gram cutoff and zero `1/sqrt(d_k)` inversion).
//! 2. Forms `C_diff = R S R^T`, eigendecomposes once, and builds exact positive-contrast
//!    coordinates `a_k = (1 / sqrt(lambda_k)) * S * R^T * e_k`.
//! 3. Materializes `F_pos = X A_pos` in `<= 4`-column micro-batches (`<= 512 KiB`), projects via
//!    output-row banded (`<= 1 MiB` cast) `MatmulImpl::Exact`, accumulates `G_pos_W = C_full^T C_full`,
//!    forms `B_r = A_pos Z_r diag(sigma_r^{-1})`, and reconstructs orthonormal `V_r = X B_r`.

use super::strips::{StripBatch, reconstruct_f64_cols};
use super::{
    CONTRAST_ENERGY_TOL, F_POS_MICRO_BATCH, GramSolveOutcome, HostBudgetTracker, STRIP_WIDTH,
    TsqrPositiveModes, dot_f64, eigh_work_bytes, mgs_orthonormalize_with_coords_t0,
    project_weight_banded_exact, symmetric_jacobi_eigh_t0, try_vec_f32, try_vec_f64,
    tsqr_positive_contrast_coords_t0,
};
use crate::nn::Linear;
use crate::{Array, Device, Error, Result};
use reference::ops::sqrt_f64;

struct TsqrFactor {
    mu_b: Vec<f64>,
    r_mat: Vec<f64>,
    m: usize,
    traces: [f64; 3],
}

/// Phase 1: Stream feature strips through T0 `f64` Householder TSQR, returning
/// `TsqrFactor` (`mu_b`, col-major `m x n` `r_mat`, `m`, and `[tr_h, tr_b, tr_c]`) with
/// `mu_b` + `r_mat` reserved in `tracker`.
fn build_tsqr_r_t0(
    batch: &StripBatch<'_>,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<TsqrFactor> {
    let in_dim = batch.in_dim();
    let (nh, nb, nc) = batch.counts();
    let n = nh + nb + nc;
    let m = in_dim.min(n);
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    let mu_bytes = in_dim * 8;
    let r_bytes = m * n * 8;
    let strip_bytes = n * strip_w * 8;

    let accum_traces = |strip_x: &[f64], w: usize, tr: &mut [f64; 3]| {
        for i in 0..nh {
            let row = &strip_x[i * w..(i + 1) * w];
            tr[0] += dot_f64(row, row);
        }
        for i in nh..nh + nb {
            let row = &strip_x[i * w..(i + 1) * w];
            tr[1] += dot_f64(row, row);
        }
        for i in nh + nb..n {
            let row = &strip_x[i * w..(i + 1) * w];
            tr[2] += dot_f64(row, row);
        }
    };

    if in_dim <= n {
        // Direct copy R = X (Q = I_m, zero Householder sweeps needed).
        tracker.reserve_transient(mu_bytes + r_bytes + strip_bytes)?;
        let res = (|| -> Result<(Vec<f64>, Vec<f64>, [f64; 3])> {
            let mut mu_b = try_vec_f64(in_dim, "mu_b")?;
            let mut r_mat = try_vec_f64(m * n, "tsqr_r_direct")?;
            let mut strip_x = try_vec_f64(n * strip_w, "tsqr_strip_x")?;
            let mut tr = [0.0_f64; 3];
            let mut c0 = 0usize;
            while c0 < in_dim {
                let c1 = (c0 + STRIP_WIDTH).min(in_dim);
                let w = c1 - c0;
                batch.fill_strip(c0, c1, true, &mut mu_b[c0..c1], &mut strip_x[..n * w], tracker)?;
                accum_traces(&strip_x, w, &mut tr);
                for col in 0..n {
                    r_mat[col * m + c0..col * m + c1].copy_from_slice(&strip_x[col * w..(col + 1) * w]);
                }
                c0 = c1;
            }
            Ok((mu_b, r_mat, tr))
        })();
        tracker.release_transient(strip_bytes);
        return match res {
            Ok((mu_b, r_mat, traces)) => Ok(TsqrFactor { mu_b, r_mat, m, traces }),
            Err(e) => {
                tracker.release_transient(mu_bytes + r_bytes);
                Err(e)
            }
        };
    }

    // Streaming Householder TSQR: stack [R; X_s] (`(n + w) x n` column-major) per strip.
    let rows_cap = n + strip_w;
    let stack_bytes = rows_cap * n * 8;
    let v_buf_bytes = rows_cap * 8;
    tracker.reserve_transient(mu_bytes + stack_bytes + v_buf_bytes + strip_bytes)?;
    let strip_res = (|| -> Result<(Vec<f64>, Vec<f64>, [f64; 3])> {
        let mut mu_b = try_vec_f64(in_dim, "mu_b")?;
        let mut stack = try_vec_f64(rows_cap * n, "tsqr_stack")?;
        let mut v_buf = try_vec_f64(rows_cap, "tsqr_v_buf")?;
        let mut strip_x = try_vec_f64(n * strip_w, "tsqr_strip_x")?;
        let mut tr = [0.0_f64; 3];
        let mut c0 = 0usize;
        while c0 < in_dim {
            let c1 = (c0 + STRIP_WIDTH).min(in_dim);
            let w = c1 - c0;
            let h = n + w;
            batch.fill_strip(c0, c1, true, &mut mu_b[c0..c1], &mut strip_x[..n * w], tracker)?;
            accum_traces(&strip_x, w, &mut tr);
            for col in 0..n {
                stack[col * rows_cap + n..col * rows_cap + h]
                    .copy_from_slice(&strip_x[col * w..(col + 1) * w]);
            }
            for k in 0..n {
                let base_k = k * rows_cap;
                let mut tail_sq = 0.0_f64;
                for &v in &stack[base_k + k + 1..base_k + h] {
                    tail_sq += v * v;
                }
                if tail_sq == 0.0 {
                    continue;
                }
                let x0 = stack[base_k + k];
                let norm = sqrt_f64(x0 * x0 + tail_sq);
                let alpha = if x0 >= 0.0 { -norm } else { norm };
                let v0 = x0 - alpha;
                let v_norm_sq = v0 * v0 + tail_sq;
                if v_norm_sq == 0.0 {
                    continue;
                }
                let beta = 2.0_f64 / v_norm_sq;
                let v_len = h - k;
                v_buf[0] = v0;
                v_buf[1..v_len].copy_from_slice(&stack[base_k + k + 1..base_k + h]);
                stack[base_k + k] = alpha;
                stack[base_k + k + 1..base_k + h].fill(0.0_f64);
                for j in (k + 1)..n {
                    let col_j = &mut stack[j * rows_cap + k..j * rows_cap + h];
                    let scale = beta * dot_f64(&v_buf[..v_len], col_j);
                    if scale != 0.0 {
                        for (&vi, xj) in v_buf[..v_len].iter().zip(col_j.iter_mut()) {
                            *xj -= scale * vi;
                        }
                    }
                }
            }
            c0 = c1;
        }
        Ok((mu_b, stack, tr))
    })();
    tracker.release_transient(v_buf_bytes + strip_bytes);
    let (mu_b, stack, tr) = match strip_res {
        Ok(triple) => triple,
        Err(e) => {
            tracker.release_transient(mu_bytes + stack_bytes);
            return Err(e);
        }
    };
    if let Err(e) = tracker.reserve_transient(r_bytes) {
        drop(stack);
        tracker.release_transient(mu_bytes + stack_bytes);
        return Err(e);
    }
    let r_mat = match try_vec_f64(m * n, "tsqr_r") {
        Ok(mut r) => {
            for col in 0..n {
                r[col * m..(col + 1) * m].copy_from_slice(&stack[col * rows_cap..col * rows_cap + m]);
            }
            r
        }
        Err(e) => {
            drop(stack);
            tracker.release_transient(mu_bytes + stack_bytes + r_bytes);
            return Err(e);
        }
    };
    drop(stack);
    tracker.release_transient(stack_bytes);
    Ok(TsqrFactor { mu_b, r_mat, m, traces: tr })
}

/// Compute `G_pos_W = (W F_pos)^T (W F_pos)` (`p x p` T0 `f64`) by streaming `F_pos = X A_pos` in
/// `<= 4`-column micro-batches through output-row banded (`<= 1 MiB`) `MatmulImpl::Exact`.
#[allow(clippy::too_many_arguments)]
fn compute_weight_aware_gram_t0(
    batch: &StripBatch<'_>,
    mu_b: &[f64],
    a_pos: &[Vec<f64>],
    linear: &Linear,
    in_dim: usize,
    out_dim: usize,
    n: usize,
    strip_w: usize,
    strip_bytes: usize,
    device: Device,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<Vec<f64>> {
    let p = a_pos.len();
    let c_full_bytes = p
        .checked_mul(out_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Format("wsp discover: C_full size overflow".into()))?;
    tracker.reserve_transient(c_full_bytes)?;
    let res = (|| -> Result<Vec<f64>> {
        let mut c_full = try_vec_f32(p * out_dim, "c_full")?;
        let mut j0 = 0usize;
        while j0 < p {
            let mb = (p - j0).min(F_POS_MICRO_BATCH);
            let f_mb_bytes = in_dim * mb * 4;
            tracker.reserve_transient(f_mb_bytes)?;
            let f_mb_res = (|| -> Result<Vec<f32>> {
                let mut f_mb = try_vec_f32(in_dim * mb, "f_mb_f32")?;
                let fill_bytes = strip_bytes + strip_w * 8;
                tracker.reserve_transient(fill_bytes)?;
                let strip_res = (|| -> Result<()> {
                    let mut strip_x = try_vec_f64(n * strip_w, "f_mb_strip")?;
                    let mut mu_dummy = try_vec_f64(strip_w, "f_mb_mu_dummy")?;
                    let mut c0 = 0usize;
                    while c0 < in_dim {
                        let c1 = (c0 + STRIP_WIDTH).min(in_dim);
                        let w = c1 - c0;
                        mu_dummy[..w].copy_from_slice(&mu_b[c0..c1]);
                        batch.fill_strip(
                            c0, c1, false, &mut mu_dummy[..w], &mut strip_x[..n * w], tracker,
                        )?;
                        for local_c in 0..w {
                            for col in 0..mb {
                                let ap = &a_pos[j0 + col];
                                let mut acc = 0.0_f64;
                                for i in 0..n {
                                    acc += strip_x[i * w + local_c] * ap[i];
                                }
                                let vf = acc as f32;
                                if !vf.is_finite() {
                                    return Err(Error::Format(
                                        "wsp discover: non-finite F_pos micro-batch value".into(),
                                    ));
                                }
                                f_mb[(c0 + local_c) * mb + col] = vf;
                            }
                        }
                        c0 = c1;
                    }
                    Ok(())
                })();
                tracker.release_transient(fill_bytes);
                strip_res?;
                Ok(f_mb)
            })();
            let f_mb = match f_mb_res {
                Ok(v) => v,
                Err(e) => {
                    tracker.release_transient(f_mb_bytes);
                    return Err(e);
                }
            };
            // Account for CPU Array backing copy alongside `f_mb` until `f_mb` drops.
            if let Err(e) = tracker.reserve_transient(f_mb_bytes) {
                drop(f_mb);
                tracker.release_transient(f_mb_bytes);
                return Err(e);
            }
            let f_arr_res = Array::from_slice(&f_mb, &[in_dim, mb], device);
            drop(f_mb);
            tracker.release_transient(f_mb_bytes);
            let f_arr = match f_arr_res {
                Ok(a) => a,
                Err(e) => {
                    tracker.release_transient(f_mb_bytes);
                    return Err(e);
                }
            };
            let proj_res = project_weight_banded_exact(
                linear, &f_arr, out_dim, in_dim, mb, tracker,
                |r0, r1, band| {
                    for r in r0..r1 {
                        for col in 0..mb {
                            c_full[(j0 + col) * out_dim + r] = band[(r - r0) * mb + col];
                        }
                    }
                    Ok(())
                },
            );
            drop(f_arr);
            tracker.release_transient(f_mb_bytes);
            proj_res?;
            j0 += mb;
        }
        let g_pw_bytes = p * p * 8;
        tracker.reserve_transient(g_pw_bytes)?;
        let mut g_pw = match try_vec_f64(p * p, "g_pos_w") {
            Ok(v) => v,
            Err(e) => {
                tracker.release_transient(g_pw_bytes);
                return Err(e);
            }
        };
        for a in 0..p {
            let ca = &c_full[a * out_dim..(a + 1) * out_dim];
            for b in a..p {
                let cb = &c_full[b * out_dim..(b + 1) * out_dim];
                let mut acc = 0.0_f64;
                for (&xa, &xb) in ca.iter().zip(cb) {
                    acc += f64::from(xa) * f64::from(xb);
                }
                g_pw[a * p + b] = acc;
                g_pw[b * p + a] = acc;
            }
        }
        Ok(g_pw)
    })();
    tracker.release_transient(c_full_bytes);
    res
}

/// Run the exact feature-strip TSQR contrastive weight-aware SVD for one target layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gram_contrastive_t0(
    batch: &StripBatch<'_>,
    linear: &Linear,
    out_dim: usize,
    rank: usize,
    is_final_visit: bool,
    device: Device,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<GramSolveOutcome> {
    if rank == 0 {
        return Err(Error::InvalidArgument("discover svd: rank must be >= 1".into()));
    }
    let in_dim = batch.in_dim();
    let (nh, nb, nc) = batch.counts();
    let n = nh + nb + nc;
    let empty_outcome = |tracker: &mut dyn HostBudgetTracker| -> Result<GramSolveOutcome> {
        if is_final_visit {
            let v_bytes = rank
                .checked_mul(in_dim)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| Error::Format("discover v_zero bytes overflow".into()))?;
            tracker.reserve_transient(v_bytes)?;
            let mut v_out = Vec::with_capacity(rank);
            for _ in 0..rank {
                v_out.push(try_vec_f64(in_dim, "v_zero")?);
            }
            Ok(GramSolveOutcome::Final { v_cols: v_out, svals: vec![0.0_f64; rank] })
        } else {
            Ok(GramSolveOutcome::Carry { carry_cols: Vec::new() })
        }
    };
    if n == 0 || (nh == 0 && nc == 0) {
        return empty_outcome(tracker);
    }

    // Phase 1: Streaming strip-wise Householder TSQR -> exact R (`m x n`) and `mu_b`.
    let TsqrFactor { mu_b, r_mat, m, traces: [tr_h, tr_b, tr_c] } = build_tsqr_r_t0(batch, tracker)?;
    let mu_bytes = in_dim * 8;
    let mut r_bytes = m * n * 8;
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    let strip_bytes = n * strip_w * 8;

    let (w_cur, w_carry) = if nc > 0 && nh > 0 {
        (0.5_f64, 0.5_f64)
    } else if nc > 0 {
        (0.0_f64, 1.0_f64)
    } else {
        (1.0_f64, 0.0_f64)
    };
    let inv_h = if nh > 0 { w_cur / (nh as f64) } else { 0.0 };
    let inv_b = if nb > 0 { w_cur / (nb as f64) } else { 0.0 };
    let s_weights_bytes = match n.checked_mul(8) {
        Some(b) => b,
        None => {
            drop(r_mat);
            drop(mu_b);
            tracker.release_transient(mu_bytes + r_bytes);
            return Err(Error::Format("wsp discover: s_weights size overflow".into()));
        }
    };
    if let Err(e) = tracker.reserve_transient(s_weights_bytes) {
        drop(r_mat);
        drop(mu_b);
        tracker.release_transient(mu_bytes + r_bytes);
        return Err(e);
    }
    let mut s_weights = match try_vec_f64(n, "s_weights") {
        Ok(v) => v,
        Err(e) => {
            drop(r_mat);
            drop(mu_b);
            tracker.release_transient(s_weights_bytes + mu_bytes + r_bytes);
            return Err(e);
        }
    };
    for slot in &mut s_weights[..nh] {
        *slot = inv_h;
    }
    for slot in &mut s_weights[nh..nh + nb] {
        *slot = -inv_b;
    }
    for slot in &mut s_weights[nh + nb..] {
        *slot = w_carry;
    }
    let energy_ref = (tr_h * inv_h).max(tr_b * inv_b) + tr_c * w_carry;

    // Phase 2: Exact TSQR positive-contrast `C_diff = R S R^T` (zero unsigned Gram cutoff).
    let keep_e_pos = !is_final_visit;
    let p2_res = tsqr_positive_contrast_coords_t0(
        &r_mat, m, n, &s_weights, energy_ref, keep_e_pos, tracker,
    );
    drop(s_weights);
    tracker.release_transient(s_weights_bytes);
    let TsqrPositiveModes { a_pos, e_pos, lam_pos } = match p2_res {
        Ok(modes) => modes,
        Err(e) => {
            drop(r_mat);
            drop(mu_b);
            tracker.release_transient(mu_bytes + r_bytes);
            return Err(e);
        }
    };
    let p = a_pos.len();
    if p == 0 {
        drop(a_pos);
        drop(e_pos);
        drop(lam_pos);
        drop(r_mat);
        drop(mu_b);
        tracker.release_transient(mu_bytes + r_bytes);
        return empty_outcome(tracker);
    }
    let a_pos_bytes = p * n * 8;
    let e_pos_bytes = if keep_e_pos { p * (m + 1) * 8 } else { 0 };
    // On final visit, `r_mat` is no longer needed once `a_pos` is built.
    let r_opt = if is_final_visit {
        drop(r_mat);
        tracker.release_transient(r_bytes);
        r_bytes = 0;
        None
    } else {
        Some(r_mat)
    };

    // Pass-1 exact carry shortcut when p <= rank: F_pos = X A_pos has <= rank cols (zero loss).
    if !is_final_visit && p <= rank {
        let out_bytes = p * in_dim * 8;
        if let Err(e) = tracker.reserve_transient(out_bytes) {
            drop(a_pos);
            drop(e_pos);
            drop(lam_pos);
            drop(r_opt);
            drop(mu_b);
            tracker.release_transient(a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
            return Err(e);
        }
        let res = (|| -> Result<Vec<Vec<f64>>> {
            let mut carry_cols = Vec::with_capacity(p);
            for _ in 0..p {
                carry_cols.push(try_vec_f64(in_dim, "carry_exact_fpos")?);
            }
            reconstruct_f64_cols(batch, &mu_b, &a_pos, &mut carry_cols, tracker)?;
            Ok(carry_cols)
        })();
        drop(a_pos);
        drop(e_pos);
        drop(lam_pos);
        drop(r_opt);
        drop(mu_b);
        tracker.release_transient(a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return match res {
            Ok(carry_cols) => Ok(GramSolveOutcome::Carry { carry_cols }),
            Err(e) => {
                tracker.release_transient(out_bytes);
                Err(e)
            }
        };
    }

    // Phase 3: Output-row banded `W * F_pos` -> `G_pos_W` -> Jacobi -> `B_r`.
    let g_pos_w = match compute_weight_aware_gram_t0(
        batch, &mu_b, &a_pos, linear, in_dim, out_dim, n, strip_w, strip_bytes, device, tracker,
    ) {
        Ok(g) => g,
        Err(e) => {
            tracker.release_transient(a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
            return Err(e);
        }
    };
    let g_pw_bytes = p * p * 8;
    let gw_eigh_bytes = eigh_work_bytes(p).unwrap_or(2 * p * p * 8);
    if let Err(e) = tracker.reserve_transient(gw_eigh_bytes) {
        tracker.release_transient(g_pw_bytes + a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return Err(e);
    }
    let eigh_w_res = symmetric_jacobi_eigh_t0(&g_pos_w, p);
    drop(g_pos_w);
    tracker.release_transient(g_pw_bytes);
    let (w_evals, z_vecs) = match eigh_w_res {
        Ok(pair) => pair,
        Err(e) => {
            tracker.release_transient(gw_eigh_bytes + a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
            return Err(e);
        }
    };
    let ev_max = w_evals.first().copied().unwrap_or(0.0);
    let keep = if ev_max <= 0.0 {
        0
    } else {
        w_evals.iter().take(rank.min(p)).take_while(|&&ev| ev > CONTRAST_ENERGY_TOL * ev_max).count()
    };
    if keep == 0 {
        drop(z_vecs);
        drop(w_evals);
        drop(a_pos);
        drop(e_pos);
        drop(lam_pos);
        drop(r_opt);
        drop(mu_b);
        tracker.release_transient(gw_eigh_bytes + a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return empty_outcome(tracker);
    }

    // Reserve `br_bytes` BEFORE allocating `b_cols`.
    let br_bytes = keep * n * 8;
    if let Err(e) = tracker.reserve_transient(br_bytes) {
        drop(z_vecs);
        drop(w_evals);
        tracker.release_transient(gw_eigh_bytes + a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return Err(e);
    }
    let mut svals = vec![0.0_f64; rank];
    let mut b_cols: Vec<Vec<f64>> = Vec::with_capacity(keep);
    for c in 0..keep {
        let sv = sqrt_f64(w_evals[c]);
        svals[c] = sv;
        let inv_sv = 1.0_f64 / sv;
        let zc = &z_vecs[c];
        let mut bc = match try_vec_f64(n, "b_r_col") {
            Ok(v) => v,
            Err(e) => {
                tracker.release_transient(
                    br_bytes + gw_eigh_bytes + a_pos_bytes + e_pos_bytes + mu_bytes + r_bytes,
                );
                return Err(e);
            }
        };
        for (j, ap_j) in a_pos.iter().enumerate() {
            let coef = zc[j] * inv_sv;
            if coef != 0.0 {
                for (dst, &av) in bc.iter_mut().zip(ap_j) {
                    *dst += coef * av;
                }
            }
        }
        b_cols.push(bc);
    }
    drop(z_vecs);
    drop(w_evals);
    drop(a_pos);
    tracker.release_transient(gw_eigh_bytes + a_pos_bytes);

    // Phase 4: Reconstruct V_r = X B_r in one strip pass, then MGS re-orthonormalize in-place.
    let v_bytes = rank * in_dim * 8;
    if let Err(e) = tracker.reserve_transient(v_bytes) {
        tracker.release_transient(br_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return Err(e);
    }
    let mut v_cols = Vec::with_capacity(rank);
    for _ in 0..rank {
        match try_vec_f64(in_dim, "v_r_col") {
            Ok(col) => v_cols.push(col),
            Err(e) => {
                tracker.release_transient(v_bytes + br_bytes + e_pos_bytes + mu_bytes + r_bytes);
                return Err(e);
            }
        }
    }
    if let Err(e) = reconstruct_f64_cols(batch, &mu_b, &b_cols, &mut v_cols[..keep], tracker) {
        tracker.release_transient(v_bytes + br_bytes + e_pos_bytes + mu_bytes + r_bytes);
        return Err(e);
    }
    drop(mu_b);
    tracker.release_transient(mu_bytes);

    let valid_count = mgs_orthonormalize_with_coords_t0(&mut v_cols, &mut b_cols, &mut svals, keep);

    if is_final_visit {
        drop(b_cols);
        tracker.release_transient(br_bytes);
        return Ok(GramSolveOutcome::Final { v_cols, svals });
    }

    // Pass-1 weight-aware carry via R: v_c^T D_+ v_c = sum_k lambda_k (e_k^T (R b_c))^2.
    let mut carry_cols = Vec::with_capacity(valid_count);
    let mut rb = vec![0.0_f64; m];
    if let Some(rm) = r_opt.as_ref() {
        for (vc, bc) in v_cols.into_iter().take(valid_count).zip(&b_cols) {
            rb.fill(0.0_f64);
            for (i, &bi) in bc.iter().enumerate() {
                if bi != 0.0 {
                    for (dst, &rv) in rb.iter_mut().zip(&rm[i * m..(i + 1) * m]) {
                        *dst += rv * bi;
                    }
                }
            }
            let mut var = 0.0_f64;
            for (ek, &lam) in e_pos.iter().zip(&lam_pos) {
                let proj = dot_f64(ek, &rb);
                var += lam * proj * proj;
            }
            if var > 0.0 {
                let scale = sqrt_f64(var);
                let mut col = vc;
                for dst in &mut col {
                    *dst *= scale;
                }
                carry_cols.push(col);
            }
        }
    }
    let kept_carry_bytes = carry_cols.len() * in_dim * 8;
    let dropped_v_bytes = v_bytes.saturating_sub(kept_carry_bytes);
    drop(b_cols);
    drop(e_pos);
    drop(lam_pos);
    drop(r_opt);
    tracker.release_transient(dropped_v_bytes + br_bytes + e_pos_bytes + r_bytes);
    Ok(GramSolveOutcome::Carry { carry_cols })
}
