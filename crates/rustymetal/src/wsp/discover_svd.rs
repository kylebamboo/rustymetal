//! Pure T0 host `f64` incremental thin QR, symmetric cyclic Jacobi eigensolver, and Hestenes
//! one-sided Jacobi weight-aware SVD for streaming contrastive low-rank discovery (`wsp discover`,
//! `approved-spec.md` Slice 3).
//!
//! All host arithmetic uses plain IEEE-754 `+ - * /` and owned `reference::ops::sqrt_f64` (zero
//! platform libm, zero FMA) so results are `0-ULP` deterministic across CPU/GPU and hosts.

#[path = "discover_sketch.rs"]
mod sketch;

pub(crate) use sketch::IncrementalContrastSketch;

use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use reference::ops::sqrt_f64;

const JACOBI_MAX_SWEEPS: usize = 64;
const JACOBI_TOL: f64 = 1e-14;
pub(super) const ZERO_COL_TOL: f64 = 1e-15;
pub(super) const CONTRAST_ENERGY_TOL: f64 = 1e-12;

#[inline]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

#[inline]
pub(crate) fn norm_f64(a: &[f64]) -> f64 {
    sqrt_f64(dot_f64(a, a))
}

pub(super) fn try_vec_f64(len: usize, what: &str) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve {len} f64s for {what}: {e}")))?;
    v.resize(len, 0.0_f64);
    Ok(v)
}

fn try_vec_f32(len: usize, what: &str) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve {len} f32s for {what}: {e}")))?;
    v.resize(len, 0.0_f32);
    Ok(v)
}

/// Canonicalize sign so the largest-magnitude component is strictly positive (tie-break: smallest index).
pub(super) fn canonicalize_sign(vec: &mut [f64]) {
    let mut best_idx = 0usize;
    let mut best_abs = -1.0_f64;
    for (i, &x) in vec.iter().enumerate() {
        let ax = x.abs();
        if ax > best_abs {
            best_abs = ax;
            best_idx = i;
        }
    }
    if best_abs > 0.0 && vec[best_idx] < 0.0 {
        for x in vec.iter_mut() {
            *x = -*x;
        }
    }
}

/// Two-pass Modified Gram-Schmidt thin QR of `cols` (`K` columns, each of length `dim`).
/// Returns `(q_cols, r_flat)` where `r_flat` is row-major `[m, K]` and `A = Q R`.
pub(crate) fn thin_qr_mgs_f64(cols: &[Vec<f64>], dim: usize) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let k = cols.len();
    if dim == 0 || k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    for (j, col) in cols.iter().enumerate() {
        if col.len() != dim {
            return Err(Error::InvalidArgument(format!(
                "discover svd: column {j} len {} != expected dim {dim}",
                col.len()
            )));
        }
        if col.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(format!("discover svd: non-finite value in column {j}")));
        }
    }

    let mut q_cols: Vec<Vec<f64>> = Vec::new();
    let mut r_by_q: Vec<Vec<f64>> = Vec::new();

    for (j, col) in cols.iter().enumerate() {
        let orig_norm = norm_f64(col);
        if orig_norm == 0.0 {
            continue;
        }
        let mut w = try_vec_f64(dim, "qr_col")?;
        w.copy_from_slice(col);
        let m_cur = q_cols.len();
        let mut proj = vec![0.0_f64; m_cur];

        for _pass in 0..2 {
            for (i, qi) in q_cols.iter().enumerate() {
                let d = dot_f64(qi, &w);
                proj[i] += d;
                for (dst, &qval) in w.iter_mut().zip(qi) {
                    *dst -= d * qval;
                }
            }
        }
        for (i, &val) in proj.iter().enumerate() {
            r_by_q[i][j] = val;
        }
        let wn = norm_f64(&w);
        if wn > ZERO_COL_TOL * orig_norm {
            let inv = 1.0_f64 / wn;
            for dst in &mut w {
                *dst *= inv;
            }
            q_cols.push(w);
            let mut r_row = vec![0.0_f64; k];
            r_row[j] = wn;
            r_by_q.push(r_row);
        }
    }

    let m = q_cols.len();
    let mut r_flat = try_vec_f64(m.checked_mul(k).ok_or_else(|| Error::Format("qr R overflow".into()))?, "qr_r")?;
    for (i, row) in r_by_q.iter().enumerate() {
        r_flat[i * k..(i + 1) * k].copy_from_slice(row);
    }
    Ok((q_cols, r_flat))
}

/// One-sided Hestenes Jacobi SVD on `cols` (`n` columns, each of length `rows`).
/// Returns `(singular_values, v_cols)` sorted descending by singular value.
pub(crate) fn one_sided_jacobi_svd_t0(cols: &[Vec<f64>], rows: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = cols.len();
    if n == 0 || rows == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a: Vec<Vec<f64>> = cols.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut e = vec![0.0_f64; n];
            e[j] = 1.0_f64;
            e
        })
        .collect();

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let alpha = dot_f64(&a[p], &a[p]);
                let beta = dot_f64(&a[q], &a[q]);
                let gamma = dot_f64(&a[p], &a[q]);
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                if gamma.abs() <= JACOBI_TOL * sqrt_f64(alpha * beta) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0_f64 * gamma);
                let t = if zeta >= 0.0 {
                    1.0_f64 / (zeta + sqrt_f64(1.0_f64 + zeta * zeta))
                } else {
                    -1.0_f64 / (-zeta + sqrt_f64(1.0_f64 + zeta * zeta))
                };
                let c = 1.0_f64 / sqrt_f64(1.0_f64 + t * t);
                let s = c * t;

                let (left_a, right_a) = a.split_at_mut(q);
                for (ap_slot, aq_slot) in left_a[p].iter_mut().zip(right_a[0].iter_mut()) {
                    let (ap, aq) = (*ap_slot, *aq_slot);
                    *ap_slot = c * ap - s * aq;
                    *aq_slot = s * ap + c * aq;
                }
                let (left_v, right_v) = v.split_at_mut(q);
                for (vp_slot, vq_slot) in left_v[p].iter_mut().zip(right_v[0].iter_mut()) {
                    let (vp, vq) = (*vp_slot, *vq_slot);
                    *vp_slot = c * vp - s * vq;
                    *vq_slot = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut pairs: Vec<(usize, f64)> = (0..n).map(|j| (j, norm_f64(&a[j]))).collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    let mut svals = Vec::with_capacity(n);
    let mut v_sorted = Vec::with_capacity(n);
    for (idx, sv) in pairs {
        svals.push(sv);
        v_sorted.push(v[idx].clone());
    }
    Ok((svals, v_sorted))
}

/// Symmetric cyclic Jacobi eigendecomposition of an `m x m` row-major symmetric matrix.
pub(crate) fn symmetric_jacobi_eigh_t0(sym: &[f64], m: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a = sym.to_vec();
    let mut v: Vec<Vec<f64>> = (0..m)
        .map(|j| {
            let mut e = vec![0.0_f64; m];
            e[j] = 1.0_f64;
            e
        })
        .collect();

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut converged = true;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let scale = app.abs().max(aqq.abs()).max(1e-30);
                if apq.abs() <= JACOBI_TOL * scale {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0_f64 * apq);
                let t = if tau >= 0.0 {
                    1.0_f64 / (tau + sqrt_f64(1.0_f64 + tau * tau))
                } else {
                    -1.0_f64 / (-tau + sqrt_f64(1.0_f64 + tau * tau))
                };
                let c = 1.0_f64 / sqrt_f64(1.0_f64 + t * t);
                let s = c * t;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a[k * m + p] = np;
                        a[p * m + k] = np;
                        a[k * m + q] = nq;
                        a[q * m + k] = nq;
                    }
                }
                let (left_v, right_v) = v.split_at_mut(q);
                for (vp_slot, vq_slot) in left_v[p].iter_mut().zip(right_v[0].iter_mut()) {
                    let (vp, vq) = (*vp_slot, *vq_slot);
                    *vp_slot = c * vp - s * vq;
                    *vq_slot = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut pairs: Vec<(usize, f64)> = (0..m).map(|j| (j, a[j * m + j])).collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    let mut evals = Vec::with_capacity(m);
    let mut evecs = Vec::with_capacity(m);
    for (idx, ev) in pairs {
        evals.push(ev);
        evecs.push(v[idx].clone());
    }
    Ok((evals, evecs))
}

/// Apply `W` (`[out_dim, in_dim]`) to `cols` (`K` vectors in `R^{in_dim}`) under `MatmulImpl::Exact`
/// (`0-ULP` GPU == CPU), returning `K` vectors in `R^{out_dim}` as `f64`.
pub(crate) fn apply_linear_cols_exact(
    linear: &Linear,
    cols: &[Vec<f64>],
    in_dim: usize,
    out_dim: usize,
    device: Device,
) -> Result<Vec<Vec<f64>>> {
    let k = cols.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let Linear::Dense { w, .. } = linear else {
        return Err(Error::Unsupported(
            "wsp discover: quantized target projection is unsupported (expected float dense weight)".into(),
        ));
    };
    if w.shape() != [out_dim, in_dim] {
        return Err(Error::Format(format!(
            "wsp discover: weight shape {:?} != expected [{out_dim}, {in_dim}]",
            w.shape()
        )));
    }
    let x_len = in_dim.checked_mul(k).ok_or_else(|| Error::Format("discover matmul x overflow".into()))?;
    let mut x_f32 = try_vec_f32(x_len, "exact_matmul_x")?;
    for (c, col) in cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            let vf = v as f32;
            if !vf.is_finite() {
                return Err(Error::Format("wsp discover: non-finite input vector in Exact matmul".into()));
            }
            x_f32[r * k + c] = vf;
        }
    }
    let w_f32 = if w.dtype() == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
    let x_arr = Array::from_slice(&x_f32, &[in_dim, k], device)?;
    let y_arr = MatmulImpl::Exact.matmul(&w_f32, &x_arr)?;
    crate::eval(&[&y_arr])?;
    let y_flat = y_arr.to_vec()?;
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        out.push(try_vec_f64(out_dim, "exact_matmul_y")?);
    }
    for r in 0..out_dim {
        for c in 0..k {
            let v = f64::from(y_flat[r * k + c]);
            if !v.is_finite() {
                return Err(Error::Format("wsp discover: non-finite output in Exact matmul".into()));
            }
            out[c][r] = v;
        }
    }
    Ok(out)
}

/// Weight-aware rank-`r` SVD over ALL positive-contrast modes `F_pos = Q_pos diag(sqrt(pos_evals))`:
/// forms `C = W F_pos` (`[out_dim, p]`), computes its exact T0 `f64` SVD via thin QR on `C` +
/// Hestenes one-sided Jacobi SVD on `R`, and truncates to `rank` ONLY AFTER multiplying by `W`.
///
/// Returns `(v_cols, svals)` where `v_cols` has `rank` canonicalized orthonormal input vectors
/// (zero-padded when rank-deficient) and `svals` are the descending singular values of `W F_pos`.
pub(crate) fn weight_aware_contrastive_svd_t0(
    q_pos: &[Vec<f64>],
    pos_evals: &[f64],
    linear: &Linear,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    device: Device,
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    if rank == 0 {
        return Err(Error::InvalidArgument("discover svd: rank must be >= 1".into()));
    }
    let p = q_pos.len();
    if p != pos_evals.len() {
        return Err(Error::Internal("discover svd: q_pos / pos_evals length mismatch".into()));
    }
    let mut v_out = Vec::with_capacity(rank);
    for _ in 0..rank {
        v_out.push(try_vec_f64(in_dim, "v_out_col")?);
    }
    let mut s_out = vec![0.0_f64; rank];
    if p == 0 {
        return Ok((v_out, s_out));
    }

    // Apply W to orthonormal Q_pos under MatmulImpl::Exact (0-ULP GPU == CPU), then scale by sqrt(lambda).
    let mut c_cols = apply_linear_cols_exact(linear, q_pos, in_dim, out_dim, device)?;
    for (col, &lam) in c_cols.iter_mut().zip(pos_evals) {
        let s = sqrt_f64(lam);
        for dst in col.iter_mut() {
            *dst *= s;
        }
    }

    let (q_y, r_y) = thin_qr_mgs_f64(&c_cols, out_dim)?;
    let my = q_y.len();
    if my == 0 {
        return Ok((v_out, s_out));
    }
    // Extract p columns of R_y (each of length my).
    let mut r_cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut rc = vec![0.0_f64; my];
        for i in 0..my {
            rc[i] = r_y[i * p + j];
        }
        r_cols.push(rc);
    }
    let (svals, v_m) = one_sided_jacobi_svd_t0(&r_cols, my)?;
    let s_max = svals.first().copied().unwrap_or(0.0);
    if s_max == 0.0 {
        return Ok((v_out, s_out));
    }

    let keep = rank.min(p);
    for c in 0..keep {
        let sv = svals[c];
        if sv <= ZERO_COL_TOL * s_max {
            break;
        }
        let col = &mut v_out[c];
        for (i, qi) in q_pos.iter().enumerate() {
            let coef = v_m[c][i];
            if coef != 0.0 {
                for (dst, &qv) in col.iter_mut().zip(qi) {
                    *dst += coef * qv;
                }
            }
        }
        let nrm = norm_f64(col);
        if nrm > ZERO_COL_TOL {
            let inv = 1.0_f64 / nrm;
            for dst in col.iter_mut() {
                *dst *= inv;
            }
            canonicalize_sign(col);
            s_out[c] = sv;
        } else {
            col.fill(0.0);
        }
    }
    Ok((v_out, s_out))
}

/// Select up to `max_carry` weight-aware input carry factors `S = [sqrt(v_c^T D_+ v_c) * v_c]`
/// from `(q_pos, pos_evals)` for Pass-1 -> Pass-2 loop carry without dropping dominant weight-aware modes.
pub(crate) fn select_weight_aware_carry_t0(
    q_pos: &[Vec<f64>],
    pos_evals: &[f64],
    linear: &Linear,
    in_dim: usize,
    out_dim: usize,
    max_carry: usize,
    device: Device,
) -> Result<Vec<Vec<f64>>> {
    let p = q_pos.len();
    if p == 0 || max_carry == 0 {
        return Ok(Vec::new());
    }
    if p <= max_carry {
        let mut out = Vec::with_capacity(p);
        for (q, &lam) in q_pos.iter().zip(pos_evals) {
            let s = sqrt_f64(lam);
            let mut col = try_vec_f64(in_dim, "carry_col")?;
            for (dst, &qv) in col.iter_mut().zip(q) {
                *dst = qv * s;
            }
            out.push(col);
        }
        return Ok(out);
    }
    // Truncate using weight-aware SVD so dominant W * F_pos modes are retained across loop passes.
    let (v_cols, svals) =
        weight_aware_contrastive_svd_t0(q_pos, pos_evals, linear, in_dim, out_dim, max_carry, device)?;
    let mut out = Vec::new();
    for (v, &sv) in v_cols.into_iter().zip(&svals) {
        if sv == 0.0 {
            break;
        }
        // Input variance along unit direction v under D_+ = sum_i lam_i q_i q_i^T.
        let mut var = 0.0_f64;
        for (qi, &lam) in q_pos.iter().zip(pos_evals) {
            let proj = dot_f64(qi, &v);
            var += lam * proj * proj;
        }
        if var > 0.0 {
            let scale = sqrt_f64(var);
            let mut col = v;
            for dst in &mut col {
                *dst *= scale;
            }
            out.push(col);
        }
    }
    Ok(out)
}

/// Compute `Q = V_r` (`[in_dim, rank]` `F32`) and `P = -W V_r` (`[out_dim, rank]` `F32`) under
/// `MatmulImpl::Exact` (`0-ULP` GPU == CPU), verifying every output entry is finite.
pub(crate) fn build_pq_factors_exact(
    linear: &Linear,
    v_cols: &[Vec<f64>],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    device: Device,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if v_cols.len() != rank {
        return Err(Error::Internal(format!(
            "discover svd: v_cols len {} != rank {rank}",
            v_cols.len()
        )));
    }
    let Linear::Dense { w, .. } = linear else {
        return Err(Error::Unsupported(
            "wsp discover: quantized target projection is unsupported (expected float dense weight)".into(),
        ));
    };
    let q_len = in_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover Q overflow".into()))?;
    let p_len = out_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover P overflow".into()))?;
    let mut q_f32 = try_vec_f32(q_len, "q_f32")?;
    for (c, col) in v_cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            let vf = v as f32;
            if !vf.is_finite() {
                return Err(Error::Format("wsp discover: non-finite Q factor".into()));
            }
            q_f32[r * rank + c] = vf;
        }
    }
    let w_f32 = if w.dtype() == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
    let q_arr = Array::from_slice(&q_f32, &[in_dim, rank], device)?;
    let p_arr = MatmulImpl::Exact.matmul(&w_f32, &q_arr)?;
    crate::eval(&[&p_arr])?;
    let mut p_f32 = p_arr.to_vec()?;
    if p_f32.len() != p_len || p_f32.iter().any(|v| !v.is_finite()) {
        return Err(Error::Format("wsp discover: non-finite or misshaped P factor".into()));
    }
    for v in &mut p_f32 {
        *v = if *v == 0.0 { 0.0 } else { -*v };
    }
    Ok((p_f32, q_f32))
}

#[cfg(test)]
#[path = "discover_svd_tests.rs"]
mod tests;
