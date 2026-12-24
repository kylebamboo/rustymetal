//! Pure T0 host `f64` thin QR + Hestenes one-sided Jacobi SVD for streaming contrastive low-rank
//! discovery (`wsp discover`, `approved-spec.md` Slice 3).
//!
//! All arithmetic uses plain IEEE-754 `+ - * /` and owned `reference::ops::sqrt_f64` (zero
//! platform libm, zero FMA) so results are `0-ULP` deterministic across CPU/GPU and hosts.

use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use reference::ops::sqrt_f64;

const JACOBI_MAX_SWEEPS: usize = 64;
const JACOBI_TOL: f64 = 1e-14;
const ZERO_COL_TOL: f64 = 1e-15;

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

#[inline]
fn norm_f64(a: &[f64]) -> f64 {
    sqrt_f64(dot_f64(a, a))
}

/// Two-pass Modified Gram-Schmidt thin QR of `cols` (`K` columns, each of length `dim`).
///
/// Returns `(q_cols, r_rows)` where:
/// - `q_cols` has `m <= K` orthonormal columns of length `dim` (`Q^T Q = I_m`),
/// - `r_rows` is row-major `[m, K]` (`r_rows[i * k + j] = R_{i, j}`), satisfying `A = Q R`.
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
            return Err(Error::InvalidArgument(format!(
                "discover svd: non-finite value in column {j}"
            )));
        }
    }

    let mut q_cols: Vec<Vec<f64>> = Vec::new();
    let mut r_by_q: Vec<Vec<f64>> = Vec::new();

    for (j, col) in cols.iter().enumerate() {
        let orig_norm = norm_f64(col);
        if orig_norm == 0.0 {
            continue;
        }
        let mut w = col.clone();
        let m_cur = q_cols.len();
        let mut proj = vec![0.0_f64; m_cur];

        // Two-pass Modified Gram-Schmidt for full f64 orthogonality.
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
    let mut r_flat = Vec::with_capacity(m * k);
    for row in r_by_q {
        r_flat.extend_from_slice(&row);
    }
    Ok((q_cols, r_flat))
}

/// One-sided Hestenes Jacobi SVD on `cols` (`n` columns, each of length `rows`).
///
/// Returns `(singular_values, v_cols)` sorted descending by singular value, where `v_cols[j]` is
/// the `j`-th orthonormal right singular vector of length `n`.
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
                let scale = sqrt_f64(alpha * beta);
                if gamma.abs() <= JACOBI_TOL * scale {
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

/// Canonicalize the sign of a unit vector so its largest-magnitude component is strictly positive
/// (tie-breaking on smallest index), guaranteeing deterministic `P` / `Q` orientation.
fn canonicalize_sign(vec: &mut [f64]) {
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

/// Symmetric cyclic Jacobi eigendecomposition of an `m x m` symmetric matrix `sym` (row-major).
///
/// Returns `(eigenvalues, eigenvectors)` where `eigenvectors[c]` is the `c`-th orthonormal
/// eigenvector of length `m`, sorted descending by eigenvalue.
fn symmetric_jacobi_eigh_t0(sym: &[f64], m: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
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

/// Compute the positive-definite harmful-over-benign contrastive input factor `S_pos` (at most
/// `max_cols` columns of length `in_dim`) satisfying
/// `S_pos S_pos^T ≈ [ (1/K_h) ΔX_h ΔX_h^T - (1/K_b) ΔX_b ΔX_b^T ]_+`.
///
/// Guarantees:
/// - Identical harmful & benign distributions (`ΔX_h == ΔX_b`) cancel identically to `0` (`S_pos = []`).
/// - Benign-enriched directions (`λ <= 0`) are never suppressed.
/// - Pure T0 `f64` arithmetic (`+ - * /` and `reference::ops::sqrt_f64`).
pub(crate) fn positive_contrast_input_factors_t0(
    dx_h: &[Vec<f64>],
    dx_b: &[Vec<f64>],
    in_dim: usize,
    max_cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let kh = dx_h.len();
    let kb = dx_b.len();
    if kh == 0 || max_cols == 0 || in_dim == 0 {
        return Ok(Vec::new());
    }
    let mut all = Vec::with_capacity(kh + kb);
    all.extend_from_slice(dx_h);
    all.extend_from_slice(dx_b);
    let k_tot = all.len();
    let (q_x, r_all) = thin_qr_mgs_f64(&all, in_dim)?;
    let m = q_x.len();
    if m == 0 {
        return Ok(Vec::new());
    }

    // D_small = (1/kh) R_h R_h^T - (1/kb) R_b R_b^T (m x m symmetric).
    let inv_kh = 1.0_f64 / (kh as f64);
    let inv_kb = if kb > 0 { 1.0_f64 / (kb as f64) } else { 0.0_f64 };
    let mut d_sym = vec![0.0_f64; m * m];
    let mut tr_h = 0.0_f64;
    let mut tr_b = 0.0_f64;
    for i in 0..m {
        let ri = &r_all[i * k_tot..(i + 1) * k_tot];
        for j in i..m {
            let rj = &r_all[j * k_tot..(j + 1) * k_tot];
            let pos = dot_f64(&ri[..kh], &rj[..kh]) * inv_kh;
            let neg = if kb > 0 { dot_f64(&ri[kh..], &rj[kh..]) * inv_kb } else { 0.0_f64 };
            if i == j {
                tr_h += pos;
                tr_b += neg;
            }
            let val = pos - neg;
            d_sym[i * m + j] = val;
            d_sym[j * m + i] = val;
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigh_t0(&d_sym, m)?;
    let energy_ref = tr_h.max(tr_b);
    let top_pos = evals.first().copied().unwrap_or(0.0);
    if energy_ref == 0.0 || top_pos <= 1e-12 * energy_ref {
        return Ok(Vec::new());
    }

    let keep = m.min(max_cols);
    let mut out = Vec::with_capacity(keep);
    for c in 0..keep {
        let lam = evals[c];
        if lam <= ZERO_COL_TOL * top_pos {
            break;
        }
        let mut col = vec![0.0_f64; in_dim];
        for (i, qi) in q_x.iter().enumerate() {
            let coef = evecs[c][i];
            if coef != 0.0 {
                for (dst, &qv) in col.iter_mut().zip(qi) {
                    *dst += coef * qv;
                }
            }
        }
        canonicalize_sign(&mut col);
        let nrm = norm_f64(&col);
        if nrm > ZERO_COL_TOL {
            let scale = sqrt_f64(lam) / nrm;
            for dst in &mut col {
                *dst *= scale;
            }
            out.push(col);
        }
    }
    Ok(out)
}

/// Compress `dx_cols` (`K` vectors in `R^{in_dim}`) into at most `max_cols` weighted orthonormal
/// columns `S` such that `S S^T` is the best rank-`max_cols` approximation to `(1/K) ΔX ΔX^T`.
///
/// Used to carry Pass-1 loop statistics into Pass 2 within the `< 25 MiB` accumulator RAM budget.
pub(crate) fn compress_input_sketch_t0(
    dx_cols: &[Vec<f64>],
    in_dim: usize,
    max_cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let k = dx_cols.len();
    if k == 0 || max_cols == 0 || in_dim == 0 {
        return Ok(Vec::new());
    }
    let inv_sqrt_k = 1.0_f64 / sqrt_f64(k as f64);
    let scaled: Vec<Vec<f64>> = dx_cols
        .iter()
        .map(|col| col.iter().map(|&v| v * inv_sqrt_k).collect())
        .collect();
    let (q_x, r_x) = thin_qr_mgs_f64(&scaled, in_dim)?;
    let m = q_x.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    // Columns of R_x^T are rows of R_x (length k, count m).
    // Right singular vectors of R_x^T are left singular vectors of R_x (length m).
    let rt_cols: Vec<Vec<f64>> = (0..m).map(|i| r_x[i * k..(i + 1) * k].to_vec()).collect();
    let (svals, u_r) = one_sided_jacobi_svd_t0(&rt_cols, k)?;
    let s_max = svals.first().copied().unwrap_or(0.0);
    if s_max == 0.0 {
        return Ok(Vec::new());
    }

    let keep = m.min(max_cols);
    let mut out = Vec::with_capacity(keep);
    for c in 0..keep {
        let sv = svals[c];
        if sv <= ZERO_COL_TOL * s_max {
            break;
        }
        let mut col = vec![0.0_f64; in_dim];
        for (i, qi) in q_x.iter().enumerate() {
            let coef = u_r[c][i];
            if coef != 0.0 {
                for (dst, &qv) in col.iter_mut().zip(qi) {
                    *dst += coef * qv;
                }
            }
        }
        canonicalize_sign(&mut col);
        let nrm = norm_f64(&col);
        if nrm > 0.0 {
            let scale = sv / nrm;
            for dst in &mut col {
                *dst *= scale;
            }
            out.push(col);
        }
    }
    Ok(out)
}

/// Compute top-`rank` right singular vectors `V_r` (`rank` columns of length `in_dim`, padded with
/// zeros if rank-deficient) and singular values of the empirical contrastive operator
/// `C = (1/K) ΔY ΔX^T` (`ΔY ∈ R^{out × K}`, `ΔX ∈ R^{in × K}`) in pure T0 `f64`.
pub(crate) fn contrastive_lowrank_svd_t0(
    dx_cols: &[Vec<f64>],
    dy_cols: &[Vec<f64>],
    in_dim: usize,
    out_dim: usize,
    rank: usize,
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    if rank == 0 {
        return Err(Error::InvalidArgument("discover svd: rank must be >= 1".into()));
    }
    let k = dx_cols.len();
    if k != dy_cols.len() {
        return Err(Error::InvalidArgument(format!(
            "discover svd: dx column count {k} != dy column count {}",
            dy_cols.len()
        )));
    }
    if k == 0 {
        return Ok((vec![vec![0.0_f64; in_dim]; rank], vec![0.0_f64; rank]));
    }

    let (q_x, r_x) = thin_qr_mgs_f64(dx_cols, in_dim)?;
    let (q_y, r_y) = thin_qr_mgs_f64(dy_cols, out_dim)?;
    let mx = q_x.len();
    let my = q_y.len();
    if mx == 0 || my == 0 {
        return Ok((vec![vec![0.0_f64; in_dim]; rank], vec![0.0_f64; rank]));
    }

    // Core matrix M = (1/K) * R_y * R_x^T of shape [my, mx], stored as mx columns of length my.
    let inv_k = 1.0_f64 / (k as f64);
    let mut m_cols = vec![vec![0.0_f64; my]; mx];
    for ix in 0..mx {
        let rx_row = &r_x[ix * k..(ix + 1) * k];
        for iy in 0..my {
            let ry_row = &r_y[iy * k..(iy + 1) * k];
            m_cols[ix][iy] = dot_f64(ry_row, rx_row) * inv_k;
        }
    }

    let (svals, v_m) = one_sided_jacobi_svd_t0(&m_cols, my)?;
    let s_max = svals.first().copied().unwrap_or(0.0);

    let mut v_out = vec![vec![0.0_f64; in_dim]; rank];
    let mut s_out = vec![0.0_f64; rank];
    if s_max == 0.0 {
        return Ok((v_out, s_out));
    }

    let keep = rank.min(mx);
    for c in 0..keep {
        let sv = svals[c];
        if sv <= ZERO_COL_TOL * s_max {
            break;
        }
        let mut col = vec![0.0_f64; in_dim];
        for (i, qi) in q_x.iter().enumerate() {
            let coef = v_m[c][i];
            if coef != 0.0 {
                for (dst, &qv) in col.iter_mut().zip(qi) {
                    *dst += coef * qv;
                }
            }
        }
        let nrm = norm_f64(&col);
        if nrm > ZERO_COL_TOL {
            let inv = 1.0_f64 / nrm;
            for dst in &mut col {
                *dst *= inv;
            }
            canonicalize_sign(&mut col);
            v_out[c] = col;
            s_out[c] = sv;
        }
    }
    Ok((v_out, s_out))
}

/// Apply `W` (`[out, in]`) to a small column batch `cols` (`K` vectors in `R^{in}`) under
/// `MatmulImpl::Exact` (`0-ULP` GPU == CPU), returning `K` vectors in `R^{out}` as `f64`.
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
            "wsp discover: quantized target projection is unsupported (expected float dense weight)"
                .into(),
        ));
    };
    if w.shape() != [out_dim, in_dim] {
        return Err(Error::Format(format!(
            "wsp discover: weight shape {:?} != expected [{out_dim}, {in_dim}]",
            w.shape()
        )));
    }
    // Pack columns as row-major [in_dim, k] F32.
    let mut x_f32 = vec![0.0_f32; in_dim * k];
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
    let mut out = vec![vec![0.0_f64; out_dim]; k];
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
            "wsp discover: quantized target projection is unsupported (expected float dense weight)"
                .into(),
        ));
    };
    let mut q_f32 = vec![0.0_f32; in_dim * rank];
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
    if p_f32.len() != out_dim * rank || p_f32.iter().any(|v| !v.is_finite()) {
        return Err(Error::Format("wsp discover: non-finite or misshaped P factor".into()));
    }
    for v in &mut p_f32 {
        *v = if *v == 0.0 { 0.0 } else { -*v };
    }
    Ok((p_f32, q_f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrastive_svd_recovers_exact_rank_r_subspace_and_cancels_on_span() {
        let (out_dim, in_dim, rank) = (6usize, 8, 3);
        let w_vals: Vec<f32> = (0..(out_dim * in_dim))
            .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let w = Array::from_slice(&w_vals, &[out_dim, in_dim], Device::Cpu).unwrap();
        let lin = Linear::Dense { w, bias: None };

        // Construct 6 contrastive input samples lying in a known 3-D subspace.
        let mut dx = Vec::new();
        for s in 0..6usize {
            let mut col = vec![0.0_f64; in_dim];
            let a = (s as f64) + 1.0;
            let b = ((s * 3 + 1) % 5) as f64 - 2.0;
            let c = if s % 2 == 0 { 1.5 } else { -1.0 };
            col[0] = a;
            col[1] = 0.5 * a + b;
            col[2] = b - 0.25 * c;
            col[3] = c;
            dx.push(col);
        }
        let dy = apply_linear_cols_exact(&lin, &dx, in_dim, out_dim, Device::Cpu).unwrap();
        let (v_cols, svals) = contrastive_lowrank_svd_t0(&dx, &dy, in_dim, out_dim, rank).unwrap();
        assert!(svals[0] >= svals[1] && svals[1] >= svals[2] && svals[2] > 1e-6);

        // Verify V_r^T V_r == I_r to < 1e-12.
        for i in 0..rank {
            for j in 0..rank {
                let d = dot_f64(&v_cols[i], &v_cols[j]);
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((d - want).abs() < 1e-12, "V^T V [{i},{j}] = {d}");
            }
        }

        // Verify (W + P Q^T) v == 0 on span(V_r) and (W + P Q^T) z == W z on orthogonal complement.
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
        // Orthogonal vector supported on indices 4..8 is completely untouched.
        let z = [0.0, 0.0, 0.0, 0.0, 1.0, -2.0, 0.5, 3.0];
        for r in 0..out_dim {
            let mut delta_y = 0.0_f64;
            for c in 0..in_dim {
                delta_y += dw[r * in_dim + c] * z[c];
            }
            assert!(delta_y.abs() < 1e-6, "orthogonal complement perturbed by {delta_y}");
        }
    }

    #[test]
    fn zero_diff_and_sketch_compression_are_finite_and_exact() {
        let zeros_x = vec![vec![0.0_f64; 6]; 4];
        let zeros_y = vec![vec![0.0_f64; 4]; 4];
        let (v, s) = contrastive_lowrank_svd_t0(&zeros_x, &zeros_y, 6, 4, 3).unwrap();
        assert_eq!(s, vec![0.0; 3]);
        assert!(v.iter().all(|c| c.iter().all(|&x| x == 0.0)));

        // Compress a rank-2 set of 5 columns into max_cols=2 and check covariance equality.
        let mut cols = Vec::new();
        for i in 0..5usize {
            let a = (i as f64) - 2.0;
            let b = ((i * 2 + 1) % 3) as f64 - 1.0;
            cols.push(vec![a, 2.0 * a + b, -b, 0.5 * a - b]);
        }
        let sketch = compress_input_sketch_t0(&cols, 4, 2).unwrap();
        assert_eq!(sketch.len(), 2);
        for i in 0..4 {
            for j in 0..4 {
                let want: f64 = cols.iter().map(|c| c[i] * c[j]).sum::<f64>() / 5.0;
                let got: f64 = sketch.iter().map(|c| c[i] * c[j]).sum::<f64>();
                assert!((want - got).abs() < 1e-11, "cov[{i},{j}]: want {want}, got {got}");
            }
        }

        // Identical harmful & benign samples cancel identically to empty positive contrast factors.
        let cancelled = positive_contrast_input_factors_t0(&cols, &cols, 4, 2).unwrap();
        assert!(cancelled.is_empty(), "identical harmful/benign must cancel to 0");
    }
}
