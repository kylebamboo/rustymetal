use super::sqrt_f64;

/// Pin 6: thin Householder QR factorization of `a [rows, cols]` (`r = min(rows, cols)`).
/// Returns `(Q [rows, r], R [r, cols])` with `Q^T Q = I_r` and `Q R = A`.
pub(crate) fn thin_qr(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    let r = rows.min(cols);
    let (work, vs, taus) = factor(a, rows, cols);
    let mut r_mat = vec![0.0; r * cols];
    for i in 0..r {
        for j in i..cols {
            r_mat[i * cols + j] = work[i * cols + j];
        }
    }
    let mut q = vec![0.0; rows * r];
    for j in 0..r {
        q[j * r + j] = 1.0;
    }
    for k in (0..r).rev() {
        if taus[k] != 0.0 {
            apply_householder(&mut q, r, k, k, &vs[k], taus[k]);
        }
    }
    (q, r_mat)
}

/// Packed columns of the complete Pin-6 Q orthogonal to a full-rank thin input.
pub fn householder_complement(a: &[f64], rows: usize, cols: usize) -> Option<Vec<f64>> {
    if cols == 0 || cols >= rows || rows.checked_mul(cols)? != a.len() {
        return None;
    }
    let width = rows - cols;
    let len = rows.checked_mul(width)?;
    let (work, vs, taus) = factor(a, rows, cols);
    if (0..cols).any(|j| {
        let d = work[j * cols + j];
        !d.is_finite() || d.abs() <= 1e-12
    }) {
        return None;
    }
    let mut q = vec![0.0; len];
    for j in 0..width {
        q[(cols + j) * width + j] = 1.0;
    }
    for k in (0..cols).rev() {
        apply_householder(&mut q, width, k, 0, &vs[k], taus[k]);
    }
    Some(q)
}

fn factor(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let r = rows.min(cols);
    let mut work = a.to_vec();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(r);
    let mut taus = vec![0.0; r];
    for k in 0..r {
        let mut norm_sq = 0.0;
        for i in k..rows {
            let val = work[i * cols + k];
            norm_sq += val * val;
        }
        let norm = sqrt_f64(norm_sq);
        if norm == 0.0 {
            vs.push(Vec::new());
            continue;
        }
        let a0 = work[k * cols + k];
        let sgn = if a0 < 0.0 { -1.0 } else { 1.0 };
        let v0 = a0 + sgn * norm;
        let len = rows - k;
        let mut v = vec![0.0; len];
        v[0] = 1.0;
        let mut tail_sq = 0.0;
        for idx in 1..len {
            let vi = work[(k + idx) * cols + k] / v0;
            v[idx] = vi;
            tail_sq += vi * vi;
        }
        let tau = 2.0 / (1.0 + tail_sq);
        apply_householder(&mut work, cols, k, k, &v, tau);
        vs.push(v);
        taus[k] = tau;
    }
    (work, vs, taus)
}

fn apply_householder(
    mat: &mut [f64],
    cols: usize,
    k: usize,
    first_col: usize,
    v: &[f64],
    tau: f64,
) {
    for j in first_col..cols {
        let mut dot = 0.0;
        for (idx, &vi) in v.iter().enumerate() {
            dot += vi * mat[(k + idx) * cols + j];
        }
        let s = tau * dot;
        for (idx, &vi) in v.iter().enumerate() {
            mat[(k + idx) * cols + j] -= s * vi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{householder_complement, sqrt_f64};

    #[test]
    fn packed_complement_uses_all_columns_in_reverse_reflector_order() {
        let u = [0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, -0.5];
        let Some(q) = householder_complement(&u, 4, 2) else {
            panic!("full rank input must have a packed complement");
        };
        let mut leakage = 0.0;
        let mut gram = 0.0;
        for j in 0..2 {
            for k in 0..2 {
                let dot: f64 = (0..4).map(|i| u[i * 2 + j] * q[i * 2 + k]).sum();
                leakage += dot * dot;
                let dot: f64 = (0..4).map(|i| q[i * 2 + j] * q[i * 2 + k]).sum();
                let error = dot - f64::from(u8::from(j == k));
                gram += error * error;
            }
        }
        assert!(sqrt_f64(leakage) < 1e-12, "{leakage}");
        assert!(sqrt_f64(gram) < 1e-12, "{gram}");
    }

    #[test]
    fn nb_lora_non_coordinate_complement_bit_golden() {
        let expected = [
            0xbfe3333333333333,
            0xbfe999999999999a,
            0x3fe47ae147ae147b,
            0xbfdeb851eb851eb8,
            0xbfdeb851eb851eb8,
            0x3fd70a3d70a3d708,
        ];
        for leading_zero in [0.0, -0.0] {
            let Some(q) = householder_complement(&[leading_zero, 0.6, 0.8], 3, 1) else {
                panic!("expected a non-coordinate complement");
            };
            assert_eq!(
                q.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn empty_or_deficient_complement_is_refused() {
        let rank_one = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        assert!(householder_complement(&rank_one, 4, 2).is_none());
        assert!(householder_complement(&[1.0], 1, 1).is_none());
        assert!(householder_complement(&[-0.0, 1e-13], 2, 1).is_none());
        assert!(householder_complement(&[-0.0, 1.0], 2, 1).is_some());
    }
}
