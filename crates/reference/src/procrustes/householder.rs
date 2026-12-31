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

const PARALLEL_WORK_THRESHOLD: usize = 262_144;
const MAX_WORKERS: usize = 16;

fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, MAX_WORKERS)
}

fn accumulate_scaled_dots(
    sub: &[f64],
    cols: usize,
    col_start: usize,
    v: &[f64],
    tau: f64,
    strip: &mut [f64],
) {
    let col_end = col_start + strip.len();
    for (idx, &vi) in v.iter().enumerate() {
        let row = &sub[idx * cols + col_start..idx * cols + col_end];
        for (dot, &mij) in strip.iter_mut().zip(row) {
            *dot += vi * mij;
        }
    }
    for dot in strip.iter_mut() {
        *dot *= tau;
    }
}

fn subtract_outer_product(
    mat_chunk: &mut [f64],
    cols: usize,
    first_col: usize,
    v_chunk: &[f64],
    dots: &[f64],
) {
    for (row, &vi) in mat_chunk.chunks_exact_mut(cols).zip(v_chunk) {
        for (mij, &s) in row[first_col..cols].iter_mut().zip(dots) {
            *mij -= s * vi;
        }
    }
}

fn apply_householder(
    mat: &mut [f64],
    cols: usize,
    k: usize,
    first_col: usize,
    v: &[f64],
    tau: f64,
) {
    if v.is_empty() || first_col >= cols {
        return;
    }
    let rows = v.len();
    let width = cols - first_col;
    let sub = &mut mat[k * cols..(k + rows) * cols];
    let mut dots = vec![0.0_f64; width];
    let threads = if rows.saturating_mul(width) >= PARALLEL_WORK_THRESHOLD {
        worker_count()
    } else {
        1
    };

    let chunk_cols = if threads > 1 {
        width.div_ceil(threads).next_multiple_of(16)
    } else {
        width
    };
    if threads > 1 && chunk_cols < width {
        let sub_ro: &[f64] = sub;
        std::thread::scope(|scope| {
            for (chunk_idx, strip) in dots.chunks_mut(chunk_cols).enumerate() {
                let col_start = first_col + chunk_idx * chunk_cols;
                scope.spawn(move || {
                    accumulate_scaled_dots(sub_ro, cols, col_start, v, tau, strip);
                });
            }
        });
    } else {
        accumulate_scaled_dots(sub, cols, first_col, v, tau, &mut dots);
    }

    let chunk_rows = if threads > 1 {
        rows.div_ceil(threads)
    } else {
        rows
    };
    if threads > 1 && chunk_rows < rows {
        let dots_ro: &[f64] = &dots;
        std::thread::scope(|scope| {
            for (mat_chunk, v_chunk) in sub
                .chunks_mut(chunk_rows * cols)
                .zip(v.chunks(chunk_rows))
            {
                scope.spawn(move || {
                    subtract_outer_product(mat_chunk, cols, first_col, v_chunk, dots_ro);
                });
            }
        });
    } else {
        subtract_outer_product(sub, cols, first_col, v, &dots);
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_householder, householder_complement, sqrt_f64, thin_qr};

    fn naive_apply_householder(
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

    fn naive_factor(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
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
            naive_apply_householder(&mut work, cols, k, k, &v, tau);
            vs.push(v);
            taus[k] = tau;
        }
        (work, vs, taus)
    }

    fn naive_thin_qr(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
        let r = rows.min(cols);
        let (work, vs, taus) = naive_factor(a, rows, cols);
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
                naive_apply_householder(&mut q, r, k, k, &vs[k], taus[k]);
            }
        }
        (q, r_mat)
    }

    fn naive_householder_complement(a: &[f64], rows: usize, cols: usize) -> Option<Vec<f64>> {
        if cols == 0 || cols >= rows || rows.checked_mul(cols)? != a.len() {
            return None;
        }
        let width = rows - cols;
        let len = rows.checked_mul(width)?;
        let (work, vs, taus) = naive_factor(a, rows, cols);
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
            naive_apply_householder(&mut q, width, k, 0, &vs[k], taus[k]);
        }
        Some(q)
    }

    fn det_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut out = Vec::with_capacity(rows * cols);
        for idx in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = if idx % 29 == 0 {
                -0.0
            } else if idx % 31 == 0 {
                0.0
            } else {
                let bits = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                (bits * 2.0 - 1.0) * 1.25
            };
            out.push(val);
        }
        out
    }

    fn bits_of(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn apply_householder_bit_parity_edges_and_parallel() {
        // Edge cases: empty reflector, first_col == cols, and tau == 0.0 preserving -0.0.
        for &(rows, cols, k, first_col, v_len, tau) in &[
            (8, 6, 2, 1, 0, 1.5),
            (8, 6, 2, 6, 6, 1.5),
            (8, 6, 2, 1, 6, 0.0),
            (32, 12, 3, 2, 29, 1.75),
            (517, 513, 0, 3, 517, 1.625),
        ] {
            let mut got = det_matrix(rows, cols, 0x1111_2222_3333_4444 ^ (rows as u64));
            let mut want = got.clone();
            let v = det_matrix(v_len, 1, 0x5555_6666_7777_8888 ^ (cols as u64));
            apply_householder(&mut got, cols, k, first_col, &v, tau);
            naive_apply_householder(&mut want, cols, k, first_col, &v, tau);
            assert_eq!(
                bits_of(&got),
                bits_of(&want),
                "apply_householder bit mismatch for ({rows}, {cols}, k={k}, first={first_col}, v_len={v_len}, tau={tau})"
            );
        }
    }

    #[test]
    fn householder_complement_and_thin_qr_bit_parity_below_and_above_threshold() {
        for &(d, p) in &[(32usize, 4usize), (517, 7)] {
            let a = det_matrix(d, p, 0x9e37_79b9_7f4a_7c15 ^ ((d as u64) << 16) ^ (p as u64));
            let got = householder_complement(&a, d, p)
                .unwrap_or_else(|| panic!("expected complement for ({d}, {p})"));
            let want = naive_householder_complement(&a, d, p)
                .unwrap_or_else(|| panic!("expected naive complement for ({d}, {p})"));
            assert_eq!(bits_of(&got), bits_of(&want), "complement mismatch ({d}, {p})");
        }
        // Thin QR below threshold (32x4) and above threshold (8192x33 -> 270,336 >= 262,144).
        for &(rows, cols) in &[(32usize, 4usize), (8192, 33)] {
            let a = det_matrix(rows, cols, 0x243f_6a88_85a3_08d3 ^ (rows as u64));
            let (got_q, got_r) = thin_qr(&a, rows, cols);
            let (want_q, want_r) = naive_thin_qr(&a, rows, cols);
            assert_eq!(bits_of(&got_q), bits_of(&want_q), "thin_qr Q mismatch ({rows}, {cols})");
            assert_eq!(bits_of(&got_r), bits_of(&want_r), "thin_qr R mismatch ({rows}, {cols})");
        }
    }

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
