//! Streaming incremental orthonormal-basis contrastive covariance accumulator (`<= q_cap` basis
//! columns live at any moment, zero full-cohort `[B_h + B_b, in_dim]` host buffer).

use super::{
    CONTRAST_ENERGY_TOL, ZERO_COL_TOL, canonicalize_sign, dot_f64, norm_f64,
    symmetric_jacobi_eigh_t0, try_vec_f64,
};
use crate::{Error, Result};
use reference::ops::sqrt_f64;

/// Rotate `q_cols` (`m` columns of length `dim`) IN-PLACE by `u_cols` (`k_keep <= m` columns of
/// length `m`): `Q_new[:, a] = sum_{b=0..m} Q[:, b] * u_cols[a][b]`. Uses only `k_keep` `f64`
/// scratch (never allocates a second `[dim, m]` basis).
fn rotate_basis_in_place(q_cols: &mut Vec<Vec<f64>>, u_cols: &[Vec<f64>], dim: usize) {
    let m = q_cols.len();
    let k_keep = u_cols.len();
    debug_assert!(k_keep <= m);
    let mut row_tmp = vec![0.0_f64; k_keep];
    for r in 0..dim {
        for (a, ua) in u_cols.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (b, qb) in q_cols.iter().enumerate() {
                acc += qb[r] * ua[b];
            }
            row_tmp[a] = acc;
        }
        for (a, &val) in row_tmp.iter().enumerate() {
            q_cols[a][r] = val;
        }
    }
    q_cols.truncate(k_keep);
}

fn grow_sym_matrix(mat: &mut Vec<f64>, old_m: usize) {
    let new_m = old_m + 1;
    let mut grown = vec![0.0_f64; new_m * new_m];
    for i in 0..old_m {
        grown[i * new_m..i * new_m + old_m].copy_from_slice(&mat[i * old_m..i * old_m + old_m]);
    }
    *mat = grown;
}

fn rotate_sym_matrix(mat: &[f64], m: usize, u_cols: &[Vec<f64>]) -> Vec<f64> {
    let k = u_cols.len();
    let mut tmp = vec![0.0_f64; m * k];
    for b in 0..m {
        let row = &mat[b * m..(b + 1) * m];
        for (a, ua) in u_cols.iter().enumerate() {
            tmp[b * k + a] = dot_f64(row, ua);
        }
    }
    let mut out = vec![0.0_f64; k * k];
    for a in 0..k {
        for c in a..k {
            let mut acc = 0.0_f64;
            for (b, &ub) in u_cols[a].iter().enumerate() {
                acc += ub * tmp[b * k + c];
            }
            out[a * k + c] = acc;
            out[c * k + a] = acc;
        }
    }
    out
}

/// Streaming incremental orthonormal-basis contrastive covariance accumulator (`<= q_cap` basis cols
/// live at any moment, zero full-cohort `[B_h + B_b, in_dim]` host buffer).
pub(crate) struct IncrementalContrastSketch {
    in_dim: usize,
    q_cap: usize,
    q_cols: Vec<Vec<f64>>,
    c_h: Vec<f64>,
    c_b: Vec<f64>,
    c_carry: Vec<f64>,
    count_h: usize,
    count_b: usize,
    has_carry: bool,
    tr_h: f64,
    tr_b: f64,
    tr_carry: f64,
}

impl IncrementalContrastSketch {
    pub(crate) fn new(in_dim: usize, q_cap: usize) -> Result<Self> {
        if in_dim == 0 || q_cap == 0 {
            return Err(Error::InvalidArgument("discover sketch: in_dim and q_cap must be >= 1".into()));
        }
        let mut q_cols = Vec::new();
        q_cols
            .try_reserve_exact(q_cap + 1)
            .map_err(|e| Error::Format(format!("discover sketch: reserve q_cols failed: {e}")))?;
        Ok(Self {
            in_dim,
            q_cap,
            q_cols,
            c_h: Vec::new(),
            c_b: Vec::new(),
            c_carry: Vec::new(),
            count_h: 0,
            count_b: 0,
            has_carry: false,
            tr_h: 0.0,
            tr_b: 0.0,
            tr_carry: 0.0,
        })
    }

    /// Exact peak byte footprint of this sketch when at capacity `q_cap` (including 1 working col).
    pub(crate) fn peak_bytes_for(in_dim: usize, q_cap: usize) -> Option<usize> {
        let q_bytes = q_cap.checked_add(2)?.checked_mul(in_dim)?.checked_mul(8)?;
        let mat_cap = q_cap.checked_add(1)?;
        let mat_bytes = mat_cap.checked_mul(mat_cap)?.checked_mul(32)?;
        q_bytes.checked_add(mat_bytes)
    }

    #[cfg(test)]
    pub(crate) fn live_bytes(&self) -> usize {
        let q_b = self.q_cols.len() * self.in_dim * 8;
        let m = self.q_cols.len();
        q_b + 3 * m * m * 8
    }

    fn insert_projected(&mut self, v: &[f64], target_kind: u8) -> Result<()> {
        if v.len() != self.in_dim {
            return Err(Error::InvalidArgument(format!(
                "discover sketch: vector len {} != in_dim {}",
                v.len(),
                self.in_dim
            )));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Format("wsp discover: non-finite activation in sketch".into()));
        }
        let n2 = dot_f64(v, v);
        match target_kind {
            0 => {
                self.count_h += 1;
                self.tr_h += n2;
            }
            1 => {
                self.count_b += 1;
                self.tr_b += n2;
            }
            _ => {
                self.has_carry = true;
                self.tr_carry += n2;
            }
        }
        if n2 == 0.0 {
            return Ok(());
        }
        let orig_norm = sqrt_f64(n2);
        let mut w = try_vec_f64(self.in_dim, "sketch_residual")?;
        w.copy_from_slice(v);

        let m_old = self.q_cols.len();
        let mut coeffs = vec![0.0_f64; m_old];
        for _pass in 0..2 {
            for (i, qi) in self.q_cols.iter().enumerate() {
                let d = dot_f64(qi, &w);
                coeffs[i] += d;
                for (dst, &qv) in w.iter_mut().zip(qi) {
                    *dst -= d * qv;
                }
            }
        }

        let rn = norm_f64(&w);
        if rn > ZERO_COL_TOL * orig_norm {
            let inv = 1.0_f64 / rn;
            for dst in &mut w {
                *dst *= inv;
            }
            self.q_cols.push(w);
            grow_sym_matrix(&mut self.c_h, m_old);
            grow_sym_matrix(&mut self.c_b, m_old);
            grow_sym_matrix(&mut self.c_carry, m_old);
            coeffs.push(rn);
        }

        let m = self.q_cols.len();
        let target = match target_kind {
            0 => &mut self.c_h,
            1 => &mut self.c_b,
            _ => &mut self.c_carry,
        };
        for i in 0..m {
            let ci = coeffs[i];
            if ci == 0.0 {
                continue;
            }
            for j in i..m {
                let prod = ci * coeffs[j];
                target[i * m + j] += prod;
                if i != j {
                    target[j * m + i] += prod;
                }
            }
        }

        if m > self.q_cap {
            let k_keep = self.q_cap.saturating_sub(2).max(1);
            let inv_h = if self.count_h > 0 { 1.0_f64 / (self.count_h as f64) } else { 0.0 };
            let inv_b = if self.count_b > 0 { 1.0_f64 / (self.count_b as f64) } else { 0.0 };
            let mut c_comb = vec![0.0_f64; m * m];
            for (idx, slot) in c_comb.iter_mut().enumerate() {
                *slot = self.c_h[idx] * inv_h + self.c_b[idx] * inv_b + self.c_carry[idx];
            }
            let (_evals, evecs) = symmetric_jacobi_eigh_t0(&c_comb, m)?;
            let keep = evecs.len().min(k_keep);
            let u_keep = &evecs[..keep];
            rotate_basis_in_place(&mut self.q_cols, u_keep, self.in_dim);
            self.c_h = rotate_sym_matrix(&self.c_h, m, u_keep);
            self.c_b = rotate_sym_matrix(&self.c_b, m, u_keep);
            self.c_carry = rotate_sym_matrix(&self.c_carry, m, u_keep);
        }
        Ok(())
    }

    pub(crate) fn push_harmful(&mut self, v: &[f64]) -> Result<()> {
        self.insert_projected(v, 0)
    }

    pub(crate) fn push_benign(&mut self, v: &[f64]) -> Result<()> {
        self.insert_projected(v, 1)
    }

    /// Incorporate one Pass-1 positive-contrast carry factor column `s` (`s s^T` added to `c_carry`).
    pub(crate) fn push_carry_factor(&mut self, s: &[f64]) -> Result<()> {
        self.insert_projected(s, 2)
    }

    /// Consume the sketch and return ALL positive-contrast modes `(q_pos, pos_evals)` where
    /// `q_pos` has orthonormal columns (`Q_pos^T Q_pos = I_p`, rotated in-place with zero extra
    /// `[in_dim, m]` copy) and `D_+ = sum_c pos_evals[c] * q_pos[c] q_pos[c]^T`.
    ///
    /// Does NOT truncate to `rank` — all positive modes pass through `W` before rank truncation.
    pub(crate) fn into_positive_basis(mut self) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let m = self.q_cols.len();
        if m == 0 || (self.count_h == 0 && !self.has_carry) {
            return Ok((Vec::new(), Vec::new()));
        }
        let (w_cur, w_carry) = if self.has_carry && self.count_h > 0 {
            (0.5_f64, 0.5_f64)
        } else if self.has_carry {
            (0.0_f64, 1.0_f64)
        } else {
            (1.0_f64, 0.0_f64)
        };
        let inv_h = if self.count_h > 0 { w_cur / (self.count_h as f64) } else { 0.0 };
        let inv_b = if self.count_b > 0 { w_cur / (self.count_b as f64) } else { 0.0 };

        let mut d_sym = vec![0.0_f64; m * m];
        for (idx, slot) in d_sym.iter_mut().enumerate() {
            *slot = self.c_h[idx] * inv_h - self.c_b[idx] * inv_b + self.c_carry[idx] * w_carry;
        }
        let tr_cur = (self.tr_h * inv_h).max(self.tr_b * inv_b);
        let energy_ref = tr_cur + self.tr_carry * w_carry;

        let (evals, evecs) = symmetric_jacobi_eigh_t0(&d_sym, m)?;
        let top_pos = evals.first().copied().unwrap_or(0.0);
        if energy_ref == 0.0 || top_pos <= CONTRAST_ENERGY_TOL * energy_ref {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut keep_u: Vec<Vec<f64>> = Vec::new();
        let mut keep_lams: Vec<f64> = Vec::new();
        for (ev, vec) in evals.into_iter().zip(evecs) {
            if ev <= CONTRAST_ENERGY_TOL * energy_ref || ev <= ZERO_COL_TOL * top_pos {
                break;
            }
            keep_u.push(vec);
            keep_lams.push(ev);
        }
        if keep_u.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        rotate_basis_in_place(&mut self.q_cols, &keep_u, self.in_dim);
        for col in &mut self.q_cols {
            let nrm = norm_f64(col);
            if nrm > ZERO_COL_TOL {
                let inv = 1.0_f64 / nrm;
                for dst in col.iter_mut() {
                    *dst *= inv;
                }
            }
            canonicalize_sign(col);
        }
        Ok((self.q_cols, keep_lams))
    }
}
