//! Pure T0 host `f64` symmetric cyclic Jacobi eigensolver, in-place Modified Gram-Schmidt
//! re-orthonormalization, carry/budget accounting primitives, and exact feature-strip Gram-space
//! weight-aware SVD for streaming contrastive low-rank discovery (`wsp discover`,
//! `approved-spec.md` Slice 3).
//!
//! All host arithmetic uses plain IEEE-754 `+ - * /` and owned `reference::ops::sqrt_f64` (zero
//! platform libm, zero FMA) so results are `0-ULP` deterministic across CPU/GPU and hosts.

#[path = "discover_sketch.rs"]
mod sketch;

pub(crate) use sketch::{StripBatch, solve_gram_contrastive_t0};

use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use reference::ops::sqrt_f64;

const JACOBI_MAX_SWEEPS: usize = 64;
const JACOBI_TOL: f64 = 1e-14;
pub(super) const ZERO_COL_TOL: f64 = 1e-15;
pub(super) const CONTRAST_ENERGY_TOL: f64 = 1e-12;
pub(super) const GRAM_EIG_TOL: f64 = 1e-12;

/// Maximum contrastive sample vectors per cohort (`<= 64`).
pub(super) const MAX_CONTRASTIVE_SAMPLES: usize = 64;
/// Feature strip width `C` (`<= 256` features per strip).
pub(super) const STRIP_WIDTH: usize = 256;
/// Hard cap on any single host `Array::to_vec()` readback (`65,536 f32s = 256 KiB`).
pub(super) const MAX_READBACK_ELEMS: usize = 65_536;
/// Micro-batch column count when materializing `F_pos = X A_pos` for `W * F_pos` (`<= 512 KiB`).
pub(super) const F_POS_MICRO_BATCH: usize = 4;

/// Per-target Pass-1 -> Pass-2 carry columns stored in `F64` or compacted column-by-column to `F32`.
pub(crate) enum CarrySketch {
    F64(Vec<Vec<f64>>),
    F32(Vec<Vec<f32>>),
}

impl CarrySketch {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            CarrySketch::F64(cols) => cols.iter().map(|c| c.len() * 8).sum(),
            CarrySketch::F32(cols) => cols.iter().map(|c| c.len() * 4).sum(),
        }
    }

    pub(crate) fn num_cols(&self) -> usize {
        match self {
            CarrySketch::F64(cols) => cols.len(),
            CarrySketch::F32(cols) => cols.len(),
        }
    }

    pub(crate) fn col_f32_scratch_bytes(&self) -> usize {
        match self {
            CarrySketch::F64(cols) => cols.first().map_or(0, |c| c.len() * 4),
            CarrySketch::F32(_) => 0,
        }
    }

    /// Compact `F64` carry columns to `F32` one column at a time so conversion scratch is at most
    /// one `F32` column (`in_dim * 4`), dropping each `Vec<f64>` as soon as it converts.
    pub(crate) fn compact_to_f32_col_by_col(&mut self) -> usize {
        if let CarrySketch::F64(cols) = self {
            let old_bytes = cols.iter().map(|c| c.len() * 8).sum::<usize>();
            let taken = std::mem::take(cols);
            let mut f32_cols = Vec::with_capacity(taken.len());
            for col in taken {
                let c32: Vec<f32> = col.into_iter().map(|v| v as f32).collect();
                f32_cols.push(c32);
            }
            let new_bytes = f32_cols.iter().map(|c| c.len() * 4).sum::<usize>();
            *self = CarrySketch::F32(f32_cols);
            old_bytes.saturating_sub(new_bytes)
        } else {
            0
        }
    }

    pub(super) fn copy_strip_into(&self, c0: usize, c1: usize, dst: &mut [f64]) -> Result<()> {
        let w = c1 - c0;
        match self {
            CarrySketch::F64(cols) => {
                for (k, col) in cols.iter().enumerate() {
                    let row = &mut dst[k * w..(k + 1) * w];
                    for (d, &v) in row.iter_mut().zip(&col[c0..c1]) {
                        if !v.is_finite() {
                            return Err(Error::Format("wsp discover: non-finite carry value".into()));
                        }
                        *d = v;
                    }
                }
            }
            CarrySketch::F32(cols) => {
                for (k, col) in cols.iter().enumerate() {
                    let row = &mut dst[k * w..(k + 1) * w];
                    for (d, &v) in row.iter_mut().zip(&col[c0..c1]) {
                        let vf = f64::from(v);
                        if !vf.is_finite() {
                            return Err(Error::Format("wsp discover: non-finite carry value".into()));
                        }
                        *d = vf;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Live host-memory accounting hook enforcing the hard `< 25 MiB` accumulator ceiling BEFORE every
/// host allocation in the feature-strip Gram-space solver.
pub(crate) trait HostBudgetTracker {
    fn reserve_transient(&mut self, bytes: usize) -> Result<()>;
    fn release_transient(&mut self, bytes: usize);
}

/// Result of [`solve_gram_contrastive_t0`].
pub(crate) enum GramSolveOutcome {
    Final { v_cols: Vec<Vec<f64>>, svals: Vec<f64> },
    Carry { carry_cols: Vec<Vec<f64>> },
}

/// Build deterministic `(prompt_row, t0, t1)` sample spans (`<= 64`) for a cohort, skipping rows
/// with `valid == 0` (`(sl as usize).min(s) == 0`). Returns `(spans, total_valid_tokens)`.
pub(crate) fn build_sample_spans(
    seq_lens: &[u32],
    b: usize,
    s: usize,
    min_cols: usize,
) -> (Vec<(usize, usize, usize)>, usize) {
    let mut valid_prompts = 0usize;
    let mut total_toks = 0usize;
    for &sl in seq_lens.iter().take(b) {
        let valid = (sl as usize).min(s);
        if valid > 0 {
            valid_prompts += 1;
            total_toks += valid;
        }
    }
    if valid_prompts == 0 {
        return (Vec::new(), 0);
    }
    let target_cols = min_cols.clamp(1, MAX_CONTRASTIVE_SAMPLES);
    let splits_per_prompt =
        if valid_prompts >= target_cols { 1 } else { target_cols.div_ceil(valid_prompts) };
    let mut spans = Vec::new();
    for (r, &sl) in seq_lens.iter().enumerate().take(b) {
        if spans.len() >= MAX_CONTRASTIVE_SAMPLES {
            break;
        }
        let valid = (sl as usize).min(s);
        if valid == 0 {
            continue;
        }
        let chunks = splits_per_prompt.min(valid);
        for c in 0..chunks {
            if spans.len() >= MAX_CONTRASTIVE_SAMPLES {
                break;
            }
            let t0 = (c * valid) / chunks;
            let t1 = ((c + 1) * valid) / chunks;
            if t1 > t0 {
                spans.push((r, t0, t1));
            }
        }
    }
    (spans, total_toks)
}

/// Exact worst-case simultaneous transient host bytes across all 4 phases of
/// [`solve_gram_contrastive_t0`] + [`build_pq_factors_exact`] for a target of shape
/// `[out_dim, in_dim]`, rank `rank`, batch sizes `(bh, bb)`, and sequence length `seq_len`.
pub(crate) fn gram_transient_peak_bytes(
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    bh: usize,
    bb: usize,
    seq_len: usize,
) -> Option<usize> {
    let max_nh = bh.max(rank).min(MAX_CONTRASTIVE_SAMPLES);
    let max_nb = bb.max(rank).min(MAX_CONTRASTIVE_SAMPLES);
    let n_max = max_nh.checked_add(max_nb)?.checked_add(rank)?;
    let p_max = max_nh.checked_add(rank)?.min(n_max);
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    let max_b = bh.max(bb).max(1);
    let read_elems = max_b
        .checked_mul(seq_len.max(1))
        .and_then(|v| v.checked_mul(strip_w))
        .map_or(MAX_READBACK_ELEMS, |v| v.min(MAX_READBACK_ELEMS));
    let readback_b = read_elems.checked_mul(4)?;
    let mu_b = in_dim.checked_mul(8)?;
    let n2_8 = n_max.checked_mul(n_max)?.checked_mul(8)?;
    let strip_x = n_max.checked_mul(strip_w)?.checked_mul(8)?;
    let a_pos = n_max.checked_mul(p_max)?.checked_mul(8)?;
    let mb = p_max.clamp(1, F_POS_MICRO_BATCH);

    let p1 = mu_b.checked_add(n2_8)?.checked_add(strip_x)?.checked_add(readback_b)?;
    let p2 = mu_b.checked_add(n2_8.checked_mul(5)?)?;
    let c_full = p_max.checked_mul(out_dim)?.checked_mul(4)?;
    let f_mb = in_dim.checked_mul(mb)?.checked_mul(4)?;
    let y_mb = out_dim.checked_mul(mb)?.checked_mul(4)?;
    let p3_inner = strip_x.checked_add(readback_b)?.max(y_mb);
    let p3 = mu_b
        .checked_add(n2_8)?
        .checked_add(a_pos)?
        .checked_add(c_full)?
        .checked_add(f_mb)?
        .checked_add(p3_inner)?;
    let b_r = n_max.checked_mul(rank)?.checked_mul(8)?;
    let v_cols = rank.checked_mul(in_dim)?.checked_mul(8)?;
    let p4a = mu_b
        .checked_add(n2_8)?
        .checked_add(a_pos)?
        .checked_add(b_r)?
        .checked_add(v_cols)?
        .checked_add(strip_x)?
        .checked_add(readback_b)?;
    let q_f32 = rank.checked_mul(in_dim)?.checked_mul(4)?;
    let p_f32 = rank.checked_mul(out_dim)?.checked_mul(4)?;
    let p4b = v_cols.checked_add(q_f32)?.checked_add(p_f32)?;
    let comp_scratch = in_dim.checked_mul(4)?;

    Some(p1.max(p2).max(p3).max(p4a).max(p4b).max(comp_scratch))
}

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

pub(super) fn try_vec_f32(len: usize, what: &str) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve {len} f32s for {what}: {e}")))?;
    v.resize(len, 0.0_f32);
    Ok(v)
}

/// Canonicalize sign so the largest-magnitude component is strictly positive (tie-break: smallest
/// index). Returns `true` iff the vector was negated.
pub(super) fn canonicalize_sign(vec: &mut [f64]) -> bool {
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
        true
    } else {
        false
    }
}

/// Symmetric cyclic Jacobi eigendecomposition of an `m x m` row-major symmetric matrix.
/// Returns `(evals, evecs)` sorted descending by eigenvalue (tie-breaking on smallest index).
pub(crate) fn symmetric_jacobi_eigh_t0(sym: &[f64], m: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let m2 = m.checked_mul(m).ok_or_else(|| Error::Format("discover eigh: m*m overflow".into()))?;
    if sym.len() != m2 {
        return Err(Error::Internal(format!("discover eigh: matrix len {} != {m}x{m}", sym.len())));
    }
    let mut a = try_vec_f64(m2, "eigh_a")?;
    a.copy_from_slice(sym);
    let mut v: Vec<Vec<f64>> = Vec::with_capacity(m);
    for j in 0..m {
        let mut e = try_vec_f64(m, "eigh_v")?;
        e[j] = 1.0_f64;
        v.push(e);
    }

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

/// Exact positive-contrast coordinates `A_pos` (`p` columns of length `N`) in Gram space.
pub(super) fn positive_contrast_coords_t0(
    g_in: &[f64],
    n: usize,
    s_weights: &[f64],
    energy_ref: f64,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<Vec<Vec<f64>>> {
    if n == 0 || energy_ref == 0.0 {
        return Ok(Vec::new());
    }
    let g_eigh_bytes = 2 * n * n * 8;
    tracker.reserve_transient(g_eigh_bytes)?;
    let (d_evals, u_g) = match symmetric_jacobi_eigh_t0(g_in, n) {
        Ok(res) => res,
        Err(e) => {
            tracker.release_transient(g_eigh_bytes);
            return Err(e);
        }
    };
    let d_max = d_evals.first().copied().unwrap_or(0.0);
    if d_max <= 0.0 {
        tracker.release_transient(g_eigh_bytes);
        return Ok(Vec::new());
    }
    let m = d_evals.iter().take_while(|&&d| d > GRAM_EIG_TOL * d_max).count();
    if m == 0 {
        tracker.release_transient(g_eigh_bytes);
        return Ok(Vec::new());
    }

    // Form R_inv[:, k] = u_g[k] / sqrt(d_k) and M[:, k] = u_g[k] * sqrt(d_k) = G_in R_inv[:, k].
    let work_bytes = (n * m + m * m) * 8;
    tracker.reserve_transient(work_bytes)?;
    let mut r_inv: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut sqrt_d: Vec<f64> = Vec::with_capacity(m);
    for k in 0..m {
        let sd = sqrt_f64(d_evals[k]);
        let inv_sd = 1.0_f64 / sd;
        let mut col = try_vec_f64(n, "r_inv_col")?;
        for (dst, &u) in col.iter_mut().zip(&u_g[k]) {
            *dst = u * inv_sd;
        }
        r_inv.push(col);
        sqrt_d.push(sd);
    }
    let mut c_diff = try_vec_f64(m * m, "c_diff")?;
    for a in 0..m {
        let sa = sqrt_d[a];
        let ua = &u_g[a];
        for b in a..m {
            let sb = sqrt_d[b];
            let ub = &u_g[b];
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += ua[i] * s_weights[i] * ub[i];
            }
            let val = acc * sa * sb;
            c_diff[a * m + b] = val;
            c_diff[b * m + a] = val;
        }
    }
    drop(u_g);
    drop(d_evals);
    tracker.release_transient(g_eigh_bytes);

    let c_eigh_bytes = 2 * m * m * 8;
    tracker.reserve_transient(c_eigh_bytes)?;
    let (c_evals, e_vecs) = match symmetric_jacobi_eigh_t0(&c_diff, m) {
        Ok(res) => res,
        Err(e) => {
            tracker.release_transient(c_eigh_bytes);
            tracker.release_transient(work_bytes);
            return Err(e);
        }
    };
    let top_pos = c_evals.first().copied().unwrap_or(0.0);
    let p = if top_pos <= CONTRAST_ENERGY_TOL * energy_ref {
        0
    } else {
        c_evals
            .iter()
            .take_while(|&&ev| ev > CONTRAST_ENERGY_TOL * energy_ref && ev > ZERO_COL_TOL * top_pos)
            .count()
    };

    let mut a_pos: Vec<Vec<f64>> = Vec::with_capacity(p);
    for k in 0..p {
        let sl = sqrt_f64(c_evals[k]);
        let ek = &e_vecs[k];
        let mut col = try_vec_f64(n, "a_pos_col")?;
        for (j, rj) in r_inv.iter().enumerate() {
            let coef = ek[j] * sl;
            if coef != 0.0 {
                for (dst, &rv) in col.iter_mut().zip(rj) {
                    *dst += coef * rv;
                }
            }
        }
        a_pos.push(col);
    }
    drop(e_vecs);
    drop(c_evals);
    drop(c_diff);
    drop(r_inv);
    tracker.release_transient(c_eigh_bytes);
    tracker.release_transient(work_bytes);
    Ok(a_pos)
}

/// In-place two-pass Modified Gram-Schmidt re-orthonormalization of `v_cols[0..keep]`, updating
/// matching `N`-space coordinate vectors `b_cols[0..keep]` (`v_cols[c] == X b_cols[c]`) and
/// singular values `svals[0..keep]` in lockstep, with canonical sign and zero-padded trailing slots.
pub(super) fn mgs_orthonormalize_with_coords_t0(
    v_cols: &mut [Vec<f64>],
    b_cols: &mut [Vec<f64>],
    svals: &mut [f64],
    keep: usize,
) -> usize {
    let mut valid_count = 0usize;
    for j in 0..keep {
        let orig_norm = norm_f64(&v_cols[j]);
        if orig_norm == 0.0 {
            continue;
        }
        for _pass in 0..2 {
            for i in 0..valid_count {
                let d = dot_f64(&v_cols[i], &v_cols[j]);
                let (left_v, right_v) = v_cols.split_at_mut(j);
                for (dst, &qi) in right_v[0].iter_mut().zip(&left_v[i]) {
                    *dst -= d * qi;
                }
                let (left_b, right_b) = b_cols.split_at_mut(j);
                for (dst, &bi) in right_b[0].iter_mut().zip(&left_b[i]) {
                    *dst -= d * bi;
                }
            }
        }
        let wn = norm_f64(&v_cols[j]);
        if wn > ZERO_COL_TOL * orig_norm {
            let inv = 1.0_f64 / wn;
            for dst in &mut v_cols[j] {
                *dst *= inv;
            }
            for dst in &mut b_cols[j] {
                *dst *= inv;
            }
            if canonicalize_sign(&mut v_cols[j]) {
                for dst in &mut b_cols[j] {
                    *dst = -*dst;
                }
            }
            if valid_count != j {
                v_cols.swap(valid_count, j);
                b_cols.swap(valid_count, j);
                svals.swap(valid_count, j);
            }
            valid_count += 1;
        }
    }
    for (j, col) in v_cols.iter_mut().enumerate().skip(valid_count) {
        col.fill(0.0);
        if let Some(sv) = svals.get_mut(j) {
            *sv = 0.0;
        }
    }
    valid_count
}

/// Compute `Q = V_r` (`[in_dim, rank]` `F32`) and `P = -W V_r` (`[out_dim, rank]` `F32`) under
/// `MatmulImpl::Exact` (`0-ULP` GPU == CPU), verifying every output entry is finite and tracking
/// transient host allocations against `tracker`.
pub(crate) fn build_pq_factors_exact(
    linear: &Linear,
    v_cols: &[Vec<f64>],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    device: Device,
    tracker: &mut dyn HostBudgetTracker,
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
    let q_bytes = q_len.checked_mul(4).ok_or_else(|| Error::Format("discover Q bytes overflow".into()))?;
    let p_bytes = p_len.checked_mul(4).ok_or_else(|| Error::Format("discover P bytes overflow".into()))?;
    tracker.reserve_transient(q_bytes)?;
    let mut q_f32 = try_vec_f32(q_len, "q_f32")?;
    for (c, col) in v_cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            let vf = v as f32;
            if !vf.is_finite() {
                tracker.release_transient(q_bytes);
                return Err(Error::Format("wsp discover: non-finite Q factor".into()));
            }
            q_f32[r * rank + c] = vf;
        }
    }
    let w_f32 = if w.dtype() == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
    let q_arr = Array::from_slice(&q_f32, &[in_dim, rank], device)?;
    let p_arr = MatmulImpl::Exact.matmul(&w_f32, &q_arr)?;
    crate::eval(&[&p_arr])?;
    tracker.reserve_transient(p_bytes)?;
    let mut p_f32 = p_arr.to_vec()?;
    if p_f32.len() != p_len || p_f32.iter().any(|v| !v.is_finite()) {
        tracker.release_transient(p_bytes);
        tracker.release_transient(q_bytes);
        return Err(Error::Format("wsp discover: non-finite or misshaped P factor".into()));
    }
    for v in &mut p_f32 {
        *v = if *v == 0.0 { 0.0 } else { -*v };
    }
    tracker.release_transient(p_bytes);
    tracker.release_transient(q_bytes);
    Ok((p_f32, q_f32))
}

#[cfg(test)]
#[path = "discover_svd_tests.rs"]
mod tests;
