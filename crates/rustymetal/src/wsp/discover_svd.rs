//! Pure T0 host `f64` symmetric cyclic Jacobi eigensolver, TSQR positive-contrast projection,
//! in-place Modified Gram-Schmidt re-orthonormalization, banded `<= 1 MiB` Exact linear
//! projection, and carry/budget accounting primitives for streaming contrastive low-rank
//! discovery (`wsp discover`, `approved-spec.md` Slice 3).
//!
//! All host arithmetic uses plain IEEE-754 `+ - * /` and owned `reference::ops::sqrt_f64` (zero
//! platform libm, zero FMA) so results are `0-ULP` deterministic across CPU/GPU and hosts.

#[path = "discover_sketch.rs"]
mod sketch;
#[path = "discover_strips.rs"]
mod strips;

pub(crate) use sketch::solve_gram_contrastive_t0;
pub(crate) use strips::{StripBatch, max_sample_spans_for};
#[cfg(test)]
pub(crate) use strips::build_sample_spans;

use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use reference::ops::sqrt_f64;

const JACOBI_MAX_SWEEPS: usize = 64;
const JACOBI_TOL: f64 = 1e-14;
pub(super) const ZERO_COL_TOL: f64 = 1e-15;
pub(super) const CONTRAST_ENERGY_TOL: f64 = 1e-12;

/// Maximum contrastive prompts / sample vectors per cohort (`<= 64`).
pub(crate) const MAX_CONTRASTIVE_SAMPLES: usize = 64;
/// Feature strip width `C` (`<= 256` features per strip; per-token readback scratch `<= 1.5 KiB`).
pub(super) const STRIP_WIDTH: usize = 256;
/// Micro-batch column count when materializing `F_pos = X A_pos` for `W * F_pos` (`<= 512 KiB`).
pub(super) const F_POS_MICRO_BATCH: usize = 4;
/// Output-row band cap for `BF16/F16 -> F32` weight casts during Exact projections (`256 KiB`).
pub(super) const MAX_WEIGHT_BAND_BYTES: usize = 256 * 1024;
/// Exact host reservation for `symmetric_jacobi_eigh_t0` of size `m x m`
/// (`a` + `v` = `2 * m^2 * 8`, plus `v`/`evecs` Vec headers + sort `pairs` + `evals` = `m * 72`).
#[inline]
pub(super) fn eigh_work_bytes(m: usize) -> Option<usize> {
    m.checked_mul(m)?.checked_mul(16)?.checked_add(m.checked_mul(72)?)
}

/// Full simultaneous CPU evaluator staging bytes for one output-row band of `W * rhs`:
/// `cast_stage = 3 * w_band_bytes` (input `bits_of` + `Vec<u32>` + `w_band_f32` when `dtype != F32`),
/// `matmul_stage = 2 * w_band_bytes + rhs_bytes + 2 * y_band_bytes` (`w_band_f32` + CPU `a_bits`/`b_bits`
/// + output `Array` + reused `read_f32_with_scratch` host buffer).
#[inline]
pub(super) fn weight_band_stage_bytes(
    rows: usize,
    in_dim: usize,
    cols: usize,
    needs_cast: bool,
) -> Option<usize> {
    let w_band_bytes = rows.checked_mul(in_dim)?.checked_mul(4)?;
    let rhs_bytes = in_dim.checked_mul(cols)?.checked_mul(4)?;
    let y_band_bytes = rows.checked_mul(cols)?.checked_mul(4)?;
    let cast_stage = if needs_cast { w_band_bytes.checked_mul(3)? } else { 0 };
    let matmul_stage = w_band_bytes
        .checked_mul(2)?
        .checked_add(rhs_bytes)?
        .checked_add(y_band_bytes.checked_mul(2)?)?;
    Some(cast_stage.max(matmul_stage))
}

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

    /// Compact `F64` carry columns to `F32` one column at a time using fallible `try_vec_f32`,
    /// dropping each `Vec<f64>` as soon as its `Vec<f32>` column finishes so conversion scratch is
    /// bounded to one `F32` column (`in_dim * 4`).
    pub(crate) fn compact_to_f32_col_by_col(&mut self) -> Result<usize> {
        if let CarrySketch::F64(cols) = self {
            let old_bytes = cols.iter().map(|c| c.len() * 8).sum::<usize>();
            let taken = std::mem::take(cols);
            let mut f32_cols = Vec::with_capacity(taken.len());
            for col in taken {
                let mut c32 = try_vec_f32(col.len(), "carry_compact_f32")?;
                for (dst, v) in c32.iter_mut().zip(col) {
                    *dst = v as f32;
                }
                f32_cols.push(c32);
            }
            let new_bytes = f32_cols.iter().map(|c| c.len() * 4).sum::<usize>();
            *self = CarrySketch::F32(f32_cols);
            Ok(old_bytes.saturating_sub(new_bytes))
        } else {
            Ok(0)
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
/// host allocation in the TSQR / banded-projection solver.
pub(crate) trait HostBudgetTracker {
    fn reserve_transient(&mut self, bytes: usize) -> Result<()>;
    fn release_transient(&mut self, bytes: usize);
}

/// Result of [`solve_gram_contrastive_t0`].
pub(crate) enum GramSolveOutcome {
    Final { v_cols: Vec<Vec<f64>>, svals: Vec<f64> },
    Carry { carry_cols: Vec<Vec<f64>> },
}

/// Exact worst-case simultaneous transient host bytes across all 4 phases of
/// [`solve_gram_contrastive_t0`] + [`build_pq_factors_exact`], including TSQR stack buffer,
/// `<= 1 MiB` banded `W` cast, CPU `Array` copies (`f_arr`/`q_arr`), Jacobi headers, and
/// column-by-column carry compaction scratch.
pub(crate) fn gram_transient_peak_bytes(
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    bh: usize,
    bb: usize,
    seq_len: usize,
) -> Option<usize> {
    let max_nh = max_sample_spans_for(bh, rank, seq_len);
    let max_nb = max_sample_spans_for(bb, rank, seq_len);
    let n_max = max_nh.checked_add(max_nb)?.checked_add(rank)?;
    let m_max = in_dim.min(n_max);
    let p_max = max_nh.checked_add(rank)?.min(m_max);
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    // Per-token contiguous `[1, 1, w]` readback via `read_f32_with_scratch`: `w * 4 + w * 2 = w * 6`.
    let readback_b = strip_w.checked_mul(6)?;
    let mu_dummy_b = strip_w.checked_mul(8)?;
    let mu_b = in_dim.checked_mul(8)?;
    let r_bytes = m_max.checked_mul(n_max)?.checked_mul(8)?;
    let strip_x = n_max.checked_mul(strip_w)?.checked_mul(8)?;
    let a_pos = p_max.checked_mul(n_max)?.checked_mul(8)?;
    let lam_pos = p_max.checked_mul(8)?;
    let e_pos = p_max.checked_mul(m_max)?.checked_mul(8)?.checked_add(lam_pos)?;
    let mb = p_max.clamp(1, F_POS_MICRO_BATCH);
    let band_rows = (MAX_WEIGHT_BAND_BYTES / (in_dim.max(1).checked_mul(4)?)).clamp(1, out_dim.max(1));
    let p3_band_stage = weight_band_stage_bytes(band_rows, in_dim, mb, true)?;
    let p4_band_stage = weight_band_stage_bytes(band_rows, in_dim, rank, true)?;

    // Phase 1: TSQR stack + v_buf + strip_x + per-token readback, or stack + r_mat extraction.
    let tsqr_rows = m_max.checked_add(strip_w)?;
    let tsqr_stack = tsqr_rows.checked_mul(n_max)?.checked_mul(8)?;
    let v_buf = tsqr_rows.checked_mul(8)?;
    let p1_strip = mu_b
        .checked_add(tsqr_stack)?
        .checked_add(v_buf)?
        .checked_add(strip_x)?
        .checked_add(readback_b)?;
    let p1_extract = mu_b.checked_add(tsqr_stack)?.checked_add(r_bytes)?;
    let p1 = p1_strip.max(p1_extract);

    // Phase 2: mu_b + r_mat + s_weights + max(c_diff + eigh(m), eigh(m) + a_pos + e_pos + lam_pos).
    let s_weights_b = n_max.checked_mul(8)?;
    let c_diff = m_max.checked_mul(m_max)?.checked_mul(8)?;
    let eigh_m = eigh_work_bytes(m_max)?;
    let p2 = mu_b
        .checked_add(r_bytes)?
        .checked_add(s_weights_b)?
        .checked_add(eigh_m)?
        .checked_add(c_diff.max(a_pos.checked_add(e_pos)?))?;

    // Phase 3: banded W * F_pos (full CPU evaluator staging) -> c_full -> g_pos_w -> eigh(p) -> b_r.
    let c_full = p_max.checked_mul(out_dim)?.checked_mul(4)?;
    let f_mb = in_dim.checked_mul(mb)?.checked_mul(4)?;
    let g_pw = p_max.checked_mul(p_max)?.checked_mul(8)?;
    let base_p3 = mu_b.checked_add(r_bytes)?.checked_add(e_pos)?.checked_add(a_pos)?;
    let p3_fill = base_p3
        .checked_add(c_full)?
        .checked_add(f_mb)?
        .checked_add(strip_x)?
        .checked_add(mu_dummy_b)?
        .checked_add(readback_b)?;
    let p3_copy = base_p3.checked_add(c_full)?.checked_add(f_mb.checked_mul(2)?)?;
    let p3_band = base_p3.checked_add(c_full)?.checked_add(f_mb)?.checked_add(p3_band_stage)?;
    let p3_gram = base_p3.checked_add(c_full)?.checked_add(g_pw)?;
    let b_r = rank.checked_mul(n_max)?.checked_mul(8)?;
    let p3_eigh = base_p3
        .checked_add(g_pw)?
        .checked_add(eigh_work_bytes(p_max)?)?
        .checked_add(b_r)?;
    let p3 = p3_fill.max(p3_copy).max(p3_band).max(p3_gram).max(p3_eigh);

    // Phase 4a: reconstruct V_r = X B_r; Phase 4b: banded build_pq_factors_exact.
    let v_cols = rank.checked_mul(in_dim)?.checked_mul(8)?;
    let p4a = base_p3
        .checked_add(b_r)?
        .checked_add(v_cols)?
        .checked_add(strip_x)?
        .checked_add(mu_dummy_b)?
        .checked_add(readback_b)?;
    let q_f32 = rank.checked_mul(in_dim)?.checked_mul(4)?;
    let p_f32 = rank.checked_mul(out_dim)?.checked_mul(4)?;
    let p4b = v_cols
        .checked_add(q_f32.checked_mul(2)?)?
        .checked_add(p_f32)?
        .checked_add(p4_band_stage)?;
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
/// Moves eigenvectors via `std::mem::take` (zero third `m x m` clone) and returns `(evals, evecs)`
/// sorted descending by eigenvalue (tie-breaking on smallest index).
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
        evecs.push(std::mem::take(&mut v[idx]));
    }
    Ok((evals, evecs))
}

pub(super) struct TsqrPositiveModes {
    pub a_pos: Vec<Vec<f64>>,
    pub e_pos: Vec<Vec<f64>>,
    pub lam_pos: Vec<f64>,
}

/// Exact TSQR positive-contrast coordinates: forms `C_diff = R S R^T` (`m x m`, ZERO unsigned Gram
/// cutoff), eigendecomposes `C_diff = E diag(lambda) E^T`, and returns `(a_pos, e_pos, lam_pos)`
/// where `a_k = (1 / sqrt(lambda_k)) * S * R^T * e_k` (`X a_k = sqrt(lambda_k) Q e_k`).
/// Reserves `a_pos` (`p * n * 8`) and optional `e_pos` (`p * m * 8`) + `lam_pos` (`p * 8`)
/// BEFORE allocation; caller owns releasing those reservations when dropped.
pub(super) fn tsqr_positive_contrast_coords_t0(
    r_mat: &[f64],
    m: usize,
    n: usize,
    s_weights: &[f64],
    energy_ref: f64,
    keep_e_pos: bool,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<TsqrPositiveModes> {
    if m == 0 || n == 0 || energy_ref == 0.0 {
        return Ok(TsqrPositiveModes { a_pos: Vec::new(), e_pos: Vec::new(), lam_pos: Vec::new() });
    }
    let c_diff_bytes = m.checked_mul(m).and_then(|v| v.checked_mul(8)).ok_or_else(|| {
        Error::Format("wsp discover: C_diff size overflow".into())
    })?;
    let eigh_bytes =
        eigh_work_bytes(m).ok_or_else(|| Error::Format("wsp discover: eigh work overflow".into()))?;
    tracker.reserve_transient(c_diff_bytes)?;
    let mut c_diff = match try_vec_f64(m * m, "c_diff") {
        Ok(v) => v,
        Err(e) => {
            tracker.release_transient(c_diff_bytes);
            return Err(e);
        }
    };
    for a in 0..m {
        for b in a..m {
            let mut acc = 0.0_f64;
            for (i, &si) in s_weights.iter().enumerate() {
                if si != 0.0 {
                    acc += r_mat[i * m + a] * si * r_mat[i * m + b];
                }
            }
            c_diff[a * m + b] = acc;
            c_diff[b * m + a] = acc;
        }
    }
    if let Err(e) = tracker.reserve_transient(eigh_bytes) {
        drop(c_diff);
        tracker.release_transient(c_diff_bytes);
        return Err(e);
    }
    let eigh_res = symmetric_jacobi_eigh_t0(&c_diff, m);
    drop(c_diff);
    tracker.release_transient(c_diff_bytes);
    let (c_evals, mut e_vecs) = match eigh_res {
        Ok(pair) => pair,
        Err(e) => {
            tracker.release_transient(eigh_bytes);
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
    if p == 0 {
        drop(e_vecs);
        drop(c_evals);
        tracker.release_transient(eigh_bytes);
        return Ok(TsqrPositiveModes { a_pos: Vec::new(), e_pos: Vec::new(), lam_pos: Vec::new() });
    }

    let sizes = p
        .checked_mul(n)
        .and_then(|v| v.checked_mul(8))
        .and_then(|ap| {
            let ep = if keep_e_pos {
                p.checked_mul(m.checked_add(1)?)?.checked_mul(8)?
            } else {
                0
            };
            Some((ap, ep, ap.checked_add(ep)?))
        });
    let Some((a_pos_bytes, e_pos_bytes, total_pos_bytes)) = sizes else {
        drop(e_vecs);
        drop(c_evals);
        tracker.release_transient(eigh_bytes);
        return Err(Error::Format("wsp discover: a_pos/e_pos size overflow".into()));
    };
    if let Err(e) = tracker.reserve_transient(total_pos_bytes) {
        drop(e_vecs);
        drop(c_evals);
        tracker.release_transient(eigh_bytes);
        return Err(e);
    }
    let build_res = (|| -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let mut a_pos = Vec::with_capacity(p);
        for k in 0..p {
            let inv_sl = 1.0_f64 / sqrt_f64(c_evals[k]);
            let ek = &e_vecs[k];
            let mut ak = try_vec_f64(n, "a_pos_col")?;
            for (i, &si) in s_weights.iter().enumerate() {
                if si != 0.0 {
                    ak[i] = (si * inv_sl) * dot_f64(&r_mat[i * m..(i + 1) * m], ek);
                }
            }
            a_pos.push(ak);
        }
        let lam_pos = if keep_e_pos {
            let mut lp = try_vec_f64(p, "lam_pos")?;
            lp.copy_from_slice(&c_evals[..p]);
            lp
        } else {
            Vec::new()
        };
        Ok((a_pos, lam_pos))
    })();
    let (a_pos, lam_pos) = match build_res {
        Ok(pair) => pair,
        Err(e) => {
            drop(e_vecs);
            drop(c_evals);
            tracker.release_transient(eigh_bytes + a_pos_bytes + e_pos_bytes);
            return Err(e);
        }
    };
    let e_pos = if keep_e_pos {
        (0..p).map(|k| std::mem::take(&mut e_vecs[k])).collect()
    } else {
        Vec::new()
    };
    drop(e_vecs);
    drop(c_evals);
    tracker.release_transient(eigh_bytes);
    Ok(TsqrPositiveModes { a_pos, e_pos, lam_pos })
}

/// Output-row banded Exact linear projection `W * rhs` (`rhs: [in_dim, cols]` `F32`) capping any
/// `BF16/F16 -> F32` weight cast at `<= 1 MiB` (`MAX_WEIGHT_BAND_BYTES`) while keeping full
/// `K = in_dim` reduction (`0-ULP` bit-identical to unbanded `Exact` matmul on CPU & GPU).
#[allow(clippy::too_many_arguments)]
pub(super) fn project_weight_banded_exact(
    linear: &Linear,
    rhs_arr: &Array,
    out_dim: usize,
    in_dim: usize,
    cols: usize,
    tracker: &mut dyn HostBudgetTracker,
    mut on_band: impl FnMut(usize, usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let Linear::Dense { w: w_arr, .. } = linear else {
        return Err(Error::Unsupported(
            "wsp discover: quantized target projection is unsupported (expected float dense weight)".into(),
        ));
    };
    if w_arr.shape() != [out_dim, in_dim] {
        return Err(Error::Format(format!(
            "wsp discover: weight shape {:?} != expected [{out_dim}, {in_dim}]",
            w_arr.shape()
        )));
    }
    let needs_cast = w_arr.dtype() != Dtype::F32;
    let row_bytes = in_dim
        .max(1)
        .checked_mul(4)
        .ok_or_else(|| Error::Format("wsp discover: weight row byte overflow".into()))?;
    let band_rows = (MAX_WEIGHT_BAND_BYTES / row_bytes).clamp(1, out_dim.max(1));
    let mut y_buf = Vec::new();
    let mut y_u16 = Vec::new();
    let mut r0 = 0usize;
    while r0 < out_dim {
        let r1 = (r0 + band_rows).min(out_dim);
        let rows = r1 - r0;
        let stage_bytes = weight_band_stage_bytes(rows, in_dim, cols, needs_cast)
            .ok_or_else(|| Error::Format("wsp discover: weight band staging size overflow".into()))?;
        tracker.reserve_transient(stage_bytes)?;
        let res = (|| -> Result<()> {
            let w_band = if r0 == 0 && r1 == out_dim { w_arr.clone() } else { w_arr.try_slice(0, r0, r1)? };
            let w_band_f32 = if needs_cast { w_band.try_astype(Dtype::F32)? } else { w_band };
            let y_band = MatmulImpl::Exact.matmul(&w_band_f32, rhs_arr)?;
            crate::eval(&[&y_band])?;
            y_band.read_f32_with_scratch(&mut y_buf, &mut y_u16)?;
            drop(y_band);
            drop(w_band_f32);
            if y_buf.len() != rows * cols || y_buf.iter().any(|v| !v.is_finite()) {
                return Err(Error::Format("wsp discover: non-finite or misshaped Exact projection output".into()));
            }
            on_band(r0, r1, &y_buf)
        })();
        y_buf.clear();
        y_buf.shrink_to_fit();
        tracker.release_transient(stage_bytes);
        res?;
        r0 = r1;
    }
    Ok(())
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
/// banded `<= 1 MiB` `MatmulImpl::Exact` (`0-ULP` GPU == CPU), tracking `q_f32`, `q_arr`, `p_f32`,
/// and banded weight casts against `tracker`.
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
    let q_len = in_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover Q overflow".into()))?;
    let p_len = out_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover P overflow".into()))?;
    let q_bytes = q_len.checked_mul(4).ok_or_else(|| Error::Format("discover Q bytes overflow".into()))?;
    let p_bytes = p_len.checked_mul(4).ok_or_else(|| Error::Format("discover P bytes overflow".into()))?;
    tracker.reserve_transient(q_bytes)?;
    let mut q_f32 = match try_vec_f32(q_len, "q_f32") {
        Ok(v) => v,
        Err(e) => {
            tracker.release_transient(q_bytes);
            return Err(e);
        }
    };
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
    // Account for both `q_arr` CPU array copy and `p_f32` alongside `q_f32`.
    if let Err(e) = tracker.reserve_transient(q_bytes + p_bytes) {
        tracker.release_transient(q_bytes);
        return Err(e);
    }
    let res = (|| -> Result<Vec<f32>> {
        let q_arr = Array::from_slice(&q_f32, &[in_dim, rank], device)?;
        let mut p_f32 = try_vec_f32(p_len, "p_f32")?;
        project_weight_banded_exact(linear, &q_arr, out_dim, in_dim, rank, tracker, |r0, r1, band| {
            for r in r0..r1 {
                let src = &band[(r - r0) * rank..(r - r0 + 1) * rank];
                let dst = &mut p_f32[r * rank..(r + 1) * rank];
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = if v == 0.0 { 0.0 } else { -v };
                }
            }
            Ok(())
        })?;
        drop(q_arr);
        Ok(p_f32)
    })();
    tracker.release_transient(q_bytes + p_bytes + q_bytes);
    res.map(|p_f32| (p_f32, q_f32))
}

#[cfg(test)]
#[path = "discover_svd_tests.rs"]
mod tests;
