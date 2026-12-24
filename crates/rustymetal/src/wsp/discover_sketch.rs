//! Exact feature-strip Gram-space contrastive solver (`wsp discover`, `approved-spec.md` Slice 3).
//!
//! Streams feature strips `c0..c1` (`<= 256` features, `<= 256 KiB` host readback) to accumulate
//! exact `mu_b` and `G_in = X^T X`, extracts all positive-contrast coordinates `A_pos` with zero
//! truncation or insertion-order bias, multiplies `F_pos = X A_pos` by `W` in `<= 4`-column
//! micro-batches under `MatmulImpl::Exact`, and reconstructs orthonormal `V_r = X B_r`.

use super::{
    CONTRAST_ENERGY_TOL, CarrySketch, F_POS_MICRO_BATCH, GramSolveOutcome, HostBudgetTracker,
    MAX_READBACK_ELEMS, STRIP_WIDTH, dot_f64, mgs_orthonormalize_with_coords_t0,
    positive_contrast_coords_t0, symmetric_jacobi_eigh_t0, try_vec_f32, try_vec_f64,
};
use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use reference::ops::sqrt_f64;

/// Source of implicit `X = [H - mu_b, B - mu_b, Carry]` streamed in feature strips `c0..c1`.
pub(crate) enum StripBatch<'a> {
    Arrays {
        act_h: &'a Array,
        seq_lens_h: &'a [u32],
        h_samples: Vec<(usize, usize, usize)>,
        act_b: &'a Array,
        seq_lens_b: &'a [u32],
        b_samples: Vec<(usize, usize, usize)>,
        total_b_toks: usize,
        carry: Option<&'a CarrySketch>,
        in_dim: usize,
        seq_len: usize,
    },
    #[cfg(test)]
    HostCols {
        harmful: &'a [Vec<f64>],
        benign: &'a [Vec<f64>],
        carry: &'a [Vec<f64>],
        in_dim: usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn accumulate_cohort_strip(
    act: &Array,
    seq_lens: &[u32],
    samples: &[(usize, usize, usize)],
    active_b: usize,
    seq_len: usize,
    c0: usize,
    c1: usize,
    dst_offset: usize,
    mut mu_b_out: Option<(&mut [f64], usize)>,
    mu_b_sub: &[f64],
    strip_x: &mut [f64],
    label: &str,
    tracker: &mut dyn HostBudgetTracker,
) -> Result<()> {
    let w = c1 - c0;
    if active_b == 0 {
        return Ok(());
    }
    let mut sample_cursor = 0usize;
    for_each_strip_chunk(act, seq_lens, active_b, seq_len, c0, c1, tracker, |r, t0, t1, vals| {
        while sample_cursor < samples.len() && samples[sample_cursor].0 < r {
            sample_cursor += 1;
        }
        for t in t0..t1 {
            let row = &vals[(t - t0) * w..(t - t0 + 1) * w];
            if let Some((mu_dst, _)) = mu_b_out.as_mut() {
                for (dst, &v) in mu_dst.iter_mut().zip(row) {
                    let vf = f64::from(v);
                    if !vf.is_finite() {
                        return Err(Error::Format(format!("wsp discover: non-finite {label} activation")));
                    }
                    *dst += vf;
                }
            }
            let mut s_idx = sample_cursor;
            while s_idx < samples.len() && samples[s_idx].0 == r {
                let (_, st0, st1) = samples[s_idx];
                if t >= st0 && t < st1 {
                    let dst_row = &mut strip_x[(dst_offset + s_idx) * w..(dst_offset + s_idx + 1) * w];
                    for (dst, &v) in dst_row.iter_mut().zip(row) {
                        let vf = f64::from(v);
                        if !vf.is_finite() {
                            return Err(Error::Format(format!("wsp discover: non-finite {label} activation")));
                        }
                        *dst += vf;
                    }
                }
                s_idx += 1;
            }
        }
        Ok(())
    })?;
    let sub_ref: &[f64] = if let Some((mu_dst, total_toks)) = mu_b_out {
        if total_toks > 0 {
            let inv = 1.0_f64 / (total_toks as f64);
            for dst in mu_dst.iter_mut() {
                *dst *= inv;
            }
        }
        &*mu_dst
    } else {
        mu_b_sub
    };
    for (j, &(_, st0, st1)) in samples.iter().enumerate() {
        let inv = 1.0_f64 / ((st1 - st0) as f64);
        let dst_row = &mut strip_x[(dst_offset + j) * w..(dst_offset + j + 1) * w];
        for (dst, &mb) in dst_row.iter_mut().zip(sub_ref) {
            *dst = (*dst * inv) - mb;
        }
    }
    Ok(())
}

impl<'a> StripBatch<'a> {
    fn counts(&self) -> (usize, usize, usize) {
        match self {
            StripBatch::Arrays { h_samples, b_samples, carry, .. } => {
                (h_samples.len(), b_samples.len(), carry.map_or(0, CarrySketch::num_cols))
            }
            #[cfg(test)]
            StripBatch::HostCols { harmful, benign, carry, .. } => {
                (harmful.len(), benign.len(), carry.len())
            }
        }
    }

    fn in_dim(&self) -> usize {
        match self {
            StripBatch::Arrays { in_dim, .. } => *in_dim,
            #[cfg(test)]
            StripBatch::HostCols { in_dim, .. } => *in_dim,
        }
    }

    fn fill_strip(
        &self,
        c0: usize,
        c1: usize,
        compute_mu_b: bool,
        mu_b_strip: &mut [f64],
        strip_x: &mut [f64],
        tracker: &mut dyn HostBudgetTracker,
    ) -> Result<()> {
        let w = c1 - c0;
        let (nh, nb, _nc) = self.counts();
        strip_x.fill(0.0_f64);
        match self {
            StripBatch::Arrays {
                act_h,
                seq_lens_h,
                h_samples,
                act_b,
                seq_lens_b,
                b_samples,
                total_b_toks,
                carry,
                seq_len,
                ..
            } => {
                let active_b = if compute_mu_b {
                    mu_b_strip.fill(0.0_f64);
                    act_b.shape()[0]
                } else {
                    b_samples.last().map_or(0, |&(r, _, _)| r + 1)
                };
                if compute_mu_b {
                    accumulate_cohort_strip(
                        act_b, seq_lens_b, b_samples, active_b, *seq_len, c0, c1, nh,
                        Some((mu_b_strip, *total_b_toks)), &[], strip_x, "benign", tracker,
                    )?;
                } else {
                    accumulate_cohort_strip(
                        act_b, seq_lens_b, b_samples, active_b, *seq_len, c0, c1, nh,
                        None, mu_b_strip, strip_x, "benign", tracker,
                    )?;
                }
                let active_h = h_samples.last().map_or(0, |&(r, _, _)| r + 1);
                accumulate_cohort_strip(
                    act_h, seq_lens_h, h_samples, active_h, *seq_len, c0, c1, 0,
                    None, mu_b_strip, strip_x, "harmful", tracker,
                )?;
                if let Some(csk) = carry {
                    csk.copy_strip_into(c0, c1, &mut strip_x[(nh + nb) * w..])?;
                }
                Ok(())
            }
            #[cfg(test)]
            StripBatch::HostCols { harmful, benign, carry, .. } => {
                if compute_mu_b {
                    mu_b_strip.fill(0.0_f64);
                }
                for (offset, src_cols, label) in [
                    (0usize, *harmful, "harmful"),
                    (nh, *benign, "benign"),
                    (nh + nb, *carry, "carry"),
                ] {
                    for (k, col) in src_cols.iter().enumerate() {
                        let row = &mut strip_x[(offset + k) * w..(offset + k + 1) * w];
                        for (dst, &v) in row.iter_mut().zip(&col[c0..c1]) {
                            if !v.is_finite() {
                                return Err(Error::Format(format!("wsp discover: non-finite {label} value")));
                            }
                            *dst = v;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// Read `act[0..active_b, 0..valid, c0..c1]` in bounded `<= 256 KiB` (`MAX_READBACK_ELEMS`)
/// host chunks, tracking every readback buffer against `tracker`.
#[allow(clippy::too_many_arguments)]
fn for_each_strip_chunk(
    act: &Array,
    seq_lens: &[u32],
    active_b: usize,
    seq_len: usize,
    c0: usize,
    c1: usize,
    tracker: &mut dyn HostBudgetTracker,
    mut f: impl FnMut(usize, usize, usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let w = c1 - c0;
    if seq_len.saturating_mul(w) <= MAX_READBACK_ELEMS {
        let b_chunk = (MAX_READBACK_ELEMS / (seq_len.max(1) * w)).max(1).min(active_b);
        let mut r0 = 0usize;
        while r0 < active_b {
            let r1 = (r0 + b_chunk).min(active_b);
            let max_valid = (r0..r1).map(|r| (seq_lens[r] as usize).min(seq_len)).max().unwrap_or(0);
            if max_valid > 0 {
                let read_bytes = (r1 - r0) * max_valid * w * 4;
                tracker.reserve_transient(read_bytes)?;
                let res = (|| -> Result<()> {
                    let slice = act
                        .try_slice(0, r0, r1)?
                        .try_slice(1, 0, max_valid)?
                        .try_slice(2, c0, c1)?
                        .try_astype(Dtype::F32)?;
                    crate::eval(&[&slice])?;
                    let vals = slice.to_vec()?;
                    for (r, &sl) in seq_lens.iter().enumerate().take(r1).skip(r0) {
                        let valid = (sl as usize).min(seq_len);
                        if valid == 0 {
                            continue;
                        }
                        let off = (r - r0) * max_valid * w;
                        f(r, 0, valid, &vals[off..off + valid * w])?;
                    }
                    Ok(())
                })();
                tracker.release_transient(read_bytes);
                res?;
            }
            r0 = r1;
        }
    } else {
        let t_chunk = (MAX_READBACK_ELEMS / w).max(1);
        for (r, &sl) in seq_lens.iter().enumerate().take(active_b) {
            let valid = (sl as usize).min(seq_len);
            if valid == 0 {
                continue;
            }
            let mut t0 = 0usize;
            while t0 < valid {
                let t1 = (t0 + t_chunk).min(valid);
                let read_bytes = (t1 - t0) * w * 4;
                tracker.reserve_transient(read_bytes)?;
                let res = (|| -> Result<()> {
                    let slice = act
                        .try_slice(0, r, r + 1)?
                        .try_slice(1, t0, t1)?
                        .try_slice(2, c0, c1)?
                        .try_astype(Dtype::F32)?;
                    crate::eval(&[&slice])?;
                    let vals = slice.to_vec()?;
                    f(r, t0, t1, &vals)?;
                    Ok(())
                })();
                tracker.release_transient(read_bytes);
                res?;
                t0 = t1;
            }
        }
    }
    Ok(())
}

/// Reconstruct `K` vectors `out[col] = X * coeffs[col]` in ONE feature-strip pass over `batch`.
fn reconstruct_f64_cols(
    batch: &StripBatch<'_>,
    mu_b: &[f64],
    coeffs: &[Vec<f64>],
    out_cols: &mut [Vec<f64>],
    tracker: &mut dyn HostBudgetTracker,
) -> Result<()> {
    let in_dim = batch.in_dim();
    let (nh, nb, nc) = batch.counts();
    let n = nh + nb + nc;
    let k = coeffs.len();
    if k == 0 || n == 0 {
        return Ok(());
    }
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    let strip_bytes = n * strip_w * 8;
    tracker.reserve_transient(strip_bytes)?;
    let res = (|| -> Result<()> {
        let mut strip_x = try_vec_f64(n * strip_w, "reconstruct_strip")?;
        let mut mu_dummy = vec![0.0_f64; strip_w];
        let mut c0 = 0usize;
        while c0 < in_dim {
            let c1 = (c0 + STRIP_WIDTH).min(in_dim);
            let w = c1 - c0;
            mu_dummy[..w].copy_from_slice(&mu_b[c0..c1]);
            batch.fill_strip(c0, c1, false, &mut mu_dummy[..w], &mut strip_x[..n * w], tracker)?;
            for c in 0..k {
                let dst = &mut out_cols[c][c0..c1];
                dst.fill(0.0_f64);
                for i in 0..n {
                    let coef = coeffs[c][i];
                    if coef == 0.0 {
                        continue;
                    }
                    let src = &strip_x[i * w..(i + 1) * w];
                    for (d, &xv) in dst.iter_mut().zip(src) {
                        *d += coef * xv;
                    }
                }
            }
            c0 = c1;
        }
        Ok(())
    })();
    tracker.release_transient(strip_bytes);
    res
}

/// Compute `G_pos_W = (W F_pos)^T (W F_pos)` (`p x p` T0 `f64`) by streaming `F_pos = X A_pos` in
/// `<= 4`-column micro-batches through `MatmulImpl::Exact`.
#[allow(clippy::too_many_arguments)]
fn compute_weight_aware_gram_t0(
    batch: &StripBatch<'_>,
    mu_b: &[f64],
    a_pos: &[Vec<f64>],
    w_f32: &Array,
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
                tracker.reserve_transient(strip_bytes)?;
                let strip_res = (|| -> Result<()> {
                    let mut strip_x = try_vec_f64(n * strip_w, "f_mb_strip")?;
                    let mut mu_dummy = vec![0.0_f64; strip_w];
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
                tracker.release_transient(strip_bytes);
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
            let f_arr = Array::from_slice(&f_mb, &[in_dim, mb], device)?;
            drop(f_mb);
            tracker.release_transient(f_mb_bytes);

            let y_mb_bytes = out_dim * mb * 4;
            tracker.reserve_transient(y_mb_bytes)?;
            let y_res = (|| -> Result<()> {
                let y_arr = MatmulImpl::Exact.matmul(w_f32, &f_arr)?;
                crate::eval(&[&y_arr])?;
                let y_flat = y_arr.to_vec()?;
                for r in 0..out_dim {
                    for col in 0..mb {
                        let v = y_flat[r * mb + col];
                        if !v.is_finite() {
                            return Err(Error::Format("wsp discover: non-finite W*F_pos output".into()));
                        }
                        c_full[(j0 + col) * out_dim + r] = v;
                    }
                }
                Ok(())
            })();
            tracker.release_transient(y_mb_bytes);
            y_res?;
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

/// Run the exact feature-strip Gram-space contrastive weight-aware SVD for one target layer.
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

    // Phase 1: stream feature strips to accumulate exact mu_b and exact N x N Gram G_in = X^T X.
    let mu_bytes = in_dim * 8;
    let g_bytes = n * n * 8;
    let strip_w = in_dim.clamp(1, STRIP_WIDTH);
    let strip_bytes = n * strip_w * 8;
    tracker.reserve_transient(mu_bytes + g_bytes + strip_bytes)?;
    let (mu_b, g_in) = {
        let res = (|| -> Result<(Vec<f64>, Vec<f64>)> {
            let mut mu_b = try_vec_f64(in_dim, "mu_b")?;
            let mut g_in = try_vec_f64(n * n, "g_in")?;
            let mut strip_x = try_vec_f64(n * strip_w, "gram_strip_x")?;
            let mut c0 = 0usize;
            while c0 < in_dim {
                let c1 = (c0 + STRIP_WIDTH).min(in_dim);
                let w = c1 - c0;
                batch.fill_strip(c0, c1, true, &mut mu_b[c0..c1], &mut strip_x[..n * w], tracker)?;
                for i in 0..n {
                    let row_i = &strip_x[i * w..(i + 1) * w];
                    for j in i..n {
                        let row_j = &strip_x[j * w..(j + 1) * w];
                        g_in[i * n + j] += dot_f64(row_i, row_j);
                    }
                }
                c0 = c1;
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    g_in[j * n + i] = g_in[i * n + j];
                }
            }
            Ok((mu_b, g_in))
        })();
        tracker.release_transient(strip_bytes);
        match res {
            Ok(pair) => pair,
            Err(e) => {
                tracker.release_transient(mu_bytes + g_bytes);
                return Err(e);
            }
        }
    };

    let (w_cur, w_carry) = if nc > 0 && nh > 0 {
        (0.5_f64, 0.5_f64)
    } else if nc > 0 {
        (0.0_f64, 1.0_f64)
    } else {
        (1.0_f64, 0.0_f64)
    };
    let inv_h = if nh > 0 { w_cur / (nh as f64) } else { 0.0 };
    let inv_b = if nb > 0 { w_cur / (nb as f64) } else { 0.0 };
    let mut s_weights = vec![0.0_f64; n];
    for slot in &mut s_weights[..nh] {
        *slot = inv_h;
    }
    for slot in &mut s_weights[nh..nh + nb] {
        *slot = -inv_b;
    }
    for slot in &mut s_weights[nh + nb..] {
        *slot = w_carry;
    }
    let tr_h: f64 = (0..nh).map(|i| g_in[i * n + i]).sum();
    let tr_b: f64 = (nh..nh + nb).map(|i| g_in[i * n + i]).sum();
    let tr_c: f64 = (nh + nb..n).map(|i| g_in[i * n + i]).sum();
    let energy_ref = (tr_h * inv_h).max(tr_b * inv_b) + tr_c * w_carry;

    // Phase 2: exact positive-contrast coordinates A_pos in N-dim space (zero premature truncation).
    let a_pos = match positive_contrast_coords_t0(&g_in, n, &s_weights, energy_ref, tracker) {
        Ok(a) => a,
        Err(e) => {
            tracker.release_transient(mu_bytes + g_bytes);
            return Err(e);
        }
    };
    let p = a_pos.len();
    if p == 0 {
        tracker.release_transient(mu_bytes + g_bytes);
        return empty_outcome(tracker);
    }
    let a_pos_bytes = p * n * 8;
    tracker.reserve_transient(a_pos_bytes)?;

    // Pass-1 exact carry shortcut when p <= rank: F_pos = X A_pos has <= rank cols (zero loss).
    if !is_final_visit && p <= rank {
        let out_bytes = p * in_dim * 8;
        tracker.reserve_transient(out_bytes)?;
        let res = (|| -> Result<Vec<Vec<f64>>> {
            let mut carry_cols = Vec::with_capacity(p);
            for _ in 0..p {
                carry_cols.push(try_vec_f64(in_dim, "carry_exact_fpos")?);
            }
            reconstruct_f64_cols(batch, &mu_b, &a_pos, &mut carry_cols, tracker)?;
            Ok(carry_cols)
        })();
        tracker.release_transient(a_pos_bytes + mu_bytes + g_bytes);
        return match res {
            Ok(carry_cols) => Ok(GramSolveOutcome::Carry { carry_cols }),
            Err(e) => {
                tracker.release_transient(out_bytes);
                Err(e)
            }
        };
    }

    // Phase 3: Exact weight-aware Gram G_pos_W = (W F_pos)^T (W F_pos).
    let Linear::Dense { w: w_arr, .. } = linear else {
        tracker.release_transient(a_pos_bytes + mu_bytes + g_bytes);
        return Err(Error::Unsupported(
            "wsp discover: quantized target projection is unsupported (expected float dense weight)".into(),
        ));
    };
    if w_arr.shape() != [out_dim, in_dim] {
        tracker.release_transient(a_pos_bytes + mu_bytes + g_bytes);
        return Err(Error::Format(format!(
            "wsp discover: weight shape {:?} != expected [{out_dim}, {in_dim}]",
            w_arr.shape()
        )));
    }
    let w_f32 = if w_arr.dtype() == Dtype::F32 { w_arr.clone() } else { w_arr.try_astype(Dtype::F32)? };
    let g_pos_w = match compute_weight_aware_gram_t0(
        batch, &mu_b, &a_pos, &w_f32, in_dim, out_dim, n, strip_w, strip_bytes, device, tracker,
    ) {
        Ok(g) => g,
        Err(e) => {
            tracker.release_transient(a_pos_bytes + mu_bytes + g_bytes);
            return Err(e);
        }
    };

    let g_pw_bytes = p * p * 8;
    let gw_eigh_bytes = 2 * p * p * 8;
    tracker.reserve_transient(gw_eigh_bytes)?;
    let (w_evals, z_vecs) = match symmetric_jacobi_eigh_t0(&g_pos_w, p) {
        Ok(res) => res,
        Err(e) => {
            tracker.release_transient(g_pw_bytes + gw_eigh_bytes + a_pos_bytes + mu_bytes + g_bytes);
            return Err(e);
        }
    };
    drop(g_pos_w);
    tracker.release_transient(g_pw_bytes);
    let ev_max = w_evals.first().copied().unwrap_or(0.0);
    if ev_max <= 0.0 {
        tracker.release_transient(gw_eigh_bytes + a_pos_bytes + mu_bytes + g_bytes);
        return empty_outcome(tracker);
    }
    let keep = w_evals
        .iter()
        .take(rank.min(p))
        .take_while(|&&ev| ev > CONTRAST_ENERGY_TOL * ev_max)
        .count();
    if keep == 0 {
        tracker.release_transient(gw_eigh_bytes + a_pos_bytes + mu_bytes + g_bytes);
        return empty_outcome(tracker);
    }

    let mut svals = vec![0.0_f64; rank];
    let mut b_cols: Vec<Vec<f64>> = Vec::with_capacity(keep);
    for c in 0..keep {
        let sv = sqrt_f64(w_evals[c]);
        svals[c] = sv;
        let inv_sv = 1.0_f64 / sv;
        let zc = &z_vecs[c];
        let mut bc = try_vec_f64(n, "b_r_col")?;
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
    tracker.release_transient(gw_eigh_bytes);

    // Phase 4: Reconstruct V_r = X B_r in one strip pass, then MGS re-orthonormalize in-place.
    let v_bytes = rank * in_dim * 8;
    let br_bytes = keep * n * 8;
    tracker.reserve_transient(v_bytes + br_bytes)?;
    let mut v_cols = Vec::with_capacity(rank);
    for _ in 0..rank {
        v_cols.push(try_vec_f64(in_dim, "v_r_col")?);
    }
    if let Err(e) = reconstruct_f64_cols(batch, &mu_b, &b_cols, &mut v_cols[..keep], tracker) {
        tracker.release_transient(v_bytes + br_bytes + a_pos_bytes + mu_bytes + g_bytes);
        return Err(e);
    }
    drop(mu_b);
    tracker.release_transient(mu_bytes);

    let valid_count = mgs_orthonormalize_with_coords_t0(&mut v_cols, &mut b_cols, &mut svals, keep);

    if is_final_visit {
        drop(b_cols);
        drop(a_pos);
        drop(g_in);
        tracker.release_transient(br_bytes + a_pos_bytes + g_bytes);
        return Ok(GramSolveOutcome::Final { v_cols, svals });
    }

    let mut carry_cols = Vec::with_capacity(valid_count);
    let mut g_b = vec![0.0_f64; n];
    for (vc, bc) in v_cols.into_iter().take(valid_count).zip(&b_cols) {
        for i in 0..n {
            g_b[i] = dot_f64(&g_in[i * n..(i + 1) * n], bc);
        }
        let mut var = 0.0_f64;
        for ap_j in &a_pos {
            let proj = dot_f64(ap_j, &g_b);
            var += proj * proj;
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
    let kept_carry_bytes = carry_cols.len() * in_dim * 8;
    let dropped_v_bytes = v_bytes.saturating_sub(kept_carry_bytes);
    drop(b_cols);
    drop(a_pos);
    drop(g_in);
    tracker.release_transient(dropped_v_bytes + br_bytes + a_pos_bytes + g_bytes);
    Ok(GramSolveOutcome::Carry { carry_cols })
}
