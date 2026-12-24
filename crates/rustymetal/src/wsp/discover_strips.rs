//! Bounded `<= 256 KiB` feature-strip cohort streaming, permutation-invariant sample spans
//! (`batch_size <= 64`), and strip-wise linear combination reconstruction for `wsp discover`.

use super::{
    CarrySketch, HostBudgetTracker, MAX_CONTRASTIVE_SAMPLES, MAX_READBACK_ELEMS, STRIP_WIDTH,
    try_vec_f64,
};
use crate::{Array, Dtype, Error, Result};

/// Sample span `(prompt_row, t0, t1)` for one token-averaged contrastive vector.
pub(crate) type SampleSpan = (usize, usize, usize);

/// Build permutation-invariant `(prompt_row, t0, t1)` sample spans (`<= 64`) for a cohort of size
/// `b <= MAX_CONTRASTIVE_SAMPLES`, skipping rows with `valid == 0`. Every valid prompt receives the
/// same split cap (`<= MAX_CONTRASTIVE_SAMPLES / valid_prompts`), guaranteeing zero order-dependent
/// truncation for all `1 <= b <= 64`.
pub(crate) fn build_sample_spans(
    seq_lens: &[u32],
    b: usize,
    s: usize,
    min_cols: usize,
) -> Result<(Vec<SampleSpan>, usize)> {
    if b > MAX_CONTRASTIVE_SAMPLES {
        return Err(Error::InvalidArgument(format!(
            "wsp discover: batch_size {b} exceeds max {MAX_CONTRASTIVE_SAMPLES}"
        )));
    }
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
        return Ok((Vec::new(), 0));
    }
    let target_cols = min_cols.clamp(1, MAX_CONTRASTIVE_SAMPLES);
    let max_splits = MAX_CONTRASTIVE_SAMPLES / valid_prompts;
    let splits_per_prompt = if valid_prompts >= target_cols {
        1
    } else {
        target_cols.div_ceil(valid_prompts).min(max_splits)
    };
    let mut spans = Vec::new();
    for (r, &sl) in seq_lens.iter().enumerate().take(b) {
        let valid = (sl as usize).min(s);
        if valid == 0 {
            continue;
        }
        let chunks = splits_per_prompt.min(valid);
        for c in 0..chunks {
            let t0 = (c * valid) / chunks;
            let t1 = ((c + 1) * valid) / chunks;
            if t1 > t0 {
                spans.push((r, t0, t1));
            }
        }
    }
    Ok((spans, total_toks))
}

/// Exact upper bound on sample span count emitted by [`build_sample_spans`] over all valid-prompt
/// counts `v in 1..=b.min(64)`.
pub(crate) fn max_sample_spans_for(b: usize, rank: usize, seq_len: usize) -> usize {
    let b_cap = b.min(MAX_CONTRASTIVE_SAMPLES);
    if b_cap == 0 || seq_len == 0 {
        return 0;
    }
    let target_cols = rank.clamp(1, MAX_CONTRASTIVE_SAMPLES);
    let mut best = 0usize;
    for v in 1..=b_cap {
        let max_splits = MAX_CONTRASTIVE_SAMPLES / v;
        let splits =
            if v >= target_cols { 1 } else { target_cols.div_ceil(v).min(max_splits) };
        best = best.max(v * splits.min(seq_len));
    }
    best
}

/// Source of implicit `X = [H - mu_b, B - mu_b, Carry]` streamed in feature strips `c0..c1`.
pub(crate) enum StripBatch<'a> {
    Arrays {
        act_h: &'a Array,
        seq_lens_h: &'a [u32],
        h_samples: Vec<SampleSpan>,
        act_b: &'a Array,
        seq_lens_b: &'a [u32],
        b_samples: Vec<SampleSpan>,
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
    samples: &[SampleSpan],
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
    /// Validate shapes and `batch_size <= MAX_CONTRASTIVE_SAMPLES` and construct an array-backed
    /// [`StripBatch`] using permutation-invariant uniform prompt splitting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_arrays(
        act_h: &'a Array,
        seq_lens_h: &'a [u32],
        act_b: &'a Array,
        seq_lens_b: &'a [u32],
        carry: Option<&'a CarrySketch>,
        in_dim: usize,
        rank: usize,
    ) -> Result<(Self, bool)> {
        let &[bh, s_h, dim_h] = act_h.shape() else {
            return Err(Error::Internal(format!("discover: expected 3-D harmful act, got {:?}", act_h.shape())));
        };
        let &[bb, s_b, dim_b] = act_b.shape() else {
            return Err(Error::Internal(format!("discover: expected 3-D benign act, got {:?}", act_b.shape())));
        };
        if dim_h != in_dim || dim_b != in_dim || s_h != s_b {
            return Err(Error::Internal(format!(
                "discover: act shape mismatch h={:?}, b={:?}, expected in_dim={in_dim}",
                act_h.shape(),
                act_b.shape()
            )));
        }
        if bh > MAX_CONTRASTIVE_SAMPLES || bb > MAX_CONTRASTIVE_SAMPLES {
            return Err(Error::InvalidArgument(format!(
                "wsp discover: batch_size {} exceeds max {MAX_CONTRASTIVE_SAMPLES}",
                bh.max(bb)
            )));
        }
        let (h_samples, valid_h_toks) = build_sample_spans(seq_lens_h, bh, s_h, rank)?;
        let (b_samples, valid_b_toks) = build_sample_spans(seq_lens_b, bb, s_b, rank)?;
        let use_cur = valid_h_toks > 0 && valid_b_toks > 0;
        let batch = StripBatch::Arrays {
            act_h,
            seq_lens_h,
            h_samples: if use_cur { h_samples } else { Vec::new() },
            act_b,
            seq_lens_b,
            b_samples: if use_cur { b_samples } else { Vec::new() },
            total_b_toks: if use_cur { valid_b_toks } else { 0 },
            carry,
            in_dim,
            seq_len: s_h,
        };
        Ok((batch, use_cur))
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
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

    pub(super) fn in_dim(&self) -> usize {
        match self {
            StripBatch::Arrays { in_dim, .. } => *in_dim,
            #[cfg(test)]
            StripBatch::HostCols { in_dim, .. } => *in_dim,
        }
    }

    pub(super) fn fill_strip(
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
                act_h, seq_lens_h, h_samples, act_b, seq_lens_b, b_samples,
                total_b_toks, carry, seq_len, ..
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
pub(super) fn reconstruct_f64_cols(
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
