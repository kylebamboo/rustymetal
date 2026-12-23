//! Pure-Rust T0 OCP `MXFP8` (`E4M3FN` + `UE8M0`), `FP8 + F32/BF16` block-scale, and `BF16`
//! frozen-scale subspace rounding-error feedback solver.
//!
//! Zero external crates, zero `unsafe`, zero platform `libm`: all `f64` arithmetic uses plain
//! IEEE-754 `+ - * /` and [`crate::ops::sqrt_f64`], and all `E4M3FN` / `UE8M0` conversions use
//! exact bit-level IEEE-754 round-to-nearest-ties-to-even (RNE).

#[path = "mxfp8_formats.rs"]
mod formats;

pub use formats::{patch_bf16_in_place, patch_fp8_bf16scale_in_place, patch_fp8_f32scale_in_place};

use crate::fp::f8_e4m3_to_f32;
use crate::ops::sqrt_f64;

/// Maximum finite representable magnitude of OCP `FP8 E4M3FN` (`0x7e` / `0xfe`).
pub const E4M3FN_MAX_FINITE: f32 = 448.0;

/// Maximum rank supported by the T0 low-rank feedback solver.
pub const MAX_FEEDBACK_RANK: usize = 32;

/// Minimum orthonormalized `Q` column norm allowed by 2-pass MGS.
const MIN_Q_NORM: f64 = 1e-12;

/// Configuration for frozen-scale subspace rounding-error feedback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp8FeedbackOpts {
    /// Number of feedback rounds (`1..=16`, default `4`).
    pub rounds: usize,
    /// Maximum `UE8M0` `+1` exponent bumps per block (or `2^max_scale_bump` scale multiplier on
    /// `F32` block scales) when target weights exceed `448.0 * scale`. Default `1`.
    pub max_scale_bump: u8,
}

impl Default for Mxfp8FeedbackOpts {
    fn default() -> Self {
        Self { rounds: 4, max_scale_bump: 1 }
    }
}

/// Per-tensor quantitative audit emitted by the frozen-scale feedback solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mxfp8FeedbackAudit {
    /// Minimum over modes `a in 0..r` of `< (W_hat - W_orig) q_a, p_a > / ||p_a||^2`.
    pub target_gain_min: f64,
    /// Maximum over modes `a in 0..r` of `< (W_hat - W_orig) q_a, p_a > / ||p_a||^2`.
    pub target_gain_max: f64,
    /// Overall Frobenius projection gain `< W_hat - W_orig, ΔW_target >_F / ||ΔW_target||_F^2`.
    pub gain_ratio: f64,
    /// Relative subspace error `||(W_hat - W_orig - ΔW_target) Q_orth||_F / ||ΔW_target||_F`.
    pub subspace_rel_err: f64,
    /// Number of blocks/tiles whose scale increased relative to the original scales.
    pub blocks_bumped: usize,
    /// Total number of scale blocks/tiles in the matrix (`0` for unscaled float formats).
    pub total_blocks: usize,
    /// RMS quantization noise orthogonal to `span(Q)`.
    pub orth_rms_delta: f64,
    /// `orth_rms_delta / rms(W_orig)` (`0.0` if `W_orig` is identically zero).
    pub orth_noise_rel_rms: f64,
}

/// Exact OCP `FP8 E4M3FN` -> `f32` widening (`0x7f`/`0xff` -> canonical `f32` NaN).
#[inline]
pub fn decode_e4m3fn(byte: u8) -> f32 {
    f8_e4m3_to_f32(byte)
}

#[inline]
fn encode_e4m3fn_rne_inner(val: f32, saturate_overflow: bool) -> Result<u8, &'static str> {
    let b = val.to_bits();
    let sign = ((b >> 24) & 0x80) as u8;
    let ab = b & 0x7fff_ffff;
    if ab >= 0x7f80_0000 {
        return Err("E4M3FN input must be finite");
    }
    if ab == 0 {
        return Ok(sign);
    }
    if ab > 0x43e0_0000 {
        return if saturate_overflow {
            Ok(sign | 0x7e)
        } else {
            Err("E4M3FN value overflows max finite 448.0")
        };
    }
    let exp = (ab >> 23) as i32 - 127;
    if exp >= -6 {
        let man = ab & 0x7f_ffff;
        let m3 = man >> 20;
        let rem = man & 0x0f_ffff;
        let mut code = (((exp + 7) as u32) << 3) | m3;
        if rem > 0x08_0000 || (rem == 0x08_0000 && (code & 1) == 1) {
            code += 1;
        }
        debug_assert!(code <= 0x7e);
        return Ok(sign | (code as u8));
    }
    if exp < -10 {
        return Ok(sign);
    }
    let full_man = (ab & 0x7f_ffff) | 0x80_0000;
    let shift = (14 - exp) as u32;
    let q = full_man >> shift;
    let mask = (1u32 << shift) - 1;
    let rem = full_man & mask;
    let half = 1u32 << (shift - 1);
    let mut code = q;
    if rem > half || (rem == half && (q & 1) == 1) {
        code += 1;
    }
    Ok(sign | (code as u8))
}

/// Exact OCP `FP8 E4M3FN` round-to-nearest-ties-to-even (RNE) encoder.
///
/// Rejects `NaN`, `±Inf`, and finite magnitudes `> 448.0`; never emits `0x7f` or `0xff`.
#[inline]
pub fn encode_e4m3fn_rne(val: f32) -> Result<u8, &'static str> {
    encode_e4m3fn_rne_inner(val, false)
}

/// Saturating OCP `FP8 E4M3FN` RNE encoder: clamps finite `|val| > 448.0` to `±448.0`
/// (`0x7e`/`0xfe`), rejects `NaN`/`±Inf`, and never emits `0x7f` or `0xff`.
#[inline]
pub fn encode_e4m3fn_rne_saturating(val: f32) -> Result<u8, &'static str> {
    encode_e4m3fn_rne_inner(val, true)
}

/// Exact OCP `UE8M0` scale decoder (`0xff` -> `Err`, `0` -> exact IEEE `2^-127` subnormal
/// `0x0040_0000`, `1..=254` -> exact `2^(e - 127)`).
#[inline]
pub fn decode_ue8m0(exp_byte: u8) -> Result<f32, &'static str> {
    match exp_byte {
        0xff => Err("UE8M0 NaN scale 0xff"),
        0x00 => Ok(f32::from_bits(0x0040_0000)),
        e => Ok(f32::from_bits(u32::from(e) << 23)),
    }
}

/// Decode one 32-element `MXFP8` (`E4M3FN` + `UE8M0`) block in `f64` before narrowing to `f32`.
/// Rejects `0xff` scale bytes and `0x7f`/`0xff` weight bytes fail-closed.
pub fn decode_mxfp8_block32(weights: &[u8; 32], scale_ue8m0: u8) -> Result<[f32; 32], &'static str> {
    let s = f64::from(decode_ue8m0(scale_ue8m0)?);
    let mut out = [0.0_f32; 32];
    for (dst, &wb) in out.iter_mut().zip(weights.iter()) {
        if wb == 0x7f || wb == 0xff {
            return Err("E4M3FN NaN weight byte");
        }
        *dst = (f64::from(decode_e4m3fn(wb)) * s) as f32;
    }
    Ok(out)
}

/// Normalize a 2-D factor tensor in `[dim, r]` or `[r, dim]` layout to row-major `[dim, r]`,
/// returning `(vals_dim_by_r, r)`.
pub fn normalize_factor_to_dim_by_r(
    vals: &[f64],
    shape: &[usize],
    expected_dim: usize,
) -> Result<(Vec<f64>, usize), &'static str> {
    if shape.len() != 2 {
        return Err("factor tensor must be 2-D");
    }
    let expected_len = shape[0].checked_mul(shape[1]).ok_or("factor shape overflows usize")?;
    if expected_len != vals.len() {
        return Err("factor slice length does not match shape");
    }
    if shape[0] == expected_dim && shape[1] >= 1 && shape[1] <= MAX_FEEDBACK_RANK {
        return Ok((vals.to_vec(), shape[1]));
    }
    if shape[1] == expected_dim && shape[0] >= 1 && shape[0] <= MAX_FEEDBACK_RANK {
        let r = shape[0];
        let mut out = vec![0.0_f64; expected_dim * r];
        for a in 0..r {
            let src_row = &vals[a * expected_dim..(a + 1) * expected_dim];
            for d in 0..expected_dim {
                out[d * r + a] = src_row[d];
            }
        }
        return Ok((out, r));
    }
    Err("factor shape does not match [dim, r] or [r, dim] with 1 <= r <= 32")
}

fn norm_f64(v: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return f64::NAN;
        }
        let a = x.abs();
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let inv = 1.0_f64 / scale;
    let mut sum_sq = 0.0_f64;
    for &x in v {
        let r = x * inv;
        sum_sq += r * r;
    }
    scale * sqrt_f64(sum_sq)
}

pub(super) fn orthonormalize_pq_t0(
    p_in: &[f64],
    q_in: &[f64],
    m: usize,
    n: usize,
    r: usize,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let mut q_cols = vec![vec![0.0_f64; n]; r];
    let mut r_mat = vec![0.0_f64; r * r];
    let mut v = vec![0.0_f64; n];

    for k in 0..r {
        for t in 0..n {
            v[t] = q_in[t * r + k];
        }
        for _pass in 0..2 {
            for j in 0..k {
                let qj = &q_cols[j];
                let mut dot = 0.0_f64;
                for t in 0..n {
                    dot += qj[t] * v[t];
                }
                r_mat[j * r + k] += dot;
                for t in 0..n {
                    v[t] -= dot * qj[t];
                }
            }
        }
        let nrm = norm_f64(&v);
        if !nrm.is_finite() || nrm <= MIN_Q_NORM {
            return Err("rank-deficient or near-zero Q column in MGS orthonormalization");
        }
        r_mat[k * r + k] = nrm;
        let inv = 1.0_f64 / nrm;
        for t in 0..n {
            q_cols[k][t] = v[t] * inv;
        }
    }

    let mut q_orth = vec![0.0_f64; n * r];
    for t in 0..n {
        for a in 0..r {
            q_orth[t * r + a] = q_cols[a][t];
        }
    }

    let mut p_orth = vec![0.0_f64; m * r];
    for i in 0..m {
        let p_row = &p_in[i * r..(i + 1) * r];
        let out_row = &mut p_orth[i * r..(i + 1) * r];
        for j in 0..r {
            let mut acc = 0.0_f64;
            for k in j..r {
                acc += p_row[k] * r_mat[j * r + k];
            }
            if !acc.is_finite() {
                return Err("non-finite P_orth during MGS factor fold");
            }
            out_row[j] = acc;
        }
    }

    Ok((p_orth, q_orth))
}

pub(super) struct AuditAccum {
    num_a: Vec<f64>,
    den_a: Vec<f64>,
    subspace_err_sq: f64,
    orth_sq_total: f64,
    orig_sq_total: f64,
    pub(super) blocks_bumped: usize,
    total_blocks: usize,
    total_elems: usize,
}

impl AuditAccum {
    pub(super) fn new(r: usize, total_blocks: usize, total_elems: usize) -> Self {
        Self {
            num_a: vec![0.0_f64; r],
            den_a: vec![0.0_f64; r],
            subspace_err_sq: 0.0,
            orth_sq_total: 0.0,
            orig_sq_total: 0.0,
            blocks_bumped: 0,
            total_blocks,
            total_elems,
        }
    }

    pub(super) fn record_row(&mut self, p_target: &[f64], eff_p: &[f64], row_d_sq: f64, row_orig_sq: f64) {
        let mut row_proj_sq = 0.0_f64;
        for a in 0..p_target.len() {
            let pt = p_target[a];
            let ep = eff_p[a];
            self.num_a[a] += ep * pt;
            self.den_a[a] += pt * pt;
            let e = ep - pt;
            self.subspace_err_sq += e * e;
            row_proj_sq += ep * ep;
        }
        let orth_row = row_d_sq - row_proj_sq;
        if orth_row > 0.0 {
            self.orth_sq_total += orth_row;
        }
        self.orig_sq_total += row_orig_sq;
    }

    pub(super) fn finish(self) -> Mxfp8FeedbackAudit {
        let mut gain_min = f64::INFINITY;
        let mut gain_max = f64::NEG_INFINITY;
        let mut num_sum = 0.0_f64;
        let mut den_sum = 0.0_f64;
        let mut saw_nonzero = false;
        for (&num, &den) in self.num_a.iter().zip(&self.den_a) {
            num_sum += num;
            den_sum += den;
            if den > 0.0 {
                let g = num / den;
                if g < gain_min {
                    gain_min = g;
                }
                if g > gain_max {
                    gain_max = g;
                }
                saw_nonzero = true;
            }
        }
        let (target_gain_min, target_gain_max, gain_ratio, subspace_rel_err) = if saw_nonzero {
            (
                gain_min,
                gain_max,
                num_sum / den_sum,
                sqrt_f64(self.subspace_err_sq) / sqrt_f64(den_sum),
            )
        } else {
            (1.0, 1.0, 1.0, 0.0)
        };
        let n_elems = self.total_elems as f64;
        let orth_rms_delta = if n_elems > 0.0 { sqrt_f64(self.orth_sq_total / n_elems) } else { 0.0 };
        let orig_rms = if n_elems > 0.0 { sqrt_f64(self.orig_sq_total / n_elems) } else { 0.0 };
        let orth_noise_rel_rms = if orig_rms > 0.0 { orth_rms_delta / orig_rms } else { 0.0 };
        Mxfp8FeedbackAudit {
            target_gain_min,
            target_gain_max,
            gain_ratio,
            subspace_rel_err,
            blocks_bumped: self.blocks_bumped,
            total_blocks: self.total_blocks,
            orth_rms_delta,
            orth_noise_rel_rms,
        }
    }
}

pub(super) fn validate_common_inputs(
    m: usize,
    n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    rounds: usize,
) -> Result<(), &'static str> {
    if rounds == 0 || rounds > 16 {
        return Err("feedback rounds must be in 1..=16");
    }
    if r == 0 || r > MAX_FEEDBACK_RANK {
        return Err("low-rank r must be in 1..=32");
    }
    if m == 0 || n == 0 {
        return Err("matrix dimensions m and n must be non-zero");
    }
    if m.checked_mul(r) != Some(p_in.len()) {
        return Err("p_in length does not match m * r");
    }
    if n.checked_mul(r) != Some(q_in.len()) {
        return Err("q_in length does not match n * r");
    }
    if p_in.iter().any(|x| !x.is_finite()) || q_in.iter().any(|x| !x.is_finite()) {
        return Err("p_in and q_in must contain only finite values");
    }
    Ok(())
}

/// Apply T0 row-by-row 4-round frozen-scale subspace rounding-error feedback in-place to an
/// `MXFP8` (`E4M3FN` `[m, n]` + `UE8M0` `[m, n/32]`) weight matrix (`O(n)` scratch memory).
#[allow(clippy::too_many_arguments)]
pub fn apply_mxfp8_low_rank_feedback_t0(
    w_bytes: &mut [u8],
    scales_ue8m0: &mut [u8],
    m: usize,
    n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    opts: Mxfp8FeedbackOpts,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    validate_common_inputs(m, n, p_in, q_in, r, opts.rounds)?;
    if !n.is_multiple_of(32) {
        return Err("MXFP8 requires n % 32 == 0");
    }
    let blocks_per_row = n / 32;
    let total_elems = m.checked_mul(n).ok_or("m * n overflows usize")?;
    let total_blocks = m.checked_mul(blocks_per_row).ok_or("m * (n / 32) overflows usize")?;
    if w_bytes.len() != total_elems {
        return Err("w_bytes length does not match m * n");
    }
    if scales_ue8m0.len() != total_blocks {
        return Err("scales_ue8m0 length does not match m * (n / 32)");
    }
    for &sb in scales_ue8m0.iter() {
        let _ = decode_ue8m0(sb)?;
    }
    if w_bytes.iter().any(|&b| b == 0x7f || b == 0xff) {
        return Err("E4M3FN NaN weight byte");
    }

    let (p_orth, q_orth) = orthonormalize_pq_t0(p_in, q_in, m, n, r)?;
    let mut audit = AuditAccum::new(r, total_blocks, total_elems);

    let mut w_orig = vec![0.0_f64; n];
    let mut row_w_out = vec![0u8; n];
    let mut row_s_out = vec![0u8; blocks_per_row];
    let mut p_cur = vec![0.0_f64; r];
    let mut eff_p = vec![0.0_f64; r];
    let mut w_target_blk = [0.0_f64; 32];

    for i in 0..m {
        let row_w = &w_bytes[i * n..(i + 1) * n];
        let row_s = &scales_ue8m0[i * blocks_per_row..(i + 1) * blocks_per_row];
        let mut row_orig_sq = 0.0_f64;
        for (b, &sb) in row_s.iter().enumerate() {
            let s = f64::from(decode_ue8m0(sb)?);
            let base = b * 32;
            for j in 0..32 {
                let wv = f64::from(decode_e4m3fn(row_w[base + j])) * s;
                w_orig[base + j] = wv;
                row_orig_sq += wv * wv;
            }
        }

        let p_target = &p_orth[i * r..(i + 1) * r];
        p_cur.copy_from_slice(p_target);
        let mut row_d_sq = 0.0_f64;

        for round in 0..opts.rounds {
            eff_p.fill(0.0);
            let is_last = round + 1 == opts.rounds;
            if is_last {
                row_d_sq = 0.0;
            }
            for b in 0..blocks_per_row {
                let base = b * 32;
                let mut blk_max_abs = 0.0_f64;
                for j in 0..32 {
                    let q_row = &q_orth[(base + j) * r..(base + j + 1) * r];
                    let mut delta = 0.0_f64;
                    for a in 0..r {
                        delta += p_cur[a] * q_row[a];
                    }
                    let wt = w_orig[base + j] + delta;
                    if !wt.is_finite() {
                        return Err("non-finite target weight during MXFP8 feedback");
                    }
                    w_target_blk[j] = wt;
                    let a_wt = wt.abs();
                    if a_wt > blk_max_abs {
                        blk_max_abs = a_wt;
                    }
                }
                let e_orig = row_s[b];
                let mut e = e_orig;
                let mut bumps = 0u8;
                let mut scale = f64::from(decode_ue8m0(e)?);
                while blk_max_abs > f64::from(E4M3FN_MAX_FINITE) * scale
                    && bumps < opts.max_scale_bump
                    && e < 254
                {
                    e += 1;
                    bumps += 1;
                    scale = f64::from(decode_ue8m0(e)?);
                }
                if blk_max_abs > f64::from(E4M3FN_MAX_FINITE) * scale && e == 254 {
                    return Err("MXFP8 UE8M0 scale overflow at e=254");
                }
                let inv_scale = 1.0_f64 / scale;
                for j in 0..32 {
                    let q_byte = encode_e4m3fn_rne_saturating((w_target_blk[j] * inv_scale) as f32)?;
                    let w_hat = f64::from(decode_e4m3fn(q_byte)) * scale;
                    let diff = w_hat - w_orig[base + j];
                    let q_row = &q_orth[(base + j) * r..(base + j + 1) * r];
                    for a in 0..r {
                        eff_p[a] += diff * q_row[a];
                    }
                    if is_last {
                        row_w_out[base + j] = q_byte;
                        row_d_sq += diff * diff;
                    }
                }
                if is_last {
                    row_s_out[b] = e;
                }
            }
            if !is_last {
                for a in 0..r {
                    p_cur[a] += p_target[a] - eff_p[a];
                }
            }
        }

        for (&ns, &os) in row_s_out.iter().zip(row_s) {
            if ns > os {
                audit.blocks_bumped += 1;
            }
        }
        w_bytes[i * n..(i + 1) * n].copy_from_slice(&row_w_out);
        scales_ue8m0[i * blocks_per_row..(i + 1) * blocks_per_row].copy_from_slice(&row_s_out);
        audit.record_row(p_target, &eff_p, row_d_sq, row_orig_sq);
    }

    Ok(audit.finish())
}

/// Alias for [`apply_mxfp8_low_rank_feedback_t0`].
#[allow(clippy::too_many_arguments)]
pub fn patch_mxfp8_in_place(
    w_bytes: &mut [u8],
    scales_ue8m0: &mut [u8],
    m: usize,
    n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    opts: Mxfp8FeedbackOpts,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    apply_mxfp8_low_rank_feedback_t0(w_bytes, scales_ue8m0, m, n, p_in, q_in, r, opts)
}
