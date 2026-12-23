//! Additional T0 frozen-scale subspace error-feedback formats (`FP8 + F32/BF16` block scales and
//! native `BF16`), factored out of `mxfp8.rs` to stay cleanly within `SOURCE_CAP`.

use super::{
    AuditAccum, E4M3FN_MAX_FINITE, Mxfp8FeedbackAudit, Mxfp8FeedbackOpts, decode_e4m3fn,
    encode_e4m3fn_rne_saturating, orthonormalize_pq_t0, validate_common_inputs,
};
use crate::fp::{bf16_to_f32, f32_to_bf16};

fn bumped_f32_scale(orig_scale: f32, max_abs: f64, max_scale_bump: u8) -> Result<f32, &'static str> {
    let s0 = f64::from(orig_scale);
    if max_scale_bump == 0 || max_abs <= f64::from(E4M3FN_MAX_FINITE) * s0 {
        return Ok(orig_scale);
    }
    let cap_mult = if max_scale_bump >= 63 { f64::INFINITY } else { (1u64 << max_scale_bump) as f64 };
    let cap = s0 * cap_mult;
    let needed = (max_abs / f64::from(E4M3FN_MAX_FINITE)).min(cap);
    let mut cand = needed as f32;
    if !cand.is_finite() || cand <= 0.0 {
        return Err("FP8 F32 scale overflow during tile bump");
    }
    if cand < orig_scale {
        cand = orig_scale;
    }
    if f64::from(cand) < needed {
        let next = f32::from_bits(cand.to_bits().saturating_add(1));
        if !next.is_finite() {
            return Err("FP8 F32 scale overflow during tile bump");
        }
        cand = next;
    }
    Ok(cand)
}

fn bumped_bf16_scale(orig_scale: f32, max_abs: f64, max_scale_bump: u8) -> Result<f32, &'static str> {
    let s0 = f64::from(orig_scale);
    if max_scale_bump == 0 || max_abs <= f64::from(E4M3FN_MAX_FINITE) * s0 {
        return Ok(orig_scale);
    }
    let cap_mult = if max_scale_bump >= 63 { f64::INFINITY } else { (1u64 << max_scale_bump) as f64 };
    let cap = s0 * cap_mult;
    let needed = (max_abs / f64::from(E4M3FN_MAX_FINITE)).min(cap);
    let needed_f32 = needed as f32;
    if !needed_f32.is_finite() || needed_f32 <= 0.0 {
        return Err("FP8 BF16 scale overflow during tile bump");
    }
    let mut bf = f32_to_bf16(needed_f32);
    let mut cand = bf16_to_f32(bf);
    if !cand.is_finite() || cand <= 0.0 {
        return Err("FP8 BF16 scale overflow during tile bump");
    }
    if cand < orig_scale {
        bf = f32_to_bf16(orig_scale);
        cand = bf16_to_f32(bf);
    }
    if f64::from(cand) < needed {
        let next_bf = bf.saturating_add(1);
        let next = bf16_to_f32(next_bf);
        if !next.is_finite() {
            return Err("FP8 BF16 scale overflow during tile bump");
        }
        cand = next;
    }
    Ok(cand)
}

/// Apply T0 row-by-row frozen-scale subspace error feedback to `F8_E4M3` weights with `F32`
/// per-row or 2-D `[block_m, block_n]` block scales (e.g., `[128, 128]` tiles).
///
/// Enforces all three `block_m > 1` invariants:
/// 1. Snapshots `orig_scales = scales.to_vec()` before the pre-pass scan.
/// 2. Decodes `w_orig` strictly from `orig_scales` in both pre-pass and feedback rounds (never
///    from mutating `scales`), counting `blocks_bumped` once against `orig_scales`.
/// 3. Never skips zero-edit rows inside a bumped `block_m`-row tile: re-encodes them against the
///    bumped tile scale so unmodified rows stay numerically consistent.
#[allow(clippy::too_many_arguments)]
pub fn patch_fp8_f32scale_in_place(
    w_bytes: &mut [u8],
    scales: &mut [f32],
    m: usize,
    n: usize,
    block_m: usize,
    block_n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    opts: Mxfp8FeedbackOpts,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    patch_fp8_blockscale_inner(w_bytes, scales, m, n, block_m, block_n, p_in, q_in, r, opts, false)
}

/// Like [`patch_fp8_f32scale_in_place`], for `BF16` sidecar block scales (`u16` little-endian
/// BF16 bits). Selects the final finite `BF16`-representable tile scale BEFORE freezing each tile
/// and uses its widened `f32` value for every encode, zero-edit row re-encode, and audit metric
/// so on-disk BF16 storage never diverges from the reported gain or `blocks_bumped`.
#[allow(clippy::too_many_arguments)]
pub fn patch_fp8_bf16scale_in_place(
    w_bytes: &mut [u8],
    scales_bf16: &mut [u16],
    m: usize,
    n: usize,
    block_m: usize,
    block_n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    opts: Mxfp8FeedbackOpts,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    let mut scales_f32: Vec<f32> = scales_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let audit = patch_fp8_blockscale_inner(
        w_bytes,
        &mut scales_f32,
        m,
        n,
        block_m,
        block_n,
        p_in,
        q_in,
        r,
        opts,
        true,
    )?;
    for (dst, &s) in scales_bf16.iter_mut().zip(&scales_f32) {
        *dst = f32_to_bf16(s);
    }
    Ok(audit)
}

#[allow(clippy::too_many_arguments)]
fn patch_fp8_blockscale_inner(
    w_bytes: &mut [u8],
    scales: &mut [f32],
    m: usize,
    n: usize,
    block_m: usize,
    block_n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    opts: Mxfp8FeedbackOpts,
    bf16_scales: bool,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    validate_common_inputs(m, n, p_in, q_in, r, opts.rounds)?;
    if block_m == 0 || block_n == 0 {
        return Err("FP8 block_m and block_n must be >= 1");
    }
    let grid_m = m.div_ceil(block_m);
    let grid_n = n.div_ceil(block_n);
    let total_elems = m.checked_mul(n).ok_or("m * n overflows usize")?;
    let total_blocks = grid_m.checked_mul(grid_n).ok_or("grid_m * grid_n overflows usize")?;
    if w_bytes.len() != total_elems {
        return Err("w_bytes length does not match m * n");
    }
    if scales.len() != total_blocks {
        return Err("scales length does not match grid_m * grid_n");
    }
    if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err("FP8 scales must be finite and > 0");
    }
    if w_bytes.iter().any(|&b| b == 0x7f || b == 0xff) {
        return Err("E4M3FN NaN weight byte");
    }

    let (p_orth, q_orth) = orthonormalize_pq_t0(p_in, q_in, m, n, r)?;
    let orig_scales = scales.to_vec();
    let mut new_scales = orig_scales.clone();

    for i in 0..m {
        let gm = i / block_m;
        let p_target = &p_orth[i * r..(i + 1) * r];
        if p_target.iter().all(|&x| x == 0.0) {
            continue;
        }
        let row_w = &w_bytes[i * n..(i + 1) * n];
        for gk in 0..grid_n {
            let tile_idx = gm * grid_n + gk;
            let s_orig = f64::from(orig_scales[tile_idx]);
            let col_start = gk * block_n;
            let col_end = (col_start + block_n).min(n);
            let mut tile_max_abs = 0.0_f64;
            for j in col_start..col_end {
                let w0 = f64::from(decode_e4m3fn(row_w[j])) * s_orig;
                let q_row = &q_orth[j * r..(j + 1) * r];
                let mut delta = 0.0_f64;
                for a in 0..r {
                    delta += p_target[a] * q_row[a];
                }
                let wt = w0 + delta;
                if !wt.is_finite() {
                    return Err("non-finite target weight during FP8 pre-pass");
                }
                let a_wt = wt.abs();
                if a_wt > tile_max_abs {
                    tile_max_abs = a_wt;
                }
            }
            if tile_max_abs > f64::from(E4M3FN_MAX_FINITE) * f64::from(new_scales[tile_idx]) {
                let bumped = if bf16_scales {
                    bumped_bf16_scale(orig_scales[tile_idx], tile_max_abs, opts.max_scale_bump)?
                } else {
                    bumped_f32_scale(orig_scales[tile_idx], tile_max_abs, opts.max_scale_bump)?
                };
                if bumped > new_scales[tile_idx] {
                    new_scales[tile_idx] = bumped;
                }
            }
        }
    }

    let blocks_bumped = new_scales.iter().zip(&orig_scales).filter(|(s, o)| s > o).count();
    let mut audit = AuditAccum::new(r, total_blocks, total_elems);
    audit.blocks_bumped = blocks_bumped;

    let mut w_orig = vec![0.0_f64; n];
    let mut row_w_out = vec![0u8; n];
    let mut p_cur = vec![0.0_f64; r];
    let mut eff_p = vec![0.0_f64; r];

    for i in 0..m {
        let gm = i / block_m;
        let row_w = &w_bytes[i * n..(i + 1) * n];
        let p_target = &p_orth[i * r..(i + 1) * r];
        let row_has_edit = p_target.iter().any(|&x| x != 0.0);
        let row_has_bumped_tile = (0..grid_n).any(|gk| new_scales[gm * grid_n + gk] > orig_scales[gm * grid_n + gk]);

        let mut row_orig_sq = 0.0_f64;
        for gk in 0..grid_n {
            let s_orig = f64::from(orig_scales[gm * grid_n + gk]);
            let col_start = gk * block_n;
            let col_end = (col_start + block_n).min(n);
            for j in col_start..col_end {
                let wv = f64::from(decode_e4m3fn(row_w[j])) * s_orig;
                w_orig[j] = wv;
                row_orig_sq += wv * wv;
            }
        }

        if !row_has_edit && !row_has_bumped_tile {
            eff_p.fill(0.0);
            audit.record_row(p_target, &eff_p, 0.0, row_orig_sq);
            continue;
        }

        if !row_has_edit {
            eff_p.fill(0.0);
            let mut row_d_sq = 0.0_f64;
            row_w_out.copy_from_slice(row_w);
            for gk in 0..grid_n {
                let tile_idx = gm * grid_n + gk;
                if new_scales[tile_idx] <= orig_scales[tile_idx] {
                    continue;
                }
                let s_new = f64::from(new_scales[tile_idx]);
                let inv_s = 1.0_f64 / s_new;
                let col_start = gk * block_n;
                let col_end = (col_start + block_n).min(n);
                for j in col_start..col_end {
                    let q_byte = encode_e4m3fn_rne_saturating((w_orig[j] * inv_s) as f32)?;
                    let w_hat = f64::from(decode_e4m3fn(q_byte)) * s_new;
                    let diff = w_hat - w_orig[j];
                    row_w_out[j] = q_byte;
                    row_d_sq += diff * diff;
                    let q_row = &q_orth[j * r..(j + 1) * r];
                    for a in 0..r {
                        eff_p[a] += diff * q_row[a];
                    }
                }
            }
            w_bytes[i * n..(i + 1) * n].copy_from_slice(&row_w_out);
            audit.record_row(p_target, &eff_p, row_d_sq, row_orig_sq);
            continue;
        }

        p_cur.copy_from_slice(p_target);
        let mut row_d_sq = 0.0_f64;
        for round in 0..opts.rounds {
            eff_p.fill(0.0);
            let is_last = round + 1 == opts.rounds;
            if is_last {
                row_d_sq = 0.0;
            }
            for gk in 0..grid_n {
                let s_new = f64::from(new_scales[gm * grid_n + gk]);
                let inv_s = 1.0_f64 / s_new;
                let col_start = gk * block_n;
                let col_end = (col_start + block_n).min(n);
                for j in col_start..col_end {
                    let q_row = &q_orth[j * r..(j + 1) * r];
                    let mut delta = 0.0_f64;
                    for a in 0..r {
                        delta += p_cur[a] * q_row[a];
                    }
                    let wt = w_orig[j] + delta;
                    if !wt.is_finite() {
                        return Err("non-finite target weight during FP8 feedback");
                    }
                    let q_byte = encode_e4m3fn_rne_saturating((wt * inv_s) as f32)?;
                    let w_hat = f64::from(decode_e4m3fn(q_byte)) * s_new;
                    let diff = w_hat - w_orig[j];
                    for a in 0..r {
                        eff_p[a] += diff * q_row[a];
                    }
                    if is_last {
                        row_w_out[j] = q_byte;
                        row_d_sq += diff * diff;
                    }
                }
            }
            if !is_last {
                for a in 0..r {
                    p_cur[a] += p_target[a] - eff_p[a];
                }
            }
        }
        w_bytes[i * n..(i + 1) * n].copy_from_slice(&row_w_out);
        audit.record_row(p_target, &eff_p, row_d_sq, row_orig_sq);
    }

    scales.copy_from_slice(&new_scales);
    Ok(audit.finish())
}

/// Apply T0 row-by-row low-rank update in-place to a native `BF16` (`[m, n]`) matrix.
///
/// - `rounds == 1`: exact single-`R_bf16` `(f64::from(w_old) + Σ p[i,a]*q[j,a]) as f32` ->
///   `f32_to_bf16` (0-ULP identical to `AddLowRank`).
/// - `rounds >= 2`: multi-round BF16 subspace rounding-error feedback (e.g. `rounds = 2`).
#[allow(clippy::too_many_arguments)]
pub fn patch_bf16_in_place(
    w_bf16: &mut [u16],
    m: usize,
    n: usize,
    p_in: &[f64],
    q_in: &[f64],
    r: usize,
    rounds: usize,
) -> Result<Mxfp8FeedbackAudit, &'static str> {
    validate_common_inputs(m, n, p_in, q_in, r, rounds)?;
    let total_elems = m.checked_mul(n).ok_or("m * n overflows usize")?;
    if w_bf16.len() != total_elems {
        return Err("w_bf16 length does not match m * n");
    }
    if w_bf16.iter().any(|&h| !bf16_to_f32(h).is_finite()) {
        return Err("BF16 matrix contains non-finite value");
    }

    let (p_orth, q_orth) = orthonormalize_pq_t0(p_in, q_in, m, n, r)?;
    let mut audit = AuditAccum::new(r, 0, total_elems);
    let mut w_orig = vec![0.0_f64; n];
    let mut row_out = vec![0u16; n];
    let mut p_cur = vec![0.0_f64; r];
    let mut eff_p = vec![0.0_f64; r];

    for i in 0..m {
        let row_in = &w_bf16[i * n..(i + 1) * n];
        let mut row_orig_sq = 0.0_f64;
        for (dst, &raw) in w_orig.iter_mut().zip(row_in) {
            let wv = f64::from(bf16_to_f32(raw));
            *dst = wv;
            row_orig_sq += wv * wv;
        }
        let p_target = &p_orth[i * r..(i + 1) * r];

        if rounds == 1 {
            eff_p.fill(0.0);
            let mut row_d_sq = 0.0_f64;
            let p_raw = &p_in[i * r..(i + 1) * r];
            for j in 0..n {
                let q_raw = &q_in[j * r..(j + 1) * r];
                let mut delta = 0.0_f64;
                for a in 0..r {
                    delta += p_raw[a] * q_raw[a];
                }
                let wt = w_orig[j] + delta;
                let wf = wt as f32;
                if !wt.is_finite() || !wf.is_finite() {
                    return Err("non-finite BF16 updated weight");
                }
                let bits = f32_to_bf16(wf);
                let w_hat = f64::from(bf16_to_f32(bits));
                if !w_hat.is_finite() {
                    return Err("non-finite BF16 reload");
                }
                row_out[j] = bits;
                let diff = w_hat - w_orig[j];
                row_d_sq += diff * diff;
                let q_row = &q_orth[j * r..(j + 1) * r];
                for a in 0..r {
                    eff_p[a] += diff * q_row[a];
                }
            }
            w_bf16[i * n..(i + 1) * n].copy_from_slice(&row_out);
            audit.record_row(p_target, &eff_p, row_d_sq, row_orig_sq);
            continue;
        }

        p_cur.copy_from_slice(p_target);
        let mut row_d_sq = 0.0_f64;
        for round in 0..rounds {
            eff_p.fill(0.0);
            let is_last = round + 1 == rounds;
            if is_last {
                row_d_sq = 0.0;
            }
            for j in 0..n {
                let q_row = &q_orth[j * r..(j + 1) * r];
                let mut delta = 0.0_f64;
                for a in 0..r {
                    delta += p_cur[a] * q_row[a];
                }
                let wt = w_orig[j] + delta;
                let wf = wt as f32;
                if !wt.is_finite() || !wf.is_finite() {
                    return Err("non-finite BF16 updated weight");
                }
                let bits = f32_to_bf16(wf);
                let w_hat = f64::from(bf16_to_f32(bits));
                if !w_hat.is_finite() {
                    return Err("non-finite BF16 reload");
                }
                let diff = w_hat - w_orig[j];
                for a in 0..r {
                    eff_p[a] += diff * q_row[a];
                }
                if is_last {
                    row_out[j] = bits;
                    row_d_sq += diff * diff;
                }
            }
            if !is_last {
                for a in 0..r {
                    p_cur[a] += p_target[a] - eff_p[a];
                }
            }
        }
        w_bf16[i * n..(i + 1) * n].copy_from_slice(&row_out);
        audit.record_row(p_target, &eff_p, row_d_sq, row_orig_sq);
    }

    Ok(audit.finish())
}
