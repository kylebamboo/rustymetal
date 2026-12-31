//! GGUF encoders for `IQ2_XXS`, `IQ2_XS`, and `IQ2_S`.
//!
//! Pinned in `docs/FP_CONTRACT_GGUF_QUANT_IQ2.md`; mirrors Homebrew `llama.cpp` 1.2.0 / `ggml`
//! 1.3.0 (`libggml-base.1.3.0.dylib`, AppleClang arm64) `quantize_iq2_xxs`, `quantize_iq2_xs`,
//! and `quantize_iq2_s` / `quantize_row_iq2_s_ref`.

use super::iq2_tables::{Iq2Tables, find_best_neighbour, grid_key8, iq2_s_tables, iq2_xs_tables, iq2_xxs_tables};
use super::weighted::make_qp_or_zero;
use super::{GROUP_MAX_EPS, OutBuf, TENTH, nearest_int, prepare, prepare_weights, scale16};
use crate::gguf::GgufFormat;
use crate::ops::ieee::{add, div, fma, mul, sqrt};

const IQ2_S_ZERO_EPS: f32 = 1e-8; // 0x322bcc77
const IQ2_S_SCALE_MUL: f32 = 0.9875; // 0x3f7ccccd

#[inline]
fn overflow_err(fmt: GgufFormat, block: usize) -> String {
    format!("{}: block {block}: the scale search overflowed (input too large)", fmt.name())
}

#[inline]
fn missing_weights_err(fmt: GgufFormat) -> String {
    format!("{}: importance weights are required", fmt.name())
}

#[inline]
fn block_sum_x2(blk: &[f32; 256]) -> f32 {
    blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)))
}

#[inline]
fn weighted_subblock<const N: usize>(xb: &[f32], qw_sub: &[f32], sigma2: f32) -> Result<([f32; N], [f32; N]), ()> {
    let w: [f32; N] = std::array::from_fn(|j| mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2))));
    if w.iter().any(|v| v.is_nan()) {
        return Err(());
    }
    Ok((w, std::array::from_fn(|j| sqrt(w[j]))))
}

#[inline]
fn max_of<const N: usize>(ax: &[f32; N]) -> f32 {
    ax[1..].iter().fold(ax[0], |m, &v| if m > v { m } else { v })
}

/// Extract magnitudes and 7-bit even-parity sign masks for `G` groups of `8` elements (`8 * G == N`).
#[inline]
fn signs_even_parity<const N: usize, const G: usize>(xb: &[f32], w: &[f32; N]) -> ([f32; N], [u8; G]) {
    let (mut ax, mut s7) = ([0.0f32; N], [0u8; G]);
    for l in 0..G {
        let (mut signs, mut parity) = (0u8, 0u32);
        for j in 0..8 {
            let v = xb[8 * l + j];
            if v < 0.0 {
                ax[8 * l + j] = -v;
                signs |= 1 << j;
                parity += 1;
            } else {
                ax[8 * l + j] = v;
            }
        }
        if parity & 1 != 0 {
            let (mut best_j, mut best_cost) = (0usize, mul(xb[8 * l], mul(w[8 * l], xb[8 * l])));
            for j in 1..8 {
                let cost = mul(xb[8 * l + j], mul(w[8 * l + j], xb[8 * l + j]));
                if cost < best_cost {
                    (best_cost, best_j) = (cost, j);
                }
            }
            ax[8 * l + best_j] = -ax[8 * l + best_j];
            signs ^= 1 << best_j;
        }
        s7[l] = signs & 0x7f;
    }
    (ax, s7)
}

#[inline]
fn quantize_group8(t: &Iq2Tables, ax8: &[f32], sw8: &[f32], id: f32, scale: f32, out: &mut [u8]) -> Result<bool, ()> {
    let c: [u8; 8] = std::array::from_fn(|j| nearest_int(mul(fma(id, ax8[j], -1.0), 0.5)).clamp(0, 2) as u8);
    out[..8].copy_from_slice(&c);
    let entry = t.map[grid_key8(c)];
    if entry >= 0 {
        Ok(true)
    } else {
        find_best_neighbour(t, entry, ax8, sw8, scale, out).ok_or(())?;
        Ok(false)
    }
}

#[inline]
fn sum_l2<const N: usize>(w: &[f32; N], l: &[u8; N]) -> Result<f32, ()> {
    let mut suml2 = 0.0f32;
    for j in 0..N {
        let q = f32::from(2 * l[j] + 1);
        suml2 = add(suml2, mul(mul(w[j], q), q));
    }
    if suml2.is_nan() { Err(()) } else { Ok(suml2) }
}

#[inline]
fn sum_lx<const N: usize>(ax: &[f32; N], w: &[f32; N], l: &[u8; N]) -> Result<f32, ()> {
    let mut sumlx = 0.0f32;
    for j in 0..N {
        let q = f32::from(2 * l[j] + 1);
        sumlx = add(sumlx, mul(mul(w[j], ax[j]), q));
    }
    if sumlx.is_nan() { Err(()) } else { Ok(sumlx) }
}

/// Shared 16-element sub-block scale search and off-grid refinement for `IQ2_XS` and `IQ2_S`.
fn search_subblock16(t: &Iq2Tables, ax: &[f32; 16], w: &[f32; 16], sw: &[f32; 16], max: f32) -> Result<(f32, [u8; 16]), ()> {
    let (mut best, mut scale) = (0.0f32, div(max, 5.0));
    let (mut best_l, mut best_in_grid) = ([0u8; 16], [true; 2]);
    let (mut l, mut prev_l) = ([0u8; 16], [0u8; 16]);
    let (mut in_grid, mut prev_in_grid) = ([false; 2], [false; 2]);
    for is in -9i32..=9 {
        let id = div(fma(is as f32, TENTH, 5.0), max);
        let d_cand = div(1.0, id);
        for g in 0..2 {
            in_grid[g] = quantize_group8(t, &ax[8 * g..8 * g + 8], &sw[8 * g..8 * g + 8], id, d_cand, &mut l[8 * g..8 * g + 8])?;
        }
        if is > -9 && l == prev_l && in_grid == prev_in_grid {
            continue;
        }
        (prev_l, prev_in_grid) = (l, in_grid);
        let suml2 = sum_l2(w, &l)?;
        if suml2 > 0.0 {
            let sumlx = sum_lx(ax, w, &l)?;
            if mul(sumlx, sumlx) > mul(best, suml2) {
                scale = div(sumlx, suml2);
                best = mul(sumlx, scale);
                (best_l, best_in_grid) = (l, in_grid);
            }
        }
    }
    if (!best_in_grid[0] || !best_in_grid[1]) && scale > 0.0 {
        let id = div(1.0, scale);
        for g in 0..2 {
            if best_in_grid[g] {
                continue;
            }
            let _ = quantize_group8(t, &ax[8 * g..8 * g + 8], &sw[8 * g..8 * g + 8], id, scale, &mut best_l[8 * g..8 * g + 8])?;
        }
        let sumlx = sum_lx(ax, w, &best_l)?;
        let suml2 = sum_l2(w, &best_l)?;
        if suml2 > 0.0 {
            scale = div(sumlx, suml2);
        }
    }
    if scale.is_nan() {
        return Err(());
    }
    Ok((scale, best_l))
}

/// `IQ2_XXS` super-blocks of `row`: 66 bytes per 256 values (`f16 d`, `qs[64]` as 16 LE `u32`).
/// Mirrors `quantize_iq2_xxs`. Fails closed when `weights` is `None`.
pub fn quantize_iq2_xxs(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ2XXS;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 66];
    quantize_iq2_xxs_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq2_xxs_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ2XXS;
    let Some(qw) = qw else { return Err(missing_weights_err(fmt)) };
    let t = iq2_xxs_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = mul(block_sum_x2(blk), 1.0 / 256.0);
        let (mut aux32, mut scales, mut max_scale) = ([0u32; 16], [0.0f32; 8], 0.0f32);
        for ib32 in 0..8 {
            let xb = &blk[32 * ib32..32 * (ib32 + 1)];
            let qw_sub = &qw[256 * b + 32 * ib32..256 * b + 32 * (ib32 + 1)];
            let (w, sw) = weighted_subblock::<32>(xb, qw_sub, sigma2).map_err(|()| overflow_err(fmt, b))?;
            let (ax, mut s7) = signs_even_parity::<32, 4>(xb, &w);
            if max_of(&ax) < GROUP_MAX_EPS {
                continue;
            }
            let mut best_l = [0u8; 32];
            let d_qp = make_qp_or_zero(&ax, &w, 4, &mut best_l).map_err(|()| overflow_err(fmt, b))?;
            let max_est = mul(d_qp, 3.0);
            if max_est.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            if max_est <= 0.0 {
                continue;
            }
            let (mut scale, mut best) = (d_qp, 0.0f32);
            let (mut l, mut prev_l) = ([0u8; 32], [0u8; 32]);
            for is in -6i32..=6 {
                let id = div(fma(is as f32, TENTH, 5.0), max_est);
                let d_cand = div(1.0, id);
                for g in 0..4 {
                    let _ = quantize_group8(t, &ax[8 * g..8 * g + 8], &sw[8 * g..8 * g + 8], id, d_cand, &mut l[8 * g..8 * g + 8])
                        .map_err(|()| overflow_err(fmt, b))?;
                }
                if is > -6 && l == prev_l {
                    continue;
                }
                prev_l = l;
                let suml2 = sum_l2(&w, &l).map_err(|()| overflow_err(fmt, b))?;
                let sumlx = sum_lx(&ax, &w, &l).map_err(|()| overflow_err(fmt, b))?;
                if suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2) {
                    scale = div(sumlx, suml2);
                    best = mul(sumlx, scale);
                    best_l = l;
                }
            }
            if scale > 0.0 {
                let id = div(1.0, scale);
                for g in 0..4 {
                    let _ = quantize_group8(t, &ax[8 * g..8 * g + 8], &sw[8 * g..8 * g + 8], id, scale, &mut best_l[8 * g..8 * g + 8])
                        .map_err(|()| overflow_err(fmt, b))?;
                }
                let suml2 = sum_l2(&w, &best_l).map_err(|()| overflow_err(fmt, b))?;
                let sumlx = sum_lx(&ax, &w, &best_l).map_err(|()| overflow_err(fmt, b))?;
                if suml2 > 0.0 {
                    scale = div(sumlx, suml2);
                }
            }
            if scale.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            if scale < 0.0 {
                s7.iter_mut().for_each(|s| *s = (!*s) & 0x7f);
                scale = -scale;
            }
            for g in 0..4 {
                let c: [u8; 8] = std::array::from_fn(|j| best_l[8 * g + j]);
                let idx = t.map[grid_key8(c)];
                if idx < 0 {
                    return Err(overflow_err(fmt, b));
                }
                aux32[2 * ib32] |= (idx as u32) << (8 * g);
                aux32[2 * ib32 + 1] |= u32::from(s7[g]) << (7 * g);
            }
            scales[ib32] = scale;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        if max_scale == 0.0 {
            out.extend([0u8; 66]);
            continue;
        }
        let d = div(max_scale, 31.0);
        let d16 = scale16(fmt, d, b, "d")?;
        let id = div(1.0, d);
        for ib32 in 0..8 {
            let ls = nearest_int(mul(fma(id, scales[ib32], -1.0), 0.5)).clamp(0, 15) as u32;
            aux32[2 * ib32 + 1] |= ls << 28;
        }
        out.extend(d16.to_le_bytes());
        aux32.iter().for_each(|w| out.extend(w.to_le_bytes()));
    }
    Ok(())
}

/// `IQ2_XS` super-blocks of `row`: 74 bytes per 256 values (`f16 d`, `qs[32]` LE `u16`, `scales[8]`).
/// Mirrors `quantize_iq2_xs`. Fails closed when `weights` is `None`.
pub fn quantize_iq2_xs(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ2XS;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 74];
    quantize_iq2_xs_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq2_xs_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ2XS;
    let Some(qw) = qw else { return Err(missing_weights_err(fmt)) };
    let t = iq2_xs_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = mul(block_sum_x2(blk), 1.0 / 256.0);
        let (mut qs, mut scales, mut max_scale) = ([0u16; 32], [0.0f32; 16], 0.0f32);
        for ib16 in 0..16 {
            let xb = &blk[16 * ib16..16 * (ib16 + 1)];
            let qw_sub = &qw[256 * b + 16 * ib16..256 * b + 16 * (ib16 + 1)];
            let (w, sw) = weighted_subblock::<16>(xb, qw_sub, sigma2).map_err(|()| overflow_err(fmt, b))?;
            let (ax, mut s7) = signs_even_parity::<16, 2>(xb, &w);
            let max = max_of(&ax);
            if max < GROUP_MAX_EPS {
                continue;
            }
            let (mut scale, best_l) = search_subblock16(t, &ax, &w, &sw, max).map_err(|()| overflow_err(fmt, b))?;
            if scale < 0.0 {
                s7.iter_mut().for_each(|s| *s = (!*s) & 0x7f);
                scale = -scale;
            }
            for g in 0..2 {
                let c: [u8; 8] = std::array::from_fn(|j| best_l[8 * g + j]);
                let idx = t.map[grid_key8(c)];
                if idx < 0 {
                    return Err(overflow_err(fmt, b));
                }
                qs[2 * ib16 + g] = (idx as u16) | (u16::from(s7[g]) << 9);
            }
            scales[ib16] = scale;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        if max_scale == 0.0 {
            out.extend([0u8; 74]);
            continue;
        }
        let d = div(max_scale, 31.0);
        let d16 = scale16(fmt, d, b, "d")?;
        let id = div(1.0, d);
        let mut sc_bytes = [0u8; 8];
        for ib16 in 0..16 {
            let ls = nearest_int(mul(fma(id, scales[ib16], -1.0), 0.5)).clamp(0, 15) as u8;
            if ib16 & 1 == 0 {
                sc_bytes[ib16 / 2] = ls;
            } else {
                sc_bytes[ib16 / 2] |= ls << 4;
            }
        }
        out.extend(d16.to_le_bytes());
        qs.iter().for_each(|q| out.extend(q.to_le_bytes()));
        out.extend(sc_bytes);
    }
    Ok(())
}

/// `IQ2_S` super-blocks of `row`: 82 bytes per 256 values (`f16 d`, `qs[32]`, `signs[32]`, `qh[8]`,
/// `scales[8]`). Mirrors `quantize_iq2_s` / `quantize_row_iq2_s_ref` (accepts `weights = None`).
pub fn quantize_iq2_s(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ2S;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 82];
    quantize_iq2_s_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq2_s_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ2S;
    let t = iq2_s_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sum_x2 = block_sum_x2(blk);
        let sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0);
        let (mut qs, mut signs_buf, mut qh) = ([0u8; 32], [0u8; 32], [0u8; 8]);
        let (mut scales, mut max_scale) = ([0.0f32; 16], 0.0f32);
        for ib16 in 0..16 {
            let xb = &blk[16 * ib16..16 * (ib16 + 1)];
            let (w, sw) = match qw.as_ref() {
                Some(q) => weighted_subblock::<16>(xb, &q[256 * b + 16 * ib16..256 * b + 16 * (ib16 + 1)], sigma2)
                    .map_err(|()| overflow_err(fmt, b))?,
                None => {
                    let w: [f32; 16] = std::array::from_fn(|j| fma(0.25, sigma2, mul(xb[j], xb[j])));
                    if w.iter().any(|v| v.is_nan()) {
                        return Err(overflow_err(fmt, b));
                    }
                    (w, std::array::from_fn(|j| sqrt(w[j])))
                }
            };
            let (mut ax, mut signs) = ([0.0f32; 16], [0u8; 2]);
            for l in 0..2 {
                for j in 0..8 {
                    let v = xb[8 * l + j];
                    if v < 0.0 {
                        ax[8 * l + j] = -v;
                        signs[l] |= 1 << j;
                    } else {
                        ax[8 * l + j] = v;
                    }
                }
            }
            let max = max_of(&ax);
            if max < IQ2_S_ZERO_EPS {
                continue;
            }
            let (mut scale, best_l) = search_subblock16(t, &ax, &w, &sw, max).map_err(|()| overflow_err(fmt, b))?;
            if scale < 0.0 {
                signs.iter_mut().for_each(|s| *s = !*s);
                scale = -scale;
            }
            for g in 0..2 {
                let c: [u8; 8] = std::array::from_fn(|j| best_l[8 * g + j]);
                let idx = t.map[grid_key8(c)];
                if idx < 0 {
                    return Err(overflow_err(fmt, b));
                }
                let idx = idx as usize;
                let pos = 2 * ib16 + g;
                qs[pos] = (idx & 0xff) as u8;
                signs_buf[pos] = signs[g];
                qh[ib16 / 2] |= (((idx >> 8) & 3) as u8) << (2 * (pos & 3));
            }
            scales[ib16] = scale;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        let (mut d16, mut sc_bytes) = (0u16, [0u8; 8]);
        if max_scale != 0.0 {
            let d = div(max_scale, 31.0);
            d16 = scale16(fmt, mul(d, IQ2_S_SCALE_MUL), b, "d")?;
            let id = div(1.0, d);
            for ib16 in 0..16 {
                let ls = nearest_int(mul(fma(id, scales[ib16], -1.0), 0.5)).clamp(0, 15) as u8;
                if ib16 & 1 == 0 {
                    sc_bytes[ib16 / 2] = ls;
                } else {
                    sc_bytes[ib16 / 2] |= ls << 4;
                }
            }
        }
        out.extend(d16.to_le_bytes());
        out.extend(qs);
        out.extend(signs_buf);
        out.extend(qh);
        out.extend(sc_bytes);
    }
    Ok(())
}
