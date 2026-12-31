//! GGUF encoders for `IQ3_XXS` and `IQ3_S` (plain and `--imatrix`-weighted).
//!
//! Pinned in `docs/FP_CONTRACT_GGUF_QUANT_IQ3.md`; mirrors Homebrew `llama.cpp` 1.2.0 / `ggml`
//! 1.3.0 (`libggml-base.1.3.0.dylib`, AppleClang arm64) `quantize_iq3_xxs` and `quantize_iq3_s`.

use super::{OutBuf, nearest_int, prepare, prepare_weights, scale16};
use crate::gguf::{GgufFormat, IQ3S_GRID, IQ3XXS_GRID};
use crate::ops::ieee::{add, div, fma, mul, sqrt};
use std::sync::OnceLock;

const DELTA: f32 = 0.2; // 0x3e4ccccd
const IQ3_XXS_ZERO_EPS: f32 = 1e-8; // 0x322bcc77
const IQ3_XXS_SCALE_MUL: f32 = 1.0125; // 0x3f81999a
const IQ3_S_SCALE_MUL: f32 = 1.033; // 0x3f843958

struct Iq3Tables {
    grid: Vec<[u8; 4]>,
    map: Vec<i32>,
    neighbours: Vec<u16>,
}

#[inline]
fn grid_key(c: [u8; 4]) -> usize {
    usize::from(c[0]) | (usize::from(c[1]) << 3) | (usize::from(c[2]) << 6) | (usize::from(c[3]) << 9)
}

fn build_tables(raw_grid: &[u32], is_xxs: bool, max_tiers: usize) -> Iq3Tables {
    let grid: Vec<[u8; 4]> = raw_grid
        .iter()
        .map(|&w| {
            std::array::from_fn(|j| {
                let g = ((w >> (8 * j)) & 0xff) as u8;
                if is_xxs { 2 * ((g - 4) / 8) + 1 } else { g }
            })
        })
        .collect();
    let mut map = vec![-1i32; 4096];
    for (idx, g) in grid.iter().enumerate() {
        map[grid_key([(g[0] - 1) >> 1, (g[1] - 1) >> 1, (g[2] - 1) >> 1, (g[3] - 1) >> 1])] = idx as i32;
    }
    let mut neighbours = Vec::new();
    let mut ranked: Vec<(u32, u16)> = Vec::with_capacity(grid.len());
    for (key, slot) in map.iter_mut().enumerate() {
        if *slot >= 0 {
            continue;
        }
        let target: [i32; 4] = std::array::from_fn(|j| (2 * ((key >> (3 * j)) & 7) + 1) as i32);
        ranked.clear();
        for (idx, g) in grid.iter().enumerate() {
            let d2: u32 = (0..4).map(|j| (i32::from(g[j]) - target[j]).unsigned_abs().pow(2)).sum();
            ranked.push((d2, idx as u16));
        }
        ranked.sort_unstable();
        let (mut cur_d2, mut tiers, mut count) = (ranked[0].0, 1usize, 0usize);
        for &(d2, _) in &ranked {
            if d2 > cur_d2 {
                if tiers == max_tiers {
                    break;
                }
                tiers += 1;
                cur_d2 = d2;
            }
            count += 1;
        }
        *slot = !(neighbours.len() as i32);
        neighbours.push(count as u16);
        neighbours.extend(ranked[..count].iter().map(|&(_, idx)| idx));
    }
    Iq3Tables { grid, map, neighbours }
}

fn iq3_xxs_tables() -> &'static Iq3Tables {
    static TABLES: OnceLock<Iq3Tables> = OnceLock::new();
    TABLES.get_or_init(|| build_tables(&IQ3XXS_GRID, true, 2))
}

fn iq3_s_tables() -> &'static Iq3Tables {
    static TABLES: OnceLock<Iq3Tables> = OnceLock::new();
    TABLES.get_or_init(|| build_tables(&IQ3S_GRID, false, 3))
}

pub(super) fn warm_xxs() {
    let _ = iq3_xxs_tables();
}

pub(super) fn warm_s() {
    let _ = iq3_s_tables();
}

#[inline]
fn find_best_neighbour(t: &Iq3Tables, neg_entry: i32, x4: &[f32], sw4: &[f32], scale: f32, out: &mut [u8]) -> Option<usize> {
    let pos = (!neg_entry) as usize;
    let count = usize::from(t.neighbours[pos]);
    let (mut best_d, mut best_idx) = (f32::MAX, None);
    for &idx_u16 in &t.neighbours[pos + 1..pos + 1 + count] {
        let idx = usize::from(idx_u16);
        let g = t.grid[idx];
        let mut d = 0.0f32;
        for j in 0..4 {
            let diff = fma(f32::from(g[j]), scale, -x4[j]);
            d = add(d, mul(mul(sw4[j], diff), diff));
        }
        if d < best_d {
            (best_d, best_idx) = (d, Some(idx));
        }
    }
    let idx = best_idx?;
    for (o, &g) in out[..4].iter_mut().zip(&t.grid[idx]) {
        *o = (g - 1) >> 1;
    }
    Some(idx)
}

#[inline]
fn quantize_group4(t: &Iq3Tables, ax4: &[f32], sw4: &[f32], id: f32, scale: f32, out: &mut [u8]) -> Result<bool, ()> {
    let c: [u8; 4] = std::array::from_fn(|j| nearest_int(mul(fma(ax4[j], id, -1.0), 0.5)).clamp(0, 7) as u8);
    out[..4].copy_from_slice(&c);
    let entry = t.map[grid_key(c)];
    if entry >= 0 {
        Ok(true)
    } else {
        find_best_neighbour(t, entry, ax4, sw4, scale, out).ok_or(())?;
        Ok(false)
    }
}

#[inline]
fn eval_subblock_sums(ax: &[f32; 32], w: &[f32; 32], l: &[u8; 32]) -> Result<(f32, f32), ()> {
    let (mut suml2, mut sumlx) = (0.0f32, 0.0f32);
    for j in 0..32 {
        let q = f32::from(2 * l[j] + 1);
        suml2 = add(suml2, mul(mul(w[j], q), q));
        sumlx = add(sumlx, mul(mul(w[j], ax[j]), q));
    }
    if suml2.is_nan() || sumlx.is_nan() { return Err(()); }
    Ok((suml2, sumlx))
}

fn subblock_weights(xb: &[f32], qw_sub: Option<&[f32]>, sigma2: f32) -> Result<([f32; 32], [f32; 32]), ()> {
    let w: [f32; 32] = match qw_sub {
        Some(qw) => std::array::from_fn(|j| mul(qw[j], sqrt(fma(xb[j], xb[j], sigma2)))),
        None => std::array::from_fn(|j| mul(xb[j], xb[j])),
    };
    if w.iter().any(|v| v.is_nan()) { return Err(()); }
    Ok((w, std::array::from_fn(|j| sqrt(w[j]))))
}

fn search_subblock(
    t: &Iq3Tables, ax: &[f32; 32], w: &[f32; 32], sw: &[f32; 32], max: f32, half_range: i32, refine_only_offgrid: bool,
) -> Result<(f32, [u8; 32]), ()> {
    let (mut best, mut scale) = (0.0f32, div(max, 15.0));
    let mut best_l = [0u8; 32];
    let mut best_in_grid = if refine_only_offgrid { [1u8; 8] } else { [0u8; 8] };
    let (mut l, mut in_grid) = ([0u8; 32], [0u8; 8]);
    for is in -half_range..=half_range {
        let id = div(fma(is as f32, DELTA, 15.0), max);
        let d_cand = div(1.0, id);
        for g in 0..8 {
            let on = quantize_group4(t, &ax[4 * g..4 * g + 4], &sw[4 * g..4 * g + 4], id, d_cand, &mut l[4 * g..4 * g + 4])?;
            in_grid[g] = u8::from(on);
        }
        let (suml2, sumlx) = eval_subblock_sums(ax, w, &l)?;
        if suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2) {
            scale = div(sumlx, suml2);
            best = mul(sumlx, scale);
            (best_l, best_in_grid) = (l, in_grid);
        }
    }
    if best_in_grid.contains(&0) && scale > 0.0 {
        let id = div(1.0, scale);
        for g in 0..8 {
            if refine_only_offgrid && best_in_grid[g] != 0 { continue; }
            let _ = quantize_group4(t, &ax[4 * g..4 * g + 4], &sw[4 * g..4 * g + 4], id, scale, &mut best_l[4 * g..4 * g + 4])?;
        }
        let (suml2, sumlx) = eval_subblock_sums(ax, w, &best_l)?;
        if suml2 > 0.0 { scale = div(sumlx, suml2); }
    }
    if scale.is_nan() { return Err(()); }
    Ok((scale, best_l))
}

#[inline]
fn overflow_err(fmt: GgufFormat, block: usize) -> String {
    format!("{}: block {block}: the scale search overflowed (input too large)", fmt.name())
}

#[inline]
fn block_sigma2(blk: &[f32; 256]) -> f32 {
    let sum_x2 = blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
    mul(add(sum_x2, sum_x2), 1.0 / 256.0)
}

#[inline]
fn max_of_32(ax: &[f32; 32]) -> f32 {
    ax[1..].iter().fold(ax[0], |m, &v| if m > v { m } else { v })
}

/// `IQ3_XXS` super-blocks of `row`: 98 bytes per 256 values (`f16 d`, `qs[64]`, `aux32[8]` LE).
/// Matches `quantize_iq3_xxs` / `quantize_row_iq3_xxs_ref`.
pub fn quantize_iq3_xxs(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ3XXS;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 98];
    quantize_iq3_xxs_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq3_xxs_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ3XXS;
    let t = iq3_xxs_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = block_sigma2(blk);
        let (mut qs, mut aux32, mut scales, mut max_scale) = ([0u8; 64], [0u32; 8], [0.0f32; 8], 0.0f32);
        for ib32 in 0..8 {
            let xb = &blk[32 * ib32..32 * (ib32 + 1)];
            let qw_sub = qw.as_ref().map(|q| &q[256 * b + 32 * ib32..256 * b + 32 * (ib32 + 1)]);
            let (w, sw) = subblock_weights(xb, qw_sub, sigma2).map_err(|()| overflow_err(fmt, b))?;
            let (mut ax, mut s7) = ([0.0f32; 32], [0u8; 4]);
            for l in 0..4 {
                let (mut signs, mut parity) = (0u8, 0u32);
                for j in 0..8 {
                    let v = xb[8 * l + j];
                    if v < 0.0 { ax[8 * l + j] = -v; signs |= 1 << j; parity += 1; } else { ax[8 * l + j] = v; }
                }
                if parity & 1 != 0 {
                    let (mut best_j, mut best_cost) = (0usize, mul(xb[8 * l], mul(w[8 * l], xb[8 * l])));
                    for j in 1..8 {
                        let cost = mul(xb[8 * l + j], mul(w[8 * l + j], xb[8 * l + j]));
                        if cost < best_cost { (best_cost, best_j) = (cost, j); }
                    }
                    ax[8 * l + best_j] = -ax[8 * l + best_j];
                    signs ^= 1 << best_j;
                }
                s7[l] = signs & 0x7f;
            }
            let max = max_of_32(&ax);
            if max < IQ3_XXS_ZERO_EPS { continue; }
            let (mut scale, best_l) = search_subblock(t, &ax, &w, &sw, max, 15, true).map_err(|()| overflow_err(fmt, b))?;
            if scale < 0.0 {
                s7.iter_mut().for_each(|s| *s = (!*s) & 0x7f);
                scale = -scale;
            }
            for g in 0..8 {
                let c = [best_l[4 * g], best_l[4 * g + 1], best_l[4 * g + 2], best_l[4 * g + 3]];
                qs[8 * ib32 + g] = t.map[grid_key(c)] as u8;
            }
            aux32[ib32] = u32::from(s7[0]) | (u32::from(s7[1]) << 7) | (u32::from(s7[2]) << 14) | (u32::from(s7[3]) << 21);
            scales[ib32] = scale;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        if max_scale == 0.0 { out.extend([0u8; 98]); continue; }
        let d = div(max_scale, 31.0);
        let d16 = scale16(fmt, mul(d, IQ3_XXS_SCALE_MUL), b, "d")?;
        let id = div(1.0, d);
        for ib32 in 0..8 {
            aux32[ib32] |= (nearest_int(mul(fma(scales[ib32], id, -1.0), 0.5)).clamp(0, 15) as u32) << 28;
        }
        out.extend(d16.to_le_bytes());
        out.extend(qs);
        aux32.iter().for_each(|w| out.extend(w.to_le_bytes()));
    }
    Ok(())
}

/// `IQ3_S` super-blocks of `row`: 110 bytes per 256 values (`f16 d`, `qs[64]`, `qh[8]`, `signs[32]`,
/// `scales[4]`). Matches `quantize_iq3_s` / `quantize_row_iq3_s_ref`.
pub fn quantize_iq3_s(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ3S;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 110];
    quantize_iq3_s_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq3_s_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ3S;
    let t = iq3_s_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = block_sigma2(blk);
        let (mut qs, mut qh, mut signs_buf) = ([0u8; 64], [0u8; 8], [0u8; 32]);
        let (mut scales, mut max_scale, mut qs_off, mut signs_off) = ([0.0f32; 8], 0.0f32, 0usize, 0usize);
        for ib32 in 0..8 {
            let xb = &blk[32 * ib32..32 * (ib32 + 1)];
            let qw_sub = qw.as_ref().map(|q| &q[256 * b + 32 * ib32..256 * b + 32 * (ib32 + 1)]);
            let (w, sw) = subblock_weights(xb, qw_sub, sigma2).map_err(|()| overflow_err(fmt, b))?;
            let (mut ax, mut signs) = ([0.0f32; 32], [0u8; 4]);
            for l in 0..4 {
                for j in 0..8 {
                    let v = xb[8 * l + j];
                    if v < 0.0 { ax[8 * l + j] = -v; signs[l] |= 1 << j; } else { ax[8 * l + j] = v; }
                }
            }
            let max = max_of_32(&ax);
            if max == 0.0 { continue; }
            let (mut scale, best_l) = search_subblock(t, &ax, &w, &sw, max, 9, false).map_err(|()| overflow_err(fmt, b))?;
            if scale < 0.0 {
                signs.iter_mut().for_each(|s| *s = !*s);
                scale = -scale;
            }
            for g in 0..8 {
                let c = [best_l[4 * g], best_l[4 * g + 1], best_l[4 * g + 2], best_l[4 * g + 3]];
                let idx = t.map[grid_key(c)] as usize;
                qs[qs_off + g] = (idx & 0xff) as u8;
                qh[ib32] |= (((idx >> 8) & 1) as u8) << g;
            }
            signs_buf[signs_off..signs_off + 4].copy_from_slice(&signs);
            (qs_off, signs_off) = (qs_off + 8, signs_off + 4);
            scales[ib32] = scale;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        let (mut d16, mut sc_bytes) = (0u16, [0u8; 4]);
        if max_scale != 0.0 {
            let d = div(max_scale, 31.0);
            d16 = scale16(fmt, mul(d, IQ3_S_SCALE_MUL), b, "d")?;
            let id = div(1.0, d);
            for j in 0..4 {
                let ls0 = nearest_int(mul(fma(scales[2 * j], id, -1.0), 0.5)).clamp(0, 15) as u8;
                let ls1 = nearest_int(mul(fma(scales[2 * j + 1], id, -1.0), 0.5)).clamp(0, 15) as u8;
                sc_bytes[j] = ls0 | (ls1 << 4);
            }
        }
        out.extend(d16.to_le_bytes());
        out.extend(qs);
        out.extend(qh);
        out.extend(signs_buf);
        out.extend(sc_bytes);
    }
    Ok(())
}
