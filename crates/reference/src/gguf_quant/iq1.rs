//! GGUF encoders for `IQ1_S` and `IQ1_M`.
//!
//! Pinned in `docs/FP_CONTRACT_GGUF_QUANT_IQ1.md`; mirrors Homebrew `llama.cpp` 1.2.0 / `ggml`
//! 1.3.0 (`libggml-base.1.3.0.dylib`, AppleClang arm64) `quantize_iq1_s` and `quantize_iq1_m`.

use super::iq2_tables::{find_best_neighbour_iq1, grid_key8, iq1_tables};
use super::{OutBuf, nearest_int, prepare, prepare_weights, scale16};
use crate::gguf::GgufFormat;
use crate::ops::ieee::{add, div, fma, mul, sqrt, sub};

const IQ1_S_ZERO_EPS: f32 = 1e-12; // 0x2b8cbccc
const IQ1_M_ZERO_EPS: f32 = 1e-7; // 0x33d6bf95
const IQ1_S_SCALE_MUL: f32 = 1.125; // 1 + IQ1S_DELTA
const IQ1_M_SCALE_MUL: f32 = 1.1125; // 0x3f8e6666
const DELTA_POS: [f32; 3] = [-0.875, 0.125, 1.125];
const DELTA_NEG: [f32; 3] = [-1.125, -0.125, 0.875];
const QH_DELTA_FLAGS: [u8; 4] = [0x00, 0x80, 0x08, 0x88];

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
fn weighted_subblock<const N: usize>(xb: &[f32], qw_sub: &[f32], sigma2: f32) -> Result<[f32; N], ()> {
    let w: [f32; N] = std::array::from_fn(|j| mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2))));
    if w.iter().any(|v| v.is_nan()) { Err(()) } else { Ok(w) }
}

#[inline]
fn plain_subblock<const N: usize>(xb: &[f32]) -> Result<[f32; N], ()> {
    let w: [f32; N] = std::array::from_fn(|j| mul(xb[j], xb[j]));
    if w.iter().any(|v| v.is_nan()) { Err(()) } else { Ok(w) }
}

#[inline]
fn max_abs<const N: usize>(xb: &[f32]) -> f32 {
    xb[1..N].iter().fold(xb[0].abs(), |m, &v| {
        let a = v.abs();
        if m > a { m } else { a }
    })
}

#[inline]
fn cmp_pair(a: (f32, usize), b: (f32, usize)) -> i32 {
    if a.0 < b.0 { -1 } else if a.0 > b.0 { 1 } else { 0 }
}

#[inline]
fn med3(a: &[(f32, usize)], i: usize, j: usize, k: usize) -> usize {
    if cmp_pair(a[i], a[j]) < 0 {
        if cmp_pair(a[j], a[k]) < 0 { j } else if cmp_pair(a[i], a[k]) < 0 { k } else { i }
    } else if cmp_pair(a[j], a[k]) > 0 {
        j
    } else if cmp_pair(a[i], a[k]) < 0 {
        i
    } else {
        k
    }
}

#[inline]
fn vecswap(a: &mut [(f32, usize)], i: usize, j: usize, n: usize) {
    for k in 0..n {
        a.swap(i + k, j + k);
    }
}

fn partial_insertion_sort(a: &mut [(f32, usize)], limit: usize) -> bool {
    let mut swaps = 0usize;
    for pm in 1..a.len() {
        let mut pl = pm;
        while pl > 0 && cmp_pair(a[pl - 1], a[pl]) > 0 {
            a.swap(pl - 1, pl);
            swaps += 1;
            if swaps > limit {
                return false;
            }
            pl -= 1;
        }
    }
    true
}

/// Deterministic 3-way Bentley-McIlroy quicksort matching macOS `libsystem_c` `qsort`
/// (`_iq1_sort_helper`, cutoff `n < 8`, bounded insertion sort on `swap_cnt == 0` with
/// `limit = (n >> 2) + 1`), ensuring identical tie order on `N in {16, 32}` across all hosts.
fn darwin_qsort(mut a: &mut [(f32, usize)]) {
    loop {
        let n = a.len();
        if n < 8 {
            for pm in 1..n {
                let mut pl = pm;
                while pl > 0 && cmp_pair(a[pl - 1], a[pl]) > 0 {
                    a.swap(pl - 1, pl);
                    pl -= 1;
                }
            }
            return;
        }
        let pm = med3(a, 0, n / 2, n - 1);
        a.swap(0, pm);
        let (mut pa, mut pb, mut pc, mut pd) = (1isize, 1isize, (n - 1) as isize, (n - 1) as isize);
        let mut swap_cnt = false;
        loop {
            while pb <= pc {
                let r = cmp_pair(a[pb as usize], a[0]);
                if r > 0 {
                    break;
                }
                if r == 0 {
                    swap_cnt = true;
                    a.swap(pa as usize, pb as usize);
                    pa += 1;
                }
                pb += 1;
            }
            while pb <= pc {
                let r = cmp_pair(a[pc as usize], a[0]);
                if r < 0 {
                    break;
                }
                if r == 0 {
                    swap_cnt = true;
                    a.swap(pc as usize, pd as usize);
                    pd -= 1;
                }
                pc -= 1;
            }
            if pb > pc {
                break;
            }
            a.swap(pb as usize, pc as usize);
            swap_cnt = true;
            pb += 1;
            pc -= 1;
        }
        let (pa_u, pb_u, pc_u, pd_u) = (pa as usize, pb as usize, pc as usize, pd as usize);
        let r_left = pa_u.min(pb_u - pa_u);
        vecswap(a, 0, pb_u - r_left, r_left);
        let r_right = (pd_u - pc_u).min(n - 1 - pd_u);
        vecswap(a, pb_u, n - r_right, r_right);
        let r1 = pb_u - pa_u;
        let r2 = pd_u - pc_u;
        if !swap_cnt {
            let limit = (n >> 2) + 1;
            let ok1 = r1 <= 1 || partial_insertion_sort(&mut a[..r1], limit);
            let ok2 = r2 <= 1 || partial_insertion_sort(&mut a[n - r2..], limit);
            if ok1 && ok2 {
                return;
            }
            if !ok1 && r1 > 1 {
                darwin_qsort(&mut a[..r1]);
            }
            if !ok2 && r2 > 1 {
                a = &mut a[n - r2..];
                continue;
            }
            return;
        }
        if r1 > 1 {
            darwin_qsort(&mut a[..r1]);
        }
        if r2 > 1 {
            a = &mut a[n - r2..];
            continue;
        }
        return;
    }
}

/// Deterministic ascending sort of `(xb[j], j)` matching `libggml-base` `qsort` + `_iq1_sort_helper`.
#[inline]
fn sorted_pairs<const N: usize>(xb: &[f32]) -> [(f32, usize); N] {
    let mut pairs: [(f32, usize); N] = std::array::from_fn(|j| (xb[j], j));
    darwin_qsort(&mut pairs);
    pairs
}

/// `IQ1_S` super-blocks of `row`: 50 bytes per 256 values (`f16 d`, `qs[32]`, `qh[8]` LE `u16`).
/// Mirrors `quantize_iq1_s`. Fails closed when `weights` is `None`.
pub fn quantize_iq1_s(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ1S;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 50];
    quantize_iq1_s_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq1_s_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ1S;
    let Some(qw) = qw else {
        return Err(format!("{}: importance weights are required", fmt.name()));
    };
    let t = iq1_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = block_sigma2(blk);
        let (mut qs, mut qh) = ([0u8; 32], [0u16; 8]);
        let (mut scales, mut deltas, mut max_scale) = ([0.0f32; 8], [0i8; 8], 0.0f32);
        for ib32 in 0..8 {
            let xb = &blk[32 * ib32..32 * (ib32 + 1)];
            let qw_sub = &qw[256 * b + 32 * ib32..256 * b + 32 * (ib32 + 1)];
            let w = weighted_subblock::<32>(xb, qw_sub, sigma2).map_err(|()| overflow_err(fmt, b))?;
            if max_abs::<32>(xb) < IQ1_S_ZERO_EPS {
                scales[ib32] = 0.0;
                deltas[ib32] = 1;
                continue;
            }
            let sorted = sorted_pairs::<32>(xb);
            let (mut sum_w, mut sum_wx) = ([0.0f32; 33], [0.0f32; 33]);
            for k in 0..32 {
                let idx = sorted[k].1;
                sum_wx[k + 1] = fma(w[idx], xb[idx], sum_wx[k]);
                sum_w[k + 1] = add(sum_w[k], w[idx]);
            }
            let (total_w, total_wx) = (sum_w[32], sum_wx[32]);
            if total_w.is_nan() || total_wx.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            let (mut best, mut scale) = (-f32::MAX, 0.0f32);
            let (mut best_i1, mut best_i2, mut best_delta) = (-1i32, -1i32, 0i8);
            for i1 in 0..=32 {
                let (wx1, w1) = (sum_wx[i1], sum_w[i1]);
                let w1_p = mul(w1, -0.875);
                let w1_m = mul(w1, -1.125);
                for i2 in i1..=32 {
                    let wx_mid = sub(sum_wx[i2], wx1);
                    let wx_hi = sub(total_wx, sum_wx[i2]);
                    let w_mid = sub(sum_w[i2], w1);
                    let w_hi = sub(total_w, sum_w[i2]);
                    let sumlx_p = fma(wx_hi, 1.125, fma(wx1, -0.875, mul(wx_mid, 0.125)));
                    let suml2_p = fma(
                        mul(w_hi, 1.125),
                        1.125,
                        fma(w1_p, -0.875, mul(mul(w_mid, 0.125), 0.125)),
                    );
                    if sumlx_p.is_nan() || suml2_p.is_nan() {
                        return Err(overflow_err(fmt, b));
                    }
                    if suml2_p > 0.0 && mul(sumlx_p, sumlx_p) > mul(best, suml2_p) {
                        scale = div(sumlx_p, suml2_p);
                        best = mul(sumlx_p, scale);
                        (best_delta, best_i1, best_i2) = (1, i1 as i32, i2 as i32);
                    }
                    let sumlx_m = fma(wx_hi, 0.875, fma(wx1, -1.125, mul(wx_mid, -0.125)));
                    let suml2_m = fma(
                        mul(w_hi, 0.875),
                        0.875,
                        fma(w1_m, -1.125, mul(mul(w_mid, -0.125), -0.125)),
                    );
                    if sumlx_m.is_nan() || suml2_m.is_nan() {
                        return Err(overflow_err(fmt, b));
                    }
                    if suml2_m > 0.0 && mul(sumlx_m, sumlx_m) > mul(suml2_m, best) {
                        scale = div(sumlx_m, suml2_m);
                        best = mul(sumlx_m, scale);
                        (best_delta, best_i1, best_i2) = (-1, i1 as i32, i2 as i32);
                    }
                }
            }
            if best_i1 < 0 || best_i2 < 0 || best_delta == 0 {
                scales[ib32] = 0.0;
                deltas[ib32] = 1;
                continue;
            }
            let (i1, i2) = (best_i1 as usize, best_i2 as usize);
            let mut l = [0u8; 32];
            for item in &sorted[i1..i2] {
                l[item.1] = 1;
            }
            for item in &sorted[i2..32] {
                l[item.1] = 2;
            }
            if scale < 0.0 {
                l.iter_mut().for_each(|v| *v = 2 - *v);
                scale = -scale;
                best_delta = -best_delta;
            }
            let dv = if best_delta == 1 { &DELTA_POS } else { &DELTA_NEG };
            let (mut grid_idx, mut all_in_grid) = ([0u16; 4], true);
            for g in 0..4 {
                let c: [u8; 8] = std::array::from_fn(|j| l[8 * g + j]);
                let entry = t.map[grid_key8(c)];
                if entry >= 0 {
                    grid_idx[g] = entry as u16;
                } else {
                    all_in_grid = false;
                    let idx = find_best_neighbour_iq1(
                        t,
                        entry,
                        &xb[8 * g..8 * g + 8],
                        &w[8 * g..8 * g + 8],
                        scale,
                        dv,
                        &mut l[8 * g..8 * g + 8],
                    )
                    .ok_or_else(|| overflow_err(fmt, b))?;
                    grid_idx[g] = idx as u16;
                }
            }
            if !all_in_grid {
                let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
                for g in 0..4 {
                    let codes = t.grid[usize::from(grid_idx[g])];
                    for j in 0..8 {
                        let q = dv[usize::from((codes[j] - 1) >> 1)];
                        let wq = mul(w[8 * g + j], q);
                        sumlx = fma(wq, xb[8 * g + j], sumlx);
                        suml2 = fma(wq, q, suml2);
                    }
                }
                if sumlx.is_nan() || suml2.is_nan() {
                    return Err(overflow_err(fmt, b));
                }
                if suml2 > 0.0 && sumlx > 0.0 {
                    scale = div(sumlx, suml2);
                }
            }
            if scale < 0.0 || scale.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            for g in 0..4 {
                qs[4 * ib32 + g] = (grid_idx[g] & 0xff) as u8;
                qh[ib32] |= ((grid_idx[g] >> 8) & 7) << (3 * g);
            }
            scales[ib32] = scale;
            deltas[ib32] = best_delta;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        let mut d16 = 0u16;
        if max_scale != 0.0 {
            let d = div(max_scale, 15.0);
            d16 = scale16(fmt, mul(d, IQ1_S_SCALE_MUL), b, "d")?;
            let id = div(1.0, d);
            for ib32 in 0..8 {
                let ls = nearest_int(mul(fma(id, scales[ib32], -1.0), 0.5)).clamp(0, 7) as u16;
                let delta_bit = if deltas[ib32] == -1 { 8u16 } else { 0u16 };
                qh[ib32] |= (ls | delta_bit) << 12;
            }
        }
        out.extend(d16.to_le_bytes());
        out.extend(qs);
        qh.iter().for_each(|h| out.extend(h.to_le_bytes()));
    }
    Ok(())
}

/// `IQ1_M` super-blocks of `row`: 56 bytes per 256 values (`qs[32]`, `qh[16]`, `scales[8]`).
/// Mirrors `quantize_iq1_m` (accepts `weights = None`).
pub fn quantize_iq1_m(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ1M;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 56];
    quantize_iq1_m_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_iq1_m_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::IQ1M;
    let t = iq1_tables();
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = block_sigma2(blk);
        let (mut qs, mut qh, mut sc16) = ([0u8; 32], [0u8; 16], [0u16; 4]);
        let (mut scales, mut deltas, mut max_scale) = ([0.0f32; 16], [0u8; 16], 0.0f32);
        for ib16 in 0..16 {
            let xb = &blk[16 * ib16..16 * (ib16 + 1)];
            let w = match qw.as_ref() {
                Some(q) => weighted_subblock::<16>(xb, &q[256 * b + 16 * ib16..256 * b + 16 * (ib16 + 1)], sigma2)
                    .map_err(|()| overflow_err(fmt, b))?,
                None => plain_subblock::<16>(xb).map_err(|()| overflow_err(fmt, b))?,
            };
            if max_abs::<16>(xb) < IQ1_M_ZERO_EPS {
                scales[ib16] = 0.0;
                deltas[ib16] = 0;
                continue;
            }
            let sorted = sorted_pairs::<16>(xb);
            let (mut sum_w, mut sum_wx) = ([[0.0f32; 17]; 2], [[0.0f32; 17]; 2]);
            for k in 0..16 {
                let idx = sorted[k].1;
                let g = usize::from(idx >= 8);
                let other = 1 - g;
                sum_wx[g][k + 1] = fma(w[idx], xb[idx], sum_wx[g][k]);
                sum_wx[other][k + 1] = sum_wx[other][k];
                sum_w[g][k + 1] = add(w[idx], sum_w[g][k]);
                sum_w[other][k + 1] = sum_w[other][k];
            }
            let twx = [sum_wx[0][16], sum_wx[1][16]];
            let tw = [sum_w[0][16], sum_w[1][16]];
            if twx[0].is_nan() || twx[1].is_nan() || tw[0].is_nan() || tw[1].is_nan() {
                return Err(overflow_err(fmt, b));
            }
            let (mut best, mut scale) = (-f32::MAX, 0.0f32);
            let (mut best_i1, mut best_i2, mut best_delta) = (-1i32, -1i32, -1i32);
            for i1 in 0..=16 {
                for i2 in i1..=16 {
                    let (mut lx_p, mut lx_m) = ([0.0f32; 2], [0.0f32; 2]);
                    let (mut l2_p, mut l2_m) = ([0.0f32; 2], [0.0f32; 2]);
                    for g in 0..2 {
                        let s_wx = add(sum_wx[g][i1], sum_wx[g][i2]);
                        lx_p[g] = fma(twx[g], 1.125, -s_wx);
                        lx_m[g] = fma(twx[g], 0.875, -s_wx);
                        let (w1, w2) = (sum_w[g][i1], sum_w[g][i2]);
                        l2_p[g] = fma(w2, -1.25, fma(mul(tw[g], 1.125), 1.125, mul(w1, 0.75)));
                        l2_m[g] = fma(w2, -0.75, fma(mul(tw[g], 0.875), 0.875, mul(w1, 1.25)));
                    }
                    let lx = [
                        add(lx_p[0], lx_p[1]),
                        add(lx_p[0], lx_m[1]),
                        add(lx_p[1], lx_m[0]),
                        add(lx_m[1], lx_m[0]),
                    ];
                    let l2 = [
                        add(l2_p[0], l2_p[1]),
                        add(l2_p[0], l2_m[1]),
                        add(l2_p[1], l2_m[0]),
                        add(l2_m[1], l2_m[0]),
                    ];
                    for m in 0..4 {
                        if lx[m].is_nan() || l2[m].is_nan() {
                            return Err(overflow_err(fmt, b));
                        }
                        if l2[m] > 0.0 && mul(lx[m], lx[m]) > mul(best, l2[m]) {
                            scale = div(lx[m], l2[m]);
                            best = mul(lx[m], scale);
                            (best_delta, best_i1, best_i2) = (m as i32, i1 as i32, i2 as i32);
                        }
                    }
                }
            }
            if best_i1 < 0 || best_i2 < 0 || best_delta < 0 {
                scales[ib16] = 0.0;
                deltas[ib16] = 0;
                continue;
            }
            let (i1, i2) = (best_i1 as usize, best_i2 as usize);
            let mut l = [0u8; 16];
            for item in &sorted[i1..i2] {
                l[item.1] = 1;
            }
            for item in &sorted[i2..16] {
                l[item.1] = 2;
            }
            if scale < 0.0 {
                l.iter_mut().for_each(|v| *v = 2 - *v);
                scale = -scale;
                best_delta ^= 3;
            }
            let dv0 = if best_delta < 2 { &DELTA_POS } else { &DELTA_NEG };
            let dv1 = if best_delta & 1 == 0 { &DELTA_POS } else { &DELTA_NEG };
            let (mut grid_idx, mut all_in_grid) = ([0u16; 2], true);
            for g in 0..2 {
                let dv = if g == 0 { dv0 } else { dv1 };
                let c: [u8; 8] = std::array::from_fn(|j| l[8 * g + j]);
                let entry = t.map[grid_key8(c)];
                if entry >= 0 {
                    grid_idx[g] = entry as u16;
                } else {
                    all_in_grid = false;
                    let idx = find_best_neighbour_iq1(
                        t,
                        entry,
                        &xb[8 * g..8 * g + 8],
                        &w[8 * g..8 * g + 8],
                        scale,
                        dv,
                        &mut l[8 * g..8 * g + 8],
                    )
                    .ok_or_else(|| overflow_err(fmt, b))?;
                    grid_idx[g] = idx as u16;
                }
            }
            if !all_in_grid {
                let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
                for g in 0..2 {
                    let dv = if g == 0 { dv0 } else { dv1 };
                    let codes = t.grid[usize::from(grid_idx[g])];
                    for j in 0..8 {
                        let q = dv[usize::from((codes[j] - 1) >> 1)];
                        let wq = mul(w[8 * g + j], q);
                        sumlx = fma(wq, xb[8 * g + j], sumlx);
                        suml2 = fma(wq, q, suml2);
                    }
                }
                if sumlx.is_nan() || suml2.is_nan() {
                    return Err(overflow_err(fmt, b));
                }
                if suml2 > 0.0 && sumlx > 0.0 {
                    scale = div(sumlx, suml2);
                }
            }
            if scale < 0.0 || scale.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            qs[2 * ib16] = (grid_idx[0] & 0xff) as u8;
            qs[2 * ib16 + 1] = (grid_idx[1] & 0xff) as u8;
            qh[ib16] = ((grid_idx[0] >> 8) as u8) | (((grid_idx[1] >> 4) & 0xf0) as u8);
            scales[ib16] = scale;
            deltas[ib16] = best_delta as u8;
            max_scale = if max_scale > scale { max_scale } else { scale };
        }
        if max_scale != 0.0 {
            let d = div(max_scale, 15.0);
            let id = div(1.0, d);
            let (mut sumqx, mut sumq2) = (0.0f32, 0.0f32);
            for ib16 in 0..16 {
                let ls = nearest_int(mul(fma(id, scales[ib16], -1.0), 0.5)).clamp(0, 7) as u16;
                sc16[ib16 / 4] |= ls << (3 * (ib16 % 4));
                qh[ib16] |= QH_DELTA_FLAGS[usize::from(deltas[ib16])];
                let xb = &blk[16 * ib16..16 * (ib16 + 1)];
                let w = match qw.as_ref() {
                    Some(q) => weighted_subblock::<16>(xb, &q[256 * b + 16 * ib16..256 * b + 16 * (ib16 + 1)], sigma2)
                        .map_err(|()| overflow_err(fmt, b))?,
                    None => plain_subblock::<16>(xb).map_err(|()| overflow_err(fmt, b))?,
                };
                let dl = (2 * ls + 1) as f32;
                let h = usize::from(qh[ib16]);
                for g in 0..2 {
                    let g_idx = usize::from(qs[2 * ib16 + g]) | ((h << (8 - 4 * g)) & 0x700);
                    let dv = if (g == 0 && deltas[ib16] < 2) || (g == 1 && deltas[ib16] & 1 == 0) {
                        &DELTA_POS
                    } else {
                        &DELTA_NEG
                    };
                    let codes = t.grid[g_idx];
                    for j in 0..8 {
                        let q = mul(dv[usize::from((codes[j] - 1) >> 1)], dl);
                        let wq = mul(w[8 * g + j], q);
                        sumqx = fma(wq, xb[8 * g + j], sumqx);
                        sumq2 = fma(wq, q, sumq2);
                    }
                }
            }
            if sumqx.is_nan() || sumq2.is_nan() {
                return Err(overflow_err(fmt, b));
            }
            let d_final = if sumq2 > 0.0 { div(sumqx, sumq2) } else { d };
            let d16 = scale16(fmt, mul(d_final, IQ1_M_SCALE_MUL), b, "d")?;
            sc16[0] |= (d16 << 12) & 0xf000;
            sc16[1] |= (d16 << 8) & 0xf000;
            sc16[2] |= (d16 << 4) & 0xf000;
            sc16[3] |= d16 & 0xf000;
        }
        out.extend(qs);
        out.extend(qh);
        sc16.iter().for_each(|s| out.extend(s.to_le_bytes()));
    }
    Ok(())
}
