//! Lazy `OnceLock` E8-lattice lookup and nearest-neighbour tables for `IQ2_*` and `IQ1_*`,
//! derived directly from the pinned decoder grids in `crate::gguf` (zero duplicate grids).
//!
//! Pinned in `docs/FP_CONTRACT_GGUF_QUANT_IQ2.md` and `docs/FP_CONTRACT_GGUF_QUANT_IQ1.md`;
//! mirrors `libggml-base` `iq2xs_init_impl`, `iq2_find_best_neighbour`, and
//! `iq1_find_best_neighbour2`.

use crate::gguf::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
use crate::ops::ieee::{fma, mul};
use std::sync::OnceLock;

/// Maximum 2-bit-packed 8-element key (`c_j in {0, 1, 2}`): `0xaaaa` = 43690.
const MAP_LEN: usize = 0xaaaa + 1;
/// Number of reachable base-3 keys (`3^8 = 6561`).
const BASE3_KEYS: usize = 6561;

pub(super) struct Iq2Tables {
    pub(super) grid: Vec<[u8; 8]>,
    pub(super) map: Vec<i32>,
    pub(super) neighbours: Vec<u16>,
}

#[inline]
pub(super) fn grid_key8(c: [u8; 8]) -> usize {
    usize::from(c[0])
        | (usize::from(c[1]) << 2)
        | (usize::from(c[2]) << 4)
        | (usize::from(c[3]) << 6)
        | (usize::from(c[4]) << 8)
        | (usize::from(c[5]) << 10)
        | (usize::from(c[6]) << 12)
        | (usize::from(c[7]) << 14)
}

impl Iq2Tables {
    /// Build lookup and neighbour tables from 8-element code vectors (`c[j] in {0, 1, 2}`),
    /// storing odd grid magnitudes `2 * c[j] + 1` in `{1, 3, 5}` and keeping the first `max_tiers`
    /// distinct squared-distance tiers for every off-grid base-3 key.
    pub(super) fn from_codes(codes: Vec<[u8; 8]>, max_tiers: usize) -> Self {
        let grid: Vec<[u8; 8]> = codes.iter().map(|c| std::array::from_fn(|j| 2 * c[j] + 1)).collect();
        let mut map = vec![-1i32; MAP_LEN];
        for (idx, c) in codes.iter().enumerate() {
            map[grid_key8(*c)] = idx as i32;
        }
        let mut neighbours = Vec::new();
        let mut ranked: Vec<(u32, u16)> = Vec::with_capacity(grid.len());
        for n in 0..BASE3_KEYS {
            let mut rem = n;
            let mut c = [0u8; 8];
            for digit in &mut c {
                *digit = (rem % 3) as u8;
                rem /= 3;
            }
            let key = grid_key8(c);
            if map[key] >= 0 {
                continue;
            }
            let target: [i32; 8] = std::array::from_fn(|j| i32::from(2 * c[j] + 1));
            ranked.clear();
            for (idx, g) in grid.iter().enumerate() {
                let d2: u32 = (0..8).map(|j| (i32::from(g[j]) - target[j]).unsigned_abs().pow(2)).sum();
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
            map[key] = !(neighbours.len() as i32);
            neighbours.push(count as u16);
            neighbours.extend(ranked[..count].iter().map(|&(_, idx)| idx));
        }
        Self { grid, map, neighbours }
    }

    fn from_iq2_grid(raw: &[u64], max_tiers: usize) -> Self {
        // Each byte in `{0x08, 0x19, 0x2b}` maps via `b >> 4` to `{0, 1, 2}`.
        let codes: Vec<[u8; 8]> = raw
            .iter()
            .map(|&w| std::array::from_fn(|j| (((w >> (8 * j)) & 0xff) >> 4) as u8))
            .collect();
        Self::from_codes(codes, max_tiers)
    }
}

pub(super) fn iq2_xxs_tables() -> &'static Iq2Tables {
    static TABLES: OnceLock<Iq2Tables> = OnceLock::new();
    TABLES.get_or_init(|| Iq2Tables::from_iq2_grid(&IQ2XXS_GRID, 2))
}

pub(super) fn iq2_xs_tables() -> &'static Iq2Tables {
    static TABLES: OnceLock<Iq2Tables> = OnceLock::new();
    TABLES.get_or_init(|| Iq2Tables::from_iq2_grid(&IQ2XS_GRID, 2))
}

pub(super) fn iq2_s_tables() -> &'static Iq2Tables {
    static TABLES: OnceLock<Iq2Tables> = OnceLock::new();
    TABLES.get_or_init(|| Iq2Tables::from_iq2_grid(&IQ2S_GRID, 1))
}

pub(super) fn iq1_tables() -> &'static Iq2Tables {
    static TABLES: OnceLock<Iq2Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let codes: Vec<[u8; 8]> = IQ1S_GRID
            .iter()
            .map(|&w| std::array::from_fn(|j| ((w >> (2 * j)) & 3) as u8))
            .collect();
        Iq2Tables::from_codes(codes, 3)
    })
}

/// `libggml-base` `iq1_find_best_neighbour2`: picks the nearest on-grid candidate in `t.neighbours`
/// under weighted squared error `sum_{j=0..8} w[j] * (scale * delta_vals[c[j]] - x[j])^2` with
/// fused `fnmsub` + `fmul` + `fmadd`. Returns `None` if all candidates overflow/NaN.
#[inline]
pub(super) fn find_best_neighbour_iq1(
    t: &Iq2Tables,
    neg_entry: i32,
    x8: &[f32],
    w8: &[f32],
    scale: f32,
    delta_vals: &[f32; 3],
    out: &mut [u8],
) -> Option<usize> {
    let pos = (!neg_entry) as usize;
    let count = usize::from(t.neighbours[pos]);
    let (mut best_d, mut best_idx) = (f32::MAX, None);
    for &idx_u16 in &t.neighbours[pos + 1..pos + 1 + count] {
        let idx = usize::from(idx_u16);
        let g = t.grid[idx];
        let mut d = 0.0f32;
        for j in 0..8 {
            let q = delta_vals[usize::from((g[j] - 1) >> 1)];
            let diff = fma(scale, q, -x8[j]);
            d = fma(mul(w8[j], diff), diff, d);
        }
        if d < best_d {
            (best_d, best_idx) = (d, Some(idx));
        }
    }
    let idx = best_idx?;
    for (o, &g) in out[..8].iter_mut().zip(&t.grid[idx]) {
        *o = (g - 1) >> 1;
    }
    Some(idx)
}

/// `libggml-base` `iq2_find_best_neighbour`: picks the nearest on-grid candidate in `t.neighbours`
/// under weighted squared error `sum_{j=0..8} sw[j] * (scale * g[j] - x[j])^2` with fused
/// `fnmsub` + `fmul` + `fmadd`. Returns `None` if all candidates overflow/NaN.
#[inline]
pub(super) fn find_best_neighbour(
    t: &Iq2Tables,
    neg_entry: i32,
    x8: &[f32],
    sw8: &[f32],
    scale: f32,
    out: &mut [u8],
) -> Option<usize> {
    let pos = (!neg_entry) as usize;
    let count = usize::from(t.neighbours[pos]);
    let (mut best_d, mut best_idx) = (f32::MAX, None);
    for &idx_u16 in &t.neighbours[pos + 1..pos + 1 + count] {
        let idx = usize::from(idx_u16);
        let g = t.grid[idx];
        let mut d = 0.0f32;
        for j in 0..8 {
            let diff = fma(scale, f32::from(g[j]), -x8[j]);
            d = fma(mul(sw8[j], diff), diff, d);
        }
        if d < best_d {
            (best_d, best_idx) = (d, Some(idx));
        }
    }
    let idx = best_idx?;
    for (o, &g) in out[..8].iter_mut().zip(&t.grid[idx]) {
        *o = (g - 1) >> 1;
    }
    Some(idx)
}
