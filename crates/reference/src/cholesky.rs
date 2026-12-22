//! Zero-`unsafe` T0 host `f64` packed-tile Cholesky & multi-RHS Delta-Ridge solver
//! (`docs/FP_CONTRACT_PRUNE.md` §5.3).
//!
//! Guarantees `0-ULP` bit-identity (`.to_bits()`) across all `n_threads >= 1`, `R_BLK in 1..=32`,
//! and arbitrary `n >= 1` (including ragged tail tiles such as `n = 131 = 2 * 64 + 3`):
//! - Uses only plain IEEE-754 `f64` `+`, `-`, `*`, `/` and caller-supplied `sqrt_fn`
//!   ([`crate::ops::sqrt_f64`]) with **in-place running subtraction** (separate `*` then `-`,
//!   zero FMA).
//! - Explicit 4-column unrolled [`update_trailing_tile_t0`] emits 2-wide AArch64 `f64` NEON
//!   (`fmul.2d` + `fsub.2d`, zero `fmla`/`fmadd`/`fnmsub`) with a scalar `c < c_lim` tail that
//!   leaves ragged-tail padding and upper-triangle slots untouched at `+0.0_f64`.
//! - Hoisted descending-`(bi, r2)` / unit-stride `r` backward substitution in
//!   [`PackedTileCholesky::solve_row_block_t0`] cuts `L`-tile DRAM traffic by up to `32x` while
//!   matching the 5-line scalar backward reference bit-for-bit.

#![forbid(unsafe_code)]

use std::fmt;
use std::thread;

/// Tile dimension: `64 * 64 * 8 B = 32 KiB` per tile (L1D-resident on Apple M-series P-cores).
pub const NB: usize = 64;

/// Default multi-RHS row block size for [`PackedTileCholesky::solve_rhs_rows_in_place_t0`].
pub const DEFAULT_R_BLK: usize = 32;

/// Maximum valid row block size for [`PackedTileCholesky::solve_rhs_rows_in_place_with_rblk_t0`].
pub const MAX_R_BLK: usize = 32;

/// Typed T0 Cholesky / Delta-Ridge solver error.
#[derive(Debug, Clone, PartialEq)]
pub enum CholeskyError {
    DimensionMismatch,
    InvalidDamping { lambda_0: f64, trace: f64 },
    NotPositiveDefinite { index: usize, diag: f64 },
}

impl fmt::Display for CholeskyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CholeskyError::DimensionMismatch => write!(f, "Cholesky dimension mismatch"),
            CholeskyError::InvalidDamping { lambda_0, trace } => {
                write!(f, "Cholesky invalid relative damping (lambda_0={lambda_0:e}, trace={trace:e})")
            }
            CholeskyError::NotPositiveDefinite { index, diag } => {
                write!(f, "Cholesky NotPositiveDefinite at pivot {index} (diag={diag:e})")
            }
        }
    }
}

impl std::error::Error for CholeskyError {}

/// Packed lower-triangular `NB x NB` tile matrix (`bi >= bj`, column-panel major order).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedTileCholesky {
    n: usize,
    nt: usize,
    tiles: Vec<[f64; NB * NB]>,
    coords: Vec<(usize, usize)>,
}

impl PackedTileCholesky {
    /// Allocate a zero-initialized (`+0.0_f64`) packed lower-triangular `n x n` tile matrix.
    pub fn new_zeroed(n: usize) -> Self {
        let nt = if n == 0 { 0 } else { n.div_ceil(NB) };
        let num_tiles = nt * (nt + 1) / 2;
        let mut coords = Vec::with_capacity(num_tiles);
        for bj in 0..nt {
            for bi in bj..nt {
                coords.push((bi, bj));
            }
        }
        Self {
            n,
            nt,
            tiles: vec![[0.0_f64; NB * NB]; num_tiles],
            coords,
        }
    }

    /// Logical matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of `NB = 64` tile blocks along each axis (`ceil(n / NB)`).
    #[inline]
    pub fn num_tile_blocks(&self) -> usize {
        self.nt
    }

    /// Raw packed lower-triangular tiles in column-panel major order.
    #[inline]
    pub fn raw_tiles(&self) -> &[[f64; NB * NB]] {
        &self.tiles
    }

    #[inline]
    fn tile_index(&self, bi: usize, bj: usize) -> usize {
        assert!(
            bj <= bi && bi < self.nt,
            "PackedTileCholesky::tile({bi}, {bj}) out of lower-tri bounds (nt={})",
            self.nt
        );
        bj * self.nt - (bj * bj.saturating_sub(1)) / 2 + (bi - bj)
    }

    /// Shared reference to lower-triangular tile `(bi, bj)` (`bi >= bj`).
    #[inline]
    pub fn tile(&self, bi: usize, bj: usize) -> &[f64; NB * NB] {
        let idx = self.tile_index(bi, bj);
        &self.tiles[idx]
    }

    /// Mutable reference to lower-triangular tile `(bi, bj)` (`bi >= bj`).
    #[inline]
    pub fn tile_mut(&mut self, bi: usize, bj: usize) -> &mut [f64; NB * NB] {
        let idx = self.tile_index(bi, bj);
        &mut self.tiles[idx]
    }

    /// Compute ascending diagonal trace `tr = sum_{k=0..n} G[k, k]` from `+0.0_f64`, validate
    /// `lambda_0` and `tr`, add `lambda_eff = lambda_0 * (tr / (n as f64))` to every active
    /// diagonal entry `0..n`, and return `lambda_eff`.
    pub fn apply_relative_damping_t0(&mut self, lambda_0: f64) -> Result<f64, CholeskyError> {
        if self.n == 0 {
            return Err(CholeskyError::DimensionMismatch);
        }
        let mut tr = 0.0_f64;
        for b in 0..self.nt {
            let kb = (self.n - b * NB).min(NB);
            let tile = self.tile(b, b);
            for r in 0..kb {
                tr += tile[r * NB + r];
            }
        }
        if !lambda_0.is_finite() || lambda_0 <= 0.0 || !tr.is_finite() || tr <= 0.0 {
            return Err(CholeskyError::InvalidDamping { lambda_0, trace: tr });
        }
        let mean_diag = tr / (self.n as f64);
        let lambda_eff = lambda_0 * mean_diag;
        if !lambda_eff.is_finite() || lambda_eff <= 0.0 {
            return Err(CholeskyError::InvalidDamping { lambda_0, trace: tr });
        }
        for b in 0..self.nt {
            let kb = (self.n - b * NB).min(NB);
            let tile = self.tile_mut(b, b);
            for r in 0..kb {
                tile[r * NB + r] += lambda_eff;
            }
        }
        Ok(lambda_eff)
    }

    /// Right-looking blocked T0 Cholesky factorization `A = L L^T` in-place, parallelizing panel
    /// TRSM and trailing rank-`NB` tile updates across `n_threads` via `std::thread::scope` +
    /// `split_at_mut` (`0-ULP` bit-identical across all `n_threads >= 1`).
    pub fn factorize_t0(
        &mut self,
        n_threads: usize,
        sqrt_fn: fn(f64) -> f64,
    ) -> Result<(), CholeskyError> {
        if self.n == 0 {
            return Err(CholeskyError::DimensionMismatch);
        }
        let workers = n_threads.max(1);
        for k in 0..self.nt {
            let kb = (self.n - k * NB).min(NB);
            let panel_start = self.tile_index(k, k);
            let sub_count = self.nt - k - 1;
            let panel_end = panel_start + 1 + sub_count;

            potrf_tile_t0(&mut self.tiles[panel_start], kb, k * NB, sqrt_fn)?;

            if sub_count > 0 {
                let (up_to_diag, after_diag) = self.tiles.split_at_mut(panel_start + 1);
                let diag_tile = &up_to_diag[panel_start];
                let (sub_panel, _trailing) = after_diag.split_at_mut(sub_count);
                let eff_w = workers.min(sub_count);
                if eff_w <= 1 {
                    for (off, dst) in sub_panel.iter_mut().enumerate() {
                        let bi = k + 1 + off;
                        let ib = (self.n - bi * NB).min(NB);
                        trsm_panel_tile_t0(dst, diag_tile, ib, kb);
                    }
                } else {
                    let chunk = sub_count.div_ceil(eff_w);
                    let n_dim = self.n;
                    thread::scope(|s| {
                        let mut rem = sub_panel;
                        let mut base_off = 0usize;
                        while !rem.is_empty() {
                            let take = chunk.min(rem.len());
                            let (mine, rest) = rem.split_at_mut(take);
                            let my_base = base_off;
                            s.spawn(move || {
                                for (idx, dst) in mine.iter_mut().enumerate() {
                                    let bi = k + 1 + my_base + idx;
                                    let ib = (n_dim - bi * NB).min(NB);
                                    trsm_panel_tile_t0(dst, diag_tile, ib, kb);
                                }
                            });
                            rem = rest;
                            base_off += take;
                        }
                    });
                }
            }

            let trailing_count = self.tiles.len() - panel_end;
            if trailing_count > 0 {
                let (up_to_panel, trailing) = self.tiles.split_at_mut(panel_end);
                let panel_k = &up_to_panel[panel_start..panel_end];
                let trailing_coords = &self.coords[panel_end..];
                let eff_w = workers.min(trailing_count);
                if eff_w <= 1 {
                    for (dst, &(bi, bj)) in trailing.iter_mut().zip(trailing_coords) {
                        let ib = (self.n - bi * NB).min(NB);
                        let jb = (self.n - bj * NB).min(NB);
                        update_trailing_tile_t0(
                            dst,
                            &panel_k[bi - k],
                            &panel_k[bj - k],
                            ib,
                            jb,
                            kb,
                            bi == bj,
                        );
                    }
                } else {
                    let chunk = trailing_count.div_ceil(eff_w);
                    let n_dim = self.n;
                    thread::scope(|s| {
                        let mut rem = trailing;
                        let mut rem_coords = trailing_coords;
                        while !rem.is_empty() {
                            let take = chunk.min(rem.len());
                            let (mine, rest) = rem.split_at_mut(take);
                            let (my_coords, rest_coords) = rem_coords.split_at(take);
                            s.spawn(move || {
                                for (dst, &(bi, bj)) in mine.iter_mut().zip(my_coords) {
                                    let ib = (n_dim - bi * NB).min(NB);
                                    let jb = (n_dim - bj * NB).min(NB);
                                    update_trailing_tile_t0(
                                        dst,
                                        &panel_k[bi - k],
                                        &panel_k[bj - k],
                                        ib,
                                        jb,
                                        kb,
                                        bi == bj,
                                    );
                                }
                            });
                            rem = rest;
                            rem_coords = rest_coords;
                        }
                    });
                }
            }
        }
        Ok(())
    }

    /// Solve `A X^T = RHS^T` (`(L L^T) x_m = b_m` for each row `m in 0..n_rhs_rows`) directly
    /// in-place on row-major `rhs_row_major` (`[n_rhs_rows, n]`) using `R_BLK = 32`.
    pub fn solve_rhs_rows_in_place_t0(
        &self,
        rhs_row_major: &mut [f64],
        n_rhs_rows: usize,
        n_threads: usize,
    ) -> Result<(), CholeskyError> {
        self.solve_rhs_rows_in_place_with_rblk_t0(
            rhs_row_major,
            n_rhs_rows,
            n_threads,
            DEFAULT_R_BLK,
        )
    }

    /// As [`Self::solve_rhs_rows_in_place_t0`] with an explicit row block size `r_blk in 1..=32`
    /// (`0-ULP` bit-identical across all `r_blk in 1..=32` and `n_threads >= 1`).
    pub fn solve_rhs_rows_in_place_with_rblk_t0(
        &self,
        rhs_row_major: &mut [f64],
        n_rhs_rows: usize,
        n_threads: usize,
        r_blk: usize,
    ) -> Result<(), CholeskyError> {
        if self.n == 0 || r_blk == 0 || r_blk > MAX_R_BLK {
            return Err(CholeskyError::DimensionMismatch);
        }
        if n_rhs_rows.checked_mul(self.n) != Some(rhs_row_major.len()) {
            return Err(CholeskyError::DimensionMismatch);
        }
        if n_rhs_rows == 0 {
            return Ok(());
        }
        let eff_threads = n_threads.max(1).min(n_rhs_rows);
        if eff_threads <= 1 {
            let mut r0 = 0usize;
            while r0 < n_rhs_rows {
                let m = (n_rhs_rows - r0).min(r_blk);
                self.solve_row_block_t0(&mut rhs_row_major[r0 * self.n..(r0 + m) * self.n], m)?;
                r0 += m;
            }
            return Ok(());
        }

        let rows_per_worker = n_rhs_rows.div_ceil(eff_threads);
        thread::scope(|s| -> Result<(), CholeskyError> {
            let mut handles = Vec::with_capacity(eff_threads);
            let mut rem = rhs_row_major;
            let mut rem_rows = n_rhs_rows;
            while rem_rows > 0 {
                let take_rows = rows_per_worker.min(rem_rows);
                let (mine, rest) = rem.split_at_mut(take_rows * self.n);
                handles.push(s.spawn(move || -> Result<(), CholeskyError> {
                    let mut r0 = 0usize;
                    while r0 < take_rows {
                        let m = (take_rows - r0).min(r_blk);
                        self.solve_row_block_t0(&mut mine[r0 * self.n..(r0 + m) * self.n], m)?;
                        r0 += m;
                    }
                    Ok(())
                }));
                rem = rest;
                rem_rows -= take_rows;
            }
            let mut first_err = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(CholeskyError::DimensionMismatch);
                        }
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    }

    /// Solve `m` (`1 <= m <= 32`) contiguous `[m, n]` RHS rows in-place via Ruling #11 running
    /// subtraction: ascending-`p` forward TRSM followed by hoisted descending-`(bi, r2)` /
    /// unit-stride `r` backward TRSM (`0-ULP` identical to the 5-line scalar reference).
    pub fn solve_row_block_t0(&self, rows: &mut [f64], m: usize) -> Result<(), CholeskyError> {
        let n = self.n;
        if n == 0 || m == 0 || m > MAX_R_BLK || m.checked_mul(n) != Some(rows.len()) {
            return Err(CholeskyError::DimensionMismatch);
        }

        // 1. Forward TRSM (`L z = b`): strictly ascending global `p = 0..i`.
        for bi in 0..self.nt {
            let ib = (n - bi * NB).min(NB);
            for bj in 0..bi {
                let tile = self.tile(bi, bj);
                for row in 0..m {
                    let row_slice = &mut rows[row * n..(row + 1) * n];
                    for r in 0..ib {
                        let mut s = row_slice[bi * NB + r];
                        let l_row = &tile[r * NB..r * NB + NB];
                        let z_blk = &row_slice[bj * NB..bj * NB + NB];
                        for c in 0..NB {
                            s -= l_row[c] * z_blk[c];
                        }
                        row_slice[bi * NB + r] = s;
                    }
                }
            }
            let diag_tile = self.tile(bi, bi);
            for row in 0..m {
                let row_slice = &mut rows[row * n..(row + 1) * n];
                for r in 0..ib {
                    let mut s = row_slice[bi * NB + r];
                    let l_row = &diag_tile[r * NB..r * NB + r];
                    for c in 0..r {
                        s -= l_row[c] * row_slice[bi * NB + c];
                    }
                    row_slice[bi * NB + r] = s / diag_tile[r * NB + r];
                }
            }
        }

        // 2. Backward TRSM (`L^T x = z`): strictly descending global `p = (n - 1)..=(i + 1)`,
        //    with `bi` hoisted outside `row` so each `32 KiB` L tile is read once per `m` rows.
        for k in (0..self.nt).rev() {
            let kb = (n - k * NB).min(NB);
            for bi in ((k + 1)..self.nt).rev() {
                let rb = (n - bi * NB).min(NB);
                let tile = self.tile(bi, k);
                for row in 0..m {
                    let row_slice = &mut rows[row * n..(row + 1) * n];
                    for r2 in (0..rb).rev() {
                        let x_p = row_slice[bi * NB + r2];
                        let l_row = &tile[r2 * NB..r2 * NB + kb];
                        let target = &mut row_slice[k * NB..k * NB + kb];
                        let mut r = 0usize;
                        while r + 4 <= kb {
                            target[r] -= l_row[r] * x_p;
                            target[r + 1] -= l_row[r + 1] * x_p;
                            target[r + 2] -= l_row[r + 2] * x_p;
                            target[r + 3] -= l_row[r + 3] * x_p;
                            r += 4;
                        }
                        while r < kb {
                            target[r] -= l_row[r] * x_p;
                            r += 1;
                        }
                    }
                }
            }
            let diag_tile = self.tile(k, k);
            for row in 0..m {
                let row_slice = &mut rows[row * n..(row + 1) * n];
                let target = &mut row_slice[k * NB..k * NB + kb];
                for r in (0..kb).rev() {
                    let mut s = target[r];
                    for r2 in ((r + 1)..kb).rev() {
                        s -= diag_tile[r2 * NB + r] * target[r2];
                    }
                    target[r] = s / diag_tile[r * NB + r];
                }
            }
        }
        Ok(())
    }
}

fn potrf_tile_t0(
    tile: &mut [f64; NB * NB],
    kb: usize,
    global_offset: usize,
    sqrt_fn: fn(f64) -> f64,
) -> Result<(), CholeskyError> {
    for c in 0..kb {
        let mut diag = tile[c * NB + c];
        for p in 0..c {
            let v = tile[c * NB + p];
            diag -= v * v;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(CholeskyError::NotPositiveDefinite {
                index: global_offset + c,
                diag,
            });
        }
        let l_cc = sqrt_fn(diag);
        if !l_cc.is_finite() || l_cc <= 0.0 {
            return Err(CholeskyError::NotPositiveDefinite {
                index: global_offset + c,
                diag,
            });
        }
        tile[c * NB + c] = l_cc;
        for r in (c + 1)..kb {
            let mut s = tile[r * NB + c];
            for p in 0..c {
                s -= tile[r * NB + p] * tile[c * NB + p];
            }
            tile[r * NB + c] = s / l_cc;
        }
    }
    Ok(())
}

fn trsm_panel_tile_t0(
    panel_tile: &mut [f64; NB * NB],
    diag_tile: &[f64; NB * NB],
    ib: usize,
    kb: usize,
) {
    for r in 0..ib {
        for c in 0..kb {
            let mut s = panel_tile[r * NB + c];
            let row_i = &panel_tile[r * NB..r * NB + c];
            let row_c = &diag_tile[c * NB..c * NB + c];
            for p in 0..c {
                s -= row_i[p] * row_c[p];
            }
            panel_tile[r * NB + c] = s / diag_tile[c * NB + c];
        }
    }
}

/// Rank-`kb` trailing tile update `dst[r, c] -= sum_{p=0..kb} l_ik[r, p] * l_jk[c, p]` using an
/// explicit 4-column inner unroll (`acc0..acc3`, strictly ascending `p`, separate `*` then `-`,
/// zero FMA) and a scalar `c < c_lim` tail leaving upper-triangle and ragged padding untouched.
#[inline(never)]
pub fn update_trailing_tile_t0(
    dst: &mut [f64; NB * NB],
    l_ik: &[f64; NB * NB],
    l_jk: &[f64; NB * NB],
    ib: usize,
    jb: usize,
    kb: usize,
    is_diag: bool,
) {
    for r in 0..ib {
        let c_lim = if is_diag { r + 1 } else { jb };
        let row_i = &l_ik[r * NB..r * NB + kb];
        let mut c = 0usize;
        while c + 4 <= c_lim {
            let mut acc0 = dst[r * NB + c];
            let mut acc1 = dst[r * NB + c + 1];
            let mut acc2 = dst[r * NB + c + 2];
            let mut acc3 = dst[r * NB + c + 3];
            let row_j0 = &l_jk[c * NB..c * NB + kb];
            let row_j1 = &l_jk[(c + 1) * NB..(c + 1) * NB + kb];
            let row_j2 = &l_jk[(c + 2) * NB..(c + 2) * NB + kb];
            let row_j3 = &l_jk[(c + 3) * NB..(c + 3) * NB + kb];
            for p in 0..kb {
                let a = row_i[p];
                acc0 -= a * row_j0[p];
                acc1 -= a * row_j1[p];
                acc2 -= a * row_j2[p];
                acc3 -= a * row_j3[p];
            }
            dst[r * NB + c] = acc0;
            dst[r * NB + c + 1] = acc1;
            dst[r * NB + c + 2] = acc2;
            dst[r * NB + c + 3] = acc3;
            c += 4;
        }
        while c < c_lim {
            let mut acc = dst[r * NB + c];
            let row_j = &l_jk[c * NB..c * NB + kb];
            for p in 0..kb {
                acc -= row_i[p] * row_j[p];
            }
            dst[r * NB + c] = acc;
            c += 1;
        }
    }
}

/// Host T0 `f32 -> f64` microbatch accumulator for Delta-Ridge normal equations:
/// - `gram` (`|S| x |S|` lower-tri): `G[i, j] += f64(z_s[t, i]) * f64(z_s[t, j])` (`i >= j`).
/// - `rhs_row_major` (`[d_model, |S|]`): `r_t[m] = sum_{p < n_p} f64(w_old_p[m, p]) * f64(z_p[t, p])`,
///   `RHS[m, s] += r_t[m] * f64(z_s[t, s])`, all in strictly ascending `(t, p)` order from `+0.0_f64`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_delta_ridge_microbatch_f32_to_f64(
    gram: &mut PackedTileCholesky,
    rhs_row_major: &mut [f64],
    z_s_batch: &[f32],
    z_p_batch: &[f32],
    w_old_p: &[f32],
    b_tokens: usize,
    d_model: usize,
    n_p: usize,
) -> Result<(), CholeskyError> {
    let n_s = gram.dim();
    if n_s == 0 {
        return Err(CholeskyError::DimensionMismatch);
    }
    if d_model.checked_mul(n_s) != Some(rhs_row_major.len())
        || b_tokens.checked_mul(n_s) != Some(z_s_batch.len())
        || b_tokens.checked_mul(n_p) != Some(z_p_batch.len())
        || d_model.checked_mul(n_p) != Some(w_old_p.len())
    {
        return Err(CholeskyError::DimensionMismatch);
    }
    if b_tokens == 0 {
        return Ok(());
    }

    let nt = gram.num_tile_blocks();
    for t in 0..b_tokens {
        let zs_row = &z_s_batch[t * n_s..(t + 1) * n_s];
        for bj in 0..nt {
            let jb = (n_s - bj * NB).min(NB);
            for bi in bj..nt {
                let ib = (n_s - bi * NB).min(NB);
                let tile = gram.tile_mut(bi, bj);
                for r in 0..ib {
                    let zi = f64::from(zs_row[bi * NB + r]);
                    let c_lim = if bi == bj { r + 1 } else { jb };
                    for c in 0..c_lim {
                        let zj = f64::from(zs_row[bj * NB + c]);
                        tile[r * NB + c] += zi * zj;
                    }
                }
            }
        }

        if d_model > 0 && n_p > 0 {
            let zp_row = &z_p_batch[t * n_p..(t + 1) * n_p];
            for m in 0..d_model {
                let wp_row = &w_old_p[m * n_p..(m + 1) * n_p];
                let mut target = 0.0_f64;
                for p in 0..n_p {
                    target += f64::from(wp_row[p]) * f64::from(zp_row[p]);
                }
                let rhs_row = &mut rhs_row_major[m * n_s..(m + 1) * n_s];
                for s in 0..n_s {
                    rhs_row[s] += target * f64::from(zs_row[s]);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
