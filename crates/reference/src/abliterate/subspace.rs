//! Robust trimmed estimator, multi-direction harmless biprojection (MGS), and rank-`k`
//! refusal subspace extraction (`docs/FP_CONTRACT_ABLITERATE.md` Pins 6–8).

use super::{dot_f64, max_abs_slice, norm_f64, right_singular_basis};
use crate::ops::sqrt_f64;

const MGS_INDEP_TOL: f64 = 1e-12;

/// Pin 6: 2-pass quantile-trimmed difference-in-means.
pub(super) fn estimate_trimmed_diff_in_means(
    harmful: &[f64],
    harmless: &[f64],
    d: usize,
    raw: &[f64],
    raw_norm: f64,
    trim_frac: f64,
) -> Result<Vec<f64>, String> {
    let (n_h, n_l) = (harmful.len() / d, harmless.len() / d);
    let mut d0 = vec![0.0_f64; d];
    for j in 0..d {
        d0[j] = raw[j] / raw_norm;
    }

    let mut h_idx: Vec<(usize, f64)> = (0..n_h)
        .map(|i| (i, dot_f64(&harmful[i * d..(i + 1) * d], &d0)))
        .collect();
    h_idx.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let drop_h = ((n_h as f64) * trim_frac).floor() as usize;
    let drop_h = drop_h.min(n_h.saturating_sub(1));
    let mut kept_h: Vec<usize> = h_idx[drop_h..].iter().map(|&(i, _)| i).collect();
    kept_h.sort_unstable();

    let mut l_idx: Vec<(usize, f64)> = (0..n_l)
        .map(|i| (i, dot_f64(&harmless[i * d..(i + 1) * d], &d0)))
        .collect();
    l_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let drop_l = ((n_l as f64) * trim_frac).floor() as usize;
    let drop_l = drop_l.min(n_l.saturating_sub(1));
    let mut kept_l: Vec<usize> = l_idx[drop_l..].iter().map(|&(i, _)| i).collect();
    kept_l.sort_unstable();

    let inv_h = kept_h.len() as f64;
    let inv_l = kept_l.len() as f64;
    let mut est = vec![0.0_f64; d];
    for j in 0..d {
        let mut sh = 0.0_f64;
        for &i in &kept_h {
            sh += harmful[i * d + j];
        }
        let mut sl = 0.0_f64;
        for &i in &kept_l {
            sl += harmless[i * d + j];
        }
        let diff = (sh / inv_h) - (sl / inv_l);
        if !diff.is_finite() {
            return Err(format!("TrimmedDiffInMeans at dim {j} is non-finite"));
        }
        est[j] = diff;
    }
    Ok(est)
}

/// Build an orthonormal harmless basis `H` (as `Vec<Vec<f64>>`, up to `m` columns) starting
/// with `mu_l / ||mu_l||_2` and extending with top `m - 1` centered harmless PCs via two-pass MGS.
pub(super) fn build_harmless_basis(
    harmless: &[f64],
    n_l: usize,
    d: usize,
    mu_l: &[f64],
    m: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if m == 0 {
        return Ok(vec![]);
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let h_norm = norm_f64(mu_l);
    if h_norm.is_finite() && h_norm > 0.0 {
        let mut h0 = vec![0.0_f64; d];
        for j in 0..d {
            h0[j] = mu_l[j] / h_norm;
        }
        basis.push(h0);
    }
    if basis.len() >= m || n_l <= 1 {
        return Ok(basis);
    }
    let need = m - basis.len();
    let mut lc = vec![0.0_f64; n_l * d];
    for i in 0..n_l {
        for j in 0..d {
            lc[i * d + j] = harmless[i * d + j] - mu_l[j];
        }
    }
    let sl = max_abs_slice(&lc);
    if sl == 0.0 {
        return Ok(basis);
    }
    for v in &mut lc {
        *v /= sl;
    }
    let (v_mat, _sigmas, r_eff) = right_singular_basis(&lc, n_l, d, Some(need + 1))?;
    for col in 0..r_eff {
        if basis.len() >= m {
            break;
        }
        let mut cand = vec![0.0_f64; d];
        for j in 0..d {
            cand[j] = v_mat[j * r_eff + col];
        }
        if let Some(unit) = mgs_orthogonalize_and_normalize(&cand, &basis) {
            basis.push(unit);
        }
    }
    Ok(basis)
}

/// Two-pass modified Gram–Schmidt: project `v` orthogonal to all unit vectors in `basis`
/// and return the unit-normalized result if its residual norm exceeds `MGS_INDEP_TOL`.
pub(super) fn mgs_orthogonalize_and_normalize(v: &[f64], basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let d = v.len();
    let mut w = v.to_vec();
    for _pass in 0..2 {
        for b in basis {
            let dot = dot_f64(&w, b);
            for j in 0..d {
                w[j] -= dot * b[j];
            }
        }
    }
    let n = norm_f64(&w);
    if !(n.is_finite() && n > MGS_INDEP_TOL) {
        return None;
    }
    for x in &mut w {
        *x /= n;
    }
    Some(w)
}

/// Pin 8: Extract orthonormal rank-`k` refusal subspace `U [d, k]` (row-major) from
/// `Z = harmful - mu_harmless`, sign-aligned with `raw` and optionally biprojected against `h_basis`.
pub(super) fn extract_subspace_svd(
    harmful: &[f64],
    n_h: usize,
    d: usize,
    mu_l: &[f64],
    raw: &[f64],
    rank: usize,
    h_basis: &[Vec<f64>],
) -> Result<(Vec<f64>, usize), String> {
    if rank == 0 {
        return Err("SubspaceSvd requires rank >= 1".into());
    }
    let mut z = vec![0.0_f64; n_h * d];
    for i in 0..n_h {
        for j in 0..d {
            let v = harmful[i * d + j] - mu_l[j];
            if !v.is_finite() {
                return Err(format!("SubspaceSvd shifted activation at ({i}, {j}) is non-finite"));
            }
            z[i * d + j] = v;
        }
    }
    let sz = max_abs_slice(&z);
    if !(sz.is_finite() && sz > 0.0) {
        return Err("SubspaceSvd shifted harmful cloud is identically zero".into());
    }
    for v in &mut z {
        *v /= sz;
    }
    let (v_mat, _sigmas, r_eff) = right_singular_basis(&z, n_h, d, Some(rank))?;
    if r_eff == 0 {
        return Err("SubspaceSvd found zero non-null singular values".into());
    }
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(r_eff);
    let mut orth_against: Vec<Vec<f64>> = h_basis.to_vec();
    for c in 0..r_eff {
        let mut col = vec![0.0_f64; d];
        for j in 0..d {
            col[j] = v_mat[j * r_eff + c];
        }
        if dot_f64(&col, raw) < 0.0 {
            for x in &mut col {
                *x = -*x;
            }
        }
        if let Some(unit) = mgs_orthogonalize_and_normalize(&col, &orth_against) {
            orth_against.push(unit.clone());
            cols.push(unit);
        }
    }
    let k = cols.len();
    if k == 0 {
        return Err("SubspaceSvd produced zero surviving directions after biprojection".into());
    }
    let mut basis = vec![0.0_f64; d * k];
    for j in 0..d {
        for (c, col) in cols.iter().enumerate() {
            basis[j * k + c] = col[j];
        }
    }
    Ok((basis, k))
}

const PARALLEL_WORK_THRESHOLD: usize = 262_144;
const MAX_WORKERS: usize = 16;
const MAX_TILE_A: usize = 128;
const GRAM_TILE_BUDGET_ELEMS: usize = 32_768;

fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, MAX_WORKERS)
}

fn ortho_gram_tile(u: &[f64], d: usize, k: usize, a0: usize, a1: usize) -> Vec<f64> {
    let tile_len = a1 - a0;
    let mut gram = vec![0.0_f64; tile_len * k];
    for j in 0..d {
        let row = &u[j * k..(j + 1) * k];
        for (local_a, &u_ja) in row[a0..a1].iter().enumerate() {
            let g_row = &mut gram[local_a * k..(local_a + 1) * k];
            for (g, &u_jb) in g_row.iter_mut().zip(row) {
                *g += u_ja * u_jb;
            }
        }
    }
    gram
}

fn reduce_gram_tile(acc: &mut f64, gram: &[f64], k: usize, a0: usize, a1: usize) {
    for local_a in 0..(a1 - a0) {
        let a = a0 + local_a;
        let g_row = &gram[local_a * k..(local_a + 1) * k];
        for (b, &dot) in g_row.iter().enumerate() {
            let diff = if a == b { dot - 1.0 } else { dot };
            *acc += diff * diff;
        }
    }
}

/// Check `||U^T U - I_k||_F` in host `f64` for row-major `u [d, k]`.
pub fn basis_ortho_err_f64(u: &[f64], d: usize, k: usize) -> f64 {
    if k == 0 {
        return sqrt_f64(0.0);
    }
    let max_tile_a = (GRAM_TILE_BUDGET_ELEMS / k).clamp(1, MAX_TILE_A);
    let work = d.saturating_mul(k).saturating_mul(k);
    let threads = if work >= PARALLEL_WORK_THRESHOLD {
        worker_count()
    } else {
        1
    };
    let tile_a = if threads > 1 {
        k.div_ceil(threads).max(4).min(max_tile_a)
    } else {
        max_tile_a
    };
    let n_tiles = k.div_ceil(tile_a);
    let wave_workers = threads.min(n_tiles);
    let mut acc = 0.0_f64;

    if wave_workers <= 1 {
        for tile_idx in 0..n_tiles {
            let a0 = tile_idx * tile_a;
            let a1 = (a0 + tile_a).min(k);
            let gram = ortho_gram_tile(u, d, k, a0, a1);
            reduce_gram_tile(&mut acc, &gram, k, a0, a1);
        }
    } else {
        for w0 in (0..n_tiles).step_by(wave_workers) {
            let w1 = (w0 + wave_workers).min(n_tiles);
            let mut wave_grams: Vec<Vec<f64>> = vec![Vec::new(); w1 - w0];
            std::thread::scope(|scope| {
                for (offset, slot) in wave_grams.iter_mut().enumerate() {
                    let a0 = (w0 + offset) * tile_a;
                    let a1 = (a0 + tile_a).min(k);
                    scope.spawn(move || {
                        *slot = ortho_gram_tile(u, d, k, a0, a1);
                    });
                }
            });
            for (offset, gram) in wave_grams.iter().enumerate() {
                let a0 = (w0 + offset) * tile_a;
                let a1 = (a0 + tile_a).min(k);
                reduce_gram_tile(&mut acc, gram, k, a0, a1);
            }
        }
    }
    sqrt_f64(acc)
}

#[cfg(test)]
mod tests {
    use super::{basis_ortho_err_f64, sqrt_f64};

    fn naive_basis_ortho_err_f64(u: &[f64], d: usize, k: usize) -> f64 {
        let mut acc = 0.0_f64;
        for a in 0..k {
            for b in 0..k {
                let mut dot = 0.0_f64;
                for j in 0..d {
                    dot += u[j * k + a] * u[j * k + b];
                }
                let diff = if a == b { dot - 1.0 } else { dot };
                acc += diff * diff;
            }
        }
        sqrt_f64(acc)
    }

    fn det_basis(d: usize, k: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut out = Vec::with_capacity(d * k);
        for idx in 0..(d * k) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = if idx % 23 == 0 {
                -0.0
            } else if idx % 37 == 0 {
                0.0
            } else {
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                (u * 2.0 - 1.0) * 0.25
            };
            out.push(val);
        }
        out
    }

    #[test]
    fn basis_ortho_err_f64_bit_parity_below_and_above_threshold() {
        for &(d, k) in &[
            (0usize, 0usize),
            (0, 5),
            (5, 0),
            (32, 4),
            (517, 29),
            (640, 32),
            (640, 260),
        ] {
            let u = det_basis(d, k, 0x1319_8a2e_0370_7344 ^ ((d as u64) << 16) ^ (k as u64));
            let got = basis_ortho_err_f64(&u, d, k);
            let want = naive_basis_ortho_err_f64(&u, d, k);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "basis_ortho_err_f64 bit mismatch for ({d}, {k}): got={got:?} want={want:?}"
            );
        }
    }
}
