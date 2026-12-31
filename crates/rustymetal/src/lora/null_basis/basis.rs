use super::targets::{NullBasisPlan, bad_rank};
use crate::lora::LoraConfig;
use crate::nn::LlamaModel;
use crate::sha256::Sha256;
use crate::steer::{bank::BankSnapshot, validate_basis_host};
use crate::{Array, Device, Error, Result};
use reference::abliterate::unit_tol_f32;
use reference::ops::sqrt_f64;
use reference::procrustes::{householder_complement, ortho_tol_f32};
use std::collections::BTreeMap;

/// Interpretation of the selected bank entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NullBasisMode {
    Direct,
    #[default]
    Complement,
}

/// CPU-derived basis values and the slots bound by their canonical digest.
pub struct NullBasisSpec {
    plan: NullBasisPlan,
    bases: BTreeMap<usize, Vec<f32>>,
    digest: String,
}

impl NullBasisSpec {
    pub fn derive(plan: NullBasisPlan, bank: &BankSnapshot, id: u32) -> Result<Self> {
        bank.resolve_id(Some(id))?;
        let mut bases = BTreeMap::new();
        for (layer, values) in bank.layer_bases(id) {
            let Some(&(p, k)) = plan.ranks.get(&layer) else {
                continue;
            };
            let d = plan.width;
            let invalid_bank =
                |e| Error::InvalidArgument(format!("invalid --null-basis bank: {e}"));
            let basis = match plan.mode {
                NullBasisMode::Direct => {
                    validate(d, k, &values).map_err(invalid_bank)?;
                    values
                }
                NullBasisMode::Complement => {
                    if !values.iter().all(|v| v.is_finite()) {
                        return Err(invalid_bank(Error::Format(
                            "nonfinite protected basis".into(),
                        )));
                    }
                    let u: Vec<_> = values.iter().copied().map(f64::from).collect();
                    let q =
                        householder_complement(&u, d, p).ok_or_else(|| bad_rank(layer, p, d))?;
                    validate(d, p, &values).map_err(invalid_bank)?;
                    let ns: Vec<_> = q.into_iter().map(|v| v as f32).collect();
                    check_complement(&u, &ns, d, p, k).map_err(invalid_bank)?;
                    if k <= 512 {
                        validate(d, k, &ns).map_err(invalid_bank)?;
                    }
                    ns
                }
            };
            bases.insert(layer, basis);
        }
        let mut hash = Sha256::new();
        hash.update(b"rustymetal.nb-lora-basis.v1\0");
        hash.update_u64_le(plan.slots.len() as u64);
        for s in &plan.slots {
            for field in [s.layer, s.module.index(), s.fin, s.k] {
                hash.update_u64_le(field as u64);
            }
            let values = bases
                .get(&s.layer)
                .ok_or_else(|| Error::Format("missing planned null-basis layer".into()))?;
            hash.update_f32_le_slice(values);
        }
        Ok(Self {
            plan,
            bases,
            digest: hash.finalize_hex(),
        })
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn plan(&self) -> &NullBasisPlan {
        &self.plan
    }

    pub(in crate::lora) fn materialize(
        &self,
        model: &LlamaModel,
        lora: &LoraConfig,
    ) -> Result<BTreeMap<usize, Array>> {
        self.plan.check_model_targets(model, lora)?;
        if model.wsp_patch_digest().is_some() {
            return Err(Error::Unsupported(
                "NB-LoRA cannot train with a WSP patch".into(),
            ));
        }
        self.bases
            .iter()
            .map(|(&layer, values)| {
                let (_, k) = self.plan.ranks[&layer];
                Ok((
                    layer,
                    Array::from_slice(values, &[self.plan.width, k], model.device)?,
                ))
            })
            .collect()
    }
}

fn validate(d: usize, k: usize, values: &[f32]) -> Result<()> {
    validate_basis_host(&Array::from_slice(values, &[d, k], Device::Cpu)?)
}

const PARALLEL_WORK_THRESHOLD: usize = 262_144;
const MAX_WORKERS: usize = 16;
const MAX_TILE_J: usize = 128;
const DOT_TILE_BUDGET_ELEMS: usize = 16_384;

fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, MAX_WORKERS)
}

#[derive(Clone, Copy)]
struct ComplementView<'a> {
    u: &'a [f64],
    ns: &'a [f32],
    d: usize,
    p: usize,
    k: usize,
    unit_tol: f64,
}

fn check_complement_tile(view: ComplementView<'_>, j0: usize, j1: usize) -> Option<Vec<f64>> {
    let tile_len = j1 - j0;
    let mut ns_f64 = [0.0_f64; MAX_TILE_J];
    let mut norm_sq = [0.0_f64; MAX_TILE_J];
    let mut dots = vec![0.0_f64; view.p * tile_len];
    for i in 0..view.d {
        let ns_row = &view.ns[i * view.k + j0..i * view.k + j1];
        let vals = &mut ns_f64[..tile_len];
        for ((slot, n2), &x) in vals
            .iter_mut()
            .zip(&mut norm_sq[..tile_len])
            .zip(ns_row)
        {
            let v = f64::from(x);
            *slot = v;
            *n2 += v * v;
        }
        let u_row = &view.u[i * view.p..(i + 1) * view.p];
        for (a, &u_ia) in u_row.iter().enumerate() {
            let dot_row = &mut dots[a * tile_len..(a + 1) * tile_len];
            for (dot, &v) in dot_row.iter_mut().zip(vals.iter()) {
                *dot += u_ia * v;
            }
        }
    }
    if norm_sq[..tile_len]
        .iter()
        .any(|&n2| (sqrt_f64(n2) - 1.0).abs() > view.unit_tol)
    {
        return None;
    }
    Some(dots)
}

fn accumulate_tile_gram_sq(gram_sq: &mut f64, dots: &[f64], p: usize, tile_len: usize) {
    for c in 0..tile_len {
        for a in 0..p {
            let dot = dots[a * tile_len + c];
            *gram_sq += dot * dot;
        }
    }
}

fn check_complement_gram_sq(
    u: &[f64],
    ns: &[f32],
    d: usize,
    p: usize,
    k: usize,
) -> std::result::Result<f64, &'static str> {
    if ns.iter().any(|v| !v.is_finite()) {
        return Err("non-finite null basis");
    }
    if k == 0 {
        return Ok(0.0);
    }
    let view = ComplementView {
        u,
        ns,
        d,
        p,
        k,
        unit_tol: unit_tol_f32(d),
    };
    let tile_j = DOT_TILE_BUDGET_ELEMS
        .checked_div(p)
        .map_or(MAX_TILE_J, |t| t.clamp(16, MAX_TILE_J));
    let n_tiles = k.div_ceil(tile_j);
    let work = d.saturating_mul(k).saturating_mul(p.max(1));
    let threads = if work >= PARALLEL_WORK_THRESHOLD {
        worker_count().min(n_tiles)
    } else {
        1
    };
    let mut gram_sq = 0.0_f64;

    if threads <= 1 {
        for tile_idx in 0..n_tiles {
            let j0 = tile_idx * tile_j;
            let j1 = (j0 + tile_j).min(k);
            let Some(dots) = check_complement_tile(view, j0, j1) else {
                return Err("non-unit null-basis column");
            };
            accumulate_tile_gram_sq(&mut gram_sq, &dots, p, j1 - j0);
        }
    } else {
        for w0 in (0..n_tiles).step_by(threads) {
            let w1 = (w0 + threads).min(n_tiles);
            let mut results: Vec<Option<Vec<f64>>> = vec![None; w1 - w0];
            std::thread::scope(|scope| {
                for (offset, slot) in results.iter_mut().enumerate() {
                    let j0 = (w0 + offset) * tile_j;
                    let j1 = (j0 + tile_j).min(k);
                    scope.spawn(move || {
                        *slot = check_complement_tile(view, j0, j1);
                    });
                }
            });
            for (offset, tile_res) in results.iter().enumerate() {
                let Some(dots) = tile_res else {
                    return Err("non-unit null-basis column");
                };
                let j0 = (w0 + offset) * tile_j;
                let j1 = (j0 + tile_j).min(k);
                accumulate_tile_gram_sq(&mut gram_sq, dots, p, j1 - j0);
            }
        }
    }
    Ok(gram_sq)
}

fn check_complement(u: &[f64], ns: &[f32], d: usize, p: usize, k: usize) -> Result<()> {
    let invalid = |s: &str| Error::Format(s.into());
    let gram_sq = check_complement_gram_sq(u, ns, d, p, k).map_err(invalid)?;
    if sqrt_f64(gram_sq) > ortho_tol_f32(k.max(p)) {
        return Err(invalid("protected basis and null basis are not orthogonal"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        check_complement, check_complement_gram_sq, householder_complement, sqrt_f64, unit_tol_f32,
    };
    use crate::Error;

    fn naive_check_complement_gram_sq(
        u: &[f64],
        ns: &[f32],
        d: usize,
        p: usize,
        k: usize,
    ) -> std::result::Result<f64, &'static str> {
        if ns.iter().any(|v| !v.is_finite()) {
            return Err("non-finite null basis");
        }
        let mut gram_sq = 0.0;
        for j in 0..k {
            let mut norm_sq = 0.0;
            for i in 0..d {
                let value = f64::from(ns[i * k + j]);
                norm_sq += value * value;
            }
            if (sqrt_f64(norm_sq) - 1.0).abs() > unit_tol_f32(d) {
                return Err("non-unit null-basis column");
            }
            for a in 0..p {
                let mut dot = 0.0;
                for i in 0..d {
                    dot += u[i * p + a] * f64::from(ns[i * k + j]);
                }
                gram_sq += dot * dot;
            }
        }
        Ok(gram_sq)
    }

    fn det_u_matrix(d: usize, p: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut out = Vec::with_capacity(d * p);
        for idx in 0..(d * p) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = if idx % 19 == 0 {
                -0.0
            } else {
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                u * 2.0 - 1.0
            };
            out.push(val);
        }
        out
    }

    fn unit_ns_matrix(d: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut raw = vec![0.0_f64; d * k];
        for (idx, slot) in raw.iter_mut().enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *slot = if idx % 23 == 0 {
                -0.0
            } else {
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                u * 2.0 - 1.0
            };
        }
        let mut ns = vec![0.0_f32; d * k];
        for j in 0..k {
            let mut n2 = 0.0_f64;
            for i in 0..d {
                let v = raw[i * k + j];
                n2 += v * v;
            }
            let norm = sqrt_f64(n2);
            for i in 0..d {
                ns[i * k + j] = (raw[i * k + j] / norm) as f32;
            }
        }
        ns
    }

    fn assert_format_err(res: crate::Result<()>, expected: &str) {
        match res {
            Err(Error::Format(msg)) => assert_eq!(msg, expected),
            other => panic!("expected Error::Format({expected:?}), got {other:?}"),
        }
    }

    #[test]
    fn check_complement_bit_parity_and_error_precedence() {
        // Degenerate shapes: k=0, d=0, p=0.
        for &(d, p, k) in &[(0usize, 0usize, 0usize), (0, 2, 3), (32, 0, 4)] {
            let u = det_u_matrix(d, p, 0x101);
            let ns = if d == 0 { vec![] } else { unit_ns_matrix(d, k, 0x202) };
            let got = check_complement_gram_sq(&u, &ns, d, p, k);
            let want = naive_check_complement_gram_sq(&u, &ns, d, p, k);
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "({d}, {p}, {k})");
        }

        // Valid complements: below threshold (32, 4, 28) and above threshold non-aligned (517, 7, 510).
        for &(d, p) in &[(32usize, 4usize), (517, 7)] {
            let k = d - p;
            let u = det_u_matrix(d, p, 0x303 ^ ((d as u64) << 12));
            let q = householder_complement(&u, d, p)
                .unwrap_or_else(|| panic!("expected complement ({d}, {p})"));
            let ns: Vec<f32> = q.into_iter().map(|v| v as f32).collect();
            let got = check_complement_gram_sq(&u, &ns, d, p, k);
            let want = naive_check_complement_gram_sq(&u, &ns, d, p, k);
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "valid ({d}, {p}, {k})");
            assert!(check_complement(&u, &ns, d, p, k).is_ok());
        }

        // Non-orthogonal unit columns above threshold (640, 16, 32) -> exact gram_sq bit parity + error.
        let (d, p, k) = (640usize, 16usize, 32usize);
        let u = det_u_matrix(d, p, 0x404);
        let ns = unit_ns_matrix(d, k, 0x505);
        let got = check_complement_gram_sq(&u, &ns, d, p, k);
        let want = naive_check_complement_gram_sq(&u, &ns, d, p, k);
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
        assert_format_err(
            check_complement(&u, &ns, d, p, k),
            "protected basis and null basis are not orthogonal",
        );

        // Second-wave regression: (d, p, k) = (2050, 1, 2049) forces tile 17 (second wave on 16 workers).
        let (d2, p2, k2) = (2050usize, 1usize, 2049usize);
        let mut u2 = vec![0.0_f64; d2 * p2];
        u2[0] = 1.0;
        let mut ns2 = vec![0.0_f32; d2 * k2];
        for j in 0..k2 {
            ns2[(j + 1) * k2 + j] = 1.0;
        }
        // Inject a small nonzero dot on the final column (tile 17) while keeping unit norm.
        let eps = 1.0e-4_f32;
        let tail_diag = sqrt_f64(1.0_f64 - f64::from(eps) * f64::from(eps)) as f32;
        ns2[k2 - 1] = eps;
        ns2[(d2 - 1) * k2 + (k2 - 1)] = tail_diag;
        let got2 = check_complement_gram_sq(&u2, &ns2, d2, p2, k2);
        let want2 = naive_check_complement_gram_sq(&u2, &ns2, d2, p2, k2);
        assert_eq!(got2.map(f64::to_bits), want2.map(f64::to_bits));
        assert!(got2.is_ok_and(|g| g > 0.0));

        // Precedence: earlier column (tile 0) leaks strongly while final column (tile 17) is non-unit.
        ns2[0] = 0.6;
        ns2[k2] = 0.8;
        ns2[(d2 - 1) * k2 + (k2 - 1)] = 0.5;
        assert_format_err(
            check_complement(&u2, &ns2, d2, p2, k2),
            "non-unit null-basis column",
        );

        // Precedence: non-finite beats both non-unit and non-orthogonal.
        ns2[(d2 - 1) * k2 + 3] = f32::NAN;
        assert_format_err(
            check_complement(&u2, &ns2, d2, p2, k2),
            "non-finite null basis",
        );
    }
}
