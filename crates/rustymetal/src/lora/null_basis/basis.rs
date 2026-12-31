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
            for value in bases
                .get(&s.layer)
                .ok_or_else(|| Error::Format("missing planned null-basis layer".into()))?
            {
                hash.update_u32_le(value.to_bits());
            }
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

fn check_complement(u: &[f64], ns: &[f32], d: usize, p: usize, k: usize) -> Result<()> {
    let invalid = |s: &str| Error::Format(s.into());
    if ns.iter().any(|v| !v.is_finite()) {
        return Err(invalid("non-finite null basis"));
    }
    let mut gram_sq = 0.0;
    for j in 0..k {
        let mut norm_sq = 0.0;
        for i in 0..d {
            let value = f64::from(ns[i * k + j]);
            norm_sq += value * value;
        }
        if (sqrt_f64(norm_sq) - 1.0).abs() > unit_tol_f32(d) {
            return Err(invalid("non-unit null-basis column"));
        }
        for a in 0..p {
            let mut dot = 0.0;
            for i in 0..d {
                dot += u[i * p + a] * f64::from(ns[i * k + j]);
            }
            gram_sq += dot * dot;
        }
    }
    if sqrt_f64(gram_sq) > ortho_tol_f32(k.max(p)) {
        return Err(invalid("protected basis and null basis are not orthogonal"));
    }
    Ok(())
}
