//! Trace-Gram norm and symmetric clamp for proposed low-rank factor updates.

use super::{LoraAdapter, scalar_value};
use crate::{Array, BinaryOp, CompareOp, Error, Result};

/// Metric used by a low-rank delta clamp.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DeltaNormMode {
    /// Frobenius norm of the scaled low-rank delta.
    #[default]
    Abs,
    /// Frobenius norm divided by the square root of the output width.
    Rms,
}

impl std::str::FromStr for DeltaNormMode {
    type Err = Error;

    fn from_str(mode: &str) -> Result<Self> {
        match mode {
            "abs" => Ok(Self::Abs),
            "rms" => Ok(Self::Rms),
            _ => Err(Error::InvalidArgument(format!(
                "--max-lora-frob-mode must be abs or rms, got {mode:?}"
            ))),
        }
    }
}

/// A validated finite, positive threshold and its metric.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DeltaNormClamp {
    threshold: f32,
    mode: DeltaNormMode,
}

impl DeltaNormClamp {
    /// Construct a clamp with a finite positive threshold.
    pub fn new(threshold: f32, mode: DeltaNormMode) -> Result<Self> {
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(Error::InvalidArgument(
                "--max-lora-frob must be a finite number > 0".into(),
            ));
        }
        Ok(Self { threshold, mode })
    }

    /// Threshold applied independently to each adapted matrix or expert.
    pub fn threshold(self) -> f32 {
        self.threshold
    }

    /// Metric compared with the threshold.
    pub fn mode(self) -> DeltaNormMode {
        self.mode
    }
}

fn norms(a: &Array, b: &Array, scale: f32) -> Result<(Array, Array)> {
    let (axes, width): (&[usize], _) = match b.shape() {
        [width, _] => (&[1, 0], *width),
        [_, width, _] => (&[0, 2, 1], *width),
        _ => {
            return Err(Error::Internal(
                "expected LoRA matrix or packed experts".into(),
            ));
        }
    };
    let ga = a.try_matmul(&a.try_transpose(axes)?)?;
    let gb = b.try_transpose(axes)?.try_matmul(b)?;
    let trace = ga
        .try_binary(&gb, BinaryOp::Mul)?
        .try_sum_axes(&[-2, -1], false)?;
    let scalar = |x| Array::scalar(x, a.device());
    let zero = scalar(0.0)?;
    let neg_inf = scalar(f32::NEG_INFINITY)?;
    // Floor finite cancellation at +0. Preserve negative overflow for the commit guard.
    let nonnegative = Array::try_where(
        &trace.try_compare(&neg_inf, CompareOp::Eq)?,
        &scalar(f32::INFINITY)?,
        &trace.try_maximum(&zero)?,
    )?;
    let frob = nonnegative
        .try_sqrt()?
        .try_binary(&scalar(scale.abs())?, BinaryOp::Mul)?;
    let rms = frob.try_binary(&scalar(width as f32)?.try_sqrt()?, BinaryOp::Div)?;
    Ok((frob, rms))
}

fn clamp_pair(
    a: &mut Array,
    b: &mut Array,
    metric: &Array,
    config: DeltaNormClamp,
) -> Result<Array> {
    let scalar = |x| Array::scalar(x, a.device());
    let one = scalar(1.0)?;
    let rho = scalar(config.threshold)?
        .try_binary(&metric.try_maximum(&scalar(1e-30)?)?, BinaryOp::Div)?
        .try_minimum(&one)?;
    let count = Array::try_where(&rho.try_compare(&one, CompareOp::Lt)?, &one, &scalar(0.0)?)?;
    let mut factor = rho.try_sqrt()?;
    if let [experts] = factor.shape() {
        factor = factor.try_reshape(&[*experts, 1, 1])?;
    }
    *a = a.try_binary(&factor, BinaryOp::Mul)?;
    *b = b.try_binary(&factor, BinaryOp::Mul)?;
    Ok(count)
}

pub(crate) struct DeltaNormSummary {
    roots: [Array; 3],
}

impl DeltaNormSummary {
    /// Build summaries and optionally replace only the proposed A and B arrays.
    pub(crate) fn build(
        adapter: Option<&LoraAdapter>,
        params: &mut [Array],
        model_device: crate::Device,
        clamp: Option<DeltaNormClamp>,
    ) -> Result<Self> {
        let ad = adapter
            .ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let mut remaining = params;
        let mut absolute = Vec::new();
        let mut rms = Vec::new();
        let mut counts = Vec::new();
        for layer in ad.layers.iter().flatten().flatten() {
            let slots = if layer.ia3.is_some() {
                1
            } else {
                2 + usize::from(layer.dora.is_some())
            };
            let (current, rest) = remaining
                .split_at_mut_checked(slots)
                .ok_or_else(|| Error::Internal("missing proposed adapter parameters".into()))?;
            remaining = rest;
            if let [a, b, ..] = current {
                let (f, r) = norms(a, b, layer.scale)?;
                let width = f.size();
                if let Some(config) = clamp {
                    let metric = match config.mode {
                        DeltaNormMode::Abs => &f,
                        DeltaNormMode::Rms => &r,
                    };
                    counts.push(clamp_pair(a, b, metric, config)?.try_reshape(&[width])?);
                }
                absolute.push(f.try_reshape(&[width])?);
                rms.push(r.try_reshape(&[width])?);
            }
        }
        let zero = Array::scalar(0.0, model_device)?;
        let reduce = |parts: &[Array], sum: bool| -> Result<Array> {
            if parts.is_empty() {
                return Ok(zero.clone());
            }
            let refs: Vec<_> = parts.iter().collect();
            let flat = Array::try_concatenate(&refs, 0)?;
            if sum {
                flat.try_sum(0)
            } else {
                flat.try_max(0)
            }
        };
        Ok(Self {
            roots: [
                reduce(&absolute, false)?,
                reduce(&rms, false)?,
                reduce(&counts, true)?,
            ],
        })
    }

    pub(crate) fn roots(&self) -> &[Array; 3] {
        &self.roots
    }

    /// Read the three already-evaluated scalar summaries and reject non-finite updates.
    pub(crate) fn read(&self) -> Result<(f32, f32, usize)> {
        let [absolute, rms, count] = &self.roots;
        let max_lora_frob = scalar_value(absolute)?;
        if !max_lora_frob.is_finite() {
            return Err(Error::Internal(format!(
                "non-finite max_lora_frob ({max_lora_frob})"
            )));
        }
        Ok((
            max_lora_frob,
            scalar_value(rms)?,
            scalar_value(count)? as usize,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    fn dense_norms(a: &Array, b: &Array, scale: f32) -> Result<Array> {
        let dense = b
            .try_matmul(a)?
            .try_binary(&Array::scalar(scale, a.device())?, BinaryOp::Mul)?;
        dense
            .try_binary(&dense, BinaryOp::Mul)?
            .try_sum_axes(&[-2, -1], false)?
            .try_sqrt()
    }

    fn close(actual: f32, expected: f32) {
        assert!(actual.is_finite() && expected.is_finite());
        assert!(
            (actual - expected).abs() <= 1e-5 * expected.abs(),
            "{actual} vs {expected}"
        );
    }

    #[test]
    fn lora_trace_gram_matches_dense_for_both_scales_and_zero_b() -> Result<()> {
        let a = [
            0.5, -0.125, 0.625, 0.25, 0.75, -0.375, -0.5, 0.25, 0.125, 0.5, 0.625, -0.75,
        ];
        let b = [0.25, 0.125, -0.5, 0.375, 0.75, -0.25, 0.625, -0.75];
        for (ashape, bshape) in [(&[2, 3][..], &[2, 2][..]), (&[2, 2, 3][..], &[2, 2, 2][..])] {
            let a = Array::from_slice(&a[..ashape.iter().product()], ashape, Device::Cpu)?;
            let b = Array::from_slice(&b[..bshape.iter().product()], bshape, Device::Cpu)?;
            let zero_b = Array::from_slice(&vec![0.0; b.size()], bshape, Device::Cpu)?;
            for scale in [5.0 / 2.0, 5.0 / 2.0_f32.sqrt()] {
                let (frob, rms) = norms(&a, &b, scale)?;
                let reference = dense_norms(&a, &b, scale)?.to_vec()?;
                for ((frob, rms), &expected) in frob
                    .to_vec()?
                    .into_iter()
                    .zip(rms.to_vec()?)
                    .zip(&reference)
                {
                    close(frob, expected);
                    close(rms, expected / 2.0_f32.sqrt());
                }
                let (frob, rms) = norms(&a, &zero_b, scale)?;
                assert_eq!(frob.to_bits()?, vec![0; reference.len()]);
                assert_eq!(rms.to_bits()?, vec![0; reference.len()]);
            }
        }
        Ok(())
    }

    #[test]
    fn lora_clamp_scales_each_expert_and_normalizes_wide_outputs() -> Result<()> {
        let device = Device::Cpu;
        let tau = 0.15;
        let mut a = Array::from_slice(&[1.0, 2.0], &[2, 1, 1], device)?;
        let mut b = Array::from_slice(&[2.0, 1.0, 0.01, -0.02], &[2, 2, 1], device)?;
        let (absolute, _) = norms(&a, &b, 1.0)?;
        let factor_values = (a.to_bits()?, b.to_bits()?);
        let count = clamp_pair(
            &mut a,
            &mut b,
            &absolute,
            DeltaNormClamp::new(tau, DeltaNormMode::Abs)?,
        )?;
        assert_eq!(count.to_vec()?, [1.0, 0.0]);
        let post = dense_norms(&a, &b, 1.0)?.to_vec()?;
        close(post[0], tau);
        assert_eq!(post[1].to_bits(), absolute.to_bits()?[1]);
        assert_eq!(a.to_bits()?[1], factor_values.0[1]);
        assert_eq!(&b.to_bits()?[2..], &factor_values.1[2..]);

        for out in [2, 8] {
            let mut a = Array::from_slice(&[1.0], &[1, 1], device)?;
            let mut b = Array::from_slice(&vec![0.5; out], &[out, 1], device)?;
            let (_, rms) = norms(&a, &b, 1.0)?;
            let count = clamp_pair(
                &mut a,
                &mut b,
                &rms,
                DeltaNormClamp::new(tau, DeltaNormMode::Rms)?,
            )?;
            assert_eq!(count.to_vec()?, [1.0]);
            close(
                dense_norms(&a, &b, 1.0)?.to_vec()?[0],
                tau * (out as f32).sqrt(),
            );
        }
        Ok(())
    }
}
