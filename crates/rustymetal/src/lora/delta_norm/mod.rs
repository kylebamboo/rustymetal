//! Trace-Gram norm and symmetric clamp for proposed low-rank factor updates.

mod fallback;

use super::{LoraAdapter, scalar_value};
use crate::{Array, BinaryOp, CompareOp, Error, Result};
use fallback::Fallback;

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

const F32_UNIT_ROUNDOFF: f32 = 0.5 * f32::EPSILON;

fn error_coefficient(input: usize, output: usize, rank: usize) -> f32 {
    // Above nu = 0.5 the trivial product-of-squares bound subsumes gamma.
    let gamma = |n: f64| {
        let nu = (n * f64::from(F32_UNIT_ROUNDOFF)).min(0.5);
        nu / (1.0 - nu)
    };
    let (ga, gb) = (gamma(input as f64), gamma(output as f64));
    ((ga + gb + ga * gb + f64::from(F32_UNIT_ROUNDOFF) + gamma((rank as f64).powi(2))) * 1.05)
        .min(1.0) as f32
}

struct FastNorm {
    frob: Array,
    rms: Array,
    clamped: Array,
    fallback: Array,
}

fn for_factors(value: &Array) -> Result<Array> {
    if let [experts] = value.shape() {
        value.try_reshape(&[*experts, 1, 1])
    } else {
        Ok(value.clone())
    }
}

fn scale_pair(a: &mut Array, b: &mut Array, factor: &Array, apply: &Array) -> Result<()> {
    let factor = for_factors(factor)?;
    let apply = for_factors(apply)?;
    for param in [a, b] {
        *param = Array::try_where(&apply, &param.try_binary(&factor, BinaryOp::Mul)?, param)?;
    }
    Ok(())
}

fn fast_norm(
    a: &mut Array,
    b: &mut Array,
    scale: f32,
    clamp: Option<DeltaNormClamp>,
) -> Result<FastNorm> {
    let (axes, width, rank): (&[usize], _, _) = match b.shape() {
        [width, rank] => (&[1, 0], *width, *rank),
        [_, width, rank] => (&[0, 2, 1], *width, *rank),
        _ => {
            return Err(Error::Internal(
                "expected LoRA matrix or packed experts".into(),
            ));
        }
    };
    let input = a.shape()[a.shape().len() - 1];
    let device = a.device();
    let scalar = |x| Array::scalar(x, device);
    let zero = scalar(0.0)?;
    let one = scalar(1.0)?;
    let inf = scalar(f32::INFINITY)?;
    let max_axes = [-2, -1];
    let max_abs = |x: &Array| x.try_abs()?.try_max_axes(&max_axes, true);
    let (ma, mb) = (max_abs(a)?, max_abs(b)?);
    let mx_shape = &a.shape()[..a.shape().len() - 2];
    let both_finite = ma
        .try_maximum(&mb)?
        .try_reshape(mx_shape)?
        .try_compare(&inf, CompareOp::Lt)?;
    let min_max = ma.try_minimum(&mb)?.try_reshape(mx_shape)?;
    let nonzero = min_max.try_compare(&zero, CompareOp::Gt)?;
    let yes = one.try_compare(&zero, CompareOp::Gt)?;
    let no = zero.try_compare(&one, CompareOp::Gt)?;
    let and = |left: &Array, right: &Array| Array::try_where(left, right, &no);
    let or = |left: &Array, right: &Array| Array::try_where(left, &yes, right);
    let active = if scale == 0.0 { no.clone() } else { nonzero };
    let normalize = |factor: &Array, max: &Array| {
        let safe = Array::try_where(&max.try_compare(&zero, CompareOp::Gt)?, max, &one)?;
        factor.try_binary(&safe, BinaryOp::Div)
    };
    let ah = normalize(a, &ma)?;
    let bh = normalize(b, &mb)?;
    let ga = ah.try_matmul(&ah.try_transpose(axes)?)?;
    let gb = bh.try_transpose(axes)?.try_matmul(&bh)?;
    let trace = ga
        .try_binary(&gb, BinaryOp::Mul)?
        .try_sum_axes(&max_axes, false)?;
    let sum_sq = |x: &Array| {
        x.try_binary(x, BinaryOp::Mul)?
            .try_sum_axes(&max_axes, false)
    };
    let prod_bound = sum_sq(&ah)?.try_binary(&sum_sq(&bh)?, BinaryOp::Mul)?;
    let error = prod_bound.try_binary(
        &scalar(error_coefficient(input, width, rank))?,
        BinaryOp::Mul,
    )?;
    let nonnegative = trace.try_maximum(&zero)?;
    let trace_upper = nonnegative
        .try_binary(&error, BinaryOp::Add)?
        .try_binary(&scalar(1.0 + 16.0 * F32_UNIT_ROUNDOFF)?, BinaryOp::Mul)?;
    let rescale = ma
        .try_binary(&mb, BinaryOp::Mul)?
        .try_reshape(mx_shape)?
        .try_binary(&scalar(scale.abs())?, BinaryOp::Mul)?;
    let unscale = |trace: &Array| trace.try_sqrt()?.try_binary(&rescale, BinaryOp::Mul);
    let frob = unscale(&nonnegative)?;
    let row_divisor = scalar(width as f32)?.try_sqrt()?;
    let rms = frob.try_binary(&row_divisor, BinaryOp::Div)?;
    let frob_upper = unscale(&trace_upper)?.try_maximum(&frob)?;
    // Rescaling the trace bound can overflow even when the rescale factor
    // and the Frobenius estimate are both finite.
    let range_ok = and(
        &rescale.try_compare(&zero, CompareOp::Gt)?,
        &rescale
            .try_maximum(&frob_upper)?
            .try_compare(&inf, CompareOp::Lt)?,
    )?;
    let (needs_host, fast_clamp) = if let Some(config) = clamp {
        let tau = scalar(config.threshold)?;
        let (metric, upper) = match config.mode {
            DeltaNormMode::Abs => (&frob, frob_upper),
            DeltaNormMode::Rms => (&rms, frob_upper.try_binary(&row_divisor, BinaryOp::Div)?),
        };
        let large_error = error.try_compare(
            &trace.try_binary(&scalar(1e-5)?, BinaryOp::Mul)?,
            CompareOp::Gt,
        )?;
        let above_cap = metric.try_compare(&tau, CompareOp::Gt)?;
        let uncertain = or(&metric.try_compare(&tau, CompareOp::Le)?, &large_error)?;
        // Divide the square roots so an extreme cap cannot underflow the ratio.
        let factor = tau
            .try_sqrt()?
            .try_binary(&upper.try_sqrt()?, BinaryOp::Div)?
            .try_binary(&scalar(1.0 - 8.0 * F32_UNIT_ROUNDOFF)?, BinaryOp::Mul)?;
        // Bound the Frobenius error from individual coefficients flushing:
        // each can lose at most MIN_POSITIVE. Keep that loss below half a
        // unit roundoff of the scaled factor norm on the fast path.
        let factor_entries = rank as f64 * input.max(width) as f64;
        let ftz_limit = 2.0 * f32::MIN_POSITIVE * reference::ops::sqrt_f64(factor_entries) as f32
            / F32_UNIT_ROUNDOFF;
        let ftz_risk = min_max
            .try_binary(&factor, BinaryOp::Mul)?
            .try_compare(&scalar(ftz_limit)?, CompareOp::Lt)?;
        let needs_host = if config.threshold.is_subnormal() {
            yes.clone()
        } else {
            or(
                &and(&upper.try_compare(&tau, CompareOp::Gt)?, &uncertain)?,
                &and(&above_cap, &ftz_risk)?,
            )?
        };
        (needs_host, Some((above_cap, factor)))
    } else {
        let severe = trace.try_compare(
            &error.try_binary(&scalar(10.0)?, BinaryOp::Mul)?,
            CompareOp::Le,
        )?;
        (severe, None)
    };
    let eligible = and(&both_finite, &active)?;
    let fallback_mask = and(&eligible, &Array::try_where(&range_ok, &needs_host, &yes)?)?;
    let fast = and(&active, &Array::try_where(&fallback_mask, &no, &yes)?)?;
    let fallback = Array::try_where(&fallback_mask, &one, &zero)?;
    let clamped = if let Some((above_cap, factor)) = fast_clamp {
        let apply = and(&and(&both_finite, &fast)?, &above_cap)?;
        scale_pair(a, b, &factor, &apply)?;
        Array::try_where(&apply, &one, &zero)?
    } else {
        zero.clone()
    };
    let keep = |value: &Array| {
        Array::try_where(&both_finite, &Array::try_where(&fast, value, &zero)?, &inf)
    };
    Ok(FastNorm {
        frob: keep(&frob)?,
        rms: keep(&rms)?,
        clamped,
        fallback,
    })
}

fn finite_frob(norm: f32) -> Result<f32> {
    if norm.is_finite() {
        Ok(norm)
    } else {
        Err(Error::Internal(format!(
            "non-finite max_lora_frob ({norm})"
        )))
    }
}

pub(crate) struct DeltaNormSummary {
    roots: [Array; 4],
    fallbacks: Vec<Fallback>,
    clamp: Option<DeltaNormClamp>,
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
        let mut stats = Vec::new();
        let mut fallbacks = Vec::new();
        let mut param_index = 0;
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
                let fast = fast_norm(a, b, layer.scale, clamp)?;
                fallbacks.push(Fallback {
                    mask: fast.fallback.clone(),
                    param_index,
                    scale: layer.scale,
                });
                stats.push(fast);
            }
            param_index += slots;
        }
        if !remaining.is_empty() {
            return Err(Error::Internal(
                "unexpected trailing adapter parameters".into(),
            ));
        }
        let zero = Array::scalar(0.0, model_device)?;
        let reduce = |part: fn(&FastNorm) -> &Array, sum: bool| -> Result<Array> {
            if stats.is_empty() {
                return Ok(zero.clone());
            }
            let flat: Vec<_> = stats
                .iter()
                .map(|s| {
                    let array = part(s);
                    array.try_reshape(&[array.size()])
                })
                .collect::<Result<_>>()?;
            let refs: Vec<_> = flat.iter().collect();
            let flat = Array::try_concatenate(&refs, 0)?;
            if sum {
                flat.try_sum(0)
            } else {
                flat.try_max(0)
            }
        };
        Ok(Self {
            roots: [
                reduce(|s| &s.frob, false)?,
                reduce(|s| &s.rms, false)?,
                reduce(|s| &s.clamped, true)?,
                reduce(|s| &s.fallback, true)?,
            ],
            fallbacks,
            clamp,
        })
    }

    pub(crate) fn roots(&self) -> &[Array; 4] {
        &self.roots
    }

    /// Resolve exceptional slices before the proposed parameters or optimizer are installed.
    pub(crate) fn resolve(&self, params: &mut [Array]) -> Result<(f32, f32, usize)> {
        let [absolute, rms, count, fallback_count] = &self.roots;
        let mut stats = (
            finite_frob(scalar_value(absolute)?)?,
            scalar_value(rms)?,
            scalar_value(count)? as usize,
        );
        if scalar_value(fallback_count)? > 0.0 {
            let masks: Vec<_> = self.fallbacks.iter().map(|item| &item.mask).collect();
            crate::eval(&masks)?;
            for item in &self.fallbacks {
                let Some([a, b]) = params.get_mut(item.param_index..item.param_index + 2) else {
                    return Err(Error::Internal("missing proposed adapter factors".into()));
                };
                item.resolve(a, b, self.clamp, &mut stats)?;
            }
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests;
