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

fn error_coefficient(input: usize, output: usize, rank: usize) -> f32 {
    const U: f64 = 1.0 / (1u64 << 24) as f64;
    // Above nu = 0.5 the trivial product-of-squares bound subsumes gamma.
    let gamma = |n: f64| {
        let nu = (n * U).min(0.5);
        nu / (1.0 - nu)
    };
    let (ga, gb) = (gamma(input as f64), gamma(output as f64));
    ((ga + gb + ga * gb + U + gamma((rank as f64).powi(2))) * 1.05).min(1.0) as f32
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
    let nonzero = ma
        .try_minimum(&mb)?
        .try_reshape(mx_shape)?
        .try_compare(&zero, CompareOp::Gt)?;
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
        .try_minimum(&prod_bound)?;
    let rescale = ma
        .try_binary(&mb, BinaryOp::Mul)?
        .try_reshape(mx_shape)?
        .try_binary(&scalar(scale.abs())?, BinaryOp::Mul)?;
    let unscale = |trace: &Array| trace.try_sqrt()?.try_binary(&rescale, BinaryOp::Mul);
    let frob = unscale(&nonnegative)?;
    let row_divisor = scalar(width as f32)?.try_sqrt()?;
    let rms = frob.try_binary(&row_divisor, BinaryOp::Div)?;
    // Check the estimate as well, because rescaling the trace can overflow even
    // when the product of the three scales is finite.
    let range_ok = and(
        &rescale.try_compare(&zero, CompareOp::Gt)?,
        &rescale
            .try_maximum(&frob)?
            .try_compare(&inf, CompareOp::Lt)?,
    )?;
    let (needs_exact, clamp_metric) = if let Some(config) = clamp {
        let tau = scalar(config.threshold)?;
        // The separately rounded Cauchy bound can sit below the estimate.
        // A clamp must never increase the proposed factors.
        let upper = unscale(&trace_upper)?.try_maximum(&frob)?;
        let (metric, upper) = match config.mode {
            DeltaNormMode::Abs => (&frob, upper),
            DeltaNormMode::Rms => (&rms, upper.try_binary(&row_divisor, BinaryOp::Div)?),
        };
        let large_error = error.try_compare(
            &trace.try_binary(&scalar(1e-5)?, BinaryOp::Mul)?,
            CompareOp::Gt,
        )?;
        let uncertain = or(&metric.try_compare(&tau, CompareOp::Le)?, &large_error)?;
        let needs_exact = if config.threshold.is_subnormal() {
            yes.clone()
        } else {
            or(
                &upper.try_compare(&inf, CompareOp::Ge)?,
                &and(&upper.try_compare(&tau, CompareOp::Gt)?, &uncertain)?,
            )?
        };
        (needs_exact, Some((metric, upper, tau)))
    } else {
        let severe = trace.try_compare(
            &error.try_binary(&scalar(10.0)?, BinaryOp::Mul)?,
            CompareOp::Le,
        )?;
        (severe, None)
    };
    let eligible = and(&both_finite, &active)?;
    let fallback_mask = and(&eligible, &Array::try_where(&range_ok, &needs_exact, &yes)?)?;
    let fast = and(&active, &Array::try_where(&fallback_mask, &no, &yes)?)?;
    let fallback = Array::try_where(&fallback_mask, &one, &zero)?;
    let clamped = if let Some((metric, upper, tau)) = clamp_metric {
        let above_cap = metric.try_compare(&tau, CompareOp::Gt)?;
        let apply = and(&and(&both_finite, &fast)?, &above_cap)?;
        // sqrt(tau) / sqrt(metric) avoids underflow of rho for extreme caps.
        let factor = tau
            .try_sqrt()?
            .try_binary(&upper.try_sqrt()?, BinaryOp::Div)?;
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

// Thin Householder QR, stored column-major in place. Discard reflector
// entries so each column contains just the corresponding column of R.
fn thin_qr(matrix: &mut [f64], rows: usize, rank: usize) {
    for k in 0..rows.min(rank) {
        let (leading, trailing) = matrix.split_at_mut((k + 1) * rows);
        let reflector = &mut leading[k * rows + k..];
        let norm = reference::ops::sqrt_f64(reflector.iter().map(|x| x * x).sum());
        if norm == 0.0 {
            continue;
        }
        let diag = -norm.copysign(reflector[0]);
        reflector[0] -= diag;
        let denom: f64 = reflector.iter().map(|x| x * x).sum();
        for col in trailing.chunks_exact_mut(rows) {
            let tail = &mut col[k..];
            let dot: f64 = tail.iter().zip(&*reflector).map(|(x, v)| x * v).sum();
            let coefficient = 2.0 * dot / denom;
            for (x, v) in tail.iter_mut().zip(&*reflector) {
                *x -= coefficient * v;
            }
        }
        reflector.fill(0.0);
        reflector[0] = diag;
    }
}

fn qr_norm(a: &[f32], b: &[f32], rank: usize, width: usize, scale: f64) -> f64 {
    let max_abs = |x: &[f32]| x.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max);
    let (ma, mb) = (max_abs(a), max_abs(b));
    if ma == 0.0 || mb == 0.0 {
        return 0.0;
    }
    let input = a.len() / rank;
    let mut ra: Vec<_> = a.iter().map(|&x| f64::from(x) / ma).collect();
    let mut rb = Vec::with_capacity(b.len());
    for k in 0..rank {
        rb.extend(b[k..].iter().step_by(rank).map(|&x| f64::from(x) / mb));
    }
    thin_qr(&mut ra, input, rank);
    thin_qr(&mut rb, width, rank);
    let mut sum_sq = 0.0;
    for i in 0..width.min(rank) {
        for j in 0..input.min(rank) {
            let mut dot = 0.0;
            for k in i.max(j)..rank {
                dot += rb[k * width + i] * ra[k * input + j];
            }
            sum_sq += dot * dot;
        }
    }
    reference::ops::sqrt_f64(sum_sq) * ma * mb * scale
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

struct Fallback {
    mask: Array,
    param_index: usize,
    scale: f32,
}

impl Fallback {
    fn resolve(
        &self,
        a: &mut Array,
        b: &mut Array,
        config: Option<DeltaNormClamp>,
        stats: &mut (f32, f32, usize),
    ) -> Result<()> {
        let mask = self.mask.to_vec()?;
        let packed = a.shape().len() == 3;
        let [.., width, rank] = *b.shape() else {
            return Err(Error::Internal("missing LoRA factor dimensions".into()));
        };
        let read_slice = |param: &Array, expert| {
            if packed {
                param.try_slice(0, expert, expert + 1)?.to_vec()
            } else {
                param.to_vec()
            }
        };
        let scale = f64::from(self.scale.abs());
        let rms_divisor = reference::ops::sqrt_f64(width as f64);
        let mut factors = vec![1.0; mask.len()];
        let mut changed = vec![0.0; mask.len()];
        for (expert, _) in mask.iter().enumerate().filter(|(_, flag)| **flag != 0.0) {
            let av = read_slice(a, expert)?;
            let bv = read_slice(b, expert)?;
            let norm = qr_norm(&av, &bv, rank, width, scale);
            let rms = norm / rms_divisor;
            stats.0 = stats.0.max(finite_frob(norm as f32)?);
            stats.1 = stats.1.max(rms as f32);
            if let Some(clamp) = config {
                let divisor = match clamp.mode {
                    DeltaNormMode::Abs => 1.0,
                    DeltaNormMode::Rms => rms_divisor,
                };
                let metric = norm / divisor;
                let tau = f64::from(clamp.threshold);
                if metric > tau {
                    factors[expert] =
                        rounded_clamp_factor(&av, &bv, rank, width, scale / divisor, metric, tau)?;
                    changed[expert] = 1.0;
                    stats.2 += 1;
                }
            }
        }
        if changed.contains(&1.0) {
            let shape = if packed { &a.shape()[..1] } else { &[] };
            let factor = Array::from_slice(&factors, shape, a.device())?;
            let apply = Array::from_slice(&changed, shape, a.device())?
                .try_compare(&Array::scalar(0.0, a.device())?, CompareOp::Gt)?;
            scale_pair(a, b, &factor, &apply)?;
            crate::eval(&[a, b])?;
        }
        Ok(())
    }
}

// Near cancellation, rounding the scaled factors can move the committed
// norm to either side of tau. Check the stored F32 factors using the same
// low-rank oracle, and retain the closest certified symmetric scale.
fn rounded_clamp_factor(
    a: &[f32],
    b: &[f32],
    rank: usize,
    width: usize,
    scale: f64,
    metric: f64,
    tau: f64,
) -> Result<f32> {
    let start = reference::ops::sqrt_f64(tau / metric);
    let mut factor = start as f32;
    let mut best = None;
    let mut best_norm = 0.0;
    let mut av = Vec::with_capacity(a.len());
    let mut bv = Vec::with_capacity(b.len());
    for iteration in 0..16 {
        av.clear();
        bv.clear();
        av.extend(a.iter().map(|&v| reference::ops::mul(v, factor)));
        bv.extend(b.iter().map(|&v| reference::ops::mul(v, factor)));
        let norm = qr_norm(&av, &bv, rank, width, scale);
        if norm <= tau && (best.is_none() || norm > best_norm) {
            best = Some(factor);
            best_norm = norm;
            if tau - norm <= 1e-5 * tau {
                break;
            }
        }
        let corrected = (f64::from(factor) * reference::ops::sqrt_f64(tau / norm)) as f32;
        if iteration >= 11 && best.is_none() {
            // Secure a conservative candidate if rounding defeated refinement.
            factor = reference::ops::mul(factor, 0.5);
        } else if corrected.is_finite() && corrected > 0.0 && corrected < 1.0 && corrected != factor
        {
            factor = corrected;
        } else if norm > tau {
            factor = factor.next_down();
        } else {
            break;
        }
    }
    best.ok_or_else(|| {
        Error::Internal("could not clamp rounded LoRA factors within max_lora_frob".into())
    })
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
                let FastNorm { frob, rms, .. } =
                    fast_norm(&mut a.clone(), &mut b.clone(), scale, None)?;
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
                let FastNorm { frob, rms, .. } =
                    fast_norm(&mut a.clone(), &mut zero_b.clone(), scale, None)?;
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

        let factor_values = (a.to_bits()?, b.to_bits()?);
        let FastNorm {
            frob: absolute,
            clamped: count,
            ..
        } = fast_norm(
            &mut a,
            &mut b,
            1.0,
            Some(DeltaNormClamp::new(tau, DeltaNormMode::Abs)?),
        )?;
        assert_eq!(count.to_vec()?, [1.0, 0.0]);
        let post = dense_norms(&a, &b, 1.0)?.to_vec()?;
        close(post[0], tau);
        close(post[1], absolute.to_vec()?[1]);
        assert_eq!(a.to_bits()?[1], factor_values.0[1]);
        assert_eq!(&b.to_bits()?[2..], &factor_values.1[2..]);

        for out in [2, 8] {
            let mut a = Array::from_slice(&[1.0], &[1, 1], device)?;
            let mut b = Array::from_slice(&vec![0.5; out], &[out, 1], device)?;
            let count = fast_norm(
                &mut a,
                &mut b,
                1.0,
                Some(DeltaNormClamp::new(tau, DeltaNormMode::Rms)?),
            )?
            .clamped;
            assert_eq!(count.to_vec()?, [1.0]);
            close(
                dense_norms(&a, &b, 1.0)?.to_vec()?[0],
                tau * (out as f32).sqrt(),
            );
        }
        Ok(())
    }
    fn resolve_pair(
        a: &mut Array,
        b: &mut Array,
        scale: f32,
        clamp: Option<DeltaNormClamp>,
    ) -> Result<(f32, f32, usize)> {
        let fast = fast_norm(a, b, scale, clamp)?;
        let fallback = Fallback {
            mask: fast.fallback.clone(),
            scale,
            param_index: 0,
        };
        let flat = |x: &Array| x.try_reshape(&[x.size()]);
        let roots = [
            flat(&fast.frob)?.try_max(0)?,
            flat(&fast.rms)?.try_max(0)?,
            flat(&fast.clamped)?.try_sum(0)?,
            flat(&fast.fallback)?.try_sum(0)?,
        ];
        let summary = DeltaNormSummary {
            roots,
            fallbacks: vec![fallback],
            clamp,
        };
        let mut params = [a.clone(), b.clone()];
        crate::eval(&summary.roots().iter().collect::<Vec<_>>())?;
        let stats = summary.resolve(&mut params)?;
        [*a, *b] = params;
        Ok(stats)
    }

    #[test]
    fn lora_trace_gram_range_and_zero_cap_cases() -> Result<()> {
        let p = |n| 2.0_f32.powi(n);
        let scalar = |x| Array::from_slice(&[x], &[1, 1], Device::Cpu);
        let clamp = DeltaNormClamp::new(1e-32, DeltaNormMode::Abs)?;
        let mut a = scalar(p(64))?;
        let mut b = scalar(0.0)?;
        let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, Some(clamp))?;
        assert_eq!((frob.to_bits(), rms.to_bits(), count), (0, 0, 0));
        assert_eq!(a.to_bits()?, [p(64).to_bits()]);
        assert_eq!(b.to_bits()?, [0]);
        let tau = p(-135);
        let subnormal = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
        let mut a = scalar(1.0)?;
        let mut b = scalar(1.0)?;
        let (_, _, count) = resolve_pair(&mut a, &mut b, 1.0, Some(subnormal))?;
        assert_eq!(count, 1);
        close(a.to_vec()?[0] * b.to_vec()?[0], tau);
        for (a, b, scale, expected) in [
            (p(64), p(-63), 1.0, 2.0),
            (p(32), p(32), 1.0, p(64)),
            (p(80), p(80), p(-100), p(60)),
            (p(-80), p(-80), p(100), p(-60)),
        ] {
            let (frob, rms, count) = resolve_pair(&mut scalar(a)?, &mut scalar(b)?, scale, None)?;
            assert_eq!(
                (frob.to_bits(), rms.to_bits(), count),
                (expected.to_bits(), expected.to_bits(), 0)
            );
        }
        for (a, b) in [(f32::INFINITY, 0.0), (f32::NAN, 0.0), (p(100), p(100))] {
            let err = resolve_pair(&mut scalar(a)?, &mut scalar(b)?, 1.0, None).unwrap_err();
            assert!(
                err.to_string().contains("non-finite max_lora_frob"),
                "{err}"
            );
        }
        Ok(())
    }

    #[test]
    fn lora_trace_gram_cancellation_clamps_matrix_and_packed_expert() -> Result<()> {
        let delta = 2.0_f32.powi(-13);
        let tau = delta / 2.0;
        let clamp = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
        for (ashape, bshape) in [(&[2, 1][..], &[1, 2][..]), (&[2, 2, 1][..], &[2, 1, 2][..])] {
            let mut a = Array::from_slice(
                &[1.0, 1.0, 1.0, -0.0][..ashape.iter().product()],
                ashape,
                Device::Cpu,
            )?;
            let mut b = Array::from_slice(
                &[1.0, -1.0 + delta, tau / 2.0, 0.0][..bshape.iter().product()],
                bshape,
                Device::Cpu,
            )?;
            let before = (a.to_bits()?, b.to_bits()?);
            let (raw, _, count) = resolve_pair(&mut a, &mut b, 1.0, None)?;
            assert_eq!((raw.to_bits(), count), (delta.to_bits(), 0));
            assert_eq!((a.to_bits()?, b.to_bits()?), before);
            let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, Some(clamp))?;
            assert_eq!(
                (frob.to_bits(), rms.to_bits(), count),
                (delta.to_bits(), delta.to_bits(), 1)
            );
            let (av, bv) = (a.to_vec()?, b.to_vec()?);
            // Dense scalar oracle accumulates stored products in F64 to isolate
            // clamp accuracy from another cancellation in a rounded F32 dot.
            let post = f64::from(av[0]) * f64::from(bv[0]) + f64::from(av[1]) * f64::from(bv[1]);
            assert!(post.abs() <= f64::from(tau), "{post} > {tau}");
            close(post.abs() as f32, tau);
            assert_eq!(&a.to_bits()?[2..], &before.0[2..]);
            assert_eq!(&b.to_bits()?[2..], &before.1[2..]);
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "requires a Metal device")]
    fn lora_trace_gram_fallback_is_bit_exact_on_cpu_and_gpu() -> Result<()> {
        crate::context()?;
        let run = |device| -> Result<_> {
            let delta = 2.0_f32.powi(-13);
            let mut a = Array::from_slice(&[1.0; 8], &[4, 2, 1], device)?;
            let mut b = Array::from_slice(
                &[0.0, 0.0, delta / 4.0, 0.0, 1.0, -1.0 + delta, 1.0, 0.0],
                &[4, 1, 2],
                device,
            )?;
            let (frob, rms, count) = resolve_pair(
                &mut a,
                &mut b,
                1.0,
                Some(DeltaNormClamp::new(delta / 2.0, DeltaNormMode::Abs)?),
            )?;
            assert_eq!(count, 2);
            Ok((
                frob.to_bits(),
                rms.to_bits(),
                count,
                a.to_bits()?,
                b.to_bits()?,
            ))
        };
        assert_eq!(run(Device::Cpu)?, run(Device::Gpu)?);
        Ok(())
    }
}
