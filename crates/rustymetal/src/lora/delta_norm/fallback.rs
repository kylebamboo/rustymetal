//! Host certification for slices the F32 path cannot resolve.

use super::{DeltaNormClamp, DeltaNormMode, finite_frob, scale_pair};
use crate::{Array, CompareOp, Error, Result};
use reference::ops;

const F64_UNIT_ROUNDOFF: f64 = 0.5 * f64::EPSILON;
const EXACT_PRODUCT_LIMIT: usize = 64_000_000;
const UNCERTIFIED: &str = "cannot certify LoRA delta norm within max_lora_frob";
const CLAMP_FAILED: &str = "could not clamp rounded LoRA factors within max_lora_frob";

struct Norm {
    estimate: f64,
    error: f64,
}

impl Norm {
    fn upper(&self) -> f64 {
        self.estimate + self.error
    }

    fn lower(&self) -> f64 {
        (self.estimate - self.error).max(0.0)
    }

    fn crosses_f32_overflow(&self) -> bool {
        !(self.upper() as f32).is_finite() && (self.lower() as f32).is_finite()
    }
}

// Thin Householder QR, stored column-major in place. Discard reflector
// entries so each column contains just the corresponding column of R.
fn thin_qr(matrix: &mut [f64], rows: usize, rank: usize) {
    for k in 0..rows.min(rank) {
        let (leading, trailing) = matrix.split_at_mut((k + 1) * rows);
        let reflector = &mut leading[k * rows + k..];
        let norm = ops::sqrt_f64(reflector.iter().map(|x| x * x).sum());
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

fn qr_norm(a: &[f32], b: &[f32], rank: usize, width: usize, scale: f64) -> Norm {
    let max_abs = |x: &[f32]| x.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max);
    let (ma, mb) = (max_abs(a), max_abs(b));
    if ma == 0.0 || mb == 0.0 {
        return Norm {
            estimate: 0.0,
            error: 0.0,
        };
    }
    let input = a.len() / rank;
    let mut ra: Vec<_> = a.iter().map(|&x| f64::from(x) / ma).collect();
    let mut rb = Vec::with_capacity(b.len());
    for k in 0..rank {
        rb.extend(b[k..].iter().step_by(rank).map(|&x| f64::from(x) / mb));
    }
    let frob = |matrix: &[f64]| ops::sqrt_f64(matrix.iter().map(|x| x * x).sum());
    let error = 64.0
        * F64_UNIT_ROUNDOFF
        * (input as f64 + width as f64 + rank as f64)
        * frob(&ra)
        * frob(&rb);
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
    let rescale = ma * mb * scale;
    Norm {
        estimate: ops::sqrt_f64(sum_sq) * rescale,
        error: error * rescale,
    }
}

// Error-free F64 addition. All exact-dot terms are within the normal F64
// range, including the smallest nonzero difference of two F32 products.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_rounded = sum - a;
    let residual = (a - (sum - b_rounded)) + (b - b_rounded);
    (sum, residual)
}

// Grow a nonoverlapping expansion from least to most significant, dropping
// zero components. The write index never gets ahead of the read index.
fn grow_expansion(expansion: &mut Vec<f64>, mut carry: f64) {
    let mut len = 0;
    for index in 0..expansion.len() {
        let (sum, residual) = two_sum(carry, expansion[index]);
        carry = sum;
        if residual != 0.0 {
            expansion[len] = residual;
            len += 1;
        }
    }
    expansion.truncate(len);
    if carry != 0.0 {
        expansion.push(carry);
    }
}

// Compress from the most significant end and back again with error-free
// sums. Round the compressed expansion only after both sweeps.
fn compress_expansion(expansion: &mut [f64]) -> f64 {
    let Some((&last, rest)) = expansion.split_last() else {
        return 0.0;
    };
    let mut carry = last;
    let mut bottom = rest.len();
    for index in (0..rest.len()).rev() {
        let (sum, residual) = two_sum(carry, expansion[index]);
        carry = sum;
        if residual != 0.0 {
            expansion[bottom] = sum;
            bottom -= 1;
            carry = residual;
        }
    }
    let mut tail = 0.0;
    for &term in &expansion[bottom + 1..] {
        let (sum, residual) = two_sum(term, carry);
        carry = sum;
        tail += residual;
    }
    carry + tail
}

fn exact_norm(a: &[f32], b: &[f32], rank: usize, width: usize, scale: f64) -> Norm {
    let input = a.len() / rank;
    let mut expansion = Vec::with_capacity(rank);
    let mut scale_max = 0.0;
    let mut ssq = 0.0;
    for row in b.chunks_exact(rank) {
        for j in 0..input {
            expansion.clear();
            for (&bk, ak) in row.iter().zip(a.chunks_exact(input)) {
                let product = f64::from(bk) * f64::from(ak[j]);
                grow_expansion(&mut expansion, product);
            }
            let value = compress_expansion(&mut expansion).abs();
            if value == 0.0 {
                continue;
            }
            // Scaled BLAS sum of squares, with the largest dot as the scale.
            if value > scale_max {
                ssq = 1.0 + ssq * (scale_max / value).powi(2);
                scale_max = value;
            } else {
                ssq += (value / scale_max).powi(2);
            }
        }
    }
    let estimate = scale_max * ops::sqrt_f64(ssq) * scale;
    // Bound the final F64 rounding, including expansion summation, rescaling
    // the running sum of squares, and conversion back to the live scale.
    let error = estimate * (8.0 * F64_UNIT_ROUNDOFF * ((width * input + rank) as f64 + 4.0));
    Norm { estimate, error }
}

fn certified_norm(
    a: &[f32],
    b: &[f32],
    rank: usize,
    width: usize,
    scale: f64,
    cap: Option<f64>,
) -> Result<Norm> {
    let qr = qr_norm(a, b, rank, width, scale);
    let ambiguous_cap = cap.is_some_and(|tau| {
        qr.upper() > tau && (qr.lower() <= tau || qr.error > 1e-5 * qr.estimate)
    });
    let severe = qr.error != 0.0 && qr.estimate <= 10.0 * qr.error;
    let overflow_risk = !qr.estimate.is_finite() || qr.crosses_f32_overflow();
    if severe || ambiguous_cap || overflow_risk {
        if width.saturating_mul(a.len()) > EXACT_PRODUCT_LIMIT {
            // Severe cancellation alone can still permit finite telemetry
            // when the QR interval certifies the requested cap.
            return if ambiguous_cap || overflow_risk || !(qr.upper() as f32).is_finite() {
                Err(Error::Internal(UNCERTIFIED.into()))
            } else {
                Ok(qr)
            };
        }
        let exact = exact_norm(a, b, rank, width, scale);
        if exact.crosses_f32_overflow() {
            return Err(Error::Internal(UNCERTIFIED.into()));
        }
        Ok(exact)
    } else {
        Ok(qr)
    }
}

pub(super) struct Fallback {
    pub(super) mask: Array,
    pub(super) param_index: usize,
    pub(super) scale: f32,
}

impl Fallback {
    pub(super) fn resolve(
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
        let rms_divisor = ops::sqrt_f64(width as f64);
        let cap = config.map(|clamp| {
            let divisor = match clamp.mode {
                DeltaNormMode::Abs => 1.0,
                DeltaNormMode::Rms => rms_divisor,
            };
            f64::from(clamp.threshold) * divisor
        });
        let mut factors = vec![1.0; mask.len()];
        let mut changed = vec![0.0; mask.len()];
        for (expert, _) in mask.iter().enumerate().filter(|(_, flag)| **flag != 0.0) {
            let av = read_slice(a, expert)?;
            let bv = read_slice(b, expert)?;
            let norm = certified_norm(&av, &bv, rank, width, scale, cap)?;
            let rms = norm.estimate / rms_divisor;
            stats.0 = stats.0.max(finite_frob(norm.estimate as f32)?);
            stats.1 = stats.1.max(rms as f32);
            if let Some(tau) = cap
                && norm.upper() > tau
            {
                factors[expert] =
                    rounded_clamp_factor(&av, &bv, rank, width, scale, norm.estimate, tau)?;
                changed[expert] = 1.0;
                stats.2 += 1;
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
// norm to either side of tau. Apply T2 arithmetic and retain the closest
// symmetric scale with a certified positive norm within the cap.
fn rounded_clamp_factor(
    a: &[f32],
    b: &[f32],
    rank: usize,
    width: usize,
    scale: f64,
    metric: f64,
    tau: f64,
) -> Result<f32> {
    let start = ops::sqrt_f64(tau / metric);
    let mut factor = (start as f32).min(1.0_f32.next_down());
    let mut best = None;
    let mut best_norm = 0.0;
    let mut av = Vec::with_capacity(a.len());
    let mut bv = Vec::with_capacity(b.len());
    for iteration in 0..16 {
        av.clear();
        bv.clear();
        av.extend(a.iter().map(|&v| ops::mul(v, factor)));
        bv.extend(b.iter().map(|&v| ops::mul(v, factor)));
        if av.iter().all(|&v| v == 0.0) || bv.iter().all(|&v| v == 0.0) {
            break;
        }
        let norm = certified_norm(&av, &bv, rank, width, scale, Some(tau))?;
        if norm.lower() > 0.0 && norm.upper() <= tau && norm.estimate > best_norm {
            best = Some(factor);
            best_norm = norm.estimate;
            if tau - norm.estimate <= 1e-5 * tau {
                break;
            }
        }
        let corrected = (f64::from(factor) * ops::sqrt_f64(tau / norm.estimate)) as f32;
        if iteration >= 11 && best.is_none() {
            // Secure a conservative candidate if rounding defeated refinement.
            factor = ops::mul(factor, 0.5);
        } else if corrected.is_finite() && corrected > 0.0 && corrected < 1.0 && corrected != factor
        {
            factor = corrected;
        } else if norm.upper() > tau || norm.estimate == 0.0 {
            factor = factor.next_down();
        } else {
            break;
        }
    }
    best.ok_or_else(|| Error::Internal(CLAMP_FAILED.into()))
}
