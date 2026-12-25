//! Optimizers as graphs of contracted ops: every update is bit-identical on both streams
//! and across runs (docs/FP_CONTRACT.md, autodiff). State lives in the optimizer; nothing
//! is global. Updates are computed in f32 and stored back in each parameter's dtype.

use crate::{Array, BinaryOp, Dtype, Error, Result};

fn scalar(v: f32, like: &Array) -> Result<Array> {
    Array::scalar(v, like.device())
}

fn bin(a: &Array, b: &Array, op: BinaryOp) -> Result<Array> {
    a.try_binary(b, op)
}

/// `p - lr * g` for every parameter.
pub fn sgd(params: &[Array], grads: &[Array], lr: f32) -> Result<Vec<Array>> {
    check(params, grads)?;
    params
        .iter()
        .zip(grads)
        .map(|(p, g)| {
            let (p32, g32) = (p.try_astype(Dtype::F32)?, g.try_astype(Dtype::F32)?);
            bin(&p32, &bin(&g32, &scalar(lr, p)?, BinaryOp::Mul)?, BinaryOp::Sub)?.try_astype(p.dtype())
        })
        .collect()
}

fn check(params: &[Array], grads: &[Array]) -> Result<()> {
    if params.len() != grads.len() || params.iter().zip(grads).any(|(p, g)| p.shape() != g.shape()) {
        return Err(Error::InvalidArgument("optimizer: parameters and gradients do not match".into()));
    }
    Ok(())
}

/// AdamW (decoupled weight decay), in f32:
/// m = b1 m + (1 - b1) g;  v = b2 v + (1 - b2) g^2;
/// p = p - lr * ((m / c1) / (sqrt(v / c2) + eps) + wd * p), with c1 = 1 - b1^t, c2 = 1 - b2^t
/// computed on the host by repeated f64 multiplication (no libm) and rounded to f32.
#[derive(Clone)]
pub struct AdamW {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    lr_mults: Option<Vec<f32>>,
    wd_mults: Option<Vec<f32>>,
    t: u32,
    m: Vec<Array>,
    v: Vec<Array>,
}

impl AdamW {
    /// State (zeros, f32) for `params`.
    pub fn new(params: &[Array], lr: f32, weight_decay: f32) -> Result<AdamW> {
        let zeros = |p: &Array| Array::scalar(0.0, p.device())?.try_broadcast_to(p.shape())?.try_contiguous();
        Ok(AdamW {
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            weight_decay,
            lr_mults: None,
            wd_mults: None,
            t: 0,
            m: params.iter().map(zeros).collect::<Result<_>>()?,
            v: params.iter().map(zeros).collect::<Result<_>>()?,
        })
    }

    /// Optional per-parameter learning-rate multipliers (`docs/FP_CONTRACT_DORA.md` §1).
    pub fn lr_mults(&self) -> Option<&[f32]> {
        self.lr_mults.as_deref()
    }

    /// Install per-parameter learning-rate multipliers (`lr_k = reference::ops::mul(self.lr, mults[k])`
    /// when `mults[k] != 1.0`, `self.lr` when `mults[k] == 1.0`). Fails closed if `mults.len()`
    /// mismatches parameter count or any multiplier is negative or non-finite.
    pub fn set_lr_mults(&mut self, mults: Vec<f32>) -> Result<()> {
        if mults.len() != self.m.len() {
            return Err(Error::InvalidArgument(format!(
                "AdamW: lr_mults length {} does not match parameter count {}",
                mults.len(),
                self.m.len()
            )));
        }
        if let Some((i, &c)) = mults.iter().enumerate().find(|(_, c)| !(c.is_finite() && **c >= 0.0)) {
            return Err(Error::InvalidArgument(format!("AdamW: lr_mults[{i}] = {c} must be finite and >= 0")));
        }
        self.lr_mults = Some(mults);
        Ok(())
    }

    /// Clear per-parameter learning-rate multipliers (restoring uniform `self.lr`).
    pub fn clear_lr_mults(&mut self) {
        self.lr_mults = None;
    }

    /// Builder form of [`AdamW::set_lr_mults`].
    pub fn with_lr_mults(mut self, mults: Vec<f32>) -> Result<Self> {
        self.set_lr_mults(mults)?;
        Ok(self)
    }

    /// Optional per-parameter weight-decay multipliers (`docs/FP_CONTRACT_DORA.md` §1).
    pub fn wd_mults(&self) -> Option<&[f32]> {
        self.wd_mults.as_deref()
    }

    /// Install per-parameter weight-decay multipliers (`wd_k = reference::ops::mul(self.weight_decay, mults[k])`
    /// when `mults[k] != 1.0`, `self.weight_decay` when `mults[k] == 1.0`, `0.0` when `mults[k] == 0.0`).
    /// Fails closed if `mults.len()` mismatches parameter count or any multiplier is negative or non-finite.
    pub fn set_wd_mults(&mut self, mults: Vec<f32>) -> Result<()> {
        if mults.len() != self.m.len() {
            return Err(Error::InvalidArgument(format!(
                "AdamW: wd_mults length {} does not match parameter count {}",
                mults.len(),
                self.m.len()
            )));
        }
        if let Some((i, &c)) = mults.iter().enumerate().find(|(_, c)| !(c.is_finite() && **c >= 0.0)) {
            return Err(Error::InvalidArgument(format!("AdamW: wd_mults[{i}] = {c} must be finite and >= 0")));
        }
        self.wd_mults = Some(mults);
        Ok(())
    }

    /// Clear per-parameter weight-decay multipliers (restoring uniform `self.weight_decay`).
    pub fn clear_wd_mults(&mut self) {
        self.wd_mults = None;
    }

    /// Builder form of [`AdamW::set_wd_mults`].
    pub fn with_wd_mults(mut self, mults: Vec<f32>) -> Result<Self> {
        self.set_wd_mults(mults)?;
        Ok(self)
    }

    /// Steps taken.
    pub fn steps(&self) -> u32 {
        self.t
    }

    /// First and second moment buffers `(m, v)` in parameter order (`F32`).
    pub fn moments(&self) -> (&[Array], &[Array]) {
        (&self.m, &self.v)
    }

    /// Reconstruct an [`AdamW`] optimizer from persisted state (`docs/FP_CONTRACT_LORA_RESUME.md`).
    /// Validates moment counts, `F32` dtypes, matching shapes/devices, finite hyperparameters
    /// (`lr >= 0`, `b1, b2 in [0, 1)`, `eps > 0`, `weight_decay >= 0`), and optional per-parameter
    /// multipliers before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        t: u32,
        m: Vec<Array>,
        v: Vec<Array>,
        lr: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        weight_decay: f32,
        lr_mults: Option<Vec<f32>>,
        wd_mults: Option<Vec<f32>>,
    ) -> Result<Self> {
        let bad = |reason: String| Error::InvalidArgument(format!("AdamW::from_state: {reason}"));
        if m.len() != v.len() {
            return Err(bad(format!("m length {} does not match v length {}", m.len(), v.len())));
        }
        for (k, (mk, vk)) in m.iter().zip(&v).enumerate() {
            if mk.dtype() != Dtype::F32 {
                return Err(bad(format!("m[{k}] has dtype {:?}, expected F32", mk.dtype())));
            }
            if vk.dtype() != Dtype::F32 {
                return Err(bad(format!("v[{k}] has dtype {:?}, expected F32", vk.dtype())));
            }
            if mk.shape() != vk.shape() {
                return Err(bad(format!("moment {k} shape mismatch: m {:?} vs v {:?}", mk.shape(), vk.shape())));
            }
            if mk.device() != vk.device() {
                return Err(bad(format!("moment {k} device mismatch: m {:?} vs v {:?}", mk.device(), vk.device())));
            }
        }
        Self::validate_hyperparameters(lr, b1, b2, eps, weight_decay, "AdamW::from_state")?;
        if let Some(ref ms) = lr_mults {
            if ms.len() != m.len() {
                return Err(bad(format!("lr_mults length {} does not match parameter count {}", ms.len(), m.len())));
            }
            if let Some((i, &c)) = ms.iter().enumerate().find(|(_, c)| !(c.is_finite() && **c >= 0.0)) {
                return Err(bad(format!("lr_mults[{i}] = {c} must be finite and >= 0")));
            }
        }
        if let Some(ref ms) = wd_mults {
            if ms.len() != m.len() {
                return Err(bad(format!("wd_mults length {} does not match parameter count {}", ms.len(), m.len())));
            }
            if let Some((i, &c)) = ms.iter().enumerate().find(|(_, c)| !(c.is_finite() && **c >= 0.0)) {
                return Err(bad(format!("wd_mults[{i}] = {c} must be finite and >= 0")));
            }
        }
        Ok(AdamW { lr, b1, b2, eps, weight_decay, lr_mults, wd_mults, t, m, v })
    }

    pub(crate) fn validate_hyperparameters(lr: f32, b1: f32, b2: f32, eps: f32, weight_decay: f32, context: &str) -> Result<()> {
        let bad = |reason: String| Error::InvalidArgument(format!("{context}: {reason}"));
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(bad(format!("lr {lr} must be finite and >= 0")));
        }
        if !(b1.is_finite() && (0.0..1.0).contains(&b1)) {
            return Err(bad(format!("b1 {b1} must be finite and in [0, 1)")));
        }
        if !(b2.is_finite() && (0.0..1.0).contains(&b2)) {
            return Err(bad(format!("b2 {b2} must be finite and in [0, 1)")));
        }
        if !(eps.is_finite() && eps > 0.0) {
            return Err(bad(format!("eps {eps} must be finite and > 0")));
        }
        if !(weight_decay.is_finite() && weight_decay >= 0.0) {
            return Err(bad(format!("weight_decay {weight_decay} must be finite and >= 0")));
        }
        Ok(())
    }

    /// One update: returns the new parameters (lazy) and advances the state. Evaluate the
    /// returned parameters each step to keep graphs short (the state is evaluated with them:
    /// arrays held outside the graph are always materialised).
    pub fn step(&mut self, params: &[Array], grads: &[Array]) -> Result<Vec<Array>> {
        check(params, grads)?;
        if params.len() != self.m.len() || params.len() != self.v.len() {
            return Err(Error::InvalidArgument("AdamW: parameter count changed".into()));
        }
        for (k, (p, g)) in params.iter().zip(grads).enumerate() {
            if p.shape() != self.m[k].shape() || p.shape() != self.v[k].shape() {
                return Err(Error::InvalidArgument(format!(
                    "AdamW: parameter {k} shape {:?} does not match moment shape {:?}",
                    p.shape(), self.m[k].shape()
                )));
            }
            if p.device() != self.m[k].device() || p.device() != self.v[k].device() || g.device() != p.device() {
                return Err(Error::InvalidArgument(format!(
                    "AdamW: parameter {k} device {:?} does not match gradient/moment device",
                    p.device()
                )));
            }
        }
        let next_t = self.t.checked_add(1).ok_or_else(|| Error::InvalidArgument("AdamW: step counter overflowed u32".into()))?;
        if !self.lr.is_finite() {
            return Err(Error::InvalidArgument(format!("AdamW: base lr {} is not finite", self.lr)));
        }
        let lr_ks: Vec<f32> = match &self.lr_mults {
            None => vec![self.lr; params.len()],
            Some(ms) => {
                let mut out_lrs = Vec::with_capacity(ms.len());
                for (k, &c) in ms.iter().enumerate() {
                    let lk = if c == 1.0 { self.lr } else { reference::ops::mul(self.lr, c) };
                    if !lk.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "AdamW: effective lr (lr={} * lr_mults[{k}]={c}) overflowed f32",
                            self.lr
                        )));
                    }
                    out_lrs.push(lk);
                }
                out_lrs
            }
        };
        if !self.weight_decay.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "AdamW: base weight_decay {} is not finite",
                self.weight_decay
            )));
        }
        let wd_ks: Vec<f32> = match &self.wd_mults {
            None => vec![self.weight_decay; params.len()],
            Some(ms) => {
                let mut out_wds = Vec::with_capacity(ms.len());
                for (k, &c) in ms.iter().enumerate() {
                    let wk = if c == 1.0 {
                        self.weight_decay
                    } else if c == 0.0 {
                        0.0
                    } else {
                        reference::ops::mul(self.weight_decay, c)
                    };
                    if !wk.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "AdamW: effective weight_decay (weight_decay={} * wd_mults[{k}]={c}) overflowed f32",
                            self.weight_decay
                        )));
                    }
                    out_wds.push(wk);
                }
                out_wds
            }
        };
        let pow = |b: f32| (0..next_t).fold(1.0f64, |acc, _| acc * f64::from(b));
        let (c1, c2) = ((1.0 - pow(self.b1)) as f32, (1.0 - pow(self.b2)) as f32);
        let mut new_m = Vec::with_capacity(params.len());
        let mut new_v = Vec::with_capacity(params.len());
        let mut out = Vec::with_capacity(params.len());
        for (k, (p, g)) in params.iter().zip(grads).enumerate() {
            let s = |v: f32| scalar(v, p);
            let (p32, g32) = (p.try_astype(Dtype::F32)?, g.try_astype(Dtype::F32)?);
            let m = bin(&bin(&self.m[k], &s(self.b1)?, BinaryOp::Mul)?, &bin(&g32, &s(1.0 - self.b1)?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let g2 = bin(&g32, &g32, BinaryOp::Mul)?;
            let v = bin(&bin(&self.v[k], &s(self.b2)?, BinaryOp::Mul)?, &bin(&g2, &s(1.0 - self.b2)?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let mhat = bin(&m, &s(c1)?, BinaryOp::Div)?;
            let denom = bin(&bin(&v, &s(c2)?, BinaryOp::Div)?.try_sqrt()?, &s(self.eps)?, BinaryOp::Add)?;
            let upd = bin(&bin(&mhat, &denom, BinaryOp::Div)?, &bin(&p32, &s(wd_ks[k])?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let np = bin(&p32, &bin(&upd, &s(lr_ks[k])?, BinaryOp::Mul)?, BinaryOp::Sub)?.try_astype(p.dtype())?;
            new_m.push(m);
            new_v.push(v);
            out.push(np);
        }
        self.t = next_t;
        self.m = new_m;
        self.v = new_v;
        Ok(out)
    }

    /// The optimizer state arrays (evaluate them with the parameters each step).
    pub fn state(&self) -> Vec<&Array> {
        self.m.iter().chain(&self.v).collect()
    }
}

/// Global gradient norm (docs/FP_CONTRACT.md "Autodiff", gradient norm): `sqrt(S)` with
/// `S = tree-sum([s_1, .., s_P])` over the tensors in the given order and
/// `s_p = tree-sum(f32(g_p) * f32(g_p))` over each tensor's elements in row-major order
/// (one flattened row, the fixed reduction tree). A 0-d f32 graph: bit-identical on both
/// streams. `Err` for an empty list.
pub fn grad_norm(grads: &[Array]) -> Result<Array> {
    let Some(first) = grads.first() else {
        return Err(Error::InvalidArgument("grad_norm of no tensors".into()));
    };
    let dev = first.device();
    let mut parts = vec![];
    for g in grads {
        if g.device() != dev {
            return Err(Error::InvalidArgument("grad_norm: tensors on different devices".into()));
        }
        let g = g.try_astype(Dtype::F32)?.try_reshape(&[g.size()])?;
        parts.push(bin(&g, &g, BinaryOp::Mul)?.try_sum(-1)?.try_reshape(&[1])?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)?.try_sum(-1)?.try_sqrt()
}

/// Learning-rate decay curve after any linear warmup (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LrScheduleKind {
    #[default]
    Constant,
    Cosine,
    Linear,
}

impl LrScheduleKind {
    /// Canonical lowercase name (`"constant"`, `"cosine"`, `"linear"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Cosine => "cosine",
            Self::Linear => "linear",
        }
    }
}

impl std::str::FromStr for LrScheduleKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "constant" | "const" => Ok(Self::Constant),
            "cosine" | "cos" => Ok(Self::Cosine),
            "linear" | "lin" => Ok(Self::Linear),
            other => Err(Error::InvalidArgument(format!(
                "unknown --lr-schedule {other:?} (expected constant, cosine, or linear)"
            ))),
        }
    }
}

/// Deterministic host IEEE-754 `f64` learning-rate schedule (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LrSchedule {
    pub kind: LrScheduleKind,
    pub max_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl LrSchedule {
    /// Validate and construct an [`LrSchedule`].
    pub fn new(kind: LrScheduleKind, max_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Result<Self> {
        if !max_lr.is_finite() || max_lr < 0.0 {
            return Err(Error::InvalidArgument(format!("max_lr {max_lr} must be finite and >= 0")));
        }
        if !min_lr.is_finite() || min_lr < 0.0 || min_lr > max_lr {
            return Err(Error::InvalidArgument(format!("min_lr {min_lr} must be finite and in [0, max_lr ({max_lr})]")));
        }
        Ok(Self { kind, max_lr, min_lr, warmup_steps, total_steps })
    }

    /// Learning rate for `0`-indexed optimiser step `step` (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.kind == LrScheduleKind::Constant && self.warmup_steps == 0 {
            return self.max_lr;
        }
        if step < self.warmup_steps {
            let frac = (step + 1) as f64 / self.warmup_steps as f64;
            return (frac * f64::from(self.max_lr)) as f32;
        }
        if self.kind == LrScheduleKind::Constant {
            return self.max_lr;
        }
        let peak_step = self.warmup_steps.saturating_sub(1);
        if self.total_steps <= peak_step + 1 {
            return if self.total_steps <= 1 && self.warmup_steps == 0 && step == 0 { self.max_lr } else { self.min_lr };
        }
        if step >= self.total_steps - 1 {
            return self.min_lr;
        }
        let span = (self.total_steps - 1 - peak_step) as f64;
        let p = (step - peak_step) as f64 / span;
        let hi = f64::from(self.max_lr);
        let lo = f64::from(self.min_lr);
        match self.kind {
            LrScheduleKind::Constant => self.max_lr,
            LrScheduleKind::Linear => (lo + (1.0 - p) * (hi - lo)) as f32,
            LrScheduleKind::Cosine => {
                let (_, c) = reference::rope::sin_cos_f64(reference::rope::PI * p);
                (lo + 0.5 * (1.0 + c) * (hi - lo)) as f32
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn lr_schedule_endpoints_monotonicity_and_validation() {
        assert!(LrSchedule::new(LrScheduleKind::Cosine, -1e-4, 0.0, 0, 10).is_err());
        assert!(LrSchedule::new(LrScheduleKind::Cosine, 1e-4, 2e-4, 0, 10).is_err());
        assert!(LrSchedule::new(LrScheduleKind::Cosine, f32::NAN, 0.0, 0, 10).is_err());
        assert_eq!("cosine".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Cosine);
        assert_eq!("LINEAR".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Linear);
        assert_eq!("constant".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Constant);
        assert!("exponential".parse::<LrScheduleKind>().is_err());

        // Constant without warmup returns max_lr bit-for-bit.
        let c = LrSchedule::new(LrScheduleKind::Constant, 2e-4, 0.0, 0, 50).unwrap();
        for s in [0, 1, 49, 100] {
            assert_eq!(c.lr_at(s).to_bits(), 2e-4f32.to_bits());
        }

        // Cosine with warmup = 4, total = 14: steps 0..3 warm linearly to max_lr at step 3,
        // then decay monotonically to min_lr at step 13 (and clamp at min_lr beyond).
        let cos = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 4, 14).unwrap();
        assert_eq!(cos.lr_at(0), 2.5e-4);
        assert_eq!(cos.lr_at(1), 5.0e-4);
        assert_eq!(cos.lr_at(2), 7.5e-4);
        assert_eq!(cos.lr_at(3).to_bits(), 1e-3f32.to_bits());
        let mut prev = cos.lr_at(3);
        for s in 4..14 {
            let cur = cos.lr_at(s);
            assert!(cur < prev, "cosine did not decrease at step {s}: {cur} >= {prev}");
            prev = cur;
        }
        // Midpoint of decay (step 8: p = 0.5, cos(pi/2) = 0 -> midpoint 5.5e-4)
        assert!((cos.lr_at(8) - 5.5e-4).abs() < 1e-9);
        assert_eq!(cos.lr_at(13).to_bits(), 1e-4f32.to_bits());
        assert_eq!(cos.lr_at(20).to_bits(), 1e-4f32.to_bits());

        // Linear without warmup: step 0 = max_lr, midpoint = average, step T-1 = min_lr.
        let lin = LrSchedule::new(LrScheduleKind::Linear, 1e-3, 2e-4, 0, 5).unwrap();
        assert_eq!(lin.lr_at(0).to_bits(), 1e-3f32.to_bits());
        assert!((lin.lr_at(2) - 6e-4).abs() < 1e-9);
        assert_eq!(lin.lr_at(4).to_bits(), 2e-4f32.to_bits());
    }

    #[test]
    fn adamw_from_state() {
        let m0 = Array::from_slice(&[1.0, -0.0], &[2], crate::Device::Cpu).unwrap();
        let v0 = Array::from_slice(&[0.25, 0.5], &[2], crate::Device::Cpu).unwrap();
        let ok = AdamW::from_state(3, vec![m0.clone()], vec![v0.clone()], 1e-3, 0.9, 0.999, 1e-8, 0.01, Some(vec![2.0]), Some(vec![0.0])).unwrap();
        assert_eq!(ok.steps(), 3);
        assert_eq!(ok.moments().0.len(), 1);
        assert_eq!(ok.moments().1.len(), 1);
        assert_eq!(ok.moments().0[0].to_bits().unwrap(), m0.to_bits().unwrap());
        assert_eq!(ok.lr_mults(), Some(&[2.0][..]));
        assert_eq!(ok.wd_mults(), Some(&[0.0][..]));

        let err_msg = |r: Result<AdamW>| r.err().unwrap().to_string();
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![], 1e-3, 0.9, 0.999, 1e-8, 0.0, None, None)).contains("AdamW::from_state:"));
        let f16 = m0.try_astype(Dtype::F16).unwrap();
        assert!(err_msg(AdamW::from_state(0, vec![f16.clone()], vec![v0.clone()], 1e-3, 0.9, 0.999, 1e-8, 0.0, None, None)).contains("AdamW::from_state:"));
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![f16], 1e-3, 0.9, 0.999, 1e-8, 0.0, None, None)).contains("AdamW::from_state:"));
        let bad_shape = Array::from_slice(&[0.0, 0.0, 0.0], &[3], crate::Device::Cpu).unwrap();
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![bad_shape], 1e-3, 0.9, 0.999, 1e-8, 0.0, None, None)).contains("AdamW::from_state:"));
        for (lr, b1, b2, eps, wd) in [
            (-1.0, 0.9, 0.999, 1e-8, 0.0),
            (f32::NAN, 0.9, 0.999, 1e-8, 0.0),
            (1e-3, 1.0, 0.999, 1e-8, 0.0),
            (1e-3, -0.1, 0.999, 1e-8, 0.0),
            (1e-3, 0.9, 1.0, 1e-8, 0.0),
            (1e-3, 0.9, 0.999, 0.0, 0.0),
            (1e-3, 0.9, 0.999, 1e-8, -0.01),
        ] {
            assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![v0.clone()], lr, b1, b2, eps, wd, None, None)).contains("AdamW::from_state:"));
        }
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![v0.clone()], 1e-3, 0.9, 0.999, 1e-8, 0.0, Some(vec![]), None)).contains("AdamW::from_state:"));
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![v0.clone()], 1e-3, 0.9, 0.999, 1e-8, 0.0, Some(vec![-1.0]), None)).contains("AdamW::from_state:"));
        assert!(err_msg(AdamW::from_state(0, vec![m0.clone()], vec![v0.clone()], 1e-3, 0.9, 0.999, 1e-8, 0.0, None, Some(vec![f32::INFINITY]))).contains("AdamW::from_state:"));
    }

    #[test]
    fn adamw_step_rejects_nonfinite_lr_and_weight_decay_on_none_paths() {
        let p0 = Array::from_slice(&[1.25f32, -2.5], &[2], crate::Device::Cpu).unwrap();
        let g0 = Array::from_slice(&[0.5f32, -0.75], &[2], crate::Device::Cpu).unwrap();
        let params = std::slice::from_ref(&p0);
        let grads = std::slice::from_ref(&g0);

        let snapshot_moments = |opt: &AdamW| -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
            let (m, v) = opt.moments();
            (
                m.iter().map(|a| a.to_bits().unwrap()).collect(),
                v.iter().map(|a| a.to_bits().unwrap()).collect(),
            )
        };

        let assert_invalid_arg = |res: Result<Vec<Array>>, expected: &str| match res {
            Err(Error::InvalidArgument(msg)) => assert_eq!(msg, expected),
            Ok(_) => panic!("expected Err(InvalidArgument({expected:?})), got Ok"),
            Err(other) => panic!("expected Err(InvalidArgument({expected:?})), got Err({other:?})"),
        };

        // 1. Fresh optimizer (t == 0, lr_mults = None, wd_mults = None): reject NaN, +inf, -inf.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut opt_lr = AdamW::new(params, bad, 0.01).unwrap();
            assert_eq!(opt_lr.lr_mults(), None);
            assert_eq!(opt_lr.wd_mults(), None);
            let before = snapshot_moments(&opt_lr);
            assert_invalid_arg(opt_lr.step(params, grads), &format!("AdamW: base lr {bad} is not finite"));
            assert_eq!(opt_lr.steps(), 0);
            assert_eq!(snapshot_moments(&opt_lr), before);

            let mut opt_wd = AdamW::new(params, 1e-3, bad).unwrap();
            assert_eq!(opt_wd.lr_mults(), None);
            assert_eq!(opt_wd.wd_mults(), None);
            let before = snapshot_moments(&opt_wd);
            assert_invalid_arg(
                opt_wd.step(params, grads),
                &format!("AdamW: base weight_decay {bad} is not finite"),
            );
            assert_eq!(opt_wd.steps(), 0);
            assert_eq!(snapshot_moments(&opt_wd), before);
        }

        // 2. Stepped optimizer (t == 1, non-zero m/v, lr_mults = None, wd_mults = None):
        //    failed non-finite steps must leave t, m, v untouched and subsequent finite step
        //    must remain 0-ULP bit-identical to an untouched baseline.
        let mut opt = AdamW::new(params, 1e-2, 0.01).unwrap();
        let mut baseline = AdamW::new(params, 1e-2, 0.01).unwrap();
        let p1 = opt.step(params, grads).unwrap();
        let p1_base = baseline.step(params, grads).unwrap();
        assert_eq!(p1[0].to_bits().unwrap(), p1_base[0].to_bits().unwrap());
        assert_eq!(opt.steps(), 1);
        let before = snapshot_moments(&opt);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            opt.lr = bad;
            opt.weight_decay = 0.01;
            assert_invalid_arg(opt.step(&p1, grads), &format!("AdamW: base lr {bad} is not finite"));
            assert_eq!(opt.steps(), 1);
            assert_eq!(snapshot_moments(&opt), before);

            opt.lr = 1e-2;
            opt.weight_decay = bad;
            assert_invalid_arg(
                opt.step(&p1, grads),
                &format!("AdamW: base weight_decay {bad} is not finite"),
            );
            assert_eq!(opt.steps(), 1);
            assert_eq!(snapshot_moments(&opt), before);
        }

        // Mixed Some/None combinations also fail closed with the same error strings and untouched state.
        let mut opt_lr_none_wd_some = opt.clone().with_wd_mults(vec![1.0]).unwrap();
        opt_lr_none_wd_some.lr = f32::NEG_INFINITY;
        opt_lr_none_wd_some.weight_decay = 0.01;
        assert_invalid_arg(
            opt_lr_none_wd_some.step(&p1, grads),
            "AdamW: base lr -inf is not finite",
        );
        assert_eq!(opt_lr_none_wd_some.steps(), 1);
        assert_eq!(snapshot_moments(&opt_lr_none_wd_some), before);

        let mut opt_lr_some_wd_none = opt.clone().with_lr_mults(vec![1.0]).unwrap();
        opt_lr_some_wd_none.lr = 1e-2;
        opt_lr_some_wd_none.weight_decay = f32::INFINITY;
        assert_invalid_arg(
            opt_lr_some_wd_none.step(&p1, grads),
            "AdamW: base weight_decay inf is not finite",
        );
        assert_eq!(opt_lr_some_wd_none.steps(), 1);
        assert_eq!(snapshot_moments(&opt_lr_some_wd_none), before);

        // Restoring finite hparams produces a 0-ULP identical next step.
        opt.lr = 1e-2;
        opt.weight_decay = 0.01;
        let p2 = opt.step(&p1, grads).unwrap();
        let p2_base = baseline.step(&p1_base, grads).unwrap();
        assert_eq!(opt.steps(), 2);
        assert_eq!(p2[0].to_bits().unwrap(), p2_base[0].to_bits().unwrap());
        assert_eq!(snapshot_moments(&opt), snapshot_moments(&baseline));

        // 3. Empty parameter list also fails closed before incrementing t.
        let mut opt_empty = AdamW::new(&[], f32::NAN, 0.0).unwrap();
        assert_invalid_arg(opt_empty.step(&[], &[]), "AdamW: base lr NaN is not finite");
        assert_eq!(opt_empty.steps(), 0);
        opt_empty.lr = 1e-3;
        opt_empty.weight_decay = f32::NEG_INFINITY;
        assert_invalid_arg(opt_empty.step(&[], &[]), "AdamW: base weight_decay -inf is not finite");
        assert_eq!(opt_empty.steps(), 0);
    }
}
