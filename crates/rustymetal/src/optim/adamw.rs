use super::{bin, check, scalar};
use crate::{Array, BinaryOp, Dtype, Error, Result};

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
