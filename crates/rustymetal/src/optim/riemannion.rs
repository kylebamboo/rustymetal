//! Single tangent-buffer optimizer for dense LoRA factors in canonical A, B order.

use super::riemannion_ops::{
    Pivot, Qr, Tangent, checked, direction, factor_tangent, finite, mgs_qr, momentum, retract,
    scaled, zeros,
};
use crate::{Array, Dtype, Error, Result};
use reference::{fp, ops};

pub const RIEMANNION_MATH_VERSION: usize = 1;
pub const RIEMANNION_BETA: f32 = f32::from_bits(0x3f66_6666);
pub const RIEMANNION_NS_STEPS: usize = 5;
pub const RIEMANNION_FULL_RANK: &str = "riemannion requires full-rank LoRA factors";
pub const RIEMANNION_NONFINITE: &str = "riemannion step refused: non-finite input or intermediate";
pub const RIEMANNION_DECAY: &str = "riemannion step refused: non-positive decay factor";
pub const RIEMANNION_RETRACTION: &str = "riemannion step refused: rank-deficient retraction";

#[derive(Clone, Copy, Debug, Default)]
pub struct RiemannionConfig {
    pub weight_decay: f32,
    pub grad_clip: Option<f32>,
}

impl RiemannionConfig {
    pub(crate) fn validate(self, lr: f32) -> Result<()> {
        if !lr.is_finite() || !self.weight_decay.is_finite() {
            return Err(Error::InvalidArgument(
                "riemannion learning rate and weight decay must be finite".into(),
            ));
        }
        if let Some(c) = self.grad_clip
            && (!c.is_normal() || c <= 0.0)
        {
            return Err(Error::InvalidArgument(
                "riemannion gradient clip must be positive and normal".into(),
            ));
        }
        if lr < 0.0 || self.weight_decay < 0.0 {
            return Err(Error::InvalidArgument(
                "riemannion learning rate and weight decay must be nonnegative".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Riemannion {
    pub lr: f32,
    config: RiemannionConfig,
    steps: u32,
    m: Vec<Array>,
}

/// Evaluated tensors at reference boundaries for the Exact integration fixture.
#[doc(hidden)]
#[derive(Default)]
pub struct RiemannionTrace {
    pub pair: usize,
    pub projected: Option<[Array; 2]>,
    pub clipped: Option<[Array; 2]>,
    pub momentum: Option<[Array; 2]>,
    pub ns_cores: Vec<Array>,
    pub direction: Option<[Array; 2]>,
}

fn geometry(params: &[Array]) -> Result<()> {
    if params.is_empty() || !params.len().is_multiple_of(2) {
        return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
    }
    for [a, b] in params.as_chunks::<2>().0 {
        if let ([r, input], [out, rb]) = (a.shape(), b.shape())
            && r == rb
            && *r > 0
            && r <= input
            && r <= out
            && a.dtype() == Dtype::F32
            && b.dtype() == Dtype::F32
            && a.device() == params[0].device()
            && b.device() == a.device()
        {
            continue;
        }
        return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
    }
    Ok(())
}

fn bases(a: &Array, b: &Array) -> Result<(Qr, Qr)> {
    Ok((mgs_qr(b, Pivot::Start)?, mgs_qr(&a.try_t()?, Pivot::Start)?))
}

fn check_like(params: &[Array], arrays: &[Array]) -> Result<()> {
    super::check(params, arrays)?;
    if params
        .iter()
        .zip(arrays)
        .any(|(p, a)| p.device() != a.device() || a.dtype() != Dtype::F32)
    {
        return Err(Error::InvalidArgument(
            "riemannion: parameter, gradient and momentum device and dtype must agree".into(),
        ));
    }
    Ok(())
}

impl Riemannion {
    pub fn new(params: &[Array], lr: f32, config: RiemannionConfig) -> Result<Self> {
        config.validate(lr)?;
        Self::validate_full_rank_pairs(params)?;
        let m = params.iter().map(zeros).collect::<Result<_>>()?;
        Ok(Self {
            lr,
            config,
            steps: 0,
            m,
        })
    }

    pub fn validate_full_rank_pairs(params: &[Array]) -> Result<()> {
        geometry(params)?;
        for [a, b] in params.as_chunks::<2>().0 {
            bases(a, b)?;
        }
        Ok(())
    }

    pub fn from_state(
        params: &[Array],
        lr: f32,
        config: RiemannionConfig,
        steps: u32,
        m: Vec<Array>,
    ) -> Result<Self> {
        config.validate(lr)?;
        Self::validate_full_rank_pairs(params)?;
        check_like(params, &m)?;
        for x in &m {
            super::riemannion_ops::max_abs(x)?;
        }
        Ok(Self {
            lr,
            config,
            steps,
            m,
        })
    }

    pub fn config(&self) -> RiemannionConfig {
        self.config
    }
    pub fn steps(&self) -> u32 {
        self.steps
    }
    pub fn momentum(&self) -> &[Array] {
        &self.m
    }

    pub fn step_pairs(&mut self, params: &[Array], grads: &[Array]) -> Result<Vec<Array>> {
        self.step(params, grads, None)
    }

    #[doc(hidden)]
    pub fn step_pairs_traced(
        &mut self,
        params: &[Array],
        grads: &[Array],
        trace: &mut RiemannionTrace,
    ) -> Result<Vec<Array>> {
        self.step(params, grads, Some(trace))
    }

    fn step(
        &mut self,
        params: &[Array],
        grads: &[Array],
        mut trace: Option<&mut RiemannionTrace>,
    ) -> Result<Vec<Array>> {
        geometry(params)?;
        check_like(params, grads)?;
        check_like(params, &self.m)?;
        finite(self.lr)?;
        self.config.validate(self.lr)?;
        let next_step = self
            .steps
            .checked_add(1)
            .ok_or_else(|| Error::Unsupported("more than 2^32 optimizer steps".into()))?;
        for x in params.iter().chain(grads).chain(&self.m) {
            super::riemannion_ops::max_abs(x)?;
        }
        let decay = finite(ops::sub(
            1.0,
            finite(ops::mul(self.lr, self.config.weight_decay))?,
        ))?;
        if decay <= 0.0 {
            return Err(Error::Internal(RIEMANNION_DECAY.into()));
        }
        let factors = params.as_chunks::<2>().0;
        let gradients = grads.as_chunks::<2>().0;
        let (tangents, clip_scale) = if let Some(c) = self.config.grad_clip {
            let tangents = factors
                .iter()
                .zip(gradients)
                .map(|([a, b], [ga, gb])| {
                    let (l, r) = bases(a, b)?;
                    factor_tangent(&l, &r, ga, gb)
                })
                .collect::<Result<Vec<_>>>()?;
            let norm = super::grad_norm_impl(tangents.iter().flatten(), true)?;
            let n = finite(norm.to_vec()?[0])?;
            (tangents, if n > c { Some(ops::div(c, n)) } else { None })
        } else {
            (Vec::new(), None)
        };
        let mut tangents = tangents.into_iter();
        let mut next = Vec::with_capacity(params.len());
        let mut next_m = Vec::with_capacity(params.len());
        for (i, (([a, b], [ga, gb]), [ma, mb])) in factors
            .iter()
            .zip(gradients)
            .zip(self.m.as_chunks::<2>().0)
            .enumerate()
        {
            let (l, r) = bases(a, b)?;
            let grad = match tangents.next() {
                Some(g) => g,
                None => factor_tangent(&l, &r, ga, gb)?,
            };
            let capture = trace.as_deref_mut().filter(|t| t.pair == i);
            let (pair, m) =
                self.step_one(a, b, (l.q, r.q), grad, [ma, mb], clip_scale, decay, capture)?;
            next.extend(pair);
            next_m.extend(m);
        }
        self.m = next_m;
        self.steps = next_step;
        Ok(next)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_one(
        &self,
        a: &Array,
        b: &Array,
        (u, v): (Array, Array),
        grad: Tangent,
        [ma, mb]: [&Array; 2],
        clip_scale: Option<f32>,
        decay: f32,
        trace: Option<&mut RiemannionTrace>,
    ) -> Result<(Tangent, Tangent)> {
        let dir = {
            let projected = trace.as_ref().map(|_| grad.clone());
            let g = match clip_scale {
                Some(s) => [scaled(&grad[0], s)?, scaled(&grad[1], s)?],
                None => grad,
            };
            let m = [
                momentum(ma, &g[0], RIEMANNION_BETA)?,
                momentum(mb, &g[1], RIEMANNION_BETA)?,
            ];
            if let Some(t) = trace {
                t.projected = projected;
                t.clipped = Some(g);
                t.momentum = Some(m.clone());
                t.ns_cores.clear();
                let d = direction(&u, &v, m, RIEMANNION_NS_STEPS, |x| {
                    t.ns_cores.push(x.clone())
                })?;
                t.direction = Some(d.clone());
                d
            } else {
                drop(g);
                direction(&u, &v, m, RIEMANNION_NS_STEPS, |_| {})?
            }
        };
        let ([a_next, b_next], [ma_next, mb_next]) =
            retract(a, b, &u, &v, &dir, fp::flush(self.lr), decay)?;
        Ok((
            [checked(a_next)?, checked(b_next)?],
            [checked(ma_next)?, checked(mb_next)?],
        ))
    }
}
