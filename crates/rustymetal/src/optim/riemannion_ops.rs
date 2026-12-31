//! Exact QR, triangular substitution and tangent geometry for math version 1.

use super::{RIEMANNION_FULL_RANK, RIEMANNION_NONFINITE, RIEMANNION_RETRACTION, bin, scalar};
use crate::{Array, BinaryOp, Error, Result};
use BinaryOp::{Add, Div, Mul, Sub};
use reference::ops;

pub(super) fn finite(x: f32) -> Result<f32> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::Internal(RIEMANNION_NONFINITE.into()))
    }
}

fn scalar_value(x: &Array) -> Result<f32> {
    finite(x.to_vec()?[0])
}

pub(super) fn max_abs(x: &Array) -> Result<f32> {
    scalar_value(&x.try_reshape(&[x.size()])?.try_abs()?.try_max(-1)?)
}

/// Evaluate the tensor and detach its producer graph before moving to the next operation.
pub(super) fn checked(x: Array) -> Result<Array> {
    max_abs(&x)?;
    Ok(x)
}

pub(super) fn scaled(x: &Array, c: f32) -> Result<Array> {
    checked(bin(x, &scalar(c, x)?, Mul)?)
}

pub(super) fn mm(a: &Array, b: &Array) -> Result<Array> {
    checked(a.try_matmul(b)?)
}

pub(super) fn zeros(like: &Array) -> Result<Array> {
    // Materialize even the one-element case so that the buffer is ready at admission time.
    let z = scalar(0.0, like)?
        .try_broadcast_to(like.shape())?
        .try_contiguous()?;
    z.eval()?;
    Ok(z)
}

fn div(x: &Array, c: f32) -> Result<Array> {
    checked(bin(x, &scalar(c, x)?, Div)?)
}

fn square_norm(x: &Array) -> Result<f32> {
    let flat = x.try_reshape(&[x.size()])?;
    scalar_value(&bin(&flat, &flat, Mul)?.try_sum(-1)?.try_sqrt()?)
}

fn column_norm(v: &Array) -> Result<(f32, Option<(Array, f32)>)> {
    let a = max_abs(v)?;
    if a == 0.0 {
        return Ok((0.0, None));
    }
    let w = div(v, a)?;
    let s = square_norm(&w)?;
    Ok((finite(ops::mul(a, s))?, Some((w, s))))
}

const PIVOT_RATIO: f32 = f32::from_bits(0x3980_0000);
const NS_LINEAR: f32 = 1.5;
const NS_CUBIC: f32 = 0.5;
const SIGN_MASK: u32 = 0x8000_0000;

#[derive(Clone, Copy)]
pub(super) enum Pivot {
    Start,
    Retraction,
    Compression,
}

pub(super) struct Qr {
    pub q: Array,
    r: Vec<f32>,
}

impl Qr {
    pub(super) fn r(&self) -> Result<Array> {
        let k = self.q.shape()[1];
        Array::from_slice(&self.r, &[k, k], self.q.device())
    }

    pub(super) fn solve(&self, rhs: &Array, transpose: bool) -> Result<Array> {
        let n = self.q.shape()[1];
        let mut rows = vec![None; n];
        for j in 0..n {
            let i = if transpose { j } else { n - 1 - j };
            let mut acc = rhs.try_slice(0, i, i + 1)?;
            let known = if transpose { 0..i } else { (i + 1)..n };
            for k in known {
                let coefficient = if transpose {
                    self.r[k * n + i]
                } else {
                    self.r[i * n + k]
                };
                let row = rows[k]
                    .as_ref()
                    .ok_or_else(|| Error::Internal("riemannion solve: missing row".into()))?;
                let term = scaled(row, coefficient)?;
                acc = checked(bin(&acc, &term, Sub)?)?;
            }
            rows[i] = Some(div(&acc, self.r[i * n + i])?);
        }
        let rows: Vec<&Array> = rows.iter().flatten().collect();
        checked(Array::try_concatenate(&rows, 0)?)
    }
}

pub(super) fn mgs_qr(x: &Array, pivot: Pivot) -> Result<Qr> {
    let k = x.shape()[1];
    let entries = k
        .checked_mul(k)
        .ok_or_else(|| Error::InvalidArgument("riemannion QR rank overflows".into()))?;
    let mut r = vec![0.0; entries];
    let mut cols: Vec<Array> = Vec::with_capacity(k);
    for j in 0..k {
        let mut v = x.try_slice(1, j, j + 1)?;
        let (original, _) = column_norm(&v)?;
        for _ in 0..2 {
            for (i, q) in cols.iter().enumerate() {
                if r[i * k + i] == 0.0 {
                    continue;
                }
                let dot = bin(q, &v, Mul)?.try_reshape(&[q.size()])?.try_sum(-1)?;
                let c = scalar_value(&dot)?;
                let term = scaled(q, c)?;
                v = checked(bin(&v, &term, Sub)?)?;
                r[i * k + j] = finite(ops::add(r[i * k + j], c))?;
            }
        }
        let (norm, residual) = column_norm(&v)?;
        if let Some((w, s)) = residual
            && norm > 0.0
            && norm > ops::mul(PIVOT_RATIO, original)
        {
            r[j * k + j] = norm;
            cols.push(div(&w, s)?);
        } else {
            match pivot {
                Pivot::Start => return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into())),
                Pivot::Retraction => return Err(Error::Internal(RIEMANNION_RETRACTION.into())),
                Pivot::Compression => cols.push(zeros(&v)?),
            }
        }
    }
    let cols: Vec<&Array> = cols.iter().collect();
    Ok(Qr {
        q: checked(Array::try_concatenate(&cols, 1)?)?,
        r,
    })
}

pub(super) type Tangent = [Array; 2];

fn reject_u(u: &Array, j: &Array) -> Result<Array> {
    let component = mm(u, &mm(&u.try_t()?, j)?)?;
    checked(bin(j, &component, Sub)?)
}

pub(super) fn factor_tangent(l: &Qr, r: &Qr, ga: &Array, gb: &Array) -> Result<Tangent> {
    let h = l.solve(ga, true)?;
    let j = r.solve(&gb.try_t()?, true)?.try_t()?;
    Ok([h, reject_u(&l.q, &j)?])
}

pub(super) fn project(u: &Array, v: &Array, f: &Array, e: &Array) -> Result<Tangent> {
    let h = mm(&mm(&u.try_t()?, f)?, e)?;
    let j = mm(f, &mm(e, v)?)?;
    Ok([h, reject_u(u, &j)?])
}

pub(super) fn momentum(m: &Array, g: &Array, beta: f32) -> Result<Array> {
    checked(bin(&scaled(m, beta)?, g, Add)?)
}

pub(super) fn direction(
    u: &Array,
    v: &Array,
    m: Tangent,
    steps: usize,
    mut core: impl FnMut(&Array),
) -> Result<Tangent> {
    let f = mgs_qr(&Array::try_concatenate(&[u, &m[1]], 1)?, Pivot::Compression)?;
    let e = mgs_qr(
        &Array::try_concatenate(&[&m[0].try_t()?, v], 1)?,
        Pivot::Compression,
    )?;
    let mut x = {
        let c = mm(&f.r()?, &e.r()?.try_t()?)?;
        let h = max_abs(&c)?;
        if h == 0.0 {
            return Ok([zeros(&m[0])?, zeros(&m[1])?]);
        }
        drop(m);
        let w = div(&c, h)?;
        div(&w, square_norm(&w)?)?
    };
    for _ in 0..steps {
        let t = mm(&x, &x.try_t()?)?;
        let cubic = scaled(&mm(&t, &x)?, NS_CUBIC)?;
        x = checked(bin(&scaled(&x, NS_LINEAR)?, &cubic, Sub)?)?;
        core(&x);
    }
    let f_ns = mm(&f.q, &x)?;
    let e_ns = e.q.try_t()?;
    drop((f, e, x));
    project(u, v, &f_ns, &e_ns)
}

pub(super) fn retract(
    a: &Array,
    b: &Array,
    u: &Array,
    v: &Array,
    dir: &Tangent,
    eta: f32,
    decay: f32,
) -> Result<(Tangent, Tangent)> {
    let unchanged_direction = max_abs(&dir[0])? == 0.0 && max_abs(&dir[1])? == 0.0;
    let (a_next, b_next) = if reference::fp::flush(eta) == 0.0 || unchanged_direction {
        if decay == 1.0 {
            return Ok(([a.clone(), b.clone()], dir.clone()));
        }
        (a.clone(), scaled(b, decay)?)
    } else {
        let f = Array::try_concatenate(&[b, u, &dir[1]], 1)?;
        let neg_eta = f32::from_bits(eta.to_bits() ^ SIGN_MASK);
        let e = Array::try_concatenate(
            &[
                &scaled(a, decay)?,
                &scaled(&dir[0], neg_eta)?,
                &scaled(&v.try_t()?, neg_eta)?,
            ],
            0,
        )?;
        f.eval()?;
        e.eval()?;
        let b_next = mm(&f, &mm(&e, v)?)?;
        let ut = u.try_t()?;
        let c = mgs_qr(&mm(&ut, &b_next)?, Pivot::Retraction)?;
        let hy = mm(&mm(&ut, &f)?, &e)?;
        let a_next = c.solve(&mm(&c.q.try_t()?, &hy)?, false)?;
        (a_next, b_next)
    };
    let u_next = mgs_qr(&b_next, Pivot::Retraction)?.q;
    let v_next = mgs_qr(&a_next.try_t()?, Pivot::Retraction)?.q;
    let f = Array::try_concatenate(&[u, &dir[1]], 1)?;
    let e = Array::try_concatenate(&[&dir[0], &v.try_t()?], 0)?;
    let transported = project(&u_next, &v_next, &f, &e)?;
    Ok(([a_next, b_next], transported))
}
