//! Query-row chunked exact `Prim::Attention` VJP (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §2).
//!
//! Per query chunk of `ATTN_BWD_CHUNK_ROWS` rows, only the keys visible to the chunk are
//! sliced (plus a 256-lane alignment prefix for sliding-window masks), the mask bias is a lazily
//! broadcast `[tc, kc]` graph (`0.0` / `-inf`, zero eager `[T, T]` buffers), and the chunk's
//! cotangents come from `grad::vjp` over the sliced forward. `dQ` chunks are concatenated;
//! `dK` / `dV` chunks are folded in `F32` and rounded once to the activation dtype.

mod trace;

use crate::array::train_trace::{self, Attention, Role};
use crate::grad::constant;
use crate::{Array, AttnMask, BinaryOp, CompareOp, Device, Dtype, Result};

/// Query rows per attention backward chunk (matches `eval/attention.rs`).
pub(crate) const ATTN_BWD_CHUNK_ROWS: usize = 256;

/// Forward graph for a sliced attention chunk: the `unfused_attention` graph
/// (`reshape -> matmul -> scale -> (+mask) -> softmax(-1) -> matmul(v) -> reshape`) with an
/// optional lazy mask bias added to the scaled scores.
fn chunk_forward(q: &Array, k: &Array, v: &Array, scale: f32, bias: Option<&Array>, route: Option<Attention>) -> Result<Array> {
    let (b, h, tq, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let q5 = q.try_reshape(&[b, hkv, gq, tq, d])?;
    let k5 = k.try_reshape(&[b, hkv, 1, tk, d])?;
    let v5 = v.try_reshape(&[b, hkv, 1, tk, d])?;
    let scores = {
        let _scores = trace::score_scope(route);
        let mut s = q5.try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?.try_binary(&crate::grad::constant(scale, dt, dev)?, BinaryOp::Mul)?;
        if let Some(m) = bias {
            s = s.try_binary(m, BinaryOp::Add)?;
        }
        s.try_softmax(-1)?
    };
    let out = {
        let _scores = trace::score_scope(route);
        let _value = trace::value_scope();
        scores.try_matmul(&v5)?
    };
    out.try_reshape(&[b, h, tq, d])
}

fn zeros(shape: &[usize], dtype: Dtype, device: Device) -> Result<Array> {
    crate::grad::constant(0.0, dtype, device)?.try_broadcast_to(shape)
}

fn round_down_chunk(j: usize) -> usize {
    j & !(ATTN_BWD_CHUNK_ROWS - 1)
}

/// Key range `[klo, khi)` visible to query chunk `[lo, hi)` (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §2).
pub(crate) fn key_range(mask: AttnMask, lo: usize, hi: usize, tk: usize) -> (usize, usize) {
    match mask {
        AttnMask::None => (0, tk),
        AttnMask::Causal { offset, window } => {
            let off = offset as usize;
            let khi = off.saturating_add(hi).min(tk);
            let klo = if window == 0 {
                0
            } else {
                round_down_chunk(off.saturating_add(lo).saturating_sub(window as usize - 1).min(tk))
            };
            (klo.min(khi), khi)
        }
        AttnMask::BidirectionalWindow { half_window } => {
            let hw = half_window as usize;
            let klo = round_down_chunk(lo.saturating_sub(hw));
            let khi = hi.saturating_add(hw).min(tk);
            (klo.min(khi), khi)
        }
    }
}

/// Lazy `[tc, kc]` mask bias in the activation dtype: `0.0` where visible, `-inf` otherwise.
/// Positions are integers stored as `F32` (exact below `2^24`).
fn chunk_bias(mask: AttnMask, lo: usize, klo: usize, tc: usize, kc: usize, dt: Dtype, dev: Device) -> Result<Array> {
    let zero = crate::grad::constant(0.0, dt, dev)?;
    let neg_inf = crate::grad::constant(f32::NEG_INFINITY, dt, dev)?;
    let rows: Vec<f32> = (0..tc).map(|r| (lo + r) as f32).collect();
    let cols: Vec<f32> = (0..kc).map(|c| (klo + c) as f32).collect();
    let qi = Array::from_slice(&rows, &[tc, 1], dev)?;
    let kj = Array::from_slice(&cols, &[1, kc], dev)?;
    match mask {
        AttnMask::None => Ok(zero.try_broadcast_to(&[tc, kc])?),
        AttnMask::Causal { offset, window } => {
            let pos = qi.try_binary(&crate::grad::constant(offset as f32, Dtype::F32, dev)?, BinaryOp::Add)?;
            let d = pos.try_binary(&kj, BinaryOp::Sub)?;
            let causal = d.try_compare(&crate::grad::constant(0.0, Dtype::F32, dev)?, CompareOp::Ge)?;
            if window == 0 {
                Array::try_where(&causal, &zero, &neg_inf)
            } else {
                let within = d.try_compare(&crate::grad::constant(window as f32, Dtype::F32, dev)?, CompareOp::Lt)?;
                let both = Array::try_where(&within, &zero, &neg_inf)?;
                Array::try_where(&causal, &both, &neg_inf)
            }
        }
        AttnMask::BidirectionalWindow { half_window } => {
            let d = qi.try_binary(&kj, BinaryOp::Sub)?.try_abs()?;
            let vis = d.try_compare(&crate::grad::constant(half_window as f32, Dtype::F32, dev)?, CompareOp::Le)?;
            Array::try_where(&vis, &zero, &neg_inf)
        }
    }
}

/// F32 accumulation of `dK` or `dV` chunks over the key axis: fold each chunk (already cast to
/// `F32`) into a sliding-window accumulator and round a key position to `dt` once no later chunk
/// covers it (`klo` / `khi` are monotone across chunks).
struct KeyFold {
    b: usize,
    hkv: usize,
    d: usize,
    dt: Dtype,
    dev: Device,
    alo: usize,
    ahi: usize,
    acc: Option<Array>,
    pieces: Vec<Array>,
    trace: trace::Contributors,
}

impl KeyFold {
    fn new(b: usize, hkv: usize, d: usize, dt: Dtype, dev: Device) -> Self {
        Self { b, hkv, d, dt, dev, alo: 0, ahi: 0, acc: None, pieces: vec![], trace: trace::Contributors::default() }
    }

    /// Finalize `[alo, target)` (rounding to `dt`, zero-filling untouched gaps).
    fn advance(&mut self, target: usize) -> Result<()> {
        if target <= self.alo {
            return Ok(());
        }
        if let Some(a) = self.acc.take() {
            let covered_end = self.ahi.min(target);
            let drop_n = covered_end - self.alo;
            if drop_n > 0 {
                let _fold = self.trace.overlap((self.alo, covered_end));
                self.pieces.push(a.try_slice(2, 0, drop_n)?.try_astype(self.dt)?);
            }
            if covered_end < self.ahi {
                self.acc = Some(a.try_slice(2, drop_n, self.ahi - self.alo)?);
                self.alo = covered_end;
            } else {
                self.alo = self.ahi;
            }
        }
        if target > self.alo {
            self.pieces.push(zeros(&[self.b, self.hkv, target - self.alo, self.d], self.dt, self.dev)?);
            self.alo = target;
            self.ahi = target;
        }
        self.trace.advance(self.alo);
        Ok(())
    }

    /// Fold a chunk covering keys `[klo, khi)`, cotangent `c` (in `dt`).
    fn fold(&mut self, klo: usize, khi: usize, c: &Array, route: Option<Attention>) -> Result<()> {
        self.advance(klo)?;
        self.trace.push(route);
        let _fold = self.trace.overlap((klo, khi.max(self.ahi)));
        let kc = khi - klo;
        let cf = c.try_astype(Dtype::F32)?;
        self.acc = Some(match self.acc.take() {
            None => {
                self.ahi = khi;
                cf
            }
            Some(a) => {
                let alen = self.ahi - self.alo; // self.alo == klo
                let overlap = alen.min(kc);
                let head = a.try_slice(2, 0, overlap)?.try_binary(&cf.try_slice(2, 0, overlap)?, BinaryOp::Add)?;
                let parts: Vec<Array> = if alen > overlap {
                    vec![head, a.try_slice(2, overlap, alen)?]
                } else if kc > overlap {
                    vec![head, cf.try_slice(2, overlap, kc)?]
                } else {
                    vec![head]
                };
                self.ahi = self.ahi.max(khi);
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 2)?
            }
        });
        Ok(())
    }

    /// Finish to `tk` keys: `[b, hkv, tk, d]` in `dt`.
    fn finish(mut self, tk: usize) -> Result<Array> {
        self.advance(tk)?;
        if self.pieces.is_empty() {
            return zeros(&[self.b, self.hkv, tk, self.d], self.dt, self.dev);
        }
        let _fold = self.trace.finish((0, tk));
        let refs: Vec<&Array> = self.pieces.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

/// Cotangents `(dQ, dK, dV)` of `Prim::Attention` (`q` `[b, h, tq, d]`, `k`/`v` `[b, hkv, tk, d]`).
pub(crate) fn attention_vjp(q: &Array, k: &Array, v: &Array, g: &Array, scale: f32, mask: AttnMask) -> Result<Vec<Option<Array>>> {
    let (b, h, tq, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let (dt, dev) = (q.dtype(), q.device());
    let route = trace::backward_route(q, k, v, g);
    let _bookkeeping = train_trace::role(Role::Other);
    // Single full-range chunk: literally the unchunked graph (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §2).
    if tq <= ATTN_BWD_CHUNK_ROWS && key_range(mask, 0, tq, tk) == (0, tk) {
        let (_, gs) = crate::grad::vjp(
            |p| {
                let _scores = trace::score_scope(trace::chunk(route, (0, tq), (0, tk)));
                Ok(vec![unfused_attention(&p[0], &p[1], &p[2], scale, mask)?])
            },
            &[q.clone(), k.clone(), v.clone()],
            std::slice::from_ref(g),
        )?;
        return Ok(gs.into_iter().map(Some).collect());
    }
    if tq == 0 {
        return Ok(vec![
            Some(zeros(q.shape(), dt, dev)?),
            Some(zeros(k.shape(), dt, dev)?),
            Some(zeros(v.shape(), dt, dev)?),
        ]);
    }
    let mut dq_parts: Vec<Array> = Vec::new();
    let mut fold_k = KeyFold::new(b, hkv, d, dt, dev);
    let mut fold_v = KeyFold::new(b, hkv, d, dt, dev);
    let mut lo = 0;
    while lo < tq {
        let hi = (lo + ATTN_BWD_CHUNK_ROWS).min(tq);
        let tc = hi - lo;
        let (klo, khi) = key_range(mask, lo, hi, tk);
        let g_c = g.try_slice(2, lo, hi)?;
        if klo >= khi {
            dq_parts.push(zeros(&[b, h, tc, d], dt, dev)?);
            fold_k.advance(klo)?;
            fold_v.advance(klo)?;
        } else {
            let q_c = q.try_slice(2, lo, hi)?;
            let k_c = k.try_slice(2, klo, khi)?;
            let v_c = v.try_slice(2, klo, khi)?;
            let bias = if matches!(mask, AttnMask::None) { None } else { Some(chunk_bias(mask, lo, klo, tc, khi - klo, dt, dev)?) };
            let mut primals = vec![q_c.clone(), k_c.clone(), v_c.clone()];
            if let Some(m) = &bias {
                primals.push(m.clone());
            }
            let chunk = trace::chunk(route, (lo, hi), (klo, khi));
            let (_, gs) = crate::grad::vjp(
                |p| Ok(vec![chunk_forward(&p[0], &p[1], &p[2], scale, p.get(3), chunk)?]),
                &primals,
                std::slice::from_ref(&g_c),
            )?;
            dq_parts.push(gs[0].clone());
            fold_k.fold(klo, khi, &gs[1], chunk)?;
            fold_v.fold(klo, khi, &gs[2], chunk)?;
        }
        lo = hi;
    }
    let dq_refs: Vec<&Array> = dq_parts.iter().collect();
    let dq = Array::try_concatenate(&dq_refs, 2)?;
    let dk = fold_k.finish(tk)?;
    let dv = fold_v.finish(tk)?;
    Ok(vec![Some(dq), Some(dk), Some(dv)])
}

/// y = (x * r) * w with r = rsqrt(mean(x^2) + eps) per row (last axis); computed in f32.
pub(crate) fn rms_norm_vjp(x: &Array, w: &Array, eps: f32, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let (x32, w32, g32) = (x.try_astype(f)?, w.try_astype(f)?, g.try_astype(f)?);
    let dev = x.device();
    let r = x32.try_binary(&x32, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?.try_binary(&constant(eps, f, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    let gw_ = g32.try_binary(&w32, BinaryOp::Mul)?;
    let m = gw_.try_binary(&x32, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?;
    let r3 = r.try_binary(&r, BinaryOp::Mul)?.try_binary(&r, BinaryOp::Mul)?;
    let gx = r.try_binary(&gw_, BinaryOp::Mul)?.try_binary(&x32.try_binary(&r3, BinaryOp::Mul)?.try_binary(&m, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let gw = g32.try_binary(&x32.try_binary(&r, BinaryOp::Mul)?, BinaryOp::Mul)?.try_sum_to_shape(w.shape())?;
    Ok(vec![Some(gx.try_astype(x.dtype())?), Some(gw.try_astype(w.dtype())?)])
}

/// y = xhat * w + b, xhat = (x - mean) * rsqrt(var + eps); computed in f32.
pub(crate) fn layer_norm_vjp(x: &Array, w: &Array, b: &Array, eps: f32, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let (x32, w32, g32) = (x.try_astype(f)?, w.try_astype(f)?, g.try_astype(f)?);
    let dev = x.device();
    let mu = x32.try_mean_axes(&[-1], true)?;
    let xc = x32.try_binary(&mu, BinaryOp::Sub)?;
    let var = xc.try_binary(&xc, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?;
    let r = var.try_binary(&constant(eps, f, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    let xhat = xc.try_binary(&r, BinaryOp::Mul)?;
    let gxh = g32.try_binary(&w32, BinaryOp::Mul)?;
    let t = gxh
        .try_binary(&gxh.try_mean_axes(&[-1], true)?, BinaryOp::Sub)?
        .try_binary(&xhat.try_binary(&gxh.try_binary(&xhat, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let gx = r.try_binary(&t, BinaryOp::Mul)?;
    let gw = g32.try_binary(&xhat, BinaryOp::Mul)?.try_sum_to_shape(w.shape())?;
    let gb = g32.try_sum_to_shape(b.shape())?;
    Ok(vec![Some(gx.try_astype(x.dtype())?), Some(gw.try_astype(w.dtype())?), Some(gb.try_astype(b.dtype())?)])
}

/// The graph that defines fused attention (docs/FP_CONTRACT.md): softmax((q @ k^T) * scale +
/// mask) @ v with grouped-query broadcasting; bit-identical to `Array::attention`.
pub(crate) fn unfused_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
    let (b, h, tq, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let (q5, k5, v5) = {
        let _layout = train_trace::role(Role::Other);
        (
            q.try_reshape(&[b, hkv, gq, tq, d])?,
            k.try_reshape(&[b, hkv, 1, tk, d])?,
            v.try_reshape(&[b, hkv, 1, tk, d])?,
        )
    };
    let mut s = q5.try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?.try_binary(&constant(scale, dt, dev)?, BinaryOp::Mul)?;
    if !matches!(mask, AttnMask::None) {
        let bias = {
            let _mask = train_trace::role(Role::Other);
            let m: Vec<f32> = (0..tq * tk).map(|e| if mask.visible(e / tk, e % tk).unwrap_or(false) { 0.0 } else { f32::NEG_INFINITY }).collect();
            Array::from_slice(&m, &[tq, tk], dev)?.try_astype(dt)?
        };
        s = s.try_binary(&bias, BinaryOp::Add)?;
    }
    let probs = s.try_softmax(-1)?;
    let out = {
        let _value = trace::value_scope();
        probs.try_matmul(&v5)?
    };
    let _layout = train_trace::role(Role::Other);
    out.try_reshape(&[b, h, tq, d])
}

/// SwiGLU's derivative in f32, rounded once to each input's dtype (docs/FP_CONTRACT.md, autodiff).
pub(crate) fn swiglu_vjp(gate: &Array, up: &Array, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let dev = gate.device();
    let (x, u, gy) = (gate.try_astype(f)?, up.try_astype(f)?, g.try_astype(f)?);
    let one = constant(1.0, f, dev)?;
    let e = x.try_binary(&constant(-1.0, f, dev)?, BinaryOp::Mul)?.try_exp()?;
    let d = one.try_binary(&e, BinaryOp::Add)?;
    let s = one.try_binary(&d, BinaryOp::Div)?;
    let du = gy.try_binary(&x.try_binary(&d, BinaryOp::Div)?, BinaryOp::Mul)?;
    let ds = one.try_binary(&x.try_binary(&one.try_binary(&s, BinaryOp::Sub)?, BinaryOp::Mul)?, BinaryOp::Add)?;
    let dx = gy.try_binary(&u, BinaryOp::Mul)?.try_binary(&s, BinaryOp::Mul)?.try_binary(&ds, BinaryOp::Mul)?;
    Ok(vec![Some(dx.try_astype(gate.dtype())?), Some(du.try_astype(up.dtype())?)])
}
