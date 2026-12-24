//! Native `Prim::GatedDeltaProduct` (Tier-2 `gdp.metal`, `0-ULP` GPU == `crates/reference`) and
//! `Prim::FastGatedDeltaProduct` (Tier-1 `fast/gdp_t1.metal`, `Domain::FastGdp`, `float4` +
//! `simd_sum`, `1` col/SG `T <= 4`, `CPS = 2` `T > 4`, 0 SRAM, 0 register spills).

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{CompareOp, Device, Dtype, Error, Result};
use kernels::GdpParams;
use kernels::metal::MTLSize;
use reference::linear_attention::{GdpDims, LANES, MAX_DK};
use std::sync::Arc;

/// Value columns per threadgroup (`RX_GDP_COLS` / `T1_GDP_COLS`).
const GDP_COLS: usize = 4;
/// Value columns per simdgroup of the bulk T2 `gdp_f32` kernel (`RX_GDP_CPS`).
const GDP_T2_CPS: usize = 4;

#[allow(clippy::too_many_arguments)]
fn validate_and_build_gdp(
    prim: Prim,
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    state: &Array,
    pad_mask: Option<&Array>,
) -> Result<(Array, Array)> {
    let dev = q.device();
    for a in [q, k, v, alpha, beta, state] {
        if a.dtype() != Dtype::F32 || a.device() != dev {
            return Err(invalid("gdp: every float input must be F32 on one device".into()));
        }
    }
    if q.ndim() != 4 || k.ndim() != 5 || v.ndim() != 5 || alpha.ndim() != 3 || beta.ndim() != 4 || state.ndim() != 4 {
        return Err(invalid(format!(
            "gdp: invalid ranks q {:?} k {:?} v {:?} alpha {:?} beta {:?} state {:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            alpha.shape(),
            beta.shape(),
            state.shape()
        )));
    }
    let (b, t, hk, dk) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let r = k.shape()[2];
    let (hv, dv) = (v.shape()[3], v.shape()[4]);
    if r == 0 {
        return Err(invalid(format!("gdp: num_householder ({r}) must be >= 1")));
    }
    if dk == 0 {
        return Err(invalid("gdp: k_head_dim must be positive".into()));
    }
    if dk > MAX_DK {
        return Err(invalid(format!("gdp: k_head_dim {dk} exceeds MAX_DK ({MAX_DK})")));
    }
    let fits = b > 0
        && t > 0
        && hk > 0
        && dv > 0
        && hv > 0
        && hv.is_multiple_of(hk)
        && k.shape() == [b, t, r, hk, dk]
        && v.shape() == [b, t, r, hv, dv]
        && alpha.shape() == [b, t, hv]
        && beta.shape() == [b, t, r, hv]
        && state.shape() == [b, hv, dv, dk];
    if !fits {
        return Err(invalid(format!(
            "gdp: incompatible shapes q {:?} k {:?} v {:?} alpha {:?} beta {:?} state {:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            alpha.shape(),
            beta.shape(),
            state.shape()
        )));
    }

    let mut inputs = vec![
        q.try_contiguous()?,
        k.try_contiguous()?,
        v.try_contiguous()?,
        alpha.try_contiguous()?,
        beta.try_contiguous()?,
        state.try_contiguous()?,
    ];
    if let Some(m) = pad_mask {
        if m.device() != dev {
            return Err(invalid("gdp: pad_mask must be on the same device as inputs".into()));
        }
        if m.shape() != [b, t] {
            return Err(invalid(format!("gdp: pad_mask shape {:?} must match [{b}, {t}]", m.shape())));
        }
        let mask_u32 = if m.dtype() == Dtype::U32 {
            m.try_contiguous()?
        } else {
            let zero = Array::scalar(0.0, dev)?;
            m.try_astype(Dtype::F32)?.try_compare(&zero, CompareOp::Ne)?.try_contiguous()?
        };
        inputs.push(mask_u32);
    }

    let d = GdpDims { b, t, r, hk, hv, dk, dv };
    let (sn, yn) = (d.state_len(), d.y_len());
    let eff_prim = if prim == Prim::FastGatedDeltaProduct && dev != Device::Gpu {
        Prim::GatedDeltaProduct
    } else {
        prim
    };
    let packed = Array::op(eff_prim, Dtype::F32, vec![sn + yn], dev, inputs)?;
    let s1 = packed.try_slice(0, 0, sn)?.try_reshape(&[b, hv, dv, dk])?;
    let y = packed.try_slice(0, sn, sn + yn)?.try_reshape(&[b, t, hv, dv])?;
    Ok((s1, y))
}

impl Array {
    /// Tier-2 `0-ULP` Gated DeltaProduct (`GDP-R`, `Prim::GatedDeltaProduct`):
    /// `q [B,T,Hk,Dk]`, `k [B,T,R,Hk,Dk]`, `v [B,T,R,Hv,Dv]`, `alpha [B,T,Hv]`, `beta [B,T,R,Hv]`,
    /// `state [B,Hv,Dv,Dk]`, optional `pad_mask [B,T]` (non-zero = pad).
    /// Returns `(new_state, y)` viewing one new `[state | y]` buffer.
    pub fn try_gated_delta_product(
        q: &Array,
        k: &Array,
        v: &Array,
        alpha: &Array,
        beta: &Array,
        state: &Array,
        pad_mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        validate_and_build_gdp(Prim::GatedDeltaProduct, q, k, v, alpha, beta, state, pad_mask)
    }

    /// Tier-1 Fast Gated DeltaProduct (`ExecMode::Fast`, `Prim::FastGatedDeltaProduct`):
    /// dispatches `t1_gdp_f32_vec4` (`NE4=1` for `Dk <= 128`, `CPS=1` for `T <= 4`, `CPS=2` for `T > 4`)
    /// or `t1_gdp_f32_e{ne}` on GPU, and falls back to T2 `GatedDeltaProduct` on CPU.
    pub fn try_fast_gated_delta_product(
        q: &Array,
        k: &Array,
        v: &Array,
        alpha: &Array,
        beta: &Array,
        state: &Array,
        pad_mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        validate_and_build_gdp(Prim::FastGatedDeltaProduct, q, k, v, alpha, beta, state, pad_mask)
    }
}

fn gdp_dims_of(inputs: &[Array]) -> GdpDims {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    GdpDims {
        b: q.shape()[0],
        t: q.shape()[1],
        r: k.shape()[2],
        hk: q.shape()[2],
        hv: v.shape()[3],
        dk: q.shape()[3],
        dv: v.shape()[4],
    }
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("gdp: {what} beyond 2^32-1")))
}

/// GPU stream of `Prim::GatedDeltaProduct` (T2) and `Prim::FastGatedDeltaProduct` (T1).
pub(crate) fn encode_gdp_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    prim: Prim,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let d = gdp_dims_of(inputs);
    let has_pad = inputs.len() == 7;
    let (kname, per_sg) = if prim == Prim::FastGatedDeltaProduct {
        if d.dk.is_multiple_of(4) {
            let ne4 = (d.dk / 4).div_ceil(LANES);
            let cps = if d.t <= 4 { 1usize } else { 2usize };
            (format!("t1_gdp_f32_vec4_c{cps}_e{ne4}"), cps)
        } else {
            let ne = d.dk.div_ceil(LANES);
            (format!("t1_gdp_f32_e{ne}"), 1usize)
        }
    } else {
        let ne = d.dk.div_ceil(LANES);
        if d.t == 1 {
            (format!("gdp_t1_f32_e{ne}"), 1usize)
        } else {
            (format!("gdp_f32_e{ne}"), GDP_T2_CPS)
        }
    };

    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (j, (a, s)) in inputs[..6].iter().zip(&ins[..6]).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * 4);
    }
    if has_pad {
        enc.set_buffer(6, ins[6].buffer(), inputs[6].offset() * 4);
    } else {
        // Dummy buffer slot 6 (never read when P.has_pad == 0).
        enc.set_buffer(6, ins[5].buffer(), 0);
    }
    enc.set_buffer(7, out.buffer(), 0);
    let u = |x| u32_of(x, "dimension");
    let params = GdpParams {
        b: u(d.b)?,
        t: u(d.t)?,
        r: u(d.r)?,
        hk: u(d.hk)?,
        hv: u(d.hv)?,
        dk: u(d.dk)?,
        dv: u(d.dv)?,
        has_pad: u32::from(has_pad),
    };
    enc.set_bytes(8, &params.to_bytes());
    enc.dispatch_threadgroups(
        MTLSize::new(d.dv.div_ceil(GDP_COLS * per_sg), d.hv, d.b),
        MTLSize::x(GDP_COLS * LANES),
    );
    Ok(1)
}

fn u32_values(st: &Storage, a: &Array) -> Result<Vec<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    let w = Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo);
    Ok((0..a.size()).map(|i| w[a.offset() + i]).collect())
}

/// CPU stream of `Prim::GatedDeltaProduct` / `Prim::FastGatedDeltaProduct` (exact `crates/reference` twin).
pub(crate) fn run_gdp_cpu(inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    if inputs.len() != 6 && inputs.len() != 7 {
        return Err(Error::Internal("gdp takes 6 or 7 inputs".into()));
    }
    let d = gdp_dims_of(inputs);
    let vals = inputs[..6]
        .iter()
        .zip(&ins[..6])
        .map(|(a, s)| super::values(s, a))
        .collect::<Result<Vec<_>>>()?;
    let pad_vec = if inputs.len() == 7 {
        Some(u32_values(&ins[6], &inputs[6])?)
    } else {
        None
    };
    let [q, k, v, alpha, beta, state] = vals.as_slice() else {
        return Err(Error::Internal("gdp requires 6 float inputs".into()));
    };
    let cols = d.b * d.hv * d.dv;
    let pad_ref = pad_vec.as_deref();
    let per_col: Vec<(Vec<f32>, Vec<f32>)> = crate::moe::par_map(cols, |c| {
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        let mut s = state[c * d.dk..(c + 1) * d.dk].to_vec();
        let y = reference::linear_attention::gdp_column(&d, q, k, v, alpha, beta, pad_ref, b, h, j, &mut s);
        (s, y)
    })?;
    let f = Dtype::F32;
    let mut out = vec![0u32; d.state_len() + d.y_len()];
    let (so, yo) = out.split_at_mut(d.state_len());
    for (c, (s, y)) in per_col.iter().enumerate() {
        for (i, &x) in s.iter().enumerate() {
            so[c * d.dk + i] = f.store(x);
        }
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        for (t, &x) in y.iter().enumerate() {
            yo[((b * d.t + t) * d.hv + h) * d.dv + j] = f.store(x);
        }
    }
    Ok(out)
}
