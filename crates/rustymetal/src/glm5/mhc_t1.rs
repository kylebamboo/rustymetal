//! GLM-5 Fast Kimi Delta Attention and compatibility exports for shared mHC.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

pub use crate::mhc::fast::{T1_MHC_MAX_STREAMS, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode};

fn kda_params_bytes(b: usize, t: usize, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<[u8; 24]> {
    let to_u32 = |v: usize, name: &str| {
        u32::try_from(v).map_err(|_| Error::Unsupported(format!("FastKda {name} overflow")))
    };
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&to_u32(b, "b")?.to_ne_bytes());
    out[4..8].copy_from_slice(&to_u32(t, "t")?.to_ne_bytes());
    out[8..12].copy_from_slice(&to_u32(hk, "hk")?.to_ne_bytes());
    out[12..16].copy_from_slice(&to_u32(hv, "hv")?.to_ne_bytes());
    out[16..20].copy_from_slice(&to_u32(dk, "dk")?.to_ne_bytes());
    out[20..24].copy_from_slice(&to_u32(dv, "dv")?.to_ne_bytes());
    Ok(out)
}

/// Mode-aware Kimi Delta Attention (KDA) recurrence (`alpha: [B, T, Hv, Dk]`):
/// dispatches `Prim::FastKda` (`t1_kda_f32_vec4` / `t1_kda_f32`) when `fast` is true, else
/// `0-ULP` T2 `Array::try_gated_delta_rule`.
pub fn kda_recurrence_mode(
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    state: &Array,
    fast: bool,
) -> Result<(Array, Array)> {
    if !fast {
        return Array::try_gated_delta_rule(q, k, v, alpha, beta, state);
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || alpha.ndim() != 4 || beta.ndim() != 3 || state.ndim() != 4 {
        return Err(Error::InvalidArgument("kda_recurrence_mode: invalid input ranks".into()));
    }
    let (b, t, hk, dk) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hv, dv) = (v.shape()[2], v.shape()[3]);
    if k.shape() != [b, t, hk, dk]
        || v.shape() != [b, t, hv, dv]
        || alpha.shape() != [b, t, hv, dk]
        || beta.shape() != [b, t, hv]
        || state.shape() != [b, hv, dv, dk]
        || b == 0
        || t == 0
        || hk == 0
        || hv == 0
        || dv == 0
        || !hv.is_multiple_of(hk)
        || dk == 0
        || dk > reference::linear_attention::MAX_DK
    {
        return Err(Error::InvalidArgument("kda_recurrence_mode: incompatible shapes".into()));
    }
    let dev = q.device();
    let ins = vec![
        q.try_astype(Dtype::F32)?.try_contiguous()?,
        k.try_astype(Dtype::F32)?.try_contiguous()?,
        v.try_astype(Dtype::F32)?.try_contiguous()?,
        alpha.try_astype(Dtype::F32)?.try_contiguous()?,
        beta.try_astype(Dtype::F32)?.try_contiguous()?,
        state.try_astype(Dtype::F32)?.try_contiguous()?,
    ];
    let s_elems = b * hv * dv * dk;
    let y_elems = b * t * hv * dv;
    let packed = Array::op(Prim::FastKda, Dtype::F32, vec![s_elems + y_elems], dev, ins)?;
    let s_out = packed.try_slice(0, 0, s_elems)?.try_reshape(&[b, hv, dv, dk])?;
    let y_out = packed.try_slice(0, s_elems, s_elems + y_elems)?.try_reshape(&[b, t, hv, dv])?;
    Ok((s_out, y_out))
}

pub(crate) fn encode_fast_kda_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (b, t, hk, dk) = (inputs[0].shape()[0], inputs[0].shape()[1], inputs[0].shape()[2], inputs[0].shape()[3]);
    let (hv, dv) = (inputs[2].shape()[2], inputs[2].shape()[3]);
    let p = kda_params_bytes(b, t, hk, hv, dk, dv)?;
    let vec4_aligned = [0usize, 1, 3, 5].iter().all(|&i| inputs[i].offset().is_multiple_of(4));
    let kname = if dk.is_multiple_of(4) && dk <= 256 && vec4_aligned {
        let ne4 = (dk / 4).div_ceil(32).max(1);
        format!("t1_kda_f32_vec4_e{ne4}")
    } else {
        let ne = dk.div_ceil(32).clamp(1, 8);
        format!("t1_kda_f32_e{ne}")
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (i, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, s.buffer(), a.offset() * Dtype::F32.size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    enc.set_bytes(7, &p);
    let cols_per_tg = 4usize;
    enc.dispatch_threadgroups(MTLSize::new(dv.div_ceil(cols_per_tg), hv, b), MTLSize::x(cols_per_tg * 32));
    Ok(1)
}
