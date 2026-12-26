//! Fused single-KV-head Fast CSA2 attention. Raw and sparse windows share one softmax.

use reference::ops::{div, sqrt};

use crate::array::Prim;
use crate::eval::fast_csa2::{SCRATCH_OVERFLOW, gpu_only};
use crate::{Array, Device, Dtype, Error, Result};

const MAX_D: usize = 512;

pub(super) fn supported(q: &Array, raw: &Array, comp: Option<&Array>) -> Result<bool> {
    let d = q.shape()[2];
    Ok(q.device() == Device::Gpu
        && (8..=MAX_D).contains(&d)
        && d.is_multiple_of(8)
        && comp.is_none_or(|a| a.dtype() == raw.dtype())
        && crate::context()?.caps.simdgroup_f16_f32)
}

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub offset: usize,
    pub raw_start: usize,
    pub width: usize,
}

pub(super) fn attention(
    q: &Array,
    raw: &Array,
    sinks: &Array,
    compressed: Option<(&Array, &Array)>,
    window: Window,
) -> Result<Array> {
    let &[h, t, d] = q.shape() else {
        return Err(Error::Internal("FastCsa2Attention Q must be [H, T, D]".into()));
    };
    if !(1..=MAX_D).contains(&d) {
        return Err(Error::InvalidArgument(format!(
            "csa2_attention: require 1 <= d ({d}) <= 512"
        )));
    }
    if q.device() != Device::Gpu {
        return Err(gpu_only());
    }
    let dev = q.device();
    let Window {
        offset,
        raw_start,
        width,
    } = window;
    if !d.is_multiple_of(8)
        || h == 0
        || t == 0
        || !matches!(raw.shape(), [_, dim] if *dim == d)
        || sinks.size() != h
        || compressed.is_some_and(|(kv, ids)| {
            !matches!(kv.shape(), [_, dim] if *dim == d)
                || !matches!(ids.shape(), [rows, _] if *rows == t)
                || ids.dtype() != Dtype::U32
                || kv.dtype() != raw.dtype()
        })
        || !q.dtype().is_float()
        || !raw.dtype().is_float()
    {
        return Err(Error::InvalidArgument("FastCsa2Attention incompatible inputs".into()));
    }
    // Keep row tags, dispatch coordinates and all 32-bit shader arithmetic in range.
    let comp_rows = compressed.map_or(0, |(kv, _)| kv.shape()[0]);
    let picks = compressed.map_or(0, |(_, ids)| ids.shape()[1]);
    if [
        h,
        raw.shape()[0],
        comp_rows,
        picks,
        raw_start,
        width,
        offset.saturating_add(t),
    ]
    .into_iter()
    .any(|n| n >= 1 << 30)
    {
        return Err(Error::Unsupported(SCRATCH_OVERFLOW.into()));
    }
    let dt = staging_dtype(q.dtype(), raw.dtype(), crate::context()?.caps.simdgroup_bf16);
    let q_ctg = q.try_transpose(&[1, 0, 2])?.try_astype(dt)?.try_contiguous()?;
    let raw = raw.try_astype(dt)?.try_contiguous()?;
    let mut inputs = vec![
        q_ctg,
        raw,
        sinks.try_reshape(&[h])?.try_astype(Dtype::F32)?.try_contiguous()?,
    ];
    let has_comp = comp_rows != 0 && picks != 0;
    if let Some((kv, ids)) = compressed.filter(|_| has_comp) {
        inputs.push(kv.try_astype(dt)?.try_contiguous()?);
        inputs.push(ids.try_contiguous()?);
    }
    Array::op(
        Prim::FastCsa2Attention {
            scale_bits: div(1.0, sqrt(d as f32)).to_bits(),
            offset: offset as u32,
            raw_start: raw_start as u32,
            window: width as u32,
            has_comp,
        },
        dt,
        vec![t, h, d],
        dev,
        inputs,
    )?
    .try_transpose(&[1, 0, 2])
}

fn staging_dtype(q: Dtype, kv: Dtype, native_bf16: bool) -> Dtype {
    match (q, kv) {
        (Dtype::F16, Dtype::F16) => Dtype::F16,
        (Dtype::BF16, Dtype::BF16) if native_bf16 => Dtype::BF16,
        _ => Dtype::F32,
    }
}

#[cfg(test)]
mod tests;
