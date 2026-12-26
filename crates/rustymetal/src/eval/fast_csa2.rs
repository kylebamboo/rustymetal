//! Metal dispatch and split-K storage for the Fast CSA2 primitive.

use std::sync::Arc;

use kernels::metal::MTLSize;

use crate::alloc::Storage;
use crate::{Array, Error, Result};

const HEAD_TILE: usize = 8;
const THREADS: usize = 256;
pub(crate) const SCRATCH_OVERFLOW: &str = "FastCsa2Attention scratch size overflow";
const GPU_ONLY: &str = "FastCsa2Attention is GPU-only (ExecMode::Fast)";

pub(crate) fn gpu_only() -> Error {
    Error::Unsupported(GPU_ONLY.into())
}

pub(crate) fn split_count(slots: usize) -> usize {
    // Fixed partition of at most 128 visible slots per group until the 32-split cap.
    slots.div_ceil(128).clamp(1, 32)
}

pub(crate) fn scratch_size(t: usize, h: usize, d: usize, splits: usize, limit: usize) -> Result<usize> {
    t.checked_mul(h)
        .and_then(|n| n.checked_mul(splits))
        .and_then(|n| d.checked_add(3).and_then(|row| n.checked_mul(row)))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .filter(|&n| n <= limit)
        .ok_or_else(|| Error::Unsupported(SCRATCH_OVERFLOW.into()))
}

pub(crate) fn encode(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder<'_>),
    (scale, offset, raw_start, window, has_comp): (u32, u32, u32, u32, bool),
    (inputs, ins): (&[Array], &[Arc<Storage>]),
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let &[t, h, d] = inputs[0].shape() else {
        return Err(Error::Internal("FastCsa2Attention Q must be [T, H, D]".into()));
    };
    let raw = inputs[1].shape()[0];
    let (comp, picks) = if has_comp {
        (inputs[3].shape()[0], inputs[4].shape()[1])
    } else {
        (0, 0)
    };
    let splits = split_count(raw.min(window as usize) + picks);
    let params = [
        h as u32,
        t as u32,
        d as u32,
        raw as u32,
        comp as u32,
        picks as u32,
        offset,
        raw_start,
        window,
        splits as u32,
        scale,
    ];
    let mut bytes = [0u8; 44];
    for (field, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(params) {
        field.copy_from_slice(&value.to_ne_bytes());
    }
    let partial = if splits > 1 {
        Some(Arc::new(Storage::alloc(scratch_size(
            t,
            h,
            d,
            splits,
            ctx.max_buffer_length,
        )?)?))
    } else {
        None
    };
    let dt = inputs[0].dtype();
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_attn_csa2_{}", dt.name()))?);
    for (i, (array, storage)) in inputs.iter().zip(ins).enumerate() {
        // A zero-row operand is never dereferenced. Bind a real buffer as its placeholder.
        let storage = if array.size() == 0 { &ins[2] } else { storage };
        let offset = if array.size() == 0 {
            0
        } else {
            array.offset() * array.dtype().size()
        };
        enc.set_buffer(i, storage.buffer(), offset);
    }
    if !has_comp {
        enc.set_buffer(3, ins[2].buffer(), 0);
        enc.set_buffer(4, ins[2].buffer(), 0);
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_buffer(6, partial.as_deref().unwrap_or(out).buffer(), 0);
    enc.set_bytes(7, &bytes);
    enc.dispatch_threadgroups(MTLSize::new(t, h.div_ceil(HEAD_TILE), splits), MTLSize::x(THREADS));
    if let Some(partial) = partial {
        enc.set_pipeline(&*ctx.pipeline(&format!("t1_attn_csa2_reduce_{}", dt.name()))?);
        enc.set_buffer(0, partial.buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), inputs[2].offset() * size_of::<f32>());
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &bytes);
        enc.dispatch_threadgroups(MTLSize::new(t, h, d.div_ceil(32)), MTLSize::x(32));
        scratch.push(partial);
        Ok(2)
    } else {
        Ok(1)
    }
}
