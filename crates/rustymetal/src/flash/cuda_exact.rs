use super::{Array, AttnParams, Error, MTLSize, Result, Storage, rows_u32};
use std::sync::Arc;

pub(super) fn encode(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    p: &AttnParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let symbol = format!("cuda_flash_{}", node.dtype().name());
    let bad_layout = || crate::eval::cuda_exact::layout_error(&symbol);
    if p.masked > 1 {
        return Err(Error::Unsupported("flash attention does not implement AttnMask::BidirectionalWindow (use the default attention)".into()));
    }
    if p.d as usize > super::MAX_D
        || !inputs[0].is_row_major()
        || inputs[1..].iter().any(|kv| {
            kv.dtype() != node.dtype()
                || crate::layout::kv_head_stride(kv.shape(), kv.strides()) != Some(p.kv_hs as usize)
        })
    {
        return Err(bad_layout());
    }
    let pipeline = ctx.pipeline(&symbol)?;
    enc.set_pipeline(&pipeline);
    for (slot, (input, storage)) in inputs.iter().zip(ins).enumerate() {
        let offset = input
            .offset()
            .checked_mul(input.dtype().size())
            .filter(|&off| off <= storage.buffer().len())
            .ok_or_else(bad_layout)?;
        enc.set_buffer(slot, storage.buffer(), offset);
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p.to_bytes());
    enc.dispatch_threadgroups(
        MTLSize::x(rows_u32(p)? as usize),
        MTLSize::x(kernels::THREADGROUP),
    );
    Ok(1)
}
