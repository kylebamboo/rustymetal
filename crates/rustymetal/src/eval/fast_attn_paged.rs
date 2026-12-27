//! Dense T1 paged full-causal attention dispatch.

use super::NodeEncoder;
use super::fast_attn::{T1FlashDecodeParams, T1_FLASH_MIN_TQ, flash_decode_splits};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Error, Result};
use kernels::{T1PagedAttnParams, metal::MTLSize};
use std::cell::Cell;
use std::sync::Arc;

thread_local! {
    // 0 = T1 fast, 1 = T2 exact fallback, 2 = T2 flash fallback.
    static FALLBACK: Cell<u8> = const { Cell::new(0) };
}

pub(super) fn take_profile_label() -> &'static str {
    match FALLBACK.with(|cell| cell.replace(0)) {
        2 => "t1_attn_flash_paged_t2_flash_fallback",
        1 => "t1_attn_flash_paged_t2_fallback",
        _ => "t1_attn_flash_paged",
    }
}

fn overflow() -> Error {
    Error::Unsupported("fast paged KV decode partials size overflow".into())
}

fn check_buffer(what: &str, buffer: &Storage, max: usize) -> Result<()> {
    let bytes = buffer.buffer().len();
    if bytes > max {
        return Err(Error::Unsupported(format!(
            "fast paged KV {what} ({bytes} bytes) exceeds device max_buffer_length ({max})"
        )));
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PagedDenseDispatch {
    T1Decode,
    T1Prefill,
    T2Fallback,
}

/// Deterministic static selector for dense T1 paged attention (locked by unit tests).
pub(crate) fn select_paged_dense_dispatch(
    tq: usize,
    heads: usize,
    d: usize,
    simdgroup_f16_f32: bool,
) -> PagedDenseDispatch {
    if !simdgroup_f16_f32 || !matches!(d, 64 | 128 | 256 | 512) {
        return PagedDenseDispatch::T2Fallback;
    }
    let br = if d >= 256 { 16 } else { 32 };
    let prefill_tgs = tq.div_ceil(br).saturating_mul(heads);
    if tq < T1_FLASH_MIN_TQ || (tq == T1_FLASH_MIN_TQ && prefill_tgs < 64) {
        PagedDenseDispatch::T1Decode
    } else {
        PagedDenseDispatch::T1Prefill
    }
}

fn partials_layout(rows: usize, d: usize, want: usize, max: usize) -> Result<(usize, usize)> {
    if want <= 1 || rows == 0 {
        return Ok((1, 0));
    }
    let bytes_per_split = rows.checked_mul(d + 2).and_then(|n| n.checked_mul(4)).ok_or_else(overflow)?;
    let cap = super::SCRATCH_CAP.min(max);
    let splits = want.min((cap / bytes_per_split).max(1));
    if splits == 1 {
        return Ok((1, 0));
    }
    let part_bytes = bytes_per_split.checked_mul(splits).ok_or_else(overflow)?;
    if part_bytes > max || crate::alloc::bucket(part_bytes) > max {
        return Err(Error::Unsupported(format!(
            "fast paged KV decode partials ({part_bytes} bytes) exceeds device max_buffer_length ({max})"
        )));
    }
    Ok((splits, part_bytes))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &NodeEncoder<'_>),
    (scale_bits, block_size, max_tk, flash_fallback): (u32, u32, u32, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    FALLBACK.with(|cell| cell.set(0));
    let fallback = |scratch: &mut Vec<Arc<Storage>>| {
        if flash_fallback {
            FALLBACK.with(|cell| cell.set(2));
            let prim = Prim::FlashAttentionPaged { scale_bits, block_size, max_tk };
            crate::kvcache::encode_gpu_paged((ctx, enc), prim, node, inputs, ins, out, scratch)
        } else {
            FALLBACK.with(|cell| cell.set(1));
            let prim = Prim::KvAttentionPaged { scale_bits, block_size, max_tk };
            crate::kvcache::encode_gpu_paged((ctx, enc), prim, node, inputs, ins, out, scratch)
        }
    };

    let shape = node.shape();
    let (b, h, tq, d) = (shape[0], shape[1], shape[2], shape[3]);
    let heads = b.checked_mul(h).ok_or_else(overflow)?;
    let rows = heads.checked_mul(tq).ok_or_else(overflow)?;
    let max = ctx.max_buffer_length;
    for (what, storage) in ["Q", "K pool", "V pool", "block table", "sequence lengths", "offsets"].into_iter().zip(ins) {
        check_buffer(what, storage, max)?;
    }
    check_buffer("output", out, max)?;

    let dispatch = select_paged_dense_dispatch(tq, heads, d, ctx.caps.simdgroup_f16_f32);
    if dispatch == PagedDenseDispatch::T2Fallback {
        return fallback(scratch);
    }
    let br = if d >= 256 { 16 } else { 32 };
    let prefill_x = tq.div_ceil(br);
    let decode = dispatch == PagedDenseDispatch::T1Decode;
    let tag = crate::kvcache::kernel_dt(node.dtype(), inputs[1].dtype());
    let (phase, threads) = if decode { ("decode", 128) } else { ("prefill", if d == 512 { 256 } else { 128 }) };
    let pso = ctx.pipeline(&format!("t1_attn_flash_{phase}_paged_d{d}_{tag}"))?;
    if pso.max_total_threads_per_threadgroup() < threads {
        return fallback(scratch);
    }

    let (splits, part_bytes) = if decode {
        partials_layout(rows, d, flash_decode_splits(max_tk as usize, rows, d), max)?
    } else {
        (1, 0)
    };
    let partials = if part_bytes == 0 { None } else { Some(Arc::new(Storage::alloc(part_bytes)?)) };
    if let Some(buf) = &partials {
        check_buffer("decode partials", buf, max)?;
    }
    let mut p = T1PagedAttnParams {
        b: b as u32, h: h as u32, hkv: inputs[1].shape()[1] as u32, tq: tq as u32,
        d: d as u32, num_blocks: inputs[1].shape()[0] as u32, block_size,
        max_blocks: inputs[3].shape()[1] as u32, splits: splits as u32,
        scale: f32::from_bits(scale_bits), vec4: 0,
    };
    p.vec4 = u32::from(inputs[..3].iter().all(|x| x.offset().is_multiple_of(4)));

    enc.set_pipeline(&pso);
    for (i, (input, buf)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, buf.buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    enc.set_bytes(7, &p.to_bytes());
    if decode {
        enc.set_buffer(8, partials.as_deref().unwrap_or(out).buffer(), 0);
    }
    let grid = if decode { MTLSize::new(splits, rows, 1) } else { MTLSize::new(prefill_x, heads, 1) };
    enc.dispatch_threadgroups(grid, MTLSize::x(threads));

    if let Some(partials) = partials {
        let red = ctx.pipeline(&format!("t1_attn_flash_decode_reduce_{}", node.dtype().name()))?;
        // The common reduce kernel only reads the output shape and split count.
        let reduce = T1FlashDecodeParams {
            b: p.b, h: p.h, hkv: p.hkv, tq: p.tq, tk: max_tk, d: p.d, offset: 0,
            window: 0, causal: 1, splits: p.splits, row_words: p.d, group: 0, scale: p.scale,
            direct_out: 0, kv_hs: 0, k_off: 0, v_off: 0, q_off: 0,
        };
        enc.set_pipeline(&red);
        enc.set_buffer(0, partials.buffer(), 0);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_bytes(2, &reduce.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));
        scratch.push(partials);
        return Ok(2);
    }
    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_paged_dense_dispatch_rule_is_locked() {
        assert_eq!(select_paged_dense_dispatch(1, 8, 64, true), PagedDenseDispatch::T1Decode);
        assert_eq!(select_paged_dense_dispatch(15, 64, 128, true), PagedDenseDispatch::T1Decode);
        assert_eq!(select_paged_dense_dispatch(16, 63, 128, true), PagedDenseDispatch::T1Decode);
        assert_eq!(select_paged_dense_dispatch(16, 64, 128, true), PagedDenseDispatch::T1Prefill);
        assert_eq!(select_paged_dense_dispatch(17, 1, 256, true), PagedDenseDispatch::T1Prefill);
        assert_eq!(select_paged_dense_dispatch(32, 4, 512, true), PagedDenseDispatch::T1Prefill);
        assert_eq!(select_paged_dense_dispatch(1, 4, 32, true), PagedDenseDispatch::T2Fallback);
        assert_eq!(select_paged_dense_dispatch(16, 64, 80, true), PagedDenseDispatch::T2Fallback);
        assert_eq!(select_paged_dense_dispatch(1, 4, 128, false), PagedDenseDispatch::T2Fallback);
        assert_eq!(select_paged_dense_dispatch(32, 4, 128, false), PagedDenseDispatch::T2Fallback);
        assert_eq!(
            crate::fuse::prim_code(Prim::FastKvAttentionPaged {
                scale_bits: 0,
                block_size: 16,
                max_tk: 16,
                flash_fallback: false,
            }),
            [63, 0]
        );
        assert_eq!(
            crate::fuse::prim_code(Prim::FlashAttentionPaged { scale_bits: 0, block_size: 16, max_tk: 16 }),
            [66, 0]
        );
    }

    #[test]
    fn partials_layout_guards_overflow_and_max_buffer_length() {
        assert_eq!(partials_layout(16, 128, 1, 1 << 20).unwrap(), (1, 0));
        assert_eq!(partials_layout(0, 128, 8, 1 << 20).unwrap(), (1, 0));
        let err = partials_layout(usize::MAX / 4, 128, 4, usize::MAX).unwrap_err();
        assert_eq!(err, Error::Unsupported("fast paged KV decode partials size overflow".into()));
        // When bucket(part_bytes) > max (max not page-aligned), error string matches spec.
        let err = partials_layout(1, 64, 2, 1024).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported(
                "fast paged KV decode partials (528 bytes) exceeds device max_buffer_length (1024)".into()
            )
        );
        // When cap forces splits to 1, falls back to 0-byte direct_out.
        assert_eq!(partials_layout(1024, 128, 8, 1024).unwrap(), (1, 0));
    }
}
