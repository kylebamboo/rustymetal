//! Host dispatch for multi-query Split-K FlashDecoding (`t1_attn_flash_decode_mq_d{D}_{dt}`,
//! `flash_decode_mq_t1.metal`): dense ungated `tq in 2..=15` speculative verify sharing one K/V
//! read across `RT` contiguous `(g, qi)` query rows per KV head (`RT = 4` for `D in {64, 128, 256}`,
//! `RT = 2` for `D = 512`). Any ineligibility returns `Ok(None)` before encoding any command so the
//! caller falls back cleanly to `encode_flash_decode`.

use super::NodeEncoder;
use super::fast_attn::T1FlashDecodeParams;
use super::params::use_t1_flash_decode_mq;
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

const TG_MEMORY_LIMIT: usize = 32 * 1024;
const MQ_THREADS: usize = 128;

/// Rows packed per threadgroup tile for `t1_attn_flash_decode_mq_d{D}_{dt}`:
/// `RT = 4` for `D in {64, 128, 256}` and `RT = 2` for `D = 512` (0 register spills).
#[inline]
pub(crate) const fn mq_row_tile(d: usize) -> usize {
    if d == 512 { 2 } else { 4 }
}

// Floor division avoids launching a sparsely occupied extra wave of heavy MQ groups.
fn mq_splits(vis_est: usize, tg_rows: usize, d: usize, target_tgs: usize) -> usize {
    let min_keys = if d == 512 && tg_rows <= 16 { 16 } else { 64 };
    let occupancy = (target_tgs / tg_rows.max(1)).clamp(2, 32);
    (vis_est / min_keys).clamp(1, occupancy)
}

#[cfg(test)]
#[test]
fn mq_splits_stay_within_one_wave_at_verify_occupancies() {
    for (rows, splits) in [(40, 6), (64, 4), (80, 3), (120, 2)] {
        assert_eq!(mq_splits(8192, rows, 128, 256), splits);
        assert_eq!(mq_splits(127, rows, 128, 256), 1);
    }
}

/// Checked scratch byte size for multi-split `flash_decode_mq` partials.
pub(crate) fn mq_scratch_bytes(rows: usize, splits: usize, d: usize) -> Result<usize> {
    let overflow = || Error::Unsupported("FastFlashAttention mq scratch size overflow".into());
    let part_stride = d.checked_add(2).ok_or_else(overflow)?;
    rows.checked_mul(splits)
        .and_then(|v| v.checked_mul(part_stride))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)
}

/// Try to encode `Prim::FastFlashAttention` via `t1_attn_flash_decode_mq_d{D}_{dt}`.
/// Returns `Ok(None)` without encoding any command when the shape/pipeline does not qualify.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_flash_decode_mq(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    (causal, offset, window, ring): (u32, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
    kv_hs: usize,
    gated: bool,
) -> Result<Option<usize>> {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let (qs, ks) = (q.shape(), k.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let hkv = ks[1];
    let tk = if ring == 0 { ks[2] } else { offset as usize + tq };
    let is_q8 = k.dtype() == crate::Dtype::U32;
    if !use_t1_flash_decode_mq(gated, is_q8, tq, tk, d, b, h, hkv) {
        return Ok(None);
    }

    let dt = crate::kvcache::kernel_dt(node.dtype(), k.dtype());
    let dec_kname = format!("t1_attn_flash_decode_mq_d{d}_{dt}");
    let Ok(dec_pso) = ctx.pipeline(&dec_kname) else {
        return Ok(None);
    };
    if dec_pso.max_total_threads_per_threadgroup() < MQ_THREADS
        || dec_pso.static_threadgroup_memory_length() > TG_MEMORY_LIMIT
    {
        return Ok(None);
    }

    let rt = mq_row_tile(d);
    let g = h / hkv;
    let g_rows = g.checked_mul(tq).ok_or_else(|| Error::Unsupported("FastFlashAttention mq scratch size overflow".into()))?;
    let tiles = g_rows.div_ceil(rt);
    let b_hkv = b * hkv;
    let tg_rows = b_hkv.saturating_mul(tiles);
    let vis_est = if window > 0 { tk.min(window as usize) } else { tk };
    let splits = mq_splits(vis_est, tg_rows, d, super::t1_thresholds::active_t1_thresholds().flash_decode_splitk_target_tgs);
    let direct_out = splits == 1;

    let fp = T1FlashDecodeParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk: tk as u32,
        d: d as u32,
        offset,
        window,
        causal,
        splits: splits as u32,
        row_words: d as u32,
        group: ring,
        scale: f32::from_bits(scale_bits),
        direct_out: u32::from(direct_out),
        kv_hs: kv_hs as u64,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        q_off: q.offset() as u64,
    };
    let fp_bytes = fp.to_bytes();

    if direct_out {
        enc.set_pipeline(&dec_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &fp_bytes);
        enc.set_buffer(5, out.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(tiles, 1, b_hkv), MTLSize::x(MQ_THREADS));
        return Ok(Some(1));
    }

    let rows = b
        .checked_mul(h)
        .and_then(|v| v.checked_mul(tq))
        .ok_or_else(|| Error::Unsupported("FastFlashAttention mq scratch size overflow".into()))?;
    let bytes = mq_scratch_bytes(rows, splits, d)?;
    let partials = Arc::new(Storage::alloc(bytes)?);
    let red_pso = ctx.pipeline(&format!("t1_attn_flash_decode_reduce_{}", node.dtype().name()))?;

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, partials.buffer(), 0);
    enc.set_bytes(4, &fp_bytes);
    enc.set_buffer(5, out.buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(tiles, splits, b_hkv), MTLSize::x(MQ_THREADS));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp_bytes);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(Some(2))
}
