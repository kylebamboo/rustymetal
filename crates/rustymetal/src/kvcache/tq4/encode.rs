//! GPU encoders for Block-H64 Stage-1 TurboQuant KV-cache primitives:
//! - Tier T2 Exact (`msl/kv_tq4.metal`, `Domain::Tq4Kv`): `KvTq4Encode`, `KvTq4Decode`,
//!   `KvTq4Rotate`, `KvTq4Attention`, `KvTq4AttentionPaged` (`0-ULP` GPU == CPU).
//! - Tier T1 Fast (`msl/fast/flash_decode_tq4_t1.metal`, `Domain::FastTq4`):
//!   `FastTq4FlashDecode`, `FastTq4FlashDecodePaged`.

use super::u32_of;
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::kvcache::QUERY_CHUNK_ROWS;
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::{KvTq4Params, T1Tq4DecodeParams, THREADGROUP};
use reference::tq4::{BLOCK, QS_WORDS_PER_BLOCK};
use std::sync::Arc;

fn check_buf_len(ctx: &kernels::Context, bytes: usize, what: &str) -> Result<()> {
    if bytes > ctx.max_buffer_length {
        return Err(Error::Unsupported(format!(
            "kv_tq4: {what} ({bytes} bytes) exceeds device max_buffer_length ({})",
            ctx.max_buffer_length
        )));
    }
    Ok(())
}

/// GPU stream of all TQ4 KV primitives. Returns the number of Metal dispatches encoded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    for st in ins {
        check_buf_len(ctx, st.buffer().len(), "input buffer")?;
    }
    check_buf_len(ctx, out.buffer().len(), "output buffer")?;

    match prim {
        Prim::KvTq4Encode { kv_source_layer, is_v } => {
            let x = &inputs[0];
            let &[b, hkv, t, d] = x.shape() else {
                return Err(Error::Internal("KvTq4Encode requires 4-D input".into()));
            };
            let n_blk = d / BLOCK;
            let qw = n_blk * QS_WORDS_PER_BLOCK;
            let qs_words = b * hkv * t * qw;
            let p = KvTq4Params {
                qs_hs: (t * qw) as u64,
                meta_hs: (t * n_blk) as u64,
                src_hs: (t * d) as u64,
                b: u32_of(b, "batch")?,
                h: u32_of(hkv, "kv heads")?,
                hkv: u32_of(hkv, "kv heads")?,
                tq: u32_of(t, "rows")?,
                d: u32_of(d, "head dim")?,
                kv_source_layer,
                is_v: u32::from(is_v),
                ..KvTq4Params::default()
            };
            let total_blks = b * hkv * t * n_blk;
            let pso = ctx.pipeline(&format!("kv_tq4_encode_{}", x.dtype().name()))?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), x.offset() * x.dtype().size());
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_buffer(2, out.buffer(), qs_words * 4);
            enc.set_bytes(3, &p.to_bytes());
            enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::KvTq4Decode => {
            let (qs, meta) = (&inputs[0], &inputs[1]);
            let s = qs.shape();
            let (b, hkv, tk, d) = (s[0], s[1], s[2], node.shape()[3]);
            let qs_hs = kv_head_stride(s, qs.strides()).ok_or_else(|| Error::Internal("qs not head-strided".into()))?;
            let meta_hs = kv_head_stride(meta.shape(), meta.strides()).ok_or_else(|| Error::Internal("meta not head-strided".into()))?;
            let p = KvTq4Params {
                qs_hs: qs_hs as u64,
                meta_hs: meta_hs as u64,
                b: u32_of(b, "batch")?,
                h: u32_of(hkv, "kv heads")?,
                hkv: u32_of(hkv, "kv heads")?,
                d: u32_of(d, "head dim")?,
                tk: u32_of(tk, "rows")?,
                ..KvTq4Params::default()
            };
            let pso = ctx.pipeline(&format!("kv_tq4_decode_{}", node.dtype().name()))?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), qs.offset() * 4);
            enc.set_buffer(1, ins[1].buffer(), meta.offset() * 2);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &p.to_bytes());
            let (threads, group) = p.decode_launch(kernels::CUDA_BACKEND)?;
            enc.dispatch_threads(threads, group);
            Ok(1)
        }
        Prim::KvTq4Rotate { kv_source_layer, hkv, is_v, inverse } => {
            let x = &inputs[0];
            let &[b, h, tq, d] = x.shape() else {
                return Err(Error::Internal("KvTq4Rotate requires 4-D input".into()));
            };
            let n_blk = d / BLOCK;
            let p = KvTq4Params {
                b: u32_of(b, "batch")?,
                h: u32_of(h, "heads")?,
                hkv,
                tq: u32_of(tq, "rows")?,
                d: u32_of(d, "head dim")?,
                kv_source_layer,
                is_v: u32::from(is_v),
                inverse: u32::from(inverse),
                ..KvTq4Params::default()
            };
            let total_blks = b * h * tq * n_blk;
            let pso = ctx.pipeline(&format!("kv_tq4_rotate_{}", x.dtype().name()))?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), x.offset() * x.dtype().size());
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::KvTq4Attention { scale_bits, offset, kv_source_layer, k_q8, k_q8_group } => {
            encode_t2_attention((ctx, enc), node, inputs, ins, out, scratch, (scale_bits, offset, kv_source_layer, k_q8, k_q8_group), None)
        }
        Prim::KvTq4AttentionPaged { scale_bits, block_size, max_tk, kv_source_layer, k_q8, k_q8_group } => {
            encode_t2_attention((ctx, enc), node, inputs, ins, out, scratch, (scale_bits, 0, kv_source_layer, k_q8, k_q8_group), Some((block_size, max_tk)))
        }
        Prim::FastTq4FlashDecode { scale_bits, offset, causal, kv_source_layer, k_q8, k_q8_group } => {
            encode_t1_flash_decode((ctx, enc), node, inputs, ins, out, scratch, (scale_bits, offset, causal, kv_source_layer, k_q8, k_q8_group), None)
        }
        Prim::FastTq4FlashDecodePaged { scale_bits, block_size, max_tk, kv_source_layer, k_q8, k_q8_group } => {
            encode_t1_flash_decode((ctx, enc), node, inputs, ins, out, scratch, (scale_bits, 0, true, kv_source_layer, k_q8, k_q8_group), Some((block_size, max_tk)))
        }
        p => Err(Error::Internal(format!("{p:?} is not a TQ4 KV prim"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_t2_attention(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
    (scale_bits, offset, kv_source_layer, k_q8, k_q8_group): (u32, u32, u32, bool, u32),
    paged: Option<(u32, u32)>,
) -> Result<usize> {
    let dt = node.dtype();
    let q = &inputs[0];
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("KvTq4Attention requires 4-D q".into()));
    };
    let n_blk = d / BLOCK;
    let v_idx = if k_q8 { 2 } else { 3 };
    let (v_qs, v_meta) = (&inputs[v_idx], &inputs[v_idx + 1]);
    let hkv = v_qs.shape()[1];
    let heads = b * h;
    if tq <= 4 {
        crate::alloc::clear_prefill_scratch();
    }
    let tk = match paged {
        Some((_, max_tk)) => max_tk as usize,
        None => (offset as usize + tq).min(v_qs.shape()[2]),
    };
    let row_bytes = tk.checked_mul(dt.size()).ok_or_else(|| Error::Unsupported("kv_tq4 attention scratch size".into()))?;
    let cap = crate::eval::attention_decode_cap(ctx.max_buffer_length);
    let forced = QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
    let c = if forced > 0 { forced.clamp(1, tq) } else { tq };
    let n = crate::eval::attention_decode_pass_rows(heads * c, row_bytes, cap).ok_or_else(|| {
        Error::Unsupported(format!(
            "TQ4 KV attention over {tk} visible keys needs {row_bytes} score bytes per head row, past the {cap}-byte decode scratch cap"
        ))
    })?;
    let n = limit_t2_pass_rows(n, kernels::CUDA_BACKEND);
    let sc_bytes = row_bytes.checked_mul(n).ok_or_else(|| Error::Unsupported("kv_tq4 scratch overflow".into()))?;
    check_buf_len(ctx, sc_bytes, "score scratch")?;
    let sc = Arc::new(Storage::alloc(sc_bytes)?);

    let (qs_hs, meta_hs, k_q8_hs, num_blocks, block_size, max_blocks, bt_idx) = match paged {
        Some((bs, _)) => {
            let bi = v_idx + 2;
            (0u64, 0u64, 0u64, u32_of(v_qs.shape()[0], "num_blocks")?, bs, u32_of(inputs[bi].shape()[1], "max_blocks")?, Some(bi))
        }
        None => {
            let qhs = kv_head_stride(v_qs.shape(), v_qs.strides()).ok_or_else(|| Error::Internal("v_qs stride".into()))? as u64;
            let mhs = kv_head_stride(v_meta.shape(), v_meta.strides()).ok_or_else(|| Error::Internal("v_meta stride".into()))? as u64;
            let k8hs = if k_q8 {
                kv_head_stride(inputs[1].shape(), inputs[1].strides()).ok_or_else(|| Error::Internal("k_q8 stride".into()))? as u64
            } else {
                0
            };
            (qhs, mhs, k8hs, 0, 0, 0, None)
        }
    };
    let mut p = KvTq4Params {
        qs_hs,
        meta_hs,
        k_q8_hs,
        src_hs: 0,
        b: u32_of(b, "batch")?,
        h: u32_of(h, "heads")?,
        hkv: u32_of(hkv, "kv heads")?,
        tq: u32_of(tq, "query rows")?,
        d: u32_of(d, "head dim")?,
        offset,
        tk: u32_of(tk, "visible keys")?,
        i0: 0,
        c: 0,
        r0: 0,
        kv_source_layer,
        is_v: 0,
        inverse: 0,
        num_blocks,
        block_size,
        max_blocks,
        start_pos: 0,
        n_write_blks: 0,
        k_q8_row_len: if k_q8 { u32_of(inputs[1].shape()[3], "k_q8 row_len")? } else { 0 },
        group: k_q8_group,
        scale: dt.load(dt.store(f32::from_bits(scale_bits))),
        _pad: 0,
    };

    let dtn = dt.name();
    let p_tag = if paged.is_some() { "_paged" } else { "" };
    let k_tag = if k_q8 { "_k8" } else { "" };
    let scores = ctx.pipeline(&format!("kv_tq4{p_tag}_scores{k_tag}_{dtn}"))?;
    let softmax = ctx.pipeline(&format!("kv_tq4{p_tag}_softmax_{dtn}"))?;
    let pv = ctx.pipeline(&format!("kv_tq4{p_tag}_pv_{dtn}"))?;

    let (km_buf, km_off) = if k_q8 { (ins[1].buffer(), 0usize) } else { (ins[2].buffer(), inputs[2].offset() * 2) };
    let (bt_buf, bt_off, sl_buf, sl_off, of_buf, of_off) = match bt_idx {
        Some(bi) => (
            ins[bi].buffer(), inputs[bi].offset() * 4,
            ins[bi + 1].buffer(), inputs[bi + 1].offset() * 4,
            ins[bi + 2].buffer(), inputs[bi + 2].offset() * 4,
        ),
        None => (ins[0].buffer(), 0, ins[0].buffer(), 0, ins[0].buffer(), 0),
    };

    let mut dispatches = 0;
    for (i0, r0) in (0..tq).step_by(c).flat_map(|i0| (0..heads * c.min(tq - i0)).step_by(n).map(move |r0| (i0, r0))) {
        let cc = c.min(tq - i0);
        (p.i0, p.c, p.r0) = (i0 as u32, cc as u32, r0 as u32);
        let rows = n.min(heads * cc - r0);
        let pbytes = p.to_bytes();

        enc.set_pipeline(&scores);
        enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
        enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * 4);
        enc.set_buffer(2, km_buf, km_off);
        enc.set_buffer(3, sc.buffer(), 0);
        enc.set_bytes(4, &pbytes);
        enc.set_buffer(5, bt_buf, bt_off);
        enc.set_buffer(6, sl_buf, sl_off);
        enc.set_buffer(7, of_buf, of_off);
        enc.dispatch_threadgroups(MTLSize::new(tk.div_ceil(THREADGROUP), rows, 1), MTLSize::x(THREADGROUP));

        enc.set_pipeline(&softmax);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_bytes(1, &pbytes);
        enc.set_buffer(2, sl_buf, sl_off);
        enc.set_buffer(3, of_buf, of_off);
        enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));

        enc.set_pipeline(&pv);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[v_idx].buffer(), v_qs.offset() * 4);
        enc.set_buffer(2, ins[v_idx + 1].buffer(), v_meta.offset() * 2);
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &pbytes);
        enc.set_buffer(5, bt_buf, bt_off);
        enc.set_buffer(6, sl_buf, sl_off);
        enc.set_buffer(7, of_buf, of_off);
        enc.dispatch_threadgroups(MTLSize::new(n_blk.div_ceil(16), rows, 1), MTLSize::x(THREADGROUP));
        dispatches += 3;
    }
    scratch.push(sc);
    Ok(dispatches)
}

fn limit_t2_pass_rows(n: usize, cuda: bool) -> usize {
    if cuda { n.min(u16::MAX as usize) } else { n }
}

#[cfg(test)]
#[test]
fn cuda_tq4_attention_caps_y_and_retains_the_tail_pass() {
    for rows in [65_535usize, 65_536] {
        let n = limit_t2_pass_rows(rows, true);
        assert_eq!(n, 65_535);
        assert_eq!(limit_t2_pass_rows(rows, false), rows);
        let passes: Vec<_> = (0..rows).step_by(n).map(|r0| (r0, n.min(rows - r0))).collect();
        if rows == 65_535 {
            assert_eq!(passes, [(0, 65_535)]);
        } else {
            assert_eq!(passes, [(0, 65_535), (65_535, 1)]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_t1_flash_decode(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
    (scale_bits, offset, causal, kv_source_layer, k_q8, k_q8_group): (u32, u32, bool, u32, bool, u32),
    paged: Option<(u32, u32)>,
) -> Result<usize> {
    let dt = node.dtype();
    let q = &inputs[0];
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("FastTq4FlashDecode requires 4-D q".into()));
    };
    let v_idx = if k_q8 { 2 } else { 3 };
    let (v_qs, v_meta) = (&inputs[v_idx], &inputs[v_idx + 1]);
    let hkv = v_qs.shape()[1];
    let rows = b
        .checked_mul(h)
        .and_then(|bh| bh.checked_mul(tq))
        .ok_or_else(|| Error::Unsupported("t1_tq4_flash_decode partials overflow".into()))?;
    crate::alloc::clear_prefill_scratch();

    let (tk, qs_hs, meta_hs, k_q8_hs, num_blocks, block_size, max_blocks, bt_idx) = match paged {
        Some((bs, max_tk)) => {
            let bi = v_idx + 2;
            (max_tk as usize, 0u64, 0u64, 0u64, u32_of(v_qs.shape()[0], "num_blocks")?, bs, u32_of(inputs[bi].shape()[1], "max_blocks")?, Some(bi))
        }
        None => {
            let qhs = kv_head_stride(v_qs.shape(), v_qs.strides()).ok_or_else(|| Error::Internal("v_qs stride".into()))? as u64;
            let mhs = kv_head_stride(v_meta.shape(), v_meta.strides()).ok_or_else(|| Error::Internal("v_meta stride".into()))? as u64;
            let k8hs = if k_q8 {
                kv_head_stride(inputs[1].shape(), inputs[1].strides()).ok_or_else(|| Error::Internal("k_q8 stride".into()))? as u64
            } else {
                0
            };
            (v_qs.shape()[2], qhs, mhs, k8hs, 0, 0, 0, None)
        }
    };
    let splits = crate::eval::fast_attn::flash_decode_splits(tk, rows, d);
    let part_bytes = rows
        .checked_mul(splits)
        .and_then(|x| x.checked_mul(d + 2))
        .and_then(|x| x.checked_mul(4))
        .ok_or_else(|| Error::Unsupported("t1_tq4_flash_decode partials overflow".into()))?;
    check_buf_len(ctx, part_bytes, "t1_tq4 partials")?;
    let partials = Arc::new(Storage::alloc(part_bytes)?);

    let p = T1Tq4DecodeParams {
        qs_hs,
        meta_hs,
        k_q8_hs,
        b: u32_of(b, "batch")?,
        h: u32_of(h, "heads")?,
        hkv: u32_of(hkv, "kv heads")?,
        tq: u32_of(tq, "query rows")?,
        tk: u32_of(tk, "tk")?,
        d: u32_of(d, "head dim")?,
        offset,
        causal: u32::from(causal),
        splits: u32_of(splits, "splits")?,
        kv_source_layer,
        k_q8_row_words: if k_q8 { u32_of(inputs[1].shape()[3], "k_q8_row_words")? } else { 0 },
        k_q8_group_shift: if k_q8 { k_q8_group.trailing_zeros() } else { 0 },
        num_blocks,
        block_size,
        max_blocks,
        scale: f32::from_bits(scale_bits),
    };
    let pbytes = p.to_bytes();

    let prefix = match (paged.is_some(), k_q8) {
        (false, false) => "t1_tq4_flash_decode",
        (true, false) => "t1_tq4_flash_decode_paged",
        (false, true) => "t1_tq4_flash_decode_k8v4",
        (true, true) => "t1_tq4_flash_decode_k8v4_paged",
    };
    let dec_pso = ctx.pipeline(&format!("{prefix}_d{d}_{}", dt.name()))?;
    let red_pso = ctx.pipeline(&format!("t1_tq4_flash_decode_reduce_{}", dt.name()))?;
    let (km_buf, km_off) = if k_q8 { (ins[1].buffer(), 0usize) } else { (ins[2].buffer(), inputs[2].offset() * 2) };
    let (bt_buf, bt_off, sl_buf, sl_off, of_buf, of_off) = match bt_idx {
        Some(bi) => (
            ins[bi].buffer(), inputs[bi].offset() * 4,
            ins[bi + 1].buffer(), inputs[bi + 1].offset() * 4,
            ins[bi + 2].buffer(), inputs[bi + 2].offset() * 4,
        ),
        None => (ins[0].buffer(), 0, ins[0].buffer(), 0, ins[0].buffer(), 0),
    };

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * 4);
    enc.set_buffer(2, km_buf, km_off);
    enc.set_buffer(3, ins[v_idx].buffer(), v_qs.offset() * 4);
    enc.set_buffer(4, ins[v_idx + 1].buffer(), v_meta.offset() * 2);
    enc.set_buffer(5, partials.buffer(), 0);
    enc.set_bytes(6, &pbytes);
    enc.set_buffer(7, bt_buf, bt_off);
    enc.set_buffer(8, sl_buf, sl_off);
    enc.set_buffer(9, of_buf, of_off);
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(128), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(2)
}
