//! Bit-exact (T2) paged FlashAttention (`Prim::FlashAttentionPaged`):
//! CPU reference (`reference::flash_attention::flash_row_segments`) and Metal GPU encoder
//! (`msl/flash_attention_paged.metal`, lazy `Domain::FlashPaged`, reusing `flash_combine_{f32,f16,bf16}`).

use super::u32_of;
use crate::alloc::Storage;
use crate::array::Array;
use crate::layout::{Win, span};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{AttnParams, FlashPagedParams, FlashParams};
use reference::flash_attention::SEGMENT;
use std::sync::Arc;

const DECODE_MAX_TQ: usize = 4;

fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

fn dims_per_thread(d: usize) -> usize {
    match d.div_ceil(128) {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}

/// CPU reference stream for `Prim::FlashAttentionPaged` (0-ULP twin of `flash_attention_paged.metal`
/// and contiguous `Array::try_flash_attention`).
pub(super) fn run_cpu(
    scale_bits: u32,
    block_size: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let odt = node.dtype();
    let (q, k_pool, v_pool, bt, sl, offs) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5]);
    let (qs, ks) = (q.shape(), k_pool.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (num_blocks, hkv, bs) = (ks[0], ks[1], block_size as usize);
    let max_blocks = bt.shape()[1];

    let qb = bits_of(&ins[0], q)?;
    let qv: Vec<f32> = (0..q.size()).map(|i| odt.load(qb[q.offset() + i])).collect();
    let kb = bits_of(&ins[1], k_pool)?;
    let kv: Vec<f32> = (0..k_pool.size()).map(|i| k_pool.dtype().load(kb[k_pool.offset() + i])).collect();
    let vb = bits_of(&ins[2], v_pool)?;
    let vv: Vec<f32> = (0..v_pool.size()).map(|i| v_pool.dtype().load(vb[v_pool.offset() + i])).collect();
    let bt_win = bits_of(&ins[3], bt)?;
    let bt_vec: Vec<u32> = (0..bt.size()).map(|i| bt_win[bt.offset() + i]).collect();
    let sl_win = bits_of(&ins[4], sl)?;
    let sl_vec: Vec<u32> = (0..sl.size()).map(|i| sl_win[sl.offset() + i]).collect();
    let off_win = bits_of(&ins[5], offs)?;
    let off_vec: Vec<u32> = (0..offs.size()).map(|i| off_win[offs.offset() + i]).collect();

    for s in 0..b {
        let len = sl_vec[s] as usize;
        let n_blks = len.div_ceil(bs);
        if n_blks > max_blocks {
            return Err(Error::InvalidArgument(format!(
                "paged_kv: seq.len {len} exceeds blocks*block_size {}",
                max_blocks.saturating_mul(bs)
            )));
        }
        for bi in 0..n_blks {
            let phys = bt_vec[s * max_blocks + bi];
            if (phys as usize) >= num_blocks {
                return Err(Error::InvalidArgument(format!(
                    "PagedAttention: block_table[{s}][{bi}] = {phys} out of bounds (num_blocks={num_blocks})"
                )));
            }
        }
    }

    let scale_t = odt.load(odt.store(f32::from_bits(scale_bits)));
    let out = crate::moe::par_map(b * h * tq, |row| {
        let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
        let hk = hh / (h / hkv);
        let bt_row = &bt_vec[bb * max_blocks..(bb + 1) * max_blocks];
        let seq_len = sl_vec[bb] as usize;
        let vis_end = (off_vec[bb] as usize + i + 1).min(seq_len);
        let n_segs = vis_end.div_ceil(SEGMENT);
        let o = reference::flash_attention::flash_row_segments(
            odt,
            scale_t,
            true,
            seq_len,
            0..n_segs,
            &qv[row * d..(row + 1) * d],
            |j| {
                let phys = bt_row[j / bs] as usize;
                let base = ((phys * hkv + hk) * bs + (j % bs)) * d;
                &kv[base..base + d]
            },
            |j| {
                let phys = bt_row[j / bs] as usize;
                let base = ((phys * hkv + hk) * bs + (j % bs)) * d;
                &vv[base..base + d]
            },
            |j| j < vis_end,
        );
        o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
    })?;
    Ok(out.into_iter().flatten().collect())
}

/// GPU encoder for `Prim::FlashAttentionPaged` (returns dispatch count).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (scale_bits, block_size, max_tk): (u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    let (q, k_pool, v_pool, bt, sl, offs) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5]);
    let (qs, ks) = (q.shape(), k_pool.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (num_blocks, hkv, max_blocks) = (ks[0], ks[1], bt.shape()[1]);
    let kv_dt = k_pool.dtype();
    let name = super::kernel_dt(dt, kv_dt);
    let dc = dims_per_thread(d);
    let nseg = (max_tk as usize).div_ceil(SEGMENT);
    let group_rows = (h / hkv) * tq;
    let kv_groups = b * hkv;
    let scale = dt.load(dt.store(f32::from_bits(scale_bits)));
    let make_params = |mode: u32| -> Result<[u8; FlashPagedParams::MSL_SIZE]> {
        Ok(FlashPagedParams {
            b: u32_of(b, "batch")?,
            h: u32_of(h, "heads")?,
            hkv: u32_of(hkv, "kv heads")?,
            tq: u32_of(tq, "query rows")?,
            d: u32_of(d, "head dim")?,
            num_blocks: u32_of(num_blocks, "num_blocks")?,
            block_size,
            max_blocks: u32_of(max_blocks, "max_blocks")?,
            nseg: u32_of(nseg, "segments")?,
            mode,
            scale,
        }
        .to_bytes())
    };
    let bind = |enc: &crate::eval::NodeEncoder| {
        enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
        enc.set_buffer(1, ins[1].buffer(), k_pool.offset() * kv_dt.size());
        enc.set_buffer(2, ins[2].buffer(), v_pool.offset() * kv_dt.size());
        enc.set_buffer(3, ins[3].buffer(), bt.offset() * 4);
        enc.set_buffer(4, ins[4].buffer(), sl.offset() * 4);
        enc.set_buffer(5, ins[5].buffer(), offs.offset() * 4);
        enc.set_buffer(6, out.buffer(), 0);
    };

    if tq > DECODE_MAX_TQ {
        let r = if d > 256 { kernels::FLASH_PREFILL_ROWS_WIDE } else { kernels::FLASH_PREFILL_ROWS };
        let nt = if dt == Dtype::F32 && kv_dt == Dtype::F32 && d <= 128 {
            kernels::FLASH_PREFILL_THREADS_F32
        } else {
            kernels::FLASH_PREFILL_THREADS
        };
        let pname = format!("flash_paged_prefill_r{r}_t{nt}_d{dc}_{name}");
        let pipe = ctx.pipeline(&pname)?;
        if nt > pipe.max_total_threads_per_threadgroup() {
            return Err(Error::Unsupported(format!(
                "{pname}: {nt} threads per threadgroup, pipeline max {}",
                pipe.max_total_threads_per_threadgroup()
            )));
        }
        enc.set_pipeline(&pipe);
        bind(enc);
        enc.set_bytes(7, &make_params(1)?);
        enc.dispatch_threadgroups(MTLSize::new(group_rows.div_ceil(r), kv_groups, 1), MTLSize::x(nt));
        return Ok(1);
    }

    crate::alloc::clear_prefill_scratch();
    let dr = [1usize, 2, 4, 8].into_iter().find(|&r| r >= group_rows).unwrap_or(8);
    let dname = format!("flash_paged_decode_r{dr}_d{dc}_{name}");
    let tg = MTLSize::x(128);
    if nseg == 1 {
        enc.set_pipeline(&*ctx.pipeline(&dname)?);
        bind(enc);
        enc.set_bytes(7, &make_params(1)?);
        enc.set_buffer(8, out.buffer(), 0); // unused in mode 1
        enc.dispatch_threadgroups(MTLSize::new(1, group_rows.div_ceil(dr), kv_groups), tg);
        return Ok(1);
    }

    let rows = b
        .checked_mul(h)
        .and_then(|bh| bh.checked_mul(tq))
        .ok_or_else(|| Error::Unsupported("flash attention scratch size".into()))?;
    let bytes = rows
        .checked_mul(nseg.max(1))
        .and_then(|x| x.checked_mul((d + 2) * 4))
        .ok_or_else(|| Error::Unsupported("flash attention scratch size".into()))?;
    let part = Arc::new(Storage::alloc(bytes)?);
    let mut dispatches = 0;
    if nseg > 0 {
        enc.set_pipeline(&*ctx.pipeline(&dname)?);
        bind(enc);
        enc.set_bytes(7, &make_params(0)?);
        enc.set_buffer(8, part.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(nseg, group_rows.div_ceil(dr), kv_groups), tg);
        dispatches += 1;
    }
    let comb = ctx.pipeline(&format!("flash_combine_{}", dt.name()))?;
    let ap = AttnParams { d: u32_of(d, "head dim")?, ..Default::default() };
    let fp = FlashParams { nseg: u32_of(nseg, "segments")?, ..Default::default() };
    enc.set_pipeline(&comb);
    enc.set_buffer(0, part.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &ap.to_bytes());
    enc.set_bytes(3, &fp.to_bytes());
    let width = d.min(comb.max_total_threads_per_threadgroup()).max(1);
    enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(width, 1, 1));
    scratch.push(part);
    Ok(dispatches + 1)
}
