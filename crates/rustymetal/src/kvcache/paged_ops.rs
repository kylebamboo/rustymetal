//! Paged KV-cache primitives (`PagedKvCopyBlock`, `PagedKvWrite`, `KvAttentionPaged`):
//! graph constructors, bit-exact CPU reference execution, and GPU encoders.

use super::{QUERY_CHUNK_ROWS, store, u32_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{KvPagedParams, THREADGROUP};
use std::sync::Arc;

fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

fn read_ready_u32(a: &Array, what: &str) -> Result<Vec<u32>> {
    let st = a
        .storage()
        .ok_or_else(|| Error::InvalidArgument(format!("kv_attention_paged: {what} must be evaluated")))?;
    if a.size() == 0 {
        return Ok(Vec::new());
    }
    if a.is_row_major() {
        return st.read_bits_range(Dtype::U32, a.offset(), a.offset() + a.size());
    }
    let data = bits_of(&st, a)?;
    Ok((0..a.size())
        .map(|i| data[crate::layout::strided_offset(i, a.shape(), a.strides(), a.offset())])
        .collect())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PagedAttnMode {
    Exact,
    Flash,
    Fast { flash_fallback: bool },
}

impl Array {
    /// Crate-internal in-place single-block CoW copy inside a `[num_blocks, Hkv, block_size, D]`
    /// paged KV pool (`src_blk != dst_blk`, raw bit copy).
    pub(crate) fn try_paged_kv_copy_block(pool: &Array, src_blk: u32, dst_blk: u32) -> Result<Array> {
        let ps = pool.shape();
        if pool.ndim() != 4 || pool.offset() != 0 || !pool.is_row_major() {
            return Err(invalid("paged_kv_copy_block: pool must be a contiguous 4-D array at offset 0".into()));
        }
        if !matches!(pool.dtype().size(), 2 | 4) {
            return Err(invalid(format!("paged_kv_copy_block: unsupported dtype {:?}", pool.dtype())));
        }
        let num_blocks = ps[0];
        if (src_blk as usize) >= num_blocks || (dst_blk as usize) >= num_blocks || src_blk == dst_blk {
            return Err(invalid(format!(
                "paged_kv_copy_block: invalid blocks src={src_blk} dst={dst_blk} (num_blocks={num_blocks})"
            )));
        }
        let blk_elems = ps[1].saturating_mul(ps[2]).saturating_mul(ps[3]);
        if blk_elems == 0 {
            return Err(invalid("paged_kv_copy_block: block element count must be non-zero".into()));
        }
        u32_of(blk_elems, "paged kv block elements")?;
        Array::op(
            Prim::PagedKvCopyBlock { src_blk, dst_blk },
            pool.dtype(),
            ps.to_vec(),
            pool.device(),
            vec![pool.clone()],
        )
    }

    /// Crate-internal in-place scatter write of `[1, Hkv, T, D]` into physical blocks `block_ids`
    /// (`U32 [n_write_blks]`) of a `[num_blocks, Hkv, block_size, D]` paged KV pool starting at
    /// logical position `start_pos`.
    pub(crate) fn try_paged_kv_write(
        pool: &Array,
        src: &Array,
        block_ids: &Array,
        block_size: usize,
        start_pos: usize,
    ) -> Result<Array> {
        let ps = pool.shape();
        let ss = src.shape();
        if pool.ndim() != 4 || pool.offset() != 0 || !pool.is_row_major() || block_size == 0 || ps[2] != block_size {
            return Err(invalid("paged_kv_write: pool must be contiguous [num_blocks, Hkv, block_size, D]".into()));
        }
        if !matches!(pool.dtype().size(), 2 | 4) {
            return Err(invalid(format!("paged_kv_write: unsupported dtype {:?}", pool.dtype())));
        }
        if src.ndim() != 4
            || ss[0] != 1
            || ss[1] != ps[1]
            || ss[3] != ps[3]
            || src.dtype() != pool.dtype()
            || src.device() != pool.device()
        {
            return Err(invalid(format!(
                "paged_kv_write: src {:?} {:?} mismatches pool {:?} {:?}",
                ss,
                src.dtype(),
                ps,
                pool.dtype()
            )));
        }
        if block_ids.ndim() != 1 || block_ids.dtype() != Dtype::U32 || block_ids.device() != pool.device() {
            return Err(invalid("paged_kv_write: block_ids must be 1-D U32 on pool device".into()));
        }
        let t = ss[2];
        if t == 0 {
            return Ok(pool.clone());
        }
        let bs32 = u32_of(block_size, "paged kv block_size")?;
        let start32 = u32_of(start_pos, "paged kv start_pos")?;
        u32_of(src.size(), "paged kv write elements")?;
        let end = start_pos
            .checked_add(t)
            .ok_or_else(|| invalid("paged_kv_write: token length overflow".into()))?;
        u32_of(end, "paged kv end_pos")?;
        let need_blks = end.div_ceil(block_size) - (start_pos / block_size);
        if block_ids.size() < need_blks {
            return Err(invalid(format!(
                "paged_kv_write: block_ids len {} < needed {need_blks}",
                block_ids.size()
            )));
        }
        let ins = vec![pool.clone(), src.try_contiguous()?, block_ids.try_contiguous()?];
        Array::op(
            Prim::PagedKvWrite { block_size: bs32, start_pos: start32 },
            pool.dtype(),
            ps.to_vec(),
            pool.device(),
            ins,
        )
    }

    /// Exact full-mode attention of `q` `[B, H, Tq, D]` over paged KV pools `k_pool`, `v_pool`
    /// `[num_blocks, Hkv, block_size, D]` indexed by `block_table` (`U32 [B, max_blocks]`),
    /// `seq_lens` (`U32 [B]`), and `offsets` (`U32 [B]`).
    ///
    /// Requires uniform full-causal GQA (`H` a positive multiple of `Hkv`, no sliding window, sinks, or quantisation).
    /// Strictly bounds `j < min(offsets[s] + i + 1, seq_lens[s])` and `phys < num_blocks`
    /// (Invariant I1: stale tail rows are never read); 0-ULP GPU == CPU == contiguous
    /// [`Array::try_kv_attention`] in full mode.
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_attention_paged(
        q: &Array,
        k_pool: &Array,
        v_pool: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
    ) -> Result<Array> {
        Self::build_kv_attention_paged(q, k_pool, v_pool, block_table, seq_lens, offsets, scale, block_size, PagedAttnMode::Exact)
    }

    /// T2 online-softmax flash attention over paged KV pools (`D <= 512`, `0-ULP` GPU == CPU ==
    /// contiguous [`Array::try_flash_attention`]).
    #[allow(clippy::too_many_arguments)]
    pub fn try_flash_attention_paged(
        q: &Array,
        k_pool: &Array,
        v_pool: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
    ) -> Result<Array> {
        Self::build_kv_attention_paged(q, k_pool, v_pool, block_table, seq_lens, offsets, scale, block_size, PagedAttnMode::Flash)
    }

    /// Fast full-causal GPU attention over the same validated paged layout as
    /// [`Self::try_kv_attention_paged`]. Unsupported GPU shapes fall back to exact attention.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_kv_attention_paged(
        q: &Array,
        k_pool: &Array,
        v_pool: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
    ) -> Result<Array> {
        Self::build_kv_attention_paged(
            q, k_pool, v_pool, block_table, seq_lens, offsets, scale, block_size,
            PagedAttnMode::Fast { flash_fallback: false },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_fast_kv_attention_paged_with(
        q: &Array,
        k_pool: &Array,
        v_pool: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
        flash_fallback: bool,
    ) -> Result<Array> {
        Self::build_kv_attention_paged(
            q, k_pool, v_pool, block_table, seq_lens, offsets, scale, block_size,
            PagedAttnMode::Fast { flash_fallback },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_kv_attention_paged(
        q: &Array,
        k_pool: &Array,
        v_pool: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
        mode: PagedAttnMode,
    ) -> Result<Array> {
        let op_name = if mode == PagedAttnMode::Flash { "flash_attention_paged" } else { "kv_attention_paged" };
        q.require_float(op_name)?;
        let (qs, ks, vs) = (q.shape(), k_pool.shape(), v_pool.shape());
        let (bts, sls, offs) = (block_table.shape(), seq_lens.shape(), offsets.shape());
        let max_d = crate::flash::MAX_D;
        if mode == PagedAttnMode::Flash && q.ndim() == 4 && qs[3] > max_d {
            return Err(invalid(format!("flash_attention_paged: head_dim {} exceeds MAX_D (512)", qs[3])));
        }
        let fast = matches!(mode, PagedAttnMode::Fast { .. });
        let shapes_ok = q.ndim() == 4
            && k_pool.ndim() == 4
            && ks == vs
            && block_table.ndim() == 2
            && seq_lens.ndim() == 1
            && offsets.ndim() == 1
            && qs[0] > 0
            && qs[1] > 0
            && qs[2] > 0
            && ks[0] > 0
            && ks[1] > 0
            && block_size > 0
            && ks[2] == block_size
            && qs[1].is_multiple_of(ks[1])
            && qs[3] > 0
            && qs[3] <= max_d
            && ks[3] == qs[3]
            && bts[0] == qs[0]
            && sls[0] == qs[0]
            && offs[0] == qs[0];
        let dev = q.device();
        let devs_ok = k_pool.device() == dev
            && v_pool.device() == dev
            && block_table.device() == dev
            && seq_lens.device() == dev
            && offsets.device() == dev;
        let kv_dt_ok = k_pool.dtype() == v_pool.dtype()
            && (k_pool.dtype() == q.dtype() || store::kv_dtype_ok(q.dtype(), k_pool.dtype()));
        let idx_dt_ok = block_table.dtype() == Dtype::U32
            && seq_lens.dtype() == Dtype::U32
            && offsets.dtype() == Dtype::U32;
        if !shapes_ok || !devs_ok || !kv_dt_ok || !idx_dt_ok || !scale.is_finite() {
            return Err(invalid(format!(
                "kv_attention_paged: q {qs:?} {:?}, k_pool {ks:?} {:?}, block_table {bts:?}, seq_lens {sls:?}, offsets {offs:?}",
                q.dtype(),
                k_pool.dtype()
            )));
        }
        let (b, h, tq, _d) = (qs[0], qs[1], qs[2], qs[3]);
        let (num_blocks, max_blocks) = (ks[0], bts[1]);
        let bt_vals = read_ready_u32(block_table, "block_table")?;
        let sl_vals = read_ready_u32(seq_lens, "seq_lens")?;
        let off_vals = read_ready_u32(offsets, "offsets")?;

        let max_cap = max_blocks
            .checked_mul(block_size)
            .ok_or_else(|| invalid("paged_kv: block_table capacity overflow".into()))?;
        let mut max_tk = 0usize;
        for s in 0..b {
            let len = sl_vals[s] as usize;
            let offset = off_vals[s] as usize;
            if fast {
                crate::eval::fast_attn::check_t1_logical_endpoint(len as u64)?;
                crate::eval::fast_attn::check_t1_logical_endpoint(offset as u64 + tq as u64)?;
            }
            if len > max_cap {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: seq.len {len} exceeds blocks*block_size {max_cap}"
                )));
            }
            let end = offset
                .checked_add(tq)
                .filter(|&e| e >= 1 && u32::try_from(e).is_ok())
                .ok_or_else(|| invalid(format!("paged_kv: offset {offset} + tq {tq} must be in 1..2^32")))?;
            if end > len {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: offset {offset} + tq {tq} exceeds seq.len {len}"
                )));
            }
            let n_blks = len.div_ceil(block_size);
            for bi in 0..n_blks {
                let phys = bt_vals[s * max_blocks + bi];
                if (phys as usize) >= num_blocks {
                    return Err(Error::InvalidArgument(format!(
                        "PagedAttention: block_table[{s}][{bi}] = {phys} out of bounds (num_blocks={num_blocks})"
                    )));
                }
            }
            max_tk = max_tk.max(end);
        }

        let bs32 = u32_of(block_size, "block_size")?;
        let max_tk32 = u32_of(max_tk, "max visible keys")?;
        let rows = b.checked_mul(h).and_then(|bh| bh.checked_mul(tq)).ok_or_else(|| {
            if fast {
                Error::Unsupported("fast paged KV decode partials size overflow".into())
            } else {
                invalid("paged attention rows overflow".into())
            }
        })?;
        u32_of(rows, "paged attention rows")?;
        u32_of(num_blocks, "num_blocks")?;
        u32_of(max_blocks, "max_blocks")?;
        let ins = vec![
            q.try_contiguous()?,
            k_pool.try_contiguous()?,
            v_pool.try_contiguous()?,
            block_table.try_contiguous()?,
            seq_lens.try_contiguous()?,
            offsets.try_contiguous()?,
        ];
        let scale_bits = scale.to_bits();
        let prim = match mode {
            PagedAttnMode::Fast { flash_fallback } => {
                Prim::FastKvAttentionPaged { scale_bits, block_size: bs32, max_tk: max_tk32, flash_fallback }
            }
            PagedAttnMode::Flash => Prim::FlashAttentionPaged { scale_bits, block_size: bs32, max_tk: max_tk32 },
            PagedAttnMode::Exact => Prim::KvAttentionPaged { scale_bits, block_size: bs32, max_tk: max_tk32 },
        };
        Array::op(prim, q.dtype(), qs.to_vec(), dev, ins)
    }
}

/// CPU reference stream for paged KV primitives (0-ULP bit-exact twin of `kvcache.metal`).
pub(crate) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    match prim {
        Prim::PagedKvCopyBlock { src_blk, dst_blk } => {
            let pool = &inputs[0];
            let ps = pool.shape();
            let blk_elems = ps[1] * ps[2] * ps[3];
            let mut bits = ins[0].read_bits_range(pool.dtype(), 0, pool.size())?;
            let src_lo = src_blk as usize * blk_elems;
            let dst_lo = dst_blk as usize * blk_elems;
            bits.copy_within(src_lo..src_lo + blk_elems, dst_lo);
            Ok(bits)
        }
        Prim::PagedKvWrite { block_size, start_pos } => {
            let (pool, src, bids) = (&inputs[0], &inputs[1], &inputs[2]);
            let (ps, ss) = (pool.shape(), src.shape());
            let (num_blocks, hkv, bs, d) = (ps[0], ps[1], block_size as usize, ps[3]);
            let t = ss[2];
            let mut pool_bits = ins[0].read_bits_range(pool.dtype(), 0, pool.size())?;
            let src_bits = bits_of(&ins[1], src)?;
            let bid_bits = bits_of(&ins[2], bids)?;
            let first_blk = start_pos as usize / bs;
            let n_bids = bids.size();
            for hk in 0..hkv {
                for ti in 0..t {
                    let pos = start_pos as usize + ti;
                    let rel_blk = pos / bs - first_blk;
                    if rel_blk >= n_bids {
                        return Err(Error::Internal("paged_kv_write: rel_blk out of bounds".into()));
                    }
                    let phys = bid_bits[bids.offset() + rel_blk] as usize;
                    if phys >= num_blocks {
                        return Err(Error::Internal(format!("paged_kv_write: phys {phys} >= num_blocks {num_blocks}")));
                    }
                    let in_blk = pos % bs;
                    let dst_base = ((phys * hkv + hk) * bs + in_blk) * d;
                    let src_base = src.offset() + (hk * t + ti) * d;
                    for dd in 0..d {
                        pool_bits[dst_base + dd] = src_bits[src_base + dd];
                    }
                }
            }
            Ok(pool_bits)
        }
        Prim::KvAttentionPaged { scale_bits, block_size, .. } => {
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
                let p = off_vec[bb] as usize + i;
                let o = reference::kvcache::paged_attention(
                    odt,
                    scale_t,
                    hkv,
                    bs,
                    d,
                    hk,
                    &qv[row * d..(row + 1) * d],
                    &kv,
                    &vv,
                    bt_row,
                    seq_len,
                    p,
                );
                o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::FlashAttentionPaged { scale_bits, block_size, .. } => {
            super::paged_flash::run_cpu(scale_bits, block_size, node, inputs, ins)
        }
        p => Err(Error::Internal(format!("{p:?} is not a paged KV prim"))),
    }
}

/// GPU encoder for paged KV primitives (returns dispatch count).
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
    let dt = node.dtype();
    match prim {
        Prim::PagedKvCopyBlock { src_blk, dst_blk } => {
            if !std::ptr::eq(out, &*ins[0]) {
                return Err(Error::Internal("PagedKvCopyBlock requires in-place pool donation".into()));
            }
            let ps = inputs[0].shape();
            let num_blocks = u32_of(ps[0], "num_blocks")?;
            let blk_elems = u32_of(ps[1] * ps[2] * ps[3], "blk_elems")?;
            let bits = dt.size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_paged_copy_block_b{bits}"))?);
            enc.set_buffer(0, out.buffer(), 0);
            enc.set_value(1, src_blk);
            enc.set_value(2, dst_blk);
            enc.set_value(3, blk_elems);
            enc.set_value(4, num_blocks);
            enc.dispatch_threads(MTLSize::x(blk_elems as usize), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::PagedKvWrite { block_size, start_pos } => {
            if !std::ptr::eq(out, &*ins[0]) {
                return Err(Error::Internal("PagedKvWrite requires in-place pool donation".into()));
            }
            let (pool, src, bids) = (&inputs[0], &inputs[1], &inputs[2]);
            let (ps, ss) = (pool.shape(), src.shape());
            let total = ss[1] * ss[2] * ss[3];
            let bits = dt.size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_paged_write_b{bits}"))?);
            enc.set_buffer(0, ins[1].buffer(), src.offset() * dt.size());
            enc.set_buffer(1, ins[2].buffer(), bids.offset() * 4);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u32_of(ps[1], "hkv")?);
            enc.set_value(4, u32_of(ss[2], "t")?);
            enc.set_value(5, u32_of(ps[3], "d")?);
            enc.set_value(6, block_size);
            enc.set_value(7, start_pos);
            enc.set_value(8, u32_of(ps[0], "num_blocks")?);
            enc.set_value(9, u32_of(bids.size(), "n_write_blks")?);
            enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::KvAttentionPaged { scale_bits, block_size, max_tk } => {
            let (q, k_pool, v_pool, bt, sl, offs) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5]);
            let (qs, ks) = (q.shape(), k_pool.shape());
            let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
            let (num_blocks, hkv, max_blocks) = (ks[0], ks[1], bt.shape()[1]);
            let heads = b * h;
            let tk = max_tk as usize;
            if tq <= 4 {
                crate::alloc::clear_prefill_scratch();
            }
            let row_bytes = tk
                .checked_mul(dt.size())
                .ok_or_else(|| Error::Unsupported("paged kv attention scratch size".into()))?;
            let cap = crate::eval::attention_decode_cap(ctx.max_buffer_length);
            let forced = QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let c = if forced > 0 { forced.clamp(1, tq) } else { tq };
            let n = crate::eval::attention_decode_pass_rows(heads * c, row_bytes, cap).ok_or_else(|| {
                Error::Unsupported(format!(
                    "paged KV attention over {tk} visible keys needs {row_bytes} score bytes per head row, past the {cap}-byte decode scratch cap"
                ))
            })?;
            let sc = Arc::new(Storage::alloc(row_bytes * n)?);
            let es = k_pool.dtype().size();
            let kd = if k_pool.dtype() != dt { format!("_kv{}", k_pool.dtype().name()) } else { String::new() };
            let (scores, softmax, pv) = (
                ctx.pipeline(&format!("kv_paged_scores{kd}_{}", dt.name()))?,
                ctx.pipeline(&format!("kv_paged_softmax_{}", dt.name()))?,
                ctx.pipeline(&format!("kv_paged_pv{kd}_{}", dt.name()))?,
            );
            let mut p = KvPagedParams {
                b: u32_of(b, "batch")?,
                h: u32_of(h, "heads")?,
                hkv: u32_of(hkv, "kv heads")?,
                tq: u32_of(tq, "query rows")?,
                d: u32_of(d, "head dim")?,
                num_blocks: u32_of(num_blocks, "num_blocks")?,
                block_size,
                max_blocks: u32_of(max_blocks, "max_blocks")?,
                tk: max_tk,
                i0: 0,
                c: 0,
                scale: dt.load(dt.store(f32::from_bits(scale_bits))),
                r0: 0,
            };
            let mut dispatches = 0;
            for (i0, r0) in (0..tq).step_by(c).flat_map(|i0| (0..heads * c.min(tq - i0)).step_by(n).map(move |r0| (i0, r0))) {
                let cc = c.min(tq - i0);
                (p.i0, p.c, p.r0) = (i0 as u32, cc as u32, r0 as u32);
                let rows = n.min(heads * cc - r0);
                let pbytes = p.to_bytes();
                enc.set_pipeline(&scores);
                enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
                enc.set_buffer(1, ins[1].buffer(), k_pool.offset() * es);
                enc.set_buffer(2, ins[3].buffer(), bt.offset() * 4);
                enc.set_buffer(3, ins[4].buffer(), sl.offset() * 4);
                enc.set_buffer(4, ins[5].buffer(), offs.offset() * 4);
                enc.set_buffer(5, sc.buffer(), 0);
                enc.set_bytes(6, &pbytes);
                enc.dispatch_threads(MTLSize::new(tk, rows, 1), MTLSize::x(THREADGROUP));

                enc.set_pipeline(&softmax);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_buffer(1, ins[4].buffer(), sl.offset() * 4);
                enc.set_buffer(2, ins[5].buffer(), offs.offset() * 4);
                enc.set_bytes(3, &pbytes);
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));

                enc.set_pipeline(&pv);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), v_pool.offset() * es);
                enc.set_buffer(2, ins[3].buffer(), bt.offset() * 4);
                enc.set_buffer(3, ins[4].buffer(), sl.offset() * 4);
                enc.set_buffer(4, ins[5].buffer(), offs.offset() * 4);
                enc.set_buffer(5, out.buffer(), 0);
                enc.set_bytes(6, &pbytes);
                let width = d.min(pv.max_total_threads_per_threadgroup());
                enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(width, 1, 1));
                dispatches += 3;
            }
            scratch.push(sc);
            Ok(dispatches)
        }
        Prim::FlashAttentionPaged { scale_bits, block_size, max_tk } => {
            super::paged_flash::encode_gpu((ctx, enc), (scale_bits, block_size, max_tk), node, inputs, ins, out, scratch)
        }
        p => Err(Error::Internal(format!("{p:?} is not a paged KV prim"))),
    }
}
