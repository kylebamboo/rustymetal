//! TQ4 KV-cache `Array` graph constructors and bit-exact CPU reference execution
//! (`reference::tq4`, `0-ULP` twin of `msl/kv_tq4.metal`).

use super::{check_mask, u32_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::kvcache::KvQuant;
use crate::layout::{Win, kv_head_stride, span, strided_offset};
use crate::{AttnMask, Dtype, Error, Result};
use reference::kvcache::{Layout, Quant, Spec, dequantize_row};
use reference::tq4::{
    BLOCK, QS_WORDS_PER_BLOCK, attention_row_tq_k8v4, attention_row_tq4, check_head_dim, check_heads, decode_row,
    encode_row, rotate_row, seed_key,
};
use std::sync::Arc;

fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

fn read_ready_u32(a: &Array, what: &str) -> Result<Vec<u32>> {
    let st = a
        .storage()
        .ok_or_else(|| Error::InvalidArgument(format!("kv_tq4_attention_paged: {what} must be evaluated")))?;
    if a.size() == 0 {
        return Ok(Vec::new());
    }
    if a.is_row_major() {
        return st.read_bits_range(Dtype::U32, a.offset(), a.offset() + a.size());
    }
    let data = bits_of(&st, a)?;
    Ok((0..a.size()).map(|i| data[strided_offset(i, a.shape(), a.strides(), a.offset())]).collect())
}

fn check_seed_dims(layer: u32, h: usize, hkv: usize, d: usize) -> Result<()> {
    check_head_dim(d).map_err(Error::Unsupported)?;
    check_heads(u64::from(layer), 0, h, hkv).map_err(invalid)?;
    let max_head = hkv.saturating_sub(1) as u64;
    let max_blk = (d / BLOCK).saturating_sub(1) as u64;
    seed_key(u64::from(layer), max_head, max_blk, 1).map_err(invalid)?;
    Ok(())
}

fn check_soa_planes(qs: &Array, meta: &Array, d: usize) -> Result<()> {
    let n_blk = d / BLOCK;
    let qw = n_blk * QS_WORDS_PER_BLOCK;
    let ok = qs.ndim() == 4
        && meta.ndim() == 4
        && qs.dtype() == Dtype::U32
        && meta.dtype() == Dtype::F16
        && qs.device() == meta.device()
        && qs.shape()[..3] == meta.shape()[..3]
        && qs.shape()[3] == qw
        && meta.shape()[3] == n_blk;
    if !ok {
        return Err(invalid(format!(
            "kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim={d}",
            qs.shape(),
            meta.shape()
        )));
    }
    Ok(())
}

/// Ensure contiguous `[B, Hkv, rows, *]` stores have matching head strides (`k` and `v`).
fn normalize_contig_tq4_planes(
    k_qs: &Array,
    k_meta: Option<&Array>,
    v_qs: &Array,
    v_meta: &Array,
    k_q8: bool,
) -> Result<(Array, Option<Array>, Array, Array)> {
    let v_qs_hs = kv_head_stride(v_qs.shape(), v_qs.strides());
    let v_m_hs = kv_head_stride(v_meta.shape(), v_meta.strides());
    if k_q8 {
        let k_hs = kv_head_stride(k_qs.shape(), k_qs.strides());
        let kq = if k_hs.is_some() { k_qs.clone() } else { k_qs.try_contiguous()? };
        let vq = if v_qs_hs.is_some() { v_qs.clone() } else { v_qs.try_contiguous()? };
        let vm = if v_m_hs.is_some() { v_meta.clone() } else { v_meta.try_contiguous()? };
        Ok((kq, None, vq, vm))
    } else {
        let km = k_meta.ok_or_else(|| invalid("kv_tq4: missing k_meta for Tq4 mode".into()))?;
        let k_qs_hs = kv_head_stride(k_qs.shape(), k_qs.strides());
        let k_m_hs = kv_head_stride(km.shape(), km.strides());
        let same_qs = k_qs_hs.is_some() && k_qs_hs == v_qs_hs;
        let same_m = k_m_hs.is_some() && k_m_hs == v_m_hs;
        let (kq, vq) = if same_qs {
            (k_qs.clone(), v_qs.clone())
        } else {
            (k_qs.try_contiguous()?, v_qs.try_contiguous()?)
        };
        let (km, vm) = if same_m {
            (km.clone(), v_meta.clone())
        } else {
            (km.try_contiguous()?, v_meta.try_contiguous()?)
        };
        Ok((kq, Some(km), vq, vm))
    }
}

impl Array {
    /// Block-H64 Stage-1 TurboQuant SoA encode of `x` (`[B, Hkv, T, D]`) -> `(qs, meta)`:
    /// `qs` (`U32 [B, Hkv, T, D/8]`), `meta` (`F16 [B, Hkv, T, D/64]`). `0-ULP` GPU == CPU.
    pub fn try_kv_tq4_encode(x: &Array, kv_source_layer: u32, is_v: bool) -> Result<(Array, Array)> {
        x.require_float("kv_tq4_encode")?;
        let &[b, hkv, t, d] = x.shape() else {
            return Err(invalid(format!("kv_tq4_encode: expected 4-D [B, Hkv, T, D], got {:?}", x.shape())));
        };
        check_seed_dims(kv_source_layer, hkv, hkv, d)?;
        if b == 0 || t == 0 {
            return Err(invalid(format!("kv_tq4_encode: non-empty B and T required, got {:?}", x.shape())));
        }
        let n_blk = d / BLOCK;
        let qw = n_blk * QS_WORDS_PER_BLOCK;
        let qs_words = b
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(qw))
            .ok_or_else(|| Error::Unsupported("kv_tq4_encode: qs size overflow".into()))?;
        let meta_elems = b
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(n_blk))
            .ok_or_else(|| Error::Unsupported("kv_tq4_encode: meta size overflow".into()))?;
        let qs_f16 = qs_words
            .checked_mul(2)
            .ok_or_else(|| Error::Unsupported("kv_tq4_encode: packed buffer overflow".into()))?;
        let total_f16 = qs_f16
            .checked_add(meta_elems)
            .ok_or_else(|| Error::Unsupported("kv_tq4_encode: packed buffer overflow".into()))?;
        let packed = Array::op(
            Prim::KvTq4Encode { kv_source_layer, is_v },
            Dtype::F16,
            vec![total_f16],
            x.device(),
            vec![x.try_contiguous()?],
        )?;
        let qs = packed.fast_bytes_view(Dtype::U32, vec![b, hkv, t, qw], 0)?;
        let meta = packed.fast_bytes_view(Dtype::F16, vec![b, hkv, t, n_blk], qs_f16)?;
        Ok((qs, meta))
    }

    /// Decode SoA `(qs, meta)` into rotated-space `[B, Hkv, N, D]` in `dt`. `0-ULP` GPU == CPU.
    pub fn try_kv_tq4_decode(qs: &Array, meta: &Array, dt: Dtype) -> Result<Array> {
        if !dt.is_float() {
            return Err(invalid(format!("kv_tq4_decode: target dtype {dt:?} must be float")));
        }
        if qs.ndim() != 4 || meta.ndim() != 4 {
            return Err(invalid(format!(
                "kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim=0",
                qs.shape(),
                meta.shape()
            )));
        }
        let d = meta.shape()[3].saturating_mul(BLOCK);
        check_head_dim(d).map_err(Error::Unsupported)?;
        check_soa_planes(qs, meta, d)?;
        let s = qs.shape();
        let q_in = if kv_head_stride(qs.shape(), qs.strides()).is_some() { qs.clone() } else { qs.try_contiguous()? };
        let m_in = if kv_head_stride(meta.shape(), meta.strides()).is_some() { meta.clone() } else { meta.try_contiguous()? };
        Array::op(Prim::KvTq4Decode, dt, vec![s[0], s[1], s[2], d], qs.device(), vec![q_in, m_in])
    }

    /// Forward (`inverse == false`) or inverse (`inverse == true`) Block-H64 rotation on `[B, H, Tq, D]`.
    pub fn try_kv_tq4_rotate(x: &Array, kv_source_layer: u32, hkv: u32, is_v: bool, inverse: bool) -> Result<Array> {
        x.require_float("kv_tq4_rotate")?;
        let &[b, h, tq, d] = x.shape() else {
            return Err(invalid(format!("kv_tq4_rotate: expected 4-D [B, H, Tq, D], got {:?}", x.shape())));
        };
        check_seed_dims(kv_source_layer, h, hkv as usize, d)?;
        if b == 0 || tq == 0 {
            return Err(invalid(format!("kv_tq4_rotate: non-empty B and Tq required, got {:?}", x.shape())));
        }
        Array::op(
            Prim::KvTq4Rotate { kv_source_layer, hkv, is_v, inverse },
            x.dtype(),
            vec![b, h, tq, d],
            x.device(),
            vec![x.try_contiguous()?],
        )
    }

    /// Tier T2 Exact contiguous TQ4 (`!k_q8`) or TqK8V4 (`k_q8`) attention (`0-ULP` GPU == CPU).
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_tq4_attention(
        q: &Array,
        k_qs: &Array,
        k_meta: Option<&Array>,
        v_qs: &Array,
        v_meta: &Array,
        scale: f32,
        offset: u32,
        kv_source_layer: u32,
        k_q8: bool,
    ) -> Result<Array> {
        q.require_float("kv_tq4_attention")?;
        if !scale.is_finite() {
            return Err(invalid("kv_tq4_attention: non-finite scale".into()));
        }
        let &[b, h, tq, d] = q.shape() else {
            return Err(invalid(format!("kv_tq4_attention: q {:?} must be 4-D", q.shape())));
        };
        if b == 0 || tq == 0 {
            return Err(invalid(format!("kv_tq4_attention: non-empty B and Tq required, got {:?}", q.shape())));
        }
        check_head_dim(d).map_err(Error::Unsupported)?;
        check_soa_planes(v_qs, v_meta, d)?;
        let hkv = v_qs.shape()[1];
        check_seed_dims(kv_source_layer, h, hkv, d)?;
        let tk = v_qs.shape()[2];
        if k_q8 {
            let rw = KvQuant::Q8.row_words(d, q.dtype());
            if k_qs.ndim() != 4 || k_qs.dtype() != Dtype::U32 || k_qs.shape() != [b, hkv, tk, rw] || k_qs.device() != q.device() {
                return Err(invalid(format!("kv_tq4: invalid Q8 K store {:?} {:?} for head_dim={d}", k_qs.shape(), k_qs.dtype())));
            }
        } else {
            let km = k_meta.ok_or_else(|| invalid("kv_tq4: missing k_meta for Tq4 mode".into()))?;
            check_soa_planes(k_qs, km, d)?;
            if k_qs.shape() != v_qs.shape() || k_qs.device() != q.device() {
                return Err(invalid(format!("kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim={d}", k_qs.shape(), km.shape())));
            }
        }
        if v_qs.device() != q.device() || v_qs.shape()[0] != b {
            return Err(invalid("kv_tq4_attention: device or batch mismatch".into()));
        }
        let last = (offset as usize)
            .checked_add(tq)
            .filter(|&e| e >= 1 && u32::try_from(e).is_ok())
            .ok_or_else(|| invalid(format!("kv_tq4_attention: offset {offset} + Tq {tq} out of range")))?;
        if tk < last {
            return Err(invalid(format!("kv_tq4_attention: stores hold {tk} rows, need {last}")));
        }
        u32_of(b * h * tq, "attention rows")?;
        let (kq, km, vq, vm) = normalize_contig_tq4_planes(k_qs, k_meta, v_qs, v_meta, k_q8)?;
        let mut ins = vec![q.try_contiguous()?, kq];
        if let Some(m) = km {
            ins.push(m);
        }
        ins.push(vq);
        ins.push(vm);
        let k_q8_group = if k_q8 { KvQuant::Q8.affine_params().map_or(64, |(_, g)| g) } else { 0 };
        Array::op(
            Prim::KvTq4Attention { scale_bits: scale.to_bits(), offset, kv_source_layer, k_q8, k_q8_group },
            q.dtype(),
            vec![b, h, tq, d],
            q.device(),
            ins,
        )
    }

    /// Tier T1 Fast Split-K FlashDecode contiguous TQ4 (`!k_q8`) or TqK8V4 (`k_q8`), GPU-only.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_tq4_flash_decode(
        q: &Array,
        k_qs: &Array,
        k_meta: Option<&Array>,
        v_qs: &Array,
        v_meta: &Array,
        scale: f32,
        mask: AttnMask,
        kv_source_layer: u32,
        k_q8: bool,
    ) -> Result<Array> {
        let (causal, offset) = check_mask(mask)?;
        q.require_float("fast_tq4_flash_decode")?;
        if !scale.is_finite() {
            return Err(invalid("fast_tq4_flash_decode: non-finite scale".into()));
        }
        let &[b, h, tq, d] = q.shape() else {
            return Err(invalid(format!("fast_tq4_flash_decode: q {:?} must be 4-D", q.shape())));
        };
        if b == 0 || tq == 0 {
            return Err(invalid(format!("fast_tq4_flash_decode: non-empty B and Tq required, got {:?}", q.shape())));
        }
        if causal && u64::from(offset).saturating_add(tq as u64) > u64::from(u32::MAX) {
            return Err(invalid(format!("fast_tq4_flash_decode: offset {offset} + Tq {tq} overflows u32")));
        }
        check_head_dim(d).map_err(Error::Unsupported)?;
        check_soa_planes(v_qs, v_meta, d)?;
        let hkv = v_qs.shape()[1];
        check_seed_dims(kv_source_layer, h, hkv, d)?;
        let tk = v_qs.shape()[2];
        if k_q8 {
            let rw = KvQuant::Q8.row_words(d, q.dtype());
            if k_qs.ndim() != 4 || k_qs.dtype() != Dtype::U32 || k_qs.shape() != [b, hkv, tk, rw] || k_qs.device() != q.device() {
                return Err(invalid(format!("kv_tq4: invalid Q8 K store {:?} {:?} for head_dim={d}", k_qs.shape(), k_qs.dtype())));
            }
        } else {
            let km = k_meta.ok_or_else(|| invalid("kv_tq4: missing k_meta for Tq4 mode".into()))?;
            check_soa_planes(k_qs, km, d)?;
            if k_qs.shape() != v_qs.shape() || k_qs.device() != q.device() {
                return Err(invalid(format!("kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim={d}", k_qs.shape(), km.shape())));
            }
        }
        if v_qs.device() != q.device() || v_qs.shape()[0] != b || tk == 0 {
            return Err(invalid("fast_tq4_flash_decode: device, batch, or empty tk mismatch".into()));
        }
        u32_of(b * h * tq, "attention rows")?;
        let (kq, km, vq, vm) = normalize_contig_tq4_planes(k_qs, k_meta, v_qs, v_meta, k_q8)?;
        let mut ins = vec![q.try_contiguous()?, kq];
        if let Some(m) = km {
            ins.push(m);
        }
        ins.push(vq);
        ins.push(vm);
        let k_q8_group = if k_q8 { KvQuant::Q8.affine_params().map_or(64, |(_, g)| g) } else { 0 };
        Array::op(
            Prim::FastTq4FlashDecode { scale_bits: scale.to_bits(), offset, causal, kv_source_layer, k_q8, k_q8_group },
            q.dtype(),
            vec![b, h, tq, d],
            q.device(),
            ins,
        )
    }

    /// Tier T2 Exact paged TQ4 / TqK8V4 attention (`0-ULP` GPU == CPU == contiguous).
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_tq4_attention_paged(
        q: &Array,
        k_qs: &Array,
        k_meta: Option<&Array>,
        v_qs: &Array,
        v_meta: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
        kv_source_layer: u32,
        k_q8: bool,
    ) -> Result<Array> {
        build_paged_tq4_op(q, k_qs, k_meta, v_qs, v_meta, block_table, seq_lens, offsets, scale, block_size, kv_source_layer, k_q8, false)
    }

    /// Tier T1 Fast Split-K FlashDecode paged TQ4 / TqK8V4 attention (GPU-only).
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_tq4_flash_decode_paged(
        q: &Array,
        k_qs: &Array,
        k_meta: Option<&Array>,
        v_qs: &Array,
        v_meta: &Array,
        block_table: &Array,
        seq_lens: &Array,
        offsets: &Array,
        scale: f32,
        block_size: usize,
        kv_source_layer: u32,
        k_q8: bool,
    ) -> Result<Array> {
        build_paged_tq4_op(q, k_qs, k_meta, v_qs, v_meta, block_table, seq_lens, offsets, scale, block_size, kv_source_layer, k_q8, true)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_paged_tq4_op(
    q: &Array,
    k_qs: &Array,
    k_meta: Option<&Array>,
    v_qs: &Array,
    v_meta: &Array,
    block_table: &Array,
    seq_lens: &Array,
    offsets: &Array,
    scale: f32,
    block_size: usize,
    kv_source_layer: u32,
    k_q8: bool,
    fast_t1: bool,
) -> Result<Array> {
    q.require_float("kv_tq4_attention_paged")?;
    if !scale.is_finite() || block_size == 0 {
        return Err(invalid("kv_tq4_attention_paged: invalid scale or block_size".into()));
    }
    let &[b, h, tq, d] = q.shape() else {
        return Err(invalid(format!("kv_tq4_attention_paged: q {:?} must be 4-D", q.shape())));
    };
    check_head_dim(d).map_err(Error::Unsupported)?;
    check_soa_planes(v_qs, v_meta, d)?;
    let (num_blocks, hkv) = (v_qs.shape()[0], v_qs.shape()[1]);
    check_seed_dims(kv_source_layer, h, hkv, d)?;
    if v_qs.shape()[2] != block_size || num_blocks == 0 || b == 0 || tq == 0 {
        return Err(invalid("kv_tq4_attention_paged: pool block_size or batch mismatch".into()));
    }
    if k_q8 {
        let rw = KvQuant::Q8.row_words(d, q.dtype());
        if k_qs.ndim() != 4 || k_qs.dtype() != Dtype::U32 || k_qs.shape() != [num_blocks, hkv, block_size, rw] {
            return Err(invalid(format!("kv_tq4: invalid Q8 K pool {:?} {:?} for head_dim={d}", k_qs.shape(), k_qs.dtype())));
        }
    } else {
        let km = k_meta.ok_or_else(|| invalid("kv_tq4: missing k_meta for Tq4 paged attention".into()))?;
        check_soa_planes(k_qs, km, d)?;
        if k_qs.shape() != v_qs.shape() {
            return Err(invalid(format!("kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim={d}", k_qs.shape(), km.shape())));
        }
    }
    let dev = q.device();
    let idx_ok = block_table.ndim() == 2
        && seq_lens.ndim() == 1
        && offsets.ndim() == 1
        && block_table.shape()[0] == b
        && seq_lens.shape()[0] == b
        && offsets.shape()[0] == b
        && block_table.dtype() == Dtype::U32
        && seq_lens.dtype() == Dtype::U32
        && offsets.dtype() == Dtype::U32
        && k_qs.device() == dev
        && v_qs.device() == dev
        && block_table.device() == dev
        && seq_lens.device() == dev
        && offsets.device() == dev;
    if !idx_ok {
        return Err(invalid("kv_tq4_attention_paged: invalid block_table/seq_lens/offsets or device mismatch".into()));
    }
    let max_blocks = block_table.shape()[1];
    let bt_vals = read_ready_u32(block_table, "block_table")?;
    let sl_vals = read_ready_u32(seq_lens, "seq_lens")?;
    let off_vals = read_ready_u32(offsets, "offsets")?;
    let max_cap = max_blocks.checked_mul(block_size).ok_or_else(|| invalid("paged_kv: block_table capacity overflow".into()))?;
    let mut max_tk = 0usize;
    for s in 0..b {
        let len = sl_vals[s] as usize;
        let off = off_vals[s] as usize;
        if fast_t1 {
            crate::eval::fast_attn::check_t1_logical_endpoint(len as u64)?;
            crate::eval::fast_attn::check_t1_logical_endpoint(off as u64 + tq as u64)?;
        }
        if len > max_cap {
            return Err(invalid(format!("paged_kv: seq.len {len} exceeds blocks*block_size {max_cap}")));
        }
        let end = off
            .checked_add(tq)
            .filter(|&e| e >= 1 && u32::try_from(e).is_ok())
            .ok_or_else(|| invalid(format!("paged_kv: offset {off} + tq {tq} must be in 1..2^32")))?;
        if end > len {
            return Err(invalid(format!("paged_kv: offset {off} + tq {tq} exceeds seq.len {len}")));
        }
        let n_blks = len.div_ceil(block_size);
        for bi in 0..n_blks {
            let phys = bt_vals[s * max_blocks + bi];
            if (phys as usize) >= num_blocks {
                return Err(invalid(format!("PagedAttention: block_table[{s}][{bi}] = {phys} out of bounds (num_blocks={num_blocks})")));
            }
        }
        max_tk = max_tk.max(end);
    }
    let bs32 = u32_of(block_size, "block_size")?;
    let max_tk32 = u32_of(max_tk, "max visible keys")?;
    let rows = b
        .checked_mul(h)
        .and_then(|bh| bh.checked_mul(tq))
        .ok_or_else(|| invalid("paged attention rows overflow".into()))?;
    u32_of(rows, "paged attention rows")?;
    u32_of(num_blocks, "num_blocks")?;
    u32_of(max_blocks, "max_blocks")?;
    let mut ins = vec![q.try_contiguous()?, k_qs.try_contiguous()?];
    if let Some(km) = k_meta.filter(|_| !k_q8) {
        ins.push(km.try_contiguous()?);
    }
    ins.push(v_qs.try_contiguous()?);
    ins.push(v_meta.try_contiguous()?);
    ins.push(block_table.try_contiguous()?);
    ins.push(seq_lens.try_contiguous()?);
    ins.push(offsets.try_contiguous()?);
    let k_q8_group = if k_q8 { KvQuant::Q8.affine_params().map_or(64, |(_, g)| g) } else { 0 };
    let prim = if fast_t1 {
        Prim::FastTq4FlashDecodePaged { scale_bits: scale.to_bits(), block_size: bs32, max_tk: max_tk32, kv_source_layer, k_q8, k_q8_group }
    } else {
        Prim::KvTq4AttentionPaged { scale_bits: scale.to_bits(), block_size: bs32, max_tk: max_tk32, kv_source_layer, k_q8, k_q8_group }
    };
    Array::op(prim, q.dtype(), vec![b, h, tq, d], dev, ins)
}

/// CPU reference stream for TQ4 KV primitives (`0-ULP` twin of `msl/kv_tq4.metal`).
pub(crate) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    match prim {
        Prim::KvTq4Encode { kv_source_layer, is_v } => {
            let x = &inputs[0];
            let &[b, hkv, t, d] = x.shape() else {
                return Err(Error::Internal("KvTq4Encode requires 4-D input".into()));
            };
            let xb = bits_of(&ins[0], x)?;
            let n_blk = d / BLOCK;
            let qw = n_blk * QS_WORDS_PER_BLOCK;
            let total_rows = b * hkv * t;
            let rows = crate::moe::par_map(total_rows, |r| {
                let hk = (r / t) % hkv;
                let base = x.offset() + r * d;
                let row: Vec<f32> = (0..d).map(|c| x.dtype().load(xb[base + c])).collect();
                encode_row(&row, u64::from(kv_source_layer), hk as u64, is_v)
            })?;
            let mut out = Vec::with_capacity(total_rows * (qw * 2 + n_blk));
            let mut metas = Vec::with_capacity(total_rows * n_blk);
            for item in rows {
                let (qs, meta) = item.map_err(invalid)?;
                for w in qs {
                    out.push(w & 0xffff);
                    out.push((w >> 16) & 0xffff);
                }
                metas.extend(meta.into_iter().map(u32::from));
            }
            out.extend(metas);
            Ok(out)
        }
        Prim::KvTq4Decode => {
            let (qs, meta) = (&inputs[0], &inputs[1]);
            let (qsb, mb) = (bits_of(&ins[0], qs)?, bits_of(&ins[1], meta)?);
            let s = qs.shape();
            let (b, hkv, n, qw) = (s[0], s[1], s[2], s[3]);
            let n_blk = meta.shape()[3];
            let d = node.shape()[3];
            let q_hs = kv_head_stride(s, qs.strides()).ok_or_else(|| Error::Internal("qs not head-strided".into()))?;
            let m_hs = kv_head_stride(meta.shape(), meta.strides()).ok_or_else(|| Error::Internal("meta not head-strided".into()))?;
            let rows = crate::moe::par_map(b * hkv * n, |r| {
                let (hd, j) = (r / n, r % n);
                let qb = qs.offset() + hd * q_hs + j * qw;
                let mb0 = meta.offset() + hd * m_hs + j * n_blk;
                let qrow: Vec<u32> = (0..qw).map(|c| qsb[qb + c]).collect();
                let mrow: Vec<u16> = (0..n_blk).map(|c| mb[mb0 + c] as u16).collect();
                decode_row(&qrow, &mrow, d)
            })?;
            let mut out = Vec::with_capacity(b * hkv * n * d);
            for row in rows {
                let vals = row.map_err(invalid)?;
                out.extend(vals.into_iter().map(|v| odt.store(v)));
            }
            Ok(out)
        }
        Prim::KvTq4Rotate { kv_source_layer, hkv, is_v, inverse } => {
            let x = &inputs[0];
            let &[b, h, tq, d] = x.shape() else {
                return Err(Error::Internal("KvTq4Rotate requires 4-D input".into()));
            };
            let xb = bits_of(&ins[0], x)?;
            let g = h / hkv as usize;
            let rows = crate::moe::par_map(b * h * tq, |r| {
                let hh = (r / tq) % h;
                let hk = hh / g;
                let base = x.offset() + r * d;
                let row: Vec<f32> = (0..d).map(|c| odt.load(xb[base + c])).collect();
                rotate_row(&row, u64::from(kv_source_layer), hk as u64, is_v, inverse)
            })?;
            let mut out = Vec::with_capacity(b * h * tq * d);
            for row in rows {
                let vals = row.map_err(invalid)?;
                out.extend(vals.into_iter().map(|v| odt.store(v)));
            }
            Ok(out)
        }
        Prim::KvTq4Attention { scale_bits, offset, kv_source_layer, k_q8, k_q8_group } => {
            run_cpu_tq4_contig(odt, scale_bits, offset, kv_source_layer, k_q8, k_q8_group, inputs, ins)
        }
        Prim::KvTq4AttentionPaged { scale_bits, block_size, kv_source_layer, k_q8, k_q8_group, .. } => {
            run_cpu_tq4_paged(odt, scale_bits, block_size as usize, kv_source_layer, k_q8, k_q8_group, inputs, ins)
        }
        Prim::FastTq4FlashDecode { .. } | Prim::FastTq4FlashDecodePaged { .. } => {
            Err(Error::Unsupported("FastTq4FlashDecode is GPU-only (ExecMode::Fast)".into()))
        }
        p => Err(Error::Internal(format!("{p:?} is not a TQ4 KV prim"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_tq4_contig(
    odt: Dtype,
    scale_bits: u32,
    offset: u32,
    kv_source_layer: u32,
    k_q8: bool,
    k_q8_group: u32,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let q = &inputs[0];
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("KvTq4Attention requires 4-D q".into()));
    };
    let (v_qs, v_meta, v_qs_st, v_m_st) = if k_q8 {
        (&inputs[2], &inputs[3], &ins[2], &ins[3])
    } else {
        (&inputs[3], &inputs[4], &ins[3], &ins[4])
    };
    let (hkv, tk, qw, n_blk) = (v_qs.shape()[1], v_qs.shape()[2], v_qs.shape()[3], v_meta.shape()[3]);
    let qb = bits_of(&ins[0], q)?;
    let qv: Vec<f32> = (0..q.size()).map(|i| odt.load(qb[q.offset() + i])).collect();

    let decode_plane = |qs: &Array, qst: &Storage, meta: &Array, mst: &Storage| -> Result<Vec<Vec<Vec<f32>>>> {
        let (qsb, mb) = (bits_of(qst, qs)?, bits_of(mst, meta)?);
        let q_hs = kv_head_stride(qs.shape(), qs.strides()).ok_or_else(|| Error::Internal("qs stride".into()))?;
        let m_hs = kv_head_stride(meta.shape(), meta.strides()).ok_or_else(|| Error::Internal("meta stride".into()))?;
        let res = crate::moe::par_map(b * hkv, |hd| {
            let mut rows = Vec::with_capacity(tk);
            for j in 0..tk {
                let qb0 = qs.offset() + hd * q_hs + j * qw;
                let mb0 = meta.offset() + hd * m_hs + j * n_blk;
                let qr: Vec<u32> = (0..qw).map(|c| qsb[qb0 + c]).collect();
                let mr: Vec<u16> = (0..n_blk).map(|c| mb[mb0 + c] as u16).collect();
                rows.push(decode_row(&qr, &mr, d)?);
            }
            Ok::<_, String>(rows)
        })?;
        res.into_iter().collect::<std::result::Result<Vec<_>, _>>().map_err(invalid)
    };

    let kh = if k_q8 {
        let k = &inputs[1];
        let kb = bits_of(&ins[1], k)?;
        let k_hs = kv_head_stride(k.shape(), k.strides()).ok_or_else(|| Error::Internal("k_q8 stride".into()))?;
        let rw = k.shape()[3];
        let q8 = Quant::affine(8, k_q8_group);
        crate::moe::par_map(b * hkv, |hd| {
            (0..tk)
                .map(|j| {
                    let base = k.offset() + hd * k_hs + j * rw;
                    let row: Vec<u32> = (0..rw).map(|c| kb[base + c]).collect();
                    dequantize_row(&row, q8, d, odt)
                })
                .collect::<Vec<_>>()
        })?
    } else {
        decode_plane(&inputs[1], &ins[1], &inputs[2], &ins[2])?
    };
    let vh = decode_plane(v_qs, v_qs_st, v_meta, v_m_st)?;
    let spec = Spec { d, scale_t: odt.load(odt.store(f32::from_bits(scale_bits))), layout: Layout::FULL, dt: odt };
    let rows = crate::moe::par_map(b * h * tq, |row| {
        let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
        let hk = hh / (h / hkv);
        let hd = bb * hkv + hk;
        let qr = &qv[row * d..(row + 1) * d];
        let o = if k_q8 {
            attention_row_tq_k8v4(&spec, u64::from(kv_source_layer), hk as u64, qr, |j| &kh[hd][j], |j| &vh[hd][j], offset as usize + i)?
        } else {
            attention_row_tq4(&spec, u64::from(kv_source_layer), hk as u64, qr, |j| &kh[hd][j], |j| &vh[hd][j], offset as usize + i)?
        };
        Ok::<_, String>(o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>())
    })?;
    let mut out = Vec::with_capacity(b * h * tq * d);
    for r in rows {
        out.extend(r.map_err(invalid)?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_tq4_paged(
    odt: Dtype,
    scale_bits: u32,
    bs: usize,
    kv_source_layer: u32,
    k_q8: bool,
    k_q8_group: u32,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let q = &inputs[0];
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("KvTq4AttentionPaged requires 4-D q".into()));
    };
    let (v_idx, bt_idx) = if k_q8 { (2, 4) } else { (3, 5) };
    let (v_qs, v_meta) = (&inputs[v_idx], &inputs[v_idx + 1]);
    let (bt, sl, offs) = (&inputs[bt_idx], &inputs[bt_idx + 1], &inputs[bt_idx + 2]);
    let (hkv, qw, n_blk) = (v_qs.shape()[1], v_qs.shape()[3], v_meta.shape()[3]);
    let max_blocks = bt.shape()[1];
    let qb = bits_of(&ins[0], q)?;
    let qv: Vec<f32> = (0..q.size()).map(|i| odt.load(qb[q.offset() + i])).collect();
    let bt_w = bits_of(&ins[bt_idx], bt)?;
    let sl_w = bits_of(&ins[bt_idx + 1], sl)?;
    let of_w = bits_of(&ins[bt_idx + 2], offs)?;
    let bt_vec: Vec<u32> = (0..bt.size()).map(|i| bt_w[bt.offset() + i]).collect();
    let sl_vec: Vec<u32> = (0..sl.size()).map(|i| sl_w[sl.offset() + i]).collect();
    let off_vec: Vec<u32> = (0..offs.size()).map(|i| of_w[offs.offset() + i]).collect();

    let v_qsb = bits_of(&ins[v_idx], v_qs)?;
    let v_mb = bits_of(&ins[v_idx + 1], v_meta)?;
    let k_qsb = bits_of(&ins[1], &inputs[1])?;
    let k_mb = if k_q8 { None } else { Some(bits_of(&ins[2], &inputs[2])?) };
    let k_rw = inputs[1].shape()[3];
    let q8 = Quant::affine(8, k_q8_group);
    let spec = Spec { d, scale_t: odt.load(odt.store(f32::from_bits(scale_bits))), layout: Layout::FULL, dt: odt };

    let rows = crate::moe::par_map(b * h * tq, |row| {
        let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
        let hk = hh / (h / hkv);
        let seq_len = sl_vec[bb] as usize;
        let vis_n = (off_vec[bb] as usize + i + 1).min(seq_len);
        let mut kh = Vec::with_capacity(vis_n);
        let mut vh = Vec::with_capacity(vis_n);
        for j in 0..vis_n {
            let phys = bt_vec[bb * max_blocks + j / bs] as usize;
            let slot = (phys * hkv + hk) * bs + (j % bs);
            if k_q8 {
                let kb0 = inputs[1].offset() + slot * k_rw;
                let r: Vec<u32> = (0..k_rw).map(|c| k_qsb[kb0 + c]).collect();
                kh.push(dequantize_row(&r, q8, d, odt));
            } else {
                let kb0 = inputs[1].offset() + slot * qw;
                let km0 = inputs[2].offset() + slot * n_blk;
                let qr: Vec<u32> = (0..qw).map(|c| k_qsb[kb0 + c]).collect();
                let mr: Vec<u16> = match &k_mb {
                    Some(m) => (0..n_blk).map(|c| m[km0 + c] as u16).collect(),
                    None => vec![0u16; n_blk],
                };
                kh.push(decode_row(&qr, &mr, d)?);
            }
            let vb0 = v_qs.offset() + slot * qw;
            let vm0 = v_meta.offset() + slot * n_blk;
            let qr: Vec<u32> = (0..qw).map(|c| v_qsb[vb0 + c]).collect();
            let mr: Vec<u16> = (0..n_blk).map(|c| v_mb[vm0 + c] as u16).collect();
            vh.push(decode_row(&qr, &mr, d)?);
        }
        let qr = &qv[row * d..(row + 1) * d];
        let o = if k_q8 {
            attention_row_tq_k8v4(&spec, u64::from(kv_source_layer), hk as u64, qr, |j| &kh[j], |j| &vh[j], vis_n - 1)?
        } else {
            attention_row_tq4(&spec, u64::from(kv_source_layer), hk as u64, qr, |j| &kh[j], |j| &vh[j], vis_n - 1)?
        };
        Ok::<_, String>(o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>())
    })?;
    let mut out = Vec::with_capacity(b * h * tq * d);
    for r in rows {
        out.extend(r.map_err(invalid)?);
    }
    Ok(out)
}
