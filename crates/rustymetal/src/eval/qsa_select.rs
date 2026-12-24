//! On-device block / long-row top-k selection (`Prim::QsaSelect`, `qsa_select.metal`):
//! Metal GPU dispatch, 0-ULP CPU reference twin, and architecture-neutral [`Array::try_top_k_long`].

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::span;
use crate::{CompareOp, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{QsaSelectParams, THREADGROUP};
use std::sync::Arc;

/// Maximum rows per `Prim::QsaSelect` tile when `n > crate::moe::MAX_EXPERTS`, keeping
/// global 64-bit bitonic sort scratch bounded.
const TOPK_LONG_ROW_TILE: usize = 64;

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

/// Construct an on-device [`Prim::QsaSelect`] node over `s_vis` (`[B, Tq, pool_width]` `F32`) and
/// return zero-copy contiguous `(key_idx [B, Tq, max_keys], counts [B, Tq])` `U32` views.
pub(crate) fn try_qsa_select(
    s_vis: &Array,
    offset: usize,
    n_pool: usize,
    r: usize,
    b_top: usize,
    max_keys: usize,
) -> Result<(Array, Array)> {
    let &[b, tq, pool_width] = s_vis.shape() else {
        return Err(Error::InvalidArgument(format!(
            "qsa_select expects 3-D s_vis [B, Tq, pool_width], got {:?}",
            s_vis.shape()
        )));
    };
    if s_vis.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!(
            "qsa_select expects F32 s_vis, got {:?}",
            s_vis.dtype()
        )));
    }
    if b == 0
        || tq == 0
        || r == 0
        || b_top == 0
        || n_pool == 0
        || pool_width < n_pool
        || max_keys == 0
    {
        return Err(Error::InvalidArgument(format!(
            "qsa_select invalid dims: s_vis {:?}, n_pool={n_pool}, r={r}, b_top={b_top}, max_keys={max_keys}",
            s_vis.shape()
        )));
    }
    let tk = offset
        .checked_add(tq)
        .ok_or_else(|| Error::Unsupported("qsa_select offset + tq overflow".into()))?;
    let _ = u32_of(tk, "QSA key length")?;
    let nr = n_pool
        .checked_mul(r)
        .ok_or_else(|| Error::Unsupported("qsa_select n_pool * r overflow".into()))?;
    let _ = u32_of(nr, "QSA pooled key count")?;
    let bt = b
        .checked_mul(tq)
        .ok_or_else(|| Error::Unsupported("qsa_select B * Tq overflow".into()))?;
    let _ = u32_of(bt, "QSA query rows")?;
    let stride = max_keys
        .checked_add(1)
        .ok_or_else(|| Error::Unsupported("qsa_select max_keys + 1 overflow".into()))?;
    let out_len = bt
        .checked_mul(stride)
        .ok_or_else(|| Error::Unsupported("qsa_select output length overflow".into()))?;

    let params = QsaSelectParams {
        b: u32_of(b, "QSA batch")?,
        tq: u32_of(tq, "QSA query tokens")?,
        pool_width: u32_of(pool_width, "QSA pool_width")?,
        n_pool: u32_of(n_pool, "QSA n_pool")?,
        offset: u32_of(offset, "QSA offset")?,
        r: u32_of(r, "QSA compress_ratio")?,
        b_top: u32_of(b_top, "QSA b_top")?,
        max_keys: u32_of(max_keys, "QSA max_keys")?,
    };
    let sc = s_vis.try_contiguous()?;
    let packed = Array::op(Prim::QsaSelect(params), Dtype::U32, vec![out_len], s_vis.device(), vec![sc])?;
    let counts = packed.try_slice(0, 0, bt)?.try_reshape(&[b, tq])?;
    let key_idx = packed
        .try_slice(0, bt, out_len)?
        .try_reshape(&[b, tq, max_keys])?;
    Ok((key_idx, counts))
}

impl Array {
    /// Architecture-neutral row-wise top-`k` over the last axis (`[..., n]`, float, `1 <= k <= n`)
    /// supporting arbitrary long rows (`n > crate::moe::MAX_EXPERTS`).
    ///
    /// Preserves [`Array::try_top_k`] selection order bit-for-bit (`0-ULP` GPU == CPU): subnormals
    /// flushed, `-0 == +0`, ties to lower index, `NaN` last, output indices in ascending order.
    /// Delegates directly to [`Array::try_top_k`] when `n <= crate::moe::MAX_EXPERTS`.
    pub(crate) fn try_top_k_long(&self, k: usize) -> Result<Array> {
        self.require_float("top_k_long")?;
        let nd = self.ndim();
        let n = if nd == 0 { 0 } else { self.shape()[nd - 1] };
        if nd == 0 || k == 0 || k > n || u32::try_from(k).is_err() || u32::try_from(n).is_err() {
            return Err(invalid(format!(
                "top_k_long: k = {k} over a last axis of {n} (need 1 <= k <= n)"
            )));
        }
        if n <= crate::moe::MAX_EXPERTS {
            return self.try_top_k(k);
        }
        let mut out_shape = self.shape().to_vec();
        out_shape[nd - 1] = k;
        let rows = self.size() / n;
        if rows == 0 {
            return Array::from_indices(&[], &out_shape, self.device());
        }
        let x32 = self.try_astype(Dtype::F32)?.try_contiguous()?.try_reshape(&[rows, 1, n])?;
        // Setting `tq = 1, r = 1, offset = n - 1` makes `nv = n`, `kb = k`, and `tail_len = 0`
        // for every row so `Prim::QsaSelect` selects exact top-k over `0..n` in ascending order.
        if rows <= TOPK_LONG_ROW_TILE {
            let (key_idx, _) = try_qsa_select(&x32, n - 1, n, 1, k, k)?;
            return key_idx.try_reshape(&out_shape);
        }
        let mut tiles = Vec::with_capacity(rows.div_ceil(TOPK_LONG_ROW_TILE));
        let mut start = 0usize;
        while start < rows {
            let end = (start + TOPK_LONG_ROW_TILE).min(rows);
            let tile = x32.try_slice(0, start, end)?;
            let (ki, _) = try_qsa_select(&tile, n - 1, n, 1, k, k)?;
            tiles.push(ki);
            start = end;
        }
        let refs: Vec<&Array> = tiles.iter().collect();
        Array::try_concatenate(&refs, 0)?.try_reshape(&out_shape)
    }
}

/// Causal pool top-k selection + block-to-token expansion (`[B, Tq, n_pool]` `F32` ->
/// `[B, Tq, b_sel * kpool]` `U32`) using [`Prim::QsaSelect`].
///
/// Ranks ONLY visible pools `0..nv` where `nv = min((offset + i + 1) / kpool, n_pool)` so
/// causally-excluded future pools never enter Top-K and never outrank visible `NaN`s (`0-ULP`
/// GPU == CPU across both `n_pool <= 4096` and `n_pool > 4096`). Unfilled slots `col >= kb * kpool`
/// are replaced with `sentinel_idx` (`t_kv`).
pub(crate) fn try_qsa_select_causal_expanded(
    scores: &Array,
    offset: usize,
    n_pool: usize,
    kpool: usize,
    b_sel: usize,
    sentinel_idx: usize,
) -> Result<Array> {
    let &[b, tq, pw] = scores.shape() else {
        return Err(invalid(format!(
            "qsa_select_causal_expanded: expected [B, Tq, n_pool], got {:?}",
            scores.shape()
        )));
    };
    if pw != n_pool || b == 0 || tq == 0 || kpool == 0 || b_sel == 0 {
        return Err(invalid("qsa_select_causal_expanded: invalid dimensions".into()));
    }
    let n_sel = b_sel
        .checked_mul(kpool)
        .ok_or_else(|| Error::Unsupported("qsa_select_causal_expanded: b_sel * kpool overflow".into()))?;
    if n_sel > (1 << 24) {
        return Err(Error::Unsupported(
            "qsa_select_causal_expanded: n_sel exceeds exact f32 mask range".into(),
        ));
    }
    let dev = scores.device();
    let sc32 = scores.try_astype(Dtype::F32)?;

    // Tile across batch & query rows when `n_pool > MAX_EXPERTS` so every `Prim::QsaSelect`
    // call keeps `bt <= TOPK_LONG_ROW_TILE` (64) and bounds 64-bit bitonic sort scratch.
    let raw_idx = if n_pool > crate::moe::MAX_EXPERTS && b.saturating_mul(tq) > TOPK_LONG_ROW_TILE {
        let mut batch_tiles = Vec::with_capacity(b);
        for bi in 0..b {
            let sb = sc32.try_slice(0, bi, bi + 1)?;
            if tq <= TOPK_LONG_ROW_TILE {
                let (ki, _) = try_qsa_select(&sb, offset, n_pool, kpool, b_sel, n_sel)?;
                batch_tiles.push(ki);
            } else {
                let mut q_tiles = Vec::with_capacity(tq.div_ceil(TOPK_LONG_ROW_TILE));
                let mut q0 = 0usize;
                while q0 < tq {
                    let q1 = (q0 + TOPK_LONG_ROW_TILE).min(tq);
                    let qt = sb.try_slice(1, q0, q1)?;
                    let (ki, _) = try_qsa_select(&qt, offset + q0, n_pool, kpool, b_sel, n_sel)?;
                    q_tiles.push(ki);
                    q0 = q1;
                }
                let q_refs: Vec<&Array> = q_tiles.iter().collect();
                batch_tiles.push(Array::try_concatenate(&q_refs, 1)?);
            }
        }
        let b_refs: Vec<&Array> = batch_tiles.iter().collect();
        Array::try_concatenate(&b_refs, 0)?
    } else {
        let (ki, _) = try_qsa_select(&sc32, offset, n_pool, kpool, b_sel, n_sel)?;
        ki
    };

    // Replace unfilled slots `col >= kb * kpool` (where `kb = min(nv, b_sel)`) with `sentinel_idx`.
    let kb_vec: Vec<f32> = (0..tq)
        .map(|i| {
            let nv = ((offset + i + 1) / kpool).min(n_pool);
            (nv.min(b_sel) * kpool) as f32
        })
        .collect();
    let col_vec: Vec<f32> = (0..n_sel).map(|c| c as f32).collect();
    let kb_a = Array::from_slice(&kb_vec, &[1, tq, 1], dev)?;
    let col_a = Array::from_slice(&col_vec, &[1, 1, n_sel], dev)?;
    let valid = col_a.try_compare(&kb_a, CompareOp::Lt)?.try_broadcast_to(&[b, tq, n_sel])?;
    let sent = Array::from_indices(&[u32_of(sentinel_idx, "QSA sentinel")?], &[1, 1, 1], dev)?
        .try_broadcast_to(&[b, tq, n_sel])?;
    Array::try_where(&valid, &raw_idx, &sent)
}

/// GPU Metal encoder for [`Prim::QsaSelect`].
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    params: &QsaSelectParams,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let s_vis = &inputs[0];
    let bt = (params.b as usize)
        .checked_mul(params.tq as usize)
        .ok_or_else(|| Error::Unsupported("QsaSelect B * Tq overflow".into()))?;
    let pbytes = params.to_bytes();

    if (params.n_pool as usize) <= crate::moe::MAX_EXPERTS {
        let p = ctx.pipeline("qsa_select_small")?;
        enc.set_pipeline(&p);
        enc.set_buffer(0, ins[0].buffer(), s_vis.offset() * 4);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_bytes(2, &pbytes);
        enc.dispatch_threadgroups(MTLSize::x(bt), MTLSize::x(THREADGROUP));
        return Ok(1);
    }

    let npow2 = (params.n_pool as usize).next_power_of_two();
    let b_pow2 = (params.b_top as usize).max(1).next_power_of_two();
    let total = bt
        .checked_mul(npow2)
        .ok_or_else(|| Error::Unsupported("QsaSelect sort key count overflow".into()))?;
    let total_b = bt
        .checked_mul(b_pow2)
        .ok_or_else(|| Error::Unsupported("QsaSelect asc key count overflow".into()))?;
    let total_out = bt
        .checked_mul(1usize + params.max_keys as usize)
        .ok_or_else(|| Error::Unsupported("QsaSelect output element count overflow".into()))?;
    let (npow2_32, total32) = (u32_of(npow2, "QsaSelect npow2")?, u32_of(total, "QsaSelect total")?);
    let (b_pow2_32, total_b32) = (u32_of(b_pow2, "QsaSelect b_pow2")?, u32_of(total_b, "QsaSelect total_b")?);
    let total_out32 = u32_of(total_out, "QsaSelect total_out")?;

    let keys_bytes = total
        .checked_mul(8)
        .ok_or_else(|| Error::Unsupported("QsaSelect sort key bytes overflow".into()))?;
    let asc_bytes = total_b
        .checked_mul(8)
        .ok_or_else(|| Error::Unsupported("QsaSelect asc key bytes overflow".into()))?;
    let keys = Arc::new(Storage::alloc(keys_bytes)?);
    let asc_keys = Arc::new(Storage::alloc(asc_bytes)?);

    let mut dispatches = 0usize;
    let p_init = ctx.pipeline("qsa_select_init_keys")?;
    enc.set_pipeline(&p_init);
    enc.set_buffer(0, ins[0].buffer(), s_vis.offset() * 4);
    enc.set_buffer(1, keys.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, npow2_32);
    enc.set_value(4, total32);
    enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
    dispatches += 1;

    dispatches += crate::eval::encode_bitonic_u64(ctx, enc, keys.buffer(), bt, npow2)?;

    let p_rekey = ctx.pipeline("qsa_select_rekey_asc")?;
    enc.set_pipeline(&p_rekey);
    enc.set_buffer(0, keys.buffer(), 0);
    enc.set_buffer(1, asc_keys.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, npow2_32);
    enc.set_value(4, b_pow2_32);
    enc.set_value(5, total_b32);
    enc.dispatch_threads(MTLSize::x(total_b), MTLSize::x(THREADGROUP));
    dispatches += 1;

    dispatches += crate::eval::encode_bitonic_u64(ctx, enc, asc_keys.buffer(), bt, b_pow2)?;

    let p_emit = ctx.pipeline("qsa_select_emit_large")?;
    enc.set_pipeline(&p_emit);
    enc.set_buffer(0, asc_keys.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, b_pow2_32);
    enc.set_value(4, total_out32);
    enc.dispatch_threads(MTLSize::x(total_out), MTLSize::x(THREADGROUP));
    dispatches += 1;

    scratch.push(keys);
    scratch.push(asc_keys);
    Ok(dispatches)
}

/// Pure-Rust `reference`-crate CPU twin of [`Prim::QsaSelect`].
pub(crate) fn run_cpu(
    params: &QsaSelectParams,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let s_vis = &inputs[0];
    let (lo, hi) = span(s_vis.shape(), s_vis.strides(), s_vis.offset());
    let sb = ins[0].buffer().to_vec::<u32>(lo, hi - lo)?;
    let base_off = s_vis.offset() - lo;

    let (b, tq) = (params.b as usize, params.tq as usize);
    let (pool_width, n_pool) = (params.pool_width as usize, params.n_pool as usize);
    let (offset, r, b_top, max_keys) = (
        params.offset as usize,
        params.r as usize,
        params.b_top as usize,
        params.max_keys as usize,
    );
    let bt = b * tq;
    let mut out = vec![0u32; bt * (1 + max_keys)];

    for row in 0..bt {
        let i = row % tq;
        let p1 = offset + i + 1;
        let nv = (p1 / r).min(n_pool);
        let kb = nv.min(b_top);
        let tail_start = nv * r;
        let tail_len = p1 - tail_start;
        let m_i = kb * r + tail_len;
        out[row] = m_i as u32;
        let idx_base = bt + row * max_keys;

        if kb == nv {
            for col in 0..m_i.min(max_keys) {
                out[idx_base + col] = col as u32;
            }
            continue;
        }
        let s_base = base_off + row * pool_width;
        let mut keyed: Vec<(u32, u32)> = (0..nv)
            .map(|bl| (reference::moe::desc_key(f32::from_bits(sb[s_base + bl])), bl as u32))
            .collect();
        keyed.sort_unstable();
        let mut top_blocks: Vec<u32> = keyed[..kb].iter().map(|&(_, bl)| bl).collect();
        top_blocks.sort_unstable();

        for (u, &bl) in top_blocks.iter().enumerate() {
            let dst = idx_base + u * r;
            let src = bl * (r as u32);
            for sub in 0..r {
                out[dst + sub] = src + (sub as u32);
            }
        }
        for t in 0..tail_len {
            let dst = kb * r + t;
            if dst < max_keys {
                out[idx_base + dst] = (tail_start + t) as u32;
            }
        }
    }
    Ok(out)
}
