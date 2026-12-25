//! Fused Inkling 2 relative-position + dynamic zero-sink + causal/SWA GQA attention
//! (`Prim::RelSinkAttention`, `docs/FP_CONTRACT_INKLING2.md` §2.3): Metal GPU dispatch
//! (`rel_sink_attention.metal`), bit-exact CPU reference twin, and SWA-windowed reverse-mode
//! autodiff VJP graph (`unfused_rel_sink_attention`).

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::{Win, kv_head_stride, span};
use crate::{BinaryOp, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{RelSinkAttnParams, THREADGROUP};
use std::sync::Arc;

/// Maximum head dimension `D` accepted by `rel_sink_scores`'s `qs[8][256]` threadgroup cache.
pub const REL_SINK_ATTN_MAX_D: usize = 256;
/// Query-row tile size for [`unfused_rel_sink_attention`] (reverse-mode VJP graph).
pub(super) const VJP_Q_TILE: usize = 128;
/// Threads per 32-lane single-simdgroup `rel_sink_pv` threadgroup (`RX_SIMD`).
const REL_PV_SIMD: usize = 32;
/// Minimum total threadgroups targeted by `rel_sink_scores` (`M3 Ultra` 80-core occupancy).
const REL_SCORES_MIN_TGS: usize = 64;
/// Minimum total 32-lane threadgroups targeted by `rel_sink_pv` before grouping `gc >= 2` heads.
const REL_PV_MIN_TGS: usize = 512;
/// Minimum total 256-thread threadgroups required before switching from 32-lane `rel_sink_pv` to
/// 256-thread `rel_sink_pv_wide` (`>= 3.2` full waves on 80-core M3 Ultra, with `d > 128` so over
/// half of the 8 simdgroups actively compute output columns).
const REL_PV_WIDE_MIN_TGS: usize = 256;

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

fn bits_of(s: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    let len = hi - lo;
    Ok(Win::new(
        match a.dtype().size() {
            4 => s.buffer().to_vec::<u32>(lo, len)?,
            2 => s.buffer().to_vec::<u16>(lo, len)?.into_iter().map(u32::from).collect(),
            1 => s.buffer().to_vec::<u8>(lo, len)?.into_iter().map(u32::from).collect(),
            n => return Err(Error::Internal(format!("unsupported element size {n}"))),
        },
        lo,
    ))
}

fn ensure_head_strided(a: &Array) -> Result<(Array, usize)> {
    if let Some(hs) = kv_head_stride(a.shape(), a.strides()) {
        Ok((a.clone(), hs))
    } else {
        let c = a.try_contiguous()?;
        let hs = kv_head_stride(c.shape(), c.strides())
            .ok_or_else(|| Error::Internal("contiguous KV store failed kv_head_stride".into()))?;
        Ok((c, hs))
    }
}

/// Maximum visible keys across any query row `i in 0..tq` (`>= 1` so scratch stride is positive).
pub(crate) fn max_visible_keys(tq: usize, tk: usize, offset: usize, window: usize) -> usize {
    if tk == 0 || tq == 0 {
        return 1;
    }
    let (p_lo, p_hi) = (offset, offset + tq - 1);
    let p_peak = (tk - 1).clamp(p_lo, p_hi);
    let mut best = 1usize;
    for pq in [p_lo, p_peak, p_hi] {
        let w0 = if window != 0 { (pq + 1).saturating_sub(window) } else { 0 };
        if w0 < tk {
            let pq_end = pq.min(tk - 1);
            if pq_end >= w0 {
                best = best.max(pq_end - w0 + 1);
            }
        }
    }
    best
}

/// Construct a fused [`Prim::RelSinkAttention`] node over `q` (`[B, H, Tq, D]`), `k_store` and
/// `v_store` (`[B, Hkv, cap, D]` with `cap >= tk`, in `q.dtype()` or 16-bit `BF16`/`F16` under
/// `F32` `q`), and `rel_table` (`[B, H, Tq, extent + 1]` in `F32`).
#[allow(clippy::too_many_arguments)]
pub fn try_rel_sink_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: usize,
) -> Result<Array> {
    build_rel_sink_attention(q, k_store, v_store, rel_table, tk, offset, window, extent, false, 0)
}

/// Construct a Tier T1 `simdgroup_matrix` [`Prim::FastRelSinkAttention`] node (`ExecMode::Fast`).
#[allow(clippy::too_many_arguments)]
pub fn try_fast_rel_sink_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: usize,
) -> Result<Array> {
    build_rel_sink_attention(q, k_store, v_store, rel_table, tk, offset, window, extent, true, 0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rel_sink_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: usize,
    fast: bool,
    ring: u32,
) -> Result<Array> {
    let (&[b, h, tq, d], &[bk, hkv, cap, dk]) = (q.shape(), k_store.shape()) else {
        return Err(Error::InvalidArgument(format!(
            "rel_sink_attention expects 4-D Q/K/V, got Q {:?}, K {:?}",
            q.shape(),
            k_store.shape()
        )));
    };
    let want_rt = [b, h, tq, extent.saturating_add(1)];
    if bk != b
        || dk != d
        || v_store.shape() != [b, hkv, cap, d]
        || rel_table.shape() != want_rt
        || h == 0
        || hkv == 0
        || !h.is_multiple_of(hkv)
        || d == 0
        || d > REL_SINK_ATTN_MAX_D
        || (ring == 0 && tk > cap)
        || (ring > 0 && (ring as usize != cap || window == 0 || window as usize + tq.saturating_sub(1) > cap))
        || extent == 0
    {
        return Err(Error::InvalidArgument(format!(
            "rel_sink_attention shape mismatch: Q {:?}, K {:?}, V {:?}, rel_table {:?}, tk={tk}, extent={extent}",
            q.shape(),
            k_store.shape(),
            v_store.shape(),
            rel_table.shape()
        )));
    }
    let dev = q.device();
    if k_store.device() != dev || v_store.device() != dev || rel_table.device() != dev {
        return Err(Error::InvalidArgument("rel_sink_attention inputs must share one device".into()));
    }
    if rel_table.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!(
            "rel_sink_attention rel_table must be F32, got {:?}",
            rel_table.dtype()
        )));
    }
    let dt = q.dtype();
    let kv_dt = k_store.dtype();
    if v_store.dtype() != kv_dt
        || !matches!(
            (dt, kv_dt),
            (Dtype::F32, Dtype::F32 | Dtype::F16 | Dtype::BF16)
                | (Dtype::F16, Dtype::F16)
                | (Dtype::BF16, Dtype::BF16)
        )
    {
        return Err(Error::InvalidArgument(format!(
            "rel_sink_attention unsupported dtype pair Q={dt:?}, K={kv_dt:?}, V={:?}",
            v_store.dtype()
        )));
    }
    if fast {
        crate::eval::fast_attn::check_t1_logical_endpoint((u64::from(offset) + tq as u64).max(tk as u64))?;
    }
    if u64::from(offset) + tq as u64 > u64::from(u32::MAX) {
        return Err(Error::Unsupported(format!(
            "rel_sink_attention offset {offset} + Tq {tq} exceeds 2^32-1"
        )));
    }
    let tk32 = kernels::row_len(tk)?;
    let ext32 = u32_of(extent, "rel_sink_attention extent")?;
    let _ = u32_of(extent + 1, "rel_sink_attention rel_table width")?;

    let prim = if fast {
        Prim::FastRelSinkAttention { tk: tk32, offset, window, extent: ext32 }
    } else {
        Prim::RelSinkAttention { tk: tk32, offset, window, extent: ext32 }
    };
    let qc = q.try_contiguous()?;
    let (kc, khs) = ensure_head_strided(k_store)?;
    let (vc, vhs) = ensure_head_strided(v_store)?;
    if khs != vhs || kc.strides() != vc.strides() {
        let kc = k_store.try_contiguous()?;
        let vc = v_store.try_contiguous()?;
        let rtc = rel_table.try_contiguous()?;
        return Array::op(prim, dt, vec![b, h, tq, d], dev, vec![qc, kc, vc, rtc]);
    }
    let rtc = rel_table.try_contiguous()?;
    Array::op(prim, dt, vec![b, h, tq, d], dev, vec![qc, kc, vc, rtc])
}

pub(crate) fn rel_sink_ring(tk: u32, k: &Array) -> u32 {
    if tk as usize > k.shape()[2] { k.shape()[2] as u32 } else { 0 }
}

/// GPU Metal encoder for [`Prim::RelSinkAttention`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (tk, offset, window, extent): (u32, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    let (q, k, v, rel_table) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("RelSinkAttention Q is not 4-D".into()));
    };
    let &[_, hkv, _, _] = k.shape() else {
        return Err(Error::Internal("RelSinkAttention K is not 4-D".into()));
    };
    let khs = kv_head_stride(k.shape(), k.strides())
        .ok_or_else(|| Error::Internal("RelSinkAttention K is not head-strided".into()))?;
    let vhs = kv_head_stride(v.shape(), v.strides())
        .ok_or_else(|| Error::Internal("RelSinkAttention V is not head-strided".into()))?;
    let kbs = hkv
        .checked_mul(khs)
        .ok_or_else(|| Error::Unsupported("RelSinkAttention K batch stride overflow".into()))?;
    let vbs = hkv
        .checked_mul(vhs)
        .ok_or_else(|| Error::Unsupported("RelSinkAttention V batch stride overflow".into()))?;
    let (kbs32, khs32) = (u32_of(kbs, "RelSink K batch stride")?, u32_of(khs, "RelSink K head stride")?);
    let (vbs32, vhs32) = (u32_of(vbs, "RelSink V batch stride")?, u32_of(vhs, "RelSink V head stride")?);

    let max_vis = max_visible_keys(tq, tk as usize, offset as usize, window as usize);
    let max_vis32 = kernels::row_len(max_vis)?;

    // Bound `F32` score scratch `[B * H * q_c, max_vis]` under `attention_decode_cap`.
    let per_query_bytes = b
        .checked_mul(h)
        .and_then(|bh| bh.checked_mul(max_vis))
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(|| Error::Unsupported("RelSinkAttention score scratch overflow".into()))?;
    let decode_cap = crate::eval::attention_decode_cap(ctx.max_buffer_length);
    let max_qc = (decode_cap / per_query_bytes.max(1)).clamp(1, tq.max(1));
    let sc_bytes = per_query_bytes
        .checked_mul(max_qc)
        .ok_or_else(|| Error::Unsupported("RelSinkAttention score scratch overflow".into()))?;
    let sc = Arc::new(Storage::alloc(sc_bytes)?);

    let kv_dt = k.dtype();
    let suffix = if kv_dt == dt {
        dt.name().to_string()
    } else {
        format!("{}_kv{}", dt.name(), kv_dt.name())
    };
    let p_scores = ctx.pipeline(&format!("rel_sink_scores_{suffix}"))?;
    let p_scores_k32 = ctx.pipeline(&format!("rel_sink_scores_k32_{suffix}"))?;
    let p_softmax = ctx.pipeline(&format!("rel_sink_softmax_{}", dt.name()))?;
    let p_pv = ctx.pipeline(&format!("rel_sink_pv_{suffix}"))?;
    let p_pv_wide = ctx.pipeline(&format!("rel_sink_pv_wide_{suffix}"))?;

    let scale_bits = reference::ops::rsqrt(d as f32).to_bits();
    let mut params = RelSinkAttnParams {
        b: u32_of(b, "RelSink batch")?,
        h: u32_of(h, "RelSink heads")?,
        hkv: u32_of(hkv, "RelSink kv heads")?,
        tq: u32_of(tq, "RelSink query tokens")?,
        tk,
        d: u32_of(d, "RelSink head_dim")?,
        offset,
        window,
        extent,
        max_vis: max_vis32,
        kv_bs: kbs32,
        kv_hs: khs32,
        q_i0: 0,
        q_c: 0,
        g0: 0,
        gc: 0,
        scale_bits,
        ring: rel_sink_ring(tk, k),
    };

    let g_total = h / hkv;
    let es_q = dt.size();
    let es_kv = kv_dt.size();
    let key_tiles = max_vis.div_ceil(THREADGROUP);
    let d_tiles = d.div_ceil(REL_PV_SIMD);
    let mut dispatches = 0usize;

    let mut i0 = 0usize;
    while i0 < tq {
        let qc = max_qc.min(tq - i0);
        params.q_i0 = i0 as u32;
        params.q_c = qc as u32;
        let q_groups = b * hkv * qc;

        let use_scores_k32 = q_groups <= 16 && g_total <= 8 && d <= 256 && max_vis >= 64;
        let (scores_gc, scores_tiles, scores_tpg) = if use_scores_k32 {
            (g_total, max_vis.div_ceil(REL_PV_SIMD), REL_PV_SIMD)
        } else {
            (
                crate::qwen4::choose_qsa_gc(key_tiles.saturating_mul(q_groups), g_total, REL_SCORES_MIN_TGS),
                key_tiles,
                THREADGROUP,
            )
        };
        params.kv_bs = kbs32;
        params.kv_hs = khs32;
        params.g0 = 0;
        params.gc = scores_gc as u32;
        let pbytes = params.to_bytes();
        if use_scores_k32 {
            enc.set_pipeline(&p_scores_k32);
        } else {
            enc.set_pipeline(&p_scores);
        }
        enc.set_buffer(0, ins[0].buffer(), q.offset() * es_q);
        enc.set_buffer(1, ins[1].buffer(), k.offset() * es_kv);
        enc.set_buffer(2, ins[3].buffer(), rel_table.offset() * 4);
        enc.set_buffer(3, sc.buffer(), 0);
        enc.set_bytes(4, &pbytes);
        enc.dispatch_threadgroups(
            MTLSize::new(scores_tiles, q_groups, g_total.div_ceil(scores_gc)),
            MTLSize::new(scores_tpg, 1, 1),
        );
        dispatches += 1;

        params.g0 = 0;
        params.gc = 0;
        let pbytes_sm = params.to_bytes();
        enc.set_pipeline(&p_softmax);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_bytes(1, &pbytes_sm);
        enc.dispatch_threadgroups(MTLSize::x(b * h * qc), MTLSize::x(THREADGROUP));
        dispatches += 1;

        let pv_gc = crate::qwen4::choose_qsa_gc(d_tiles.saturating_mul(q_groups), g_total, REL_PV_MIN_TGS);
        let pv_z = g_total.div_ceil(pv_gc);
        params.kv_bs = vbs32;
        params.kv_hs = vhs32;
        params.g0 = 0;
        params.gc = pv_gc as u32;
        let pbytes_pv = params.to_bytes();
        let use_wide = pv_gc > 1
            && d > 128
            && d <= THREADGROUP
            && q_groups.saturating_mul(pv_z) >= REL_PV_WIDE_MIN_TGS;
        if use_wide {
            enc.set_pipeline(&p_pv_wide);
        } else {
            enc.set_pipeline(&p_pv);
        }
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), v.offset() * es_kv);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &pbytes_pv);
        if use_wide {
            enc.dispatch_threadgroups(
                MTLSize::new(1, q_groups, pv_z),
                MTLSize::new(THREADGROUP, 1, 1),
            );
        } else {
            enc.dispatch_threadgroups(
                MTLSize::new(d_tiles, q_groups, pv_z),
                MTLSize::new(REL_PV_SIMD, 1, 1),
            );
        }
        dispatches += 1;

        i0 += qc;
    }

    scratch.push(sc);
    Ok(dispatches)
}

/// Pure-Rust `reference`-crate CPU twin of [`Prim::RelSinkAttention`].
pub(crate) fn run_cpu(
    (tk32, offset32, window32, extent32): (u32, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let odt = node.dtype();
    let (q, k, v, rel_table) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("RelSinkAttention Q is not 4-D".into()));
    };
    let &[_, hkv, _, _] = k.shape() else {
        return Err(Error::Internal("RelSinkAttention K is not 4-D".into()));
    };
    let (tk, offset, window, extent) = (tk32 as usize, offset32 as usize, window32 as usize, extent32 as usize);
    let physical_rows = tk.min(k.shape()[2]);
    let max_vis = max_visible_keys(tq, tk, offset, window);
    kernels::row_len(max_vis)?;

    let khs = kv_head_stride(k.shape(), k.strides())
        .ok_or_else(|| Error::Internal("RelSinkAttention K is not head-strided".into()))?;
    let vhs = kv_head_stride(v.shape(), v.strides())
        .ok_or_else(|| Error::Internal("RelSinkAttention V is not head-strided".into()))?;
    let qb = bits_of(&ins[0], q)?;
    let kb = bits_of(&ins[1], k)?;
    let vb = bits_of(&ins[2], v)?;
    let rtb = bits_of(&ins[3], rel_table)?;
    let kv_dt = k.dtype();
    let g_total = h / hkv;
    let rt_w = extent + 1;

    // Pre-widen only the physical key/value rows per `(b, hk)` head once across query heads/tokens.
    let mut k_f32 = vec![0.0f32; b * hkv * physical_rows * d];
    let mut v_f32 = vec![0.0f32; b * hkv * physical_rows * d];
    for bb in 0..b {
        for hk in 0..hkv {
            let k_src = k.offset() + (bb * hkv + hk) * khs;
            let v_src = v.offset() + (bb * hkv + hk) * vhs;
            let dst = (bb * hkv + hk) * physical_rows * d;
            for j in 0..physical_rows {
                for dd in 0..d {
                    k_f32[dst + j * d + dd] = kv_dt.load(kb[k_src + j * d + dd]);
                    v_f32[dst + j * d + dd] = kv_dt.load(vb[v_src + j * d + dd]);
                }
            }
        }
    }

    let rows = crate::moe::par_map(b * h * tq, |row| -> Vec<u32> {
        let i = row % tq;
        let hh = (row / tq) % h;
        let bb = row / (tq * h);
        let hk = hh / g_total;
        let q_base = q.offset() + row * d;
        let rt_base = rel_table.offset() + row * rt_w;
        let kv_base = (bb * hkv + hk) * physical_rows * d;

        let kv_index = |pk: usize| kv_base + (pk % physical_rows) * d;
        let q_vec: Vec<f32> = (0..d).map(|dd| odt.load(qb[q_base + dd])).collect();
        let rel_row: Vec<f32> = (0..rt_w).map(|c| Dtype::F32.load(rtb[rt_base + c])).collect();
        let out_f32 = reference::inkling2::rel_sink_attention_row(
            &q_vec,
            tk,
            offset + i,
            window,
            extent,
            &rel_row,
            odt,
            |pk| &k_f32[kv_index(pk)..kv_index(pk) + d],
            |pk| &v_f32[kv_index(pk)..kv_index(pk) + d],
        );
        out_f32.into_iter().map(|v| odt.store(v)).collect()
    })?;
    Ok(rows.into_iter().flatten().collect())
}

/// Differentiable unfused graph equivalent of [`Prim::RelSinkAttention`] (used by reverse-mode
/// autodiff in `grad.rs`), slicing 256-aligned SWA windows `[w0 .. k_end)` per query tile so
/// training memory and compute stay `O(Tq * W_swa)` on SWA layers while preserving exact 256-lane
/// zero-sink softmax tree lanes (`0-ULP`).
#[allow(clippy::too_many_arguments)]
pub fn unfused_rel_sink_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: u32,
) -> Result<Array> {
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("unfused_rel_sink_attention expects 4-D Q".into()));
    };
    let hkv = k_store.shape()[1];
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?;
    let zero_sink = Array::scalar(0.0, dev)?;
    let (off, win, ext) = (offset as usize, window as usize, extent as usize);

    let mut outs = Vec::with_capacity(tq.div_ceil(VJP_Q_TILE));
    let mut q0 = 0usize;
    while q0 < tq {
        let sq = (tq - q0).min(VJP_Q_TILE);
        let pq_first = off + q0;
        let pq_last = off + q0 + sq - 1;
        // 256-aligned `w0` keeps column `1 + (pk - w0)` congruent to `1 + pk (mod 256)`.
        let w0 = if win > 0 { (pq_first + 1).saturating_sub(win) & !255 } else { 0 };
        let k_end = (pq_last + 1).min(tk);
        if tk == 0 || w0 >= k_end {
            outs.push(
                Array::scalar(0.0, dev)?
                    .try_astype(dt)?
                    .try_broadcast_to(&[b, h, sq, d])?
                    .try_contiguous()?,
            );
            q0 += sq;
            continue;
        }
        let sub_tk = k_end - w0;
        let k5t = k_store
            .try_slice(2, w0, k_end)?
            .try_reshape(&[b, hkv, 1, sub_tk, d])?
            .try_transpose(&[0, 1, 2, 4, 3])?;
        let v5 = v_store.try_slice(2, w0, k_end)?.try_reshape(&[b, hkv, 1, sub_tk, d])?;

        let mut buckets = vec![0u32; sq * sub_tk];
        let mut mask = vec![f32::NEG_INFINITY; sq * sub_tk];
        for qi in 0..sq {
            let pq = off + q0 + qi;
            for l in 0..sub_tk {
                let pk = w0 + l;
                if pk <= pq {
                    let dist = pq - pk;
                    if win == 0 || dist < win {
                        mask[qi * sub_tk + l] = 0.0;
                    }
                    buckets[qi * sub_tk + l] = dist.min(ext) as u32;
                } else {
                    buckets[qi * sub_tk + l] = extent;
                }
            }
        }
        let b_arr = Array::from_indices(&buckets, &[1, 1, sq, sub_tk], dev)?
            .try_broadcast_to(&[b, h, sq, sub_tk])?;
        let m_arr = Array::from_slice(&mask, &[1, 1, 1, sq, sub_tk], dev)?;

        let q_sub = q.try_slice(2, q0, q0 + sq)?.try_reshape(&[b, hkv, gq, sq, d])?;
        let qk = q_sub.try_matmul(&k5t)?.try_astype(Dtype::F32)?.try_binary(&scale, BinaryOp::Mul)?;
        let rt_sub = rel_table.try_slice(2, q0, q0 + sq)?;
        let rel_b = rt_sub.try_gather_last(&b_arr)?.try_reshape(&[b, hkv, gq, sq, sub_tk])?;
        let scores = qk.try_binary(&rel_b, BinaryOp::Add)?.try_binary(&m_arr, BinaryOp::Add)?;
        let sink_col = zero_sink.try_broadcast_to(&[b, hkv, gq, sq, 1])?;
        let scores_with_sink = Array::try_concatenate(&[&sink_col, &scores], -1)?;
        let probs = scores_with_sink
            .try_softmax(-1)?
            .try_slice(-1, 1, sub_tk + 1)?
            .try_astype(dt)?;
        outs.push(probs.try_matmul(&v5)?.try_reshape(&[b, h, sq, d])?);
        q0 += sq;
    }
    if outs.len() == 1 {
        Ok(outs.swap_remove(0))
    } else {
        let refs: Vec<&Array> = outs.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

#[cfg(test)]
mod swa_tests {
    use super::*;
    use crate::Device;

    const RING: usize = 128;
    const WINDOW: u32 = 73;
    const EXTENT: usize = 67;

    fn rows(dev: Device, heads: usize, tk: usize, width: usize, seed: usize) -> Array {
        let vals: Vec<_> = (0..heads * tk * width)
            .map(|i| (((i + seed) * 37 % 101) as f32 - 50.0) / 128.0).collect();
        Array::from_slice(&vals, &[1, heads, tk, width], dev).unwrap()
    }

    fn pack(a: &Array, tk: usize, ring: usize) -> Array {
        if tk <= ring { return a.clone(); }
        let seam = tk % ring;
        Array::try_concatenate(&[
            &a.try_slice(2, tk - seam, tk).unwrap(),
            &a.try_slice(2, tk - ring, tk - seam).unwrap(),
        ], 2).unwrap()
    }

    #[test]
    fn rel_sink_wrapped_head_strided_gpu_cpu_flat_bitwise_with_specials() {
        let (hkv, h, offset, tq, d) = (3, 6, 2 * RING - 2, 5, 8);
        let tk = offset + tq;
        for dtype in [Dtype::BF16, Dtype::F16] {
            let run = |dev, wrap| {
                let q = rows(dev, h, tq, d, 1).try_astype(dtype).unwrap();
                let kv = |seed, head, special| {
                    let base = rows(dev, hkv, tk, d, seed);
                    let mut vals = base.to_vec().unwrap();
                    vals[(head * tk + 2 * RING) * d] = special;
                    let a = Array::from_slice(&vals, &[1, hkv, tk, d], dev).unwrap().try_astype(dtype).unwrap();
                    let view = if wrap { pack(&a, tk, RING) } else { a };
                    // Preserve gaps between the contiguous per-head planes.
                    Array::try_concatenate(&[&view, &view.try_slice(2, 0, 1).unwrap()], 2).unwrap()
                        .try_slice(2, 0, view.shape()[2]).unwrap()
                };
                let (k, v) = (kv(2, 0usize, f32::NAN), kv(3, 1usize, f32::INFINITY));
                let rt = rows(dev, h, tq, EXTENT + 1, 4);
                build_rel_sink_attention(&q, &k, &v, &rt, tk, offset as u32, WINDOW, EXTENT, false,
                    if wrap { RING as u32 } else { 0 }).unwrap().to_bits().unwrap()
            };
            let flat = run(Device::Gpu, false);
            assert_eq!(flat, run(Device::Cpu, false));
            assert_eq!(flat, run(Device::Gpu, true));
            assert_eq!(flat, run(Device::Cpu, true));
        }
    }

    fn check_exact_ring_parity(
        (ring, window, first_row, tq, hkv, d): (usize, usize, usize, usize, usize, usize),
        (q_dt, kv_dt): (Dtype, Dtype),
        (nan_row, inf_row): (usize, usize),
    ) {
        let dev = Device::Gpu;
        let h = 2 * hkv;
        let offset = first_row + window - 1;
        let tk = offset + tq;
        let q = rows(dev, h, tq, d, 1).try_astype(q_dt).unwrap();
        let k = rows(dev, hkv, tk, d, 2).try_astype(kv_dt).unwrap();
        let mut v = rows(dev, hkv, tk, d, 3).to_vec().unwrap();
        v[nan_row * d] = f32::NAN;
        v[inf_row * d + 1] = f32::INFINITY;
        let v = Array::from_slice(&v, &[1, hkv, tk, d], dev).unwrap().try_astype(kv_dt).unwrap();
        let rt = rows(dev, h, tq, EXTENT + 1, 4);
        let run = |dev, k: &Array, v: &Array, ring| {
            build_rel_sink_attention(
                &q.on(dev), &k.on(dev), &v.on(dev), &rt.on(dev),
                tk, offset as u32, window as u32, EXTENT, false, ring,
            ).unwrap().to_bits().unwrap()
        };

        let flat_cpu = run(Device::Cpu, &k, &v, 0);
        assert!(q_dt.load(flat_cpu[0]).is_nan());
        assert_eq!(flat_cpu[1], q_dt.store(f32::INFINITY));
        let wrapped_k = pack(&k, tk, ring);
        let wrapped_v = pack(&v, tk, ring);
        let case = format!("ring={ring} window={window} first_row={first_row} tq={tq} hkv={hkv} d={d} Q={q_dt:?} KV={kv_dt:?}");
        assert_eq!(run(dev, &k, &v, 0), flat_cpu, "flat GPU {case}");
        assert_eq!(run(dev, &wrapped_k, &wrapped_v, ring as u32), flat_cpu, "wrapped GPU {case}");
        assert_eq!(
            run(Device::Cpu, &wrapped_k, &wrapped_v, ring as u32), flat_cpu, "wrapped CPU {case}",
        );
    }

    #[test]
    fn rel_sink_exact_ring_seams_gpu_cpu_flat_bitwise() {
        // Ring 128 starts at row 60. Successive queries cross in the tail (after 68 keys),
        // at a tile boundary (after 64 keys), and inside both 8- and 16-row batches.
        // Ring 7 and 16 fit in the tail and start two rows before the seam.
        for shape @ (_, window, first_row, _, _, _) in [
            (128, 73, 60, 16, 1, 19),  // scores_k32 and PV gc_cur == 1
            (128, 73, 60, 56, 5, 33),  // scores and PV gc_cur == 2 (280 query groups)
            (128, 73, 60, 56, 5, 129), // scores and wide PV gc_cur == 2
            (7, 7, 5, 1, 1, 19),
            (7, 7, 5, 1, 256, 33),
            (7, 7, 5, 1, 256, 129),
            (16, 16, 14, 1, 1, 19),
            (16, 16, 14, 1, 256, 33),
            (16, 16, 14, 1, 256, 129),
        ] {
            let offset = first_row + window - 1;
            check_exact_ring_parity(shape, (Dtype::F32, Dtype::F32), (offset, offset));
        }
    }

    #[test]
    fn rel_sink_exact_pv_contiguous_segments_gpu_cpu_flat_bitwise() {
        for (hkv, d) in [
            (1, 128),  // PV gc_cur == 1
            (52, 33),  // 260 query groups, PV gc_cur == 2
            (52, 129), // 260 query groups, wide PV gc_cur == 2
        ] {
            for dtypes in [
                (Dtype::F32, Dtype::F32),
                (Dtype::BF16, Dtype::BF16),
                (Dtype::F32, Dtype::BF16),
            ] {
                // At least 32 rows and a tail on each side of the seam for all five queries.
                check_exact_ring_parity((RING, 100, 83, 5, hkv, d), dtypes, (RING - 1, RING));
                // The logical window starts after wrap and its physical rows are contiguous.
                check_exact_ring_parity((RING, 73, 130, 5, hkv, d), dtypes, (138, 139));
            }
        }
    }

    #[test]
    fn rel_sink_exact_full_tile_ring_seams_gpu_cpu_flat_bitwise() {
        for (hkv, d) in [(1, 33), (52, 33), (52, 129)] {
            for dtypes in [(Dtype::F32, Dtype::F32), (Dtype::BF16, Dtype::BF16), (Dtype::F32, Dtype::BF16)] {
                for (ring, window, first_row) in [
                    (128, 96, 75), // power-of-2 ring, mid-tile seam (`window % 32 == 0`)
                    (128, 96, 96), // power-of-2 ring, exact 32-boundary seam
                    (100, 64, 75), // non-power-of-2 ring, mid-tile seam (`window % 32 == 0`)
                    (100, 64, 68), // non-power-of-2 ring, exact 32-boundary seam
                ] {
                    check_exact_ring_parity((ring, window, first_row, 5, hkv, d), dtypes, (ring - 1, ring));
                }
            }
        }
    }

    #[test]
    fn rel_sink_same_dtype_cached_backward_matches_flat_across_seam() {
        let (hkv, h, d, tq) = (2, 4, 8, 3);
        let dev = Device::Gpu;
        let q = rows(dev, h, tq, d, 1);
        let rt = rows(dev, h, tq, EXTENT + 1, 2);
        let cotangent = rows(dev, h, tq, d, 3);
        for offset in [RING - tq, RING - 1, 4 * RING + 2] {
            let tk = offset + tq;
            let k = rows(dev, hkv, tk, d, 4);
            let v = rows(dev, hkv, tk, d, 5);
            let run = |wrap: bool| {
                let (k, v) = if wrap { (pack(&k, tk, RING), pack(&v, tk, RING)) } else { (k.clone(), v.clone()) };
                let ring = if wrap && tk > RING { RING as u32 } else { 0 };
                let (_, grads) = crate::grad::vjp(
                    |p| Ok(vec![build_rel_sink_attention(
                        &p[0], &p[1], &p[2], &p[3], tk, offset as u32, WINDOW, EXTENT, false, ring,
                    )?]),
                    &[q.clone(), k, v, rt.clone()],
                    std::slice::from_ref(&cotangent)
                ).unwrap();
                grads
            };
            let flat = run(false);
            let wrapped = run(true);
            for i in 0..4 {
                let expected = if i == 1 || i == 2 { pack(&flat[i], tk, RING) } else { flat[i].clone() };
                assert_eq!(wrapped[i].to_bits().unwrap(), expected.to_bits().unwrap(), "offset={offset} grad={i}");
            }
        }
    }
}
