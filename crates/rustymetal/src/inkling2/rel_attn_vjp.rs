//! Query-row chunked 0-ULP reverse-mode VJP for [`crate::array::Prim::RelSinkAttention`]
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §7, `docs/FP_CONTRACT_INKLING2.md` §2.3).
//!
//! 100% pure-lazy (`crate::eval()` and `alloc::clear_cache()` are never called inside
//! `grad::rule()`), gated on the autodiff `active` set, zero new MSL, and 0-ULP bit-identical
//! (`to_bits()`) to `vjp(unfused_rel_sink_attention)` across all four cotangents (`dQ`, `dK`,
//! `dV`, `d_rel_table`) on both `Device::Gpu` and `Device::Cpu`.

use super::rel_attn::VJP_Q_TILE;
use crate::grad::zeros;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Maximum integer (exclusive) represented exactly in `F32` for lazy visibility-mask arithmetic.
const F32_EXACT_INT_LIMIT: u64 = 1u64 << 24;

fn check_chunk_elems(b: usize, h: usize, sq: usize, w: usize) -> Result<()> {
    let ok = b
        .checked_mul(h)
        .and_then(|v| v.checked_mul(sq))
        .and_then(|v| v.checked_mul(w))
        .is_some_and(|n| n <= u32::MAX as usize);
    if !ok {
        return Err(Error::Unsupported(format!(
            "rel_sink_attention VJP chunk shape {:?} exceeds 2^32-1 elements",
            [b, h, sq, w]
        )));
    }
    Ok(())
}

struct TileSpec {
    q0: usize,
    sq: usize,
    pq_first: u64,
    pq_last: u64,
    w0: usize,
    k_end: usize,
}

/// Query-row chunked 0-ULP VJP for [`crate::array::Prim::RelSinkAttention`].
///
/// The flat K/V stores must have capacity for all `tk` rows.
///
/// `need = [need_q, need_k, need_v, need_rel_table]` gates construction on the autodiff `active`
/// set so inactive inputs return `None` without allocating dead backward subgraphs.
#[allow(clippy::too_many_arguments)]
pub fn rel_sink_attention_vjp(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    g: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: u32,
    need: [bool; 4],
) -> Result<Vec<Option<Array>>> {
    rel_sink_attention_vjp_impl(q, k_store, v_store, rel_table, g, tk, offset, window, extent, need, false)
}

/// Autodiff may pass `allow_ring = true` for a validated `Prim::RelSinkAttention`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rel_sink_attention_vjp_impl(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    rel_table: &Array,
    g: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: u32,
    need: [bool; 4],
    allow_ring: bool,
) -> Result<Vec<Option<Array>>> {
    let shape_err = || {
        Error::InvalidArgument(format!(
            "rel_sink_attention VJP shape mismatch: Q {:?}, K {:?}, V {:?}, rel_table {:?}, g {:?}, tk={tk}, extent={extent}",
            q.shape(),
            k_store.shape(),
            v_store.shape(),
            rel_table.shape(),
            g.shape()
        ))
    };
    let (&[b, h, tq, d], &[bk, hkv, cap, dk]) = (q.shape(), k_store.shape()) else {
        return Err(shape_err());
    };
    let ext = extent as usize;
    let Some(rt_w) = ext.checked_add(1) else {
        return Err(shape_err());
    };
    let dev = q.device();
    let dt = q.dtype();
    if bk != b
        || dk != d
        || (!allow_ring && cap < tk)
        || v_store.shape() != [b, hkv, cap, d]
        || rel_table.shape() != [b, h, tq, rt_w]
        || g.shape() != [b, h, tq, d]
        || h == 0
        || hkv == 0
        || !h.is_multiple_of(hkv)
        || d == 0
        || ext == 0
        || k_store.device() != dev
        || v_store.device() != dev
        || rel_table.device() != dev
        || g.device() != dev
        || !dt.is_float()
        || k_store.dtype() != dt
        || v_store.dtype() != dt
        || g.dtype() != dt
        || rel_table.dtype() != Dtype::F32
    {
        return Err(shape_err());
    }

    let [need_q, need_k, need_v, need_rt] = need;
    if !need_q && !need_k && !need_v && !need_rt {
        return Ok(vec![None; 4]);
    }
    if tq == 0 || b == 0 {
        return Ok(vec![
            if need_q { Some(zeros(q.shape(), dt, dev)?) } else { None },
            if need_k { Some(zeros(k_store.shape(), dt, dev)?) } else { None },
            if need_v { Some(zeros(v_store.shape(), dt, dev)?) } else { None },
            if need_rt { Some(zeros(rel_table.shape(), Dtype::F32, dev)?) } else { None },
        ]);
    }

    if tk > cap {
        let first = tk - cap;
        if cap == 0 || window == 0 || (offset as usize + 1).saturating_sub(window as usize) < first {
            return Err(shape_err());
        }
        let seam = first % cap;
        let rotate = |a: &Array, seam: usize| -> Result<Array> {
            if seam == 0 {
                return Ok(a.clone());
            }
            Array::try_concatenate(&[&a.try_slice(2, seam, cap)?, &a.try_slice(2, 0, seam)?], 2)
        };
        // Keep key columns aligned to the flat 256-lane reduction. The padded rows
        // were evicted and are outside every VJP tile's visible window.
        let pad = first & 255;
        let linearize = |a: &Array| -> Result<Array> {
            let a = rotate(a, seam)?;
            if pad == 0 { return Ok(a); }
            Array::try_concatenate(&[&zeros(&[b, hkv, pad, d], dt, dev)?, &a], 2)
        };
        let mut grads = rel_sink_attention_vjp(
            q, &linearize(k_store)?, &linearize(v_store)?, rel_table, g,
            cap + pad, offset - (first - pad) as u32, window, extent, need,
        )?;
        for grad in grads[1..3].iter_mut().flatten() {
            *grad = rotate(&grad.try_slice(2, pad, cap + pad)?, (cap - seam) % cap)?;
        }
        return Ok(grads);
    }

    // Upfront atomic tile geometry & overflow / F32 exact-integer validation.
    let num_tiles = tq.div_ceil(VJP_Q_TILE);
    let off = u64::from(offset);
    let win = u64::from(window);
    let ext_u64 = u64::from(extent);
    let tk_u64 = tk as u64;
    let mut tiles = Vec::with_capacity(num_tiles);
    for t in 0..num_tiles {
        let q0 = t * VJP_Q_TILE;
        let sq = (tq - q0).min(VJP_Q_TILE);
        let pq_first = off.checked_add(q0 as u64).ok_or_else(|| {
            Error::Unsupported(format!(
                "rel_sink_attention VJP position range {} exceeds exact f32 integer limit 2^24",
                u64::MAX
            ))
        })?;
        let pq_last = pq_first.checked_add((sq - 1) as u64).ok_or_else(|| {
            Error::Unsupported(format!(
                "rel_sink_attention VJP position range {} exceeds exact f32 integer limit 2^24",
                u64::MAX
            ))
        })?;
        check_chunk_elems(b, h, sq, rt_w)?;
        // 256-aligned `w0` keeps column `1 + (pk - w0)` congruent to `1 + pk (mod 256)`.
        let w0_u64 = if win > 0 {
            pq_first.saturating_add(1).saturating_sub(win) & !255u64
        } else {
            0
        };
        let k_end_u64 = pq_last.saturating_add(1).min(tk_u64);
        if tk == 0 || w0_u64 >= k_end_u64 {
            tiles.push(TileSpec { q0, sq, pq_first, pq_last, w0: 0, k_end: 0 });
            continue;
        }
        let w0 = usize::try_from(w0_u64).map_err(|_| shape_err())?;
        let k_end = usize::try_from(k_end_u64).map_err(|_| shape_err())?;
        let sub_tk = k_end - w0;
        let sub_tk_plus_1 = sub_tk.checked_add(1).ok_or_else(|| {
            Error::Unsupported(format!(
                "rel_sink_attention VJP chunk shape {:?} exceeds 2^32-1 elements",
                [b, h, sq, usize::MAX]
            ))
        })?;
        kernels::row_len(sub_tk_plus_1)?;
        check_chunk_elems(b, h, sq, sub_tk_plus_1)?;
        let base = pq_first - w0_u64;
        let range = base
            .saturating_add(sq as u64)
            .max(sub_tk as u64)
            .max(win)
            .max(ext_u64);
        if range >= F32_EXACT_INT_LIMIT {
            return Err(Error::Unsupported(format!(
                "rel_sink_attention VJP position range {range} exceeds exact f32 integer limit 2^24"
            )));
        }
        tiles.push(TileSpec { q0, sq, pq_first, pq_last, w0, k_end });
    }

    let gq = h / hkv;
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?;
    let zero_f32 = Array::scalar(0.0, dev)?;
    let neg_inf_f32 = Array::scalar(f32::NEG_INFINITY, dev)?;
    let zero_dt = crate::grad::constant(0.0, dt, dev)?;
    let zero_sink_1 = Array::from_slice(&[0.0f32], &[1], dev)?;
    let ext_u32_scalar = Array::from_indices(&[extent], &[1, 1, 1, 1], dev)?;
    let ext_f32 = Array::scalar(ext as f32, dev)?;
    let win_f32 = if win > 0 { Some(Array::scalar(win as f32, dev)?) } else { None };
    let j_cols_f32 = if need_rt {
        let js: Vec<f32> = (0..ext).map(|j| j as f32).collect();
        Some(Array::from_slice(&js, &[1, 1, 1, ext], dev)?)
    } else {
        None
    };
    let zeros_kv = if need_k || need_v {
        Some(zeros(&[b, hkv, cap, d], dt, dev)?)
    } else {
        None
    };

    let mut dq_rev: Vec<Array> = if need_q { Vec::with_capacity(num_tiles) } else { Vec::new() };
    let mut drt_rev: Vec<Array> = if need_rt { Vec::with_capacity(num_tiles) } else { Vec::new() };
    let mut acc_k: Option<Array> = None;
    let mut acc_v: Option<Array> = None;
    let mut prev_gate: Option<Array> = None;

    // Descending tile order matches `grad::backward`'s reverse-DFS accumulation order over
    // `unfused_rel_sink_attention`, keeping `dK`/`dV` 0-ULP bit-identical in activation `dt`.
    for t in (0..num_tiles).rev() {
        let tile = &tiles[t];
        if tile.k_end == 0 {
            if need_q {
                dq_rev.push(zeros(&[b, h, tile.sq, d], dt, dev)?);
            }
            if need_rt {
                drt_rev.push(zeros(&[b, h, tile.sq, rt_w], Dtype::F32, dev)?);
            }
            continue;
        }

        let sub_tk = tile.k_end - tile.w0;
        let base = (tile.pq_first - tile.w0 as u64) as usize;

        // Lazy `[1, 1, 1, sq, sub_tk]` F32 visibility mask from chunk-local relative offsets.
        let row_vals: Vec<f32> = (0..tile.sq).map(|qi| (base + qi) as f32).collect();
        let col_vals: Vec<f32> = (0..sub_tk).map(|l| l as f32).collect();
        let rows_f32 = Array::from_slice(&row_vals, &[1, 1, tile.sq, 1], dev)?;
        let cols_f32 = Array::from_slice(&col_vals, &[1, 1, 1, sub_tk], dev)?;
        let dist4 = rows_f32.try_binary(&cols_f32, BinaryOp::Sub)?;
        let dist5 = dist4.try_reshape(&[1, 1, 1, tile.sq, sub_tk])?;
        let causal = dist5.try_compare(&zero_f32, CompareOp::Ge)?;
        let m_arr = if let Some(wf) = &win_f32 {
            let within = dist5.try_compare(wf, CompareOp::Lt)?;
            let both = Array::try_where(&within, &zero_f32, &neg_inf_f32)?;
            Array::try_where(&causal, &both, &neg_inf_f32)?
        } else {
            Array::try_where(&causal, &zero_f32, &neg_inf_f32)?
        };

        // Relative-position bucket indices `[b, h, sq, sub_tk]` U32. Prefix columns where
        // `pq_first - pk >= ext` are identically `extent` and broadcast from a 4-byte scalar.
        let left_ext = if tile.pq_first >= (tile.w0 as u64).saturating_add(ext_u64) {
            ((tile.pq_first - tile.w0 as u64 - ext_u64).saturating_add(1) as usize).min(sub_tk)
        } else {
            0
        };
        let b_arr = if left_ext == sub_tk {
            ext_u32_scalar.try_broadcast_to(&[b, h, tile.sq, sub_tk])?
        } else {
            let mid = sub_tk - left_ext;
            let mut mid_buckets = vec![0u32; tile.sq * mid];
            for qi in 0..tile.sq {
                let pq = tile.pq_first + qi as u64;
                for ml in 0..mid {
                    let pk = (tile.w0 + left_ext + ml) as u64;
                    mid_buckets[qi * mid + ml] = if pk <= pq {
                        (pq - pk).min(ext_u64) as u32
                    } else {
                        extent
                    };
                }
            }
            let mid_arr = Array::from_indices(&mid_buckets, &[1, 1, tile.sq, mid], dev)?;
            let base_b = if left_ext == 0 {
                mid_arr
            } else {
                let left_arr = ext_u32_scalar.try_broadcast_to(&[1, 1, tile.sq, left_ext])?;
                Array::try_concatenate(&[&left_arr, &mid_arr], -1)?
            };
            base_b.try_broadcast_to(&[b, h, tile.sq, sub_tk])?
        };

        // Compute `rel_b` outside inner `grad::vjp` so `Prim::GatherLast` VJP is never invoked.
        let q_c = q.try_slice(2, tile.q0, tile.q0 + tile.sq)?;
        let k_c = k_store.try_slice(2, tile.w0, tile.k_end)?;
        let v_c = v_store.try_slice(2, tile.w0, tile.k_end)?;
        let rt_sub = rel_table.try_slice(2, tile.q0, tile.q0 + tile.sq)?;
        let rel_b = rt_sub
            .try_gather_last(&b_arr)?
            .try_reshape(&[b, hkv, gq, tile.sq, sub_tk])?;
        let g_c = g.try_slice(2, tile.q0, tile.q0 + tile.sq)?;

        // Thread previous tile's co-scheduling gate through the `0.0_f32` sink scalar (pure bit
        // movement via `Concat` + `Slice`) so `eval/order.rs::depth_first` completes and releases
        // all consumers of tile `t + 1`'s `probs`/`dS` before entering tile `t`.
        let sink_scalar = if let Some(gate) = prev_gate.take() {
            Array::try_concatenate(&[&zero_sink_1, &gate], 0)?.try_slice(0, 0, 1)?
        } else {
            zero_sink_1.clone()
        };

        let (_, gs) = crate::grad::vjp(
            |p| {
                let q5 = p[0].try_reshape(&[b, hkv, gq, tile.sq, d])?;
                let k5t = p[1]
                    .try_reshape(&[b, hkv, 1, sub_tk, d])?
                    .try_transpose(&[0, 1, 2, 4, 3])?;
                let v5 = p[2].try_reshape(&[b, hkv, 1, sub_tk, d])?;
                let qk = q5
                    .try_matmul(&k5t)?
                    .try_astype(Dtype::F32)?
                    .try_binary(&scale, BinaryOp::Mul)?;
                let scores = qk
                    .try_binary(&p[3], BinaryOp::Add)?
                    .try_binary(&p[4], BinaryOp::Add)?;
                let sink_col = p[5].try_broadcast_to(&[b, hkv, gq, tile.sq, 1])?;
                let scores_with_sink = Array::try_concatenate(&[&sink_col, &scores], -1)?;
                let probs = scores_with_sink
                    .try_softmax(-1)?
                    .try_slice(-1, 1, sub_tk + 1)?
                    .try_astype(dt)?;
                let out = probs.try_matmul(&v5)?.try_reshape(&[b, h, tile.sq, d])?;
                Ok(vec![out])
            },
            &[q_c, k_c, v_c, rel_b, m_arr, sink_scalar],
            std::slice::from_ref(&g_c),
        )?;

        let dq_t = if need_q {
            let x = gs[0].try_binary(&zero_dt, BinaryOp::Add)?;
            dq_rev.push(x.clone());
            Some(x)
        } else {
            None
        };

        let drt_t = if need_rt {
            let d_scores = gs[3].try_reshape(&[b, h, tile.sq, sub_tk])?;
            // Unique buckets `0..ext`: `l = (base + qi) - j` hits at most one column in `0..sub_tk`.
            let mut inv_idx_vec = vec![0u32; tile.sq * ext];
            let max_l = (sub_tk - 1) as i64;
            for qi in 0..tile.sq {
                let bi = (base + qi) as i64;
                for j in 0..ext {
                    inv_idx_vec[qi * ext + j] = (bi - j as i64).clamp(0, max_l) as u32;
                }
            }
            let inv_idx = Array::from_indices(&inv_idx_vec, &[1, 1, tile.sq, ext], dev)?
                .try_broadcast_to(&[b, h, tile.sq, ext])?;
            let gathered = d_scores.try_gather_last(&inv_idx)?;
            let j_cols = j_cols_f32
                .as_ref()
                .ok_or_else(|| Error::Internal("missing j_cols_f32".into()))?;
            let l_f32 = rows_f32.try_binary(j_cols, BinaryOp::Sub)?;
            let ge0 = l_f32.try_compare(&zero_f32, CompareOp::Ge)?;
            let lt_sub = l_f32.try_compare(&Array::scalar(sub_tk as f32, dev)?, CompareOp::Lt)?;
            let valid_vals = Array::try_where(&lt_sub, &gathered, &zero_f32)?;
            let d_rt_unique = Array::try_where(&ge0, &valid_vals, &zero_f32)?
                .try_binary(&zero_f32, BinaryOp::Add)?;

            // Clamped bucket `ext`: keep full `sub_tk` row width so `reference::reduce::tree`
            // matches legacy `Prim::GatherLast` VJP 0-ULP; fast-path `+0.0` when unreachable.
            let d_rt_ext = if (win > 0 && win <= ext_u64)
                || tile.pq_last < ext_u64.saturating_add(tile.w0 as u64)
            {
                zeros(&[b, h, tile.sq, 1], Dtype::F32, dev)?
            } else {
                let ge_ext = dist4.try_compare(&ext_f32, CompareOp::Ge)?;
                let lt_zero = dist4.try_compare(&zero_f32, CompareOp::Lt)?;
                let fut_or_zero = Array::try_where(&lt_zero, &d_scores, &zero_f32)?;
                let masked_ext = Array::try_where(&ge_ext, &d_scores, &fut_or_zero)?;
                masked_ext
                    .try_sum_axes(&[-1], true)?
                    .try_binary(&zero_f32, BinaryOp::Add)?
            };
            let piece = Array::try_concatenate(&[&d_rt_unique, &d_rt_ext], -1)?;
            drt_rev.push(piece.clone());
            Some(piece)
        } else {
            None
        };

        if need_k {
            let zkv = zeros_kv.as_ref().ok_or_else(|| Error::Internal("missing zeros_kv".into()))?;
            let padded = Array::try_write_slice(zkv, &gs[1], 2, tile.w0)?;
            acc_k = Some(match acc_k.take() {
                Some(prev) => prev.try_binary(&padded, BinaryOp::Add)?,
                None => padded,
            });
        }
        if need_v {
            let zkv = zeros_kv.as_ref().ok_or_else(|| Error::Internal("missing zeros_kv".into()))?;
            let padded = Array::try_write_slice(zkv, &gs[2], 2, tile.w0)?;
            acc_v = Some(match acc_v.take() {
                Some(prev) => prev.try_binary(&padded, BinaryOp::Add)?,
                None => padded,
            });
        }

        if t > 0 {
            let first_f32 = |a: &Array| -> Result<Array> {
                a.try_reshape(&[a.size()])?.try_slice(0, 0, 1)?.try_astype(Dtype::F32)
            };
            let mut gate_parts: Vec<Array> = Vec::with_capacity(4);
            if let Some(ref x) = dq_t {
                gate_parts.push(first_f32(x)?);
            }
            if let Some(ref x) = drt_t {
                gate_parts.push(first_f32(x)?);
            }
            if let Some(ref x) = acc_k {
                gate_parts.push(first_f32(x)?);
            }
            if let Some(ref x) = acc_v {
                gate_parts.push(first_f32(x)?);
            }
            if !gate_parts.is_empty() {
                let refs: Vec<&Array> = gate_parts.iter().collect();
                prev_gate = Some(Array::try_concatenate(&refs, 0)?);
            }
        }
    }

    let dq = if need_q {
        dq_rev.reverse();
        let out = if dq_rev.len() == 1 {
            dq_rev.swap_remove(0)
        } else {
            let refs: Vec<&Array> = dq_rev.iter().collect();
            Array::try_concatenate(&refs, 2)?
        };
        Some(out)
    } else {
        None
    };
    let dk = if need_k {
        Some(match acc_k {
            Some(a) => a,
            None => zeros(&[b, hkv, cap, d], dt, dev)?,
        })
    } else {
        None
    };
    let dv = if need_v {
        Some(match acc_v {
            Some(a) => a,
            None => zeros(&[b, hkv, cap, d], dt, dev)?,
        })
    } else {
        None
    };
    let drt = if need_rt {
        drt_rev.reverse();
        let out = if drt_rev.len() == 1 {
            drt_rev.swap_remove(0)
        } else {
            let refs: Vec<&Array> = drt_rev.iter().collect();
            Array::try_concatenate(&refs, 2)?
        };
        Some(out)
    } else {
        None
    };

    Ok(vec![dq, dk, dv, drt])
}
