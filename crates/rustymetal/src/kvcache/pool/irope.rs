#![forbid(unsafe_code)]
//! Per-slot disjoint chunked local iRoPE storage and transactional staging for
//! [`super::PagedKvPool`] / [`super::PagedSeq`] (Llama 4).
//!
//! Disjoint chunks `[ch * C .. (ch + 1) * C)` never cross seams (`docs/FP_CONTRACT_LLAMA4.md` §1.2),
//! so each slot retains ONLY its currently open partial chunk `[chunk_start .. len)` (`<= C` rows,
//! dropping to `None` / `0 B` at `len == 0` and every exact chunk seam `len % C == 0`), handles
//! arbitrary multi-seam spans `m > C`, and never conflates with [`super::swa::SwaRingSlot`]:
//! - Zero new Metal kernels: reuses `AttnImpl::Exact`, `Array::try_fast_flash_attention`, and
//!   `Array::try_fast_flash_decode_batch` (`ring = 0`).
//! - In-place `Prim::WriteSlice` donation when the slot exclusively owns its open chunk and stays
//!   within the same open chunk (`cur.chunk_start == pend.chunk_start`), with immutable rollback on
//!   `eval()` failure via [`super::swa::SwaPre`].

use super::super::{KV_GROWTH_STEP, KV_MIN_CAPACITY, store};
use super::batch::PagedBatchWriteTx;
use super::geom::PagedPoolGeometry;
use super::swa::SwaPre;
use super::PagedSeq;
use crate::array::{Array, Prim};
use crate::{AttnImpl, AttnMask, Device, Dtype, Error, Result};

/// Pinned refusal string when a truncate target falls inside a closed Llama 4 iRoPE chunk.
pub(crate) const ERR_IROPE_REWIND_PAST_CHUNK: &str =
    "prefix rewind target precedes retained Llama 4 iRoPE chunk";

/// Pinned refusal string when attempting a non-seam intermediate fork on a Llama 4 iRoPE [`PagedSeq`].
pub(crate) const ERR_IROPE_FORK: &str =
    "paged_kv: cannot fork Llama 4 chunked iRoPE PagedSeq to non-chunk-boundary intermediate prefix";

/// Pinned refusal string when calling single-sequence `begin_append` on a chunked iRoPE pool.
pub(crate) const ERR_IROPE_BEGIN_APPEND: &str =
    "paged_kv: chunked iRoPE pool writes require forward_batch_tokens_paged";

/// Pinned refusal string when calling `forward_batch_tokens_paged` on a chunked iRoPE model with
/// a pool not constructed via `PagedKvPool::for_model`.
pub(crate) const ERR_IROPE_WRONG_POOL: &str =
    "forward_batch_tokens_paged: Llama 4 chunked iRoPE model requires a pool constructed via PagedKvPool::for_model";

/// Per-layer disjoint chunked iRoPE descriptor (populated for Llama 4 chunked RoPE layers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IropeLayerSpec {
    pub model_layer: usize,
    pub chunk_size: usize,
    pub hkv: usize,
    pub head_dim: usize,
}

/// Per-layer open partial iRoPE chunk owned by a [`PagedSeq`].
///
/// Retains ONLY the currently open partial chunk `[chunk_start .. len)` (`rows <= chunk_size`);
/// `k = None, v = None` at `len == 0` and every exact chunk seam `len % chunk_size == 0` (`0 B`).
#[derive(Clone, Debug)]
pub struct IropeChunkSlot {
    pub model_layer: usize,
    pub chunk_size: usize,
    pub hkv: usize,
    pub head_dim: usize,
    pub chunk_start: usize,
    pub(crate) k: Option<Array>,
    pub(crate) v: Option<Array>,
}

impl IropeChunkSlot {
    pub(crate) fn empty(spec: &IropeLayerSpec) -> Self {
        Self {
            model_layer: spec.model_layer,
            chunk_size: spec.chunk_size,
            hkv: spec.hkv,
            head_dim: spec.head_dim,
            chunk_start: 0,
            k: None,
            v: None,
        }
    }

    pub fn stores(&self) -> Option<(&Array, &Array)> {
        Some((self.k.as_ref()?, self.v.as_ref()?))
    }

    pub fn is_empty(&self) -> bool {
        self.k.is_none() && self.v.is_none()
    }

    pub(crate) fn clear(&mut self, chunk_start: usize) {
        self.chunk_start = chunk_start;
        self.k = None;
        self.v = None;
    }

    /// Bucketed backing bytes currently retained by this open chunk (`0` at seams / empty).
    pub fn retained_bytes(&self) -> usize {
        let side = |a: &Option<Array>| {
            a.as_ref().map_or(0, |arr| crate::alloc::bucket(arr.size().saturating_mul(arr.dtype().size())))
        };
        side(&self.k).saturating_add(side(&self.v))
    }
}

/// Check whether `truncate(target)` is valid on chunked iRoPE slots at committed length `len`.
///
/// Allowed iff `target == 0`, `target == len`, `target % C == 0` (exact chunk seam), or
/// within the currently open chunk (`len % C != 0 && target / C == len / C`).
pub(crate) fn irope_check_truncate(
    slots: &[IropeChunkSlot],
    len: usize,
    target: usize,
) -> Result<()> {
    if target == 0 || target == len {
        return Ok(());
    }
    for slot in slots {
        let c = slot.chunk_size;
        if c == 0 {
            continue;
        }
        let at_seam = target.is_multiple_of(c);
        let in_open_chunk = !len.is_multiple_of(c) && (target / c) == (len / c);
        if !at_seam && !in_open_chunk {
            return Err(Error::Unsupported(ERR_IROPE_REWIND_PAST_CHUNK.into()));
        }
    }
    Ok(())
}

/// Check whether `fork_prefix(target)` is valid on chunked iRoPE slots at committed length `len`.
///
/// Allowed iff `target == 0`, `target == len`, or `target % C == 0` (exact chunk seam -> `0 B`).
pub(crate) fn irope_check_fork(
    slots: &[IropeChunkSlot],
    len: usize,
    target: usize,
) -> Result<()> {
    if target == 0 || target == len {
        return Ok(());
    }
    for slot in slots {
        let c = slot.chunk_size;
        if c > 0 && !target.is_multiple_of(c) {
            return Err(Error::Unsupported(ERR_IROPE_FORK.into()));
        }
    }
    Ok(())
}

/// Growth capacity for an open iRoPE chunk, strictly capped at `chunk_size`.
pub(crate) fn irope_rows_at(local_len: usize, chunk_size: usize) -> usize {
    let grow = if local_len <= KV_GROWTH_STEP {
        local_len.next_power_of_two().max(KV_MIN_CAPACITY)
    } else {
        local_len.div_ceil(KV_GROWTH_STEP).saturating_mul(KV_GROWTH_STEP)
    };
    grow.min(chunk_size)
}

fn make_fresh_chunk_buf(src: &Array, chunk_size: usize) -> Result<Array> {
    let local_len = src.shape()[2];
    let target = irope_rows_at(local_len, chunk_size);
    if target == local_len {
        // Always allocate an independent buffer (never `try_contiguous`, which no-ops on a
        // row-major `Hkv == 1` slice view and would retain the full prefill backing allocation).
        return Array::op(Prim::Copy, src.dtype(), src.shape().to_vec(), src.device(), vec![src.clone()]);
    }
    let sh = src.shape();
    let zero = Array::scalar(0.0, src.device())?.try_astype(src.dtype())?;
    let pad = zero.try_broadcast_to(&[sh[0], sh[1], target - local_len, sh[3]])?;
    Array::try_concatenate(&[src, &pad], 2)
}

/// Append `new_rows` (`[1, hkv, m, d]` in `store_dt`) at `old_local` inside an already-open chunk
/// (`0 < old_local < new_local < chunk_size`). Uses `Prim::WriteSlice` when `prev` already has
/// enough rows (enabling in-place GPU donation when exclusively owned), else allocates a grown buffer.
pub(crate) fn append_same_open_chunk(
    prev: &Array,
    old_local: usize,
    new_rows: &Array,
    new_local: usize,
    chunk_size: usize,
) -> Result<Array> {
    let target = irope_rows_at(new_local, chunk_size);
    if prev.shape()[2] >= new_local {
        return Array::try_write_slice(prev, new_rows, 2, old_local);
    }
    let sh = new_rows.shape();
    let mut parts = Vec::with_capacity(3);
    if old_local > 0 {
        parts.push(prev.try_slice(2, 0, old_local)?);
    }
    parts.push(new_rows.clone());
    if target > new_local {
        let zero = Array::scalar(0.0, new_rows.device())?.try_astype(new_rows.dtype())?;
        parts.push(zero.try_broadcast_to(&[sh[0], sh[1], target - new_local, sh[3]])?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 2)
}

/// Append `k`/`v` (`[1, hkv, m, d]`) for a single non-seam-crossing, non-seam-closing slot
/// (used by the Fast GPU `try_fast_flash_decode_batch` path) and return `(kb, vb, chunk_start, local_end)`.
pub(crate) fn irope_append_staying_open(
    slot: &IropeChunkSlot,
    offset: usize,
    store_dt: Dtype,
    k: &Array,
    v: &Array,
) -> Result<(Array, Array, usize, usize)> {
    let &[kb, kh, m, kd] = k.shape() else {
        return Err(Error::InvalidArgument(format!("irope_append: k {:?} not 4-D", k.shape())));
    };
    if kb != 1 || kh != slot.hkv || kd != slot.head_dim || m == 0 || v.shape() != k.shape() {
        return Err(Error::InvalidArgument("irope_append: k/v shape mismatch".into()));
    }
    let c = slot.chunk_size;
    let need = offset
        .checked_add(m)
        .ok_or_else(|| Error::InvalidArgument("irope_append: token length overflow".into()))?;
    let first_c = offset / c;
    let last_c = (need - 1) / c;
    if first_c != last_c || need.is_multiple_of(c) {
        return Err(Error::Internal("irope_append_staying_open called on seam-crossing or seam-closing step".into()));
    }
    let c_start = first_c * c;
    let old_local = offset % c;
    let new_local = need % c;
    let kn = if k.dtype() != store_dt { k.try_astype(store_dt)? } else { k.clone() };
    let vn = if v.dtype() != store_dt { v.try_astype(store_dt)? } else { v.clone() };
    if old_local > 0 {
        if slot.chunk_start != c_start {
            return Err(Error::Internal(format!(
                "irope_append: slot chunk_start {} != expected {c_start}",
                slot.chunk_start
            )));
        }
        let (pk, pv) = slot
            .stores()
            .ok_or_else(|| Error::Internal("irope_append: missing open chunk buffers".into()))?;
        let kb = append_same_open_chunk(pk, old_local, &kn, new_local, c)?;
        let vb = append_same_open_chunk(pv, old_local, &vn, new_local, c)?;
        Ok((kb, vb, c_start, new_local))
    } else {
        let kb = make_fresh_chunk_buf(&kn, c)?;
        let vb = make_fresh_chunk_buf(&vn, c)?;
        Ok((kb, vb, c_start, new_local))
    }
}

/// Output of attending and staging one slot on one Llama 4 chunked iRoPE layer.
pub(crate) struct IropeSlotStep {
    pub out: Array,
    pub chunk_start: usize,
    pub k: Option<Array>,
    pub v: Option<Array>,
}

/// Attend `q` (`[1, H, m, D]`) over disjoint chunked iRoPE history + new `(k, v)` (`[1, Hkv, m, D]`),
/// matching `llama4.rs:104-150,361-386` at `0-ULP` in `Exact` mode (and Fast GPU `try_fast_flash_attention`),
/// and return the attention output plus the staged open chunk `(chunk_start, k, v)` (`None` at seams).
#[allow(clippy::too_many_arguments)]
pub(crate) fn irope_attend_and_stage_slot(
    slot: &IropeChunkSlot,
    offset: usize,
    store_dt: Dtype,
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    fast: bool,
) -> Result<IropeSlotStep> {
    let &[qb, _qh, m, d] = q.shape() else {
        return Err(Error::InvalidArgument(format!("irope_attend: q {:?} not 4-D", q.shape())));
    };
    let &[kb_sh, kh, km, kd] = k.shape() else {
        return Err(Error::InvalidArgument(format!("irope_attend: k {:?} not 4-D", k.shape())));
    };
    if qb != 1 || kb_sh != 1 || m == 0 || km != m || kh != slot.hkv || kd != slot.head_dim || d != slot.head_dim || v.shape() != k.shape() {
        return Err(Error::InvalidArgument("irope_attend: q/k/v shape mismatch".into()));
    }
    let c = slot.chunk_size;
    if c == 0 {
        return Err(Error::Internal("irope_attend called with chunk_size == 0".into()));
    }
    let need = offset
        .checked_add(m)
        .ok_or_else(|| Error::InvalidArgument("irope_attend: token length overflow".into()))?;
    let dt = q.dtype();
    let kn = if k.dtype() != store_dt { k.try_astype(store_dt)? } else { k.clone() };
    let vn = if v.dtype() != store_dt { v.try_astype(store_dt)? } else { v.clone() };

    let first_c = offset / c;
    let last_c = (need - 1) / c;
    let old_local = offset % c;

    let attend_piece = |q_sub: &Array, ks: Array, vs: Array, local_off: u32| -> Result<Array> {
        let tq = q_sub.shape()[2];
        let mask = AttnMask::Causal { offset: local_off, window: 0 };
        if fast {
            crate::eval::fast_attn::check_t1_logical_endpoint(local_off as u64 + tq as u64)?;
        }
        let use_t1 = if need > c {
            fast
                && q_sub.device() == Device::Gpu
                && matches!(d, 64 | 128 | 256 | 512)
                && (crate::eval::params::use_t1_flash_prefill(tq)
                    || crate::eval::params::use_t1_flash_decode(tq, ks.shape()[2], false))
        } else {
            fast
                && q_sub.device() == Device::Gpu
                && matches!(d, 64 | 128 | 256 | 512)
                && (tq >= crate::eval::fast_attn::T1_FLASH_MIN_TQ
                    || tq <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ)
        };
        if use_t1 {
            Array::try_fast_flash_attention(q_sub, &ks, &vs, scale, mask)
        } else {
            let (ku, vu) = if need > c && ks.dtype() != dt {
                (store::widened(&ks, dt)?, store::widened(&vs, dt)?)
            } else {
                (ks, vs)
            };
            AttnImpl::Exact.attend(q_sub, &ku, &vu, scale, mask)
        }
    };

    // Fast path: same open chunk and stays open (need % C > 0).
    if first_c == last_c && old_local > 0 && !need.is_multiple_of(c) {
        let c_start = first_c * c;
        if slot.chunk_start != c_start {
            return Err(Error::Internal(format!(
                "irope_attend: slot chunk_start {} != expected {c_start}",
                slot.chunk_start
            )));
        }
        let (pk, pv) = slot
            .stores()
            .ok_or_else(|| Error::Internal("irope_attend: missing open chunk buffers".into()))?;
        let new_local = need % c;
        let kb = append_same_open_chunk(pk, old_local, &kn, new_local, c)?;
        let vb = append_same_open_chunk(pv, old_local, &vn, new_local, c)?;
        let ks = kb.try_slice(2, 0, new_local)?;
        let vs = vb.try_slice(2, 0, new_local)?;
        let local_off = u32::try_from(old_local)
            .map_err(|_| Error::Unsupported("chunk offset beyond 2^32".into()))?;
        let out = attend_piece(q, ks, vs, local_off)?;
        return Ok(IropeSlotStep {
            out,
            chunk_start: c_start,
            k: Some(kb),
            v: Some(vb),
        });
    }

    // Seam-close, seam-cross, or fresh chunk start.
    let mut parts = Vec::with_capacity(last_c - first_c + 1);
    let mut last_k_sub: Option<Array> = None;
    let mut last_v_sub: Option<Array> = None;

    for ch in first_c..=last_c {
        let c_start = ch * c;
        let c_end = ((ch + 1) * c).min(need);
        let q_lo = c_start.saturating_sub(offset);
        let q_hi = c_end - offset;
        let local_off = u32::try_from(offset + q_lo - c_start)
            .map_err(|_| Error::Unsupported("chunk offset beyond 2^32".into()))?;
        let q_sub = if q_lo == 0 && q_hi == m { q.clone() } else { q.try_slice(2, q_lo, q_hi)? };
        let k_sub = if q_lo == 0 && q_hi == m { kn.clone() } else { kn.try_slice(2, q_lo, q_hi)? };
        let v_sub = if q_lo == 0 && q_hi == m { vn.clone() } else { vn.try_slice(2, q_lo, q_hi)? };

        let (ks, vs) = if ch == first_c && old_local > 0 {
            // Closing piece of a previously open chunk: ephemeral concat so `prev` stays immutable on fault.
            if slot.chunk_start != c_start {
                return Err(Error::Internal(format!(
                    "irope_attend: slot chunk_start {} != expected {c_start}",
                    slot.chunk_start
                )));
            }
            let (pk, pv) = slot
                .stores()
                .ok_or_else(|| Error::Internal("irope_attend: missing open chunk buffers".into()))?;
            let ks = Array::try_concatenate(&[&pk.try_slice(2, 0, old_local)?, &k_sub], 2)?;
            let vs = Array::try_concatenate(&[&pv.try_slice(2, 0, old_local)?, &v_sub], 2)?;
            (ks, vs)
        } else {
            if ch == last_c && !need.is_multiple_of(c) {
                last_k_sub = Some(k_sub.clone());
                last_v_sub = Some(v_sub.clone());
            }
            (k_sub, v_sub)
        };

        parts.push(attend_piece(&q_sub, ks, vs, local_off)?);
    }

    let out = if parts.len() == 1 {
        parts.swap_remove(0)
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 2)?
    };

    if need.is_multiple_of(c) {
        Ok(IropeSlotStep {
            out,
            chunk_start: need,
            k: None,
            v: None,
        })
    } else {
        let lk = last_k_sub.ok_or_else(|| Error::Internal("irope_attend: missing last chunk K slice".into()))?;
        let lv = last_v_sub.ok_or_else(|| Error::Internal("irope_attend: missing last chunk V slice".into()))?;
        Ok(IropeSlotStep {
            out,
            chunk_start: last_c * c,
            k: Some(make_fresh_chunk_buf(&lk, c)?),
            v: Some(make_fresh_chunk_buf(&lv, c)?),
        })
    }
}

/// Attend and stage one Llama 4 chunked iRoPE layer across all `B` slots in `tx`:
/// uses `Array::try_fast_flash_decode_batch` (`ring = 0`) when Fast GPU batched decode applies
/// (no slot crosses or closes a seam), else dispatches `irope_attend_and_stage_slot` per slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn irope_attend_and_stage_layer(
    tx: &mut PagedBatchWriteTx<'_>,
    irope_idx: usize,
    chunk_sz: usize,
    q_all: &Array,
    k_all: &Array,
    v_all: &Array,
    spans: &[(usize, usize, usize)],
    start_lens: &[usize],
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    store_dt: Dtype,
    fast: bool,
) -> Result<Array> {
    let b = spans.len();
    let dev = q_all.device();
    let m_tot = q_all.shape()[2];
    let no_seam_cross_or_close = chunk_sz > 0
        && spans.iter().zip(start_lens).all(|(&(_, _, m), &off)| {
            let need = off + m;
            (off / chunk_sz) == ((need - 1) / chunk_sz) && !need.is_multiple_of(chunk_sz)
        });
    let use_batched_decode = fast
        && dev == Device::Gpu
        && (2..=crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH).contains(&b)
        && matches!(head_dim, 64 | 128 | 256 | 512)
        && spans.iter().all(|&(_, _, m)| m <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ)
        && no_seam_cross_or_close;
    if use_batched_decode {
        crate::alloc::clear_prefill_scratch();
        let mut ks = Vec::with_capacity(b);
        let mut vs = Vec::with_capacity(b);
        let mut meta_u32 = Vec::with_capacity(m_tot * 4);
        let mut max_vis = 0u32;
        for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(start_lens).enumerate() {
            let k_s = k_all.try_slice(2, lo, hi)?;
            let v_s = v_all.try_slice(2, lo, hi)?;
            let irope_slot = tx
                .irope_slot(s, irope_idx)
                .ok_or_else(|| Error::Internal(format!("missing iRoPE chunk slot ({s}, {irope_idx})")))?;
            let (kb, vb, c_start, local_end) =
                irope_append_staying_open(irope_slot, off, store_dt, &k_s, &v_s)?;
            crate::eval::fast_attn::check_t1_logical_endpoint(local_end as u64)?;
            let local_off = off % chunk_sz;
            for q_i in 0..m_s {
                let k_end = (local_off + q_i + 1) as u32;
                max_vis = max_vis.max(k_end);
                meta_u32.extend_from_slice(&[s as u32, 0, 0, k_end]);
            }
            tx.set_irope_layer(s, irope_idx, c_start, Some(kb.clone()), Some(vb.clone()))?;
            ks.push(kb);
            vs.push(vb);
        }
        return Array::try_fast_flash_decode_batch(q_all, &meta_u32, &ks, &vs, scale, max_vis);
    }
    let mut slot_outs = Vec::with_capacity(b);
    for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(start_lens).enumerate() {
        let q_s = q_all.try_slice(2, lo, hi)?;
        let k_s = k_all.try_slice(2, lo, hi)?;
        let v_s = v_all.try_slice(2, lo, hi)?;
        let irope_slot = tx
            .irope_slot(s, irope_idx)
            .ok_or_else(|| Error::Internal(format!("missing iRoPE chunk slot ({s}, {irope_idx})")))?;
        let step = irope_attend_and_stage_slot(
            irope_slot, off, store_dt, &q_s, &k_s, &v_s, scale, fast,
        )?;
        tx.set_irope_layer(s, irope_idx, step.chunk_start, step.k, step.v)?;
        slot_outs.push(
            step.out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[1, m_s, num_heads * head_dim])?,
        );
    }
    if b == 1 {
        Ok(slot_outs.swap_remove(0))
    } else {
        let refs: Vec<&Array> = slot_outs.iter().collect();
        Array::try_concatenate(&refs, 1)
    }
}

fn is_same_shape_write_slice(cur: &Array, pend: &Array) -> bool {
    cur.shape() == pend.shape() && matches!(pend.pending(), Some((Prim::WriteSlice { .. }, _)))
}

/// Transactional per-batch Llama 4 iRoPE open-chunk staging and in-place donation / rollback
/// helper for [`super::PagedBatchWriteTx`]. Zero heap allocations on non-iRoPE pools.
pub(super) struct IropeBatchState {
    pending: Vec<Option<Vec<IropeChunkSlot>>>,
    staged: Vec<Vec<bool>>,
}

impl IropeBatchState {
    pub(super) fn new(geom: &PagedPoolGeometry, seqs: &[&mut PagedSeq]) -> Self {
        if !geom.has_irope() {
            return Self { pending: Vec::new(), staged: Vec::new() };
        }
        let pending = seqs.iter().map(|s| s.irope.clone()).collect();
        let staged = vec![vec![false; geom.irope_specs.len()]; seqs.len()];
        Self { pending, staged }
    }

    pub(super) fn set_layer(
        &mut self,
        slot: usize,
        irope_idx: usize,
        chunk_start: usize,
        k: Option<Array>,
        v: Option<Array>,
    ) -> Result<()> {
        let slots = self
            .pending
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: slot[{slot}] has no iRoPE chunk state")))?;
        let n = slots.len();
        let dst = slots
            .get_mut(irope_idx)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: irope_idx {irope_idx} out of bounds ({n})")))?;
        dst.chunk_start = chunk_start;
        dst.k = k;
        dst.v = v;
        if let Some(flags) = self.staged.get_mut(slot)
            && let Some(flag) = flags.get_mut(irope_idx)
        {
            *flag = true;
        }
        Ok(())
    }

    pub(super) fn check_staged(&self, geom: &PagedPoolGeometry, seqs: &[&mut PagedSeq], plan_ts: &[usize]) -> Result<()> {
        if geom.has_irope() {
            for (s, &t) in plan_ts.iter().enumerate() {
                if t == 0 {
                    continue;
                }
                let staged = self.staged.get(s);
                for (irope_idx, spec) in geom.irope_specs.iter().enumerate() {
                    if !staged.and_then(|v| v.get(irope_idx)).copied().unwrap_or(false) {
                        return Err(Error::Unsupported(format!(
                            "PagedBatchWriteTx: slot[{s}] missing staged iRoPE chunk for layer {} before commit",
                            spec.model_layer
                        )));
                    }
                }
            }
        } else if plan_ts.iter().zip(seqs).any(|(&t, seq)| t > 0 && seq.has_irope_chunks()) {
            return Err(Error::Unsupported(
                "PagedBatchWriteTx: iRoPE sequence cannot commit without iRoPE pool geometry".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn push_eval_refs<'a>(&'a self, refs: &mut Vec<&'a Array>) {
        for slot in self.pending.iter().flatten() {
            for ch in slot {
                if let Some(k) = &ch.k {
                    refs.push(k);
                }
                if let Some(v) = &ch.v {
                    refs.push(v);
                }
            }
        }
    }

    /// Evaluate `blocks` (per-layer Exact gather drain) then `refs` while temporarily releasing
    /// exclusive `seq.irope` strong handles for same-chunk same-shape `WriteSlice` chains so GPU
    /// writes donate in place (zero copy). On error, restores all taken handles (`[0..off%C)`
    /// untouched -> `0-ULP` retry).
    pub(super) fn eval_with_donation(
        &self,
        seqs: &mut [&mut PagedSeq],
        plan_ts: &[usize],
        blocks: Vec<Vec<Array>>,
        refs: &[&Array],
    ) -> Result<()> {
        if self.pending.is_empty() {
            for block in blocks {
                let b_refs: Vec<&Array> = block.iter().collect();
                crate::eval(&b_refs)?;
            }
            return crate::eval(refs);
        }
        let mut taken: Vec<(usize, usize, bool, SwaPre)> = Vec::new();
        for ((s, seq), &t) in seqs.iter_mut().enumerate().zip(plan_ts) {
            if t == 0 {
                continue;
            }
            let (Some(cur_slots), Some(pend_slots)) = (seq.irope.as_mut(), self.pending[s].as_ref()) else {
                continue;
            };
            for (j, (cur, pend)) in cur_slots.iter_mut().zip(pend_slots).enumerate() {
                if cur.chunk_start != pend.chunk_start {
                    continue;
                }
                if let (Some(ck), Some(pk)) = (cur.k.as_ref(), pend.k.as_ref())
                    && ck.device() == Device::Gpu
                    && ck.donatable(2, 1)
                    && is_same_shape_write_slice(ck, pk)
                    && let Some(pre) = SwaPre::of(ck)
                {
                    cur.k = None;
                    taken.push((s, j, false, pre));
                }
                if let (Some(cv), Some(pv)) = (cur.v.as_ref(), pend.v.as_ref())
                    && cv.device() == Device::Gpu
                    && cv.donatable(2, 1)
                    && is_same_shape_write_slice(cv, pv)
                    && let Some(pre) = SwaPre::of(cv)
                {
                    cur.v = None;
                    taken.push((s, j, true, pre));
                }
            }
        }
        let res = (|| -> Result<()> {
            for block in blocks {
                let b_refs: Vec<&Array> = block.iter().collect();
                crate::eval(&b_refs)?;
            }
            crate::eval(refs)
        })();
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                for (s, j, is_v, pre) in taken {
                    if let (Some(cur_slots), Some(pend_slots)) = (seqs[s].irope.as_mut(), self.pending[s].as_ref()) {
                        let pend = &pend_slots[j];
                        let fallback = if is_v { pend.v.as_ref() } else { pend.k.as_ref() };
                        if let Some(fb) = fallback
                            && let Some(restored) = pre.restore(fb)
                        {
                            if is_v {
                                cur_slots[j].v = Some(restored);
                            } else {
                                cur_slots[j].k = Some(restored);
                            }
                        }
                    }
                }
                Err(e)
            }
        }
    }

    pub(super) fn commit(&mut self, seqs: &mut [&mut PagedSeq], plan_ts: &[usize]) {
        for ((seq, irope), &t) in seqs.iter_mut().zip(self.pending.drain(..)).zip(plan_ts) {
            if t > 0 && irope.is_some() {
                seq.irope = irope;
            }
        }
    }
}
