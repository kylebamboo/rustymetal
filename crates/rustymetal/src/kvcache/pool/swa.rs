//! Per-slot bounded dense sliding-window attention (SWA) ring storage and transactional
//! staging for [`super::PagedKvPool`] / [`super::PagedSeq`] (non-PLE `Gemma4`).
//!
//! Mirrors `KvCache`'s `LayerLayout::SwaRing` append, wraparound gather, attention dispatch,
//! and retained-ring rewind guard (`kvcache/checkpoint.rs:487-492`) with zero new Metal kernels:
//! - In-place `Prim::WriteSlice` donation when the slot owns its SWA ring exclusively
//!   (automatic copy-on-write on the first write after a `fork()`).
//! - Atomic rollback on `eval()` failure using `Weak<Storage>` guards and `swa_ring_highwater`.

use super::super::{KV_GROWTH_STEP, KV_MIN_CAPACITY, KvLayout, row_runs, u32_of};
use super::geom::{PagedPoolGeometry, SwaLayerSpec};
use super::PagedSeq;
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{AttnImpl, AttnMask, Device, Dtype, Error, Result};
use std::sync::{Arc, Weak};

/// Pinned refusal string when a rewind target precedes retained SWA ring history
/// (`kvcache/checkpoint.rs:491`).
pub(crate) const ERR_SWA_REWIND_PAST_RING: &str =
    "prefix rewind target precedes retained SWA ring history";

/// Pinned refusal string when attempting an arbitrary-prefix fork on a SWA [`PagedSeq`].
pub(crate) const ERR_SWA_FORK: &str =
    "paged_kv: cannot fork SWA PagedSeq to intermediate prefix";

/// Per-layer bounded dense SWA ring buffer owned by a [`PagedSeq`].
#[derive(Clone, Debug)]
pub struct SwaRingSlot {
    pub model_layer: usize,
    pub window: u32,
    pub ring: u32,
    pub hkv: usize,
    pub head_dim: usize,
    pub(crate) k: Option<Array>,
    pub(crate) v: Option<Array>,
}

impl SwaRingSlot {
    pub(crate) fn empty(spec: &SwaLayerSpec) -> Self {
        Self {
            model_layer: spec.model_layer,
            window: spec.window as u32,
            ring: spec.ring as u32,
            hkv: spec.hkv,
            head_dim: spec.head_dim,
            k: None,
            v: None,
        }
    }

    pub fn layout(&self) -> KvLayout {
        KvLayout { sinks: 0, window: self.window, ring: self.ring }
    }

    pub fn stores(&self) -> Option<(&Array, &Array)> {
        Some((self.k.as_ref()?, self.v.as_ref()?))
    }

    pub(crate) fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }
}

/// Enforce the retained-ring rewind guard (`kvcache/checkpoint.rs:487-492`) on `slots`.
pub(crate) fn swa_check_rewind(
    slots: &[SwaRingSlot],
    len: usize,
    ring_end: usize,
    prefix_len: usize,
) -> Result<()> {
    if prefix_len == 0 || prefix_len == len {
        return Ok(());
    }
    for slot in slots {
        if slot.ring > 0
            && (prefix_len + 1).saturating_sub(slot.window as usize)
                < ring_end.saturating_sub(slot.ring as usize)
        {
            return Err(Error::Unsupported(ERR_SWA_REWIND_PAST_RING.into()));
        }
    }
    Ok(())
}

fn swa_rows_at(context: usize) -> usize {
    if context <= KV_GROWTH_STEP {
        context.next_power_of_two().max(KV_MIN_CAPACITY)
    } else {
        context.div_ceil(KV_GROWTH_STEP).saturating_mul(KV_GROWTH_STEP)
    }
}

/// Append new K/V rows (`[1, Hkv, t, D]`) into a bounded dense SWA ring (matching
/// `KvCache::append_kv_raw` / `write_kv_raw` in `kvcache/store.rs`).
pub(crate) fn swa_append_raw(
    slot: &SwaRingSlot,
    offset: usize,
    store_dt: Dtype,
    k: &Array,
    v: &Array,
) -> Result<(Array, Array)> {
    let &[kb, kh, t, kd] = k.shape() else {
        return Err(Error::InvalidArgument(format!("swa_append_raw: k {:?} not 4-D", k.shape())));
    };
    if kb != 1 || kh != slot.hkv || kd != slot.head_dim || v.shape() != k.shape() {
        return Err(Error::InvalidArgument("swa_append_raw: k/v shape mismatch".into()));
    }
    let (window, ring) = (slot.window as usize, slot.ring as usize);
    if t > ring.saturating_sub(window) + 1 {
        return Err(Error::InvalidArgument(format!(
            "SWA ring of {ring} rows cannot serve {t} query rows with window {window}"
        )));
    }
    let need = offset
        .checked_add(t)
        .ok_or_else(|| Error::InvalidArgument("swa_append_raw: token length overflow".into()))?;
    let kn = if k.dtype() != store_dt { k.try_astype(store_dt)? } else { k.clone() };
    let vn = if v.dtype() != store_dt { v.try_astype(store_dt)? } else { v.clone() };
    let layout = slot.layout();
    let fit = need.min(ring);
    let target = swa_rows_at(need).min(ring);
    let append = |buf: Option<&Array>, new: &Array| -> Result<Array> {
        let mut store = match buf {
            Some(b) if b.shape()[2] >= fit => b.clone(),
            _ => {
                let w = new.shape()[3];
                let zero = Array::scalar(0.0, new.device())?.try_astype(new.dtype())?;
                let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
                if old == offset && need <= ring {
                    let mut parts = Vec::with_capacity(3);
                    if let Some(b) = buf.filter(|_| old > 0) {
                        parts.push(b.try_slice(2, 0, old)?);
                    }
                    parts.push(new.clone());
                    if target > need {
                        parts.push(zero.try_broadcast_to(&[1, slot.hkv, target - need, w])?);
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    return Array::try_concatenate(&refs, 2);
                }
                let zeros = zero.try_broadcast_to(&[1, slot.hkv, target, w])?.try_contiguous()?;
                match buf {
                    Some(b) if offset > 0 => {
                        Array::try_write_slice(&zeros, &b.try_slice(2, 0, offset.min(b.shape()[2]))?, 2, 0)?
                    }
                    _ => zeros,
                }
            }
        };
        let start = offset.max(need.saturating_sub(ring));
        let mut src = start - offset;
        for (row, n) in row_runs(layout, start, need) {
            store = Array::try_write_slice(&store, &new.try_slice(2, src, src + n)?, 2, row)?;
            src += n;
        }
        Ok(store)
    };
    Ok((append(slot.k.as_ref(), &kn)?, append(slot.v.as_ref(), &vn)?))
}

/// Gather `[start, end)` chronologically from a bounded dense SWA ring (`kvcache/store.rs:327`).
pub(crate) fn swa_layer_rows(
    layout: KvLayout,
    ring_end: usize,
    store: &Array,
    start: usize,
    end: usize,
) -> Result<Array> {
    if layout.ring == 0 || end.max(ring_end) <= layout.ring as usize {
        return store.try_slice(2, start, end);
    }
    let retained = start.max(end.max(ring_end).saturating_sub(layout.ring as usize));
    let mut parts = Vec::new();
    if retained > start {
        let sh = store.shape();
        parts.push(
            Array::scalar(0.0, store.device())?
                .try_astype(store.dtype())?
                .try_broadcast_to(&[sh[0], sh[1], retained - start, sh[3]])?,
        );
    }
    for (row, len) in row_runs(layout, retained, end) {
        parts.push(store.try_slice(2, row, row + len)?);
    }
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

/// Attend `q` (`[1, H, t, D]`) over post-append SWA ring buffers `(kb, vb)` (`kvcache.rs:604`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn swa_attend_slot(
    slot: &SwaRingSlot,
    offset: usize,
    ring_end: usize,
    kb: &Array,
    vb: &Array,
    q: &Array,
    scale: f32,
    attn: AttnImpl,
    fast: bool,
) -> Result<Array> {
    let t = q.shape()[2];
    let d = q.shape()[3];
    let need = offset + t;
    let layout = slot.layout();
    let off32 = u32_of(offset, "context")?;
    if fast {
        crate::eval::fast_attn::check_t1_logical_endpoint(need as u64)?;
    }
    if t <= 4 {
        crate::alloc::clear_prefill_scratch();
    }
    let use_t1_prefill = fast && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512);
    let use_t1_decode = fast && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ && matches!(d, 64 | 128 | 256 | 512);
    let use_t1 = use_t1_prefill || use_t1_decode;
    if use_t1 && q.device() == Device::Gpu && layout.ring > 0 && need > layout.ring as usize {
        let mask = AttnMask::Causal { offset: off32, window: layout.window };
        return Array::try_fast_flash_attention_ring(q, kb, vb, scale, mask, layout.ring);
    }
    if layout.ring > 0 && need > layout.ring as usize && attn == AttnImpl::Flash {
        return Array::try_kv_attention_with(q, kb, vb, scale, off32, layout, None, AttnImpl::Flash);
    }
    let w0 = match (layout.window as usize, attn) {
        (w, AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
        (w, AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
        _ => 0,
    };
    let sub_off = u32_of(offset - w0, "context")?;
    let ks = swa_layer_rows(layout, ring_end, kb, w0, need)?;
    let vs = swa_layer_rows(layout, ring_end, vb, w0, need)?;
    let mask = AttnMask::Causal { offset: sub_off, window: layout.window };
    if use_t1 {
        Array::try_fast_flash_attention(q, &ks, &vs, scale, mask)
    } else {
        attn.attend(q, &ks, &vs, scale, mask)
    }
}

/// True when `B` slots with spans `spans` and head width `head_dim` can execute a single fused
/// GPU `FastFlashDecodeBatch` over their per-slot SWA rings.
pub(crate) fn can_swa_fast_decode_batch(
    fast: bool,
    dev: Device,
    b: usize,
    head_dim: usize,
    spans: &[(usize, usize, usize)],
) -> bool {
    fast
        && dev == Device::Gpu
        && (2..=crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH).contains(&b)
        && matches!(head_dim, 64 | 128 | 256 | 512)
        && spans.iter().all(|&(_, _, m)| m <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ)
}

/// Append `k_all`/`v_all` into per-slot SWA rings and attend all `B` slots in one GPU
/// `try_fast_flash_decode_batch` call (called only when [`can_swa_fast_decode_batch`] holds).
#[allow(clippy::too_many_arguments)]
pub(crate) fn swa_attend_fast_decode_batch(
    tx: &mut super::PagedBatchWriteTx<'_>,
    swa_idx: usize,
    q_all: &Array,
    k_all: &Array,
    v_all: &Array,
    spans: &[(usize, usize, usize)],
    start_lens: &[usize],
    swa_w: u32,
    store_dt: Dtype,
    scale: f32,
) -> Result<Array> {
    crate::alloc::clear_prefill_scratch();
    let b = spans.len();
    let m_tot: usize = spans.iter().map(|&(_, _, m)| m).sum();
    let mut ks = Vec::with_capacity(b);
    let mut vs = Vec::with_capacity(b);
    let mut meta_u32 = Vec::with_capacity(m_tot * 4);
    let mut max_vis = 0u32;
    for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(start_lens).enumerate() {
        let k_s = k_all.try_slice(2, lo, hi)?;
        let v_s = v_all.try_slice(2, lo, hi)?;
        let (swa_slot, _) = tx
            .swa_slot(s, swa_idx)
            .ok_or_else(|| Error::Internal(format!("missing SWA ring slot ({s}, {swa_idx})")))?;
        let ring = swa_slot.ring;
        let (kb, vb) = swa_append_raw(swa_slot, off, store_dt, &k_s, &v_s)?;
        crate::eval::fast_attn::check_t1_logical_endpoint(off as u64 + m_s as u64)?;
        for q_i in 0..m_s {
            let k_end = (off + q_i + 1) as u32;
            let k_start = if swa_w > 0 && k_end > swa_w { k_end - swa_w } else { 0 };
            max_vis = max_vis.max(k_end - k_start);
            meta_u32.extend_from_slice(&[s as u32, ring, k_start, k_end]);
        }
        tx.set_swa_layer(s, swa_idx, kb.clone(), vb.clone())?;
        ks.push(kb);
        vs.push(vb);
    }
    Array::try_fast_flash_decode_batch(q_all, &meta_u32, &ks, &vs, scale, max_vis)
}

pub(super) struct SwaPre {
    buf: Weak<Storage>,
    dtype: Dtype,
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    device: Device,
}

impl SwaPre {
    pub(super) fn of(a: &Array) -> Option<Self> {
        Some(Self {
            buf: Arc::downgrade(&a.storage()?),
            dtype: a.dtype(),
            shape: a.shape().to_vec(),
            strides: a.strides().to_vec(),
            offset: a.offset(),
            device: a.device(),
        })
    }

    pub(super) fn restore(&self, fallback: &Array) -> Option<Array> {
        self.buf
            .upgrade()
            .and_then(|st| {
                Array::from_storage_view(st, self.dtype, self.shape.clone(), self.strides.clone(), self.offset, self.device).ok()
            })
            .or_else(|| {
                let mut x = fallback.clone();
                loop {
                    if x.is_evaluated() {
                        return Some(x);
                    }
                    match x.pending() {
                        Some((Prim::WriteSlice { .. }, ins)) => x = ins[0].clone(),
                        _ => return None,
                    }
                }
            })
    }
}

fn is_same_shape_write_slice(cur: &Array, pend: &Array) -> bool {
    cur.shape() == pend.shape() && matches!(pend.pending(), Some((Prim::WriteSlice { .. }, _)))
}

/// Transactional per-batch SWA ring staging and in-place donation / rollback helper for
/// [`super::PagedBatchWriteTx`]. Zero heap allocations on non-SWA pools.
pub(super) struct SwaBatchState {
    pending: Vec<Option<Vec<SwaRingSlot>>>,
    staged: Vec<Vec<bool>>,
}

impl SwaBatchState {
    pub(super) fn new(geom: &PagedPoolGeometry, seqs: &[&mut PagedSeq]) -> Self {
        if !geom.has_swa() {
            return Self { pending: Vec::new(), staged: Vec::new() };
        }
        let pending = seqs.iter().map(|s| s.swa.clone()).collect();
        let staged = vec![vec![false; geom.swa_specs.len()]; seqs.len()];
        Self { pending, staged }
    }

    pub(super) fn set_layer(&mut self, slot: usize, swa_idx: usize, k: Array, v: Array) -> Result<()> {
        let slots = self
            .pending
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: slot[{slot}] has no SWA ring state")))?;
        let n = slots.len();
        let dst = slots
            .get_mut(swa_idx)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: swa_idx {swa_idx} out of bounds ({n})")))?;
        dst.k = Some(k);
        dst.v = Some(v);
        if let Some(flags) = self.staged.get_mut(slot)
            && let Some(flag) = flags.get_mut(swa_idx)
        {
            *flag = true;
        }
        Ok(())
    }

    pub(super) fn check_staged(&self, geom: &PagedPoolGeometry, seqs: &[&mut PagedSeq], plan_ts: &[usize]) -> Result<()> {
        if geom.has_swa() {
            for (s, &t) in plan_ts.iter().enumerate() {
                if t == 0 {
                    continue;
                }
                let staged = self.staged.get(s);
                for (swa_idx, spec) in geom.swa_specs.iter().enumerate() {
                    if !staged.and_then(|v| v.get(swa_idx)).copied().unwrap_or(false) {
                        return Err(Error::Unsupported(format!(
                            "PagedBatchWriteTx: slot[{s}] missing staged SWA ring for layer {} before commit",
                            spec.model_layer
                        )));
                    }
                }
            }
        } else if plan_ts.iter().zip(seqs).any(|(&t, seq)| t > 0 && seq.has_swa_rings()) {
            return Err(Error::Unsupported(
                "PagedBatchWriteTx: SWA sequence cannot commit without SWA pool geometry".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn push_eval_refs<'a>(&'a self, refs: &mut Vec<&'a Array>) {
        for slot in self.pending.iter().flatten() {
            for swa in slot {
                if let Some(k) = &swa.k {
                    refs.push(k);
                }
                if let Some(v) = &swa.v {
                    refs.push(v);
                }
            }
        }
    }

    /// Evaluate `refs` while temporarily releasing exclusive `seq.swa` strong handles for
    /// same-shape `WriteSlice` chains so GPU writes donate in place (zero copy). On error,
    /// restores all taken handles and updates `swa_ring_highwater` for any wrapped ring.
    pub(super) fn eval_with_donation(
        &self,
        seqs: &mut [&mut PagedSeq],
        plan_spans: &[(usize, usize)],
        refs: &[&Array],
    ) -> Result<()> {
        if self.pending.is_empty() {
            return crate::eval(refs);
        }
        let mut taken: Vec<(usize, usize, bool, SwaPre)> = Vec::new();
        for ((s, seq), &(start_pos, t)) in seqs.iter_mut().enumerate().zip(plan_spans) {
            if t == 0 {
                continue;
            }
            let (Some(cur_slots), Some(pend_slots)) = (seq.swa.as_mut(), self.pending[s].as_ref()) else {
                continue;
            };
            let _ = start_pos;
            for (j, (cur, pend)) in cur_slots.iter_mut().zip(pend_slots).enumerate() {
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
        match crate::eval(refs) {
            Ok(()) => Ok(()),
            Err(e) => {
                for (s, j, is_v, pre) in taken {
                    let (start_pos, t) = plan_spans[s];
                    if let (Some(cur_slots), Some(pend_slots)) = (seqs[s].swa.as_mut(), self.pending[s].as_ref()) {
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
                        if start_pos.saturating_add(t) > cur_slots[j].ring as usize {
                            seqs[s].swa_ring_highwater = seqs[s].swa_ring_highwater.max(start_pos.saturating_add(t));
                        }
                    }
                }
                Err(e)
            }
        }
    }

    pub(super) fn commit(&mut self, seqs: &mut [&mut PagedSeq], plan_ts: &[usize]) {
        for ((seq, swa), &t) in seqs.iter_mut().zip(self.pending.drain(..)).zip(plan_ts) {
            if t > 0 && swa.is_some() {
                seq.swa = swa;
            }
        }
    }
}
