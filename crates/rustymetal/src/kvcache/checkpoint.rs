//! Atomic chunked forward (docs/FP_CONTRACT.md "KV cache modes", chunked prefill): what a
//! failed chunked call needs to be undone, gathered chunk by chunk.
//!
//! On the GPU the chunks update the cache's buffers in place, so nothing here holds a strong
//! handle to a GPU store while a chunk runs (that would turn each in-place write into a copy
//! of the store, and keep a grown-out-of buffer alive past eval's flush). The checkpoint
//! keeps the length, which layers were empty, weak handles to the buffers of the stores
//! before the current chunk, and evaluated copies of the visible ring rows each chunk
//! overwrites. The exception is the CPU stream in window mode: it never writes in place (its
//! write-backs would allocate), so the checkpoint holds the stores it started from whole,
//! strongly, until the call returns, and saves no rows; `KvEstimate::checkpoint_bytes`
//! counts them (up to the stored bytes, a grown-out-of buffer included).
//! The linear-attention layers' states (constant size) are held whole.

use super::commit::{Pre, PrePlane, evaluated_base, evaluated_plane_base};
use super::shared_trunk::SharedKvTrunk;
use super::{KvCache, KvLayer, KvPlane, row_runs};
use crate::array::Array;
use crate::{Device, Error, Result};
use std::sync::{Arc, OnceLock};

/// What [`KvCache::rollback`] needs to undo a chunked forward.
pub(crate) struct Checkpoint {
    len: usize,
    ring_highwater: usize,
    shared_trunk: Option<Arc<SharedKvTrunk>>,
    trunk_len: usize,
    /// Per layer: no stores at the checkpoint (a fresh cache); rollback empties it again.
    empty: Vec<bool>,
    /// Per layer: the K and V stores before the current chunk (evaluated).
    pre: Vec<Option<(PrePlane, PrePlane)>>,
    /// Per layer, per chunk: the storage row runs `(first row, rows)` the chunk overwrites
    /// while a query at `len` still sees them, and one evaluated buffer holding their K rows
    /// then their V rows (one allocation per layer and chunk, not per run and store).
    pub(super) saved: Vec<Vec<Saved>>,
    /// Per layer, CPU stores in window mode: the stores at the checkpoint, held whole. The CPU
    /// stream never writes in place (holding them costs no in-place write) and its
    /// write-backs would allocate; restoring these needs no allocation, and no rows are saved.
    whole: Vec<Option<KvLayer>>,
    sealed: super::commit::SealedSnapshots,
    /// The linear-attention layers' states at the checkpoint: evaluated (`checkpoint` evaluates
    /// `arrays()`, the states included) and never written in place (the recurrence always
    /// writes a new buffer), so these handles stay intact through the call.
    linear: super::NewLinear,
    qwen4_idx_empty: Vec<bool>,
    qwen4_idx_pre: Vec<Option<Pre>>,
    qwen4_pool_empty: Vec<bool>,
    qwen4_pool_pre: Vec<Option<Pre>>,
    qwen4_ple_conv: Vec<Option<Array>>,
    qwen4_prev_tokens: Vec<u32>,
    inkling2_conv: Vec<Option<Array>>,
    mla_kv_empty: Vec<bool>,
    mla_kv_pre: Vec<Option<Pre>>,
    deepseek41: Option<super::deepseek41::DeepSeek41KvState>,
}

/// Lightweight prefix anchor for rewinding a full-mode [`KvCache`] back to a previously
/// evaluated prefix boundary `len` (e.g. a shared system prompt in `rustymetal serve`) without
/// copying or holding strong references to the in-place `layers` / `qwen4_idx_*` KV buffers.
#[derive(Clone)]
pub(crate) struct KvPrefixSnapshot {
    pub(super) len: usize,
    /// multi-axis RoPE positions of rows `0 .. len` (empty: text-only)
    pub(super) mm_pos: std::sync::Arc<Vec<[u32; 3]>>,
    pub(super) linear: super::NewLinear,
    pub(super) qwen4_ple_conv: Vec<Option<Array>>,
    pub(super) qwen4_prev_tokens: Vec<u32>,
    pub(super) inkling2_conv: Vec<Option<Array>>,
    pub(super) deepseek41: Option<super::deepseek41::DeepSeek41KvState>,
}

/// Intermediate per-position recurrent states captured during a `T = M` (`2 <= M <= 4`)
/// speculative verification pass so a draft mismatch at index `i` truncates in O(1) without a
/// second `model.forward` call.
#[derive(Clone)]
pub(crate) struct KvSpecSteps {
    pub(crate) base_len: usize,
    pub(crate) linear: Vec<super::NewLinear>,
    pub(crate) lazy_keep: Vec<Array>,
    pub(crate) qwen4_ple_conv: Vec<Vec<Option<Array>>>,
    pub(crate) qwen4_prev_tokens: Vec<Vec<u32>>,
    pub(crate) inkling2_conv: Vec<Vec<Option<Array>>>,
}

/// Shareable Copy-on-Write prefix entry for cross-slot radix/LRU prefix KV caching in `rustymetal serve`.
/// Holds evaluated handles to the prefix's KV stores (`layers`, `qwen4_idx_*`) and recurrent state
/// (`snap`). Restoring into another `KvCache` clones the `Array` handles in O(layers) without copying
/// any KV bytes; the first subsequent `write_slice` automatically forks a private buffer when shared
/// (`donatable(2, 2)` is false while >1 holder exists), and mutates in place once unshared.
#[derive(Clone)]
#[doc(hidden)]
pub struct KvSharedPrefix {
    pub(super) layers: super::NewKv,
    pub(super) layer_layouts: Vec<super::LayerLayout>,
    pub(super) ring_highwater: usize,
    pub(super) qwen4_idx_k: Vec<Option<Array>>,
    pub(super) qwen4_idx_pool: Vec<Option<Array>>,
    pub(super) mla_kv: Vec<Option<Array>>,
    pub(super) snap: KvPrefixSnapshot,
    pub(super) owner_id: u64,
    pub(super) shared_trunk: Arc<OnceLock<Option<Arc<SharedKvTrunk>>>>,
}

impl KvSharedPrefix {
    pub(crate) fn snapshot(&self) -> &KvPrefixSnapshot {
        &self.snap
    }

    pub(super) fn get_or_init_shared_trunk(&self, fallback_owner: u64) -> Option<Arc<SharedKvTrunk>> {
        let oid = if self.owner_id != 0 { self.owner_id } else { fallback_owner };
        self.shared_trunk.get_or_init(|| SharedKvTrunk::try_build(&self.layers, self.snap.len, oid)).clone()
    }
    pub(super) fn has_active_shared_trunk(&self) -> bool { self.shared_trunk.get().is_some_and(Option::is_some) }

    /// True when this prefix entry carries non-positional recurrent/convolutional state that can
    /// only be restored at its exact `snap.len` boundary (rather than sliced to an arbitrary LCP).
    pub(crate) fn has_recurrent_state(&self) -> bool {
        self.snap.deepseek41.is_some() || arrays_have_recurrent_state(&self.snap.linear, &self.snap.qwen4_ple_conv, &self.snap.qwen4_prev_tokens, &self.snap.inkling2_conv)
    }

    /// Truncate a stateless prefix view to `1..=snap.len`.
    pub(crate) fn slice_stateless(&self, prefix_len: usize) -> Option<Self> {
        if self.has_recurrent_state() || prefix_len == 0 || prefix_len > self.snap.len {
            return None;
        }
        if self.layer_layouts.iter().any(|layout| matches!(*layout, super::LayerLayout::SwaRing { window, ring }
            if (prefix_len + 1).saturating_sub(window as usize) < self.ring_highwater.saturating_sub(ring as usize)))
        {
            return None;
        }
        let mut out = self.clone();
        super::tq4::sealed::slice_shared_planes(&mut out.layers, prefix_len).ok()?;
        out.snap.len = prefix_len;
        out.shared_trunk = Arc::new(OnceLock::new());
        let rows = &out.snap.mm_pos[..out.snap.mm_pos.len().min(prefix_len)];
        out.snap.mm_pos = if rows.iter().enumerate().all(|(i, p)| *p == [i as u32; 3]) { Default::default() } else { std::sync::Arc::new(rows.to_vec()) };
        Some(out)
    }

    /// Add every distinct evaluated `Storage` buffer in this shared prefix to `seen`,
    /// returning the newly added bytes.
    pub(crate) fn add_unique_bytes(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        let mut total = 0usize;
        for (k, v) in self.layers.iter().flatten() {
            total = total.saturating_add(k.add_unique_bytes(seen)).saturating_add(v.add_unique_bytes(seen));
        }
        let mut add = |a: &Array| {
            if let Some(s) = a.storage()
                && seen.insert(Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        };
        for a in self.qwen4_idx_k.iter().chain(&self.qwen4_idx_pool).chain(&self.mla_kv)
            .chain(&self.snap.qwen4_ple_conv).chain(&self.snap.inkling2_conv).flatten()
        {
            add(a);
        }
        for a in self.snap.deepseek41.iter().flat_map(super::deepseek41::DeepSeek41KvState::arrays) { add(a); }
        for st in self.snap.linear.iter().flatten() {
            add(&st.conv);
            add(&st.s);
        }
        total
    }
}

/// One chunk's saved rows of a layer: the row runs and their K rows then V rows.
type Saved = (Vec<(usize, usize)>, Array);

const HOST_SNAPSHOT_MAX_BYTES: usize = 64 * 1024;

pub(super) fn try_host_snapshot_swa(k: &Array, v: &Array, runs: &[(usize, usize)]) -> Result<Option<Array>> {
    let dt = k.dtype();
    let &[1, h, c, d] = k.shape() else { return Ok(None); };
    if k.device() != Device::Gpu || v.device() != Device::Gpu || v.dtype() != dt || v.shape() != [1, h, c, d] || !k.donatable(1, 1) || !v.donatable(1, 1) {
        return Ok(None);
    }
    let Some((rb, head_src, plane_dst, head_dst, out_rows, total)) = (|| {
        let n = runs.iter().try_fold(0usize, |acc, &(row, cnt)| (row.checked_add(cnt)? <= c).then(|| acc.checked_add(cnt))?)?;
        let rb = d.checked_mul(dt.size())?;
        let head_src = c.checked_mul(rb)?;
        h.checked_mul(head_src)?;
        let plane_dst = n.checked_mul(rb)?;
        let head_dst = plane_dst.checked_mul(2)?;
        let total = h.checked_mul(head_dst)?;
        (total > 0 && total <= HOST_SNAPSHOT_MAX_BYTES).then_some((rb, head_src, plane_dst, head_dst, n.checked_mul(2)?, total))
    })() else { return Ok(None); };
    copy_host_snapshot(k, v, runs, [h, d, out_rows], dt, [rb, head_src, plane_dst, head_dst, total])
}

#[inline(never)]
fn copy_host_snapshot(k: &Array, v: &Array, runs: &[(usize, usize)], [h, d, out_rows]: [usize; 3], dt: crate::Dtype, [rb, head_src, plane_dst, head_dst, total]: [usize; 5]) -> Result<Option<Array>> {
    let mut scratch = [0u8; HOST_SNAPSHOT_MAX_BYTES];
    {
        let Some((ks, vs)) = k.storage().zip(v.storage()) else { return Ok(None); };
        for (p, buf) in [ks.buffer(), vs.buffer()].into_iter().enumerate() {
            for head in 0..h {
                let (src_h, dst_h) = (head * head_src, head * head_dst + p * plane_dst);
                let mut off = 0usize;
                for &(row, cnt) in runs {
                    let (len, src, dst) = (cnt * rb, src_h + row * rb, dst_h + off);
                    buf.read(src, &mut scratch[dst..dst + len])?;
                    off += len;
                }
            }
        }
    }
    let mut out = crate::alloc::Storage::alloc(total)?;
    out.write(0, &scratch[..total])?;
    Ok(Some(Array::from_storage(Arc::new(out), dt, &[1, h, out_rows, d], 0, Device::Gpu)?))
}

thread_local! {
    static TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Checkpoints taken on this thread so far (tests: one per atomic call, never nested).
#[doc(hidden)]
pub fn checkpoints_taken() -> usize {
    TAKEN.get()
}

impl KvCache {
    /// Prepare to undo a forward that runs as several chunks, each evaluated and committed in
    /// turn. Evaluates the stores first (a previous unchunked call may have left them
    /// pending), so every chunk starts from evaluated stores.
    pub(crate) fn checkpoint(&self) -> Result<Checkpoint> {
        TAKEN.set(TAKEN.get() + 1);
        crate::eval(&self.arrays())?;
        let n = self.layers.len();
        let whole = self.layers.iter().enumerate().map(|(i, layer)| {
            layer.as_ref().filter(|l| self.slot_layout(i).ring > 0 && l.0.device() == Device::Cpu).cloned()
        }).collect();
        Ok(Checkpoint {
            len: self.len,
            ring_highwater: self.ring_highwater,
            shared_trunk: self.shared_trunk.clone(),
            trunk_len: self.trunk_len,
            empty: self.layers.iter().map(Option::is_none).collect(),
            pre: vec![None; n],
            saved: vec![vec![]; n],
            whole, sealed: self.checkpoint_sealed_planes()?,
            linear: self.linear.clone(),
            qwen4_idx_empty: self.qwen4_idx_k.iter().map(Option::is_none).collect(),
            qwen4_idx_pre: vec![None; n],
            qwen4_pool_empty: self.qwen4_idx_pool.iter().map(Option::is_none).collect(),
            qwen4_pool_pre: vec![None; n],
            qwen4_ple_conv: self.qwen4_ple_conv.clone(),
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.clone(),
            mla_kv_empty: self.mla_kv.iter().map(Option::is_none).collect(),
            mla_kv_pre: vec![None; n],
            deepseek41: self.deepseek41.clone(),
        })
    }

    /// The checkpoint of a call that runs as one chunk of `t` tokens: [`KvCache::checkpoint`]
    /// then [`KvCache::begin_chunk`] (a hybrid's multi-token call, which `forward` evaluates).
    pub(crate) fn checkpoint_chunk(&self, t: usize) -> Result<Checkpoint> { self.checkpoint_chunk_with(t, false) }

    pub(crate) fn checkpoint_chunk_with(&self, t: usize, host_swa: bool) -> Result<Checkpoint> {
        let mut ck = self.checkpoint()?;
        self.begin_chunk_with(&mut ck, t, host_swa)?;
        Ok(ck)
    }

    /// Before a chunk of `t` tokens: note the stores it starts from and save (evaluated
    /// copies of) the ring rows it will overwrite that are visible at the checkpoint:
    /// positions `j` in `[max(S, len0 + 1 - W), len0)` with `j + R` in this chunk, `len0` the
    /// checkpoint's length. At most `t` rows per layer for this chunk; at most `W - 1` (and
    /// `T - chunk - 1` for a call of T tokens) over the call; none for an empty cache. They
    /// stay alive until the call ends (`KvEstimate::checkpoint_bytes`). CPU window stores
    /// save nothing here: the checkpoint holds them whole.
    pub(crate) fn begin_chunk(&self, ck: &mut Checkpoint, t: usize) -> Result<()> { self.begin_chunk_with(ck, t, false) }

    fn begin_chunk_with(&self, ck: &mut Checkpoint, t: usize, host_swa: bool) -> Result<()> {
        ck.pre = self.layers.iter().map(|l| l.as_ref().and_then(|(k, v)| PrePlane::of(k).zip(PrePlane::of(v)))).collect();
        ck.qwen4_idx_pre = self.qwen4_idx_k.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        ck.qwen4_pool_pre = self.qwen4_idx_pool.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        ck.mla_kv_pre = self.mla_kv.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        let allow_host = host_swa && self.config.window.is_none() && self.shared_trunk.is_none();
        let mut new: Vec<Vec<Saved>> = vec![vec![]; self.layers.len()];
        for (i, ((keep, layer), whole)) in new.iter_mut().zip(&self.layers).zip(&ck.whole).enumerate() {
            let layout = self.slot_layout(i);
            let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
            // Preserve the entire retained history for model rings, including rewind slack.
            let oldest = if self.config.window.is_some() { (ck.len + 1).saturating_sub(w) } else { ck.len.max(ck.ring_highwater).saturating_sub(r) };
            let (a, b) = (s.max(oldest).max(self.len.saturating_sub(r)), ck.len.min((self.len + t).saturating_sub(r)));
            if r == 0 || a >= b { continue; }
            if let (Some((KvPlane::Single(k), KvPlane::Single(v))), None) = (layer, whole) {
                let runs = row_runs(layout, a, b);
                let host = if allow_host && matches!(self.layer_layouts[i], super::LayerLayout::SwaRing { .. }) && self.effective_layer_quant(i).is_none() {
                    try_host_snapshot_swa(k, v, &runs)?
                } else { None };
                let buf = match host {
                    Some(buf) => buf,
                    None => {
                        let parts = [k, v].iter().flat_map(|x| runs.iter().map(|&(row, n)| x.try_slice(2, row, row + n))).collect::<Result<Vec<_>>>()?;
                        Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 2)?
                    }
                };
                keep.push((runs, buf));
            }
        }
        let pending: Vec<&Array> = new.iter().flatten().map(|(_, x)| x).filter(|x| !x.is_evaluated()).collect();
        if !pending.is_empty() { crate::eval(&pending)?; }
        for (keep, more) in ck.saved.iter_mut().zip(new) { keep.extend(more); }
        Ok(())
    }

    /// Undo a failed chunked forward: the length, the empty layers and every row visible
    /// after the length return to their state at [`KvCache::checkpoint`]. Nothing of the
    /// failed chunk is evaluated again: each layer restarts from the evaluated store its
    /// last chunk started from (or the part of that chunk's writes that completed), and the
    /// saved rows are written back one evaluation each (in place). Rows at or beyond the
    /// length, evicted ring rows and the capacity may keep the failed call's state; nothing
    /// reads those rows before they are rewritten. If no evaluated store can be found or a
    /// write-back fails, the cache refuses every later forward.
    pub(crate) fn rollback(&mut self, ck: Checkpoint) {
        self.invalidate_dyadic();
        self.invalidate_logical_views();
        self.len = ck.len;
        self.deepseek41 = ck.deepseek41;
        self.ring_highwater = ck.ring_highwater;
        self.shared_trunk = ck.shared_trunk;
        self.trunk_len = ck.trunk_len;
        self.mm_trim();
        self.linear = ck.linear;
        self.qwen4_ple_conv = ck.qwen4_ple_conv;
        self.qwen4_prev_tokens = ck.qwen4_prev_tokens;
        self.inkling2_conv = ck.inkling2_conv;
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_last_res_hc = None;
        let idx_bases: Vec<Option<Option<Array>>> = self
            .qwen4_idx_k
            .iter()
            .zip(ck.qwen4_idx_empty)
            .zip(ck.qwen4_idx_pre)
            .map(|((cur, empty), pre)| cur.as_ref().filter(|_| !empty).map(|a| evaluated_base(a, pre)))
            .collect();
        self.qwen4_idx_k.iter_mut().for_each(|l| *l = None);
        let pool_bases: Vec<Option<Option<Array>>> = self
            .qwen4_idx_pool
            .iter()
            .zip(ck.qwen4_pool_empty)
            .zip(ck.qwen4_pool_pre)
            .map(|((cur, empty), pre)| cur.as_ref().filter(|_| !empty).map(|a| evaluated_base(a, pre)))
            .collect();
        self.qwen4_idx_pool.iter_mut().for_each(|l| *l = None);
        let mla_bases: Vec<Option<Option<Array>>> = self
            .mla_kv
            .iter()
            .zip(ck.mla_kv_empty)
            .zip(ck.mla_kv_pre)
            .map(|((cur, empty), pre)| cur.as_ref().filter(|_| !empty).map(|a| evaluated_base(a, pre)))
            .collect();
        self.mla_kv.iter_mut().for_each(|l| *l = None);
        // every layer's base first: a later layer's pending graph still reads the earlier
        // layers' stores, so the whole graph is dropped before any write-back (in place)
        let bases: Vec<Option<(Option<KvPlane>, Option<KvPlane>)>> = (self.layers.iter().zip(ck.empty).zip(ck.pre).zip(ck.whole))
            .map(|(((layer, empty), pre), whole)| {
                let (wk, wv) = pre.unzip();
                match whole {
                    Some((k, v)) => Some((Some(k), Some(v))),
                    None => layer.as_ref().filter(|_| !empty).map(|(k, v)| (evaluated_plane_base(k, wk), evaluated_plane_base(v, wv))),
                }
            })
            .collect();
        self.layers.iter_mut().for_each(|l| *l = None);
        let restored = (|| -> Result<()> {
            for (((layer, base), saved), sealed) in self.layers.iter_mut().zip(bases).zip(ck.saved).zip(ck.sealed.into_iter().chain(std::iter::repeat_with(|| None))) {
                let Some(base) = base else { continue }; // empty at the checkpoint
                let (mut k, mut v) = super::commit::restore_sealed_pair(sealed.unzip(), base)?;
                if let (KvPlane::Single(ks), KvPlane::Single(vs)) = (&mut k, &mut v) {
                    for (runs, buf) in saved {
                        let n: usize = runs.iter().map(|r| r.1).sum();
                        let mut src = 0;
                        for (row, rows) in runs {
                            *ks = Array::try_write_slice(ks, &buf.try_slice(2, src, src + rows)?, 2, row)?;
                            ks.eval()?;
                            *vs = Array::try_write_slice(vs, &buf.try_slice(2, n + src, n + src + rows)?, 2, row)?;
                            vs.eval()?;
                            src += rows;
                        }
                    }
                }
                *layer = Some((k, v));
            }
            for (slot, base) in self.qwen4_idx_k.iter_mut().zip(idx_bases) {
                if let Some(base) = base {
                    *slot = Some(base.ok_or_else(|| Error::Internal("no evaluated Qwen4 indexer store to roll back to".into()))?);
                }
            }
            for (slot, base) in self.qwen4_idx_pool.iter_mut().zip(pool_bases) {
                if let Some(base) = base {
                    *slot = Some(base.ok_or_else(|| Error::Internal("no evaluated Qwen4 indexer pool store to roll back to".into()))?);
                }
            }
            for (slot, base) in self.mla_kv.iter_mut().zip(mla_bases) {
                if let Some(base) = base {
                    *slot = Some(base.ok_or_else(|| Error::Internal("no evaluated MLA latent KV store to roll back to".into()))?);
                }
            }
            Ok(())
        })();
        if restored.is_err() {
            self.poisoned = true;
        }
        self.spec_steps = None;
        self.capture_spec_steps = false;
    }

    /// True when `self` and `shared` are the exact two sole holders (`Arc<Node>` strong count == 2
    /// and underlying `Arc<Storage>` strong count == 1, i.e. no sibling view or slot) of every
    /// KV/MLA store buffer, so dropping `shared` from `RadixPrefixCache` lets subsequent
    /// `WriteSlice` ops donate buffers in-place (`0 B` CoW copy) without affecting any sibling slot.
    pub(crate) fn shares_stateless_kv_exclusively_with(&self, shared: &KvSharedPrefix) -> bool {
        if self.has_shared_trunk()
            || shared.has_active_shared_trunk()
            || self.has_recurrent_state()
            || shared.has_recurrent_state()
            || self.layers.len() != shared.layers.len()
            || self.mla_kv.len() != shared.mla_kv.len()
        {
            return false;
        }
        let mut any = false;
        for (mine, theirs) in self.layers.iter().zip(&shared.layers) {
            match (mine, theirs) {
                (Some((mk, mv)), Some((sk, sv))) => {
                    if !mk.shares_exclusively_with(sk) || !mv.shares_exclusively_with(sv) {
                        return false;
                    }
                    any = true;
                }
                (None, None) => {}
                _ => return false,
            }
        }
        for (mine, theirs) in self.mla_kv.iter().zip(&shared.mla_kv) {
            match (mine, theirs) {
                (Some(mz), Some(sz)) => {
                    if mz.ptr_id() != sz.ptr_id() || !mz.donatable(2, 1) {
                        return false;
                    }
                    any = true;
                }
                (None, None) => {}
                _ => return false,
            }
        }
        any
    }

    /// True when any layer holds non-positional recurrent/convolutional state (`GatedDeltaNet`,
    /// Qwen4 PLE dilated conv / N-gram history, or Inkling 2 shortconv) that cannot be rewound
    /// arbitrarily without a [`KvPrefixSnapshot`].
    pub fn has_recurrent_state(&self) -> bool {
        self.deepseek41.is_some() || arrays_have_recurrent_state(&self.linear, &self.qwen4_ple_conv, &self.qwen4_prev_tokens, &self.inkling2_conv)
    }

    pub(super) fn verify_prefix_stores(&self, prefix_len: usize) -> Result<()> {
        self.verify_prefix_stores_with_ring_restore(prefix_len, false)
    }

    pub(super) fn verify_prefix_stores_with_ring_restore(&self, prefix_len: usize, restoring_rings: bool) -> Result<()> {
        if self.poisoned {
            return Err(Error::Unsupported("cannot rewind a poisoned KV cache".into()));
        }
        if self.config.window.is_some() {
            return Err(Error::Unsupported("prefix rewind is not supported on sliding-window KV caches".into()));
        }
        if prefix_len > self.len {
            return Err(Error::InvalidArgument(format!("prefix rewind target {prefix_len} exceeds cache len {}", self.len)));
        }
        if self.shared_trunk.is_some() {
            return self.verify_shared_trunk_stores(prefix_len);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let Some((k, v)) = layer else { continue };
            let layout = self.slot_layout(i);
            if layout.ring > 0 && restoring_rings {
                continue;
            }
            if layout.ring > 0 && prefix_len != 0 && prefix_len != self.len
                && (prefix_len + 1).saturating_sub(layout.window as usize)
                    < self.ring_end().saturating_sub(layout.ring as usize)
            {
                return Err(Error::Unsupported("prefix rewind target precedes retained SWA ring history".into()));
            }
            let rows = prefix_len.min(self.layer_max_rows(i));
            k.verify_rows(rows)?;
            v.verify_rows(rows)?;
        }
        for ik in self.qwen4_idx_k.iter().flatten() {
            if ik.shape()[1] < prefix_len {
                return Err(Error::Internal("Qwen4 indexer store shorter than rewind prefix".into()));
            }
        }
        for z in self.mla_kv.iter().flatten() {
            if z.shape()[2] < prefix_len {
                return Err(Error::Internal("MLA latent KV store shorter than rewind prefix".into()));
            }
        }
        Ok(())
    }

    /// Empty a pure-attention cache without evaluating anything it holds (after a failed forward
    /// whose graph must not run again): every store and captured residual is dropped, the length is
    /// 0 and a poisoned cache is usable again (nothing of the inconsistent state is left).
    pub(crate) fn forget_stateless(&mut self) -> Result<()> {
        if self.has_recurrent_state() {
            return Err(Error::Unsupported("forget_stateless requires a pure-attention cache without recurrent state".into()));
        }
        self.clear_shared_trunk();
        self.layers.iter_mut().for_each(|l| *l = None);
        self.qwen4_idx_k.iter_mut().for_each(|l| *l = None);
        self.qwen4_idx_pool.iter_mut().for_each(|l| *l = None);
        self.mla_kv.iter_mut().for_each(|l| *l = None);
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_capture_res_hc = false;
        self.qwen4_last_res_hc = None;
        self.poisoned = false;
        self.reserve = 0;
        self.len = 0;
        if let Some(state) = &mut self.deepseek41 {
            *state = super::deepseek41::DeepSeek41KvState::new(self.layers.len());
        }
        self.ring_highwater = 0;
        self.mm_trim();
        Ok(())
    }

    /// Rewind a pure-attention cache to a retained prefix in O(1) with respect to sequence length.
    pub fn truncate_stateless(&mut self, prefix_len: usize) -> Result<()> {
        if self.has_recurrent_state() {
            return Err(Error::Unsupported("truncate_stateless requires a pure-attention cache without recurrent state".into()));
        }
        self.verify_prefix_stores(prefix_len)?;
        crate::eval(&self.arrays())?;
        self.rewind_shared_trunk(prefix_len);
        if prefix_len == 0 {
            self.reserve = 0;
            self.layers.iter_mut().for_each(|l| *l = None);
            self.qwen4_idx_k.iter_mut().for_each(|l| *l = None);
            self.qwen4_idx_pool.iter_mut().for_each(|l| *l = None);
            self.mla_kv.iter_mut().for_each(|l| *l = None);
        }
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_last_res_hc = None;
        self.ring_highwater = if prefix_len == 0 || !self.has_swa_rings() { 0 } else { self.ring_end() };
        self.rewind_sealed_planes(prefix_len);
        self.len = prefix_len;
        self.mm_trim();
        Ok(())
    }

    /// Release speculative state after full acceptance.
    #[doc(hidden)]
    pub fn clear_speculative(&mut self) {
        self.spec_steps = None;
        self.capture_spec_steps = false;
    }

    /// Verify a draft span and capture intermediate recurrent states for rollback.
    #[doc(hidden)]
    pub fn forward_speculative(
        &mut self,
        model: &crate::nn::LlamaModel,
        tokens: &[u32],
    ) -> Result<Array> {
        self.forward_speculative_with_last_only(model, tokens, false)
    }

    /// Verify a draft span with the requested logits extent.
    pub(crate) fn forward_speculative_with_last_only(
        &mut self,
        model: &crate::nn::LlamaModel,
        tokens: &[u32],
        last_only: bool,
    ) -> Result<Array> {
        self.spec_steps = None;
        if model.deepseek41.is_some() {
            return Err(Error::Unsupported(super::deepseek41::SPEC_ERROR.into()));
        }
        if model.nemotron_h.is_some() {
            return Err(Error::Unsupported(format!("speculative verification is not supported on {} models (no per-step recurrent state snapshots)", model.nh_label())));
        }
        if let Some(c) = self.forward_chunk()
            && tokens.len() > c
        {
            return Err(Error::InvalidArgument(format!(
                "forward_speculative batch ({}) exceeds prefill chunk ({c})",
                tokens.len()
            )));
        }
        self.capture_spec_steps = tokens.len() > 1
            && (model.config.hybrid.is_some()
                || model.qwen4.is_some()
                || model.glm5.is_some()
                || model.nemochonk.is_some())
            || model.inkling2.is_some();
        let res = self.with_sealed_verify(tokens.len(), |cache| model.forward(tokens, cache, last_only));
        self.capture_spec_steps = false;
        res
    }

    /// Restore the recurrent state and KV visibility after draft rejection.
    #[doc(hidden)]
    pub fn truncate_speculative(&mut self, keep: usize) -> Result<()> {
        self.truncate_speculative_no_eval(keep)?;
        crate::eval(&self.arrays())
    }

    /// Schedule draft rollback for a later batched evaluation.
    #[doc(hidden)]
    pub fn truncate_speculative_no_eval(&mut self, keep: usize) -> Result<()> {
        self.capture_spec_steps = false;
        if !self.has_recurrent_state() {
            self.spec_steps = None;
            return self.truncate_stateless(keep);
        }
        self.verify_prefix_stores(keep)?;
        if keep == self.len {
            self.spec_steps = None;
            return Ok(());
        }
        if self.inkling2_conv.iter().any(Option::is_some) {
            return self.truncate_inkling2_speculative(keep);
        }
        let steps = self.spec_steps.take().ok_or_else(|| {
            Error::InvalidArgument(
                "truncate_speculative requires a preceding forward_speculative capture".into(),
            )
        })?;
        let Some(idx) = keep
            .checked_sub(steps.base_len.saturating_add(1))
            .filter(|&k| k < steps.linear.len())
        else {
            return Err(Error::InvalidArgument(format!(
                "truncate_speculative target {keep} outside captured range {}..{}",
                steps.base_len + 1,
                self.len
            )));
        };
        self.linear = steps.linear[idx].clone();
        if !steps.qwen4_ple_conv.is_empty() {
            self.qwen4_ple_conv = steps.qwen4_ple_conv[idx].clone();
            self.qwen4_prev_tokens = steps.qwen4_prev_tokens[idx].clone();
        }
        self.ring_highwater = if keep == 0 || !self.has_swa_rings() { 0 } else { self.ring_end() };
        self.rewind_sealed_planes(keep);
        self.len = keep;
        self.mm_trim();
        Ok(())
    }

    fn truncate_inkling2_speculative(&mut self, keep: usize) -> Result<()> {
        let spec = self.spec_steps.as_ref().ok_or_else(|| {
            Error::InvalidArgument("truncate_speculative requires a preceding Inkling 2 forward_speculative capture".into())
        })?;
        let conv = keep.checked_sub(spec.base_len)
            .and_then(|accepted| spec.inkling2_conv.get(accepted))
            .ok_or_else(|| Error::InvalidArgument(format!(
                "truncate_speculative target {keep} outside captured range {}..{}", spec.base_len, self.len
            )))?;
        if keep == 0 {
            self.layers.fill(None);
            self.inkling2_conv.fill(None);
            self.ring_highwater = 0;
        } else {
            self.inkling2_conv = conv.iter().map(|a| a.as_ref().map(Array::try_copy).transpose()).collect::<Result<_>>()?;
            self.ring_highwater = self.ring_end();
        }
        self.spec_steps = None;
        self.rewind_sealed_planes(keep);
        self.len = keep;
        self.mm_trim();
        Ok(())
    }

    /// Capture recurrent state handles at the current KV boundary.
    pub(crate) fn snapshot_prefix(&self) -> Result<KvPrefixSnapshot> {
        self.verify_prefix_stores(self.len)?;
        crate::eval(&self.arrays())?;
        Ok(KvPrefixSnapshot {
            len: self.len,
            mm_pos: self.mm_prefix(self.len),
            deepseek41: self.deepseek41.clone(),
            linear: self.linear.clone(),
            qwen4_ple_conv: self.qwen4_ple_conv.clone(),
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.clone(),
        })
    }

    /// Rewind `self` back to `snap.len <= self.len`, reusing rows `0..snap.len` already present
    /// in `self.layers`, `self.qwen4_idx_k`, and `self.qwen4_idx_pool`.
    pub(crate) fn restore_prefix(&mut self, snap: &KvPrefixSnapshot) -> Result<()> {
        let n = self.layers.len();
        self.check_deepseek41(snap.deepseek41.is_some())?;
        if snap.linear.len() != n || snap.qwen4_ple_conv.len() != n || snap.inkling2_conv.len() != n {
            return Err(Error::InvalidArgument("KvPrefixSnapshot layer count mismatch".into()));
        }
        self.verify_prefix_stores(snap.len)?;
        crate::eval(&self.arrays())?;
        self.rewind_shared_trunk(snap.len);
        if snap.len == 0 {
            self.reserve = 0;
            self.layers.iter_mut().for_each(|l| *l = None);
            self.qwen4_idx_k.iter_mut().for_each(|l| *l = None);
            self.qwen4_idx_pool.iter_mut().for_each(|l| *l = None);
            self.mla_kv.iter_mut().for_each(|l| *l = None);
        }
        self.linear = snap.linear.clone();
        self.deepseek41 = snap.deepseek41.clone();
        self.qwen4_ple_conv = snap.qwen4_ple_conv.clone();
        self.qwen4_prev_tokens = snap.qwen4_prev_tokens.clone();
        self.inkling2_conv = snap.inkling2_conv.clone();
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_last_res_hc = None;
        self.ring_highwater = if snap.len == 0 || !self.has_swa_rings() { 0 } else { self.ring_end() };
        self.rewind_sealed_planes(snap.len);
        self.len = snap.len;
        self.mm_pos = snap.mm_pos.clone();
        self.mm_trim();
        Ok(())
    }
}

// Shared by live caches and prefix snapshots.
fn arrays_have_recurrent_state(
    linear: &super::NewLinear,
    qwen4_ple_conv: &[Option<Array>],
    qwen4_prev_tokens: &[u32],
    inkling2_conv: &[Option<Array>],
) -> bool {
    linear.iter().any(Option::is_some) || qwen4_ple_conv.iter().any(Option::is_some) || !qwen4_prev_tokens.is_empty() || inkling2_conv.iter().any(Option::is_some)
}
