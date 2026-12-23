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
    shared_trunk: Option<Arc<SharedKvTrunk>>,
    trunk_len: usize,
    /// Per layer: no stores at the checkpoint (a fresh cache); rollback empties it again.
    empty: Vec<bool>,
    /// Per layer: the K and V stores before the current chunk (evaluated).
    pre: Vec<Option<(PrePlane, PrePlane)>>,
    /// Per layer, per chunk: the storage row runs `(first row, rows)` the chunk overwrites
    /// while a query at `len` still sees them, and one evaluated buffer holding their K rows
    /// then their V rows (one allocation per layer and chunk, not per run and store).
    saved: Vec<Vec<Saved>>,
    /// Per layer, CPU stores in window mode: the stores at the checkpoint, held whole. The CPU
    /// stream never writes in place (holding them costs no in-place write) and its
    /// write-backs would allocate; restoring these needs no allocation, and no rows are saved.
    whole: Vec<Option<KvLayer>>,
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
}

/// Lightweight prefix anchor for rewinding a full-mode [`KvCache`] back to a previously
/// evaluated prefix boundary `len` (e.g. a shared system prompt in `rustymetal serve`) without
/// copying or holding strong references to the in-place `layers` / `qwen4_idx_*` KV buffers.
#[derive(Clone)]
pub(crate) struct KvPrefixSnapshot {
    pub(super) len: usize,
    /// multi-axis RoPE positions of rows `0 .. len` (empty: text-only)
    pub(super) mm_pos: std::sync::Arc<Vec<[u32; 3]>>,
    linear: super::NewLinear,
    qwen4_ple_conv: Vec<Option<Array>>,
    qwen4_prev_tokens: Vec<u32>,
    inkling2_conv: Vec<Option<Array>>,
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
    pub(super) qwen4_idx_k: Vec<Option<Array>>,
    pub(super) qwen4_idx_pool: Vec<Option<Array>>,
    pub(super) mla_kv: Vec<Option<Array>>,
    snap: KvPrefixSnapshot,
    owner_id: u64,
    shared_trunk: Arc<OnceLock<Option<Arc<SharedKvTrunk>>>>,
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
        arrays_have_recurrent_state(
            &self.snap.linear,
            &self.snap.qwen4_ple_conv,
            &self.snap.qwen4_prev_tokens,
            &self.snap.inkling2_conv,
        )
    }

    /// Return a pure-attention CoW prefix view truncated to `1 <= prefix_len <= self.snap.len`.
    pub(crate) fn slice_stateless(&self, prefix_len: usize) -> Option<Self> {
        if self.has_recurrent_state() || prefix_len == 0 || prefix_len > self.snap.len {
            return None;
        }
        let mut out = self.clone();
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
        for a in self.qwen4_idx_k.iter().flatten() {
            add(a);
        }
        for a in self.qwen4_idx_pool.iter().flatten() {
            add(a);
        }
        for a in self.mla_kv.iter().flatten() {
            add(a);
        }
        for st in self.snap.linear.iter().flatten() {
            add(&st.conv);
            add(&st.s);
        }
        for a in self.snap.qwen4_ple_conv.iter().flatten() {
            add(a);
        }
        for a in self.snap.inkling2_conv.iter().flatten() {
            add(a);
        }
        total
    }
}

/// One chunk's saved rows of a layer: the row runs and their K rows then V rows.
type Saved = (Vec<(usize, usize)>, Array);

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
        let cpu = |l: &&KvLayer| self.config.window.is_some() && l.0.device() == Device::Cpu;
        let whole = self.layers.iter().map(|l| l.as_ref().filter(cpu).cloned()).collect();
        Ok(Checkpoint {
            len: self.len,
            shared_trunk: self.shared_trunk.clone(),
            trunk_len: self.trunk_len,
            empty: self.layers.iter().map(Option::is_none).collect(),
            pre: vec![None; n],
            saved: vec![vec![]; n],
            whole,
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
        })
    }

    /// The checkpoint of a call that runs as one chunk of `t` tokens: [`KvCache::checkpoint`]
    /// then [`KvCache::begin_chunk`] (a hybrid's multi-token call, which `forward` evaluates).
    pub(crate) fn checkpoint_chunk(&self, t: usize) -> Result<Checkpoint> {
        let mut ck = self.checkpoint()?;
        self.begin_chunk(&mut ck, t)?;
        Ok(ck)
    }

    /// Before a chunk of `t` tokens: note the stores it starts from and save (evaluated
    /// copies of) the ring rows it will overwrite that are visible at the checkpoint:
    /// positions `j` in `[max(S, len0 + 1 - W), len0)` with `j + R` in this chunk, `len0` the
    /// checkpoint's length. At most `t` rows per layer for this chunk; at most `W - 1` (and
    /// `T - chunk - 1` for a call of T tokens) over the call; none for an empty cache. They
    /// stay alive until the call ends (`KvEstimate::checkpoint_bytes`). CPU window stores
    /// save nothing here: the checkpoint holds them whole.
    pub(crate) fn begin_chunk(&self, ck: &mut Checkpoint, t: usize) -> Result<()> {
        ck.pre = self.layers.iter().map(|l| l.as_ref().and_then(|(k, v)| PrePlane::of(k).zip(PrePlane::of(v)))).collect();
        ck.qwen4_idx_pre = self.qwen4_idx_k.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        ck.qwen4_pool_pre = self.qwen4_idx_pool.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        ck.mla_kv_pre = self.mla_kv.iter().map(|l| l.as_ref().and_then(Pre::of)).collect();
        let layout = self.config.layout();
        let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
        let a = s.max((ck.len + 1).saturating_sub(w)).max(self.len.saturating_sub(r));
        let b = ck.len.min((self.len + t).saturating_sub(r));
        if r == 0 || a >= b {
            return Ok(());
        }
        // real copies (a concatenation, even of one run): a slice would be a view of the
        // buffer the chunk overwrites in place
        let runs = row_runs(layout, a, b);
        let mut new: Vec<Vec<Saved>> = vec![vec![]; self.layers.len()];
        for ((keep, layer), whole) in new.iter_mut().zip(&self.layers).zip(&ck.whole) {
            if let (Some((KvPlane::Single(k), KvPlane::Single(v))), None) = (layer, whole) {
                let parts = [k, v].iter().flat_map(|x| runs.iter().map(|&(row, n)| x.try_slice(2, row, row + n))).collect::<Result<Vec<_>>>()?;
                keep.push((runs.clone(), Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 2)?));
            }
        }
        crate::eval(&new.iter().flatten().map(|(_, x)| x).collect::<Vec<_>>())?;
        // recorded only once evaluated: a failed save leaves the rows in place (the chunk has
        // not run), and the checkpoint holds what it held before
        for (keep, more) in ck.saved.iter_mut().zip(new) {
            keep.extend(more);
        }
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
        self.invalidate_logical_views();
        self.len = ck.len;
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
            for ((layer, base), saved) in self.layers.iter_mut().zip(bases).zip(ck.saved) {
                let Some(base) = base else { continue }; // empty at the checkpoint
                let (Some(mut k), Some(mut v)) = base else { return Err(Error::Internal("no evaluated KV store to roll back to".into())) };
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
        arrays_have_recurrent_state(
            &self.linear,
            &self.qwen4_ple_conv,
            &self.qwen4_prev_tokens,
            &self.inkling2_conv,
        )
    }

    pub(super) fn verify_prefix_stores(&self, prefix_len: usize) -> Result<()> {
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
        for (k, v) in self.layers.iter().flatten() {
            k.verify_rows(prefix_len)?;
            v.verify_rows(prefix_len)?;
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
        self.mm_trim();
        Ok(())
    }

    /// Rewind a pure-attention full-mode [`KvCache`] to an arbitrary `prefix_len <= self.len` in O(1).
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
        self.len = prefix_len;
        self.mm_trim();
        Ok(())
    }

    /// Drop any temporary intermediate step handles after a speculative batch is fully accepted.
    #[doc(hidden)]
    pub fn clear_speculative(&mut self) {
        self.spec_steps = None;
        self.capture_spec_steps = false;
    }

    /// Run `model.forward(tokens, self, false)` while capturing intermediate recurrent states for
    /// `base_len + 1 .. base_len + tokens.len()` so [`KvCache::truncate_speculative`] can rewind
    /// to any accepted prefix in O(1) without re-forwarding.
    #[doc(hidden)]
    pub fn forward_speculative(
        &mut self,
        model: &crate::nn::LlamaModel,
        tokens: &[u32],
    ) -> Result<Array> {
        self.forward_speculative_with_last_only(model, tokens, false)
    }

    /// Like [`Self::forward_speculative`], forwarding `last_only` to [`crate::nn::LlamaModel::forward`]
    /// so recurrent / PLE `spec_steps` are captured pre-`lm_head` while final norm + `lm_head` run
    /// only on `[1, hidden]` when `last_only` is true.
    pub(crate) fn forward_speculative_with_last_only(
        &mut self,
        model: &crate::nn::LlamaModel,
        tokens: &[u32],
        last_only: bool,
    ) -> Result<Array> {
        self.spec_steps = None;
        if model.nemotron_h.is_some() {
            return Err(Error::Unsupported(format!("speculative verification is not supported on {} models (no per-step recurrent state snapshots)", model.nh_label())));
        }
        if let Some(c) = self.config.chunk()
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
                || model.nemochonk.is_some());
        let res = model.forward(tokens, self, last_only);
        self.capture_spec_steps = false;
        res
    }

    /// Truncate `self` in O(1) after a [`KvCache::forward_speculative`] pass to `keep`
    /// (`base_len + 1 <= keep <= self.len`), restoring the exact recurrent state at `keep`.
    #[doc(hidden)]
    pub fn truncate_speculative(&mut self, keep: usize) -> Result<()> {
        self.truncate_speculative_no_eval(keep)?;
        crate::eval(&self.arrays())
    }

    /// As [`KvCache::truncate_speculative`] without calling `crate::eval` on recurrent caches,
    /// so multi-slot batch verification can drain all rejected slots' lazy rollbacks in one `eval`.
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
            return Err(Error::Unsupported(
                "truncate_speculative is not supported on Inkling2 shortconv caches".into(),
            ));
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
        self.len = keep;
        self.mm_trim();
        Ok(())
    }

    /// Capture a zero-KV-copy [`KvPrefixSnapshot`] at the current `self.len` boundary.
    /// Holds only evaluated recurrent state handles (`linear`, `qwen4_ple_conv`, `qwen4_prev_tokens`,
    /// `inkling2_conv`), leaving `layers` and `qwen4_idx_*` unshared for in-place `write_slice`.
    pub(crate) fn snapshot_prefix(&self) -> Result<KvPrefixSnapshot> {
        self.verify_prefix_stores(self.len)?;
        crate::eval(&self.arrays())?;
        Ok(KvPrefixSnapshot {
            len: self.len,
            mm_pos: self.mm_prefix(self.len),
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
        self.qwen4_ple_conv = snap.qwen4_ple_conv.clone();
        self.qwen4_prev_tokens = snap.qwen4_prev_tokens.clone();
        self.inkling2_conv = snap.inkling2_conv.clone();
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_last_res_hc = None;
        self.len = snap.len;
        self.mm_pos = snap.mm_pos.clone();
        self.mm_trim();
        Ok(())
    }

    /// Export a shareable Copy-on-Write [`KvSharedPrefix`] at the current `self.len` boundary.
    pub(crate) fn export_shared_prefix(&self) -> Result<KvSharedPrefix> {
        let snap = self.snapshot_prefix()?;
        let layers = self.export_shared_layers_at(snap.len)?;
        Ok(KvSharedPrefix {
            layers,
            qwen4_idx_k: self.qwen4_idx_k.clone(),
            qwen4_idx_pool: self.qwen4_idx_pool.clone(),
            mla_kv: self.mla_kv.clone(),
            snap,
            owner_id: self.radix_owner_id,
            shared_trunk: Arc::new(OnceLock::new()),
        })
    }

    /// Export a shareable Copy-on-Write [`KvSharedPrefix`] from an earlier [`KvPrefixSnapshot`]
    /// (`snap.len <= self.len`) whose KV rows `0..snap.len` remain intact in `self`.
    pub(crate) fn export_shared_from_snapshot(&self, snap: &KvPrefixSnapshot) -> Result<KvSharedPrefix> {
        let n = self.layers.len();
        if snap.linear.len() != n || snap.qwen4_ple_conv.len() != n || snap.inkling2_conv.len() != n {
            return Err(Error::InvalidArgument("KvPrefixSnapshot layer count mismatch".into()));
        }
        self.verify_prefix_stores(snap.len)?;
        crate::eval(&self.arrays())?;
        let layers = self.export_shared_layers_at(snap.len)?;
        Ok(KvSharedPrefix {
            layers,
            qwen4_idx_k: if snap.len == 0 { vec![None; n] } else { self.qwen4_idx_k.clone() },
            qwen4_idx_pool: if snap.len == 0 { vec![None; n] } else { self.qwen4_idx_pool.clone() },
            mla_kv: if snap.len == 0 { vec![None; n] } else { self.mla_kv.clone() },
            snap: snap.clone(),
            owner_id: self.radix_owner_id,
            shared_trunk: Arc::new(OnceLock::new()),
        })
    }

    /// Export a shareable Copy-on-Write [`KvSharedPrefix`] at `prefix_len <= self.len` on a
    /// pure-attention cache (`!self.has_recurrent_state()`).
    pub(crate) fn export_shared_stateless_at(&self, prefix_len: usize) -> Result<KvSharedPrefix> {
        if self.has_recurrent_state() {
            return Err(Error::Unsupported("export_shared_stateless_at requires a pure-attention cache".into()));
        }
        self.verify_prefix_stores(prefix_len)?;
        crate::eval(&self.arrays())?;
        let n = self.layers.len();
        let layers = self.export_shared_layers_at(prefix_len)?;
        Ok(KvSharedPrefix {
            layers,
            qwen4_idx_k: if prefix_len == 0 { vec![None; n] } else { self.qwen4_idx_k.clone() },
            qwen4_idx_pool: if prefix_len == 0 { vec![None; n] } else { self.qwen4_idx_pool.clone() },
            mla_kv: if prefix_len == 0 { vec![None; n] } else { self.mla_kv.clone() },
            snap: KvPrefixSnapshot {
                len: prefix_len,
                mm_pos: self.mm_prefix(prefix_len),
                linear: vec![None; n],
                qwen4_ple_conv: vec![None; n],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None; n],
            },
            owner_id: self.radix_owner_id,
            shared_trunk: Arc::new(OnceLock::new()),
        })
    }

    /// Adopt a cross-slot Copy-on-Write [`KvSharedPrefix`] in O(layers) with zero buffer copies.
    pub(crate) fn import_shared_prefix(&mut self, shared: &KvSharedPrefix) -> Result<()> {
        if self.config.window.is_some() {
            return Err(Error::Unsupported("shared prefix import is not supported on sliding-window KV caches".into()));
        }
        let n = self.layers.len();
        if shared.layers.len() != n || shared.mla_kv.len() != n || shared.snap.linear.len() != n {
            return Err(Error::InvalidArgument("KvSharedPrefix layer count mismatch".into()));
        }
        if self.try_adopt_shared_trunk(shared) {
            return Ok(());
        }
        self.clear_shared_trunk();
        self.poisoned = false;
        self.reserve = 0;
        self.layers = shared.layers.clone();
        self.qwen4_idx_k = shared.qwen4_idx_k.clone();
        self.qwen4_idx_pool = shared.qwen4_idx_pool.clone();
        self.mla_kv = shared.mla_kv.clone();
        self.linear = shared.snap.linear.clone();
        self.qwen4_ple_conv = shared.snap.qwen4_ple_conv.clone();
        self.qwen4_prev_tokens = shared.snap.qwen4_prev_tokens.clone();
        self.inkling2_conv = shared.snap.inkling2_conv.clone();
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.len = shared.snap.len;
        self.mm_pos = shared.snap.mm_pos.clone();
        self.mm_trim();
        Ok(())
    }
}

/// Canonical recurrent-state predicate shared by [`KvCache`] and [`KvSharedPrefix`].
pub(crate) fn arrays_have_recurrent_state(
    linear: &super::NewLinear,
    qwen4_ple_conv: &[Option<Array>],
    qwen4_prev_tokens: &[u32],
    inkling2_conv: &[Option<Array>],
) -> bool {
    linear.iter().any(Option::is_some)
        || qwen4_ple_conv.iter().any(Option::is_some)
        || !qwen4_prev_tokens.is_empty()
        || inkling2_conv.iter().any(Option::is_some)
}
