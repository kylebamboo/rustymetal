//! Zero-copy immutable shared KV prefix trunk (`SharedKvTrunk`) for multi-slot prefix sharing.
//!
//! Eligible full-history native-`F16` GQA caches hold an immutable `Arc<SharedKvTrunk>` (storing
//! evaluated `Array` K/V planes with zero cached raw `u64` GPU addresses) plus a logical
//! `trunk_len`, while `KvCache::layers` holds only the slot's private mutable tail covering
//! logical positions `trunk_len..len`. Trunk buffers are never mutated or donated to `WriteSlice`.

use super::{KvCache, KvLayer, KvPlane, NewKv};
use crate::array::Array;
use crate::layout::kv_head_stride;
use super::checkpoint::{KvPrefixSnapshot, KvSharedPrefix};
use std::sync::OnceLock;
use crate::{Dtype, Error, Result};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Minimum shared prefix length (tokens) eligible for zero-copy `SharedKvTrunk` / Radix-Trunk MMA.
pub(crate) const MIN_RADIX_TRUNK_LEN: usize = 128;

/// Maximum query rows per slot routed to the zero-copy 2-segment `T1` Split-K fallback
/// (`use_mma = false`) when a `SharedKvTrunk` is active (covers single-slot and low-`G`
/// speculative verification spans up to 32 rows without full trunk concatenation, while
/// keeping longer prefill chunks on tiled T1 flash prefill).
pub(crate) const RADIX_TRUNK_SEG_FALLBACK_MAX_TQ: usize = 32;

/// Global registry of live `SharedKvTrunk` instances (weak refs only; pruned on push and scrape)
/// for deduplicated `rustymetal:radix_trunk_resident_bytes` Prometheus reporting.
static LIVE_TRUNKS: Mutex<Vec<Weak<SharedKvTrunk>>> = Mutex::new(Vec::new());
static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate an opaque non-zero owner ID (`SharedScheduler` / model instance) for per-model
/// `rustymetal:model_radix_trunk_*` metrics without introducing `eval/kvcache -> serve` coupling.
pub(crate) fn next_radix_trunk_owner_id() -> u64 {
    NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Identity key for grouping batch-decode slots that share the exact same evaluated trunk planes
/// and logical extent on a given attention layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TrunkGroupKey {
    pub(crate) k_storage_ptr: usize,
    pub(crate) k_offset: usize,
    pub(crate) v_storage_ptr: usize,
    pub(crate) v_offset: usize,
    pub(crate) kv_hs: usize,
    pub(crate) kv_dtype: Dtype,
    pub(crate) trunk_len: usize,
    pub(crate) owner_id: u64,
}

/// Per-layer immutable view of a slot's shared KV trunk, passed as explicit `Prim` graph inputs.
#[derive(Clone)]
pub(crate) struct LayerTrunkView {
    pub(crate) k: Array,
    pub(crate) v: Array,
    pub(crate) trunk_len: usize,
    pub(crate) owner_id: u64,
    pub(crate) key: TrunkGroupKey,
}

/// Immutable, evaluated shared KV prefix trunk (`F16` full-history GQA, zero cached raw `u64`
/// GPU addresses). Shared by `Arc` across forked `KvCache` slots.
#[derive(Clone, Debug)]
pub(crate) struct SharedKvTrunk {
    layers: Vec<Option<(Array, Array)>>,
    trunk_len: usize,
    owner_id: u64,
}

impl SharedKvTrunk {
    /// Build a `SharedKvTrunk` when `layers` and `trunk_len` satisfy the Slice 3a native-`F16`
    /// full-history evaluated GQA eligibility lock. Returns `None` silently when ineligible.
    pub(crate) fn try_build(layers: &[Option<KvLayer>], trunk_len: usize, owner_id: u64) -> Option<Arc<Self>> {
        if trunk_len < MIN_RADIX_TRUNK_LEN || layers.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(layers.len());
        let mut any = false;
        for layer in layers {
            match layer {
                None => out.push(None),
                Some((KvPlane::Single(k), KvPlane::Single(v))) => {
                    if k.dtype() != Dtype::F16
                        || v.dtype() != Dtype::F16
                        || k.device() != v.device()
                        || k.ndim() != 4
                        || v.ndim() != 4
                        || k.shape()[0] != 1
                        || v.shape()[0] != 1
                        || k.shape()[1] != v.shape()[1]
                        || k.shape()[3] != v.shape()[3]
                        || k.shape()[2] < trunk_len
                        || v.shape()[2] < trunk_len
                        || k.storage().is_none()
                        || v.storage().is_none()
                    {
                        return None;
                    }
                    let k_hs = kv_head_stride(k.shape(), k.strides())?;
                    if kv_head_stride(v.shape(), v.strides()) != Some(k_hs) {
                        return None;
                    }
                    any = true;
                    out.push(Some((k.clone(), v.clone())));
                }
                Some(_) => return None,
            }
        }
        if !any {
            return None;
        }
        let arc = Arc::new(Self { layers: out, trunk_len, owner_id });
        let mut guard = LIVE_TRUNKS.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(Arc::downgrade(&arc));
        Some(arc)
    }

    pub(crate) fn trunk_len(&self) -> usize {
        self.trunk_len
    }

    pub(crate) fn layer(&self, i: usize) -> Option<(&Array, &Array)> {
        self.layers.get(i)?.as_ref().map(|(k, v)| (k, v))
    }

    pub(crate) fn layer_view(&self, i: usize, logical_trunk_len: usize, fallback_owner: u64) -> Option<LayerTrunkView> {
        if logical_trunk_len == 0 || logical_trunk_len > self.trunk_len {
            return None;
        }
        let (k, v) = self.layer(i)?;
        let ks = k.storage()?;
        let vs = v.storage()?;
        let kv_hs = kv_head_stride(k.shape(), k.strides())?;
        if kv_head_stride(v.shape(), v.strides()) != Some(kv_hs) {
            return None;
        }
        let owner_id = if self.owner_id != 0 { self.owner_id } else { fallback_owner };
        let key = TrunkGroupKey {
            k_storage_ptr: Arc::as_ptr(&ks) as usize,
            k_offset: k.offset(),
            v_storage_ptr: Arc::as_ptr(&vs) as usize,
            v_offset: v.offset(),
            kv_hs,
            kv_dtype: k.dtype(),
            trunk_len: logical_trunk_len,
            owner_id,
        };
        Some(LayerTrunkView { k: k.clone(), v: v.clone(), trunk_len: logical_trunk_len, owner_id, key })
    }

    pub(crate) fn to_kv_layers(&self) -> NewKv {
        self.layers
            .iter()
            .map(|l| l.as_ref().map(|(k, v)| (KvPlane::Single(k.clone()), KvPlane::Single(v.clone()))))
            .collect()
    }

    pub(crate) fn add_unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let mut total = 0usize;
        for (k, v) in self.layers.iter().flatten() {
            if let Some(s) = k.storage()
                && seen.insert(Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
            if let Some(s) = v.storage()
                && seen.insert(Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        }
        total
    }
}

/// Deduplicated resident bytes across all live `SharedKvTrunk` buffers in this process
/// (`rustymetal:radix_trunk_resident_bytes` Prometheus gauge).
pub(crate) fn radix_trunk_resident_bytes() -> u64 {
    let mut guard = LIVE_TRUNKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut seen = HashSet::new();
    let mut total = 0usize;
    guard.retain(|w| match w.upgrade() {
        Some(tr) => {
            total = total.saturating_add(tr.add_unique_bytes(&mut seen));
            true
        }
        None => false,
    });
    total as u64
}

/// Deduplicated resident bytes across live `SharedKvTrunk` buffers owned by `owner_id`
/// (`rustymetal:model_radix_trunk_resident_bytes` Prometheus gauge).
pub(crate) fn radix_trunk_resident_bytes_for_owner(owner_id: u64) -> u64 {
    if owner_id == 0 {
        return 0;
    }
    let mut guard = LIVE_TRUNKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut seen = HashSet::new();
    let mut total = 0usize;
    guard.retain(|w| match w.upgrade() {
        Some(tr) => {
            if tr.owner_id == owner_id {
                total = total.saturating_add(tr.add_unique_bytes(&mut seen));
            }
            true
        }
        None => false,
    });
    total as u64
}

fn add_array_unique_bytes(a: &Array, seen: &mut HashSet<usize>) -> usize {
    let mut cur = a.clone();
    loop {
        match (cur.storage(), cur.pending()) {
            (Some(s), _) => {
                return if seen.insert(Arc::as_ptr(&s) as usize) {
                    s.buffer().len()
                } else {
                    0
                };
            }
            (None, Some((crate::array::Prim::View, ins))) => cur = ins[0].clone(),
            _ => return crate::alloc::bucket(cur.size().saturating_mul(cur.dtype().size())),
        }
    }
}

impl KvCache {
    /// True when this cache currently references an immutable zero-copy [`SharedKvTrunk`].
    pub(crate) fn has_shared_trunk(&self) -> bool {
        self.shared_trunk.is_some()
    }

    /// Logical token count currently backed by the shared trunk (`0` when unshared).
    #[doc(hidden)]
    pub fn shared_trunk_len(&self) -> usize {
        self.trunk_len
    }

    /// Attach an opaque model/scheduler owner ID for per-model radix-trunk metrics scoping.
    pub(crate) fn set_radix_owner_id(&mut self, owner_id: u64) {
        self.radix_owner_id = owner_id;
    }

    /// Opaque model/scheduler owner ID attached to this cache (`0` when unowned).
    pub(crate) fn radix_owner_id(&self) -> u64 {
        self.radix_owner_id
    }

    /// Drop any lazily materialized logical `[trunk, tail]` views cached for public `stores()`/`planes()`.
    pub(crate) fn invalidate_logical_views(&mut self) {
        let _ = self.logical_views.take();
    }

    /// Lazily materialize and cache the full logical `[trunk, tail]` planes (`0..self.len`) for
    /// public `KvCache::planes` / `KvCache::stores` when a `SharedKvTrunk` is active.
    pub(super) fn logical_shared_planes(&self, layer: usize) -> Option<(&KvPlane, &KvPlane)> {
        if self.len == 0 || layer >= self.layers.len() {
            return None;
        }
        let slots = self
            .logical_views
            .get_or_init(|| (0..self.layers.len()).map(|_| std::sync::OnceLock::new()).collect());
        let cell = slots.get(layer)?;
        cell.get_or_init(|| {
            let (tk, tv) = match self.layers[layer].as_ref() {
                Some((KvPlane::Single(k), KvPlane::Single(v))) => (Some(k), Some(v)),
                None => (None, None),
                Some(_) => return None,
            };
            let (k, v) = self.materialize_layer_kv(layer, tk, tv, self.len).ok()??;
            Some((KvPlane::Single(k), KvPlane::Single(v)))
        })
        .as_ref()
        .map(|(k, v)| (k, v))
    }

    /// Per-layer immutable trunk view when `self` carries an eligible full-history native-`F16`
    /// shared trunk for layer `layer`.
    pub(crate) fn shared_trunk_for_layer(&self, layer: usize) -> Option<LayerTrunkView> {
        if self.poisoned
            || self.config.window.is_some()
            || self.effective_layer_quant(layer).is_some()
            || self.len < self.trunk_len
        {
            return None;
        }
        let tr = self.shared_trunk.as_ref()?;
        tr.layer_view(layer, self.trunk_len, self.radix_owner_id)
    }

    pub(crate) fn clear_shared_trunk(&mut self) {
        self.invalidate_dyadic();
        self.invalidate_logical_views();
        self.shared_trunk = None;
        self.trunk_len = 0;
    }

    /// Update `(shared_trunk, trunk_len)` and private tail layers when rewinding to `prefix_len`.
    /// For `prefix_len == 0`, drops the trunk and clears tails. For `1 <= prefix_len <= trunk_len`,
    /// clamps logical `trunk_len = prefix_len` and clears private tails without mutating the `Arc`.
    pub(crate) fn rewind_shared_trunk(&mut self, prefix_len: usize) {
        self.invalidate_logical_views();
        if self.shared_trunk.is_none() {
            return;
        }
        if prefix_len == 0 {
            self.clear_shared_trunk();
            self.layers.iter_mut().for_each(|l| *l = None);
        } else if prefix_len <= self.trunk_len {
            self.trunk_len = prefix_len;
            self.layers.iter_mut().for_each(|l| *l = None);
        }
    }

    /// Verify trunk and private tail row capacities cover `prefix_len`.
    pub(crate) fn verify_shared_trunk_stores(&self, prefix_len: usize) -> Result<()> {
        let Some(ref tr) = self.shared_trunk else {
            return Ok(());
        };
        if self.trunk_len > tr.trunk_len() || self.trunk_len > self.len {
            return Err(Error::Internal("shared KV trunk length invariant violated".into()));
        }
        for (k, v) in tr.layers.iter().flatten() {
            if k.shape()[2] < self.trunk_len || v.shape()[2] < self.trunk_len {
                return Err(Error::Internal("shared KV trunk store shorter than trunk_len".into()));
            }
        }
        if prefix_len > self.trunk_len {
            let tail_need = prefix_len - self.trunk_len;
            for (layer_idx, trunk_layer) in tr.layers.iter().enumerate() {
                if trunk_layer.is_none() {
                    continue;
                }
                let Some((k, v)) = self.layers[layer_idx].as_ref() else {
                    return Err(Error::Internal("shared KV private tail missing past trunk_len".into()));
                };
                k.verify_rows(tail_need)?;
                v.verify_rows(tail_need)?;
            }
        }
        Ok(())
    }

    /// Raw-bit concatenate `[trunk[0..trunk_len], tail[0..total_len - trunk_len]]` for layer `i`
    /// in absolute key order (`0..total_len`). Preserves exact stored bits for `T2 Exact`,
    /// persistence, context shift, and re-export past `trunk_len`.
    pub(crate) fn materialize_layer_kv(
        &self,
        i: usize,
        tail_k: Option<&Array>,
        tail_v: Option<&Array>,
        total_len: usize,
    ) -> Result<Option<(Array, Array)>> {
        if total_len == 0 {
            return Ok(None);
        }
        let Some(ref tr) = self.shared_trunk else {
            return match (tail_k, tail_v) {
                (Some(k), Some(v)) => Ok(Some((k.try_slice(2, 0, total_len)?, v.try_slice(2, 0, total_len)?))),
                _ => Ok(None),
            };
        };
        let Some((tk, tv)) = tr.layer(i) else {
            return Ok(None);
        };
        let keep_trunk = total_len.min(self.trunk_len);
        let k_head = tk.try_slice(2, 0, keep_trunk)?;
        let v_head = tv.try_slice(2, 0, keep_trunk)?;
        if total_len <= self.trunk_len {
            return Ok(Some((k_head, v_head)));
        }
        let tail_need = total_len - self.trunk_len;
        let (Some(bk), Some(bv)) = (tail_k, tail_v) else {
            return Err(Error::Internal("missing private KV tail rows past shared trunk".into()));
        };
        let k_tail = bk.try_slice(2, 0, tail_need)?;
        let v_tail = bv.try_slice(2, 0, tail_need)?;
        Ok(Some((
            Array::try_concatenate(&[&k_head, &k_tail], 2)?,
            Array::try_concatenate(&[&v_head, &v_tail], 2)?,
        )))
    }

    /// Export contiguous evaluated `NewKv` layers for `0..prefix_len`, reusing `SharedKvTrunk`
    /// zero-copy when `prefix_len <= trunk_len` and materializing `[trunk, tail]` otherwise.
    pub(crate) fn export_shared_layers_at(&self, prefix_len: usize) -> Result<NewKv> {
        if let Some(dyadic) = &self.dyadic {
            dyadic.drop_pending_routes();
        }
        let n = self.layers.len();
        if prefix_len == 0 {
            return Ok(vec![None; n]);
        }
        let Some(ref tr) = self.shared_trunk else {
            return Ok(self.layers.clone());
        };
        if prefix_len <= self.trunk_len {
            return Ok(tr.to_kv_layers());
        }
        let mut out = Vec::with_capacity(n);
        let mut to_eval = Vec::with_capacity(n * 2);
        for i in 0..n {
            let (tk, tv) = match &self.layers[i] {
                Some((KvPlane::Single(k), KvPlane::Single(v))) => (Some(k), Some(v)),
                None => (None, None),
                Some(_) => return Err(Error::Internal("unexpected TQ4 plane on shared-trunk cache".into())),
            };
            match self.materialize_layer_kv(i, tk, tv, prefix_len)? {
                Some((k, v)) => out.push(Some((KvPlane::Single(k), KvPlane::Single(v)))),
                None => out.push(None),
            }
        }
        for (k, v) in out.iter().flatten() {
            k.push_arrays(&mut to_eval);
            v.push_arrays(&mut to_eval);
        }
        crate::eval(&to_eval)?;
        Ok(out)
    }

    /// Attempt to adopt `shared` as a zero-copy `SharedKvTrunk` on `self`. Returns `true` when
    /// adopted (leaving `self.layers` empty for private tails); returns `false` silently when
    /// ineligible so `import_shared_prefix` falls back to standard CoW array sharing.
    pub(crate) fn try_adopt_shared_trunk(&mut self, shared: &super::checkpoint::KvSharedPrefix) -> bool {
        if !self.allow_shared_trunk
            || self.config.window.is_some()
            || self.config.quant.is_some()
            || self.config.store_dtype.is_some_and(|d| d != Dtype::F16)
            || shared.has_recurrent_state()
            || shared.mla_kv.iter().any(Option::is_some)
            || shared.qwen4_idx_k.iter().any(Option::is_some)
            || shared.qwen4_idx_pool.iter().any(Option::is_some)
            || shared.snapshot().len < MIN_RADIX_TRUNK_LEN
        {
            return false;
        }
        let Some(trunk) = shared.get_or_init_shared_trunk(self.radix_owner_id) else {
            return false;
        };
        let n = self.layers.len();
        self.invalidate_logical_views();
        self.poisoned = false;
        self.reserve = 0;
        self.shared_trunk = Some(trunk);
        self.trunk_len = shared.snapshot().len;
        self.layers = vec![None; n];
        self.qwen4_idx_k = vec![None; n];
        self.qwen4_idx_pool = vec![None; n];
        self.mla_kv = vec![None; n];
        self.linear = vec![None; n];
        self.qwen4_ple_conv = vec![None; n];
        self.qwen4_prev_tokens.clear();
        self.inkling2_conv = vec![None; n];
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.qwen4_last_res_hc = None;
        self.len = shared.snapshot().len;
        self.mm_pos = shared.snapshot().mm_pos.clone();
        self.first_media_pos = shared.snapshot().first_media_pos;
        self.mm_trim();
        true
    }

    /// Add every distinct underlying storage buffer owned or referenced by this cache (including
    /// any `SharedKvTrunk`, private tails, MLA/indexer stores, and recurrent states) into `seen`,
    /// returning the newly counted bytes. Deduplicates shared buffers across caches by `Arc<Storage>`.
    pub fn add_unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let mut total = self.dyadic.as_ref().map_or(0, |state| state.add_unique_bytes(seen));
        if let Some(ref tr) = self.shared_trunk {
            total = total.saturating_add(tr.add_unique_bytes(seen));
        }
        for a in self.arrays() {
            total = total.saturating_add(add_array_unique_bytes(a, seen));
        }
        if let Some(views) = self.logical_views.get() {
            let mut arrs = Vec::new();
            for cell in views {
                if let Some(Some((k, v))) = cell.get() {
                    k.push_arrays(&mut arrs);
                    v.push_arrays(&mut arrs);
                }
            }
            for a in arrs {
                total = total.saturating_add(add_array_unique_bytes(a, seen));
            }
        }
        total
    }

    /// Single-slot attention when `self.shared_trunk` is active:
    /// - `ExecMode::Fast` GPU decode / speculative verification (`t <= RADIX_TRUNK_SEG_FALLBACK_MAX_TQ`,
    ///   `D in {64, 128, 256}`, `F16` trunk): runs zero-copy 2-segment `T1` Split-K (`use_mma = false`,
    ///   zero `O(N)` concat cliff and zero MMA dispatch-counter increment).
    /// - `ExecMode::Exact`, CPU, or longer prefill (`t > 32`): raw-bit concatenates `[trunk, tail]` in
    ///   absolute key order and delegates to the matching operator (`0-ULP` on Exact).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_over_shared_trunk(
        &self,
        layer: usize,
        q: &Array,
        tail_k: &Array,
        tail_v: &Array,
        t: usize,
        scale: f32,
        layer_window: u32,
        attn: crate::AttnImpl,
        fast_attn: bool,
    ) -> Result<Array> {
        let offset = self.len;
        let need = offset + t;
        let h = q.shape()[1];
        let d = q.shape()[3];
        if let Some(tv) = self.shared_trunk_for_layer(layer)
            && fast_attn
            && q.device() == crate::Device::Gpu
            && t <= RADIX_TRUNK_SEG_FALLBACK_MAX_TQ
            && matches!(d, 64 | 128 | 256)
            && tv.k.dtype() == Dtype::F16
            && matches!(q.dtype(), Dtype::F16 | Dtype::F32)
        {
            let mut meta_u32 = Vec::with_capacity(t * 4);
            let mut max_tail_vis = 0u32;
            for ti in 0..t {
                let k_end = offset + ti + 1;
                let k_start = if layer_window > 0 { k_end.saturating_sub(layer_window as usize) } else { 0 };
                let tail_vis = k_end.saturating_sub(tv.trunk_len.max(k_start));
                max_tail_vis = max_tail_vis.max(tail_vis as u32);
                meta_u32.push(0u32); // slot 0
                meta_u32.push(u32::try_from(k_start).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?);
                meta_u32.push(u32::try_from(k_end).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?);
                meta_u32.push(u32::try_from(tv.trunk_len).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?);
            }
            let meta = Array::from_indices(&meta_u32, &[t, 4], crate::Device::Gpu)?;
            let out = Array::try_fast_radix_trunk_decode_batch_owned(
                q,
                &meta,
                &tv.k,
                &tv.v,
                std::slice::from_ref(tail_k),
                std::slice::from_ref(tail_v),
                scale,
                tv.trunk_len,
                max_tail_vis,
                false,
                tv.owner_id,
            )?;
            return out.try_reshape(&[1, t, h, d])?.try_transpose(&[0, 2, 1, 3]);
        }

        // Exact (T2), CPU, or multi-row prefill (`t > 4`): raw-bit reassemble `[trunk, tail]` in
        // absolute key order and run the matching full-cache operator (`0-ULP` on Exact).
        let (kb, vb) = self
            .materialize_layer_kv(layer, Some(tail_k), Some(tail_v), need)?
            .ok_or_else(|| Error::Internal("missing shared trunk KV planes during materialize".into()))?;
        let use_t1_prefill = fast_attn && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512);
        let use_t1_decode_splitk = fast_attn && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ && matches!(d, 64 | 128 | 256 | 512);
        let use_t1 = use_t1_prefill || use_t1_decode_splitk;
        let w0 = match (layer_window as usize, attn) {
            (w, crate::AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
            (w, crate::AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
            _ => 0,
        };
        let sub_off = u32::try_from(offset - w0).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let ks = kb.try_slice(2, w0, need)?;
        let vs = vb.try_slice(2, w0, need)?;
        let mask = crate::AttnMask::Causal { offset: sub_off, window: layer_window };
        if use_t1 {
            Array::try_fast_flash_attention(q, &ks, &vs, scale, mask)
        } else {
            attn.attend(q, &ks, &vs, scale, mask)
        }
    }

    #[doc(hidden)]
    pub fn export_shared_prefix_for_test(&self) -> Result<super::KvSharedPrefix> {
        self.export_shared_prefix()
    }

    #[doc(hidden)]
    pub fn export_shared_stateless_at_for_test(&self, prefix_len: usize) -> Result<super::KvSharedPrefix> {
        self.export_shared_stateless_at(prefix_len)
    }

    #[doc(hidden)]
    pub fn import_shared_prefix_for_test(&mut self, shared: &super::KvSharedPrefix) -> Result<()> {
        self.import_shared_prefix(shared)
    }

    #[doc(hidden)]
    pub fn forget_stateless_for_test(&mut self) -> Result<()> {
        self.forget_stateless()
    }

    #[doc(hidden)]
    pub fn shift_context_for_test(&mut self, model: &crate::nn::LlamaModel, n_keep: usize, n_discard: usize) -> Result<()> {
        self.shift_context(model, n_keep, n_discard)
    }

    #[doc(hidden)]
    pub fn persist_roundtrip_for_test(&self, model: &crate::nn::LlamaModel, dev: crate::Device) -> Result<KvCache> {
        let mut buf = Vec::new();
        {
            let mut w = super::persist::StateWriter::new(&mut buf);
            self.write_state(&mut w)?;
        }
        let mut out = model.new_cache_with(*self.config())?;
        let mut r = super::persist::StateReader::new(std::io::Cursor::new(&buf));
        out.read_state(&mut r, dev)?;
        Ok(out)
    }

    #[doc(hidden)]
    pub fn shared_trunk_layer_bits_for_test(&self, layer: usize) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let Some(ref tr) = self.shared_trunk else { return Ok(None) };
        let Some((k, v)) = tr.layer(layer) else { return Ok(None) };
        Ok(Some((k.to_bits()?, v.to_bits()?)))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[path = "shared_trunk_tests.rs"]
mod tests;

impl KvCache {
    /// Export a shareable Copy-on-Write [`KvSharedPrefix`] at the current `self.len` boundary.
    pub(crate) fn export_shared_prefix(&self) -> Result<KvSharedPrefix> {
        let snap = self.snapshot_prefix()?;
        let layers = self.export_shared_layers_at(snap.len)?;
        Ok(KvSharedPrefix {
            layers,
            layer_layouts: self.layer_layouts.clone(),
            ring_highwater: self.ring_end(),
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
        if let Some(dyadic) = &self.dyadic {
            dyadic.drop_pending_routes();
        }
        crate::eval(&self.arrays())?;
        let layers = self.export_shared_layers_at(snap.len)?;
        Ok(KvSharedPrefix {
            layers,
            layer_layouts: self.layer_layouts.clone(),
            ring_highwater: self.ring_end(),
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
        if let Some(dyadic) = &self.dyadic {
            dyadic.drop_pending_routes();
        }
        crate::eval(&self.arrays())?;
        let n = self.layers.len();
        let layers = self.export_shared_layers_at(prefix_len)?;
        Ok(KvSharedPrefix {
            layers,
            layer_layouts: self.layer_layouts.clone(),
            ring_highwater: self.ring_end(),
            qwen4_idx_k: if prefix_len == 0 { vec![None; n] } else { self.qwen4_idx_k.clone() },
            qwen4_idx_pool: if prefix_len == 0 { vec![None; n] } else { self.qwen4_idx_pool.clone() },
            mla_kv: if prefix_len == 0 { vec![None; n] } else { self.mla_kv.clone() },
            snap: KvPrefixSnapshot {
                deepseek41: None,
                len: prefix_len,
                mm_pos: self.mm_prefix(prefix_len),
                first_media_pos: self.first_media_prefix(prefix_len),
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
        if shared.layer_layouts != self.layer_layouts || shared.layers.len() != n || shared.mla_kv.len() != n || shared.snap.linear.len() != n {
            return Err(Error::InvalidArgument("KvSharedPrefix layer count mismatch".into()));
        }
        self.check_deepseek41(shared.snap.deepseek41.is_some())?;
        shared.verify_prefix_layers(self, shared.snap.len)?;
        if self.try_adopt_shared_trunk(shared) {
            self.invalidate_dyadic();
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
        self.deepseek41 = shared.snap.deepseek41.clone();
        self.qwen4_ple_conv = shared.snap.qwen4_ple_conv.clone();
        self.qwen4_prev_tokens = shared.snap.qwen4_prev_tokens.clone();
        self.inkling2_conv = shared.snap.inkling2_conv.clone();
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.rewind_sealed_planes(shared.snap.len);
        self.len = shared.snap.len;
        self.ring_highwater = if self.len > 0 && self.has_swa_rings() { shared.ring_highwater } else { 0 };
        self.mm_pos = shared.snap.mm_pos.clone();
        self.first_media_pos = shared.snap.first_media_pos;
        self.mm_trim();
        Ok(())
    }
}
