//! Refcounted block-table paged KV cache pool (Plan E).
//!
//! Allocates fixed-size physical blocks (`default = 256` tokens) per layer in unified memory
//! (`[num_blocks, Hkv, block_size, D]`) with Copy-on-Write reference counting for prefix sharing
//! across concurrent serving slots.
//!
//! Safety & memory invariants:
//! - [`BlockAllocator`] is encapsulated in a poison-recovering `Arc<Mutex<BlockAllocator>>`.
//! - [`PagedSeq`] (aliased as [`SeqBlocks`]) owns its physical blocks via RAII `Drop`, so any
//!   early `?`, panic, or eviction returns every block to the free list.
//! - [`PagedWriteTx`] performs two-phase atomic appends using in-place `Prim::PagedKvCopyBlock`
//!   and `Prim::PagedKvWrite` (zero full-pool copy on GPU): newly allocated CoW/tail blocks stay
//!   isolated until `eval()` completes, `old_id`s are released only after `InFlight::wait()`, and
//!   dropping an uncommitted transaction frees only the newly allocated blocks.
//! - [`PagedKvPool::try_attention_layer`] / [`PagedKvPool::try_attention_layer_batch`] dispatch
//!   exact full-mode `Prim::KvAttentionPaged` (0-ULP GPU == CPU == contiguous `try_kv_attention`),
//!   strictly bounding `j < seq.len` (Invariant I1: stale tail rows are never read).

use super::pool_alloc::lock_alloc;
pub use super::pool_alloc::{BlockAllocator, PagedSeq, SeqBlocks};
use crate::{Array, AttnImpl, Device, Dtype, Error, Result};
use std::sync::{Arc, Mutex};

/// Default logical tokens per physical KV block (`256`).
pub const KV_BLOCK_SIZE: usize = 256;

/// Two-phase RAII write transaction returned by [`PagedKvPool::begin_append`].
///
/// Allocates new CoW and tail blocks up front while retaining old CoW blocks until `eval()`
/// completes in [`PagedWriteTx::commit`]. Dropping before `commit()` (or on any error) frees
/// only the newly allocated blocks and leaves `seq` and sibling blocks bit-identical.
pub struct PagedWriteTx<'a> {
    pool: &'a mut PagedKvPool,
    seq: &'a mut PagedSeq,
    start_pos: usize,
    t: usize,
    first_blk: usize,
    need_blocks: usize,
    cow_new: Vec<(usize, u32, u32)>,
    new_tail: Vec<u32>,
    target_blocks: Vec<u32>,
    write_block_ids: Option<Array>,
    pending_k: Vec<Array>,
    pending_v: Vec<Array>,
    written_layers: Vec<bool>,
    committed: bool,
}

impl<'a> PagedWriteTx<'a> {
    /// Read-only access to the underlying [`PagedKvPool`] during the transaction.
    pub fn pool(&self) -> &PagedKvPool {
        self.pool
    }

    /// Target physical block IDs for `seq` once committed (read-only inspection).
    pub fn target_blocks(&self) -> &[u32] {
        &self.target_blocks
    }

    /// Encode an in-place scatter write of `k_new`, `v_new` (`[1, Hkv, t, D]`) for `layer`.
    pub fn write_layer(&mut self, layer: usize, k_new: &Array, v_new: &Array) -> Result<()> {
        if layer >= self.pool.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.pool.layers)));
        }
        if self.written_layers[layer] {
            return Err(Error::InvalidArgument(format!("PagedWriteTx: layer {layer} already written")));
        }
        let &[b, h, t, d] = k_new.shape() else {
            return Err(Error::InvalidArgument(format!("write_layer: k_new {:?} not 4-D", k_new.shape())));
        };
        if b != 1 || h != self.pool.hkv || t != self.t || d != self.pool.head_dim || v_new.shape() != k_new.shape() {
            return Err(Error::InvalidArgument("write_layer: k_new/v_new shape mismatch".into()));
        }
        if k_new.device() != self.pool.device || v_new.device() != self.pool.device {
            return Err(Error::InvalidArgument("write_layer: k_new/v_new device mismatch".into()));
        }
        if t == 0 {
            self.written_layers[layer] = true;
            return Ok(());
        }
        for &phys in &self.target_blocks[self.first_blk..self.need_blocks] {
            self.pool.check_writable_block(phys)?;
        }
        let k_dt = if k_new.dtype() != self.pool.dtype { k_new.try_astype(self.pool.dtype)? } else { k_new.clone() };
        let v_dt = if v_new.dtype() != self.pool.dtype { v_new.try_astype(self.pool.dtype)? } else { v_new.clone() };
        let bids = self
            .write_block_ids
            .as_ref()
            .ok_or_else(|| Error::Internal("PagedWriteTx: missing block_ids for non-empty append".into()))?;
        let next_k = Array::try_paged_kv_write(&self.pending_k[layer], &k_dt, bids, self.pool.block_size, self.start_pos)?;
        let next_v = Array::try_paged_kv_write(&self.pending_v[layer], &v_dt, bids, self.pool.block_size, self.start_pos)?;
        self.pending_k[layer] = next_k;
        self.pending_v[layer] = next_v;
        self.written_layers[layer] = true;
        Ok(())
    }

    /// Evaluate all pending CoW block copies and layer writes, wait for completion, commit
    /// `seq.blocks`/`seq.len`, and only then release superseded CoW blocks.
    pub fn commit(mut self) -> Result<()> {
        if self.t > 0 && !self.written_layers.iter().all(|&w| w) {
            return Err(Error::InvalidArgument(
                "PagedWriteTx: not all layers written before commit".into(),
            ));
        }
        if self.t > 0 || !self.cow_new.is_empty() {
            for l in 0..self.pool.layers {
                if !self.pool.k_pool[l].donatable(2, 1) || !self.pool.v_pool[l].donatable(2, 1) {
                    return Err(Error::InvalidArgument(
                        "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live"
                            .into(),
                    ));
                }
            }
            let mut refs: Vec<&Array> = Vec::with_capacity(self.pool.layers * 2);
            for l in 0..self.pool.layers {
                refs.push(&self.pending_k[l]);
                refs.push(&self.pending_v[l]);
            }
            // Waits for InFlight GPU command buffers before returning Ok(()).
            crate::eval(&refs)?;
        }
        self.pool.k_pool = std::mem::take(&mut self.pending_k);
        self.pool.v_pool = std::mem::take(&mut self.pending_v);
        self.seq.blocks = std::mem::take(&mut self.target_blocks);
        self.seq.len = self.start_pos + self.t;
        if !self.cow_new.is_empty() {
            let mut alloc = lock_alloc(&self.pool.alloc);
            for &(_, old_id, _) in &self.cow_new {
                let _ = alloc.release(old_id);
            }
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for PagedWriteTx<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut alloc = lock_alloc(&self.pool.alloc);
        for &(_, _, new_id) in &self.cow_new {
            let _ = alloc.release(new_id);
        }
        for &nid in &self.new_tail {
            let _ = alloc.release(nid);
        }
    }
}

/// Multi-layer paged KV pool (`[num_blocks, Hkv, block_size, D]` per layer).
pub struct PagedKvPool {
    layers: usize,
    hkv: usize,
    head_dim: usize,
    block_size: usize,
    dtype: Dtype,
    device: Device,
    alloc: Arc<Mutex<BlockAllocator>>,
    k_pool: Vec<Array>,
    v_pool: Vec<Array>,
}

impl PagedKvPool {
    /// Allocate a zero-initialized `PagedKvPool` on `device`.
    pub fn new(
        layers: usize,
        num_blocks: usize,
        hkv: usize,
        block_size: usize,
        head_dim: usize,
        dtype: Dtype,
        device: Device,
    ) -> Result<Self> {
        if layers == 0 || num_blocks == 0 || hkv == 0 || block_size == 0 || head_dim == 0 {
            return Err(Error::InvalidArgument("PagedKvPool dimensions must be non-zero".into()));
        }
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(num_blocks)?));
        let zero = Array::from_slice(&[0.0f32], &[1], device)?.try_astype(dtype)?;
        let shape = [num_blocks, hkv, block_size, head_dim];
        let mut k_pool = Vec::with_capacity(layers);
        let mut v_pool = Vec::with_capacity(layers);
        for _ in 0..layers {
            let kb = zero.try_broadcast_to(&shape)?.try_contiguous()?;
            let vb = zero.try_broadcast_to(&shape)?.try_contiguous()?;
            crate::eval(&[&kb, &vb])?;
            k_pool.push(kb);
            v_pool.push(vb);
        }
        Ok(PagedKvPool { layers, hkv, head_dim, block_size, dtype, device, alloc, k_pool, v_pool })
    }

    /// Check that `model` and `cfg` are eligible for [`PagedKvPool`] (stateless uniform full-causal
    /// GQA, full-mode non-quantised KV). Fails closed with pinned [`Error::Unsupported`] diagnostics.
    pub fn check_eligible(model: &crate::nn::LlamaModel, cfg: &super::KvCacheConfig) -> Result<()> {
        let has_recurrent = model.qwen4.is_some()
            || model.inkling2.is_some()
            || model.glm5.is_some()
            || model.nemotron_h.is_some()
            || model.nemochonk.is_some()
            || model.layers.iter().any(|l| !matches!(l.mixer, crate::nn::Mixer::Attention(_)));
        if has_recurrent {
            return Err(Error::Unsupported(
                "paged_kv: model has recurrent state; paged KV is not supported".into(),
            ));
        }
        let non_full_model = model.config.sliding_window.is_some()
            || model.config.layer_attn.is_some()
            || model.gpt_oss.is_some()
            || model.gemma4.is_some()
            || model.muse.is_some()
            || model.deepseek2.is_some()
            || model.nanbeige.is_some()
            || model.llama4.as_ref().is_some_and(|l4| l4.config.attn_chunk_size > 0);
        if non_full_model || cfg.window.is_some() || cfg.sinks > 0 || cfg.quant.is_some() {
            return Err(Error::Unsupported(
                "paged_kv: only full-mode non-quantised KV is supported".into(),
            ));
        }
        Ok(())
    }

    /// Check that an existing [`super::KvCache`] is eligible for paged KV.
    ///
    /// Note: callers holding a [`crate::nn::LlamaModel`] must also call [`Self::check_eligible`]
    /// to reject model-level sliding-window, MLA, or non-uniform attention layouts before any
    /// tokens have populated `cache`.
    pub fn check_cache_eligible(cache: &super::KvCache) -> Result<()> {
        if cache.has_recurrent_state() {
            return Err(Error::Unsupported(
                "paged_kv: model has recurrent state; paged KV is not supported".into(),
            ));
        }
        let cfg = cache.config();
        if cache.mla_kv.iter().any(Option::is_some)
            || cfg.window.is_some()
            || cfg.sinks > 0
            || cfg.quant.is_some()
        {
            return Err(Error::Unsupported(
                "paged_kv: only full-mode non-quantised KV is supported".into(),
            ));
        }
        Ok(())
    }

    /// Create a [`PagedKvPool`] matching `model` and `cfg` after enforcing [`Self::check_eligible`].
    pub fn for_model(
        model: &crate::nn::LlamaModel,
        num_blocks: usize,
        block_size: usize,
        cfg: &super::KvCacheConfig,
    ) -> Result<Self> {
        Self::check_eligible(model, cfg)?;
        cfg.validate(model.config.head_dim)?;
        let c = &model.config;
        let dt = cfg.store_dt(model.norm.weight.dtype());
        Self::new(c.num_layers, num_blocks, c.num_kv_heads, block_size, c.head_dim, dt, model.device)
    }

    /// Create a new empty RAII [`PagedSeq`] bound to this pool.
    pub fn new_seq(&self) -> PagedSeq {
        PagedSeq::empty(Arc::clone(&self.alloc), self.block_size)
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn hkv(&self) -> usize {
        self.hkv
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn num_blocks(&self) -> usize {
        lock_alloc(&self.alloc).capacity()
    }

    pub fn num_free(&self) -> usize {
        lock_alloc(&self.alloc).num_free()
    }

    pub fn used_blocks(&self) -> usize {
        lock_alloc(&self.alloc).used_blocks()
    }

    pub fn refcount(&self, block_id: u32) -> u32 {
        lock_alloc(&self.alloc).refcount(block_id)
    }

    /// Total logical byte footprint of K and V pools across all layers and blocks.
    pub fn bytes(&self) -> usize {
        self.single_block_bytes().saturating_mul(self.num_blocks())
    }

    /// Logical byte footprint of one physical block across K and V and all layers.
    pub fn single_block_bytes(&self) -> usize {
        2usize
            .saturating_mul(self.layers)
            .saturating_mul(self.hkv)
            .saturating_mul(self.block_size)
            .saturating_mul(self.head_dim)
            .saturating_mul(self.dtype.size())
    }

    /// Read-only access to layer `layer`'s backing K pool `[num_blocks, Hkv, block_size, D]`.
    pub fn k_pool(&self, layer: usize) -> Result<&Array> {
        self.k_pool
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)))
    }

    /// Read-only access to layer `layer`'s backing V pool `[num_blocks, Hkv, block_size, D]`.
    pub fn v_pool(&self, layer: usize) -> Result<&Array> {
        self.v_pool
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)))
    }

    /// Verify that physical block `phys` is uniquely owned (`refcount == 1`) before writing.
    pub fn check_writable_block(&self, phys: u32) -> Result<()> {
        let alloc = lock_alloc(&self.alloc);
        let rc = alloc.refcount(phys);
        if (phys as usize) >= alloc.capacity() || rc != 1 {
            return Err(Error::InvalidArgument(format!(
                "PagedKvPool: write to shared or freed block {phys} (refcount={rc})"
            )));
        }
        Ok(())
    }

    /// Begin a two-phase atomic append of `t` tokens onto `seq`.
    ///
    /// Allocates unique blocks for any CoW-shared existing blocks in the write range plus any
    /// new tail blocks, encodes single-block CoW copies, and returns a [`PagedWriteTx`].
    /// Superseded CoW blocks stay retained until [`PagedWriteTx::commit`] finishes `eval()`.
    pub fn begin_append<'a>(&'a mut self, seq: &'a mut PagedSeq, t: usize) -> Result<PagedWriteTx<'a>> {
        if !Arc::ptr_eq(&seq.alloc, &self.alloc) {
            return Err(Error::InvalidArgument("PagedKvPool: sequence belongs to a different pool".into()));
        }
        let bs = self.block_size;
        let off = seq.len;
        if off > seq.blocks.len().saturating_mul(bs) {
            return Err(Error::InvalidArgument(format!(
                "paged_kv: seq.len {off} exceeds blocks*block_size {}",
                seq.blocks.len() * bs
            )));
        }
        let end = off
            .checked_add(t)
            .ok_or_else(|| Error::InvalidArgument("begin_append: token length overflow".into()))?;
        let first_blk = off / bs;
        let need_blocks = end.div_ceil(bs);

        let (cow_new, new_tail) = if t == 0 {
            (Vec::new(), Vec::new())
        } else {
            let mut alloc = lock_alloc(&self.alloc);
            let mut cow_targets: Vec<(usize, u32)> = Vec::new();
            for (blk_idx, &id) in seq.blocks.iter().enumerate().take(need_blocks).skip(first_blk) {
                let rc = alloc.refcount(id);
                if rc == 0 {
                    return Err(Error::InvalidArgument(format!(
                        "PagedKvPool: write to shared or freed block {id} (refcount=0)"
                    )));
                }
                if rc > 1 {
                    cow_targets.push((blk_idx, id));
                }
            }
            let extra_blocks = need_blocks.saturating_sub(seq.blocks.len());
            let total_needed = cow_targets.len().saturating_add(extra_blocks);
            if total_needed > alloc.num_free() {
                return Err(Error::Unsupported(format!(
                    "PagedKvPool exhausted (need {total_needed} blocks, {} free)",
                    alloc.num_free()
                )));
            }
            let mut cow_new: Vec<(usize, u32, u32)> = Vec::with_capacity(cow_targets.len());
            let mut new_tail: Vec<u32> = Vec::with_capacity(extra_blocks);
            let rollback = |a: &mut BlockAllocator, cow: &[(usize, u32, u32)], tail: &[u32]| {
                for &(_, _, nid) in cow {
                    let _ = a.release(nid);
                }
                for &nid in tail {
                    let _ = a.release(nid);
                }
            };
            for &(blk_idx, old_id) in &cow_targets {
                match alloc.alloc() {
                    Ok(new_id) => cow_new.push((blk_idx, old_id, new_id)),
                    Err(e) => {
                        rollback(&mut alloc, &cow_new, &new_tail);
                        return Err(e);
                    }
                }
            }
            for _ in 0..extra_blocks {
                match alloc.alloc() {
                    Ok(new_id) => new_tail.push(new_id),
                    Err(e) => {
                        rollback(&mut alloc, &cow_new, &new_tail);
                        return Err(e);
                    }
                }
            }
            (cow_new, new_tail)
        };

        let mut target_blocks = seq.blocks.clone();
        for &(blk_idx, _, new_id) in &cow_new {
            target_blocks[blk_idx] = new_id;
        }
        target_blocks.extend_from_slice(&new_tail);

        let rollback_on_err = |alloc: &Mutex<BlockAllocator>, cow: &[(usize, u32, u32)], tail: &[u32]| {
            let mut a = lock_alloc(alloc);
            for &(_, _, nid) in cow {
                let _ = a.release(nid);
            }
            for &nid in tail {
                let _ = a.release(nid);
            }
        };

        let mut pending_k = self.k_pool.clone();
        let mut pending_v = self.v_pool.clone();
        for &(_, old_id, new_id) in &cow_new {
            for l in 0..self.layers {
                let res = (|| -> Result<()> {
                    pending_k[l] = Array::try_paged_kv_copy_block(&pending_k[l], old_id, new_id)?;
                    pending_v[l] = Array::try_paged_kv_copy_block(&pending_v[l], old_id, new_id)?;
                    Ok(())
                })();
                if let Err(e) = res {
                    rollback_on_err(&self.alloc, &cow_new, &new_tail);
                    return Err(e);
                }
            }
        }

        let write_block_ids = if t > 0 {
            let slice = &target_blocks[first_blk..need_blocks];
            match Array::from_indices(slice, &[slice.len()], self.device) {
                Ok(a) => Some(a),
                Err(e) => {
                    rollback_on_err(&self.alloc, &cow_new, &new_tail);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let layers = self.layers;
        Ok(PagedWriteTx {
            pool: self,
            seq,
            start_pos: off,
            t,
            first_blk,
            need_blocks,
            cow_new,
            new_tail,
            target_blocks,
            write_block_ids,
            pending_k,
            pending_v,
            written_layers: vec![false; layers],
            committed: false,
        })
    }

    /// Exact full-mode attention of `q` `[1, H, Tq, D]` over `seq` in `layer` via block table
    /// (`Prim::KvAttentionPaged`, 0-ULP GPU == CPU == contiguous `try_kv_attention`).
    /// Refuses non-`Exact` attention implementations with no silent fallback to `gather_layer`.
    pub fn try_attention_layer(
        &self,
        layer: usize,
        seq: &PagedSeq,
        q: &Array,
        scale: f32,
        offset: u32,
        attn: AttnImpl,
    ) -> Result<Array> {
        self.try_attention_layer_batch(layer, &[seq], q, scale, &[offset], attn)
    }

    /// Exact full-mode batched ragged attention of `q` `[B, H, Tq, D]` over `seqs` (`len == B`)
    /// at per-sequence query offsets `offsets` (`len == B`) in `layer` via `Prim::KvAttentionPaged`.
    pub fn try_attention_layer_batch(
        &self,
        layer: usize,
        seqs: &[&PagedSeq],
        q: &Array,
        scale: f32,
        offsets: &[u32],
        attn: AttnImpl,
    ) -> Result<Array> {
        if attn != AttnImpl::Exact {
            return Err(Error::Unsupported(format!(
                "paged_kv: attention impl {attn:?} is not supported (exact only)"
            )));
        }
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        if seqs.is_empty() || seqs.len() != offsets.len() {
            return Err(Error::InvalidArgument("paged_kv: seqs and offsets must be non-empty and equal length".into()));
        }
        let bs = self.block_size;
        let num_blocks = self.num_blocks();
        let alloc = lock_alloc(&self.alloc);
        let mut max_blocks = 0usize;
        for (s, seq) in seqs.iter().enumerate() {
            if !Arc::ptr_eq(&seq.alloc, &self.alloc) {
                return Err(Error::InvalidArgument("PagedKvPool: sequence belongs to a different pool".into()));
            }
            if seq.len > seq.blocks.len().saturating_mul(bs) {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: seq.len {} exceeds blocks*block_size {}",
                    seq.len,
                    seq.blocks.len() * bs
                )));
            }
            let n_blks = seq.len.div_ceil(bs);
            for (bi, &phys) in seq.blocks[..n_blks].iter().enumerate() {
                if (phys as usize) >= num_blocks {
                    return Err(Error::InvalidArgument(format!(
                        "PagedAttention: block_table[{s}][{bi}] = {phys} out of bounds (num_blocks={num_blocks})"
                    )));
                }
                if alloc.refcount(phys) == 0 {
                    return Err(Error::InvalidArgument(format!(
                        "PagedAttention: block_table[{s}][{bi}] = {phys} is freed (refcount=0)"
                    )));
                }
            }
            max_blocks = max_blocks.max(n_blks);
        }
        drop(alloc);

        let b = seqs.len();
        let max_blocks_padded = max_blocks.max(1);
        let mut bt_host = vec![0u32; b * max_blocks_padded];
        let mut sl_host = Vec::with_capacity(b);
        for (s, seq) in seqs.iter().enumerate() {
            let n_blks = seq.len.div_ceil(bs);
            bt_host[s * max_blocks_padded..s * max_blocks_padded + n_blks].copy_from_slice(&seq.blocks[..n_blks]);
            let sl = u32::try_from(seq.len)
                .map_err(|_| Error::InvalidArgument(format!("paged_kv: seq.len {} exceeds u32::MAX", seq.len)))?;
            sl_host.push(sl);
        }
        let block_table = Array::from_indices(&bt_host, &[b, max_blocks_padded], self.device)?;
        let seq_lens = Array::from_indices(&sl_host, &[b], self.device)?;
        let offsets_arr = Array::from_indices(offsets, &[b], self.device)?;
        Array::try_kv_attention_paged(
            q,
            &self.k_pool[layer],
            &self.v_pool[layer],
            &block_table,
            &seq_lens,
            &offsets_arr,
            scale,
            bs,
        )
    }

    /// Gather `seq`'s active K and V tensors (`[1, Hkv, seq.len, D]`) from physical blocks (`0-ULP` GPU == CPU).
    /// Verification/test helper — production attention uses [`Self::try_attention_layer`].
    pub fn gather_layer(&self, layer: usize, seq: &PagedSeq) -> Result<(Array, Array)> {
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        if !Arc::ptr_eq(&seq.alloc, &self.alloc) {
            return Err(Error::InvalidArgument("PagedKvPool: sequence belongs to a different pool".into()));
        }
        if seq.len == 0 {
            return Err(Error::InvalidArgument("gather_layer: empty sequence".into()));
        }
        let bs = self.block_size;
        let n_blks = seq.len.div_ceil(bs);
        if seq.blocks.len() < n_blks {
            return Err(Error::InvalidArgument(format!(
                "paged_kv: seq.len {} exceeds blocks*block_size {}",
                seq.len,
                seq.blocks.len() * bs
            )));
        }
        let num_blocks = {
            let alloc = lock_alloc(&self.alloc);
            for &phys_id in &seq.blocks[..n_blks] {
                if (phys_id as usize) >= alloc.capacity() || alloc.refcount(phys_id) == 0 {
                    return Err(Error::InvalidArgument(format!(
                        "gather_layer: invalid or freed block_id {phys_id}"
                    )));
                }
            }
            alloc.capacity()
        };
        let idx = Array::from_indices(&seq.blocks[..n_blks], &[n_blks], self.device)?;
        let row_elems = self.hkv * bs * self.head_dim;
        let kg = self.k_pool[layer]
            .try_reshape(&[num_blocks, row_elems])?
            .try_take_rows(&idx)?
            .try_reshape(&[n_blks, self.hkv, bs, self.head_dim])?
            .try_transpose(&[1, 0, 2, 3])?
            .try_contiguous()?
            .try_reshape(&[1, self.hkv, n_blks * bs, self.head_dim])?
            .try_slice(2, 0, seq.len)?;
        let vg = self.v_pool[layer]
            .try_reshape(&[num_blocks, row_elems])?
            .try_take_rows(&idx)?
            .try_reshape(&[n_blks, self.hkv, bs, self.head_dim])?
            .try_transpose(&[1, 0, 2, 3])?
            .try_contiguous()?
            .try_reshape(&[1, self.hkv, n_blks * bs, self.head_dim])?
            .try_slice(2, 0, seq.len)?;
        Ok((kg, vg))
    }

    /// Materialize all pending pool buffers.
    pub fn eval(&self) -> Result<()> {
        let mut refs: Vec<&Array> = Vec::with_capacity(self.layers * 2);
        for l in 0..self.layers {
            refs.push(&self.k_pool[l]);
            refs.push(&self.v_pool[l]);
        }
        crate::eval(&refs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::fault;

    /// Injecting an allocation failure mid-`PagedWriteTx::commit()` (with CoW fork + new tail
    /// block) rolls back `seq` and frees only the newly allocated blocks, leaving both `seq`
    /// and its sibling sequence bit-identical.
    #[test]
    fn paged_write_tx_alloc_fault_rolls_back_and_preserves_siblings() -> Result<()> {
        let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        let (layers, num_blocks, hkv, bs, hd) = (2usize, 12usize, 2usize, 4usize, 8usize);
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Gpu)?;
        let mut s0 = pool.new_seq();
        let k0 = Array::from_slice(&vec![0.25f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
        let v0 = Array::from_slice(&vec![-0.5f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
        {
            let mut tx = pool.begin_append(&mut s0, 6)?;
            for l in 0..layers {
                tx.write_layer(l, &k0, &v0)?;
            }
            tx.commit()?;
        }
        let sibling = s0.fork()?;
        let orig_blocks = s0.blocks().to_vec();
        let orig_len = s0.len();
        let orig_free = pool.num_free();
        let sib_k_before = pool.gather_layer(1, &sibling)?.0.to_bits()?;
        let s0_k_before = pool.gather_layer(1, &s0)?.0.to_bits()?;

        // Prepare an uncommitted pending input (lazy cast) so `commit()` must allocate during
        // `eval()`, then trigger `fault::fail_after(0)` right before `commit()`.
        let k_new = Array::from_slice(&vec![3.0f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
            .try_astype(Dtype::F16)?;
        let v_new = Array::from_slice(&vec![4.0f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
            .try_astype(Dtype::F16)?;
        let res = (|| -> Result<()> {
            let mut tx = pool.begin_append(&mut s0, 3)?;
            for l in 0..layers {
                tx.write_layer(l, &k_new, &v_new)?;
            }
            fault::fail_after(0);
            let r = tx.commit();
            fault::clear();
            r
        })();
        fault::clear();
        assert!(res.is_err(), "expected injected alloc fault during commit()");
        assert_eq!(s0.len(), orig_len, "seq.len must stay unchanged on rollback");
        assert_eq!(s0.blocks(), orig_blocks.as_slice(), "seq.blocks must stay unchanged on rollback");
        assert_eq!(pool.num_free(), orig_free, "newly allocated CoW+tail blocks must be freed on rollback");
        assert_eq!(pool.refcount(orig_blocks[1]), 2, "old CoW block refcount must stay retained");
        assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_k_before, "sibling K corrupted");
        assert_eq!(pool.gather_layer(1, &s0)?.0.to_bits()?, s0_k_before, "seq K corrupted");
        drop(sibling);
        drop(s0);
        assert_eq!(pool.num_free(), num_blocks, "all blocks returned after drop");
        Ok(())
    }
}
