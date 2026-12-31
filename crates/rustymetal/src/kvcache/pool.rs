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

mod attend;
mod batch;
pub(crate) mod geom;
pub(crate) mod geom_llama4;
pub(crate) mod irope;
pub(crate) mod swa;
pub use batch::{PagedBatchWriteTx, SlotQkv};
pub(crate) use batch::PagedSpillRouteLayer;
pub use geom::{PagedPoolGeometry, SwaLayerSpec, paged_swa_ring_rows};
pub(crate) use geom::{
    ERR_DYNAMIC_ROPE_MUSE_LLAMA4, ERR_GEMMA4_DENSE_ONLY, ERR_GEMMA4_PLE_OR_KV_SHARING, ERR_LLAMA4_DENSE_ONLY,
    ERR_LLAMA4_FLASH_IROPE, ERR_LLAMA4_NO_GLOBAL_NOPE, ERR_LOCAL_KV_BUDGET_OVERFLOW, check_llama4_paged_kv_model,
    check_nemotron_h_paged_mode, gdn_recurrent_bytes, irope_chunk_layer_bytes_checked, irope_effective_rows,
    llama4_uses_exact_global_gather, llama4_workspace_bytes_checked, shortconv_recurrent_bytes,
    swa_ring_layer_bytes,
};
pub use irope::{IropeChunkSlot, IropeLayerSpec};
pub use swa::SwaRingSlot;

pub(crate) use super::pool_alloc::{POOL_EXHAUSTED_PREFIX, is_pool_exhausted_error, lock_alloc};
use super::tq4::paged_sealed::{self, seal_tx::SealedPool};
pub use super::pool_alloc::{BlockAllocator, PagedSeq, PagedSeqView, SeqBlocks};
use super::{KvPlane, KvQuant, u32_of};
use crate::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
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
    pending_k: Vec<KvPlane>,
    pending_v: Vec<KvPlane>,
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
        let (next_k, next_v) = super::tq4::paged_write_layer_planes(
            layer,
            &self.pending_k[layer],
            &self.pending_v[layer],
            &k_dt,
            &v_dt,
            bids,
            self.pool.block_size,
            self.start_pos,
            self.pool.quant,
        )?;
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
            let don_err = if self.pool.quant.is_some_and(|q| q.is_tq4()) {
                super::tq4::ERR_PAGED_DONATION
            } else {
                "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live"
            };
            for l in 0..self.pool.layers {
                if !self.pool.k_pool[l].paged_donatable() || !self.pool.v_pool[l].paged_donatable() {
                    return Err(Error::InvalidArgument(don_err.into()));
                }
            }
            let mut refs: Vec<&Array> = Vec::with_capacity(self.pool.layers * 4);
            for l in 0..self.pool.layers {
                self.pending_k[l].push_arrays(&mut refs);
                self.pending_v[l].push_arrays(&mut refs);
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

/// Multi-layer paged KV pool (`[num_blocks, Hkv, block_size, D]` or SoA TQ4 split planes).
pub struct PagedKvPool {
    layers: usize,
    hkv: usize,
    head_dim: usize,
    block_size: usize,
    dtype: Dtype,
    device: Device,
    quant: Option<KvQuant>,
    geom: PagedPoolGeometry,
    alloc: Arc<Mutex<BlockAllocator>>,
    k_pool: Vec<KvPlane>,
    v_pool: Vec<KvPlane>,
    sealed: Option<SealedPool>,
    full_sealed_gpu_backing: bool,
}

impl PagedKvPool {
    /// Allocate a zero-initialized dense `PagedKvPool` on `device`.
    pub fn new(
        layers: usize,
        num_blocks: usize,
        hkv: usize,
        block_size: usize,
        head_dim: usize,
        dtype: Dtype,
        device: Device,
    ) -> Result<Self> {
        Self::new_with_config(layers, num_blocks, hkv, block_size, head_dim, dtype, device, None, false)
    }

    /// Allocate a zero-initialized dense or TQ4/TqK8V4 `PagedKvPool` on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_config(
        layers: usize,
        num_blocks: usize,
        hkv: usize,
        block_size: usize,
        head_dim: usize,
        dtype: Dtype,
        device: Device,
        quant: Option<KvQuant>,
        tq4_protect_boundaries: bool,
    ) -> Result<Self> {
        if layers == 0 || num_blocks == 0 || hkv == 0 || block_size == 0 || head_dim == 0 {
            return Err(Error::InvalidArgument("PagedKvPool dimensions must be non-zero".into()));
        }
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(num_blocks)?));
        let geom = PagedPoolGeometry::uniform(layers, hkv, head_dim);
        if let Some(widths) = quant.and_then(KvQuant::sealed_widths) {
            if device != Device::Gpu || !matches!(dtype, Dtype::F16 | Dtype::BF16) || block_size != paged_sealed::PAGE_TOKENS {
                return Err(Error::Unsupported("paged sealed KV requires GPU, 16-bit storage, and 64-token pages".into()));
            }
            let sealed = Some(SealedPool::new(layers, num_blocks, hkv, head_dim, widths)?);
            return Ok(Self { layers, hkv, head_dim, block_size, dtype, device, quant, geom, alloc,
                k_pool: Vec::new(), v_pool: Vec::new(), sealed, full_sealed_gpu_backing: true });
        }
        let (k_pool, v_pool) = super::tq4::alloc_paged_planes(
            layers, num_blocks, hkv, block_size, head_dim, dtype, device, quant, tq4_protect_boundaries,
        )?;
        Ok(PagedKvPool { layers, hkv, head_dim, block_size, dtype, device, quant, geom, alloc, k_pool, v_pool, sealed: None, full_sealed_gpu_backing: false })
    }

    /// Check that `model` and `cfg` are eligible for [`PagedKvPool`] (uniform full-causal GQA,
    /// including compacted `Qwen35Hybrid` and `Lfm2` / `Lfm2Moe`, dense, `Tq4`/`TqK8V4`, or Fast
    /// GPU sealed KV). Fails closed with pinned [`Error::Unsupported`] diagnostics.
    pub fn check_eligible(model: &crate::nn::LlamaModel, cfg: &super::KvCacheConfig) -> Result<()> {
        PagedPoolGeometry::from_model(model, cfg).map(|_| ())
    }

    /// Check that an existing [`super::KvCache`] is eligible for paged KV.
    pub fn check_cache_eligible(cache: &super::KvCache) -> Result<()> {
        if cache.has_recurrent_state() {
            return Err(Error::Unsupported(
                "paged_kv: model has recurrent state; paged KV is not supported".into(),
            ));
        }
        let cfg = cache.config();
        let is_tq4 = cfg.quant.is_some_and(|q| q.is_tq4());
        if is_tq4 && cfg.window.is_some() {
            return Err(Error::Unsupported(super::tq4::ERR_SWA_WINDOW_SHIFT.into()));
        }
        if cache.mla_kv.iter().any(Option::is_some)
            || cfg.window.is_some()
            || cfg.sinks > 0
            || (cfg.quant.is_some() && !is_tq4)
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
        let geom = PagedPoolGeometry::from_model(model, cfg)?;
        cfg.validate(Self::validation_dim(geom.head_dim, cfg.quant))?;
        let act_dt = model.activation_dtype();
        cfg.check_activation(act_dt)?;
        let dt = cfg.store_dt(act_dt);
        let mut pool = Self::new_with_config(
            geom.paged_layers,
            num_blocks,
            geom.hkv,
            block_size,
            geom.head_dim,
            dt,
            model.device,
            cfg.quant,
            cfg.tq4_protect_boundaries,
        )?;
        pool.geom = geom;
        let is_keqv_shared = model.gemma4.as_ref().is_some_and(|g| g.layers.iter().any(|l| !l.has_v_proj));
        if let Some(sealed) = &mut pool.sealed {
            sealed.set_keqv_shared(is_keqv_shared);
            if let Some(config) = cfg.dyadic_sparse {
                sealed.enable_sparse(model, config)?;
            }
        }
        Ok(pool)
    }

    /// Structural geometry (compacted layer map and recurrent state metadata) of this pool.
    pub fn geometry(&self) -> &PagedPoolGeometry {
        &self.geom
    }

    /// True when this pool was created for a recurrent hybrid model (`Qwen35Hybrid`, `Lfm2`).
    pub fn has_recurrent_geometry(&self) -> bool {
        self.geom.has_recurrent
    }

    /// True when this pool carries per-slot bounded dense SWA rings (`Gemma4`).
    pub fn has_swa_geometry(&self) -> bool { self.geom.has_swa() }
    /// True when this pool carries per-slot disjoint chunked iRoPE storage (`Llama4`).
    pub fn has_irope_geometry(&self) -> bool { self.geom.has_irope() }
    /// Maximum query/append tokens a single step may pass without exceeding any SWA layer's ring retention.
    pub fn max_swa_append_tokens(&self) -> Option<usize> { self.geom.max_swa_append_tokens() }

    /// Create a new empty RAII [`PagedSeq`] bound to this pool.
    pub fn new_seq(&self) -> PagedSeq {
        let mut seq = PagedSeq::empty(Arc::clone(&self.alloc), self.block_size);
        if self.sealed.is_some() {
            seq.raw = Some(vec![Default::default(); self.layers]);
        }
        if self.geom.has_recurrent {
            seq.linear = Some(vec![None; self.geom.total_layers()]);
        }
        if self.geom.has_swa() {
            seq.swa = Some(self.geom.swa_specs.iter().map(SwaRingSlot::empty).collect());
        }
        if self.geom.has_irope() {
            seq.irope = Some(self.geom.irope_specs.iter().map(IropeChunkSlot::empty).collect());
        }
        seq
    }

    pub(crate) fn validation_dim(dim: usize, quant: Option<KvQuant>) -> usize {
        if quant.is_some_and(KvQuant::is_sealed) { paged_sealed::seal_tx::padded_dim(dim) } else { dim }
    }

    pub(crate) fn blocks_for_tokens(&self, len: usize) -> usize {
        if self.sealed.is_some() { paged_sealed::pages(len) } else { len.div_ceil(self.block_size) }
    }

    pub(crate) fn has_sparse_metadata(&self) -> bool {
        self.sealed.as_ref().is_some_and(SealedPool::has_sparse)
    }

    /// Bucketed bytes currently owned by refcounted sealed sinks and active tails.
    pub fn owned_bytes(&self) -> usize {
        self.sealed.as_ref().map_or(0, SealedPool::owned_bytes)
    }

    pub fn block_size(&self) -> usize { self.block_size }
    pub fn layers(&self) -> usize { self.layers }
    pub fn hkv(&self) -> usize { self.hkv }
    pub fn head_dim(&self) -> usize { self.head_dim }
    pub fn dtype(&self) -> Dtype { self.dtype }
    pub fn device(&self) -> Device { self.device }
    pub fn num_blocks(&self) -> usize { lock_alloc(&self.alloc).capacity() }

    pub fn num_free(&self) -> usize { lock_alloc(&self.alloc).num_free() }
    pub fn block_generation(&self, block_id: u32) -> u32 { lock_alloc(&self.alloc).generation(block_id) }
    pub fn set_sealed_page_v_width_2b(&mut self, layer: usize, page_id: u32, is_2b: bool) -> Result<()> {
        self.sealed.as_mut().ok_or_else(|| Error::Unsupported("sealed paged pool required".into()))?.set_page_v_width_2b(layer, page_id, is_2b)
    }
    pub fn sealed_page_v_width_2b(&self, layer: usize, page_id: u32) -> bool { self.sealed.as_ref().is_some_and(|s| s.page_v_width_2b(layer, page_id)) }
    pub fn sealed_page_flags(&self) -> Option<(bool, bool)> { self.sealed.as_ref().map(|s| { let d = s.desc(); (d.is_keqv_shared, d.v_width_2b) }) }

    /// Collect all live backing storages owned by this pool (Single, split TQ4, or Sealed).
    pub(crate) fn storage_handles(&self) -> Vec<Arc<crate::alloc::Storage>> {
        let mut arrays: Vec<&Array> = Vec::new();
        if let Some(sealed) = &self.sealed { arrays.extend(sealed.arrays()); }
        else { for (k, v) in self.k_pool.iter().zip(&self.v_pool) { k.push_arrays(&mut arrays); v.push_arrays(&mut arrays); } }
        arrays.into_iter().filter_map(Array::storage).collect()
    }

    pub fn used_blocks(&self) -> usize {
        lock_alloc(&self.alloc).used_blocks()
    }

    pub fn refcount(&self, block_id: u32) -> u32 {
        lock_alloc(&self.alloc).refcount(block_id)
    }

    /// Total logical byte footprint of K and V pools across all layers and blocks.
    pub fn bytes(&self) -> usize {
        self.single_block_bytes().saturating_mul(self.num_blocks()).saturating_add(self.owned_bytes())
    }

    pub fn quant(&self) -> Option<KvQuant> {
        self.quant
    }

    /// Logical byte footprint of one physical block across K and V and all layers.
    pub fn single_block_bytes(&self) -> usize {
        if let Some(sealed) = &self.sealed {
            return sealed.arrays().map(|a| a.size() / a.shape()[0] * a.dtype().size()).sum();
        }
        self.k_pool
            .iter()
            .zip(&self.v_pool)
            .map(|(k, v)| super::tq4::paged_layer_block_bytes(k, v))
            .fold(0usize, usize::saturating_add)
    }

    /// Read-only access to layer `layer`'s backing single-plane K pool.
    pub fn k_pool(&self, layer: usize) -> Result<&Array> {
        self.k_plane(layer)?
            .as_single()
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} K pool is split TQ4; use k_plane()")))
    }

    /// Read-only access to layer `layer`'s backing single-plane V pool.
    pub fn v_pool(&self, layer: usize) -> Result<&Array> {
        self.v_plane(layer)?
            .as_single()
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} V pool is split TQ4; use v_plane()")))
    }

    /// Read-only access to layer `layer`'s backing K [`KvPlane`] (`Single` or `Tq4 { qs, meta }`).
    pub fn k_plane(&self, layer: usize) -> Result<&KvPlane> {
        if self.sealed.is_some() {
            return Err(Error::Unsupported("paged sealed KV stores packed block planes".into()));
        }
        self.k_pool
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)))
    }

    /// Read-only access to layer `layer`'s backing V [`KvPlane`] (`Single` or `Tq4 { qs, meta }`).
    pub fn v_plane(&self, layer: usize) -> Result<&KvPlane> {
        if self.sealed.is_some() {
            return Err(Error::Unsupported("paged sealed KV stores packed block planes".into()));
        }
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
        if self.sealed.is_some() {
            return Err(Error::Unsupported("paged sealed KV writes require PagedBatchWriteTx".into()));
        }
        if t > 0 && (self.geom.has_recurrent || seq.has_recurrent_state()) {
            return Err(Error::Unsupported(
                "paged_kv: recurrent pool writes require forward_batch_tokens_paged".into(),
            ));
        }
        if t > 0 && (self.geom.has_swa() || seq.has_swa_rings()) {
            return Err(Error::Unsupported(
                "paged_kv: SWA pool writes require forward_batch_tokens_paged".into(),
            ));
        }
        if t > 0 && (self.geom.has_irope() || seq.has_irope_chunks()) {
            return Err(Error::Unsupported(irope::ERR_IROPE_BEGIN_APPEND.into()));
        }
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
                    "{POOL_EXHAUSTED_PREFIX} (need {total_needed} blocks, {} free)",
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
                    pending_k[l] = pending_k[l].paged_copy_block(old_id, new_id)?;
                    pending_v[l] = pending_v[l].paged_copy_block(old_id, new_id)?;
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
        self.try_attention_layer_batch_with_mode(layer, seqs, q, scale, offsets, attn, ExecMode::Exact)
    }

    /// Gather `seq`'s active K and V planes (`Single` or split `Tq4 { qs, meta }`) from physical blocks.
    pub fn gather_layer_planes(&self, layer: usize, seq: &PagedSeq) -> Result<(KvPlane, KvPlane)> {
        if self.sealed.is_some() {
            return Err(Error::Unsupported("gather_layer_planes does not support paged sealed KV".into()));
        }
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
        let gather_arr = |a: &Array| -> Result<Array> {
            let e = a.shape()[3];
            a.try_reshape(&[num_blocks, self.hkv * bs * e])?
                .try_take_rows(&idx)?
                .try_reshape(&[n_blks, self.hkv, bs, e])?
                .try_transpose(&[1, 0, 2, 3])?
                .try_contiguous()?
                .try_reshape(&[1, self.hkv, n_blks * bs, e])?
                .try_slice(2, 0, seq.len)
        };
        let gather_plane = |p: &KvPlane| -> Result<KvPlane> {
            match p {
                KvPlane::Single(a) => Ok(KvPlane::Single(gather_arr(a)?)),
                KvPlane::Tq4 { qs, meta } => Ok(KvPlane::Tq4 { qs: gather_arr(qs)?, meta: gather_arr(meta)? }),
                KvPlane::Sealed(_) => Err(Error::Unsupported(super::tq4::sealed::ERR_SEALED_PAGED.into())),
            }
        };
        Ok((gather_plane(&self.k_pool[layer])?, gather_plane(&self.v_pool[layer])?))
    }

    /// Gather `seq`'s active K and V tensors (`[1, Hkv, seq.len, D]`) in `self.dtype`
    /// (original unrotated K/V space, `0-ULP` GPU == CPU).
    pub fn gather_layer(&self, layer: usize, seq: &PagedSeq) -> Result<(Array, Array)> {
        let (kp, vp) = self.gather_layer_planes(layer, seq)?;
        let (layer_u32, hkv32) = (u32_of(layer, "layer")?, u32_of(self.hkv, "hkv")?);
        let unpack = |p: KvPlane, is_v: bool| -> Result<Array> {
            match p {
                KvPlane::Single(a) if self.quant.is_some() && a.dtype() == Dtype::U32 => {
                    Array::try_kv_dequantize(&a, self.head_dim, KvQuant::Q8, self.dtype)
                }
                KvPlane::Single(a) => Ok(a),
                KvPlane::Tq4 { qs, meta } => {
                    let dec = Array::try_kv_tq4_decode(&qs, &meta, self.dtype)?;
                    Array::try_kv_tq4_rotate(&dec, layer_u32, hkv32, is_v, true)
                }
                KvPlane::Sealed(_) => Err(Error::Unsupported(super::tq4::sealed::ERR_SEALED_PAGED.into())),
            }
        };
        Ok((unpack(kp, false)?, unpack(vp, true)?))
    }

    /// Materialize all pending pool buffers.
    pub fn eval(&self) -> Result<()> {
        if let Some(sealed) = &self.sealed {
            return crate::eval(&sealed.arrays().collect::<Vec<_>>());
        }
        let mut refs: Vec<&Array> = Vec::with_capacity(self.layers * 4);
        for l in 0..self.layers {
            self.k_pool[l].push_arrays(&mut refs);
            self.v_pool[l].push_arrays(&mut refs);
        }
        crate::eval(&refs)
    }
}

#[cfg(test)]
mod irope_tests;
#[cfg(test)]
mod swa_tests;
#[cfg(test)]
mod tests;
