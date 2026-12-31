//! Reference-counted physical block allocator and RAII [`PagedSeq`] for [`super::PagedKvPool`].

use super::pool::irope::{IropeChunkSlot, irope_check_fork, irope_check_truncate};
use super::pool::swa::{ERR_SWA_FORK, SwaRingSlot, swa_check_rewind};
use super::tq4::paged_sealed::{self, seal_tx::RawLayer};
use crate::linear::LinearState;
use crate::{Error, Result};
use std::sync::{Arc, Mutex, MutexGuard};

pub(crate) const POOL_EXHAUSTED_PREFIX: &str = "PagedKvPool exhausted";

const ERR_RECURRENT_TRUNCATE: &str =
    "paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix";
const ERR_RECURRENT_FORK: &str =
    "paged_kv: cannot fork recurrent PagedSeq to intermediate prefix";

pub(crate) fn is_pool_exhausted_error(err: &Error) -> bool {
    matches!(err, Error::Unsupported(msg) if msg.starts_with(POOL_EXHAUSTED_PREFIX))
}

pub(crate) fn lock_alloc(alloc: &Mutex<BlockAllocator>) -> MutexGuard<'_, BlockAllocator> {
    alloc.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone)]
struct FreeHook(Arc<dyn Fn(u32) + Send + Sync>);

impl std::fmt::Debug for FreeHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FreeHook")
    }
}

/// Reference-counted physical block allocator for a [`super::PagedKvPool`].
#[derive(Clone, Debug)]
pub struct BlockAllocator {
    free: Vec<u32>,
    refs: Vec<u32>,
    generations: Vec<u32>,
    on_free: Option<FreeHook>,
}

impl BlockAllocator {
    /// Create an allocator managing `num_blocks` physical blocks (`0..num_blocks`).
    pub fn new(num_blocks: usize) -> Result<Self> {
        let n = u32::try_from(num_blocks)
            .map_err(|_| Error::InvalidArgument(format!("num_blocks {num_blocks} exceeds u32::MAX")))?;
        // Push in reverse so block 0 is allocated first (deterministic).
        let free: Vec<u32> = (0..n).rev().collect();
        Ok(BlockAllocator { free, refs: vec![0; num_blocks], generations: vec![0; num_blocks], on_free: None })
    }

    pub(crate) fn set_on_free(&mut self, hook: Arc<dyn Fn(u32) + Send + Sync>) {
        self.on_free = Some(FreeHook(hook));
    }

    pub fn capacity(&self) -> usize {
        self.refs.len()
    }

    pub fn num_free(&self) -> usize {
        self.free.len()
    }

    pub fn used_blocks(&self) -> usize {
        self.refs.len().saturating_sub(self.free.len())
    }

    pub fn refcount(&self, block_id: u32) -> u32 {
        self.refs.get(block_id as usize).copied().unwrap_or(0)
    }

    /// Monotonic generation tag bumped whenever `block_id` returns to the free list (`refcount -> 0`).
    pub fn generation(&self, block_id: u32) -> u32 {
        self.generations.get(block_id as usize).copied().unwrap_or(0)
    }

    /// Allocate one free block with `refcount = 1`.
    pub fn alloc(&mut self) -> Result<u32> {
        let Some(id) = self.free.pop() else {
            return Err(Error::Unsupported(format!(
                "{POOL_EXHAUSTED_PREFIX} ({} blocks in use)",
                self.refs.len()
            )));
        };
        self.refs[id as usize] = 1;
        Ok(id)
    }

    /// Increment the reference count of an allocated block (for CoW prefix sharing).
    pub fn retain(&mut self, block_id: u32) -> Result<()> {
        let slot = self
            .refs
            .get_mut(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if *slot == 0 {
            return Err(Error::Internal(format!("retain on freed block {block_id}")));
        }
        *slot = slot
            .checked_add(1)
            .ok_or_else(|| Error::Internal(format!("refcount overflow on block {block_id}")))?;
        Ok(())
    }

    /// Decrement the reference count of `block_id`, returning it to the free list at 0.
    pub fn release(&mut self, block_id: u32) -> Result<()> {
        let slot = self
            .refs
            .get_mut(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if *slot == 0 {
            return Err(Error::Internal(format!("double-free of block {block_id}")));
        }
        *slot -= 1;
        if *slot == 0 {
            if let Some(g) = self.generations.get_mut(block_id as usize) {
                *g = g.wrapping_add(1);
            }
            self.free.push(block_id);
            if let Some(hook) = &self.on_free {
                hook.0(block_id);
            }
        }
        Ok(())
    }

    /// Copy-on-Write check before mutating `block_id`:
    /// - Returns `Ok(None)` if `refcount == 1` (caller may write in place).
    /// - Returns `Ok(Some(new_id))` if `refcount > 1` (decrements old refcount and allocates
    ///   a unique `new_id`; caller must copy old block contents into `new_id` before writing).
    pub fn cow_fork(&mut self, block_id: u32) -> Result<Option<u32>> {
        let rc = *self
            .refs
            .get(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if rc == 0 {
            return Err(Error::Internal(format!("cow_fork on freed block {block_id}")));
        }
        if rc == 1 {
            return Ok(None);
        }
        let new_id = self.alloc()?;
        self.release(block_id)?;
        Ok(Some(new_id))
    }
}

/// RAII per-sequence logical-to-physical block table bound to a [`super::PagedKvPool`].
///
/// Dropping a `PagedSeq` automatically releases every physical block back to the pool's
/// allocator, including during unwinding or early `?` returns.
#[derive(Debug)]
pub struct PagedSeq {
    pub(crate) alloc: Arc<Mutex<BlockAllocator>>,
    pub(crate) blocks: Vec<u32>,
    pub(crate) len: usize,
    pub(crate) block_size: usize,
    pub(crate) raw: Option<Vec<RawLayer>>,
    pub(crate) linear: Option<Vec<Option<LinearState>>>,
    pub(crate) swa: Option<Vec<SwaRingSlot>>,
    pub(crate) swa_ring_highwater: usize,
    pub(crate) irope: Option<Vec<IropeChunkSlot>>,
}

/// Backwards-compatible alias for [`PagedSeq`].
pub type SeqBlocks = PagedSeq;

/// Borrowed view of a sequence's logical-to-physical block table and logical token length
/// (used both for committed [`PagedSeq`]s and uncommitted post-append batch views).
#[derive(Copy, Clone, Debug)]
pub struct PagedSeqView<'a> {
    pub blocks: &'a [u32],
    pub len: usize,
}

impl<'a> PagedSeqView<'a> {
    pub fn blocks(&self) -> &'a [u32] {
        self.blocks
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl PagedSeq {
    /// Borrow this sequence's committed block table and logical length as a [`PagedSeqView`].
    pub fn as_view(&self) -> PagedSeqView<'_> {
        PagedSeqView { blocks: &self.blocks, len: self.len }
    }
}

impl PagedSeq {
    pub(crate) fn empty(alloc: Arc<Mutex<BlockAllocator>>, block_size: usize) -> Self {
        PagedSeq {
            alloc,
            blocks: Vec::new(),
            len: 0,
            block_size,
            raw: None,
            linear: None,
            swa: None,
            swa_ring_highwater: 0,
            irope: None,
        }
    }

    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// True when this sequence belongs to a recurrent hybrid pool and owns per-layer
    /// [`LinearState`] slots (`Qwen35Hybrid`, `Lfm2` / `Lfm2Moe`).
    pub fn has_recurrent_state(&self) -> bool {
        self.linear.is_some()
    }

    /// True when this sequence owns per-slot bounded dense SWA rings (`Gemma4`).
    pub fn has_swa_rings(&self) -> bool {
        self.swa.is_some()
    }

    /// Read-only access to the committed SWA ring slots (empty on non-SWA sequences).
    pub fn swa_rings(&self) -> &[SwaRingSlot] {
        self.swa.as_deref().unwrap_or(&[])
    }

    /// True when this sequence owns per-slot disjoint chunked iRoPE storage (`Llama4`).
    pub fn has_irope_chunks(&self) -> bool {
        self.irope.is_some()
    }

    /// Read-only access to the committed iRoPE open-chunk slots (empty on non-iRoPE sequences).
    pub fn irope_chunks(&self) -> &[IropeChunkSlot] {
        self.irope.as_deref().unwrap_or(&[])
    }

    /// Oldest logical end position potentially written into the SWA rings (tracks wraparound
    /// across rewinds and failed writes, matching `KvCache::ring_end`).
    pub fn swa_ring_end(&self) -> usize {
        self.len.max(self.swa_ring_highwater)
    }

    /// Read-only access to the committed recurrent state of `model_layer`, if present.
    pub fn linear_state(&self, model_layer: usize) -> Option<&LinearState> {
        self.linear.as_ref().and_then(|v| v.get(model_layer)).and_then(Option::as_ref)
    }

    /// Total model-layer slots allocated in [`Self::linear`] (`0` for stateless sequences).
    pub fn linear_layers(&self) -> usize {
        self.linear.as_ref().map_or(0, Vec::len)
    }

    /// Longest prefix `<= n` reusable in-place by same-slot rewind (`truncate`).
    pub(crate) fn reusable_prefix(&self, n: usize) -> usize {
        if self.has_recurrent_state() {
            return if n == self.len { n } else { 0 };
        }
        if let Some(swa) = &self.swa
            && swa_check_rewind(swa, self.len, self.swa_ring_end(), n).is_err()
        {
            return 0;
        }
        if let Some(irope) = &self.irope
            && (n > self.len || irope_check_truncate(irope, self.len, n).is_err())
        {
            return 0;
        }
        if self.raw.is_some() && n > reference::tq4::SINK_ROWS {
            let page = paged_sealed::complete(n);
            if page < paged_sealed::complete(self.len) {
                return paged_sealed::boundary(page);
            }
        }
        n
    }

    /// Longest prefix `<= n` reusable via cross-slot `PagedRadixCache` fork: both recurrent and
    /// SWA sequences require an exact anchor (`n == self.len`; arbitrary-prefix SWA forks refused),
    /// while chunked iRoPE sequences admit exact anchors and exact chunk seams (`n % C == 0`).
    pub(crate) fn reusable_radix_prefix(&self, n: usize) -> usize {
        if self.has_swa_rings() {
            return if n == self.len { n } else { 0 };
        }
        if let Some(irope) = &self.irope {
            return if n <= self.len
                && (n == self.len || (n > 0 && irope_check_fork(irope, self.len, n).is_ok()))
            {
                n
            } else {
                0
            };
        }
        self.reusable_prefix(n)
    }

    pub(crate) fn blocks_for_len(&self, len: usize) -> usize {
        if self.raw.is_some() { paged_sealed::pages(len) } else { len.div_ceil(self.block_size) }
    }

    pub(crate) fn first_write_block(&self, len: usize) -> usize {
        if self.raw.is_some() { paged_sealed::complete(len) } else { len / self.block_size }
    }

    /// Create a CoW-shared fork of `self`, retaining every physical block in the pool allocator.
    pub fn fork(&self) -> Result<Self> {
        self.fork_prefix(self.len)
    }

    /// Create a CoW-shared fork of the first `n` committed tokens of `self`.
    pub fn fork_prefix(&self, n: usize) -> Result<Self> {
        if n > self.len {
            return Err(Error::InvalidArgument(format!(
                "fork_prefix: prefix_len {n} exceeds seq.len {}",
                self.len
            )));
        }
        if self.has_recurrent_state() && n > 0 && n < self.len {
            return Err(Error::Unsupported(ERR_RECURRENT_FORK.into()));
        }
        if let Some(swa) = &self.swa {
            swa_check_rewind(swa, self.len, self.swa_ring_end(), n)?;
            if n > 0 && n < self.len {
                return Err(Error::Unsupported(ERR_SWA_FORK.into()));
            }
        }
        if let Some(irope) = &self.irope {
            irope_check_fork(irope, self.len, n)?;
        }
        if self.reusable_prefix(n) != n {
            return Err(Error::Unsupported(paged_sealed::ERR_REPLAY.into()));
        }
        let keep = self.blocks_for_len(n);
        if keep > self.blocks.len() {
            return Err(Error::InvalidArgument(format!(
                "paged_kv: seq.len {} exceeds blocks*block_size {}",
                n,
                self.blocks.len() * self.block_size
            )));
        }
        let mut alloc = lock_alloc(&self.alloc);
        let mut retained = Vec::with_capacity(keep);
        for &b in &self.blocks[..keep] {
            if let Err(e) = alloc.retain(b) {
                for prev in retained {
                    let _ = alloc.release(prev);
                }
                return Err(e);
            }
            retained.push(b);
        }
        let swa = self.swa.as_ref().map(|slots| {
            if n == 0 {
                slots
                    .iter()
                    .map(|s| SwaRingSlot { k: None, v: None, ..s.clone() })
                    .collect()
            } else {
                slots.clone()
            }
        });
        let swa_ring_highwater = if n == 0 || !self.has_swa_rings() { 0 } else { self.swa_ring_end() };
        let irope = self.irope.as_ref().map(|slots| {
            slots
                .iter()
                .map(|s| {
                    let c = s.chunk_size;
                    if n == 0 || (c > 0 && n.is_multiple_of(c)) {
                        IropeChunkSlot { chunk_start: n, k: None, v: None, ..s.clone() }
                    } else {
                        s.clone()
                    }
                })
                .collect()
        });
        Ok(PagedSeq {
            alloc: Arc::clone(&self.alloc),
            blocks: retained,
            len: n,
            block_size: self.block_size,
            raw: self.raw.as_ref().map(|raw| raw.iter().map(|l| l.prefix(n)).collect()),
            linear: self
                .linear
                .as_ref()
                .map(|lin| if n == 0 { vec![None; lin.len()] } else { lin.clone() }),
            swa,
            swa_ring_highwater,
            irope,
        })
    }

    /// Rewind `self` to `new_len` tokens, freeing trailing physical blocks beyond
    /// `new_len.div_ceil(block_size)`. Never mutates any shared (`refcount > 1`) block.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.len {
            return Err(Error::InvalidArgument(format!(
                "truncate: new_len {new_len} exceeds seq.len {}",
                self.len
            )));
        }
        if self.has_recurrent_state() && new_len > 0 && new_len < self.len {
            return Err(Error::Unsupported(ERR_RECURRENT_TRUNCATE.into()));
        }
        if let Some(swa) = &self.swa {
            swa_check_rewind(swa, self.len, self.swa_ring_end(), new_len)?;
        }
        if let Some(irope) = &self.irope {
            irope_check_truncate(irope, self.len, new_len)?;
        }
        if self.reusable_prefix(new_len) != new_len {
            return Err(Error::Unsupported(paged_sealed::ERR_REPLAY.into()));
        }
        let keep = self.blocks_for_len(new_len);
        let mut alloc = lock_alloc(&self.alloc);
        let mut first_err = None;
        if keep < self.blocks.len() {
            for b in self.blocks.drain(keep..) {
                if let Err(e) = alloc.release(b)
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
            }
        }
        let prev_ring_end = self.swa_ring_end();
        self.len = new_len;
        if let Some(raw) = &mut self.raw {
            for layer in raw {
                *layer = layer.prefix(new_len);
            }
        }
        if new_len == 0
            && let Some(lin) = &mut self.linear
        {
            for slot in lin {
                *slot = None;
            }
        }
        if let Some(swa) = &mut self.swa {
            if new_len == 0 {
                for slot in swa {
                    slot.clear();
                }
                self.swa_ring_highwater = 0;
            } else {
                self.swa_ring_highwater = prev_ring_end;
            }
        }
        if let Some(irope) = &mut self.irope {
            for slot in irope {
                let c = slot.chunk_size;
                if new_len == 0 || (c > 0 && new_len.is_multiple_of(c)) {
                    slot.clear(new_len);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Explicitly release all blocks owned by `self` back to the allocator.
    pub fn release(&mut self) -> Result<()> {
        self.truncate(0)
    }
}

impl Drop for PagedSeq {
    fn drop(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let mut alloc = lock_alloc(&self.alloc);
        for b in self.blocks.drain(..) {
            let _ = alloc.release(b);
        }
        self.len = 0;
    }
}

impl super::KvPlane {
    /// True iff every backing buffer has no external node or storage references prior to opening a
    /// `PagedBatchWriteTx` (`donatable(1, 1)`).
    pub(crate) fn paged_exclusively_owned(&self) -> bool {
        let ok = |a: &crate::Array| a.donatable(1, 1) && a.offset() == 0 && a.is_row_major();
        match self {
            Self::Single(a) => ok(a),
            Self::Tq4 { qs, meta } => ok(qs) && ok(meta),
            Self::Sealed(_) => false,
        }
    }

    /// True iff `self` and `pending` satisfy in-place donation / exclusive ownership at
    /// `PagedBatchWriteTx::commit_with_block_roots`, including planes already evaluated mid-forward.
    pub(crate) fn paged_commit_donatable(&self, pending: &Self) -> bool {
        match (self, pending) {
            (Self::Single(base), Self::Single(pend)) => base.paged_commit_ready(pend),
            (Self::Tq4 { qs: bq, meta: bm }, Self::Tq4 { qs: pq, meta: pm }) => {
                bq.paged_commit_ready(pq) && bm.paged_commit_ready(pm)
            }
            _ => false,
        }
    }
}
