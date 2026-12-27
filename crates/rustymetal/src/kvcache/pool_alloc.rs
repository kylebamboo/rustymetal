//! Reference-counted physical block allocator and RAII [`PagedSeq`] for [`super::PagedKvPool`].

use crate::{Error, Result};
use super::tq4::paged_sealed::{self, seal_tx::RawLayer};
use std::sync::{Arc, Mutex, MutexGuard};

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
                "PagedKvPool exhausted ({} blocks in use)",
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
}

/// Backwards-compatible alias for [`PagedSeq`].
pub type SeqBlocks = PagedSeq;

impl PagedSeq {
    pub(crate) fn empty(alloc: Arc<Mutex<BlockAllocator>>, block_size: usize) -> Self {
        PagedSeq { alloc, blocks: Vec::new(), len: 0, block_size, raw: None }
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

    pub(crate) fn reusable_prefix(&self, n: usize) -> usize {
        if self.raw.is_some() && n > reference::tq4::SINK_ROWS {
            let page = paged_sealed::complete(n);
            if page < paged_sealed::complete(self.len) {
                return paged_sealed::boundary(page);
            }
        }
        n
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
        Ok(PagedSeq {
            alloc: Arc::clone(&self.alloc),
            blocks: retained,
            len: n,
            block_size: self.block_size,
            raw: self.raw.as_ref().map(|raw| raw.iter().map(|l| l.prefix(n)).collect()),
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
        self.len = new_len;
        if let Some(raw) = &mut self.raw {
            for layer in raw {
                *layer = layer.prefix(new_len);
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
