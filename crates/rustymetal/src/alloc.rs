//! Buffer pool: page-granular size buckets over shared-storage Metal buffers.
//! Phase-1 policy: buffers return to the pool only after the command buffer that used
//! them has completed (eval keeps inputs alive until then).

use crate::context;
use kernels::metal::{Buffer, HostMem, PAGE_SIZE, Pod, ResourceOptions, Result};
use reference::dtype::Dtype;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

#[doc(hidden)]
pub use crate::eval::timeline::CbRecord;
#[doc(hidden)]
pub use kernels::metal::sys::host_time;

mod diag;
#[cfg(not(test))]
mod fault;
#[cfg(test)]
pub(crate) mod fault;
pub use diag::*;
#[cfg(test)]
mod pin_tests;

/// Upper limit of the default cap on idle bytes kept in the free lists (4 GiB). Large prompts
/// reuse per-layer buffers of hundreds of MB (an 8k prefill's gate/up output is 318 MB); at
/// 1 GiB they were freed and reallocated every layer (about 0.7 s of host time at 8k).
pub const DEFAULT_MAX_CACHED_BYTES: usize = 4 << 30;

/// Default cap when physical memory cannot be read.
const FALLBACK_MAX_CACHED_BYTES: usize = 1 << 30;

/// The default cap for a machine with `ram` bytes of physical memory:
/// `min(DEFAULT_MAX_CACHED_BYTES, ram / 16)` (e.g. 3 GiB on 48 GB, 4 GiB from 64 GB up).
pub fn default_max_cached_bytes(ram: Option<u64>) -> usize {
    match ram {
        Some(r) => DEFAULT_MAX_CACHED_BYTES.min(usize::try_from(r / 16).unwrap_or(usize::MAX)),
        None => FALLBACK_MAX_CACHED_BYTES,
    }
}

/// The cap given to [`set_max_cached_bytes`], valid once `MAX_CACHED_SET` is true; every
/// `usize` (including `usize::MAX`, no limit) is a real cap.
static MAX_CACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MAX_CACHED_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static AUTO_MAX_CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The current cap on idle pooled bytes: the value given to [`set_max_cached_bytes`], else
/// [`default_max_cached_bytes`] for this machine's physical memory.
pub fn max_cached_bytes() -> usize {
    if MAX_CACHED_SET.load(Ordering::Acquire) {
        MAX_CACHED.load(Ordering::Relaxed)
    } else {
        *AUTO_MAX_CACHED.get_or_init(|| default_max_cached_bytes(kernels::metal::sys::physical_memory()))
    }
}

/// Set the cap on idle pooled bytes (0 disables pooling), overriding the machine default. Lowering it releases idle buffers
/// now, least recently requested size classes first, until the pool fits.
pub fn set_max_cached_bytes(bytes: usize) {
    MAX_CACHED.store(bytes, Ordering::Relaxed);
    MAX_CACHED_SET.store(true, Ordering::Release);
    let released = pool().shrink_to(bytes);
    drop(released); // released to Metal outside the lock
    if bytes == 0 {
        clear_prefill_scratch_force();
    }
}

/// Free lists and their byte total, updated together under one lock so the cap check and
/// the accounting can never interleave with another thread's push, pop or clear.
///
/// Eviction is by request recency of each size class: `requested[size]` is the clock of the
/// latest allocation that asked for that size (hit or miss). A full pool evicts from the
/// least recently requested class; if the incoming buffer's own class is the least recently
/// requested, the incoming buffer is not kept. Size and return order do not say whether a
/// buffer is still wanted; being asked for does. So:
/// - stale buffers (e.g. a KV cache's pre-growth capacities, never requested again) go first,
///   whatever their size;
/// - per-step buffers (requested every step, small or large) stay;
/// - a pool full of stale small buffers gives way to a hot larger one, and vice versa.
struct Pool {
    lists: Option<HashMap<usize, VecDeque<Buffer>>>,
    requested: Option<HashMap<usize, u64>>,
    bytes: usize,
    clock: u64,
}

impl Pool {
    const fn new() -> Pool {
        Pool { lists: None, requested: None, bytes: 0, clock: 0 }
    }

    /// An idle buffer of exactly `size` bytes (most recently returned first), if any.
    /// Records the request either way.
    fn take(&mut self, size: usize) -> Option<Buffer> {
        self.clock += 1;
        let clock = self.clock;
        let req = self.requested.get_or_insert_with(HashMap::new);
        req.insert(size, clock);
        if req.len() > 2 * REQUESTED_KEEP {
            // bounded memory, amortised (runs once per REQUESTED_KEEP new classes): keep the
            // REQUESTED_KEEP most recently requested classes and every class with idle buffers
            let mut times: Vec<u64> = req.values().copied().collect();
            times.sort_unstable_by(|a, b| b.cmp(a));
            let cutoff = times[REQUESTED_KEEP - 1];
            let lists = &self.lists;
            req.retain(|k, t| *t >= cutoff || lists.as_ref().is_some_and(|m| m.contains_key(k)));
        }
        let m = self.lists.as_mut()?;
        let b = m.get_mut(&size)?.pop_back()?;
        if m.get(&size).is_some_and(VecDeque::is_empty) {
            m.remove(&size);
        }
        self.bytes -= size;
        Some(b)
    }

    fn last_request(&self, size: usize) -> u64 {
        self.requested.as_ref().and_then(|r| r.get(&size)).copied().unwrap_or(0)
    }

    /// Return `buf` to the pool, keeping at most `cap` idle bytes (eviction policy: see the
    /// type). Returns the buffers to release; the caller drops them after unlocking, so
    /// releasing memory never blocks other threads' pool access.
    #[must_use]
    fn put(&mut self, buf: Buffer, cap: usize) -> Vec<Buffer> {
        let size = buf.len();
        if size > cap {
            return vec![buf];
        }
        let mine = self.last_request(size);
        if self.bytes + size > cap {
            // evict only if the classes requested less recently than this one free enough
            // room; otherwise keep everything idle and let this buffer go
            // the same lexicographic `(last_request(k), k)` order as `min_by_key` below:
            // classes requested before this one, or as recently and of a smaller size
            let older: usize = self
                .lists
                .as_ref()
                .map(|m| {
                    m.iter()
                        .filter(|(k, _)| {
                            let t = self.last_request(**k);
                            t < mine || (t == mine && **k < size)
                        })
                        .map(|(k, v)| *k * v.len())
                        .sum()
                })
                .unwrap_or(0);
            if self.bytes - older + size > cap {
                return vec![buf];
            }
        }
        let mut released = vec![];
        while self.bytes + size > cap {
            // the least recently requested size class that holds idle buffers
            let victim = self.lists.as_ref().and_then(|m| m.keys().copied().min_by_key(|&k| (self.last_request(k), k)));
            let Some(victim) = victim else { break };
            if self.last_request(victim) > mine || (self.last_request(victim) == mine && victim >= size) {
                // everything idle was asked for more recently than this buffer's size (or
                // ties in recency at `>= size`): it is the one to let go
                released.push(buf);
                return released;
            }
            let lists = self.lists.get_or_insert_with(HashMap::new);
            let Some(v) = lists.get_mut(&victim) else { break };
            let Some(b) = v.pop_front() else { break }; // its least recently returned
            if v.is_empty() {
                lists.remove(&victim);
            }
            self.bytes -= b.len();
            released.push(b);
        }
        if self.bytes + size > cap {
            released.push(buf);
            return released;
        }
        self.bytes += size;
        self.lists.get_or_insert_with(HashMap::new).entry(size).or_default().push_back(buf);
        released
    }
}

impl Pool {
    /// Evict idle buffers, least recently requested classes first, until at most `cap`
    /// bytes remain. Returns them for the caller to drop after unlocking.
    #[must_use]
    fn shrink_to(&mut self, cap: usize) -> Vec<Buffer> {
        let mut released = vec![];
        while self.bytes > cap {
            let victim = self.lists.as_ref().and_then(|m| m.keys().copied().min_by_key(|&k| (self.last_request(k), k)));
            let Some(victim) = victim else { break };
            let lists = self.lists.get_or_insert_with(HashMap::new);
            let Some(v) = lists.get_mut(&victim) else { break };
            let Some(b) = v.pop_front() else { break };
            if v.is_empty() {
                lists.remove(&victim);
            }
            self.bytes -= b.len();
            released.push(b);
        }
        released
    }
}

/// Bound on remembered size classes (request recency).
const REQUESTED_KEEP: usize = 4096;

static POOL: Mutex<Pool> = Mutex::new(Pool::new());
/// Resident score scratch for exact multi-row prefill attention (`eval/attention.rs`): kept in its
/// own single slot outside `POOL` so a 1–4 GiB prefill scratch is neither rejected by smaller pool
/// caps nor thrashed out of `POOL` by per-layer MLP buffers; resizing drops the old one first.
static PREFILL_SCRATCH: Mutex<Option<Buffer>> = Mutex::new(None);
/// Number of live [`PrefillScratchPin`]s; while nonzero `clear_prefill_scratch` is a no-op.
static PREFILL_SCRATCH_PINS: AtomicUsize = AtomicUsize::new(0);
static PREFILL_SCRATCH_ALLOCS: AtomicU64 = AtomicU64::new(0);
static PREFILL_SCRATCH_REUSES: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES: AtomicIsize = AtomicIsize::new(0);
static STEP_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
/// The part of `LIVE_BYTES` that is weight-file mappings ([`Storage::from_mapped_file`]).
static MAPPED_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_OWNED_BYTES: AtomicIsize = AtomicIsize::new(0);
/// Reserved host-staging bytes for `StagedPinnedRing` transports (`0` on `UmaCoherent`/`TmpfsDirectDma`).
static HOST_STAGING_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_HOST_STAGING_BYTES: AtomicIsize = AtomicIsize::new(0);

fn count_bytes(delta: isize) {
    let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
    PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
    STEP_PEAK_BYTES.fetch_max(u64::try_from(live).unwrap_or(0), Ordering::Relaxed);
    PEAK_OWNED_BYTES.fetch_max(live - MAPPED_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Count a mapping in or out: `MAPPED_BYTES` moves first on the way in and last on the way
/// out, so `live - mapped` never transiently includes it.
fn count_mapped(delta: isize) {
    if delta > 0 {
        MAPPED_BYTES.fetch_add(delta, Ordering::Relaxed);
        count_bytes(delta);
    } else {
        count_bytes(delta);
        MAPPED_BYTES.fetch_add(delta, Ordering::Relaxed);
    }
}

/// Every pool operation leaves it consistent (single push/pop plus its byte update under
/// the same guard), so a poisoned lock is recovered rather than propagated.
fn pool() -> MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

fn prefill_scratch_slot() -> MutexGuard<'static, Option<Buffer>> {
    PREFILL_SCRATCH.lock().unwrap_or_else(|e| e.into_inner())
}

/// Suppress [`clear_prefill_scratch`] until the guard drops (including on panic unwind).
#[must_use = "the scratch stays pinned only until this guard is dropped"]
pub(crate) struct PrefillScratchPin(());

impl Drop for PrefillScratchPin {
    fn drop(&mut self) {
        PREFILL_SCRATCH_PINS.fetch_sub(1, Ordering::Release);
    }
}

/// Pin the resident prefill scratch: decode on another model must not release it.
pub(crate) fn pin_prefill_scratch() -> PrefillScratchPin {
    PREFILL_SCRATCH_PINS.fetch_add(1, Ordering::Acquire);
    PrefillScratchPin(())
}
/// Release the idle exact-attention prefill scratch buffer (if any) back to Metal, unless pinned.
pub(crate) fn clear_prefill_scratch() {
    if PREFILL_SCRATCH_PINS.load(Ordering::Acquire) == 0 {
        clear_prefill_scratch_force();
    }
}

/// Release the prefill scratch even while pinned ([`clear_cache`], [`set_max_cached_bytes`] 0).
pub(crate) fn clear_prefill_scratch_force() {
    let old = prefill_scratch_slot().take();
    drop(old);
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StorageKind {
    Pooled,
    Unpooled,
    /// A weight file's mapping (counted in [`mapped_bytes`]).
    Mapped,
    /// Read-only shared host weight window (`Arc<HostMem>` shared with `FileImage`).
    SharedHostReadOnly,
    PrefillScratch,
}

pub(crate) fn bucket(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE)
}

/// GPU-visible storage for one array. Pooled buffers go back to the pool on drop;
/// external (zero-copy) buffers are released to Metal.
#[derive(Debug)]
pub struct Storage {
    buf: Option<Buffer>,
    kind: StorageKind,
    bypass_pool: AtomicBool,
}

impl Storage {
    pub(crate) fn alloc(bytes: usize) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        let size = bucket(bytes);
        check_buffer_bytes(size)?; // the size Metal is actually asked for
        fault::check()?;
        let reused = pool().take(size);
        let buf = match reused {
            Some(b) => b,
            None => context()?.device.new_buffer(size, ResourceOptions::SHARED)?,
        };
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Pooled, bypass_pool: AtomicBool::new(false) })
    }

    /// Allocate a fresh page-rounded shared Metal buffer outside `POOL` (`StorageKind::Unpooled`,
    /// `bypass_pool = true`) so large streaming ring slots never enter or evict the idle pool and
    /// return straight to Metal on `Drop`.
    pub(crate) fn alloc_unpooled(bytes: usize) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        let size = bucket(bytes);
        check_buffer_bytes(size)?;
        fault::check()?;
        let buf = context()?.device.new_buffer(size, ResourceOptions::SHARED)?;
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Unpooled, bypass_pool: AtomicBool::new(true) })
    }

    /// Allocate (or reuse) the single resident exact-attention prefill score scratch buffer.
    /// When the requested page size changes (e.g. across growing chunks), any previous buffer is
    /// dropped before the new buffer is allocated so two multi-GiB scratches never overlap.
    pub(crate) fn alloc_prefill_scratch(bytes: usize) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        let size = bucket(bytes);
        check_buffer_bytes(size)?;
        fault::check()?;
        let prev = prefill_scratch_slot().take();
        let buf = match prev {
            Some(b) if b.len() >= size && b.len() <= size.saturating_mul(2) => {
                PREFILL_SCRATCH_REUSES.fetch_add(1, Ordering::Relaxed);
                b
            }
            other => {
                drop(other);
                let b = context()?.device.new_buffer(size, ResourceOptions::SHARED)?;
                PREFILL_SCRATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
                b
            }
        };
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::PrefillScratch, bypass_pool: AtomicBool::new(false) })
    }

    /// Zero-copy wrap of host memory (ownership moves to Metal).
    pub(crate) fn from_host_mem(mem: HostMem) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        // HostMem is page-aligned by construction (its only constructors guarantee it), so
        // the size is the one thing Metal could still refuse
        check_buffer_bytes(mem.len())?; // HostMem lengths are whole pages
        let buf = context()?.device.new_buffer_no_copy(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Unpooled, bypass_pool: AtomicBool::new(false) })
    }

    /// Zero-copy wrap of shared read-only host memory (`Arc<HostMem>` retained by both Metal
    /// and `FileImage`). Counted under owned bytes (`is_mapped_file() == false`) and strictly
    /// immutable (`is_immutable_backing() == true`).
    pub(crate) fn from_shared_host_mem(mem: std::sync::Arc<HostMem>) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        check_buffer_bytes(mem.len())?;
        let buf = context()?.device.new_buffer_no_copy_shared(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage {
            buf: Some(buf),
            kind: StorageKind::SharedHostReadOnly,
            bypass_pool: AtomicBool::new(false),
        })
    }

    /// Zero-copy wrap of a weight file's private mapping: like [`Storage::from_host_mem`], but
    /// its bytes are counted in [`mapped_bytes`] (still part of [`live_bytes`]), not in
    /// [`owned_bytes`].
    pub(crate) fn from_mapped_file(mem: HostMem) -> Result<Storage> {
        kernels::metal::check_capture_no_alloc()?;
        diag::record_alloc_call();
        check_buffer_bytes(mem.len())?;
        let buf = context()?.device.new_buffer_no_copy(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        count_mapped(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Mapped, bypass_pool: AtomicBool::new(false) })
    }

    /// Whether this is a weight file's mapping ([`Storage::from_mapped_file`]).
    pub(crate) fn is_mapped_file(&self) -> bool {
        self.kind == StorageKind::Mapped
    }

    /// Whether this storage backs a strictly read-only weight window that must never be mutated
    /// in place or donated ([`Storage::from_mapped_file`] or [`Storage::from_shared_host_mem`]).
    pub(crate) fn is_immutable_backing(&self) -> bool {
        matches!(self.kind, StorageKind::Mapped | StorageKind::SharedHostReadOnly)
    }

    /// Release this buffer straight back to Metal on drop instead of caching it in `POOL`
    /// (used by explicit KV-cache shrink so freed bytes leave the process immediately).
    pub(crate) fn bypass_pool(&self) {
        self.bypass_pool.store(true, Ordering::Release);
    }

    /// Permanently exclude this storage's backing from both `POOL` and `PREFILL_SCRATCH` reuse.
    #[allow(dead_code)]
    pub(crate) fn mark_non_recyclable(&self) {
        self.buffer().mark_non_recyclable();
    }

    #[allow(dead_code)]
    pub(crate) fn is_non_recyclable(&self) -> bool {
        self.buffer().is_non_recyclable()
    }

    /// Permanently poison this storage's backing (also marks non-recyclable) after an unconfirmed
    /// async DMA drain failure.
    #[allow(dead_code)]
    pub(crate) fn mark_poisoned(&self) {
        self.buffer().mark_poisoned();
    }

    #[allow(dead_code)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.buffer().is_poisoned()
    }

    /// Checked GPU address extraction refusing poisoned backings.
    #[allow(dead_code)]
    pub(crate) fn checked_gpu_address(&self) -> Result<u64> {
        self.buffer().checked_gpu_address()
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        // Invariant: `buf` is Some for the whole life of a Storage (taken only in Drop).
        match &self.buf {
            Some(b) => b,
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Exclusive write access (only possible before the storage is shared via Arc).
    pub(crate) fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        if self.is_immutable_backing() {
            return Err(kernels::metal::Error::Unsupported(
                "cannot write to read-only weight backing storage".into(),
            ));
        }
        match &mut self.buf {
            Some(b) => b.write(offset, src),
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Mutable access to the underlying `Buffer` for uniquely-owned writable storage.
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub(crate) fn buffer_mut(&mut self) -> Result<&mut Buffer> {
        if self.is_immutable_backing() {
            return Err(kernels::metal::Error::Unsupported(
                "cannot write to read-only weight backing storage".into(),
            ));
        }
        match &mut self.buf {
            Some(b) => Ok(b),
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Read exactly `len` bytes from `file` at `file_off` directly into this uniquely-owned
    /// storage at byte offset `dst_off` via `Buffer::read_exact_from_file_at`.
    pub(crate) fn read_exact_from_file_at(
        &mut self,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
    ) -> Result<()> {
        if self.is_immutable_backing() {
            return Err(kernels::metal::Error::Unsupported(
                "cannot write to read-only weight backing storage".into(),
            ));
        }
        match &mut self.buf {
            Some(b) => b.read_exact_from_file_at(dst_off, file, file_off, len),
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Allocated storage capacity in bytes (page-rounded).
    pub fn byte_len(&self) -> usize {
        self.buffer().len()
    }

    /// Copy `len` raw bytes starting at byte `offset` out of this storage.
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        let capacity = self.byte_len();
        if !offset.checked_add(len).is_some_and(|end| end <= capacity) {
            return Err(kernels::metal::Error::OutOfBounds { offset, len, capacity });
        }
        self.buffer().to_vec::<u8>(offset, len)
    }

    /// Stored bits of elements `[lo, hi)` for `dtype`, widened to u32 (16-bit dtypes
    /// zero-extended). Reads only that range: a storage may be a whole mapped weight file.
    pub(crate) fn read_bits_range(&self, dtype: Dtype, lo: usize, hi: usize) -> Result<Vec<u32>> {
        let n = hi.saturating_sub(lo);
        match dtype.size() {
            4 => self.buffer().to_vec::<u32>(lo, n),
            _ => Ok(self.buffer().to_vec::<u16>(lo, n)?.into_iter().map(u32::from).collect()),
        }
    }

    /// Elements `[lo, hi)` as f32 (the storage must hold f32).
    pub(crate) fn read_f32_range(&self, lo: usize, hi: usize) -> Result<Vec<f32>> {
        self.buffer().to_vec::<f32>(lo, hi.saturating_sub(lo))
    }

    /// Write `bits` (one u32 per element) as `dtype` elements starting at element 0.
    pub(crate) fn write_bits(&mut self, dtype: Dtype, bits: &[u32]) -> Result<()> {
        match dtype.size() {
            4 => self.write(0, bits),
            _ => self.write(0, &bits.iter().map(|&b| b as u16).collect::<Vec<u16>>()),
        }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
        let Some(buf) = self.buf.take() else { return };
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        if self.kind == StorageKind::Mapped {
            count_mapped(-len);
        } else {
            LIVE_BYTES.fetch_sub(len, Ordering::Relaxed);
        }
        match self.kind {
            StorageKind::Unpooled | StorageKind::Mapped | StorageKind::SharedHostReadOnly => {}
            StorageKind::Pooled => {
                if self.bypass_pool.load(Ordering::Acquire) || buf.is_non_recyclable() {
                    drop(buf);
                } else {
                    let released = pool().put(buf, max_cached_bytes());
                    drop(released); // released to Metal outside the lock
                }
            }
            StorageKind::PrefillScratch => {
                if max_cached_bytes() == 0 || buf.is_non_recyclable() {
                    drop(buf);
                    return;
                }
                let evicted = {
                    let mut slot = prefill_scratch_slot();
                    match slot.take() {
                        Some(cur) if cur.len() >= buf.len() => {
                            *slot = Some(cur);
                            Some(buf)
                        }
                        prev => {
                            *slot = Some(buf);
                            prev
                        }
                    }
                };
                drop(evicted);
            }
        }
    }
}

/// `InvalidArgument` if `bytes` exceeds the device's largest buffer (checked before any
/// Metal call, which would otherwise return nil).
pub(crate) fn check_buffer_bytes(bytes: usize) -> Result<()> {
    let max = context()?.max_buffer_length;
    if bytes > max {
        return Err(kernels::metal::Error::InvalidArgument(format!("{bytes} bytes exceed this device's maxBufferLength ({max} bytes)")));
    }
    Ok(())
}

/// Storages currently owned by arrays (not counting free-list entries).
pub fn live_buffers() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Highest number of simultaneously live storages since the last [`reset_peak`].
pub fn peak_buffers() -> isize {
    PEAK.load(Ordering::Relaxed)
}

/// Bytes of the buffers currently held by arrays (page-rounded; not counting free-list
/// entries): [`owned_bytes`] plus [`mapped_bytes`]. A mapped weight file counts whole while any
/// tensor of it is alive, although its clean file pages are not in the process's footprint.
pub fn live_bytes() -> isize {
    LIVE_BYTES.load(Ordering::Relaxed)
}

static MAPPED_VIEW_BYTES: AtomicIsize = AtomicIsize::new(0);

/// Registers the bytes of a weight viewed in place from a mapped weight file in [`mapped_view_bytes`] for as long as it
/// lives (the weight and its clones and split views share one guard).
#[derive(Debug)]
pub(crate) struct MappedViewGuard(isize);

impl MappedViewGuard {
    pub(crate) fn new(bytes: usize) -> MappedViewGuard {
        let b = isize::try_from(bytes).unwrap_or(isize::MAX);
        MAPPED_VIEW_BYTES.fetch_add(b, Ordering::Relaxed);
        MappedViewGuard(b)
    }
}

impl Drop for MappedViewGuard {
    fn drop(&mut self) {
        MAPPED_VIEW_BYTES.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Bytes of every quantised weight in this process that is viewed in place from a mapped weight file (all loaded
/// models; not the whole files, and not the float tensors): what the page cache holds for them while they decode.
pub fn mapped_view_bytes() -> isize {
    MAPPED_VIEW_BYTES.load(Ordering::Relaxed)
}

/// Highest [`live_bytes`] since the last [`reset_peak`].
pub fn peak_bytes() -> isize {
    PEAK_BYTES.load(Ordering::Relaxed)
}

/// The part of [`live_bytes`] that is weight-file mappings (page-aligned windows viewed
/// zero-copy by the safetensors and GGUF readers; page-rounded).
pub fn mapped_bytes() -> isize {
    MAPPED_BYTES.load(Ordering::Relaxed)
}

/// Bytes of the buffers held by arrays that this process allocated: [`live_bytes`] minus
/// [`mapped_bytes`] (repacked or copied weights, KV caches, activations).
pub fn owned_bytes() -> isize {
    live_bytes() - mapped_bytes()
}

/// Highest [`owned_bytes`] since the last [`reset_peak`].
pub fn peak_owned_bytes() -> isize {
    PEAK_OWNED_BYTES.load(Ordering::Relaxed)
}

/// RAII guard charging `bytes` to [`host_staging_bytes`] while a `StagedPinnedRing` lives.
/// `UmaCoherent` and `TmpfsDirectDma` transports hold no guard (`0` bytes charged).
#[derive(Debug)]
pub(crate) struct HostStagingGuard(isize);

impl HostStagingGuard {
    pub(crate) fn new(bytes: usize) -> Self {
        let b = isize::try_from(bytes).unwrap_or(isize::MAX);
        let live = HOST_STAGING_BYTES.fetch_add(b, Ordering::Relaxed) + b;
        PEAK_HOST_STAGING_BYTES.fetch_max(live, Ordering::Relaxed);
        Self(b)
    }
}

impl Drop for HostStagingGuard {
    fn drop(&mut self) {
        HOST_STAGING_BYTES.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Live host-staging bytes reserved by active `StagedPinnedRing` transports (`0` on `UmaCoherent`/`TmpfsDirectDma`).
pub fn host_staging_bytes() -> isize {
    HOST_STAGING_BYTES.load(Ordering::Relaxed)
}

/// Highest [`host_staging_bytes`] since the last [`reset_peak`].
pub fn peak_host_staging_bytes() -> isize {
    PEAK_HOST_STAGING_BYTES.load(Ordering::Relaxed)
}

/// Device-resident bytes (equals [`live_bytes`] on Metal UMA; tracks device VRAM on discrete backends).
pub fn device_vram_live_bytes() -> isize {
    live_bytes()
}

/// Highest [`device_vram_live_bytes`] since the last [`reset_peak`].
pub fn device_vram_peak_bytes() -> isize {
    peak_bytes()
}

/// Reset [`peak_buffers`], [`peak_bytes`], [`peak_owned_bytes`] and [`peak_host_staging_bytes`] to current live values.
pub fn reset_peak() {
    PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
    PEAK_BYTES.store(LIVE_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
    reset_step_peak();
    PEAK_OWNED_BYTES.store(owned_bytes(), Ordering::Relaxed);
    PEAK_HOST_STAGING_BYTES.store(HOST_STAGING_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Bytes sitting in the free lists (including the resident prefill attention scratch slot).
pub fn cached_bytes() -> usize {
    pool().bytes + prefill_scratch_slot().as_ref().map_or(0, Buffer::len)
}

/// Cumulative `(allocs, reuses)` of the resident exact-attention prefill scratch buffer.
pub fn prefill_scratch_stats() -> (u64, u64) {
    (PREFILL_SCRATCH_ALLOCS.load(Ordering::Relaxed), PREFILL_SCRATCH_REUSES.load(Ordering::Relaxed))
}

/// Release every cached buffer back to Metal.
pub fn clear_cache() {
    let lists = {
        let mut p = pool();
        p.bytes = 0;
        p.requested = None;
        p.lists.take()
    };
    drop(lists); // released outside the lock
    clear_prefill_scratch_force();
}
