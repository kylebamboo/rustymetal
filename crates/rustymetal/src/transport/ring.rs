//! Triple-buffered registered-slab host ring (`PinnedRing`), exclusive slot leases
//! (`RingSlotLease`), compatibility budget guard, and scoped zero-copy batch view.

use super::backends::TransportCounters;
use super::{RING_SLOTS, WeightShard};
use crate::alloc::HostStagingGuard;
use crate::{Error, Result};
use kernels::metal::sys::scatter::{
    AlignedBounceSlab, RegisteredSlabHandle, RegisteredSlabSet, SlabConsumerLease,
};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Separate aggregate host-RAM cap (`64 MiB`) for public `PinnedBatchGuard::slices` compatibility
/// `Vec<u8>` materialization.
pub const MAX_COMPAT_BATCH_BUDGET_BYTES: usize = 64 << 20;

/// Format the pinned stderr diagnostic emitted once when `io_uring` falls back to bounded `pread`.
#[cfg(any(
    test,
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))
))]
pub(crate) fn format_io_uring_unavailable_info(errno: i32) -> String {
    format!("weight_transport: info: io_uring unavailable ({errno}); using bounded pread fallback")
}

/// Unified slab backend retaining `[base, base + len)` interval ownership across attached
/// `IoUringScatter` and ringless `PreadFallback`.
enum PinnedSlabBackend {
    #[cfg(all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    IoUring {
        uring: kernels::metal::sys::scatter::IoUringScatter,
        shard_ids: std::collections::HashMap<std::path::PathBuf, u16>,
    },
    PreadFallback {
        _set: RegisteredSlabSet,
    },
}

/// Separate compatibility-budget reservation refunded deterministically on drop or error.
pub(super) struct CompatBudgetGuard {
    in_use: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for CompatBudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.in_use.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

pub(super) struct PinnedRing {
    free_slots: Mutex<Vec<usize>>,
    cvar: Condvar,
    handles: Vec<RegisteredSlabHandle>,
    backend: Mutex<Option<PinnedSlabBackend>>,
    pub(super) slab_bytes: usize,
    counters: Arc<TransportCounters>,
    compat_budget_cap: usize,
    compat_budget_used: Arc<AtomicUsize>,
    _staging_guard: HostStagingGuard,
}

/// Exclusive slab lease owned by an in-flight transfer or [`super::PinnedBatchGuard`].
///
/// If the underlying [`RegisteredSlabHandle`] becomes quarantined (or [`Self::quarantine`] is
/// invoked), `Drop` permanently retires the slot instead of returning it to `free_slots` and
/// leaves `pinned_ring_inflight_bytes` accounted conservatively.
pub(super) struct RingSlotLease {
    ring: Arc<PinnedRing>,
    slot_idx: usize,
    pub(super) lease: Option<SlabConsumerLease>,
    quarantined: bool,
}

impl RingSlotLease {
    pub(super) fn read_exact_window_into_slab(
        &mut self,
        shard: &dyn WeightShard,
        aligned_off: u64,
        direct_read_len: usize,
        valid_bytes: usize,
    ) -> Result<()> {
        #[cfg(all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if shard.file().is_some()
            && self.try_read_via_io_uring(shard, aligned_off, direct_read_len)?
        {
            return Ok(());
        }
        let _ = direct_read_len;
        let lease = self
            .lease
            .as_mut()
            .ok_or_else(|| Error::Internal("RingSlotLease slab taken before read".into()))?;
        if let Some(file) = shard.file() {
            let mut done = 0usize;
            while done < valid_bytes {
                let want = valid_bytes - done;
                let off = aligned_off + done as u64;
                let n = lease
                    .read_from_file_at(done, want, file, off)
                    .map_err(|e| Error::Io(format!("{}: {e}", shard.path().display())))?;
                if n == 0 {
                    return Err(Error::Io(format!(
                        "weight_transport: short read at offset {off} (got {done} of {valid_bytes} bytes)"
                    )));
                }
                done += n;
            }
            Ok(())
        } else {
            lease
                .with_exclusive_bytes_mut(0..valid_bytes, |dst| shard.read_exact_at(aligned_off, dst))
                .map_err(|e| Error::Io(e.to_string()))?
        }
    }

    #[cfg(all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn try_read_via_io_uring(
        &mut self,
        shard: &dyn WeightShard,
        aligned_off: u64,
        direct_read_len: usize,
    ) -> Result<bool> {
        use kernels::metal::sys::scatter::AlignedDiskRead;
        let mut guard = self.ring.backend.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(PinnedSlabBackend::IoUring { uring, shard_ids }) = guard.as_mut() else {
            return Ok(false);
        };
        let file_idx = match shard_ids.get(shard.path()).copied() {
            Some(idx) => idx,
            None => match uring.attach_shard(shard.path()) {
                Ok(idx) => {
                    shard_ids.insert(shard.path().to_path_buf(), idx);
                    idx
                }
                Err(_) => return Ok(false),
            },
        };
        let Ok(len_u32) = u32::try_from(direct_read_len) else {
            return Ok(false);
        };
        // Release `ConsumerActive -> Idle` while `io_uring` owns exclusive DMA on `self.slot_idx`
        // (`self.slot_idx` remains popped from `free_slots`, so no other caller can acquire it).
        drop(self.lease.take());
        let read = AlignedDiskRead { file_idx, aligned_offset: aligned_off, aligned_len: len_u32 };
        let res = uring.read_scatter_into_registered_slab(self.slot_idx, &[0], &[read]);
        drop(guard);
        match res {
            Ok(_) => {
                let lease = self.ring.handles[self.slot_idx]
                    .try_acquire_consumer_lease()
                    .map_err(|e| Error::Io(e.to_string()))?;
                self.lease = Some(lease);
                Ok(true)
            }
            Err(e) => {
                if self.ring.handles[self.slot_idx].is_quarantined() {
                    self.quarantined = true;
                } else if let Ok(lease) = self.ring.handles[self.slot_idx].try_acquire_consumer_lease()
                {
                    self.lease = Some(lease);
                }
                Err(Error::Io(e.to_string()))
            }
        }
    }

    pub(super) fn with_bytes<R>(
        &self,
        range: Range<usize>,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        let lease = self
            .lease
            .as_ref()
            .ok_or_else(|| Error::Internal("RingSlotLease slab taken before read".into()))?;
        lease.with_exclusive_bytes(range, f).map_err(|e| Error::Io(e.to_string()))
    }

    /// Take the inner `SlabConsumerLease` for a verified-drain CUDA H2D `SlabDmaLease` handoff.
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub(super) fn take_consumer_lease(&mut self) -> Result<SlabConsumerLease> {
        self.lease
            .take()
            .ok_or_else(|| Error::Internal("RingSlotLease slab already taken".into()))
    }

    /// Re-acquire `ConsumerActive` after a verified-drain `SlabDmaLease::finish_drained()`.
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub(super) fn restore_after_dma_drain(&mut self) -> Result<()> {
        if self.ring.handles[self.slot_idx].is_quarantined() {
            self.quarantined = true;
            return Err(Error::Internal("weight_transport: slab quarantined after DMA".into()));
        }
        let lease = self.ring.handles[self.slot_idx]
            .try_acquire_consumer_lease()
            .map_err(|e| Error::Io(e.to_string()))?;
        self.lease = Some(lease);
        Ok(())
    }

    /// Permanently quarantine this slab on unconfirmed DMA/transfer drain failure.
    pub(super) fn quarantine(&mut self) {
        self.quarantined = true;
        if let Some(lease) = self.lease.take() {
            lease.quarantine();
        }
    }
}

impl Drop for RingSlotLease {
    fn drop(&mut self) {
        let handle_quarantined = self.ring.handles[self.slot_idx].is_quarantined();
        if self.quarantined || handle_quarantined {
            if let Some(lease) = self.lease.take() {
                lease.quarantine();
            }
            return;
        }
        drop(self.lease.take());
        if self.ring.handles[self.slot_idx].is_quarantined() {
            return;
        }
        let mut free = self.ring.free_slots.lock().unwrap_or_else(PoisonError::into_inner);
        free.push(self.slot_idx);
        self.ring
            .counters
            .pinned_ring_inflight_bytes
            .fetch_sub(self.ring.slab_bytes, Ordering::AcqRel);
        drop(free);
        self.ring.cvar.notify_one();
    }
}

impl PinnedRing {
    pub(super) fn new(
        slab_bytes: usize,
        counters: Arc<TransportCounters>,
        try_io_uring: bool,
    ) -> Result<(Arc<Self>, bool)> {
        let mut handles = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            handles.push(Self::alloc_slab(slab_bytes)?);
        }
        let actual_slab = handles[0].byte_len();
        let ring_bytes = actual_slab.saturating_mul(RING_SLOTS);
        let (backend, io_uring_active) = Self::init_backend(handles.clone(), try_io_uring)?;

        counters.pinned_ring_capacity_bytes.store(ring_bytes, Ordering::Release);
        let staging_guard = HostStagingGuard::new(ring_bytes);
        let compat_budget_cap = ring_bytes.min(MAX_COMPAT_BATCH_BUDGET_BYTES);
        let free_slots: Vec<usize> = (0..RING_SLOTS).rev().collect();
        Ok((
            Arc::new(Self {
                free_slots: Mutex::new(free_slots),
                cvar: Condvar::new(),
                handles,
                backend: Mutex::new(Some(backend)),
                slab_bytes: actual_slab,
                counters,
                compat_budget_cap,
                compat_budget_used: Arc::new(AtomicUsize::new(0)),
                _staging_guard: staging_guard,
            }),
            io_uring_active,
        ))
    }

    fn alloc_slab(slab_bytes: usize) -> Result<RegisteredSlabHandle> {
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        if let Ok(ctx) = crate::context() {
            if let Ok(pinned) = ctx.device.alloc_pinned(slab_bytes)
                && let Ok(slab) = kernels::metal::cuda::PinnedHostSlab::new(pinned)
            {
                return RegisteredSlabHandle::new(Box::new(slab))
                    .map_err(|e| Error::Io(e.to_string()));
            }
        }
        let bounce = AlignedBounceSlab::new(slab_bytes).map_err(|e| Error::Io(e.to_string()))?;
        RegisteredSlabHandle::new(Box::new(bounce)).map_err(|e| Error::Io(e.to_string()))
    }

    fn init_backend(
        handles: Vec<RegisteredSlabHandle>,
        try_io_uring: bool,
    ) -> Result<(PinnedSlabBackend, bool)> {
        #[cfg(all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if try_io_uring {
            use kernels::metal::sys::scatter::{IoUringScatter, MAX_REGISTERED_QD};
            match IoUringScatter::with_registered_slabs(&[], handles.clone(), Some(MAX_REGISTERED_QD))
            {
                Ok(uring) => {
                    return Ok((
                        PinnedSlabBackend::IoUring {
                            uring,
                            shard_ids: std::collections::HashMap::new(),
                        },
                        true,
                    ));
                }
                Err(err) => {
                    let errno = err.raw_os_error().unwrap_or(1);
                    eprintln!("{}", format_io_uring_unavailable_info(errno));
                }
            }
        }
        let _ = try_io_uring;
        let set = RegisteredSlabSet::attach(handles).map_err(|e| Error::Io(e.to_string()))?;
        Ok((PinnedSlabBackend::PreadFallback { _set: set }, false))
    }

    /// Blocking single-slot acquisition with `Condvar` backpressure across the 3 ring slabs.
    pub(super) fn acquire(self: &Arc<Self>) -> RingSlotLease {
        let mut free = self.free_slots.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(slot_idx) = free.pop()
                && let Ok(lease) = self.handles[slot_idx].try_acquire_consumer_lease()
            {
                self.counters
                    .pinned_ring_inflight_bytes
                    .fetch_add(self.slab_bytes, Ordering::AcqRel);
                return RingSlotLease {
                    ring: Arc::clone(self),
                    slot_idx,
                    lease: Some(lease),
                    quarantined: false,
                };
            }
            free = self.cvar.wait(free).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Non-blocking atomic reservation of `count` idle slabs (returns `ResourceExhausted` without
    /// waiting if fewer than `count` idle slabs are currently free, avoiding caller self-deadlock).
    pub(super) fn try_acquire_n(self: &Arc<Self>, count: usize) -> Result<Vec<RingSlotLease>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut free = self.free_slots.lock().unwrap_or_else(PoisonError::into_inner);
        if free.len() < count {
            return Err(Error::ResourceExhausted(format!(
                "weight_transport: batch requires {count} pinned slabs, only {} idle",
                free.len()
            )));
        }
        let mut chosen = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(idx) = free.pop() {
                chosen.push(idx);
            }
        }
        let mut leases = Vec::with_capacity(count);
        for slot_idx in chosen {
            match self.handles[slot_idx].try_acquire_consumer_lease() {
                Ok(lease) => {
                    self.counters
                        .pinned_ring_inflight_bytes
                        .fetch_add(self.slab_bytes, Ordering::AcqRel);
                    leases.push(RingSlotLease {
                        ring: Arc::clone(self),
                        slot_idx,
                        lease: Some(lease),
                        quarantined: false,
                    });
                }
                Err(e) => {
                    drop(free);
                    drop(leases);
                    return Err(Error::ResourceExhausted(format!(
                        "weight_transport: slab {slot_idx} unavailable: {e}"
                    )));
                }
            }
        }
        Ok(leases)
    }

    pub(super) fn try_reserve_compat_budget(&self, bytes: usize) -> Result<CompatBudgetGuard> {
        if bytes == 0 {
            return Ok(CompatBudgetGuard { in_use: Arc::clone(&self.compat_budget_used), bytes: 0 });
        }
        let mut cur = self.compat_budget_used.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(Error::ResourceExhausted(
                    "weight_transport: compatibility batch budget overflow".into(),
                ));
            };
            if next > self.compat_budget_cap {
                return Err(Error::ResourceExhausted(format!(
                    "weight_transport: batch requires {bytes} compatibility bytes exceeding remaining budget {} / {}",
                    self.compat_budget_cap.saturating_sub(cur),
                    self.compat_budget_cap
                )));
            }
            match self.compat_budget_used.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(CompatBudgetGuard {
                        in_use: Arc::clone(&self.compat_budget_used),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[allow(dead_code)]
    pub(super) fn downgrade_io_uring_if_active(&self) -> Result<bool> {
        let mut guard = self.backend.lock().unwrap_or_else(PoisonError::into_inner);
        #[cfg(all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if matches!(guard.as_ref(), Some(PinnedSlabBackend::IoUring { .. })) {
            let Some(PinnedSlabBackend::IoUring { uring, .. }) = guard.take() else {
                return Ok(false);
            };
            let set = uring.downgrade_to_slab_set().map_err(|e| Error::Io(e.to_string()))?;
            *guard = Some(PinnedSlabBackend::PreadFallback { _set: set });
            return Ok(true);
        }
        let _ = &mut *guard;
        Ok(false)
    }
}

/// Scoped completed-batch view over leased registered slabs yielding borrowed `&[u8]` slices in
/// exact caller order after LBA-sorted reads, with zero owned `Vec<u8>` copies.
pub(crate) struct CompletedBatchView {
    pub(super) leases: Vec<RingSlotLease>,
    /// Per caller request: `(lease_idx, range_in_slab)`.
    pub(super) spans: Vec<Option<(usize, Range<usize>)>>,
}

impl CompletedBatchView {
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.spans.len()
    }

    /// Visit the completed slice for caller index `req_idx` strictly inside `f`.
    pub(crate) fn with_slice<R>(&self, req_idx: usize, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let slot = self.spans.get(req_idx).ok_or_else(|| {
            Error::InvalidArgument(format!("batch view index {req_idx} out of bounds"))
        })?;
        match slot {
            None => Ok(f(&[])),
            Some((lease_idx, range)) => self.leases[*lease_idx].with_bytes(range.clone(), f),
        }
    }
}
