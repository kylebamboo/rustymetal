//! Triple-buffered registered-slab host ring (`PinnedRing`), exclusive slot leases
//! (`RingSlotLease`), compatibility budget guard, and scoped zero-copy batch view.

use super::backends::TransportCounters;
use super::{RING_SLOTS, WeightShard};
use crate::alloc::HostStagingGuard;
use crate::{Error, Result};
#[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
use kernels::metal::sys::scatter::{
    AlignedDiskRead, DIRECT_ALIGN, MAX_REGISTERED_SQE_BYTES, is_io_uring_availability_error,
};
use kernels::metal::sys::scatter::{
    AlignedBounceSlab, RegisteredSlabHandle, RegisteredSlabSet, SlabConsumerLease,
};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Separate aggregate host-RAM cap (`64 MiB`) for public `PinnedBatchGuard::slices` compatibility
/// `Vec<u8>` materialization.
pub const MAX_COMPAT_BATCH_BUDGET_BYTES: usize = 64 << 20;

/// Format the pinned stderr diagnostic emitted once when `io_uring` falls back to bounded `pread`.
#[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) fn format_io_uring_unavailable_info(errno: i32) -> String {
    format!("weight_transport: info: io_uring unavailable ({errno}); using bounded pread fallback")
}

/// Split an outward-aligned `[aligned_off, aligned_off + direct_read_len)` window into one wave of
/// `<= MAX_REGISTERED_SQE_BYTES` (`4 MiB`), `4 KiB`-aligned [`AlignedDiskRead`] SQEs with
/// sequential destination offsets (`0, 4 MiB, ...`) and `flags_reserved: 0`.
#[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(super) fn plan_registered_slab_wave(
    file_idx: u16,
    aligned_off: u64,
    direct_read_len: usize,
) -> Result<(Vec<usize>, Vec<AlignedDiskRead>)> {
    if direct_read_len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let max_chunk = MAX_REGISTERED_SQE_BYTES & !(DIRECT_ALIGN - 1);
    let count = direct_read_len.div_ceil(max_chunk);
    let mut dst_offsets = Vec::with_capacity(count);
    let mut reads = Vec::with_capacity(count);
    let mut done = 0usize;
    while done < direct_read_len {
        let len = (direct_read_len - done).min(max_chunk);
        let len_u32 = u32::try_from(len).map_err(|_| {
            Error::InvalidArgument(format!("weight_transport: SQE length {len} exceeds u32::MAX"))
        })?;
        let off = aligned_off.checked_add(done as u64).ok_or_else(|| {
            Error::Io(format!("weight_transport: read offset overflow at {aligned_off} + {done}"))
        })?;
        dst_offsets.push(done);
        reads.push(AlignedDiskRead {
            file_idx,
            flags_reserved: 0,
            aligned_len: len_u32,
            aligned_offset: off,
        });
        done += len;
    }
    Ok((dst_offsets, reads))
}

/// Unified slab backend retaining `[base, base + len)` interval ownership across attached
/// `IoUringScatter` and ringless `PreadFallback`.
enum PinnedSlabBackend {
    #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
    IoUring {
        uring: kernels::metal::sys::scatter::IoUringScatter,
        shard_ids: std::collections::HashMap<kernels::metal::sys::fs::FileId, u16>,
    },
    #[cfg(test)]
    TestFaultingUring {
        set: Option<RegisteredSlabSet>,
        next_res: Option<(std::io::Result<Vec<usize>>, bool)>,
    },
    PreadFallback {
        _set: RegisteredSlabSet,
    },
}

#[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
impl PinnedSlabBackend {
    fn can_cleanly_downgrade(&self) -> bool {
        match self {
            #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
            Self::IoUring { uring, .. } => uring.can_cleanly_downgrade(),
            #[cfg(test)]
            Self::TestFaultingUring { set, .. } => set.is_some(),
            Self::PreadFallback { .. } => false,
        }
    }

    fn downgrade_to_slab_set(self) -> std::io::Result<RegisteredSlabSet> {
        match self {
            #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
            Self::IoUring { uring, .. } => uring.downgrade_to_slab_set(),
            #[cfg(test)]
            Self::TestFaultingUring { set, .. } => set.ok_or_else(|| {
                std::io::Error::other("weight_transport: slab set unavailable for downgrade")
            }),
            Self::PreadFallback { _set } => Ok(_set),
        }
    }
}

struct RingSlotPool {
    free: Vec<usize>,
    usable_slots: usize,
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
    slot_pool: Mutex<RingSlotPool>,
    cvar: Condvar,
    handles: Vec<RegisteredSlabHandle>,
    #[cfg_attr(not(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))), allow(dead_code))]
    backend: Mutex<Option<PinnedSlabBackend>>,
    #[cfg_attr(not(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))), allow(dead_code))]
    fallback_logged: AtomicBool,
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
        if valid_bytes == 0 {
            return Ok(());
        }
        #[cfg(test)]
        if self.try_test_faulting_uring(aligned_off, valid_bytes)? {
            return Ok(());
        }
        #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
        if let Some(file) = shard.file()
            && self.try_read_via_io_uring(shard, file, aligned_off, direct_read_len, valid_bytes)?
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

    /// Shared production `io_uring` wave outcome handler: verifies returned valid byte counts,
    /// preserves slab quarantine on poisoned handles, cleanly downgrades to `PreadFallback` on
    /// runtime availability errors (returning `Ok(false)` to retry once via bounded `pread`), and
    /// fails closed on data/short-read errors without retrying.
    #[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    fn handle_uring_read_outcome(
        &mut self,
        aligned_off: u64,
        valid_bytes: usize,
        res: std::io::Result<Vec<usize>>,
        mut guard: std::sync::MutexGuard<'_, Option<PinnedSlabBackend>>,
    ) -> Result<bool> {
        match res {
            Ok(valid_counts) => {
                drop(guard);
                let lease = self.ring.handles[self.slot_idx]
                    .try_acquire_consumer_lease()
                    .map_err(|e| Error::Io(e.to_string()))?;
                self.lease = Some(lease);
                let got: usize = valid_counts.iter().copied().sum();
                if got < valid_bytes {
                    return Err(Error::Io(format!(
                        "weight_transport: short read at offset {aligned_off} (got {got} of {valid_bytes} bytes)"
                    )));
                }
                Ok(true)
            }
            Err(e) => {
                if self.ring.handles[self.slot_idx].is_quarantined() {
                    drop(guard);
                    self.quarantined = true;
                    return Err(Error::Io(e.to_string()));
                }
                let can_downgrade = is_io_uring_availability_error(&e)
                    && guard.as_ref().is_some_and(PinnedSlabBackend::can_cleanly_downgrade);
                if can_downgrade
                    && let Some(backend) = guard.take()
                {
                    match backend.downgrade_to_slab_set() {
                        Ok(set) => {
                            *guard = Some(PinnedSlabBackend::PreadFallback { _set: set });
                            drop(guard);
                            self.ring
                                .log_io_uring_unavailable_once(e.raw_os_error().unwrap_or(1));
                            let lease = self.ring.handles[self.slot_idx]
                                .try_acquire_consumer_lease()
                                .map_err(|err| Error::Io(err.to_string()))?;
                            self.lease = Some(lease);
                            return Ok(false);
                        }
                        Err(downgrade_err) => {
                            drop(guard);
                            self.quarantined = true;
                            return Err(Error::Io(downgrade_err.to_string()));
                        }
                    }
                }
                drop(guard);
                if let Ok(lease) = self.ring.handles[self.slot_idx].try_acquire_consumer_lease() {
                    self.lease = Some(lease);
                }
                Err(Error::Io(e.to_string()))
            }
        }
    }

    #[cfg(test)]
    fn try_test_faulting_uring(&mut self, aligned_off: u64, valid_bytes: usize) -> Result<bool> {
        let ring = Arc::clone(&self.ring);
        let mut guard = ring.backend.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(PinnedSlabBackend::TestFaultingUring { next_res, .. }) = guard.as_mut() else {
            return Ok(false);
        };
        let Some((res, poisoned)) = next_res.take() else {
            return Ok(false);
        };
        // Mirror `try_read_via_io_uring`: release consumer lease into DMA ownership, quarantine
        // the real `RegisteredSlabHandle` if poisoned, then route through the EXACT production
        // `handle_uring_read_outcome` downgrade/short-read handler.
        if poisoned {
            if let Some(lease) = self.lease.take() {
                lease.quarantine();
            }
        } else {
            drop(self.lease.take());
        }
        self.handle_uring_read_outcome(aligned_off, valid_bytes, res, guard)
    }

    #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn try_read_via_io_uring(
        &mut self,
        shard: &dyn WeightShard,
        file: &std::fs::File,
        aligned_off: u64,
        direct_read_len: usize,
        valid_bytes: usize,
    ) -> Result<bool> {
        let Ok(expected_id) = kernels::metal::sys::fs::file_id(file) else {
            return Ok(false);
        };
        let ring = Arc::clone(&self.ring);
        let mut guard = ring.backend.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(PinnedSlabBackend::IoUring { uring, shard_ids }) = guard.as_mut() else {
            return Ok(false);
        };
        let file_idx = match shard_ids.get(&expected_id).copied() {
            Some(idx) => idx,
            None => match uring.attach_shard_verified(shard.path(), expected_id) {
                Ok(idx) => {
                    shard_ids.insert(expected_id, idx);
                    idx
                }
                Err(_) => return Ok(false),
            },
        };
        let (dst_offsets, reads) = plan_registered_slab_wave(file_idx, aligned_off, direct_read_len)?;
        // Release `ConsumerActive -> Idle` while `io_uring` owns exclusive DMA on `self.slot_idx`
        // (`self.slot_idx` remains popped from `slot_pool`, so no other caller can acquire it).
        drop(self.lease.take());
        let res = uring.read_scatter_into_registered_slab(self.slot_idx, &dst_offsets, &reads);
        self.handle_uring_read_outcome(aligned_off, valid_bytes, res, guard)
    }

    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub(super) fn is_handle_quarantined(&self) -> bool {
        self.ring.handles[self.slot_idx].is_quarantined()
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
            self.ring.retire_quarantined_slot();
            return;
        }
        drop(self.lease.take());
        if self.ring.handles[self.slot_idx].is_quarantined() {
            self.ring.retire_quarantined_slot();
            return;
        }
        let mut pool = self.ring.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        pool.free.push(self.slot_idx);
        self.ring
            .counters
            .pinned_ring_inflight_bytes
            .fetch_sub(self.ring.slab_bytes, Ordering::AcqRel);
        drop(pool);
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
        let fallback_logged = AtomicBool::new(false);
        let (backend, io_uring_active) =
            Self::init_backend(handles.clone(), try_io_uring, &fallback_logged)?;

        counters.pinned_ring_capacity_bytes.store(ring_bytes, Ordering::Release);
        let staging_guard = HostStagingGuard::new(ring_bytes);
        let compat_budget_cap = ring_bytes.min(MAX_COMPAT_BATCH_BUDGET_BYTES);
        let free: Vec<usize> = (0..RING_SLOTS).rev().collect();
        Ok((
            Arc::new(Self {
                slot_pool: Mutex::new(RingSlotPool { free, usable_slots: RING_SLOTS }),
                cvar: Condvar::new(),
                handles,
                backend: Mutex::new(Some(backend)),
                fallback_logged,
                slab_bytes: actual_slab,
                counters,
                compat_budget_cap,
                compat_budget_used: Arc::new(AtomicUsize::new(0)),
                _staging_guard: staging_guard,
            }),
            io_uring_active,
        ))
    }

    #[cfg(any(test, all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    fn log_io_uring_unavailable_once(&self, errno: i32) {
        if !self.fallback_logged.swap(true, Ordering::AcqRel) {
            eprintln!("{}", format_io_uring_unavailable_info(errno));
        }
    }

    fn retire_quarantined_slot(&self) {
        let mut pool = self.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        pool.usable_slots = pool.usable_slots.saturating_sub(1);
        if pool.usable_slots == 0 {
            self.cvar.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn inject_test_uring_runtime_fault(&self, err: std::io::Error, poisoned: bool) {
        self.inject_test_uring_wave_result(Err(err), poisoned);
    }

    #[cfg(test)]
    pub(super) fn inject_test_uring_wave_result(
        &self,
        res: std::io::Result<Vec<usize>>,
        poisoned: bool,
    ) {
        let mut guard = self.backend.lock().unwrap_or_else(PoisonError::into_inner);
        let prev = guard.take();
        let set = match prev {
            Some(PinnedSlabBackend::PreadFallback { _set }) => Some(_set),
            Some(PinnedSlabBackend::TestFaultingUring { set, .. }) => set,
            #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
            Some(PinnedSlabBackend::IoUring { uring, .. }) => uring.downgrade_to_slab_set().ok(),
            None => None,
        };
        *guard = Some(PinnedSlabBackend::TestFaultingUring { set, next_res: Some((res, poisoned)) });
    }

    #[cfg(test)]
    pub(super) fn quarantine_idle_handle_for_test(&self, slot_idx: usize) {
        if let Ok(lease) = self.handles[slot_idx].try_acquire_consumer_lease() {
            lease.quarantine();
        }
    }

    #[cfg(test)]
    pub(super) fn is_pread_fallback_active(&self) -> bool {
        let guard = self.backend.lock().unwrap_or_else(PoisonError::into_inner);
        matches!(guard.as_ref(), Some(PinnedSlabBackend::PreadFallback { .. }))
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
        fallback_logged: &AtomicBool,
    ) -> Result<(PinnedSlabBackend, bool)> {
        #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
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
                    if !fallback_logged.swap(true, Ordering::AcqRel) {
                        eprintln!("{}", format_io_uring_unavailable_info(errno));
                    }
                }
            }
        }
        let _ = (try_io_uring, fallback_logged);
        let set = RegisteredSlabSet::attach(handles).map_err(|e| Error::Io(e.to_string()))?;
        Ok((PinnedSlabBackend::PreadFallback { _set: set }, false))
    }

    fn try_acquire_locked(self: &Arc<Self>, pool: &mut RingSlotPool) -> Result<Option<RingSlotLease>> {
        loop {
            if pool.usable_slots == 0 {
                return Err(Error::ResourceExhausted(
                    "weight_transport: all pinned staging slabs are quarantined".into(),
                ));
            }
            let Some(slot_idx) = pool.free.pop() else {
                return Ok(None);
            };
            if let Ok(lease) = self.handles[slot_idx].try_acquire_consumer_lease() {
                self.counters
                    .pinned_ring_inflight_bytes
                    .fetch_add(self.slab_bytes, Ordering::AcqRel);
                return Ok(Some(RingSlotLease {
                    ring: Arc::clone(self),
                    slot_idx,
                    lease: Some(lease),
                    quarantined: false,
                }));
            }
            pool.usable_slots = pool.usable_slots.saturating_sub(1);
            if pool.usable_slots == 0 {
                self.cvar.notify_all();
                return Err(Error::ResourceExhausted(
                    "weight_transport: all pinned staging slabs are quarantined".into(),
                ));
            }
        }
    }

    /// Non-blocking single-slot acquisition: returns `Err(ResourceExhausted)` when all slabs are
    /// quarantined, `Ok(None)` when every usable slab is currently checked out, or `Ok(Some(lease))`.
    pub(super) fn try_acquire(self: &Arc<Self>) -> Result<Option<RingSlotLease>> {
        let mut pool = self.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        self.try_acquire_locked(&mut pool)
    }

    /// Blocking single-slot acquisition with `Condvar` backpressure across the 3 ring slabs.
    ///
    /// Fails closed immediately (waking all blocked waiters) if all slabs become quarantined.
    pub(super) fn acquire(self: &Arc<Self>) -> Result<RingSlotLease> {
        let mut pool = self.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(lease) = self.try_acquire_locked(&mut pool)? {
                return Ok(lease);
            }
            pool = self.cvar.wait(pool).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Non-blocking atomic reservation of `count` idle slabs (returns `ResourceExhausted` without
    /// waiting if fewer than `count` idle slabs are currently free, avoiding caller self-deadlock).
    pub(super) fn try_acquire_n(self: &Arc<Self>, count: usize) -> Result<Vec<RingSlotLease>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut pool = self.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.usable_slots == 0 {
            return Err(Error::ResourceExhausted(
                "weight_transport: all pinned staging slabs are quarantined".into(),
            ));
        }
        if pool.free.len() < count {
            return Err(Error::ResourceExhausted(format!(
                "weight_transport: batch requires {count} pinned slabs, only {} idle",
                pool.free.len()
            )));
        }
        let mut chosen = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(idx) = pool.free.pop() {
                chosen.push(idx);
            }
        }
        let mut leases = Vec::with_capacity(count);
        for (pos, &slot_idx) in chosen.iter().enumerate() {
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
                    pool.free.extend_from_slice(&chosen[pos + 1..]);
                    pool.usable_slots = pool.usable_slots.saturating_sub(1);
                    self.cvar.notify_all();
                    drop(pool);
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
