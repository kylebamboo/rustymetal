//! C0-owned exclusive device-slot range claims and unforgeable compute-fence state machine
//! (`SlotRangeTable`, `SlotCapCore`, and live CUDA `CudaDeviceSlotCap`).
//!
//! `SlotRangeTable` and `SlotCapCore` compile on all platforms so range exclusivity, checked
//! overflow bounds, compute-fence ordering, idempotent same-stream/same-event retries, and
//! quarantine semantics are verified on CPU as well as live CUDA.

use crate::cuda::capture_state::BufferFlags;
use crate::{Error, Result};
use std::sync::{Mutex, PoisonError};

/// Pinned diagnostic for overlapping exclusive device slot claims.
pub const ERR_SLOT_OVERLAP: &str = "cuda_slot: overlapping exclusive device slot range";
/// Pinned diagnostic for H2D writes to a consumed slot without an installed compute fence.
pub const ERR_SLOT_UNFENCED_WRITE: &str = "cuda_slot: unfenced write to consumed device slot";
/// Pinned diagnostic for H2D writes whose upload stream disagrees with the installed compute fence.
pub const ERR_SLOT_STREAM_MISMATCH: &str =
    "cuda_slot: upload stream does not match installed compute fence";
/// Pinned diagnostic for waiting on an event that does not match the recorded compute consumer.
pub const ERR_SLOT_EVENT_MISMATCH: &str = "cuda_slot: fence event mismatch";

/// Validated exclusive byte range `[start, end)` claimed inside a [`SlotRangeTable`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotRangeClaim {
    pub start: usize,
    pub end: usize,
}

impl SlotRangeClaim {
    #[inline]
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }
}

/// Exclusive non-overlapping byte-range claim table owned by a device buffer backing.
///
/// Clean capability drops release their `[start, end)` interval; quarantined capabilities leave
/// their interval permanently claimed so overlapping arena reclaims are refused forever.
#[derive(Debug, Default)]
pub struct SlotRangeTable {
    claimed: Mutex<Vec<(usize, usize)>>,
}

impl SlotRangeTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Atomically claim `[start, start + len)` within `capacity` bytes, refusing zero-length,
    /// overflow, out-of-bounds, overlapping ranges, and poisoned backings.
    pub fn try_claim(
        &self,
        start: usize,
        len: usize,
        capacity: usize,
        flags: &BufferFlags,
    ) -> Result<SlotRangeClaim> {
        if len == 0 {
            return Err(Error::InvalidArgument("cuda_slot: slot length must be non-zero".into()));
        }
        let Some(end) = start.checked_add(len) else {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        };
        if end > capacity {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        }
        let mut ranges = self.claimed.lock().unwrap_or_else(PoisonError::into_inner);
        if ranges.iter().any(|&(a, b)| start < b && a < end) {
            return Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()));
        }
        flags.check_usable()?;
        ranges.push((start, end));
        Ok(SlotRangeClaim { start, end })
    }

    /// Atomically claim two disjoint ping-pong slots `[base, base + slot_len)` and
    /// `[base + slot_stride, base + slot_stride + slot_len)` within `capacity` bytes.
    pub fn try_claim_two(
        &self,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
        capacity: usize,
        flags: &BufferFlags,
    ) -> Result<[SlotRangeClaim; 2]> {
        if slot_len == 0 {
            return Err(Error::InvalidArgument("cuda_slot: slot length must be non-zero".into()));
        }
        if slot_len > slot_stride {
            return Err(Error::InvalidArgument(
                "cuda_slot: slot length exceeds slot stride".into(),
            ));
        }
        let Some(ring_bytes) = slot_stride.checked_mul(2) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: usize::MAX, capacity });
        };
        let Some(ring_end) = base_offset.checked_add(ring_bytes) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: ring_bytes, capacity });
        };
        if ring_end > capacity {
            return Err(Error::OutOfBounds { offset: base_offset, len: ring_bytes, capacity });
        }
        let Some(s0_end) = base_offset.checked_add(slot_len) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: slot_len, capacity });
        };
        let Some(s1_start) = base_offset.checked_add(slot_stride) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: slot_stride, capacity });
        };
        let Some(s1_end) = s1_start.checked_add(slot_len) else {
            return Err(Error::OutOfBounds { offset: s1_start, len: slot_len, capacity });
        };
        let mut ranges = self.claimed.lock().unwrap_or_else(PoisonError::into_inner);
        let overlaps = |s: usize, e: usize| ranges.iter().any(|&(a, b)| s < b && a < e);
        if overlaps(base_offset, s0_end) || overlaps(s1_start, s1_end) {
            return Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()));
        }
        flags.check_usable()?;
        ranges.push((base_offset, s0_end));
        ranges.push((s1_start, s1_end));
        Ok([
            SlotRangeClaim { start: base_offset, end: s0_end },
            SlotRangeClaim { start: s1_start, end: s1_end },
        ])
    }

    /// Release a previously claimed `[start, end)` interval on clean capability drop.
    pub fn release(&self, start: usize, end: usize) {
        let mut ranges = self.claimed.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = ranges.iter().position(|&(a, b)| a == start && b == end) {
            ranges.swap_remove(pos);
        }
    }

    /// Number of currently active (or permanently quarantined) claimed ranges.
    pub fn active_count(&self) -> usize {
        self.claimed.lock().unwrap_or_else(PoisonError::into_inner).len()
    }
}

/// C0-private compute-fence state for a single exclusive device slot capability.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotFenceState {
    InitialUnconsumed,
    ConsumedAwaitingFence { event_id: u64 },
    FencedForStream { stream_id: u64, event_id: u64 },
    Quarantined,
}

/// Pure C0 state machine enforcing compute-fence ordering, bounds checks, idempotent
/// same-stream/same-event retries, and verified-drain state clears.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotCapCore {
    fence: SlotFenceState,
}

impl Default for SlotCapCore {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotCapCore {
    pub const fn new() -> Self {
        Self { fence: SlotFenceState::InitialUnconsumed }
    }

    pub const fn fence_state(&self) -> SlotFenceState {
        self.fence
    }

    /// Validate `wait_compute_consumed(h2d_stream_id, event_id)`.
    ///
    /// Returns `Ok(true)` if the driver `cuStreamWaitEvent` must be issued, or `Ok(false)` for an
    /// idempotent same-stream / same-event retry already in `FencedForStream`.
    pub fn validate_wait_compute_consumed(
        &self,
        h2d_stream_id: u64,
        event_id: u64,
    ) -> Result<bool> {
        match self.fence {
            SlotFenceState::ConsumedAwaitingFence { event_id: expected } => {
                if event_id != expected {
                    return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
                }
                Ok(true)
            }
            SlotFenceState::FencedForStream {
                stream_id: expected_stream,
                event_id: expected_event,
            } => {
                if event_id != expected_event {
                    return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
                }
                if h2d_stream_id != expected_stream {
                    return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
                }
                Ok(false)
            }
            SlotFenceState::InitialUnconsumed => {
                Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
            }
            SlotFenceState::Quarantined => Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            )),
        }
    }

    /// Record that `cuStreamWaitEvent(h2d_stream_id, event_id)` succeeded.
    pub fn commit_wait_compute_consumed(&mut self, h2d_stream_id: u64, event_id: u64) {
        if !matches!(self.fence, SlotFenceState::Quarantined) {
            self.fence = SlotFenceState::FencedForStream { stream_id: h2d_stream_id, event_id };
        }
    }

    /// Validate compute fence state and checked source/destination byte bounds before H2D DMA.
    pub fn validate_copy_from_pinned(
        &self,
        rel_dst_off: usize,
        src_off: usize,
        bytes: usize,
        src_len: usize,
        slot_len: usize,
        h2d_stream_id: u64,
    ) -> Result<()> {
        match self.fence {
            SlotFenceState::InitialUnconsumed => {}
            SlotFenceState::FencedForStream { stream_id, .. } if stream_id == h2d_stream_id => {}
            SlotFenceState::FencedForStream { .. } => {
                return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
            }
            SlotFenceState::ConsumedAwaitingFence { .. } => {
                return Err(Error::InvalidArgument(ERR_SLOT_UNFENCED_WRITE.into()));
            }
            SlotFenceState::Quarantined => {
                return Err(Error::Internal(
                    "cuda_slot: device slot capability is permanently quarantined".into(),
                ));
            }
        }
        let Some(rel_end) = rel_dst_off.checked_add(bytes) else {
            return Err(Error::OutOfBounds { offset: rel_dst_off, len: bytes, capacity: slot_len });
        };
        if rel_end > slot_len {
            return Err(Error::OutOfBounds { offset: rel_dst_off, len: bytes, capacity: slot_len });
        }
        let Some(src_end) = src_off.checked_add(bytes) else {
            return Err(Error::OutOfBounds { offset: src_off, len: bytes, capacity: src_len });
        };
        if src_end > src_len {
            return Err(Error::OutOfBounds { offset: src_off, len: bytes, capacity: src_len });
        }
        Ok(())
    }

    /// Validate `record_compute_consumed` before driver `cuEventRecord`.
    pub fn validate_record_compute_consumed(&self) -> Result<()> {
        if matches!(self.fence, SlotFenceState::Quarantined) {
            return Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            ));
        }
        Ok(())
    }

    /// Record that `cuEventRecord(ev, compute_queue)` succeeded for `event_id`.
    pub fn commit_record_compute_consumed(&mut self, event_id: u64) {
        if !matches!(self.fence, SlotFenceState::Quarantined) {
            self.fence = SlotFenceState::ConsumedAwaitingFence { event_id };
        }
    }

    /// Clear compute dependency ONLY after a verified `compute_queue.synchronize() == Ok(())`.
    pub fn mark_compute_drained(&mut self) {
        if matches!(
            self.fence,
            SlotFenceState::ConsumedAwaitingFence { .. } | SlotFenceState::FencedForStream { .. }
        ) {
            self.fence = SlotFenceState::InitialUnconsumed;
        }
    }

    /// Clear a transitive compute dependency ONLY after a verified `h2d_queue.synchronize() == Ok(())`
    /// on the exact fenced upload stream. Returns `true` iff `FencedForStream -> InitialUnconsumed`.
    pub fn mark_h2d_stream_drained(&mut self, drained_stream_id: u64) -> bool {
        if matches!(
            self.fence,
            SlotFenceState::FencedForStream { stream_id, .. } if stream_id == drained_stream_id
        ) {
            self.fence = SlotFenceState::InitialUnconsumed;
            true
        } else {
            false
        }
    }

    /// Permanently quarantine this capability.
    pub fn quarantine(&mut self) {
        self.fence = SlotFenceState::Quarantined;
    }
}

// ---------------------------------------------------------------------------------------
// Live CUDA C0 capability (`CudaDeviceSlotCap`)

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(super) mod live {
    use super::*;
    use crate::cuda::buffer::{BufferBacking, PinnedHostBuf};
    use crate::cuda::capture_state::ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC;
    use crate::cuda::command::{CaptureStatus, CommandQueue};
    use crate::cuda::device::DeviceInner;
    use crate::cuda::ffi::{CUdeviceptr, check_cuda};
    use crate::cuda::graph::CudaEvent;
    use core::ffi::c_void;
    use std::sync::Arc;

    /// C0-owned capability granting exclusive H2D write rights over one fixed device byte range
    /// `[dst_base, dst_base + slot_len)` with unforgeable compute-fence ordering.
    pub struct CudaDeviceSlotCap {
        backing: Arc<BufferBacking>,
        dev_ptr: CUdeviceptr,
        dst_base: usize,
        slot_len: usize,
        core: SlotCapCore,
        released_or_quarantined: bool,
    }

    impl core::fmt::Debug for CudaDeviceSlotCap {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("CudaDeviceSlotCap")
                .field("dst_base", &self.dst_base)
                .field("slot_len", &self.slot_len)
                .field("fence", &self.core.fence_state())
                .finish()
        }
    }

    // SAFETY: Owns `Arc<BufferBacking>` and exclusive range claim; all mutation requires `&mut self`.
    unsafe impl Send for CudaDeviceSlotCap {}
    // SAFETY: No interior mutability without `&mut self`.
    unsafe impl Sync for CudaDeviceSlotCap {}

    impl Drop for CudaDeviceSlotCap {
        fn drop(&mut self) {
            if !self.released_or_quarantined {
                self.backing.claimed_ranges().release(self.dst_base, self.dst_base + self.slot_len);
            }
        }
    }

    impl CudaDeviceSlotCap {
        pub(crate) fn new(
            backing: Arc<BufferBacking>,
            dev_ptr: CUdeviceptr,
            claim: SlotRangeClaim,
        ) -> Self {
            Self {
                backing,
                dev_ptr,
                dst_base: claim.start,
                slot_len: claim.len(),
                core: SlotCapCore::new(),
                released_or_quarantined: false,
            }
        }

        #[inline]
        pub fn dst_base(&self) -> usize {
            self.dst_base
        }

        #[inline]
        pub fn slot_len(&self) -> usize {
            self.slot_len
        }

        fn check_device_match(&self, other: &Arc<DeviceInner>) -> Result<()> {
            if !Arc::ptr_eq(&self.backing.device_inner_arc(), other) {
                return Err(Error::InvalidArgument("cuda_slot: device/context mismatch".into()));
            }
            Ok(())
        }

        /// Install a GPU-side wait on `h2d_queue` for the recorded `compute_consumed` event.
        ///
        /// Idempotent when retried with the exact same `(h2d_queue, ev)` while already fenced.
        pub fn wait_compute_consumed(
            &mut self,
            h2d_queue: &CommandQueue,
            ev: &CudaEvent,
        ) -> Result<()> {
            self.backing.flags().check_usable()?;
            self.check_device_match(&h2d_queue.device_arc())?;
            self.check_device_match(&ev.device_arc())?;
            let need_wait = self.core.validate_wait_compute_consumed(h2d_queue.stream_id(), ev.id())?;
            let permit = h2d_queue.acquire_ordinary_permit()?;
            let inner = self.backing.device_inner();
            inner.make_current()?;
            if h2d_queue.capture_status_current_with_permit(&permit)? != CaptureStatus::None {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
            }
            if need_wait {
                // SAFETY: Stream and event belong to the active primary context; `permit` excludes capture.
                let rc = unsafe {
                    (inner.api.cu_stream_wait_event)(
                        h2d_queue.raw_stream_with_permit(&permit),
                        ev.event,
                        0,
                    )
                };
                check_cuda(rc, "cuStreamWaitEvent")?;
                self.core.commit_wait_compute_consumed(h2d_queue.stream_id(), ev.id());
            }
            Ok(())
        }

        /// Enqueue a fence-checked asynchronous H2D DMA copy from `src` into this exclusive slot.
        pub fn copy_from_pinned_async(
            &mut self,
            rel_dst_off: usize,
            src: &PinnedHostBuf,
            src_off: usize,
            bytes: usize,
            h2d_queue: &CommandQueue,
        ) -> Result<()> {
            self.backing.flags().check_usable()?;
            self.check_device_match(&src.device_arc())?;
            self.check_device_match(&h2d_queue.device_arc())?;
            self.core.validate_copy_from_pinned(
                rel_dst_off,
                src_off,
                bytes,
                src.len(),
                self.slot_len,
                h2d_queue.stream_id(),
            )?;
            let permit = h2d_queue.acquire_ordinary_permit()?;
            let inner = self.backing.device_inner();
            inner.make_current()?;
            if h2d_queue.capture_status_current_with_permit(&permit)? != CaptureStatus::None {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
            }
            if bytes == 0 {
                return Ok(());
            }
            let Some(abs_off) = self.dst_base.checked_add(rel_dst_off) else {
                return Err(Error::OutOfBounds {
                    offset: rel_dst_off,
                    len: bytes,
                    capacity: self.slot_len,
                });
            };
            let Some(dst_addr) = self.dev_ptr.checked_add(abs_off as u64) else {
                return Err(Error::OutOfBounds {
                    offset: abs_off,
                    len: bytes,
                    capacity: self.slot_len,
                });
            };
            self.backing.mark_dma_in_flight();
            src.mark_dma_in_flight();
            // SAFETY: Fence state, context affinity, and `[rel_dst_off, rel_dst_off + bytes)` /
            // `[src_off, src_off + bytes)` bounds are validated above; `permit` excludes capture;
            // both `backing` and `src` are latched `dma_in_flight = true` before driver entry.
            let rc = unsafe {
                (inner.api.cu_memcpy_htod_async)(
                    dst_addr,
                    src.ptr().add(src_off).cast::<c_void>(),
                    bytes,
                    h2d_queue.raw_stream_with_permit(&permit),
                )
            };
            check_cuda(rc, "cuMemcpyHtoDAsync_v2")
        }

        /// Record `ev` on `compute_queue` and latch `ConsumedAwaitingFence { event_id }`.
        pub fn record_compute_consumed(
            &mut self,
            ev: &CudaEvent,
            compute_queue: &CommandQueue,
        ) -> Result<()> {
            self.backing.flags().check_usable()?;
            self.check_device_match(&ev.device_arc())?;
            self.check_device_match(&compute_queue.device_arc())?;
            self.core.validate_record_compute_consumed()?;
            let permit = compute_queue.acquire_ordinary_permit()?;
            let inner = self.backing.device_inner();
            inner.make_current()?;
            if compute_queue.capture_status_current_with_permit(&permit)? != CaptureStatus::None {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
            }
            // SAFETY: Event and stream belong to the active primary context; `permit` excludes capture.
            let rc = unsafe {
                (inner.api.cu_event_record)(ev.event, compute_queue.raw_stream_with_permit(&permit))
            };
            check_cuda(rc, "cuEventRecord")?;
            ev.set_recorded_stream(compute_queue.stream_arc());
            self.core.commit_record_compute_consumed(ev.id());
            Ok(())
        }

        /// Clear compute dependency after a verified `compute_queue.synchronize() == Ok(())`.
        pub fn mark_compute_drained(&mut self) {
            self.core.mark_compute_drained();
        }

        /// Clear transitive compute dependency after a verified `h2d_queue.synchronize() == Ok(())`.
        /// Returns `true` iff C0 transitioned `FencedForStream -> InitialUnconsumed`.
        pub fn mark_h2d_stream_drained(&mut self, drained_h2d: &CommandQueue) -> bool {
            self.core.mark_h2d_stream_drained(drained_h2d.stream_id())
        }

        /// Permanently quarantine this slot and its backing: leaves the claimed range locked in
        /// `claimed_ranges` and leaks `Arc<BufferBacking>` so overlapping reclaims and frees
        /// are permanently prevented.
        pub fn quarantine(mut self) {
            self.core.quarantine();
            self.backing.flags().mark_poisoned();
            self.released_or_quarantined = true;
            core::mem::forget(self);
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use live::CudaDeviceSlotCap;
