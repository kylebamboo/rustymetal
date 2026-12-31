//! Internal HAL trait seam ([`CudaRingOps`]), [`DeviceRingBacking`], geometry validation,
//! internal ring state types, and pinned error strings for [`super::CudaTableRingCore`].

#![deny(unsafe_code)]
#![allow(dead_code)]

use crate::ple_ring::{RING_SLOTS, ple_ring_elem_bytes};
use core::sync::atomic::{AtomicU64, Ordering};
use kernels::metal::cuda::{CaptureStatus, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC};
use kernels::metal::{Error, Pod, Result};
use reference::dtype::Dtype;
use std::sync::Arc;

static NEXT_RING_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Pinned diagnostic for stream-capture violations.
pub const ERR_CAPTURE_FORBIDDEN: &str = ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC;
/// Pinned diagnostic for cross-ring [`super::PublishedSlotToken`] misuse.
pub const ERR_PUBLISHED_TOKEN_WRONG_RING: &str =
    "cuda_ple_ring: published token belongs to a different ring";
/// Pinned diagnostic for cross-ring [`super::StagedHostSlot`] misuse.
pub const ERR_STAGED_SLOT_WRONG_RING: &str =
    "cuda_ple_ring: staged slot belongs to a different ring";
pub(super) const ERR_RING_POISONED: &str =
    "cuda_ple_ring: channel is poisoned after unconfirmed GPU drain";

pub(super) fn capture_forbidden_err() -> Error {
    Error::Internal(ERR_CAPTURE_FORBIDDEN.into())
}

/// Device ring storage ownership: freshly allocated VRAM or a caller-borrowed `Arc<B>` slice
/// from `DecodeArena` (whose `BufferBacking` stays latched non-recyclable for graph replay).
#[derive(Debug)]
pub enum DeviceRingBacking<B> {
    OwnedAlloc(B),
    BorrowedFixed { buf: Arc<B>, base_offset: usize },
}

impl<B> DeviceRingBacking<B> {
    #[inline]
    pub fn buffer(&self) -> &B {
        match self {
            Self::OwnedAlloc(b) => b,
            Self::BorrowedFixed { buf, .. } => buf,
        }
    }

    #[inline]
    pub const fn base_offset(&self) -> usize {
        match self {
            Self::OwnedAlloc(_) => 0,
            Self::BorrowedFixed { base_offset, .. } => *base_offset,
        }
    }
}

/// Internal HAL seam implemented by live `kernels::metal::cuda` handles and cross-OS mock tests.
pub trait CudaRingOps: Send + Sync + 'static {
    type Device: Send + Sync;
    type Queue: Send + Sync;
    type Event: Send + Sync;
    type PinnedBuf: Send + Sync;
    type DeviceBuf: Send + Sync;
    type DeviceSlotCap: Send + Sync;
    type StreamProof: Send + Sync;
    type EventProof: Send + Sync;

    fn make_current(&self, device: &Self::Device) -> Result<()>;
    fn alloc_pinned(&self, device: &Self::Device, bytes: usize) -> Result<Self::PinnedBuf>;
    fn alloc_device(&self, device: &Self::Device, bytes: usize) -> Result<Self::DeviceBuf>;
    fn new_queue(&self, device: &Self::Device) -> Result<Self::Queue>;
    fn new_event_disable_timing(&self, device: &Self::Device) -> Result<Self::Event>;

    fn device_buf_len(&self, buf: &Self::DeviceBuf) -> usize;
    fn device_buf_gpu_address(&self, buf: &Self::DeviceBuf) -> u64;
    fn device_buf_is_read_only(&self, buf: &Self::DeviceBuf) -> bool;
    fn check_queue_device_match(&self, device: &Self::Device, queue: &Self::Queue) -> Result<()>;
    fn check_buffer_device_match(&self, device: &Self::Device, buf: &Self::DeviceBuf) -> Result<()>;

    fn claim_two_ring_slots(
        &self,
        buf: &Self::DeviceBuf,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
    ) -> Result<[Self::DeviceSlotCap; 2]>;

    fn pinned_write_bytes(&self, pinned: &mut Self::PinnedBuf, offset: usize, src: &[u8]) -> Result<()>;
    fn pinned_write_pod<T: Pod>(&self, pinned: &mut Self::PinnedBuf, elem_offset: usize, src: &[T]) -> Result<()>;

    fn capture_status(&self, queue: &Self::Queue) -> Result<CaptureStatus>;
    fn check_capture_no_alloc(&self) -> Result<()>;

    fn queue_wait_event(&self, queue: &Self::Queue, event: &Self::Event) -> Result<()>;
    fn queue_synchronize(&self, queue: &Self::Queue) -> Result<Self::StreamProof>;
    fn event_record(&self, event: &Self::Event, queue: &Self::Queue) -> Result<()>;
    fn event_is_complete(&self, event: &Self::Event) -> Result<bool>;
    fn event_synchronize(&self, event: &Self::Event) -> Result<Self::EventProof>;

    fn cap_wait_compute_consumed(
        &self,
        cap: &mut Self::DeviceSlotCap,
        h2d_queue: &Self::Queue,
        event: &Self::Event,
    ) -> Result<()>;
    fn cap_copy_from_pinned_async(
        &self,
        cap: &mut Self::DeviceSlotCap,
        rel_dst_off: usize,
        src: &Self::PinnedBuf,
        src_off: usize,
        bytes: usize,
        h2d_queue: &Self::Queue,
    ) -> Result<()>;
    fn cap_record_compute_consumed(
        &self,
        cap: &mut Self::DeviceSlotCap,
        event: &Self::Event,
        compute_queue: &Self::Queue,
    ) -> Result<()>;
    fn cap_clear_compute_with_proof(
        &self,
        cap: &mut Self::DeviceSlotCap,
        proof: &Self::StreamProof,
    ) -> Result<bool>;
    fn cap_clear_compute_with_event_proof(
        &self,
        cap: &mut Self::DeviceSlotCap,
        proof: &Self::EventProof,
    ) -> Result<bool>;
    /// Returns `Ok(true)` iff C0 transitioned `FencedForStream -> InitialUnconsumed`.
    fn cap_clear_h2d_with_proof(
        &self,
        cap: &mut Self::DeviceSlotCap,
        proof: &Self::StreamProof,
    ) -> Result<bool>;
    fn cap_quarantine(&self, cap: Self::DeviceSlotCap);

    fn on_drain_or_leak_slot(&self, _pinned: &Self::PinnedBuf) {}
    fn on_drain_or_leak(
        &self,
        _device: &Self::Device,
        _device_ring: &DeviceRingBacking<Self::DeviceBuf>,
        _h2d_queue: &Self::Queue,
        _compute_queue: &Self::Queue,
    ) {
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum SlotPhase {
    Idle,
    Borrowing { epoch: u64 },
    Staged { epoch: u64, active_bytes: usize },
    Publishing { epoch: u64 },
    Published { epoch: u64, step_id: u64, active_bytes: usize },
    Cancelling { epoch: u64 },
    Launching { epoch: u64, step_id: u64 },
}

/// Immutable resources ordered so `device` drops LAST on clean teardown.
pub(super) struct RingResources<O: CudaRingOps> {
    pub(super) h2d_host_free_events: [O::Event; 2],
    pub(super) h2d_ready_events: [O::Event; 2],
    pub(super) compute_consumed_events: [O::Event; 2],
    pub(super) h2d_queue: O::Queue,
    pub(super) compute_queue: O::Queue,
    pub(super) device_ring: DeviceRingBacking<O::DeviceBuf>,
    pub(super) device: O::Device,
}

pub(super) struct RingState<O: CudaRingOps> {
    pub(super) phase: [SlotPhase; 2],
    pub(super) pinned_slots: [Option<O::PinnedBuf>; 2],
    pub(super) slot_caps: [Option<O::DeviceSlotCap>; 2],
    pub(super) slot_dma_pending: [bool; 2],
    pub(super) slot_event_stale: [bool; 2],
    pub(super) device_slot_in_use: [bool; 2],
    pub(super) compute_event_valid: [bool; 2],
    pub(super) compute_launch_uncertain: [bool; 2],
    pub(super) needs_h2d_sync: bool,
    pub(super) needs_compute_sync: bool,
    pub(super) poisoned: bool,
}

impl<O: CudaRingOps> RingState<O> {
    pub(super) fn new(pinned: [O::PinnedBuf; 2], caps: [O::DeviceSlotCap; 2]) -> Self {
        let [p0, p1] = pinned;
        let [c0, c1] = caps;
        Self {
            phase: [SlotPhase::Idle, SlotPhase::Idle],
            pinned_slots: [Some(p0), Some(p1)],
            slot_caps: [Some(c0), Some(c1)],
            slot_dma_pending: [false, false],
            slot_event_stale: [false, false],
            device_slot_in_use: [false, false],
            compute_event_valid: [false, false],
            compute_launch_uncertain: [false, false],
            needs_h2d_sync: false,
            needs_compute_sync: false,
            poisoned: false,
        }
    }

    pub(super) fn recompute_needs_compute_sync(&mut self) {
        self.needs_compute_sync = self.compute_launch_uncertain[0]
            || self.compute_launch_uncertain[1]
            || (0..2).any(|i| self.device_slot_in_use[i] && !self.compute_event_valid[i]);
    }

    /// Allocate a process-unique non-zero publication epoch so generations from one ring can never
    /// collide with another ring through the `(slot, generation)` [`TableRingChannel`] surface.
    pub(super) fn alloc_epoch(&mut self) -> u64 {
        loop {
            let ep = NEXT_RING_EPOCH.fetch_add(1, Ordering::Relaxed);
            if ep != 0 {
                return ep;
            }
        }
    }
}

pub(super) struct CheckedRingGeometry {
    pub(super) elem_bytes: usize,
    pub(super) slot_capacity_bytes: usize,
    pub(super) slot_stride_bytes: usize,
    pub(super) ring_bytes: usize,
}

pub(super) fn validate_ring_geometry(max_elems: usize, dtype: Dtype) -> Result<CheckedRingGeometry> {
    let elem_bytes = ple_ring_elem_bytes(dtype)?;
    let Some(slot_capacity_bytes) = max_elems.checked_mul(elem_bytes).filter(|&b| b > 0) else {
        return Err(Error::InvalidArgument(
            "cuda_ple_ring: max_elems * elem_bytes must be non-zero and fit in usize".into(),
        ));
    };
    let Some(slot_stride_bytes) = slot_capacity_bytes.checked_add(63).map(|v| v & !63) else {
        return Err(Error::InvalidArgument("cuda_ple_ring: slot stride alignment overflow".into()));
    };
    let Some(ring_bytes) = slot_stride_bytes.checked_mul(RING_SLOTS) else {
        return Err(Error::InvalidArgument("cuda_ple_ring: 2-slot ring byte size overflow".into()));
    };
    Ok(CheckedRingGeometry { elem_bytes, slot_capacity_bytes, slot_stride_bytes, ring_bytes })
}
