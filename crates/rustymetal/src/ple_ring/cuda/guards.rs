//! Unwind-safe, ring-bound RAII guards and tokens for [`CudaTableRingCore`].

#![deny(unsafe_code)]
#![allow(dead_code)]

use super::ops::{SlotPhase, capture_forbidden_err};
use super::{CudaRingOps, CudaTableRingCore};
use crate::ple_ring::{DeviceTableBinding, RingSlotError, StagingTransportMode};
use core::marker::PhantomData;
use kernels::metal::cuda::CaptureStatus;
use kernels::metal::{Error, Pod, Result};
use reference::dtype::Dtype;
use std::sync::PoisonError;

/// Move-only token identifying a published slot owned by a specific [`CudaTableRingCore`].
#[derive(Debug, PartialEq, Eq)]
pub struct PublishedSlotToken {
    pub(super) ring_id: u64,
    pub(super) slot: usize,
    pub(super) epoch: u64,
    pub(super) step_id: u64,
    pub(super) active_bytes: usize,
}

impl PublishedSlotToken {
    #[inline] pub const fn ring_id(&self) -> u64 { self.ring_id }
    #[inline] pub const fn slot(&self) -> usize { self.slot }
    #[inline] pub const fn epoch(&self) -> u64 { self.epoch }
    #[inline] pub const fn step_id(&self) -> u64 { self.step_id }
    #[inline] pub const fn active_bytes(&self) -> usize { self.active_bytes }
}

/// Exclusive host-side write guard over one pinned slot; reverts `Borrowing -> Idle` on drop.
pub struct HostSlotWriteGuard<'a, O: CudaRingOps> {
    pub(super) ring: &'a CudaTableRingCore<O>,
    pub(super) ring_id: u64,
    pub(super) slot: usize,
    pub(super) epoch: u64,
    pub(super) active_bytes: usize,
    pub(super) pinned_buf: Option<O::PinnedBuf>,
    pub(super) active: bool,
}

impl<'a, O: CudaRingOps> HostSlotWriteGuard<'a, O> {
    pub(super) fn new(
        ring: &'a CudaTableRingCore<O>,
        slot: usize,
        epoch: u64,
        active_bytes: usize,
        pinned_buf: O::PinnedBuf,
    ) -> Self {
        Self { ring, ring_id: ring.ring_id(), slot, epoch, active_bytes, pinned_buf: Some(pinned_buf), active: true }
    }

    #[inline] pub const fn ring_id(&self) -> u64 { self.ring_id }
    #[inline] pub const fn slot(&self) -> usize { self.slot }
    #[inline] pub const fn epoch(&self) -> u64 { self.epoch }
    #[inline] pub const fn generation(&self) -> u64 { self.epoch }
    #[inline] pub const fn dtype(&self) -> Dtype { self.ring.dtype() }
    #[inline] pub const fn active_bytes(&self) -> usize { self.active_bytes }

    /// Write raw bytes into `[byte_offset, byte_offset + src.len())` within `active_bytes`.
    pub fn write_bytes(&mut self, byte_offset: usize, src: &[u8]) -> Result<()> {
        let Some(end) = byte_offset.checked_add(src.len()) else {
            return Err(Error::OutOfBounds { offset: byte_offset, len: src.len(), capacity: self.active_bytes });
        };
        if end > self.active_bytes {
            return Err(Error::OutOfBounds { offset: byte_offset, len: src.len(), capacity: self.active_bytes });
        }
        let pinned = self.pinned_buf.as_mut()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing pinned slot buffer".into()))?;
        self.ring.ops.pinned_write_bytes(pinned, byte_offset, src)
    }

    /// Write `Pod` elements into the pinned slot starting at `elem_offset` within `active_bytes`.
    pub fn write_pod<T: Pod>(&mut self, elem_offset: usize, src: &[T]) -> Result<()> {
        let elem_size = size_of::<T>();
        let Some(bytes) = src.len().checked_mul(elem_size) else {
            return Err(Error::OutOfBounds { offset: elem_offset, len: usize::MAX, capacity: self.active_bytes });
        };
        let Some(byte_off) = elem_offset.checked_mul(elem_size) else {
            return Err(Error::OutOfBounds { offset: elem_offset, len: bytes, capacity: self.active_bytes });
        };
        let Some(end) = byte_off.checked_add(bytes) else {
            return Err(Error::OutOfBounds { offset: byte_off, len: bytes, capacity: self.active_bytes });
        };
        if end > self.active_bytes {
            return Err(Error::OutOfBounds { offset: byte_off, len: bytes, capacity: self.active_bytes });
        }
        let pinned = self.pinned_buf.as_mut()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing pinned slot buffer".into()))?;
        self.ring.ops.pinned_write_pod(pinned, elem_offset, src)
    }

    /// Atomically transition `Borrowing -> Staged` while keeping ownership of `pinned_buf`.
    pub fn finish_write(mut self) -> StagedHostSlot<'a, O> {
        let pinned_buf = self.pinned_buf.take();
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.phase[self.slot] == (SlotPhase::Borrowing { epoch: self.epoch }) {
            st.phase[self.slot] = SlotPhase::Staged { epoch: self.epoch, active_bytes: self.active_bytes };
        }
        self.active = false;
        StagedHostSlot {
            ring: self.ring,
            ring_id: self.ring_id,
            slot: self.slot,
            epoch: self.epoch,
            active_bytes: self.active_bytes,
            pinned_buf,
            active: true,
        }
    }

    /// Convenience handoff: stage and immediately publish for `step_id`.
    pub fn publish(self, step_id: u64) -> Result<PublishedSlotToken> {
        let ring = self.ring;
        let staged = self.finish_write();
        ring.publish_host_slot(staged, step_id)
    }

    /// Stage and publish for `step_id`, returning both a [`DeviceTableBinding`] (matching
    /// [`crate::ple_ring::TableRingChannel`]) and the ring-bound [`PublishedSlotToken`].
    pub fn publish_binding(
        self,
        step_id: u64,
    ) -> core::result::Result<(DeviceTableBinding, PublishedSlotToken), RingSlotError> {
        let dtype = self.ring.dtype();
        let active_elems = self.active_bytes / self.ring.elem_bytes();
        let tok = self
            .publish(step_id)
            .map_err(|e| RingSlotError::StorageError(e.to_string()))?;
        let binding = DeviceTableBinding {
            slot: tok.slot(),
            generation: tok.epoch(),
            dtype,
            active_elems,
            byte_len: tok.active_bytes(),
            transport: StagingTransportMode::CudaPinnedToGraphFixed,
        };
        Ok((binding, tok))
    }
}

impl<O: CudaRingOps> Drop for HostSlotWriteGuard<'_, O> {
    fn drop(&mut self) {
        if !self.active { return; }
        self.active = false;
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(buf) = self.pinned_buf.take() {
            st.pinned_slots[self.slot] = Some(buf);
        }
        if st.phase[self.slot] == (SlotPhase::Borrowing { epoch: self.epoch }) {
            st.phase[self.slot] = SlotPhase::Idle;
        }
    }
}

/// Staged host slot awaiting [`CudaTableRingCore::publish_host_slot`]; reverts `Staged -> Idle` on drop.
pub struct StagedHostSlot<'a, O: CudaRingOps> {
    pub(super) ring: &'a CudaTableRingCore<O>,
    pub(super) ring_id: u64,
    pub(super) slot: usize,
    pub(super) epoch: u64,
    pub(super) active_bytes: usize,
    pub(super) pinned_buf: Option<O::PinnedBuf>,
    pub(super) active: bool,
}

impl<O: CudaRingOps> StagedHostSlot<'_, O> {
    #[inline] pub const fn ring_id(&self) -> u64 { self.ring_id }
    #[inline] pub const fn slot(&self) -> usize { self.slot }
    #[inline] pub const fn epoch(&self) -> u64 { self.epoch }
    #[inline] pub const fn generation(&self) -> u64 { self.epoch }
    #[inline] pub const fn dtype(&self) -> Dtype { self.ring.dtype() }
    #[inline] pub const fn active_bytes(&self) -> usize { self.active_bytes }

    pub(super) fn take_for_publish(&mut self) -> Result<O::PinnedBuf> {
        let buf = self.pinned_buf.take()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: staged slot buffer already consumed".into()))?;
        self.active = false;
        Ok(buf)
    }
}

impl<O: CudaRingOps> Drop for StagedHostSlot<'_, O> {
    fn drop(&mut self) {
        if !self.active { return; }
        self.active = false;
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(buf) = self.pinned_buf.take() {
            st.pinned_slots[self.slot] = Some(buf);
        }
        if st.phase[self.slot] == (SlotPhase::Staged { epoch: self.epoch, active_bytes: self.active_bytes }) {
            st.phase[self.slot] = SlotPhase::Idle;
        }
    }
}

/// Internal RAII guard owning `(pinned_buf, slot_cap)` across all fallible/panicking work inside
/// `publish_host_slot`. Drains H2D or quarantines/leaks on failure or unwind.
pub(super) struct PublishScopeGuard<'a, O: CudaRingOps> {
    ring: &'a CudaTableRingCore<O>,
    slot: usize,
    epoch: u64,
    pinned_buf: Option<O::PinnedBuf>,
    slot_cap: Option<O::DeviceSlotCap>,
    pub(super) dma_started: bool,
    pub(super) fence_installed: bool,
    active: bool,
}

impl<'a, O: CudaRingOps> PublishScopeGuard<'a, O> {
    pub(super) fn new(
        ring: &'a CudaTableRingCore<O>,
        slot: usize,
        epoch: u64,
        pinned_buf: O::PinnedBuf,
        slot_cap: O::DeviceSlotCap,
    ) -> Self {
        Self {
            ring, slot, epoch,
            pinned_buf: Some(pinned_buf),
            slot_cap: Some(slot_cap),
            dma_started: false,
            fence_installed: false,
            active: true,
        }
    }

    pub(super) fn parts_for_copy(&mut self) -> Result<(&mut O::DeviceSlotCap, &O::PinnedBuf)> {
        let cap = self.slot_cap.as_mut()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing slot cap in publish guard".into()))?;
        let pinned = self.pinned_buf.as_ref()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing pinned buf in publish guard".into()))?;
        Ok((cap, pinned))
    }

    pub(super) fn slot_cap_mut(&mut self) -> Result<&mut O::DeviceSlotCap> {
        self.slot_cap.as_mut()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing slot cap in publish guard".into()))
    }

    pub(super) fn commit(mut self, step_id: u64, active_bytes: usize) -> PublishedSlotToken {
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.pinned_slots[self.slot] = self.pinned_buf.take();
        st.slot_caps[self.slot] = self.slot_cap.take();
        st.slot_event_stale[self.slot] = false;
        st.phase[self.slot] = SlotPhase::Published { epoch: self.epoch, step_id, active_bytes };
        self.active = false;
        PublishedSlotToken { ring_id: self.ring.ring_id(), slot: self.slot, epoch: self.epoch, step_id, active_bytes }
    }
}

impl<O: CudaRingOps> Drop for PublishScopeGuard<'_, O> {
    fn drop(&mut self) {
        if !self.active { return; }
        self.active = false;
        let s = self.slot;
        if !self.dma_started {
            let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(buf) = self.pinned_buf.take() { st.pinned_slots[s] = Some(buf); }
            if let Some(cap) = self.slot_cap.take() { st.slot_caps[s] = Some(cap); }
            if st.phase[s] == (SlotPhase::Publishing { epoch: self.epoch }) {
                st.phase[s] = SlotPhase::Idle;
            }
            return;
        }
        let h2d_proof = self.ring.resources.as_ref().and_then(|res| {
            if self.ring.ops.check_capture_no_alloc().is_err() {
                return None;
            }
            self.ring.ops.make_current(&res.device).ok()?;
            self.ring.ops.queue_synchronize(&res.h2d_queue).ok()
        });
        let clear_res = match (h2d_proof, self.slot_cap.as_mut()) {
            (Some(ref proof), Some(cap)) => self.ring.ops.cap_clear_h2d_with_proof(cap, proof),
            (Some(_), None) => Ok(false),
            (None, _) => Err(Error::Internal("cuda_ple_ring: H2D drain unavailable".into())),
        };
        if let Ok(fence_cleared) = clear_res {
            let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(buf) = self.pinned_buf.take() { st.pinned_slots[s] = Some(buf); }
            if let Some(cap) = self.slot_cap.take() { st.slot_caps[s] = Some(cap); }
            st.slot_dma_pending[s] = true;
            st.slot_event_stale[s] = true;
            st.needs_h2d_sync = true;
            if self.fence_installed && fence_cleared {
                st.device_slot_in_use[s] = false;
                st.compute_event_valid[s] = false;
                st.recompute_needs_compute_sync();
            }
            st.phase[s] = SlotPhase::Idle;
        } else {
            {
                let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
                st.poisoned = true;
                st.slot_dma_pending[s] = true;
                st.slot_event_stale[s] = true;
                st.needs_h2d_sync = true;
            }
            if let Some(cap) = self.slot_cap.take() { self.ring.ops.cap_quarantine(cap); }
            if let Some(pinned) = self.pinned_buf.take() {
                self.ring.ops.on_drain_or_leak_slot(&pinned);
                core::mem::forget(pinned);
            }
        }
    }
}

/// Internal revert guard for `prepare_gpu_layer_wait` before `queue_wait_event` succeeds.
pub(super) struct PrepareRevertGuard<'a, O: CudaRingOps> {
    ring: &'a CudaTableRingCore<O>,
    slot: usize,
    epoch: u64,
    step_id: u64,
    active_bytes: usize,
    slot_cap: Option<O::DeviceSlotCap>,
    active: bool,
}

impl<'a, O: CudaRingOps> PrepareRevertGuard<'a, O> {
    pub(super) fn new(
        ring: &'a CudaTableRingCore<O>,
        slot: usize,
        epoch: u64,
        step_id: u64,
        active_bytes: usize,
        slot_cap: O::DeviceSlotCap,
    ) -> Self {
        Self { ring, slot, epoch, step_id, active_bytes, slot_cap: Some(slot_cap), active: true }
    }

    pub(super) fn into_lease(mut self) -> ComputeLaunchLease<'a, O> {
        self.active = false;
        ComputeLaunchLease {
            ring: self.ring,
            ring_id: self.ring.ring_id(),
            slot: self.slot,
            epoch: self.epoch,
            step_id: self.step_id,
            slot_cap: self.slot_cap.take(),
            finished: false,
            _not_send_sync: PhantomData,
        }
    }
}

impl<O: CudaRingOps> Drop for PrepareRevertGuard<'_, O> {
    fn drop(&mut self) {
        if !self.active { return; }
        self.active = false;
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(cap) = self.slot_cap.take() { st.slot_caps[self.slot] = Some(cap); }
        if st.phase[self.slot] == (SlotPhase::Launching { epoch: self.epoch, step_id: self.step_id }) {
            st.phase[self.slot] = SlotPhase::Published { epoch: self.epoch, step_id: self.step_id, active_bytes: self.active_bytes };
        }
    }
}

/// Internal revert guard for `cancel_published_slot` before H2D sync begins.
pub(super) struct CancelRevertGuard<'a, O: CudaRingOps> {
    ring: &'a CudaTableRingCore<O>,
    slot: usize,
    epoch: u64,
    step_id: u64,
    active_bytes: usize,
    active: bool,
}

impl<'a, O: CudaRingOps> CancelRevertGuard<'a, O> {
    pub(super) fn new(
        ring: &'a CudaTableRingCore<O>,
        slot: usize,
        epoch: u64,
        step_id: u64,
        active_bytes: usize,
    ) -> Self {
        Self { ring, slot, epoch, step_id, active_bytes, active: true }
    }

    pub(super) fn disarm(&mut self) { self.active = false; }
}

impl<O: CudaRingOps> Drop for CancelRevertGuard<'_, O> {
    fn drop(&mut self) {
        if !self.active { return; }
        self.active = false;
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.phase[self.slot] == (SlotPhase::Cancelling { epoch: self.epoch }) {
            st.phase[self.slot] = SlotPhase::Published { epoch: self.epoch, step_id: self.step_id, active_bytes: self.active_bytes };
        }
    }
}

/// `!Send + !Sync` exclusive launch lease armed across GPU launch and `mark_gpu_layer_queued`.
pub struct ComputeLaunchLease<'a, O: CudaRingOps> {
    ring: &'a CudaTableRingCore<O>,
    ring_id: u64,
    slot: usize,
    epoch: u64,
    step_id: u64,
    slot_cap: Option<O::DeviceSlotCap>,
    finished: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl<O: CudaRingOps> ComputeLaunchLease<'_, O> {
    #[inline] pub const fn ring_id(&self) -> u64 { self.ring_id }
    #[inline] pub const fn slot(&self) -> usize { self.slot }
    #[inline] pub const fn epoch(&self) -> u64 { self.epoch }
    #[inline] pub const fn step_id(&self) -> u64 { self.step_id }

    /// Record `compute_consumed_events[slot]` on `compute_queue` and release the slot back to `Idle`.
    pub fn mark_gpu_layer_queued(mut self) -> Result<()> {
        let res = self.ring.resources.as_ref()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: ring resources unavailable".into()))?;
        self.ring.ops.make_current(&res.device)?;
        self.ring.ops.check_capture_no_alloc()?;
        if self.ring.ops.capture_status(&res.compute_queue)? != CaptureStatus::None {
            return Err(capture_forbidden_err());
        }
        let s = self.slot;
        let cap_mut = self.slot_cap.as_mut()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: missing slot capability in launch lease".into()))?;
        self.ring.ops.cap_record_compute_consumed(cap_mut, &res.compute_consumed_events[s], &res.compute_queue)?;
        let mut st = self.ring.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.slot_caps[s] = self.slot_cap.take();
        st.device_slot_in_use[s] = true;
        st.compute_event_valid[s] = true;
        st.compute_launch_uncertain[s] = false;
        st.recompute_needs_compute_sync();
        st.phase[s] = SlotPhase::Idle;
        self.finished = true;
        Ok(())
    }
}

impl<O: CudaRingOps> Drop for ComputeLaunchLease<'_, O> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.ring.recover_uncertain_compute(self.slot, self.slot_cap.take());
        }
    }
}
