//! Two-device-slot ping-pong CUDA Graph TableRing HAL (`CudaTableRingCore<O>`).
//!
//! Eliminates static CUDA Graph serialization by staging `[Graph(t) reading d_slot[s ^ 1] ||
//! H2D(t+1) writing d_slot[s]]` behind C0-owned exclusive slot capabilities (`CudaDeviceSlotCap`),
//! process-unique `ring_id` token binding, unwind-safe RAII guards/leases, and mandatory `Drop`
//! `drain_or_leak`.

#![deny(unsafe_code)]
#![allow(dead_code)]

mod guards;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod live;
#[cfg(test)]
mod mock_tests;
mod ops;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use guards::{ComputeLaunchLease, HostSlotWriteGuard, PublishedSlotToken, StagedHostSlot};
#[allow(unused_imports)]
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use live::{CudaPinnedGraphTableChannel, LiveCudaRingOps};
#[allow(unused_imports)]
pub use ops::{
    CudaRingOps, DeviceRingBacking, ERR_CAPTURE_FORBIDDEN, ERR_PUBLISHED_TOKEN_WRONG_RING,
    ERR_STAGED_SLOT_WRONG_RING,
};

use super::{RING_SLOTS, StagingTransportMode};
use core::sync::atomic::{AtomicU64, Ordering};
use guards::{CancelRevertGuard, PrepareRevertGuard, PublishScopeGuard};
use kernels::metal::cuda::CaptureStatus;
use kernels::metal::{Error, Result};
use ops::{
    CheckedRingGeometry, ERR_RING_POISONED, RingResources, RingState, SlotPhase,
    capture_forbidden_err, validate_ring_geometry,
};
use reference::dtype::Dtype;
use std::sync::{Arc, Mutex, PoisonError};

static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);

/// 2-device-slot ping-pong pinned-host-to-fixed-device ring channel for static CUDA Graph replay.
pub struct CudaTableRingCore<O: CudaRingOps> {
    pub(self) ops: O,
    ring_id: u64,
    dtype: Dtype,
    elem_bytes: usize,
    max_elems: usize,
    slot_capacity_bytes: usize,
    slot_stride_bytes: usize,
    ring_bytes: usize,
    base_offset: usize,
    resources: Option<RingResources<O>>,
    state: Mutex<RingState<O>>,
    h2d_enqueue_lock: Mutex<()>,
}

impl<O: CudaRingOps> CudaTableRingCore<O> {
    /// Allocate a fresh owned 2-slot device ring (`2 * slot_stride` bytes) plus 2 pinned host slots.
    pub fn new_owned_with_ops(
        ops: O,
        device: O::Device,
        compute_queue: O::Queue,
        max_elems: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let geom = validate_ring_geometry(max_elems, dtype)?;
        ops.check_capture_no_alloc()?;
        ops.check_queue_device_match(&device, &compute_queue)?;
        ops.make_current(&device)?;
        let device_buf = ops.alloc_device(&device, geom.ring_bytes)?;
        let backing = DeviceRingBacking::OwnedAlloc(device_buf);
        Self::finish_init(ops, device, compute_queue, backing, max_elems, dtype, geom)
    }

    /// Bind onto a caller-borrowed `Arc<DeviceBuf>` slice (e.g. `DecodeArena`) at 64-byte aligned
    /// `base_offset`, claiming two exclusive C0 device slots over `[base_offset, base_offset + 2*stride)`.
    pub fn new_borrowed_with_ops(
        ops: O,
        device: O::Device,
        compute_queue: O::Queue,
        buf: Arc<O::DeviceBuf>,
        base_offset: usize,
        max_elems: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let geom = validate_ring_geometry(max_elems, dtype)?;
        if !base_offset.is_multiple_of(64) {
            return Err(Error::InvalidArgument(
                "cuda_ple_ring: borrowed base_offset must be 64-byte aligned".into(),
            ));
        }
        let buf_len = ops.device_buf_len(&buf);
        let Some(end) = base_offset.checked_add(geom.ring_bytes) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: geom.ring_bytes, capacity: buf_len });
        };
        if end > buf_len {
            return Err(Error::OutOfBounds { offset: base_offset, len: geom.ring_bytes, capacity: buf_len });
        }
        if ops.device_buf_is_read_only(&buf) {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        ops.check_capture_no_alloc()?;
        ops.check_queue_device_match(&device, &compute_queue)?;
        ops.check_buffer_device_match(&device, &buf)?;
        ops.make_current(&device)?;
        let backing = DeviceRingBacking::BorrowedFixed { buf, base_offset };
        Self::finish_init(ops, device, compute_queue, backing, max_elems, dtype, geom)
    }

    fn finish_init(
        ops: O,
        device: O::Device,
        compute_queue: O::Queue,
        device_ring: DeviceRingBacking<O::DeviceBuf>,
        max_elems: usize,
        dtype: Dtype,
        geom: CheckedRingGeometry,
    ) -> Result<Self> {
        let base_offset = device_ring.base_offset();
        let [cap0, cap1] = ops.claim_two_ring_slots(
            device_ring.buffer(),
            base_offset,
            geom.slot_stride_bytes,
            geom.slot_capacity_bytes,
        )?;
        let p0 = ops.alloc_pinned(&device, geom.slot_capacity_bytes)?;
        let p1 = ops.alloc_pinned(&device, geom.slot_capacity_bytes)?;
        let h2d_queue = ops.new_queue(&device)?;
        let h2d_host_free_events = [ops.new_event_disable_timing(&device)?, ops.new_event_disable_timing(&device)?];
        let h2d_ready_events = [ops.new_event_disable_timing(&device)?, ops.new_event_disable_timing(&device)?];
        let compute_consumed_events = [ops.new_event_disable_timing(&device)?, ops.new_event_disable_timing(&device)?];
        let ring_id = NEXT_RING_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            ops, ring_id, dtype, elem_bytes: geom.elem_bytes, max_elems,
            slot_capacity_bytes: geom.slot_capacity_bytes, slot_stride_bytes: geom.slot_stride_bytes,
            ring_bytes: geom.ring_bytes, base_offset,
            resources: Some(RingResources {
                h2d_host_free_events, h2d_ready_events, compute_consumed_events,
                h2d_queue, compute_queue, device_ring, device,
            }),
            state: Mutex::new(RingState::new([p0, p1], [cap0, cap1])),
            h2d_enqueue_lock: Mutex::new(()),
        })
    }

    #[inline] pub const fn ring_id(&self) -> u64 { self.ring_id }
    #[inline] pub const fn transport_mode(&self) -> StagingTransportMode { StagingTransportMode::CudaPinnedToGraphFixed }
    #[inline] pub const fn dtype(&self) -> Dtype { self.dtype }
    #[inline] pub const fn elem_bytes(&self) -> usize { self.elem_bytes }
    #[inline] pub const fn max_elems(&self) -> usize { self.max_elems }
    #[inline] pub const fn slot_capacity_bytes(&self) -> usize { self.slot_capacity_bytes }
    #[inline] pub const fn slot_stride_bytes(&self) -> usize { self.slot_stride_bytes }
    #[inline] pub const fn ring_bytes(&self) -> usize { self.ring_bytes }
    #[inline] pub const fn device_ring_base_offset(&self) -> usize { self.base_offset }
    #[inline] pub const fn slot_for_step(step: u64) -> usize { (step as usize) & 1 }

    pub fn is_poisoned(&self) -> bool {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).poisoned
    }

    pub fn device_ring_buffer(&self) -> Option<&O::DeviceBuf> {
        self.resources.as_ref().map(|r| r.device_ring.buffer())
    }

    pub fn slot_device_offset(&self, slot: usize) -> Result<usize> {
        if slot >= RING_SLOTS {
            return Err(Error::InvalidArgument(format!("cuda_ple_ring: slot {slot} out of range ({RING_SLOTS})")));
        }
        let Some(rel) = slot.checked_mul(self.slot_stride_bytes) else {
            return Err(Error::OutOfBounds { offset: slot, len: self.slot_stride_bytes, capacity: self.ring_bytes });
        };
        let Some(abs) = self.base_offset.checked_add(rel) else {
            return Err(Error::OutOfBounds { offset: self.base_offset, len: rel, capacity: self.ring_bytes });
        };
        Ok(abs)
    }

    pub fn slot_device_addr(&self, slot: usize) -> Result<u64> {
        let off = self.slot_device_offset(slot)?;
        let off_u64 = u64::try_from(off)
            .map_err(|_| Error::InvalidArgument("cuda_ple_ring: slot offset exceeds u64 range".into()))?;
        let res = self.resources_ref()?;
        let base_addr = self.ops.device_buf_gpu_address(res.device_ring.buffer());
        let Some(addr) = base_addr.checked_add(off_u64) else {
            return Err(Error::InvalidArgument("cuda_ple_ring: slot device address overflow".into()));
        };
        Ok(addr)
    }

    fn resources_ref(&self) -> Result<&RingResources<O>> {
        self.resources
            .as_ref()
            .ok_or_else(|| Error::Internal("cuda_ple_ring: ring resources unavailable".into()))
    }

    /// Wait for any prior H2D DMA off pinned host slot `slot` and return an exclusive write guard.
    pub fn wait_and_borrow_host_slot(
        &self,
        slot: usize,
        active_bytes: usize,
    ) -> Result<HostSlotWriteGuard<'_, O>> {
        if slot >= RING_SLOTS {
            return Err(Error::InvalidArgument(format!("cuda_ple_ring: slot {slot} out of range ({RING_SLOTS})")));
        }
        if active_bytes > self.slot_capacity_bytes || !active_bytes.is_multiple_of(self.elem_bytes) {
            return Err(Error::InvalidArgument(format!(
                "cuda_ple_ring: active_bytes ({active_bytes}) invalid for capacity {} / elem_bytes {}",
                self.slot_capacity_bytes, self.elem_bytes
            )));
        }
        let res = self.resources_ref()?;
        self.ops.make_current(&res.device)?;
        let (guard, dma_pending, event_stale) = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.poisoned {
                return Err(Error::Internal(ERR_RING_POISONED.into()));
            }
            if st.phase[slot] != SlotPhase::Idle {
                return Err(Error::InvalidArgument(format!(
                    "cuda_ple_ring: slot {slot} is not idle (phase {:?})", st.phase[slot]
                )));
            }
            let pinned = st.pinned_slots[slot]
                .take()
                .ok_or_else(|| Error::Internal("cuda_ple_ring: missing pinned slot buffer".into()))?;
            let epoch = st.alloc_epoch();
            st.phase[slot] = SlotPhase::Borrowing { epoch };
            (HostSlotWriteGuard::new(self, slot, epoch, active_bytes, pinned), st.slot_dma_pending[slot], st.slot_event_stale[slot])
        };
        if dma_pending {
            self.ops.check_capture_no_alloc()?;
            if event_stale {
                self.ops.queue_synchronize(&res.h2d_queue)?;
            } else if !self.ops.event_is_complete(&res.h2d_host_free_events[slot])? {
                self.ops.event_synchronize(&res.h2d_host_free_events[slot])?;
            }
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.slot_dma_pending[slot] = false;
            st.slot_event_stale[slot] = false;
        }
        Ok(guard)
    }

    /// Submit an async H2D copy for a staged host slot onto `h2d_queue` with compute-fence ordering
    /// and DMA-UAF pre-issue latching.
    pub fn publish_host_slot(
        &self,
        mut staged: StagedHostSlot<'_, O>,
        step_id: u64,
    ) -> Result<PublishedSlotToken> {
        if staged.ring_id != self.ring_id {
            return Err(Error::InvalidArgument(ERR_STAGED_SLOT_WRONG_RING.into()));
        }
        let (s, epoch, active_bytes) = (staged.slot, staged.epoch, staged.active_bytes);
        let res = self.resources_ref()?;
        let _h2d_guard = self.h2d_enqueue_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let (mut guard, need_compute_wait) = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.poisoned {
                return Err(Error::Internal(ERR_RING_POISONED.into()));
            }
            if st.phase[s] != (SlotPhase::Staged { epoch, active_bytes }) {
                return Err(Error::InvalidArgument("cuda_ple_ring: slot is not staged with matching epoch".into()));
            }
            if st.device_slot_in_use[s] && !st.compute_event_valid[s] {
                return Err(Error::Internal("cuda_ple_ring: missing valid compute_consumed event for in-use slot".into()));
            }
            let slot_cap = st.slot_caps[s]
                .take()
                .ok_or_else(|| Error::Internal("cuda_ple_ring: missing C0 device slot capability".into()))?;
            let pinned_buf = staged.take_for_publish()?;
            let need_compute_wait = st.device_slot_in_use[s];
            st.phase[s] = SlotPhase::Publishing { epoch };
            (PublishScopeGuard::new(self, s, epoch, pinned_buf, slot_cap), need_compute_wait)
        };

        self.ops.make_current(&res.device)?;
        self.ops.check_capture_no_alloc()?;
        if self.ops.capture_status(&res.compute_queue)? != CaptureStatus::None
            || self.ops.capture_status(&res.h2d_queue)? != CaptureStatus::None
        {
            return Err(capture_forbidden_err());
        }
        if need_compute_wait {
            self.ops.cap_wait_compute_consumed(guard.slot_cap_mut()?, &res.h2d_queue, &res.compute_consumed_events[s])?;
            guard.fence_installed = true;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.slot_dma_pending[s] = true;
            st.slot_event_stale[s] = true;
            st.needs_h2d_sync = true;
        }
        guard.dma_started = true;
        let (cap, pinned) = guard.parts_for_copy()?;
        self.ops.cap_copy_from_pinned_async(cap, 0, pinned, 0, active_bytes, &res.h2d_queue)?;
        self.ops.event_record(&res.h2d_host_free_events[s], &res.h2d_queue)?;
        self.ops.event_record(&res.h2d_ready_events[s], &res.h2d_queue)?;
        Ok(guard.commit(step_id, active_bytes))
    }

    /// Enqueue `compute_queue.wait_event(&h2d_ready_events[slot])` outside graph capture and return
    /// an armed `!Send + !Sync` [`ComputeLaunchLease`].
    pub fn prepare_gpu_layer_wait(
        &self,
        token: &PublishedSlotToken,
    ) -> Result<ComputeLaunchLease<'_, O>> {
        if token.ring_id != self.ring_id {
            return Err(Error::InvalidArgument(ERR_PUBLISHED_TOKEN_WRONG_RING.into()));
        }
        let s = token.slot;
        if s >= RING_SLOTS {
            return Err(Error::InvalidArgument(format!("cuda_ple_ring: slot {s} out of range ({RING_SLOTS})")));
        }
        let res = self.resources_ref()?;
        let revert = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.poisoned {
                return Err(Error::Internal(ERR_RING_POISONED.into()));
            }
            let (step_id, active_bytes) = match st.phase[s] {
                SlotPhase::Published { epoch, step_id, active_bytes } if epoch == token.epoch => (step_id, active_bytes),
                _ => return Err(Error::InvalidArgument("cuda_ple_ring: slot is not published with matching epoch".into())),
            };
            let slot_cap = st.slot_caps[s]
                .take()
                .ok_or_else(|| Error::Internal("cuda_ple_ring: missing C0 device slot capability".into()))?;
            st.phase[s] = SlotPhase::Launching { epoch: token.epoch, step_id };
            PrepareRevertGuard::new(self, s, token.epoch, step_id, active_bytes, slot_cap)
        };

        self.ops.make_current(&res.device)?;
        self.ops.check_capture_no_alloc()?;
        if self.ops.capture_status(&res.compute_queue)? != CaptureStatus::None
            || self.ops.capture_status(&res.h2d_queue)? != CaptureStatus::None
        {
            return Err(capture_forbidden_err());
        }
        self.ops.queue_wait_event(&res.compute_queue, &res.h2d_ready_events[s])?;

        {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.compute_launch_uncertain[s] = true;
            st.needs_compute_sync = true;
            st.compute_event_valid[s] = false;
        }
        Ok(revert.into_lease())
    }

    /// Cancel an unlaunched published slot after draining `h2d_queue` and reconciling C0 fence state.
    pub fn cancel_published_slot(&self, token: &PublishedSlotToken) -> Result<()> {
        if token.ring_id != self.ring_id {
            return Err(Error::InvalidArgument(ERR_PUBLISHED_TOKEN_WRONG_RING.into()));
        }
        let s = token.slot;
        if s >= RING_SLOTS {
            return Err(Error::InvalidArgument(format!("cuda_ple_ring: slot {s} out of range ({RING_SLOTS})")));
        }
        let res = self.resources_ref()?;
        let mut revert = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.poisoned {
                return Err(Error::Internal(ERR_RING_POISONED.into()));
            }
            let (step_id, active_bytes) = match st.phase[s] {
                SlotPhase::Published { epoch, step_id, active_bytes } if epoch == token.epoch => (step_id, active_bytes),
                _ => return Err(Error::InvalidArgument("cuda_ple_ring: slot is not published with matching epoch".into())),
            };
            st.phase[s] = SlotPhase::Cancelling { epoch: token.epoch };
            CancelRevertGuard::new(self, s, token.epoch, step_id, active_bytes)
        };

        self.ops.make_current(&res.device)?;
        self.ops.check_capture_no_alloc()?;
        if self.ops.capture_status(&res.h2d_queue)? != CaptureStatus::None
            || self.ops.capture_status(&res.compute_queue)? != CaptureStatus::None
        {
            return Err(capture_forbidden_err());
        }

        let _h2d_guard = self.h2d_enqueue_lock.lock().unwrap_or_else(PoisonError::into_inner);
        match self.ops.queue_synchronize(&res.h2d_queue) {
            Ok(()) => {
                revert.disarm();
                let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(cap) = st.slot_caps[s].as_mut()
                    && self.ops.cap_mark_h2d_drained(cap, &res.h2d_queue)
                {
                    st.device_slot_in_use[s] = false;
                    st.compute_event_valid[s] = false;
                    st.recompute_needs_compute_sync();
                }
                st.slot_dma_pending[s] = false;
                st.slot_event_stale[s] = false;
                st.phase[s] = SlotPhase::Idle;
                Ok(())
            }
            Err(e) => {
                revert.disarm();
                self.state.lock().unwrap_or_else(PoisonError::into_inner).poisoned = true;
                Err(e)
            }
        }
    }

    fn recover_uncertain_compute(&self, slot: usize, slot_cap: Option<O::DeviceSlotCap>) {
        let drained = self.resources.as_ref().is_some_and(|res| {
            self.ops.make_current(&res.device).is_ok()
                && self.ops.queue_synchronize(&res.compute_queue).is_ok()
        });
        if drained {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(mut cap) = slot_cap {
                self.ops.cap_mark_compute_drained(&mut cap);
                st.slot_caps[slot] = Some(cap);
            }
            st.compute_launch_uncertain[slot] = false;
            st.device_slot_in_use[slot] = false;
            st.compute_event_valid[slot] = false;
            st.recompute_needs_compute_sync();
            st.phase[slot] = SlotPhase::Idle;
        } else {
            {
                let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                st.poisoned = true;
                st.compute_launch_uncertain[slot] = true;
                st.needs_compute_sync = true;
                st.device_slot_in_use[slot] = true;
                st.compute_event_valid[slot] = false;
            }
            if let Some(cap) = slot_cap {
                self.ops.cap_quarantine(cap);
            }
        }
    }
}

impl<O: CudaRingOps> Drop for CudaTableRingCore<O> {
    fn drop(&mut self) {
        let Some(res) = self.resources.take() else { return };
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let all_drained = if st.poisoned {
            false
        } else if self.ops.make_current(&res.device).is_err() {
            st.poisoned = true;
            false
        } else {
            let mut ok = true;
            let need_compute_stream = st.needs_compute_sync
                || st.compute_launch_uncertain[0]
                || st.compute_launch_uncertain[1]
                || (0..2).any(|s| st.device_slot_in_use[s] && !st.compute_event_valid[s]);
            if need_compute_stream && self.ops.queue_synchronize(&res.compute_queue).is_err() {
                ok = false;
            }
            for s in 0..2 {
                if ok
                    && st.device_slot_in_use[s]
                    && st.compute_event_valid[s]
                    && self.ops.event_synchronize(&res.compute_consumed_events[s]).is_err()
                {
                    ok = false;
                }
            }
            if ok
                && (st.needs_h2d_sync || st.slot_dma_pending[0] || st.slot_dma_pending[1])
                && self.ops.queue_synchronize(&res.h2d_queue).is_err()
            {
                ok = false;
            }
            ok
        };

        if all_drained {
            st.slot_caps = [None, None];
            st.pinned_slots = [None, None];
            drop(st);
            drop(res);
        } else {
            st.poisoned = true;
            let caps = core::mem::take(&mut st.slot_caps);
            let leaked_pinned = core::mem::take(&mut st.pinned_slots);
            drop(st);
            for cap in caps.into_iter().flatten() {
                self.ops.cap_quarantine(cap);
            }
            self.ops.on_drain_or_leak(&res.device, &res.device_ring, &res.h2d_queue, &res.compute_queue);
            core::mem::forget((leaked_pinned, res));
        }
    }
}
