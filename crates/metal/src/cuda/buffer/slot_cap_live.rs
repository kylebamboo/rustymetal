//! Live CUDA C0 exclusive device-slot capability (`CudaDeviceSlotCap`) enforcing unforgeable
//! proof-verified fence clearing, event recording-generation binding, and drop-time drain-or-quarantine.

use super::slot_cap::{
    EventDrainProof, SlotCapCore, SlotDropDisposition, SlotRangeClaim, StreamDrainProof,
    next_fence_seq,
};
use crate::cuda::buffer::{BufferBacking, PinnedHostBuf};
use crate::cuda::capture_state::{ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC, capture_no_alloc_active};
use crate::cuda::command::{CaptureStatus, CommandQueue, StreamInner};
use crate::cuda::device::DeviceInner;
use crate::cuda::ffi::{CUDA_SUCCESS, CUdeviceptr, check_cuda};
use crate::cuda::graph::CudaEvent;
use crate::{Error, Result};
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
    last_compute_stream: Option<Arc<StreamInner>>,
    last_h2d_stream: Option<Arc<StreamInner>>,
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
        if self.released_or_quarantined {
            return;
        }
        self.released_or_quarantined = true;
        let claim = SlotRangeClaim { start: self.dst_base, end: self.dst_base + self.slot_len };
        let need_compute = !matches!(
            self.core.fence_state(),
            super::slot_cap::SlotFenceState::InitialUnconsumed
        );
        let need_h2d = self.core.pending_h2d_write().is_some()
            || matches!(
                self.core.fence_state(),
                super::slot_cap::SlotFenceState::FencedForStream { .. }
            );
        let backing = &self.backing;
        let compute_stream = self.last_compute_stream.as_ref();
        let h2d_stream = self.last_h2d_stream.as_ref();
        let disp = self.core.resolve_drop(
            backing.claimed_ranges(),
            claim,
            backing.flags(),
            capture_no_alloc_active(),
            || Self::try_drop_drain_parts(backing, compute_stream, h2d_stream, need_compute, need_h2d),
        );
        if disp == SlotDropDisposition::QuarantineLeak {
            core::mem::forget(Arc::clone(&self.backing));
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
            last_compute_stream: None,
            last_h2d_stream: None,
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

    fn try_sync_stream_inner(stream: &Arc<StreamInner>) -> bool {
        if capture_no_alloc_active() {
            return false;
        }
        let Ok(_permit) = stream.gate.try_acquire_ordinary() else {
            return false;
        };
        if stream.device.make_current().is_err() {
            return false;
        }
        // SAFETY: `stream.stream` is a live non-capturing `CUstream` under `_permit`.
        unsafe { (stream.device.api.cu_stream_synchronize)(stream.stream) == CUDA_SUCCESS }
    }

    fn try_drop_drain_parts(
        backing: &Arc<BufferBacking>,
        last_compute_stream: Option<&Arc<StreamInner>>,
        last_h2d_stream: Option<&Arc<StreamInner>>,
        need_compute: bool,
        need_h2d: bool,
    ) -> bool {
        if capture_no_alloc_active() {
            return false;
        }
        let compute_ok = !need_compute || last_compute_stream.is_some_and(Self::try_sync_stream_inner);
        let h2d_ok = !need_h2d || last_h2d_stream.is_some_and(Self::try_sync_stream_inner);
        if compute_ok && h2d_ok {
            return true;
        }
        // Fallback: context-wide drain gated on `ContextAdmission::try_acquire_drop_sync`.
        backing.device_inner().try_drop_ctx_synchronize()
    }

    /// Install a GPU-side wait on `h2d_queue` for the exact recorded `compute_consumed` event
    /// generation.
    ///
    /// Serializes against concurrent `CudaEvent::record` via the event's internal record lock so
    /// externally re-recording `ev` on another stream is always rejected before `cuStreamWaitEvent`.
    /// Idempotent when retried with the exact same `(h2d_queue, ev, record_gen)`.
    pub fn wait_compute_consumed(
        &mut self,
        h2d_queue: &CommandQueue,
        ev: &CudaEvent,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        self.check_device_match(&h2d_queue.device_arc())?;
        self.check_device_match(&ev.device_arc())?;
        let permit = h2d_queue.acquire_ordinary_permit()?;
        let inner = self.backing.device_inner();
        inner.make_current()?;
        if h2d_queue.capture_status_current_with_permit(&permit)? != CaptureStatus::None {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        let h2d_stream_id = h2d_queue.stream_id();
        let ev_id = ev.id();
        let raw_stream = h2d_queue.raw_stream_with_permit(&permit);
        let recorded_gen = ev.with_record_lock(|rec_gen, rec_stream_id| {
            let need_wait = self.core.validate_wait_compute_consumed(
                h2d_stream_id,
                ev_id,
                rec_gen,
                rec_stream_id,
            )?;
            if need_wait {
                // SAFETY: Stream and event belong to the active primary context; `permit`
                // excludes capture and the event record lock excludes concurrent re-recording.
                let rc = unsafe { (inner.api.cu_stream_wait_event)(raw_stream, ev.event, 0) };
                check_cuda(rc, "cuStreamWaitEvent")?;
            }
            Ok((need_wait, rec_gen))
        })?;
        if recorded_gen.0 {
            let fenced_seq = next_fence_seq();
            self.core.commit_wait_compute_consumed(h2d_stream_id, ev_id, recorded_gen.1, fenced_seq);
            self.last_h2d_stream = Some(h2d_queue.stream_arc());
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
        check_cuda(rc, "cuMemcpyHtoDAsync_v2")?;
        let write_seq = next_fence_seq();
        self.core.commit_copy_from_pinned(h2d_queue.stream_id(), write_seq);
        self.last_h2d_stream = Some(h2d_queue.stream_arc());
        Ok(())
    }

    /// Record `ev` on `compute_queue` and latch `ConsumedAwaitingFence` bound to the exact
    /// recording generation and compute stream.
    pub fn record_compute_consumed(
        &mut self,
        ev: &CudaEvent,
        compute_queue: &CommandQueue,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        self.check_device_match(&ev.device_arc())?;
        self.check_device_match(&compute_queue.device_arc())?;
        self.core.validate_record_compute_consumed(compute_queue.stream_id())?;
        let permit = compute_queue.acquire_ordinary_permit()?;
        let inner = self.backing.device_inner();
        inner.make_current()?;
        if compute_queue.capture_status_current_with_permit(&permit)? != CaptureStatus::None {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        let raw_stream = compute_queue.raw_stream_with_permit(&permit);
        let stream_arc = compute_queue.stream_arc();
        let (rec_gen, recorded_seq) = ev.record_under_lock(stream_arc.clone(), || {
            // SAFETY: Event and stream belong to the active primary context; `permit` excludes capture.
            let rc = unsafe { (inner.api.cu_event_record)(ev.event, raw_stream) };
            check_cuda(rc, "cuEventRecord")?;
            Ok(next_fence_seq())
        })?;
        self.core.commit_record_compute_consumed(
            compute_queue.stream_id(),
            ev.id(),
            rec_gen,
            recorded_seq,
        );
        self.last_compute_stream = Some(stream_arc);
        Ok(())
    }

    /// Clear compute dependency ONLY using an unforgeable C0 [`StreamDrainProof`] minted by
    /// `compute_queue.synchronize_with_proof()` strictly after `record_compute_consumed`.
    pub fn clear_compute_with_proof(&mut self, proof: &StreamDrainProof) -> Result<bool> {
        let cleared = self.core.clear_compute_with_proof(proof)?;
        if cleared {
            self.last_compute_stream = None;
        }
        Ok(cleared)
    }

    /// Clear compute dependency ONLY using an unforgeable C0 [`EventDrainProof`] minted by
    /// `compute_consumed_event.synchronize_with_proof()` matching the exact recording generation.
    pub fn clear_compute_with_event_proof(&mut self, proof: &EventDrainProof) -> Result<bool> {
        let cleared = self.core.clear_compute_with_event_proof(proof)?;
        if cleared {
            self.last_compute_stream = None;
        }
        Ok(cleared)
    }

    /// Clear transitive compute dependency and/or pending H2D DMA ONLY using an unforgeable C0
    /// [`StreamDrainProof`] minted by `h2d_queue.synchronize_with_proof()`.
    pub fn clear_h2d_with_proof(&mut self, proof: &StreamDrainProof) -> Result<bool> {
        let cleared = self.core.clear_h2d_with_proof(proof)?;
        if cleared {
            self.last_compute_stream = None;
        }
        if self.core.pending_h2d_write().is_none()
            && !matches!(
                self.core.fence_state(),
                super::slot_cap::SlotFenceState::FencedForStream { .. }
            )
        {
            self.last_h2d_stream = None;
        }
        Ok(cleared)
    }

    /// Permanently quarantine this slot and its backing: leaves the claimed range permanently
    /// quarantined in `claimed_ranges` and leaks `Arc<BufferBacking>` so overlapping reclaims and
    /// frees are permanently prevented.
    pub fn quarantine(mut self) {
        self.core.quarantine();
        self.backing.claimed_ranges().mark_quarantined(self.dst_base, self.dst_base + self.slot_len);
        self.backing.flags().mark_poisoned();
        self.released_or_quarantined = true;
        core::mem::forget(self);
    }
}
