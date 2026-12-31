//! Live CUDA Driver API implementation of [`CudaRingOps`] over `kernels::metal::cuda`.

#![deny(unsafe_code)]
#![allow(dead_code)]

use super::{CudaRingOps, CudaTableRingCore};
use kernels::metal::cuda::{
    Buffer, CaptureStatus, CommandQueue, CudaDeviceSlotCap, CudaEvent, Device, EventDrainProof,
    PinnedHostBuf, StreamDrainProof, check_capture_no_alloc,
};
use kernels::metal::{Error, Pod, ResourceOptions, Result};
use reference::dtype::Dtype;
use std::sync::Arc;

/// Live CUDA Driver API backend for [`CudaTableRingCore`].
#[derive(Copy, Clone, Debug, Default)]
pub struct LiveCudaRingOps;

impl CudaRingOps for LiveCudaRingOps {
    type Device = Device;
    type Queue = CommandQueue;
    type Event = CudaEvent;
    type PinnedBuf = PinnedHostBuf;
    type DeviceBuf = Buffer;
    type DeviceSlotCap = CudaDeviceSlotCap;
    type StreamProof = StreamDrainProof;
    type EventProof = EventDrainProof;

    fn make_current(&self, device: &Device) -> Result<()> {
        device.make_current()
    }

    fn alloc_pinned(&self, device: &Device, bytes: usize) -> Result<PinnedHostBuf> {
        device.alloc_pinned(bytes)
    }

    fn alloc_device(&self, device: &Device, bytes: usize) -> Result<Buffer> {
        device.new_buffer(bytes, ResourceOptions::SHARED)
    }

    fn new_queue(&self, device: &Device) -> Result<CommandQueue> {
        device.new_command_queue()
    }

    fn new_event_disable_timing(&self, device: &Device) -> Result<CudaEvent> {
        device.new_event(true)
    }

    fn device_buf_len(&self, buf: &Buffer) -> usize {
        buf.len()
    }

    fn device_buf_gpu_address(&self, buf: &Buffer) -> u64 {
        buf.gpu_address()
    }

    fn device_buf_is_read_only(&self, buf: &Buffer) -> bool {
        buf.is_read_only()
    }

    fn check_queue_device_match(&self, device: &Device, queue: &CommandQueue) -> Result<()> {
        if !queue.belongs_to_device(device) {
            return Err(Error::InvalidArgument(
                "cuda_ple_ring: compute queue belongs to a different CUDA device/context".into(),
            ));
        }
        Ok(())
    }

    fn check_buffer_device_match(&self, device: &Device, buf: &Buffer) -> Result<()> {
        if !buf.belongs_to_device(device) {
            return Err(Error::InvalidArgument(
                "cuda_ple_ring: device ring buffer belongs to a different CUDA device/context"
                    .into(),
            ));
        }
        Ok(())
    }

    fn claim_two_ring_slots(
        &self,
        buf: &Buffer,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
    ) -> Result<[CudaDeviceSlotCap; 2]> {
        buf.claim_two_ring_slots(base_offset, slot_stride, slot_len)
    }

    fn pinned_write_bytes(
        &self,
        pinned: &mut PinnedHostBuf,
        offset: usize,
        src: &[u8],
    ) -> Result<()> {
        pinned.write(offset, src)
    }

    fn pinned_write_pod<T: Pod>(
        &self,
        pinned: &mut PinnedHostBuf,
        elem_offset: usize,
        src: &[T],
    ) -> Result<()> {
        pinned.write(elem_offset, src)
    }

    fn capture_status(&self, queue: &CommandQueue) -> Result<CaptureStatus> {
        queue.capture_status()
    }

    fn check_capture_no_alloc(&self) -> Result<()> {
        check_capture_no_alloc()
    }

    fn queue_wait_event(&self, queue: &CommandQueue, event: &CudaEvent) -> Result<()> {
        queue.wait_event(event)
    }

    fn queue_synchronize(&self, queue: &CommandQueue) -> Result<StreamDrainProof> {
        queue.synchronize_with_proof()
    }

    fn event_record(&self, event: &CudaEvent, queue: &CommandQueue) -> Result<()> {
        event.record(queue)
    }

    fn event_is_complete(&self, event: &CudaEvent) -> Result<bool> {
        event.is_complete()
    }

    fn event_synchronize(&self, event: &CudaEvent) -> Result<EventDrainProof> {
        event.synchronize_with_proof()
    }

    fn cap_wait_compute_consumed(
        &self,
        cap: &mut CudaDeviceSlotCap,
        h2d_queue: &CommandQueue,
        event: &CudaEvent,
    ) -> Result<()> {
        cap.wait_compute_consumed(h2d_queue, event)
    }

    fn cap_copy_from_pinned_async(
        &self,
        cap: &mut CudaDeviceSlotCap,
        rel_dst_off: usize,
        src: &PinnedHostBuf,
        src_off: usize,
        bytes: usize,
        h2d_queue: &CommandQueue,
    ) -> Result<()> {
        cap.copy_from_pinned_async(rel_dst_off, src, src_off, bytes, h2d_queue)
    }

    fn cap_record_compute_consumed(
        &self,
        cap: &mut CudaDeviceSlotCap,
        event: &CudaEvent,
        compute_queue: &CommandQueue,
    ) -> Result<()> {
        cap.record_compute_consumed(event, compute_queue)
    }

    fn cap_clear_compute_with_proof(
        &self,
        cap: &mut CudaDeviceSlotCap,
        proof: &StreamDrainProof,
    ) -> Result<bool> {
        cap.clear_compute_with_proof(proof)
    }

    fn cap_clear_compute_with_event_proof(
        &self,
        cap: &mut CudaDeviceSlotCap,
        proof: &EventDrainProof,
    ) -> Result<bool> {
        cap.clear_compute_with_event_proof(proof)
    }

    fn cap_clear_h2d_with_proof(
        &self,
        cap: &mut CudaDeviceSlotCap,
        proof: &StreamDrainProof,
    ) -> Result<bool> {
        cap.clear_h2d_with_proof(proof)
    }

    fn cap_quarantine(&self, cap: CudaDeviceSlotCap) {
        cap.quarantine();
    }
}

/// Live 2-device-slot pinned-to-graph-fixed CUDA TableRing channel.
pub type CudaPinnedGraphTableChannel = CudaTableRingCore<LiveCudaRingOps>;

impl CudaPinnedGraphTableChannel {
    /// Allocate a fresh owned 2-slot VRAM ring (`2 * slot_stride` bytes) and 2 pinned host slots.
    pub fn new_owned(
        device: Device,
        compute_queue: CommandQueue,
        max_elems: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        Self::new_owned_with_ops(LiveCudaRingOps, device, compute_queue, max_elems, dtype)
    }

    /// Borrow a fixed 64-byte-aligned 2-slot range inside an existing `Arc<Buffer>` (e.g.
    /// `DecodeArena`) with exclusive C0 slot capability claims.
    pub fn new_borrowed(
        device: Device,
        compute_queue: CommandQueue,
        buf: Arc<Buffer>,
        base_offset: usize,
        max_elems: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        Self::new_borrowed_with_ops(
            LiveCudaRingOps,
            device,
            compute_queue,
            buf,
            base_offset,
            max_elems,
            dtype,
        )
    }
}
