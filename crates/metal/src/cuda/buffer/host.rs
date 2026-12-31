//! CUDA page-locked host memory (`PinnedHostBuf`, `RegisteredHostMem`), exclusively-owned
//! `host_scatter::RegisteredSlab` wrapper (`PinnedHostSlab`), and verified-drain async H2D
//! transfer handle (`RegisteredSlabTransfer`).
//!
//! Every `Drop` path applies `drain_or_leak` semantics: if `dma_in_flight` is set and
//! `make_current()` or `cuCtxSynchronize()` fails, host pages (and `Arc<DeviceInner>` /
//! `HostMem`) are intentionally leaked rather than freed or unmapped while GPU DMA may still
//! touch them.

use super::BufferBacking;
use crate::cuda::capture_state::BufferFlags;
use crate::cuda::command::CommandQueue;
use crate::cuda::device::DeviceInner;
use crate::cuda::ffi::{CUdeviceptr, check_cuda};
use crate::cuda::graph::CudaEvent;
use crate::cuda::{check_range, checked_elem_range};
use crate::host_scatter::{DIRECT_ALIGN, RegisteredSlab, SlabDmaLease};
use crate::{Error, HostMem, Pod, Result};
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

static PINNED_HOST_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Live bytes currently backed by CUDA page-locked host allocations (`PinnedHostBuf`).
///
/// Incremented in [`PinnedHostBuf::from_raw`] and decremented in `PinnedHostBufInner::drop` ONLY
/// after DMA drain is confirmed and `cuMemFreeHost` runs (leaked allocations remain counted).
pub fn pinned_host_live_bytes() -> usize {
    PINNED_HOST_LIVE_BYTES.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------------------
// PinnedHostBuf (Arc-backed so GraphRetained can retain without side-channel raw pointers)

pub(crate) struct PinnedHostBufInner {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    pub(crate) dma_in_flight: AtomicBool,
    pub(crate) inner: Arc<DeviceInner>,
}

// SAFETY: `PinnedHostBufInner` owns its page-locked host allocation; interior mutation is
// restricted to atomic DMA fencing and callers synchronize before host reads/writes.
unsafe impl Send for PinnedHostBufInner {}
// SAFETY: Same as `Send`.
unsafe impl Sync for PinnedHostBufInner {}

impl PinnedHostBufInner {
    pub(crate) fn mark_dma_in_flight(&self) {
        self.dma_in_flight.store(true, Ordering::Release);
    }
}

impl Drop for PinnedHostBufInner {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let needs_drain = self.dma_in_flight.load(Ordering::Acquire);
        let can_free = if needs_drain {
            self.inner.try_drop_ctx_synchronize()
        } else {
            self.inner.make_current().is_ok()
        };
        if can_free {
            // SAFETY: `self.ptr` was allocated by `cuMemAllocHost_v2` and DMA drain is confirmed.
            let _ = unsafe { (self.inner.api.cu_mem_free_host)(self.ptr.cast::<c_void>()) };
            PINNED_HOST_LIVE_BYTES.fetch_sub(self.len, Ordering::Relaxed);
            self.ptr = core::ptr::null_mut();
        } else {
            // Fail closed: keep the primary context and driver library alive forever so in-flight
            // DMA targeting `self.ptr` never hits UAF or unmapped pages.
            core::mem::forget(Arc::clone(&self.inner));
        }
    }
}

/// Safe RAII page-locked host buffer (`cuMemAllocHost_v2` / `cuMemFreeHost`).
pub struct PinnedHostBuf {
    pub(crate) inner: Arc<PinnedHostBufInner>,
}

impl core::fmt::Debug for PinnedHostBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PinnedHostBuf").field("len", &self.inner.len).finish()
    }
}

// SAFETY: `Arc<PinnedHostBufInner>` is `Send + Sync`.
unsafe impl Send for PinnedHostBuf {}
// SAFETY: Same as `Send`.
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub(crate) fn from_raw(ptr: *mut u8, len: usize, device: Arc<DeviceInner>) -> Self {
        if !ptr.is_null() {
            PINNED_HOST_LIVE_BYTES.fetch_add(len, Ordering::Relaxed);
        }
        Self {
            inner: Arc::new(PinnedHostBufInner {
                ptr,
                len,
                dma_in_flight: AtomicBool::new(false),
                inner: device,
            }),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn inner_arc(&self) -> Arc<PinnedHostBufInner> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn ptr(&self) -> *mut u8 {
        self.inner.ptr
    }

    pub(crate) fn device_arc(&self) -> Arc<DeviceInner> {
        Arc::clone(&self.inner.inner)
    }

    pub(crate) fn mark_dma_in_flight(&self) {
        self.inner.mark_dma_in_flight();
    }

    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub fn read<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.inner.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` permits any bit pattern; raw-pointer copy avoids
        // creating Rust slice references over DMA-accessible memory.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.inner.ptr.add(byte_off),
                dst.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }

    pub fn write<T: Pod>(&mut self, elem_offset: usize, src: &[T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, src.len(), self.inner.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` has no padding; `&mut self` prevents Rust races.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                self.inner.ptr.add(byte_off),
                bytes,
            );
        }
        Ok(())
    }
}

/// Exclusively-owned `4 KiB`-aligned [`PinnedHostBuf`] wrapper implementing
/// [`crate::host_scatter::RegisteredSlab`] with zero side-channel pointer aliases.
pub struct PinnedHostSlab {
    buf: PinnedHostBuf,
}

impl PinnedHostSlab {
    /// Wrap a uniquely-owned `PinnedHostBuf` after verifying `4 KiB` pointer and length alignment
    /// and ensuring no duplicate `Arc` aliases exist.
    pub fn new(buf: PinnedHostBuf) -> Result<Self> {
        let ptr = buf.ptr();
        let len = buf.len();
        if Arc::strong_count(&buf.inner) != 1 {
            return Err(Error::InvalidArgument(
                "PinnedHostSlab requires exclusive ownership of PinnedHostBuf".into(),
            ));
        }
        if ptr.is_null()
            || len == 0
            || len > isize::MAX as usize
            || !(ptr as usize).is_multiple_of(DIRECT_ALIGN)
            || !len.is_multiple_of(DIRECT_ALIGN)
        {
            return Err(Error::InvalidArgument(format!(
                "PinnedHostSlab requires non-empty {DIRECT_ALIGN}-byte aligned pinned buffer (ptr={ptr:p}, len={len})"
            )));
        }
        Ok(Self { buf })
    }
}

// SAFETY: `PinnedHostSlab::new` enforces exclusive ownership (`strong_count == 1`), stability of
// the `cuMemAllocHost_v2` pointer, `>= DIRECT_ALIGN` alignment, non-zero multiple-of-4096 length
// `<= isize::MAX`, and `Device::alloc_pinned` zero-initializes the entire allocation.
unsafe impl RegisteredSlab for PinnedHostSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.buf.ptr()
    }

    fn byte_len(&self) -> usize {
        self.buf.len()
    }
}

// ---------------------------------------------------------------------------------------
// RegisteredHostMem (Arc-backed with drain-or-leak + unregister-or-leak safety)

pub(crate) struct RegisteredHostMemInner {
    pub(crate) mem: Option<HostMem>,
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    pub(crate) read_only: bool,
    pub(crate) device_ptr: Option<CUdeviceptr>,
    pub(crate) dma_in_flight: AtomicBool,
    pub(crate) inner: Arc<DeviceInner>,
}

// SAFETY: `HostMem`, `AtomicBool`, and `Arc<DeviceInner>` are `Send + Sync`, and `Drop` drains
// DMA and unregisters strictly before `HostMem` unmaps (leaking `HostMem` on failure).
unsafe impl Send for RegisteredHostMemInner {}
// SAFETY: Same as `Send`.
unsafe impl Sync for RegisteredHostMemInner {}

impl RegisteredHostMemInner {
    pub(crate) fn mark_dma_in_flight(&self) {
        self.dma_in_flight.store(true, Ordering::Release);
    }
}

impl Drop for RegisteredHostMemInner {
    fn drop(&mut self) {
        let Some(mem) = self.mem.take() else { return };
        let needs_drain = self.dma_in_flight.load(Ordering::Acquire);
        let drained = if needs_drain {
            self.inner.try_drop_ctx_synchronize()
        } else {
            self.inner.make_current().is_ok()
        };
        if !drained {
            // Leak both `HostMem` and `DeviceInner` so live DMA never hits unmapped pages.
            core::mem::forget(mem);
            core::mem::forget(Arc::clone(&self.inner));
            return;
        }
        // SAFETY: `self.ptr` was registered with `cuMemHostRegister_v2` and all DMA has drained.
        let unreg_rc = unsafe { (self.inner.api.cu_mem_host_unregister)(self.ptr.cast::<c_void>()) };
        if unreg_rc != crate::cuda::ffi::CUDA_SUCCESS {
            // Failed unregister must also preserve the mapping (and context).
            core::mem::forget(mem);
            core::mem::forget(Arc::clone(&self.inner));
        } else {
            drop(mem);
        }
    }
}

/// Safe RAII wrapper around a [`HostMem`] region pinned with `cuMemHostRegister_v2`.
pub struct RegisteredHostMem {
    pub(crate) inner: Arc<RegisteredHostMemInner>,
}

impl core::fmt::Debug for RegisteredHostMem {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RegisteredHostMem")
            .field("len", &self.inner.len)
            .field("read_only", &self.inner.read_only)
            .field("device_ptr", &self.inner.device_ptr)
            .finish()
    }
}

// SAFETY: `Arc<RegisteredHostMemInner>` is `Send + Sync`.
unsafe impl Send for RegisteredHostMem {}
// SAFETY: Same as `Send`.
unsafe impl Sync for RegisteredHostMem {}

impl RegisteredHostMem {
    pub(crate) fn from_parts(
        mem: HostMem,
        device_ptr: Option<CUdeviceptr>,
        device: Arc<DeviceInner>,
    ) -> Self {
        let ptr = mem.ptr;
        let len = mem.len();
        let read_only = mem.is_read_only();
        Self {
            inner: Arc::new(RegisteredHostMemInner {
                mem: Some(mem),
                ptr,
                len,
                read_only,
                device_ptr,
                dma_in_flight: AtomicBool::new(false),
                inner: device,
            }),
        }
    }

    pub(crate) fn inner_arc(&self) -> Arc<RegisteredHostMemInner> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn device_inner(&self) -> &DeviceInner {
        &self.inner.inner
    }

    pub(crate) fn ptr(&self) -> *mut u8 {
        self.inner.ptr
    }

    pub(crate) fn mark_dma_in_flight(&self) {
        self.inner.mark_dma_in_flight();
    }

    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub fn is_read_only(&self) -> bool {
        self.inner.read_only
    }

    pub fn device_ptr(&self) -> Option<CUdeviceptr> {
        self.inner.device_ptr
    }

    pub(crate) fn as_bytes_slice(&self) -> Option<&[u8]> {
        self.inner.mem.as_ref().map(HostMem::as_slice::<u8>)
    }

    /// Copy `dst.len()` `Pod` elements out of registered host memory via raw pointers.
    pub fn read<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.inner.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` permits any bit pattern; raw-pointer copy avoids
        // vending Rust slices over DMA-registered memory.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.inner.ptr.add(byte_off),
                dst.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Verified-drain async H2D transfer from a `SlabDmaLease`

/// Pending async H2D transfer owning a [`SlabDmaLease`] + completion [`CudaEvent`] + destination
/// [`Arc<BufferBacking>`].
///
/// Only confirmed event/stream/ctx completion inside `crates/metal` calls
/// `SlabDmaLease::finish_drained()`; any sync failure quarantines the slab AND poisons + leaks
/// the destination backing so neither can be reused or freed while GPU DMA is uncertain.
pub struct RegisteredSlabTransfer {
    slab: Option<SlabDmaLease>,
    dst_backing: Option<Arc<BufferBacking>>,
    dst_flags: Arc<BufferFlags>,
    event: CudaEvent,
    queue: CommandQueue,
    device: Arc<DeviceInner>,
}

impl RegisteredSlabTransfer {
    pub(crate) fn new(
        slab: SlabDmaLease,
        dst_backing: Arc<BufferBacking>,
        dst_flags: Arc<BufferFlags>,
        event: CudaEvent,
        queue: CommandQueue,
        device: Arc<DeviceInner>,
    ) -> Self {
        Self { slab: Some(slab), dst_backing: Some(dst_backing), dst_flags, event, queue, device }
    }

    fn drain_impl(&mut self) -> Result<()> {
        let Some(slab) = self.slab.take() else {
            return Ok(());
        };
        let dst_backing = self.dst_backing.take();
        let synced = self.event.synchronize().is_ok()
            || self.queue.synchronize().is_ok()
            || self.device.try_drop_ctx_synchronize();
        if synced {
            slab.finish_drained();
            drop(dst_backing);
            Ok(())
        } else {
            slab.quarantine();
            self.dst_flags.mark_poisoned();
            core::mem::forget(dst_backing);
            Err(Error::Internal(
                "weight_transport: CUDA DMA drain failed; source slab and destination quarantined".into(),
            ))
        }
    }

    /// Block until GPU H2D DMA completes, releasing `SlabDmaLease` only on confirmed completion.
    pub fn wait(mut self) -> Result<()> {
        self.drain_impl()
    }
}

impl Drop for RegisteredSlabTransfer {
    fn drop(&mut self) {
        if self.slab.is_some() {
            let _ = self.drain_impl();
        }
    }
}

/// Enqueue an async H2D copy from a slice-free [`SlabDmaLease`] into `dst` and pair it with a
/// precreated completion [`CudaEvent`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_registered_slab_h2d(
    dst_backing: Arc<BufferBacking>,
    dst_flags: Arc<BufferFlags>,
    dst_addr: CUdeviceptr,
    dst_len: usize,
    dst_byte_offset: usize,
    slab: SlabDmaLease,
    src_byte_offset: usize,
    bytes: usize,
    queue: &CommandQueue,
    device: Arc<DeviceInner>,
) -> Result<RegisteredSlabTransfer> {
    if let Err(e) = dst_flags
        .check_usable()
        .and_then(|()| check_range(dst_byte_offset, bytes, dst_len))
        .and_then(|()| check_range(src_byte_offset, bytes, slab.byte_len()))
    {
        slab.finish_drained();
        return Err(e);
    }
    let event = match queue.create_event_for_transfer() {
        Ok(ev) => ev,
        Err(e) => {
            slab.finish_drained();
            return Err(e);
        }
    };
    if bytes == 0 {
        slab.finish_drained();
        return Ok(RegisteredSlabTransfer {
            slab: None,
            dst_backing: None,
            dst_flags,
            event,
            queue: queue.clone_handle(),
            device,
        });
    }
    let write_guard = match dst_backing.claimed_ranges().begin_ordinary_write(
        dst_byte_offset,
        bytes,
        dst_len,
        true,
    ) {
        Ok(g) => g,
        Err(e) => {
            slab.finish_drained();
            return Err(e);
        }
    };
    let permit = match queue.acquire_ordinary_permit() {
        Ok(p) => p,
        Err(e) => {
            drop(write_guard);
            slab.finish_drained();
            return Err(e);
        }
    };
    if let Err(e) = device.make_current() {
        drop(permit);
        drop(write_guard);
        slab.finish_drained();
        return Err(e);
    }
    dst_backing.mark_dma_in_flight();
    // SAFETY: Ranges validated above; `slab` is in `ConsumerActive` with zero live slices;
    // `permit` holds the stream gate across submission.
    let rc = unsafe {
        (device.api.cu_memcpy_htod_async)(
            dst_addr + dst_byte_offset as u64,
            slab.as_ptr().add(src_byte_offset).cast::<c_void>(),
            bytes,
            queue.raw_stream_with_permit(&permit),
        )
    };
    if let Err(e) = check_cuda(rc, "cuMemcpyHtoDAsync_v2") {
        drop(permit);
        drop(write_guard);
        // Uncertain driver state: quarantine slab and poison destination unless context sync succeeds.
        let drained = device.try_drop_ctx_synchronize();
        if drained {
            slab.finish_drained();
        } else {
            slab.quarantine();
            dst_flags.mark_poisoned();
            core::mem::forget(dst_backing);
        }
        return Err(e);
    }
    // SAFETY: `event.event` and stream are live under `permit`.
    let ev_rc = unsafe {
        (device.api.cu_event_record)(event.event, queue.raw_stream_with_permit(&permit))
    };
    drop(permit);
    drop(write_guard);
    if let Err(e) = check_cuda(ev_rc, "cuEventRecord") {
        let drained = queue.synchronize().is_ok() || device.try_drop_ctx_synchronize();
        if drained {
            slab.finish_drained();
        } else {
            slab.quarantine();
            dst_flags.mark_poisoned();
            core::mem::forget(dst_backing);
        }
        return Err(e);
    }
    Ok(RegisteredSlabTransfer::new(
        slab,
        dst_backing,
        dst_flags,
        event,
        queue.clone_handle(),
        device,
    ))
}
