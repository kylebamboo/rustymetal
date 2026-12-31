//! CUDA `Buffer` matching the `metal::Buffer` surface, with `BufferFlags` non-recyclable /
//! poisoned latches, `CAPTURE_NO_ALLOC` sync/alloc guards, and `drain_or_leak` cleanup.

mod range_table;
pub mod slot_cap;
pub use slot_cap::{
    ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH, ERR_SLOT_UNFENCED_WRITE,
    EventDrainProof, OrdinaryWriteGuard, PendingH2dWrite, SlotCapCore, SlotDropDisposition,
    SlotFenceState, SlotRangeClaim, SlotRangeTable, StreamDrainProof,
};

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub mod host;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod slot_cap_live;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use host::{
    PinnedHostBuf, PinnedHostSlab, RegisteredHostMem, RegisteredSlabTransfer,
    pinned_host_live_bytes,
};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use host::{PinnedHostBufInner, RegisteredHostMemInner};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use slot_cap_live::CudaDeviceSlotCap;

#[cfg(test)]
mod tests;

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod runtime {
use super::host;
use super::slot_cap::SlotRangeTable;
use super::slot_cap_live::CudaDeviceSlotCap;
use super::{PinnedHostBuf, RegisteredHostMem, RegisteredHostMemInner, RegisteredSlabTransfer};
use crate::cuda::capture_state::{BufferFlags, check_capture_no_alloc};
use crate::cuda::command::CommandQueue;
use crate::cuda::device::{Device, DeviceInner};
use crate::cuda::ffi::{CUdeviceptr, check_cuda};
use crate::cuda::{check_range, checked_elem_range};
use crate::host_scatter::SlabDmaLease;
use crate::{Error, Pod, Result};
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

// ---------------------------------------------------------------------------------------
// Buffer (Option C `metal::Buffer` backed by CUdeviceptr)

pub(crate) enum BufferBacking {
    Device {
        ptr: CUdeviceptr,
        alloc_len: usize,
        dma_in_flight: AtomicBool,
        flags: Arc<BufferFlags>,
        claimed_ranges: SlotRangeTable,
        inner: Arc<DeviceInner>,
    },
    Registered {
        reg: RegisteredHostMem,
        dev_ptr: CUdeviceptr,
        flags: Arc<BufferFlags>,
        claimed_ranges: SlotRangeTable,
    },
}

impl Drop for BufferBacking {
    fn drop(&mut self) {
        if let Self::Device { ptr, alloc_len, dma_in_flight, inner, .. } = self
            && *ptr != 0
        {
            let needs_drain = dma_in_flight.load(Ordering::Acquire);
            let can_free = if needs_drain {
                inner.try_drop_ctx_synchronize()
            } else {
                inner.make_current().is_ok()
            };
            if can_free {
                // SAFETY: `*ptr` was allocated by `cuMemAlloc_v2` in `inner.ctx` and DMA drained.
                let _ = unsafe { (inner.api.cu_mem_free)(*ptr) };
                inner.allocated_bytes.fetch_sub(*alloc_len as u64, Ordering::Relaxed);
                *ptr = 0;
            } else {
                // Fail closed: keep `allocated_bytes` honest and retain primary context so live
                // DMA never frees or corrupts in-use device memory.
                core::mem::forget(Arc::clone(inner));
            }
        }
    }
}

// SAFETY: `BufferBacking` holds a `CUdeviceptr` or `RegisteredHostMem` plus `Arc<DeviceInner>`,
// and any interior mutation is restricted to atomic DMA / non-recyclable / poison flags.
unsafe impl Send for BufferBacking {}
// SAFETY: Same as `Send`.
unsafe impl Sync for BufferBacking {}

impl BufferBacking {
    pub(crate) fn mark_dma_in_flight(&self) {
        match self {
            Self::Device { dma_in_flight, .. } => dma_in_flight.store(true, Ordering::Release),
            Self::Registered { reg, .. } => reg.mark_dma_in_flight(),
        }
    }

    pub(crate) fn flags(&self) -> &Arc<BufferFlags> {
        match self {
            Self::Device { flags, .. } | Self::Registered { flags, .. } => flags,
        }
    }

    pub(crate) fn claimed_ranges(&self) -> &SlotRangeTable {
        match self {
            Self::Device { claimed_ranges, .. } | Self::Registered { claimed_ranges, .. } => {
                claimed_ranges
            }
        }
    }

    pub(crate) fn device_inner(&self) -> &DeviceInner {
        match self {
            Self::Device { inner, .. } => inner,
            Self::Registered { reg, .. } => reg.device_inner(),
        }
    }

    pub(crate) fn device_inner_arc(&self) -> Arc<DeviceInner> {
        match self {
            Self::Device { inner, .. } => Arc::clone(inner),
            Self::Registered { reg, .. } => Arc::clone(&reg.inner.inner),
        }
    }

    pub(crate) fn registered_inner(&self) -> Option<Arc<RegisteredHostMemInner>> {
        match self {
            Self::Device { .. } => None,
            Self::Registered { reg, .. } => Some(reg.inner_arc()),
        }
    }
}

/// Safe RAII GPU buffer (`CUdeviceptr`), matching `metal::Buffer`'s bounds-checked API.
pub struct Buffer {
    backing: Arc<BufferBacking>,
    len: usize,
    read_only: bool,
}

impl core::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Buffer")
            .field("gpu_address", &self.gpu_address())
            .field("len", &self.len)
            .field("read_only", &self.read_only)
            .finish()
    }
}

// SAFETY: Mirrors `metal::Buffer`: immutable device address; CPU writes take `&mut self`, and
// interior `copy_from_pinned_async_shared(&self)` is restricted to `BufferBacking::Device`
// (device-only `CUdeviceptr`, never exposed as a Rust slice) serialized on `CommandQueue`.
unsafe impl Send for Buffer {}
// SAFETY: Same as `Send`; `&Buffer` never exposes a Rust slice over device memory and only permits
// bounds-checked reads or `BufferBacking::Device`-only queued async H2D staging.
unsafe impl Sync for Buffer {}

impl Buffer {
    pub(crate) fn from_device_alloc(
        ptr: CUdeviceptr,
        len: usize,
        alloc_len: usize,
        read_only: bool,
        inner: Arc<DeviceInner>,
    ) -> Self {
        Self {
            backing: Arc::new(BufferBacking::Device {
                ptr,
                alloc_len,
                dma_in_flight: AtomicBool::new(false),
                flags: Arc::new(BufferFlags::new()),
                claimed_ranges: SlotRangeTable::new(),
                inner,
            }),
            len,
            read_only,
        }
    }

    pub(crate) fn from_registered(
        reg: RegisteredHostMem,
        dev_ptr: CUdeviceptr,
        read_only: bool,
    ) -> Self {
        let len = reg.len();
        Self {
            backing: Arc::new(BufferBacking::Registered {
                reg,
                dev_ptr,
                flags: Arc::new(BufferFlags::new()),
                claimed_ranges: SlotRangeTable::new(),
            }),
            len,
            read_only,
        }
    }

    pub(crate) fn backing_arc(&self) -> Arc<BufferBacking> {
        Arc::clone(&self.backing)
    }

    pub(crate) fn mark_read_only(&mut self) {
        self.read_only = true;
    }

    #[inline]
    pub fn is_non_recyclable(&self) -> bool {
        self.backing.flags().is_non_recyclable()
    }

    pub fn mark_non_recyclable(&self) {
        self.backing.flags().mark_non_recyclable();
    }

    pub fn is_poisoned(&self) -> bool {
        self.backing.flags().is_poisoned()
    }

    pub fn mark_poisoned(&self) {
        self.backing.flags().mark_poisoned();
    }

    fn device_inner(&self) -> &DeviceInner {
        match self.backing.as_ref() {
            BufferBacking::Device { inner, .. } => inner,
            BufferBacking::Registered { reg, .. } => reg.device_inner(),
        }
    }

    fn device_inner_arc(&self) -> Arc<DeviceInner> {
        match self.backing.as_ref() {
            BufferBacking::Device { inner, .. } => Arc::clone(inner),
            BufferBacking::Registered { reg, .. } => Arc::clone(&reg.inner.inner),
        }
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn belongs_to_device(&self, device: &Device) -> bool {
        Arc::ptr_eq(&self.device_inner_arc(), &device.inner)
    }

    fn drain_prior_async_writes(&self) -> Result<()> {
        let inner = self.device_inner();
        let _permit = inner.admission.try_acquire_sync()?;
        inner.make_current()?;
        // SAFETY: Context is current and `_permit` excludes active stream captures on this context.
        let rc = unsafe { (inner.api.cu_ctx_synchronize)() };
        check_cuda(rc, "cuCtxSynchronize")
    }

    /// Claim an exclusive writable device slot `[dst_base, dst_base + slot_len)` guarded by
    /// C0 range exclusivity and compute-fence state.
    pub fn claim_exclusive_slot(
        &self,
        dst_base: usize,
        slot_len: usize,
    ) -> Result<CudaDeviceSlotCap> {
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        if !matches!(self.backing.as_ref(), BufferBacking::Device { .. }) {
            return Err(Error::Unsupported(
                "cuda_slot: exclusive device slot requires a device-backed buffer".into(),
            ));
        }
        let claim = self.backing.claimed_ranges().try_claim_with_drain(
            dst_base,
            slot_len,
            self.len,
            self.backing.flags(),
            || self.drain_prior_async_writes(),
        )?;
        Ok(CudaDeviceSlotCap::new(Arc::clone(&self.backing), self.gpu_address(), claim))
    }

    /// Atomically claim two disjoint ping-pong device slots at `base_offset` and
    /// `base_offset + slot_stride`, each of length `slot_len`.
    pub fn claim_two_ring_slots(
        &self,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
    ) -> Result<[CudaDeviceSlotCap; 2]> {
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        if !matches!(self.backing.as_ref(), BufferBacking::Device { .. }) {
            return Err(Error::Unsupported(
                "cuda_slot: exclusive device slot requires a device-backed buffer".into(),
            ));
        }
        let [c0, c1] = self.backing.claimed_ranges().try_claim_two_with_drain(
            base_offset,
            slot_stride,
            slot_len,
            self.len,
            self.backing.flags(),
            || self.drain_prior_async_writes(),
        )?;
        let ptr = self.gpu_address();
        Ok([
            CudaDeviceSlotCap::new(Arc::clone(&self.backing), ptr, c0),
            CudaDeviceSlotCap::new(Arc::clone(&self.backing), ptr, c1),
        ])
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw 64-bit CUDA device virtual address (`CUdeviceptr`).
    pub fn gpu_address(&self) -> u64 {
        match self.backing.as_ref() {
            BufferBacking::Device { ptr, .. } => *ptr,
            BufferBacking::Registered { dev_ptr, .. } => *dev_ptr,
        }
    }

    /// Checked 64-bit device address extraction refusing poisoned backings.
    pub fn checked_gpu_address(&self) -> Result<u64> {
        self.backing.flags().check_usable()?;
        Ok(self.gpu_address())
    }

    /// Copy `dst.len()` elements from device memory starting at element `offset` (`cuMemcpyDtoH_v2`).
    pub fn read<T: Pod>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        check_capture_no_alloc()?;
        self.backing.flags().check_usable()?;
        let (byte_off, bytes) = checked_elem_range::<T>(offset, dst.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        // SAFETY: `[byte_off, byte_off + bytes)` is within `self.len`; `dst` is uniquely borrowed
        // and `T: Pod` permits any bit pattern.
        let rc = unsafe {
            (inner.api.cu_memcpy_dtoh)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.gpu_address() + byte_off as u64,
                bytes,
            )
        };
        check_cuda(rc, "cuMemcpyDtoH_v2")
    }

    /// Read `len` elements starting at element `offset` into a new `Vec<T>`.
    pub fn to_vec<T: Pod + Default>(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        check_capture_no_alloc()?;
        let mut v = vec![T::default(); len];
        self.read(offset, &mut v)?;
        Ok(v)
    }

    /// Copy `src` into device memory starting at element `offset` (`cuMemcpyHtoD_v2`).
    pub fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        check_capture_no_alloc()?;
        self.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        let (byte_off, bytes) = checked_elem_range::<T>(offset, src.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let _write_guard =
            self.backing.claimed_ranges().begin_ordinary_write(byte_off, bytes, self.len, false)?;
        let inner = self.device_inner();
        inner.make_current()?;
        // SAFETY: `[byte_off, byte_off + bytes)` is within `self.len`; `src` is valid for
        // `bytes` initialized bytes (`T: Pod`).
        let rc = unsafe {
            (inner.api.cu_memcpy_htod)(
                self.gpu_address() + byte_off as u64,
                src.as_ptr().cast::<c_void>(),
                bytes,
            )
        };
        check_cuda(rc, "cuMemcpyHtoD_v2")
    }

    /// Read `len` bytes from `file` at `file_off` into device memory at `dst_off` via bounded
    /// chunked `sys::fs::read_exact_at` + `cuMemcpyHtoD_v2`.
    pub fn read_exact_from_file_at(
        &mut self,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
    ) -> Result<()> {
        check_capture_no_alloc()?;
        self.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_off, len, self.len)?;
        if len == 0 {
            return Ok(());
        }
        self.backing.claimed_ranges().check_unclaimed(dst_off, len)?;
        let chunk_cap = len.min(4 << 20);
        let mut stage = vec![0u8; chunk_cap];
        let mut done = 0usize;
        while done < len {
            let want = (len - done).min(chunk_cap);
            let off = file_off
                .checked_add(done as u64)
                .ok_or_else(|| Error::Io(format!("read offset overflow at {file_off} + {done}")))?;
            crate::sys::fs::read_exact_at(file, &mut stage[..want], off)
                .map_err(|e| Error::Io(e.to_string()))?;
            self.write(dst_off + done, &stage[..want])?;
            done += want;
        }
        Ok(())
    }

    /// Enqueue an asynchronous H2D DMA copy from `src` (`PinnedHostBuf`) on `queue`.
    pub fn copy_from_pinned_async(
        &mut self,
        dst_byte_offset: usize,
        src: &PinnedHostBuf,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        self.copy_from_pinned_async_inner(dst_byte_offset, src, src_byte_offset, bytes, queue)
    }

    /// Interior-safe asynchronous H2D DMA copy from `src` (`PinnedHostBuf`) into a persistent
    /// fixed-address device buffer (such as `DecodeArena::d_scb`) serialized on `queue`.
    ///
    /// Strictly restricted to `BufferBacking::Device` (`CUdeviceptr` never exposed as a Rust
    /// slice); registered host-backed buffers require `&mut self` via [`Self::copy_from_pinned_async`].
    pub fn copy_from_pinned_async_shared(
        &self,
        dst_byte_offset: usize,
        src: &PinnedHostBuf,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        if !matches!(self.backing.as_ref(), BufferBacking::Device { .. }) {
            return Err(Error::Unsupported(
                "cuda_graph: shared async H2D staging requires a device-backed buffer".into(),
            ));
        }
        self.copy_from_pinned_async_inner(dst_byte_offset, src, src_byte_offset, bytes, queue)
    }

    fn copy_from_pinned_async_inner(
        &self,
        dst_byte_offset: usize,
        src: &PinnedHostBuf,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len())?;
        if bytes == 0 {
            return Ok(());
        }
        let _write_guard = self.backing.claimed_ranges().begin_ordinary_write(
            dst_byte_offset,
            bytes,
            self.len,
            true,
        )?;
        let permit = queue.acquire_ordinary_permit()?;
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        src.mark_dma_in_flight();
        // SAFETY: Ranges validated above; `permit` excludes stream capture; `src` drains DMA in `Drop`.
        let rc = unsafe {
            (inner.api.cu_memcpy_htod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.ptr().add(src_byte_offset).cast::<c_void>(),
                bytes,
                queue.raw_stream_with_permit(&permit),
            )
        };
        check_cuda(rc, "cuMemcpyHtoDAsync_v2")
    }

    /// Enqueue an asynchronous H2D copy from an exclusively-leased `SlabDmaLease` into `self`
    /// and return a verified-drain [`RegisteredSlabTransfer`].
    pub fn copy_from_registered_slab_async(
        &mut self,
        dst_byte_offset: usize,
        slab: SlabDmaLease,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<RegisteredSlabTransfer> {
        if self.read_only {
            slab.finish_drained();
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        host::enqueue_registered_slab_h2d(
            Arc::clone(&self.backing),
            Arc::clone(self.backing.flags()),
            self.gpu_address(),
            self.len,
            dst_byte_offset,
            slab,
            src_byte_offset,
            bytes,
            queue,
            self.device_inner_arc(),
        )
    }

    /// Enqueue an asynchronous D2H DMA copy into `dst` (`PinnedHostBuf`) on `queue`.
    pub fn copy_to_pinned_async(
        &self,
        src_byte_offset: usize,
        dst: &mut PinnedHostBuf,
        dst_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        check_range(src_byte_offset, bytes, self.len)?;
        check_range(dst_byte_offset, bytes, dst.len())?;
        if bytes == 0 {
            return Ok(());
        }
        let permit = queue.acquire_ordinary_permit()?;
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        dst.mark_dma_in_flight();
        // SAFETY: Ranges validated above; `permit` excludes stream capture.
        let rc = unsafe {
            (inner.api.cu_memcpy_dtoh_async)(
                dst.ptr().add(dst_byte_offset).cast::<c_void>(),
                self.gpu_address() + src_byte_offset as u64,
                bytes,
                queue.raw_stream_with_permit(&permit),
            )
        };
        check_cuda(rc, "cuMemcpyDtoHAsync_v2")
    }

    /// Enqueue an asynchronous H2D DMA copy from `src` (`RegisteredHostMem`) on `queue`.
    pub fn copy_from_registered_async(
        &mut self,
        dst_byte_offset: usize,
        src: &RegisteredHostMem,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len())?;
        if bytes == 0 {
            return Ok(());
        }
        let _write_guard = self.backing.claimed_ranges().begin_ordinary_write(
            dst_byte_offset,
            bytes,
            self.len,
            true,
        )?;
        let permit = queue.acquire_ordinary_permit()?;
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        src.mark_dma_in_flight();
        // SAFETY: Ranges validated above; `permit` excludes stream capture.
        let rc = unsafe {
            (inner.api.cu_memcpy_htod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.ptr().add(src_byte_offset).cast::<c_void>(),
                bytes,
                queue.raw_stream_with_permit(&permit),
            )
        };
        check_cuda(rc, "cuMemcpyHtoDAsync_v2")
    }

    /// Enqueue an asynchronous D2D copy from `src` on `queue` (`cuMemcpyDtoDAsync_v2`).
    pub fn copy_from_device_async(
        &mut self,
        dst_byte_offset: usize,
        src: &Buffer,
        src_byte_offset: usize,
        bytes: usize,
        queue: &CommandQueue,
    ) -> Result<()> {
        self.backing.flags().check_usable()?;
        src.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let _write_guard = self.backing.claimed_ranges().begin_ordinary_write(
            dst_byte_offset,
            bytes,
            self.len,
            true,
        )?;
        let permit = queue.acquire_ordinary_permit()?;
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        src.backing.mark_dma_in_flight();
        // SAFETY: Both device byte ranges are bounds-checked above; `permit` excludes capture.
        let rc = unsafe {
            (inner.api.cu_memcpy_dtod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.gpu_address() + src_byte_offset as u64,
                bytes,
                queue.raw_stream_with_permit(&permit),
            )
        };
        check_cuda(rc, "cuMemcpyDtoDAsync_v2")
    }

    /// Asynchronously zero-fill this device buffer on `queue` (`cuMemsetD8Async`).
    pub fn memset_zero_async(&mut self, queue: &CommandQueue) -> Result<()> {
        self.backing.flags().check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        if self.len == 0 {
            return Ok(());
        }
        let _write_guard =
            self.backing.claimed_ranges().begin_ordinary_write(0, self.len, self.len, true)?;
        let permit = queue.acquire_ordinary_permit()?;
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        // SAFETY: `self.gpu_address()` is valid for `self.len` device bytes; `permit` excludes capture.
        let rc = unsafe {
            (inner.api.cu_memset_d8_async)(
                self.gpu_address(),
                0,
                self.len,
                queue.raw_stream_with_permit(&permit),
            )
        };
        check_cuda(rc, "cuMemsetD8Async")
    }

    /// Attempt a verbatim single-plane GPUDirect Storage (`cuFileRead`) directly into `self`
    /// starting at `dst_off` using `gds`. Returns `Completed` only when the full byte count was
    /// transferred; on error or short read, `gds` permanently disables GDS (warning once) and
    /// deregisters/quarantines handles so the caller can replay through `StagedPinnedRing`.
    #[cfg(target_os = "linux")]
    pub fn try_gds_read_verbatim(
        &mut self,
        dst_off: usize,
        file: Arc<std::fs::File>,
        file_off: u64,
        byte_len: usize,
        gds: &crate::cuda::gds::GdsController,
        allow_gds: bool,
    ) -> Result<crate::cuda::gds::GdsAttemptOutcome> {
        check_capture_no_alloc()?;
        if self.read_only
            || self.backing.flags().check_usable().is_err()
            || !matches!(self.backing.as_ref(), BufferBacking::Device { .. })
        {
            return Ok(crate::cuda::gds::GdsAttemptOutcome::IneligibleOrDisabled);
        }
        if gds.is_disabled()
            || !crate::cuda::gds::is_gds_request_eligible(
                allow_gds,
                true,
                true,
                file_off,
                byte_len,
                self.gpu_address(),
                dst_off,
                self.len,
            )
        {
            return Ok(crate::cuda::gds::GdsAttemptOutcome::IneligibleOrDisabled);
        }
        let _write_guard = self.backing.claimed_ranges().begin_ordinary_write(
            dst_off,
            byte_len,
            self.len,
            false,
        )?;
        self.device_inner().make_current()?;
        let mut ops = crate::cuda::gds::LinuxCuFileOps::new();
        Ok(gds.try_read_with_ops(
            allow_gds,
            true,
            true,
            file,
            Arc::clone(&self.backing),
            file_off,
            byte_len,
            self.gpu_address(),
            dst_off,
            self.len,
            &mut ops,
        ))
    }
}
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use runtime::BufferBacking;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use runtime::Buffer;
