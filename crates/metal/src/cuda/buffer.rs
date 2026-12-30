//! CUDA `Buffer`, `PinnedHostBuf`, and `RegisteredHostMem` matching the `metal::Buffer` surface.
//!
//! [`Buffer`] wraps its backing allocation in `Arc<BufferBacking>` so [`super::command::CommandBuffer`]
//! can retain bound buffers until GPU completion/drop. [`PinnedHostBuf`] and [`RegisteredHostMem`]
//! expose raw-pointer [`Pod`] read/write access only (never Rust `&[u8]` / `&mut [u8]` slices over
//! DMA-accessible memory, matching `crates/metal/src/lib.rs:23-25`) and synchronize any in-flight
//! async DMA before freeing or unregistering host pages in `Drop`.

use super::command::CommandQueue;
use super::device::DeviceInner;
use super::ffi::{CUdeviceptr, check_cuda};
use super::{check_range, checked_elem_range};
use crate::{Error, HostMem, Pod, Result};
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
        inner: Arc<DeviceInner>,
    },
    Registered {
        reg: RegisteredHostMem,
        dev_ptr: CUdeviceptr,
    },
}

impl Drop for BufferBacking {
    fn drop(&mut self) {
        if let Self::Device { ptr, alloc_len, dma_in_flight, inner } = self
            && *ptr != 0
        {
            if inner.make_current().is_ok() {
                if dma_in_flight.load(Ordering::Acquire) {
                    // SAFETY: Context is current; drains any in-flight async DMA referencing
                    // `*ptr` across all streams before freeing device memory.
                    let _ = unsafe { (inner.api.cu_ctx_synchronize)() };
                }
                // SAFETY: `*ptr` was allocated by `cuMemAlloc_v2` in `inner.ctx` and is freed once.
                let _ = unsafe { (inner.api.cu_mem_free)(*ptr) };
            }
            inner.allocated_bytes.fetch_sub(*alloc_len as u64, Ordering::Relaxed);
            *ptr = 0;
        }
    }
}

// SAFETY: `BufferBacking` holds a `CUdeviceptr` or `RegisteredHostMem` plus `Arc<DeviceInner>`,
// and any interior mutation is restricted to `AtomicBool` DMA fencing.
unsafe impl Send for BufferBacking {}
// SAFETY: Same as `Send`.
unsafe impl Sync for BufferBacking {}

impl BufferBacking {
    fn mark_dma_in_flight(&self) {
        match self {
            Self::Device { dma_in_flight, .. } => dma_in_flight.store(true, Ordering::Release),
            Self::Registered { reg, .. } => reg.mark_dma_in_flight(),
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

// SAFETY: Mirrors `metal::Buffer`: immutable device address, mutations take `&mut self`.
unsafe impl Send for Buffer {}
// SAFETY: Same as `Send`; `&Buffer` only reads via bounds-checked copies.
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
        Self { backing: Arc::new(BufferBacking::Registered { reg, dev_ptr }), len, read_only }
    }

    pub(crate) fn backing_arc(&self) -> Arc<BufferBacking> {
        Arc::clone(&self.backing)
    }

    pub(crate) fn mark_read_only(&mut self) {
        self.read_only = true;
    }

    fn device_inner(&self) -> &DeviceInner {
        match self.backing.as_ref() {
            BufferBacking::Device { inner, .. } => inner,
            BufferBacking::Registered { reg, .. } => &reg.inner,
        }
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

    /// Copy `dst.len()` elements from device memory starting at element `offset` (`cuMemcpyDtoH_v2`).
    pub fn read<T: Pod>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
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
        let mut v = vec![T::default(); len];
        self.read(offset, &mut v)?;
        Ok(v)
    }

    /// Copy `src` into device memory starting at element `offset` (`cuMemcpyHtoD_v2`).
    pub fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        let (byte_off, bytes) = checked_elem_range::<T>(offset, src.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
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
    /// chunked `pread` + `cuMemcpyHtoD_v2`.
    pub fn read_exact_from_file_at(
        &mut self,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
    ) -> Result<()> {
        use std::os::unix::fs::FileExt;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_off, len, self.len)?;
        if len == 0 {
            return Ok(());
        }
        let chunk_cap = len.min(4 << 20);
        let mut stage = vec![0u8; chunk_cap];
        let mut done = 0usize;
        while done < len {
            let want = (len - done).min(chunk_cap);
            let mut got = 0usize;
            while got < want {
                let off = file_off
                    .checked_add((done + got) as u64)
                    .ok_or_else(|| Error::Io(format!("read offset overflow at {file_off} + {}", done + got)))?;
                match file.read_at(&mut stage[got..want], off) {
                    Ok(0) => {
                        return Err(Error::Io(format!(
                            "unexpected EOF at offset {off} (read {} of {len} bytes)",
                            done + got
                        )));
                    }
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(Error::Io(e.to_string())),
                }
            }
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
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        // Mark both buffers dirty before enqueueing so any Drop synchronizes before free.
        self.backing.mark_dma_in_flight();
        src.mark_dma_in_flight();
        // SAFETY: Both byte ranges are bounds-checked; `src` is page-locked host memory whose
        // `Drop` drains all context DMA before freeing host pages.
        let rc = unsafe {
            (inner.api.cu_memcpy_htod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.ptr.add(src_byte_offset).cast::<c_void>(),
                bytes,
                queue.raw_stream(),
            )
        };
        check_cuda(rc, "cuMemcpyHtoDAsync_v2")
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
        check_range(src_byte_offset, bytes, self.len)?;
        check_range(dst_byte_offset, bytes, dst.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        dst.mark_dma_in_flight();
        // SAFETY: Both byte ranges are bounds-checked; `dst` is uniquely borrowed pinned host
        // memory that never hands out Rust slices and drains DMA before freeing in `Drop`.
        let rc = unsafe {
            (inner.api.cu_memcpy_dtoh_async)(
                dst.ptr.add(dst_byte_offset).cast::<c_void>(),
                self.gpu_address() + src_byte_offset as u64,
                bytes,
                queue.raw_stream(),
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
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len())?;
        if bytes == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        src.mark_dma_in_flight();
        // SAFETY: Both byte ranges are bounds-checked; `src.mem` is registered pinned memory whose
        // `Drop` drains all context DMA before unregistering and unmapping.
        let rc = unsafe {
            (inner.api.cu_memcpy_htod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.mem.ptr.add(src_byte_offset).cast::<c_void>(),
                bytes,
                queue.raw_stream(),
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
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        src.backing.mark_dma_in_flight();
        // SAFETY: Both device byte ranges are bounds-checked above.
        let rc = unsafe {
            (inner.api.cu_memcpy_dtod_async)(
                self.gpu_address() + dst_byte_offset as u64,
                src.gpu_address() + src_byte_offset as u64,
                bytes,
                queue.raw_stream(),
            )
        };
        check_cuda(rc, "cuMemcpyDtoDAsync_v2")
    }

    /// Asynchronously zero-fill this device buffer on `queue` (`cuMemsetD8Async`).
    pub fn memset_zero_async(&mut self, queue: &CommandQueue) -> Result<()> {
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        if self.len == 0 {
            return Ok(());
        }
        let inner = self.device_inner();
        inner.make_current()?;
        self.backing.mark_dma_in_flight();
        // SAFETY: `self.gpu_address()` is valid for `self.len` device bytes on `inner.ctx`.
        let rc = unsafe {
            (inner.api.cu_memset_d8_async)(self.gpu_address(), 0, self.len, queue.raw_stream())
        };
        check_cuda(rc, "cuMemsetD8Async")
    }
}

// ---------------------------------------------------------------------------------------
// PinnedHostBuf & RegisteredHostMem

/// Safe RAII page-locked host buffer (`cuMemAllocHost_v2` / `cuMemFreeHost`).
///
/// Matches `crates/metal/src/lib.rs:23-25`: accesses copy [`Pod`] bytes through raw pointers
/// without ever vending Rust `&[u8]` / `&mut [u8]` slices over DMA-mutable memory, and `Drop`
/// drains any in-flight async DMA via `cuCtxSynchronize` before freeing host pages.
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
    dma_in_flight: AtomicBool,
    inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for PinnedHostBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PinnedHostBuf").field("len", &self.len).finish()
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.inner.make_current().is_ok() {
            if self.dma_in_flight.load(Ordering::Acquire) {
                // SAFETY: Context is current; drains any in-flight async DMA targeting `self.ptr`
                // across all streams before freeing the pinned host allocation.
                let _ = unsafe { (self.inner.api.cu_ctx_synchronize)() };
            }
            // SAFETY: `self.ptr` was allocated by `cuMemAllocHost_v2`, all DMA has drained, and
            // `self.ptr` is freed once.
            let _ = unsafe { (self.inner.api.cu_mem_free_host)(self.ptr.cast::<c_void>()) };
        }
    }
}

// SAFETY: `PinnedHostBuf` uniquely owns its allocation; `&self` only reads raw `Pod` bytes and
// sets the atomic DMA fence, while host writes require `&mut self`.
unsafe impl Send for PinnedHostBuf {}
// SAFETY: Same as `Send`; interior mutability is limited to `AtomicBool`.
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub(crate) fn from_raw(ptr: *mut u8, len: usize, inner: Arc<DeviceInner>) -> Self {
        Self { ptr, len, dma_in_flight: AtomicBool::new(false), inner }
    }

    pub(crate) fn mark_dma_in_flight(&self) {
        self.dma_in_flight.store(true, Ordering::Release);
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn read<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` permits any bit pattern; raw-pointer copy avoids
        // creating Rust slice references over DMA-accessible memory.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.ptr.add(byte_off),
                dst.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }

    pub fn write<T: Pod>(&mut self, elem_offset: usize, src: &[T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, src.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` has no padding; `&mut self` prevents Rust races.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                self.ptr.add(byte_off),
                bytes,
            );
        }
        Ok(())
    }
}

/// Safe RAII wrapper around a [`HostMem`] region pinned with `cuMemHostRegister_v2`.
///
/// Drains any in-flight async DMA via `cuCtxSynchronize` before unregistering and dropping `mem`.
pub struct RegisteredHostMem {
    pub(crate) mem: HostMem,
    device_ptr: Option<CUdeviceptr>,
    dma_in_flight: AtomicBool,
    pub(crate) inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for RegisteredHostMem {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RegisteredHostMem")
            .field("len", &self.mem.len())
            .field("read_only", &self.mem.is_read_only())
            .field("device_ptr", &self.device_ptr)
            .finish()
    }
}

impl Drop for RegisteredHostMem {
    fn drop(&mut self) {
        if self.inner.make_current().is_ok() {
            if self.dma_in_flight.load(Ordering::Acquire) {
                // SAFETY: Context is current; drains any in-flight async DMA referencing
                // `self.mem.ptr` across all streams before unregistering and unmapping.
                let _ = unsafe { (self.inner.api.cu_ctx_synchronize)() };
            }
            // SAFETY: `self.mem.ptr` was registered with `cuMemHostRegister_v2`, all DMA has
            // drained, and it is unregistered here strictly before `self.mem` is dropped.
            let _ = unsafe { (self.inner.api.cu_mem_host_unregister)(self.mem.ptr.cast::<c_void>()) };
        }
    }
}

// SAFETY: `HostMem`, `AtomicBool`, and `Arc<DeviceInner>` are `Send + Sync`, and `Drop` drains DMA
// and unregisters before `HostMem` unmaps.
unsafe impl Send for RegisteredHostMem {}
// SAFETY: Same as `Send`; interior mutability is limited to `AtomicBool`.
unsafe impl Sync for RegisteredHostMem {}

impl RegisteredHostMem {
    pub(crate) fn from_parts(
        mem: HostMem,
        device_ptr: Option<CUdeviceptr>,
        inner: Arc<DeviceInner>,
    ) -> Self {
        Self { mem, device_ptr, dma_in_flight: AtomicBool::new(false), inner }
    }

    pub(crate) fn mark_dma_in_flight(&self) {
        self.dma_in_flight.store(true, Ordering::Release);
    }

    pub fn len(&self) -> usize {
        self.mem.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mem.is_empty()
    }

    pub fn is_read_only(&self) -> bool {
        self.mem.is_read_only()
    }

    pub fn device_ptr(&self) -> Option<CUdeviceptr> {
        self.device_ptr
    }

    /// Copy `dst.len()` `Pod` elements out of registered host memory via raw pointers.
    pub fn read<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.mem.len())?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` permits any bit pattern; raw-pointer copy avoids
        // vending Rust slices over DMA-registered memory.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.mem.ptr.add(byte_off),
                dst.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }
}
