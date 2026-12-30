//! Safe RAII CUDA device buffers, pinned host buffers, and registered `HostMem` DMA wrappers.

use super::exec::CudaStream;
use super::ffi::CUdeviceptr;
use super::{DeviceInner, check_range, checked_elem_range};
use crate::{HostMem, Pod, Result};
#[cfg(not(target_os = "linux"))]
use crate::Error;
use std::sync::Arc;

#[cfg(target_os = "linux")]
use super::ffi::check_cuda;
#[cfg(target_os = "linux")]
use core::ffi::c_void;

// ---------------------------------------------------------------------------------------
// CudaBuffer

/// Safe RAII handle to device memory (`CUdeviceptr`), freed via `cuMemFree_v2` on drop.
pub struct CudaBuffer {
    ptr: CUdeviceptr,
    len: usize,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaBuffer").field("ptr", &self.ptr).field("len", &self.len).finish()
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.ptr != 0 && self.inner.make_current().is_ok() {
            // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` in `self.inner.ctx` and is
            // freed exactly once while the primary context is still retained by `self.inner`.
            let _ = unsafe { (self.inner.api.cu_mem_free)(self.ptr) };
        }
    }
}

// SAFETY: `CudaBuffer` mirrors `metal::Buffer`: immutable device pointer, mutations require `&mut self`.
unsafe impl Send for CudaBuffer {}
// SAFETY: Same as `Send`; `&CudaBuffer` only issues read/copy operations.
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_raw(ptr: CUdeviceptr, len: usize, inner: Arc<DeviceInner>) -> Self {
        Self { ptr, len, inner }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Synchronously copy `src` into this device buffer at element `elem_offset` (`cuMemcpyHtoD_v2`).
    pub fn copy_from_host<T: Pod>(&mut self, elem_offset: usize, src: &[T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, src.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `[byte_off, byte_off + bytes)` is within `self.len`; `src` is valid for
            // `bytes` initialized bytes (`T: Pod`).
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_htod)(
                        self.ptr + byte_off as u64,
                        src.as_ptr().cast::<c_void>(),
                        bytes,
                    )
                },
                "cuMemcpyHtoD_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, bytes);
            Err(Error::NoDevice)
        }
    }

    /// Synchronously copy from this device buffer at element `elem_offset` into `dst` (`cuMemcpyDtoH_v2`).
    pub fn copy_to_host<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `[byte_off, byte_off + bytes)` is within `self.len`; `dst` is uniquely
            // borrowed and `T: Pod` permits any bit pattern.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_dtoh)(
                        dst.as_mut_ptr().cast::<c_void>(),
                        self.ptr + byte_off as u64,
                        bytes,
                    )
                },
                "cuMemcpyDtoH_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, bytes);
            Err(Error::NoDevice)
        }
    }

    /// Enqueue an asynchronous H2D DMA copy from `src` (`PinnedHostBuf`) on `stream`.
    pub fn copy_from_pinned_async(
        &mut self,
        dst_byte_offset: usize,
        src: &PinnedHostBuf,
        src_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len)?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Both byte ranges are bounds-checked above; `src` is page-locked host memory
            // valid for `src.len` bytes. Caller must keep `src` alive until `stream` completes.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_htod_async)(
                        self.ptr + dst_byte_offset as u64,
                        src.ptr.add(src_byte_offset).cast::<c_void>(),
                        bytes,
                        stream.raw(),
                    )
                },
                "cuMemcpyHtoDAsync_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }

    /// Enqueue an asynchronous D2H DMA copy into `dst` (`PinnedHostBuf`) on `stream`.
    pub fn copy_to_pinned_async(
        &self,
        src_byte_offset: usize,
        dst: &mut PinnedHostBuf,
        dst_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check_range(src_byte_offset, bytes, self.len)?;
        check_range(dst_byte_offset, bytes, dst.len)?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Both byte ranges are bounds-checked; `dst` is uniquely borrowed page-locked
            // host memory. Caller must synchronize `stream` before reading `dst`.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_dtoh_async)(
                        dst.ptr.add(dst_byte_offset).cast::<c_void>(),
                        self.ptr + src_byte_offset as u64,
                        bytes,
                        stream.raw(),
                    )
                },
                "cuMemcpyDtoHAsync_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }

    /// Enqueue an asynchronous H2D DMA copy from `src` (`RegisteredHostMem`) on `stream`.
    pub fn copy_from_registered_async(
        &mut self,
        dst_byte_offset: usize,
        src: &RegisteredHostMem,
        src_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len())?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Both byte ranges are bounds-checked; `src.mem` is registered pinned host memory.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_htod_async)(
                        self.ptr + dst_byte_offset as u64,
                        src.mem.ptr.add(src_byte_offset).cast::<c_void>(),
                        bytes,
                        stream.raw(),
                    )
                },
                "cuMemcpyHtoDAsync_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }

    /// Enqueue an asynchronous D2D copy from `src` on `stream` (`cuMemcpyDtoDAsync_v2`).
    pub fn copy_from_device_async(
        &mut self,
        dst_byte_offset: usize,
        src: &CudaBuffer,
        src_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check_range(dst_byte_offset, bytes, self.len)?;
        check_range(src_byte_offset, bytes, src.len)?;
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Both device byte ranges are bounds-checked above.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_memcpy_dtod_async)(
                        self.ptr + dst_byte_offset as u64,
                        src.ptr + src_byte_offset as u64,
                        bytes,
                        stream.raw(),
                    )
                },
                "cuMemcpyDtoDAsync_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }

    /// Asynchronously zero-fill this device buffer on `stream` (`cuMemsetD8Async`).
    pub fn memset_zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.ptr` is valid for `self.len` device bytes on `self.inner.ctx`.
            check_cuda(
                unsafe { (self.inner.api.cu_memset_d8_async)(self.ptr, 0, self.len, stream.raw()) },
                "cuMemsetD8Async",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }
}

// ---------------------------------------------------------------------------------------
// PinnedHostBuf

/// Safe RAII page-locked host buffer (`cuMemAllocHost_v2` / `cuMemFreeHost`).
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for PinnedHostBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PinnedHostBuf").field("len", &self.len).finish()
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.ptr.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.ptr` was allocated by `cuMemAllocHost_v2` and is freed once.
            let _ = unsafe { (self.inner.api.cu_mem_free_host)(self.ptr.cast::<c_void>()) };
        }
    }
}

// SAFETY: `PinnedHostBuf` uniquely owns its allocation; `&self` reads only and `&mut self` writes.
unsafe impl Send for PinnedHostBuf {}
// SAFETY: Same as `Send`; no interior mutability.
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_raw(ptr: *mut u8, len: usize, inner: Arc<DeviceInner>) -> Self {
        Self { ptr, len, inner }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` was zero-initialized on allocation and stays valid for `self.len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: Unique `&mut self` borrow over `self.len` initialized writable bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn read<T: Pod>(&self, elem_offset: usize, dst: &mut [T]) -> Result<()> {
        let (byte_off, bytes) = checked_elem_range::<T>(elem_offset, dst.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bounds checked above; `T: Pod` permits any bit pattern; slices do not overlap.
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
        // SAFETY: Bounds checked above; `T: Pod` has no padding; `&mut self` prevents aliasing.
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

// ---------------------------------------------------------------------------------------
// RegisteredHostMem

/// Safe RAII wrapper around a [`HostMem`] region pinned with `cuMemHostRegister_v2`.
pub struct RegisteredHostMem {
    mem: HostMem,
    device_ptr: Option<CUdeviceptr>,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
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
        #[cfg(target_os = "linux")]
        if self.inner.make_current().is_ok() {
            // SAFETY: `self.mem.ptr` was registered with `cuMemHostRegister_v2` and is
            // unregistered here strictly before `self.mem` is dropped.
            let _ = unsafe { (self.inner.api.cu_mem_host_unregister)(self.mem.ptr.cast::<c_void>()) };
        }
    }
}

// SAFETY: `HostMem` and `Arc<DeviceInner>` are both `Send + Sync`, and unregistration runs on drop.
unsafe impl Send for RegisteredHostMem {}
// SAFETY: Same as `Send`; `&self` exposes read-only byte views only.
unsafe impl Sync for RegisteredHostMem {}

impl RegisteredHostMem {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_parts(
        mem: HostMem,
        device_ptr: Option<CUdeviceptr>,
        inner: Arc<DeviceInner>,
    ) -> Self {
        Self { mem, device_ptr, inner }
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

    pub fn as_bytes(&self) -> &[u8] {
        self.mem.as_slice::<u8>()
    }
}
