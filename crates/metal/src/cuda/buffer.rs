//! CUDA `Buffer`, `PinnedHostBuf`, and `RegisteredHostMem` matching the `metal::Buffer` surface.

use super::command::CommandQueue;
use super::device::DeviceInner;
use super::ffi::{CUdeviceptr, check_cuda};
use super::{check_range, checked_elem_range};
use crate::{Error, HostMem, Pod, Result};
use core::ffi::c_void;
use core::sync::atomic::Ordering;
use std::sync::Arc;

// ---------------------------------------------------------------------------------------
// Buffer (Option C `metal::Buffer` backed by CUdeviceptr)

enum BufferBacking {
    Device {
        ptr: CUdeviceptr,
        alloc_len: usize,
        inner: Arc<DeviceInner>,
    },
    Registered {
        reg: RegisteredHostMem,
        dev_ptr: CUdeviceptr,
    },
}

/// Safe RAII GPU buffer (`CUdeviceptr`), matching `metal::Buffer`'s bounds-checked API.
pub struct Buffer {
    backing: BufferBacking,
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

impl Drop for Buffer {
    fn drop(&mut self) {
        if let BufferBacking::Device { ptr, alloc_len, inner } = &mut self.backing
            && *ptr != 0
        {
            if inner.make_current().is_ok() {
                // SAFETY: `*ptr` was allocated by `cuMemAlloc_v2` in `inner.ctx` and is freed once.
                let _ = unsafe { (inner.api.cu_mem_free)(*ptr) };
            }
            inner.allocated_bytes.fetch_sub(*alloc_len as u64, Ordering::Relaxed);
            *ptr = 0;
        }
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
        Self { backing: BufferBacking::Device { ptr, alloc_len, inner }, len, read_only }
    }

    pub(crate) fn from_registered(
        reg: RegisteredHostMem,
        dev_ptr: CUdeviceptr,
        read_only: bool,
    ) -> Self {
        let len = reg.len();
        Self { backing: BufferBacking::Registered { reg, dev_ptr }, len, read_only }
    }

    pub(crate) fn mark_read_only(&mut self) {
        self.read_only = true;
    }

    fn device_inner(&self) -> &DeviceInner {
        match &self.backing {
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
        match &self.backing {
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
        // SAFETY: Both byte ranges are bounds-checked; `src` is page-locked host memory.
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
        // SAFETY: Both byte ranges are bounds-checked; `dst` is uniquely borrowed pinned host memory.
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
        // SAFETY: Both byte ranges are bounds-checked; `src.mem` is registered pinned memory.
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
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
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

/// Safe RAII wrapper around a [`HostMem`] region pinned with `cuMemHostRegister_v2`.
pub struct RegisteredHostMem {
    pub(crate) mem: HostMem,
    device_ptr: Option<CUdeviceptr>,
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
