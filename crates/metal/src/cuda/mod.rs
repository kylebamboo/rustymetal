//! Safe RAII CUDA Driver API + NVRTC wrapper scaffold (zero external dependencies).
//!
//! Dynamically resolves `libcuda.so.1` and `libnvrtc.so` at runtime on Linux with zero
//! compile-time CUDA SDK link requirement. On macOS or on Linux hosts without `libcuda.so.1` /
//! an NVIDIA GPU, device discovery and creation fail closed with [`Error::NoDevice`] while all
//! ABI layout, error-mapping, NVRTC flag, and PTX/CUBIN disk-cache types remain usable and
//! unit-tested across platforms.
//!
//! # Thread-safety audit (`Send`/`Sync` impls in submodules)
//! - CUDA Driver API primary contexts, streams, events, modules, functions, and device pointers
//!   are thread-safe once a context is bound on the calling thread (`cuCtxSetCurrent`); every
//!   operation binds its [`CudaDevice`]'s primary context before invoking the driver.
//! - [`CudaBuffer`], [`PinnedHostBuf`], and [`RegisteredHostMem`] mirror [`crate::Buffer`]:
//!   immutable reads take `&self` and mutations take `&mut self`. As with Metal, callers must
//!   synchronize streams before CPU access to buffers touched by asynchronous GPU transfers.
//! - [`CudaGraph`] and [`CudaGraphExec`] are `Send` (exclusive ownership movable across threads)
//!   and intentionally not `Sync` so graph mutation/launch requires external synchronization.

pub mod cache;
mod device;
mod exec;
pub mod ffi;
mod memory;
pub mod nvrtc;

#[cfg(test)]
mod tests;

pub use cache::{CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_VERSION, PtxCache, PtxCacheKey};
pub use device::CudaDevice;
pub use exec::{CudaEvent, CudaFunction, CudaGraph, CudaGraphExec, CudaModule, CudaStream};
pub use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CUresult, CUstream, CUuuid, CudaDeviceProps, Dim3, check_cuda, cuda_error_name,
};
pub use memory::{CudaBuffer, PinnedHostBuf, RegisteredHostMem};
pub use nvrtc::{
    CompiledArtifact, CompiledArtifactKind, NvrtcCompileOptions, NvrtcCompiler, NvrtcResult,
    check_nvrtc, nvrtc_error_name,
};

use crate::{Error, Pod, Result};
#[cfg(target_os = "linux")]
use core::ffi::c_void;
#[cfg(target_os = "linux")]
use ffi::CudaDriverApi;

// ---------------------------------------------------------------------------------------
// Bounds-check & safe kernel argument packing helpers (shared on macOS + Linux)

/// Checked `[offset, offset + len)` byte range validation against `capacity`.
pub(crate) fn check_range(offset: usize, len: usize, capacity: usize) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(Error::OutOfBounds { offset, len, capacity }),
    }
}

pub(crate) fn checked_elem_range<T: Pod>(
    elem_offset: usize,
    elems: usize,
    capacity: usize,
) -> Result<(usize, usize)> {
    let bytes = elems
        .checked_mul(size_of::<T>())
        .ok_or(Error::OutOfBounds { offset: elem_offset, len: usize::MAX, capacity })?;
    let byte_off = elem_offset
        .checked_mul(size_of::<T>())
        .ok_or(Error::OutOfBounds { offset: elem_offset, len: bytes, capacity })?;
    check_range(byte_off, bytes, capacity)?;
    Ok((byte_off, bytes))
}

/// Stream graph capture mode (`CUstreamCaptureMode`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    Global,
    ThreadLocal,
    Relaxed,
}

/// Stream graph capture status (`CUstreamCaptureStatus`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CaptureStatus {
    None,
    Active,
    Invalidated,
}

/// Safe builder for `cuLaunchKernel` `kernelParams` without exposing raw pointers to callers.
///
/// Each pushed argument is stored in an 8-byte-aligned backing buffer; calling
/// [`CudaStream::launch`] constructs a temporary `*mut c_void` pointer table pointing into the
/// stored slots for the duration of the driver launch call.
#[derive(Clone, Debug, Default)]
pub struct KernelArgs {
    storage: Vec<u64>,
    offsets: Vec<usize>,
}

impl KernelArgs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.storage.clear();
        self.offsets.clear();
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Append a device buffer pointer (`CUdeviceptr` + byte offset) as a kernel argument.
    pub fn push_buffer(&mut self, buf: &CudaBuffer, byte_offset: usize) -> Result<&mut Self> {
        check_range(byte_offset, 0, buf.len())?;
        let addr = buf.device_ptr().checked_add(byte_offset as u64).ok_or_else(|| {
            Error::OutOfBounds { offset: byte_offset, len: 0, capacity: buf.len() }
        })?;
        self.push_value(addr);
        Ok(self)
    }

    /// Append a plain-old-data scalar value as a kernel argument.
    pub fn push_value<T: Pod>(&mut self, value: T) -> &mut Self {
        let size = size_of::<T>();
        let words = size.div_ceil(size_of::<u64>()).max(1);
        let word_offset = self.storage.len();
        self.storage.resize(word_offset + words, 0u64);
        if size > 0 {
            let dst = self.storage[word_offset..].as_mut_ptr().cast::<u8>();
            let src = core::ptr::from_ref(&value).cast::<u8>();
            // SAFETY: `dst` points to `words * 8 >= size` zero-initialized writable bytes inside
            // `self.storage`, `src` points to `size` initialized bytes (`T: Pod` has no padding),
            // and the stack local `value` cannot alias heap storage.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, size) };
        }
        self.offsets.push(word_offset);
        self
    }

    /// Read back the raw bytes of slot `index` (used by unit tests to verify packing).
    pub fn slot_bytes(&self, index: usize) -> Option<&[u8]> {
        let &start = self.offsets.get(index)?;
        let end = self.offsets.get(index + 1).copied().unwrap_or(self.storage.len());
        let ptr = self.storage[start..end].as_ptr().cast::<u8>();
        let byte_len = (end - start) * size_of::<u64>();
        // SAFETY: `ptr` points to `byte_len` initialized bytes owned by `self.storage`.
        Some(unsafe { core::slice::from_raw_parts(ptr, byte_len) })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn as_param_ptrs(&mut self) -> Vec<*mut c_void> {
        let base = self.storage.as_mut_ptr();
        self.offsets
            .iter()
            .map(|&word_off| {
                // SAFETY: Every recorded `word_off` is strictly `< self.storage.len()`.
                unsafe { base.add(word_off) }.cast::<c_void>()
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------
// Internal primary-context owner (keeps CUcontext alive while any child resource lives)

#[cfg(target_os = "linux")]
pub(crate) struct DeviceInner {
    pub api: &'static CudaDriverApi,
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub props: CudaDeviceProps,
}

#[cfg(target_os = "linux")]
impl DeviceInner {
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.ctx` is a retained primary context valid for the lifetime of `DeviceInner`.
        check_cuda(unsafe { (self.api.cu_ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")
    }
}

#[cfg(target_os = "linux")]
impl Drop for DeviceInner {
    fn drop(&mut self) {
        // SAFETY: Releases the single primary-context retain acquired in `CudaDevice::new`.
        let _ = unsafe { (self.api.cu_device_primary_ctx_release)(self.device) };
    }
}

#[cfg(target_os = "linux")]
// SAFETY: Primary contexts in CUDA are thread-safe when bound via `cuCtxSetCurrent`.
unsafe impl Send for DeviceInner {}
#[cfg(target_os = "linux")]
// SAFETY: Same as `Send`; `DeviceInner` exposes no interior mutability.
unsafe impl Sync for DeviceInner {}

#[cfg(not(target_os = "linux"))]
pub(crate) struct DeviceInner {
    pub props: CudaDeviceProps,
}
