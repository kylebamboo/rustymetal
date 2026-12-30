//! Zero-dependency CUDA Driver API + NVRTC backend for `crates/metal` (Option C).
//!
//! Activated on glibc Linux (`x86_64` / `aarch64`) when `--features cuda` is enabled, dropping
//! the 11 GPU handle types (`Device`, `CommandQueue`, `Buffer`, `Library`, `Function`,
//! `ComputePipeline`, `BinaryArchive`, `PipelineArchive`, `CommandBuffer`, `ComputeEncoder`,
//! `CompileOptions`) and `autorelease_pool` directly into `metal::*` in place of `linux_stub.rs`.
//!
//! Pure-Rust ABI layouts, `SlotArg` argument packing, error mapping, NVRTC option builders, and
//! the content-addressed PTX/CUBIN disk cache also compile and run under `#[cfg(test)]` on macOS
//! and non-CUDA Linux builds.
//!
//! # Thread-safety audit (`Send`/`Sync` impls in submodules)
//! - CUDA primary contexts, streams, events, modules, functions, and device buffers are
//!   thread-safe once the primary context is bound on the calling thread (`cuCtxSetCurrent`);
//!   every driver operation binds its [`Device`]'s primary context first.
//! - [`Buffer`], [`PinnedHostBuf`], and [`RegisteredHostMem`] mirror macOS `Buffer`: `&self`
//!   only reads, `&mut self` mutates, and callers synchronize before CPU access to async DMA.
//! - [`CommandBuffer`] and [`ComputeEncoder`] are `!Send` and `!Sync` (matching macOS Metal).
//! - [`CudaGraph`] and [`CudaGraphExec`] are `Send` and intentionally `!Sync`.

pub mod cache;
pub mod command;
pub mod compile;
pub mod ffi;
pub mod slot;

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod buffer;
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod device;
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod graph;

#[cfg(test)]
mod tests;

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use buffer::{Buffer, PinnedHostBuf, RegisteredHostMem};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use command::{
    CaptureMode, CaptureStatus, CommandBuffer, CommandQueue, ComputeEncoder, CudaEvent, CudaGraph,
    CudaGraphExec,
};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use compile::{CompileOptions, ComputePipeline, Function, Library, NvrtcCompiler};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use device::{BinaryArchive, Device, PipelineArchive};

pub use cache::{CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_VERSION, PtxCache, PtxCacheKey};
pub use compile::{
    CompiledArtifact, CompiledArtifactKind, NvrtcCompileOptions, NvrtcResult, check_nvrtc,
    nvrtc_error_name,
};
pub use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CUresult, CUstream, CUuuid, CudaDeviceProps, Dim3, check_cuda, cuda_error_name,
    prepare_ptx_bytes, validate_module_image,
};
pub use slot::{InlineSlot, MAX_INLINE_BYTES, MAX_SLOTS, SlotArg, SlotTable};

#[cfg(any(
    all(
        target_os = "linux",
        feature = "cuda",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    test
))]
use crate::{Error, Pod, Result};

/// Pass-through autorelease pool on Linux CUDA (no Objective-C runtime).
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn autorelease_pool<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Checked `[offset, offset + len)` byte range validation against `capacity`.
#[cfg(any(
    all(
        target_os = "linux",
        feature = "cuda",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    test
))]
pub(crate) fn check_range(offset: usize, len: usize, capacity: usize) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(Error::OutOfBounds { offset, len, capacity }),
    }
}

/// Checked element-indexed range validation returning `(byte_offset, byte_len)`.
#[cfg(any(
    all(
        target_os = "linux",
        feature = "cuda",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    test
))]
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
