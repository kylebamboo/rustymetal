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

pub mod buffer;
pub mod cache;
pub mod caps;
pub mod capture_state;
pub mod command;
pub mod compile;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) mod dynlib;
pub mod ffi;
pub mod gds;
pub mod slot;

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod device;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod graph;
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
mod nvrtc;

#[cfg(test)]
mod capture_tests;
#[cfg(test)]
mod gds_tests;
#[cfg(test)]
mod tests;

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use buffer::{
    Buffer, CudaDeviceSlotCap, PinnedHostBuf, PinnedHostSlab, RegisteredHostMem,
    RegisteredSlabTransfer, pinned_host_live_bytes,
};
pub use buffer::slot_cap::{
    ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH, ERR_SLOT_UNFENCED_WRITE,
    EventDrainProof, OrdinaryWriteGuard, PendingH2dWrite, SlotCapCore, SlotDropDisposition,
    SlotFenceState, SlotRangeClaim, SlotRangeTable, StreamDrainProof,
};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use command::{
    CaptureGuard, CommandBuffer, CommandQueue, ComputeEncoder, CudaEvent, CudaGraph, CudaGraphExec,
    FastCheckedBind,
};
pub use command::{CaptureMode, CaptureStatus};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use compile::{CompileOptions, ComputePipeline, Function, Library, NvrtcCompiler};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use device::{BinaryArchive, Device, PipelineArchive};

pub use cache::fast::{
    FAST_CACHE_FIXED_HEADER_BYTES, FAST_CACHE_MAGIC, FAST_CACHE_VERSION, FastCacheLookup,
    FastCacheMetadata, FastPtxCache, FastPtxCacheKey, FastPtxCacheKeyInput,
    MAX_FAST_CACHE_ENVELOPE_BYTES, MAX_FAST_CACHE_META_BYTES, MAX_FAST_CACHE_PAYLOAD_BYTES,
    decode_fast_entry, encode_fast_entry, fast_metadata_encoded_len,
};
pub use cache::{CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_VERSION, PtxCache, PtxCacheKey};
pub use caps::{
    CudaArchCaps, CudaDriverModel, CudaFastContextCaps, CudaFloorStatus, CudaMetadataSource,
    CudaMmaFamily, CudaProbeProps, CudaRouteKind, DeviceProbeProps, MetalProbeProps,
    ModeRoutePolicy, collect_fast_context_caps_with, probe_cuda_props_with,
};
pub use capture_state::{
    BufferFlags, CaptureNoAllocGuard, ContextAdmission, ERR_CAPTURE_DYNAMIC_NTK,
    ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC, ERR_CAPTURE_MODE_THREAD_LOCAL, GraphExecLifecycle,
    GraphRetainedCore, OrdinaryPermit, ScbSlotState, ScbTwoSlotState, StreamCaptureReservation,
    StreamGate, capture_no_alloc_active, check_capture_no_alloc, enter_capture_no_alloc,
};
pub use compile::fast::{
    FastArchTarget, FastCompilePlan, FastNvrtcFailure, NvrtcSuffixAcceptanceCache,
    classify_nvrtc_failure, suffix_acceptance_witness, suffix_acceptance_witness_symbol,
};
pub use compile::fast_image::{
    NativeToolReport, ParsedPtxHeader, PtxValidationError, parse_ptx_header, validate_fast_ptx,
    verify_native_tool_report,
};
pub use compile::fast_verify;
pub use compile::fast_verify_native;
pub use compile::{
    CompiledArtifact, CompiledArtifactKind, NvrtcCompileOptions, NvrtcResult, check_nvrtc,
    nvrtc_error_name,
};
pub use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CUresult, CUstream, CUuuid, CudaDeviceProps, CudaModuleLoadError, CudaModuleLoadErrorKind,
    Dim3, check_cuda, classify_module_load_result, cuda_error_name, prepare_ptx_bytes,
    validate_module_image,
};
pub use slot::{InlineSlot, MAX_INLINE_BYTES, MAX_SLOTS, SlotArg, SlotTable};

#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
use crate::{Error, Pod, Result};

/// Pass-through autorelease pool on non-macOS CUDA (no Objective-C runtime).
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub fn autorelease_pool<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Checked `[offset, offset + len)` byte range validation against `capacity`.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) fn check_range(offset: usize, len: usize, capacity: usize) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(Error::OutOfBounds { offset, len, capacity }),
    }
}

/// Checked element-indexed range validation returning `(byte_offset, byte_len)`.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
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
