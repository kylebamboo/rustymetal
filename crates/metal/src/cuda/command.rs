//! `[SlotArg; 32]` kernel argument staging and CUDA `CommandQueue`, `CommandBuffer`,
//! `ComputeEncoder`, `CudaEvent`, `CudaGraph`, and `CudaGraphExec`.

use super::ffi::CUdeviceptr;
use crate::{Error, Pod, Result};
use core::ffi::c_void;

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use super::{
    buffer::Buffer,
    compile::ComputePipeline,
    device::DeviceInner,
    ffi::{
        CU_EVENT_DEFAULT, CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_CAPTURE_MODE_RELAXED,
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_STATUS_ACTIVE,
        CU_STREAM_CAPTURE_STATUS_INVALIDATED, CU_STREAM_CAPTURE_STATUS_NONE, CUDA_ERROR_NOT_READY,
        CUDA_SUCCESS, CUevent, CUfunction, CUgraph, CUstream, check_cuda,
    },
};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::{CommandBufferStatus, CommandBufferTimes, MTLSize};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use core::cell::{Cell, RefCell};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use core::ffi::c_int;
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use core::marker::PhantomData;
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::sync::Arc;

// ---------------------------------------------------------------------------------------
// Fixed `[SlotArg; 32]` staging table (compiled & unit-tested on both macOS and Linux)

/// Maximum indexed argument slots supported by [`SlotTable`] (matches Metal's 31 buffer slots + headroom).
pub const MAX_SLOTS: usize = 32;
/// Maximum inline constant payload accepted by `set_bytes` (matches Metal's 4 KiB inline limit).
pub const MAX_INLINE_BYTES: usize = 4096;

/// One staged kernel argument bound at an indexed slot (`set_buffer` / `set_bytes` / `set_value`).
///
/// Inline bytes are stored in an 8-byte-aligned `Vec<u64>` so `cuLaunchKernel`'s `void**`
/// parameter pointers are always naturally aligned for any scalar or `#[repr(C)]` parameter struct.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SlotArg {
    #[default]
    Empty,
    /// 64-bit CUDA device pointer (`CUdeviceptr + byte_offset`).
    Buffer(CUdeviceptr),
    /// Inline constant bytes (<= [`MAX_INLINE_BYTES`]), stored 8-byte-aligned.
    Inline { words: Vec<u64>, len: usize },
}

impl SlotArg {
    /// Pack arbitrary bytes into an 8-byte-aligned [`SlotArg::Inline`].
    pub fn inline_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_INLINE_BYTES {
            return Err(Error::InvalidArgument(format!(
                "inline slot length {} exceeds {MAX_INLINE_BYTES}-byte limit",
                bytes.len()
            )));
        }
        let word_count = bytes.len().div_ceil(size_of::<u64>()).max(1);
        let mut words = vec![0u64; word_count];
        if !bytes.is_empty() {
            let dst = words.as_mut_ptr().cast::<u8>();
            // SAFETY: `dst` points to `word_count * 8 >= bytes.len()` writable zeroed bytes and
            // cannot alias `bytes`.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        }
        Ok(Self::Inline { words, len: bytes.len() })
    }

    /// Read back the exact byte payload stored in this slot (`None` for [`SlotArg::Empty`]).
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Empty => None,
            Self::Buffer(ptr) => {
                let p = core::ptr::from_ref(ptr).cast::<u8>();
                // SAFETY: `ptr` is a live `u64` (8 initialized bytes).
                Some(unsafe { core::slice::from_raw_parts(p, size_of::<CUdeviceptr>()) })
            }
            Self::Inline { words, len } => {
                let p = words.as_ptr().cast::<u8>();
                // SAFETY: `words` holds at least `*len` initialized bytes.
                Some(unsafe { core::slice::from_raw_parts(p, *len) })
            }
        }
    }

    fn as_param_ptr(&mut self) -> Option<*mut c_void> {
        match self {
            Self::Empty => None,
            Self::Buffer(ptr) => Some(core::ptr::from_mut(ptr).cast::<c_void>()),
            Self::Inline { words, .. } => Some(words.as_mut_ptr().cast::<c_void>()),
        }
    }
}

/// Fixed 32-slot staging array mapping Metal-style indexed bindings onto `cuLaunchKernel` `kernelParams`.
#[derive(Clone, Debug)]
pub struct SlotTable {
    slots: [SlotArg; MAX_SLOTS],
    max_bound: Option<usize>,
}

impl Default for SlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotTable {
    pub fn new() -> Self {
        Self { slots: core::array::from_fn(|_| SlotArg::Empty), max_bound: None }
    }

    pub fn clear(&mut self) {
        self.slots.fill(SlotArg::Empty);
        self.max_bound = None;
    }

    pub fn bound_len(&self) -> usize {
        self.max_bound.map_or(0, |m| m + 1)
    }

    pub fn slot(&self, index: usize) -> Option<&SlotArg> {
        self.slots.get(index)
    }

    pub fn set_buffer_addr(&mut self, index: usize, addr: CUdeviceptr) -> Result<()> {
        let slot = self.slots.get_mut(index).ok_or_else(|| {
            Error::InvalidArgument(format!("kernel slot index {index} >= {MAX_SLOTS}"))
        })?;
        *slot = SlotArg::Buffer(addr);
        self.max_bound = Some(self.max_bound.map_or(index, |m| m.max(index)));
        Ok(())
    }

    pub fn set_bytes(&mut self, index: usize, bytes: &[u8]) -> Result<()> {
        let slot = self.slots.get_mut(index).ok_or_else(|| {
            Error::InvalidArgument(format!("kernel slot index {index} >= {MAX_SLOTS}"))
        })?;
        *slot = SlotArg::inline_bytes(bytes)?;
        self.max_bound = Some(self.max_bound.map_or(index, |m| m.max(index)));
        Ok(())
    }

    pub fn set_value<T: Pod>(&mut self, index: usize, value: T) -> Result<()> {
        let ptr = core::ptr::from_ref(&value).cast::<u8>();
        // SAFETY: `T: Pod` has no padding or uninitialized bytes.
        let bytes = unsafe { core::slice::from_raw_parts(ptr, size_of::<T>()) };
        self.set_bytes(index, bytes)
    }

    /// Assemble a contiguous `void*` parameter table for slots `0..bound_len()`.
    ///
    /// Fails closed if any slot below the highest bound slot was left empty.
    pub fn build_kernel_params(&mut self) -> Result<Vec<*mut c_void>> {
        let count = self.bound_len();
        let mut ptrs = Vec::with_capacity(count);
        for (i, slot) in self.slots[..count].iter_mut().enumerate() {
            let ptr = slot.as_param_ptr().ok_or_else(|| {
                Error::InvalidArgument(format!("unbound CUDA kernel argument slot {i}"))
            })?;
            ptrs.push(ptr);
        }
        Ok(ptrs)
    }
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

// ---------------------------------------------------------------------------------------
// Linux CUDA CommandQueue, CommandBuffer, ComputeEncoder, Events, and Graphs

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod runtime {
    use super::*;

    /// Safe RAII handle to a CUDA stream (`CUstream`), matching `metal::CommandQueue`.
    pub struct CommandQueue {
        stream: CUstream,
        inner: Arc<DeviceInner>,
    }

    impl core::fmt::Debug for CommandQueue {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("CommandQueue(CUstream)")
        }
    }

    impl Drop for CommandQueue {
        fn drop(&mut self) {
            if !self.stream.is_null() && self.inner.make_current().is_ok() {
                // SAFETY: `self.stream` was created by `cuStreamCreate` and is destroyed once.
                let _ = unsafe { (self.inner.api.cu_stream_destroy)(self.stream) };
            }
        }
    }

    // SAFETY: CUDA streams are thread-safe handles in the CUDA Driver API.
    unsafe impl Send for CommandQueue {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for CommandQueue {}

    impl CommandQueue {
        pub(crate) fn from_raw(stream: CUstream, inner: Arc<DeviceInner>) -> Self {
            Self { stream, inner }
        }

        pub(crate) fn raw_stream(&self) -> CUstream {
            self.stream
        }

        pub fn command_buffer(&self) -> Result<CommandBuffer> {
            self.inner.make_current()?;
            let mut start_ev: CUevent = core::ptr::null_mut();
            let mut end_ev: CUevent = core::ptr::null_mut();
            // SAFETY: Context is current; `start_ev` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_event_create)(&raw mut start_ev, CU_EVENT_DEFAULT) };
            check_cuda(rc, "cuEventCreate")?;
            // SAFETY: Context is current; `end_ev` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_event_create)(&raw mut end_ev, CU_EVENT_DEFAULT) };
            if rc != CUDA_SUCCESS {
                // SAFETY: Clean up `start_ev` on failure.
                let _ = unsafe { (self.inner.api.cu_event_destroy)(start_ev) };
                check_cuda(rc, "cuEventCreate")?;
            }
            // SAFETY: Both `start_ev` and `self.stream` are live CUDA handles.
            let rc = unsafe { (self.inner.api.cu_event_record)(start_ev, self.stream) };
            if rc != CUDA_SUCCESS {
                // SAFETY: Clean up both events on failure.
                unsafe {
                    let _ = (self.inner.api.cu_event_destroy)(start_ev);
                    let _ = (self.inner.api.cu_event_destroy)(end_ev);
                }
                check_cuda(rc, "cuEventRecord")?;
            }
            Ok(CommandBuffer {
                stream: self.stream,
                inner: Arc::clone(&self.inner),
                start_ev,
                end_ev,
                status: Cell::new(CommandBufferStatus::Enqueued),
                host_start: crate::sys::host_time(),
                host_end: Cell::new(0.0),
                last_err: RefCell::new(None),
                _not_send_sync: PhantomData,
            })
        }

        pub fn synchronize(&self) -> Result<()> {
            self.inner.make_current()?;
            // SAFETY: `self.stream` is a live `CUstream`.
            let rc = unsafe { (self.inner.api.cu_stream_synchronize)(self.stream) };
            check_cuda(rc, "cuStreamSynchronize")
        }

        pub fn is_complete(&self) -> Result<bool> {
            self.inner.make_current()?;
            // SAFETY: `self.stream` is a live `CUstream`.
            match unsafe { (self.inner.api.cu_stream_query)(self.stream) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                rc => check_cuda(rc, "cuStreamQuery").map(|()| false),
            }
        }

        pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
            self.inner.make_current()?;
            // SAFETY: Both `self.stream` and `event.event` are live handles; flags must be 0.
            let rc = unsafe { (self.inner.api.cu_stream_wait_event)(self.stream, event.event, 0) };
            check_cuda(rc, "cuStreamWaitEvent")
        }

        pub fn begin_capture(&self, mode: CaptureMode) -> Result<()> {
            self.inner.make_current()?;
            let raw_mode = match mode {
                CaptureMode::Global => CU_STREAM_CAPTURE_MODE_GLOBAL,
                CaptureMode::ThreadLocal => CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                CaptureMode::Relaxed => CU_STREAM_CAPTURE_MODE_RELAXED,
            };
            // SAFETY: `self.stream` is a live stream and `raw_mode` is a valid capture mode.
            let rc = unsafe { (self.inner.api.cu_stream_begin_capture)(self.stream, raw_mode) };
            check_cuda(rc, "cuStreamBeginCapture_v2")
        }

        pub fn end_capture(&self) -> Result<CudaGraph> {
            self.inner.make_current()?;
            let mut graph: CUgraph = core::ptr::null_mut();
            // SAFETY: `self.stream` is a live capturing stream and `graph` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_stream_end_capture)(self.stream, &raw mut graph) };
            check_cuda(rc, "cuStreamEndCapture")?;
            Ok(CudaGraph::from_raw(graph, Arc::clone(&self.inner)))
        }

        pub fn capture_status(&self) -> Result<CaptureStatus> {
            self.inner.make_current()?;
            let mut status: c_int = CU_STREAM_CAPTURE_STATUS_NONE;
            // SAFETY: `self.stream` is live and `status` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_stream_is_capturing)(self.stream, &raw mut status) };
            check_cuda(rc, "cuStreamIsCapturing")?;
            match status {
                CU_STREAM_CAPTURE_STATUS_NONE => Ok(CaptureStatus::None),
                CU_STREAM_CAPTURE_STATUS_ACTIVE => Ok(CaptureStatus::Active),
                CU_STREAM_CAPTURE_STATUS_INVALIDATED => Ok(CaptureStatus::Invalidated),
                other => Err(Error::Internal(format!("unknown CUstreamCaptureStatus {other}"))),
            }
        }
    }

    /// Stream-scoped submission batch matching `metal::CommandBuffer` (`!Send`, `!Sync`).
    pub struct CommandBuffer {
        stream: CUstream,
        inner: Arc<DeviceInner>,
        start_ev: CUevent,
        end_ev: CUevent,
        status: Cell<CommandBufferStatus>,
        host_start: f64,
        host_end: Cell<f64>,
        last_err: RefCell<Option<String>>,
        _not_send_sync: PhantomData<*mut ()>,
    }

    impl core::fmt::Debug for CommandBuffer {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("CommandBuffer").field("status", &self.status.get()).finish()
        }
    }

    impl Drop for CommandBuffer {
        fn drop(&mut self) {
            if self.inner.make_current().is_ok() {
                if !self.start_ev.is_null() {
                    // SAFETY: `self.start_ev` was created in `command_buffer` and is destroyed once.
                    let _ = unsafe { (self.inner.api.cu_event_destroy)(self.start_ev) };
                }
                if !self.end_ev.is_null() {
                    // SAFETY: `self.end_ev` was created in `command_buffer` and is destroyed once.
                    let _ = unsafe { (self.inner.api.cu_event_destroy)(self.end_ev) };
                }
            }
        }
    }

    impl CommandBuffer {
        pub fn compute_encoder(&self) -> Result<ComputeEncoder> {
            Ok(ComputeEncoder {
                stream: self.stream,
                inner: Arc::clone(&self.inner),
                pipeline: RefCell::new(None),
                slots: RefCell::new(SlotTable::new()),
                dynamic_smem: Cell::new(0),
                ended: Cell::new(false),
                _not_send_sync: PhantomData,
            })
        }

        pub fn compute_encoder_concurrent(&self) -> Result<ComputeEncoder> {
            self.compute_encoder()
        }

        pub fn commit(&self) {
            if self.inner.make_current().is_ok() {
                // SAFETY: `self.end_ev` and `self.stream` are live CUDA handles.
                let rc = unsafe { (self.inner.api.cu_event_record)(self.end_ev, self.stream) };
                if rc == CUDA_SUCCESS {
                    self.status.set(CommandBufferStatus::Committed);
                } else {
                    self.status.set(CommandBufferStatus::Error);
                    *self.last_err.borrow_mut() = Some(format!("cuEventRecord failed ({rc})"));
                }
            } else {
                self.status.set(CommandBufferStatus::Error);
            }
        }

        pub fn wait_until_completed(&self) {
            if self.inner.make_current().is_ok() {
                // SAFETY: `self.end_ev` is a live `CUevent`.
                let rc = unsafe { (self.inner.api.cu_event_synchronize)(self.end_ev) };
                self.host_end.set(crate::sys::host_time());
                if rc == CUDA_SUCCESS {
                    self.status.set(CommandBufferStatus::Completed);
                } else {
                    self.status.set(CommandBufferStatus::Error);
                    *self.last_err.borrow_mut() = Some(format!("cuEventSynchronize failed ({rc})"));
                }
            } else {
                self.status.set(CommandBufferStatus::Error);
            }
        }

        pub fn status(&self) -> CommandBufferStatus {
            self.status.get()
        }

        pub fn gpu_time(&self) -> f64 {
            if self.status.get() != CommandBufferStatus::Completed {
                return 0.0;
            }
            if self.inner.make_current().is_err() {
                return 0.0;
            }
            let mut ms = 0.0f32;
            // SAFETY: Both events completed and `ms` is a valid out-pointer.
            let rc = unsafe {
                (self.inner.api.cu_event_elapsed_time)(&raw mut ms, self.start_ev, self.end_ev)
            };
            if rc == CUDA_SUCCESS && ms.is_finite() {
                (f64::from(ms) * 1e-3).max(0.0)
            } else {
                0.0
            }
        }

        pub fn timestamps(&self) -> CommandBufferTimes {
            let gpu_dur = self.gpu_time();
            let end = self.host_end.get();
            CommandBufferTimes {
                kernel_start: self.host_start,
                kernel_end: end,
                gpu_start: (end - gpu_dur).max(0.0),
                gpu_end: end,
            }
        }

        pub fn commit_and_wait(&self) -> Result<()> {
            self.commit();
            self.wait()
        }

        pub fn wait(&self) -> Result<()> {
            self.wait_until_completed();
            match self.status() {
                CommandBufferStatus::Completed => Ok(()),
                status => {
                    let message = self
                        .last_err
                        .borrow()
                        .clone()
                        .unwrap_or_else(|| "CUDA command buffer execution failed".into());
                    Err(Error::CommandBuffer { status, message })
                }
            }
        }
    }

    /// Indexed-slot compute dispatch encoder mapping `[SlotArg; 32]` onto `cuLaunchKernel`.
    pub struct ComputeEncoder {
        stream: CUstream,
        inner: Arc<DeviceInner>,
        pipeline: RefCell<Option<CUfunction>>,
        slots: RefCell<SlotTable>,
        dynamic_smem: Cell<usize>,
        ended: Cell<bool>,
        _not_send_sync: PhantomData<*mut ()>,
    }

    impl core::fmt::Debug for ComputeEncoder {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("ComputeEncoder").field("ended", &self.ended.get()).finish()
        }
    }

    impl Drop for ComputeEncoder {
        fn drop(&mut self) {
            self.end_encoding();
        }
    }

    impl ComputeEncoder {
        pub fn set_pipeline(&self, p: &ComputePipeline) {
            *self.pipeline.borrow_mut() = Some(p.raw_func());
        }

        pub fn set_buffer(&self, index: usize, buf: &Buffer, offset: usize) {
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            let addr = buf.gpu_address().saturating_add(offset as u64);
            let _ = self.slots.borrow_mut().set_buffer_addr(index, addr);
        }

        /// No-op on CUDA: `CUdeviceptr` addresses are natively resident in the context VA space.
        pub fn use_resource(&self, _buf: &Buffer, _write: bool) {}

        pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
            assert!(
                bytes.len() <= MAX_INLINE_BYTES,
                "set_bytes length {} exceeds Metal 4096-byte inline limit",
                bytes.len()
            );
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            let _ = self.slots.borrow_mut().set_bytes(index, bytes);
        }

        pub fn set_value<T: Pod>(&self, index: usize, value: T) {
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            let _ = self.slots.borrow_mut().set_value(index, value);
        }

        pub fn set_threadgroup_memory_length(&self, _index: usize, len: usize) {
            self.dynamic_smem.set(len);
        }

        pub fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
            let Some(func) = *self.pipeline.borrow() else {
                return;
            };
            if groups.width == 0
                || groups.height == 0
                || groups.depth == 0
                || threads_per_group.width == 0
                || threads_per_group.height == 0
                || threads_per_group.depth == 0
            {
                return;
            }
            if self.inner.make_current().is_err() {
                return;
            }
            let mut slots = self.slots.borrow_mut();
            let Ok(mut params) = slots.build_kernel_params() else {
                return;
            };
            let params_ptr = if params.is_empty() {
                core::ptr::null_mut()
            } else {
                params.as_mut_ptr()
            };
            // SAFETY: Context is current; `func` and `self.stream` are live; `params` holds valid
            // pointers into `slots` (which stays borrowed and pinned for the duration of the call).
            let _ = unsafe {
                (self.inner.api.cu_launch_kernel)(
                    func,
                    groups.width as u32,
                    groups.height as u32,
                    groups.depth as u32,
                    threads_per_group.width as u32,
                    threads_per_group.height as u32,
                    threads_per_group.depth as u32,
                    self.dynamic_smem.get() as u32,
                    self.stream,
                    params_ptr,
                    core::ptr::null_mut(),
                )
            };
        }

        pub fn dispatch_threadgroups_indirect(
            &self,
            indirect: &Buffer,
            indirect_offset: usize,
            threads_per_group: MTLSize,
        ) {
            assert!(
                indirect_offset.is_multiple_of(4)
                    && indirect_offset.checked_add(12).is_some_and(|end| end <= indirect.len()),
                "indirect dispatch offset {indirect_offset} out of bounds or unaligned for buffer len {}",
                indirect.len()
            );
            if self.inner.make_current().is_err() {
                return;
            }
            // Synchronize prior stream producers before reading `{grid.x, grid.y, grid.z}` on host.
            // SAFETY: `self.stream` is a live `CUstream`.
            let _ = unsafe { (self.inner.api.cu_stream_synchronize)(self.stream) };
            let mut dims = [0u32; 3];
            if indirect.read(indirect_offset / 4, &mut dims).is_ok() {
                self.dispatch_threadgroups(
                    MTLSize::new(dims[0] as usize, dims[1] as usize, dims[2] as usize),
                    threads_per_group,
                );
            }
        }

        /// No-op on a single in-order `CUstream` (dispatches are strictly serialized by CUDA).
        pub fn memory_barrier_buffers(&self) {}

        pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
            let groups = MTLSize::new(
                threads.width.div_ceil(threads_per_group.width.max(1)),
                threads.height.div_ceil(threads_per_group.height.max(1)),
                threads.depth.div_ceil(threads_per_group.depth.max(1)),
            );
            self.dispatch_threadgroups(groups, threads_per_group);
        }

        pub fn end_encoding(&self) {
            if !self.ended.replace(true) {
                self.slots.borrow_mut().clear();
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use super::graph::{CudaEvent, CudaGraph, CudaGraphExec};
#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use runtime::{CommandBuffer, CommandQueue, ComputeEncoder};
