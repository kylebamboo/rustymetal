//! CUDA `CommandQueue`, `CommandBuffer`, `ComputeEncoder`, and shared lifecycle/error state.
//!
//! `CUstream` ownership is reference-counted via [`StreamInner`] so dropping a `CommandQueue`
//! cannot invalidate live `CommandBuffer` or `ComputeEncoder` handles. Bound `Arc<ModuleInner>`
//! and `Arc<BufferBacking>` handles are retained in [`RetainedResources`] (which drains on `Drop`
//! and leaks owners if GPU completion cannot be confirmed), encoding closes on commit/wait/parent-drop
//! via a shared `Rc<CommandState>`, stream graph capture entry (`begin_capture`/`end_capture`) is
//! disabled in Slice C2, and all encoder/commit failures latch onto `CommandState`.

pub use super::slot::{InlineSlot, MAX_INLINE_BYTES, MAX_SLOTS, SlotArg, SlotTable};
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) use super::slot::{CommandState, drain_or_leak};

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

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod runtime {
    use super::*;
    use crate::CommandBufferStatus;
    use core::cell::{Cell, RefCell};
    use std::rc::Rc;
    use crate::cuda::{
        buffer::{Buffer, BufferBacking},
        compile::{ComputePipeline, ModuleInner},
        device::DeviceInner,
        ffi::{
            CU_EVENT_DEFAULT, CU_STREAM_CAPTURE_STATUS_ACTIVE,
            CU_STREAM_CAPTURE_STATUS_INVALIDATED, CU_STREAM_CAPTURE_STATUS_NONE,
            CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUevent, CUfunction, CUstream, check_cuda,
        },
        graph::{CudaEvent, CudaGraph},
    };
    use crate::limits::assert_inline_bytes_len;
    use crate::{CommandBufferTimes, Error, MTLSize, Pod, Result};
    use core::ffi::c_int;
    use core::marker::PhantomData;
    use std::sync::Arc;

    /// Reference-counted `CUstream` owner shared by `CommandQueue`, `CommandBuffer`, and
    /// `ComputeEncoder` so dropping a queue cannot destroy an in-use stream.
    pub(crate) struct StreamInner {
        pub stream: CUstream,
        pub device: Arc<DeviceInner>,
    }

    impl StreamInner {
        /// Query `CUstreamCaptureStatus` on this stream. Caller must have made `self.device` current.
        fn capture_status_current(&self) -> Result<CaptureStatus> {
            let mut status: c_int = CU_STREAM_CAPTURE_STATUS_NONE;
            // SAFETY: `self.stream` is a live `CUstream` and `status` is a valid out-pointer.
            let rc = unsafe { (self.device.api.cu_stream_is_capturing)(self.stream, &raw mut status) };
            check_cuda(rc, "cuStreamIsCapturing")?;
            match status {
                CU_STREAM_CAPTURE_STATUS_NONE => Ok(CaptureStatus::None),
                CU_STREAM_CAPTURE_STATUS_ACTIVE => Ok(CaptureStatus::Active),
                CU_STREAM_CAPTURE_STATUS_INVALIDATED => Ok(CaptureStatus::Invalidated),
                other => Err(Error::Internal(format!("unknown CUstreamCaptureStatus {other}"))),
            }
        }
    }

    impl Drop for StreamInner {
        fn drop(&mut self) {
            if !self.stream.is_null() && self.device.make_current().is_ok() {
                // SAFETY: `self.stream` was created by `cuStreamCreate` and is destroyed once
                // after all `CommandQueue`, `CommandBuffer`, and `ComputeEncoder` holders drop.
                let _ = unsafe { (self.device.api.cu_stream_destroy)(self.stream) };
            }
        }
    }

    // SAFETY: CUDA streams are thread-safe handles; `Arc<DeviceInner>` keeps the context alive.
    unsafe impl Send for StreamInner {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for StreamInner {}

    struct RetainedResources {
        modules: Vec<Arc<ModuleInner>>,
        buffers: Vec<Arc<BufferBacking>>,
        stream: Arc<StreamInner>,
    }

    impl RetainedResources {
        fn new(stream: Arc<StreamInner>) -> Self {
            Self { modules: Vec::new(), buffers: Vec::new(), stream }
        }

        fn is_empty(&self) -> bool {
            self.modules.is_empty() && self.buffers.is_empty()
        }

        fn clear(&mut self) {
            self.modules.clear();
            self.buffers.clear();
        }
    }

    impl Drop for RetainedResources {
        fn drop(&mut self) {
            drain_or_leak(&mut self.modules, &mut self.buffers, || {
                if self.stream.device.make_current().is_err() {
                    return false;
                }
                // SAFETY: `self.stream.stream` is a live `CUstream`. Synchronize before dropping
                // retained modules and buffers so in-flight GPU kernels cannot observe unloaded
                // modules or freed/unregistered buffers even if `ComputeEncoder` outlives `CommandBuffer`.
                let stream_rc =
                    unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
                if stream_rc == CUDA_SUCCESS {
                    return true;
                }
                // SAFETY: Primary context is current; fall back to a context-wide drain if the
                // stream sync failed before deciding whether retained owners can be released.
                let ctx_rc = unsafe { (self.stream.device.api.cu_ctx_synchronize)() };
                ctx_rc == CUDA_SUCCESS
            });
        }
    }

    struct BoundPipeline {
        func: CUfunction,
        _module: Arc<ModuleInner>,
        param_sizes: Option<Arc<[usize]>>,
        max_threads: usize,
        static_smem: usize,
    }

    /// Safe RAII handle to a CUDA stream (`CUstream`), matching `metal::CommandQueue`.
    pub struct CommandQueue {
        stream: Arc<StreamInner>,
    }

    impl core::fmt::Debug for CommandQueue {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("CommandQueue(CUstream)")
        }
    }

    // SAFETY: `Arc<StreamInner>` is `Send + Sync`.
    unsafe impl Send for CommandQueue {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for CommandQueue {}

    impl CommandQueue {
        pub(crate) fn from_raw(stream: CUstream, device: Arc<DeviceInner>) -> Self {
            Self { stream: Arc::new(StreamInner { stream, device }) }
        }

        pub(crate) fn raw_stream(&self) -> CUstream {
            self.stream.stream
        }

        pub fn command_buffer(&self) -> Result<CommandBuffer> {
            self.stream.device.make_current()?;
            if self.stream.capture_status_current()? != CaptureStatus::None {
                return Err(Error::Unsupported(
                    "CUDA graph capture of CommandBuffer is unsupported in this slice".into(),
                ));
            }
            let mut start_ev: CUevent = core::ptr::null_mut();
            let mut end_ev: CUevent = core::ptr::null_mut();
            // SAFETY: Context is current; `start_ev` is a valid out-pointer.
            let rc = unsafe {
                (self.stream.device.api.cu_event_create)(&raw mut start_ev, CU_EVENT_DEFAULT)
            };
            check_cuda(rc, "cuEventCreate")?;
            // SAFETY: Context is current; `end_ev` is a valid out-pointer.
            let rc = unsafe {
                (self.stream.device.api.cu_event_create)(&raw mut end_ev, CU_EVENT_DEFAULT)
            };
            if rc != CUDA_SUCCESS {
                // SAFETY: Clean up `start_ev` on failure.
                let _ = unsafe { (self.stream.device.api.cu_event_destroy)(start_ev) };
                check_cuda(rc, "cuEventCreate")?;
            }
            // SAFETY: Both `start_ev` and `self.stream.stream` are live CUDA handles.
            let rc =
                unsafe { (self.stream.device.api.cu_event_record)(start_ev, self.stream.stream) };
            if rc != CUDA_SUCCESS {
                // SAFETY: Clean up both events on failure.
                unsafe {
                    let _ = (self.stream.device.api.cu_event_destroy)(start_ev);
                    let _ = (self.stream.device.api.cu_event_destroy)(end_ev);
                }
                check_cuda(rc, "cuEventRecord")?;
            }
            Ok(CommandBuffer {
                stream: Arc::clone(&self.stream),
                start_ev,
                end_ev,
                state: Rc::new(CommandState::new()),
                host_start: crate::sys::host_time(),
                host_end: Cell::new(0.0),
                retained: Rc::new(RefCell::new(RetainedResources::new(Arc::clone(&self.stream)))),
                _not_send_sync: PhantomData,
            })
        }

        pub fn synchronize(&self) -> Result<()> {
            self.stream.device.make_current()?;
            // SAFETY: `self.stream.stream` is a live `CUstream`.
            let rc = unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
            check_cuda(rc, "cuStreamSynchronize")
        }

        pub fn is_complete(&self) -> Result<bool> {
            self.stream.device.make_current()?;
            // SAFETY: `self.stream.stream` is a live `CUstream`.
            match unsafe { (self.stream.device.api.cu_stream_query)(self.stream.stream) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                rc => check_cuda(rc, "cuStreamQuery").map(|()| false),
            }
        }

        pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
            self.stream.device.make_current()?;
            // SAFETY: Both `self.stream.stream` and `event.event` are live handles; flags = 0.
            let rc = unsafe {
                (self.stream.device.api.cu_stream_wait_event)(self.stream.stream, event.event, 0)
            };
            check_cuda(rc, "cuStreamWaitEvent")
        }

        pub fn begin_capture(&self, _mode: CaptureMode) -> Result<()> {
            Err(Error::Unsupported(
                "CUDA stream graph capture is unsupported in Slice C2; deferred until graph resource retention lands"
                    .into(),
            ))
        }

        pub fn end_capture(&self) -> Result<CudaGraph> {
            Err(Error::Unsupported(
                "CUDA stream graph capture is unsupported in Slice C2; deferred until graph resource retention lands"
                    .into(),
            ))
        }

        pub fn capture_status(&self) -> Result<CaptureStatus> {
            self.stream.device.make_current()?;
            self.stream.capture_status_current()
        }
    }

    /// Stream-scoped submission batch matching `metal::CommandBuffer` (`!Send`, `!Sync`).
    pub struct CommandBuffer {
        stream: Arc<StreamInner>,
        start_ev: CUevent,
        end_ev: CUevent,
        state: Rc<CommandState>,
        host_start: f64,
        host_end: Cell<f64>,
        retained: Rc<RefCell<RetainedResources>>,
        _not_send_sync: PhantomData<*mut ()>,
    }

    impl core::fmt::Debug for CommandBuffer {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("CommandBuffer").field("status", &self.status()).finish()
        }
    }

    impl Drop for CommandBuffer {
        fn drop(&mut self) {
            self.state.close_encoding();
            if self.stream.device.make_current().is_ok() {
                if !self.state.synced() && !self.retained.borrow().is_empty() {
                    let synced = if self.state.end_recorded() {
                        // SAFETY: `self.end_ev` was recorded on `self.stream.stream`; wait so
                        // retained modules and buffers stay alive until GPU kernels complete.
                        let rc =
                            unsafe { (self.stream.device.api.cu_event_synchronize)(self.end_ev) };
                        rc == CUDA_SUCCESS
                    } else {
                        // SAFETY: Drain uncommitted dispatches on `self.stream.stream` before
                        // releasing retained modules and buffers; non-`CUDA_SUCCESS` leaves
                        // `self.retained` intact for `RetainedResources::drop` fallback/leak.
                        let rc = unsafe {
                            (self.stream.device.api.cu_stream_synchronize)(self.stream.stream)
                        };
                        rc == CUDA_SUCCESS
                    };
                    if synced {
                        self.retained.borrow_mut().clear();
                    }
                }
                if !self.start_ev.is_null() {
                    // SAFETY: `self.start_ev` was created in `command_buffer` and is destroyed once.
                    let _ = unsafe { (self.stream.device.api.cu_event_destroy)(self.start_ev) };
                }
                if !self.end_ev.is_null() {
                    // SAFETY: `self.end_ev` was created in `command_buffer` and is destroyed once.
                    let _ = unsafe { (self.stream.device.api.cu_event_destroy)(self.end_ev) };
                }
            }
        }
    }

    impl CommandBuffer {
        pub fn compute_encoder(&self) -> Result<ComputeEncoder> {
            self.state.try_open_encoder()?;
            Ok(ComputeEncoder {
                stream: Arc::clone(&self.stream),
                pipeline: RefCell::new(None),
                slots: RefCell::new(SlotTable::new()),
                dynamic_smem: Cell::new(0),
                ended: Cell::new(false),
                state: Rc::clone(&self.state),
                retained: Rc::clone(&self.retained),
                _not_send_sync: PhantomData,
            })
        }

        pub fn compute_encoder_concurrent(&self) -> Result<ComputeEncoder> {
            self.compute_encoder()
        }

        pub fn commit(&self) {
            if !self.state.begin_commit() {
                return;
            }
            let record_res = match self.stream.device.make_current() {
                Err(e) => Err(e.to_string()),
                Ok(()) => match self.stream.capture_status_current() {
                    Ok(CaptureStatus::None) => {
                        // SAFETY: `self.end_ev` and `self.stream.stream` are live CUDA handles.
                        let rc = unsafe {
                            (self.stream.device.api.cu_event_record)(
                                self.end_ev,
                                self.stream.stream,
                            )
                        };
                        check_cuda(rc, "cuEventRecord").map_err(|e| e.to_string())
                    }
                    Ok(CaptureStatus::Active | CaptureStatus::Invalidated) => Err(
                        "CUDA graph capture of CommandBuffer is unsupported in this slice".into(),
                    ),
                    Err(e) => Err(e.to_string()),
                },
            };
            self.state.finish_commit(record_res);
        }

        pub fn wait_until_completed(&self) {
            self.state.close_encoding();
            let sync_res = if self.state.end_recorded() {
                Some(match self.stream.device.make_current() {
                    Err(e) => Err(e.to_string()),
                    Ok(()) => {
                        // SAFETY: `self.end_ev` was recorded by `commit()` and is a live `CUevent`.
                        let rc =
                            unsafe { (self.stream.device.api.cu_event_synchronize)(self.end_ev) };
                        self.host_end.set(crate::sys::host_time());
                        check_cuda(rc, "cuEventSynchronize").map_err(|e| e.to_string())
                    }
                })
            } else {
                None
            };
            if self.state.finish_wait(sync_res) {
                self.retained.borrow_mut().clear();
            }
        }

        pub fn status(&self) -> CommandBufferStatus {
            self.state.status()
        }

        pub fn gpu_time(&self) -> f64 {
            if self.status() != CommandBufferStatus::Completed {
                return 0.0;
            }
            if self.stream.device.make_current().is_err() {
                return 0.0;
            }
            let mut ms = 0.0f32;
            // SAFETY: Both events completed and `ms` is a valid out-pointer.
            let rc = unsafe {
                (self.stream.device.api.cu_event_elapsed_time)(
                    &raw mut ms,
                    self.start_ev,
                    self.end_ev,
                )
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
                        .state
                        .error_message()
                        .unwrap_or_else(|| "CUDA command buffer execution failed".into());
                    Err(Error::CommandBuffer { status, message })
                }
            }
        }
    }

    /// Indexed-slot compute dispatch encoder mapping `[SlotArg; 32]` onto `cuLaunchKernel`.
    pub struct ComputeEncoder {
        stream: Arc<StreamInner>,
        pipeline: RefCell<Option<BoundPipeline>>,
        slots: RefCell<SlotTable>,
        dynamic_smem: Cell<usize>,
        ended: Cell<bool>,
        state: Rc<CommandState>,
        retained: Rc<RefCell<RetainedResources>>,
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
        fn is_active(&self) -> bool {
            !self.ended.get() && self.state.encoding_open()
        }

        fn ensure_not_capturing_current(&self) -> core::result::Result<(), String> {
            match self.stream.capture_status_current() {
                Ok(CaptureStatus::None) => Ok(()),
                Ok(CaptureStatus::Active | CaptureStatus::Invalidated) => Err(
                    "CUDA graph capture of ComputeEncoder dispatches is unsupported in this slice"
                        .into(),
                ),
                Err(e) => Err(e.to_string()),
            }
        }

        pub fn set_pipeline(&self, p: &ComputePipeline) {
            // Reset per-dispatch state so multi-node `OpenBatch` reuse cannot leak dynamic shared
            // memory or stale trailing slots from an earlier kernel.
            self.dynamic_smem.set(0);
            self.slots.borrow_mut().clear();
            if !self.is_active() {
                return;
            }
            let module = p.module_arc();
            self.retained.borrow_mut().modules.push(Arc::clone(&module));
            *self.pipeline.borrow_mut() = Some(BoundPipeline {
                func: p.raw_func(),
                _module: module,
                param_sizes: p.param_sizes_arc(),
                max_threads: p.max_total_threads_per_threadgroup(),
                static_smem: p.static_threadgroup_memory_length(),
            });
        }

        pub fn set_buffer(&self, index: usize, buf: &Buffer, offset: usize) {
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            assert!(offset <= buf.len(), "CUDA buffer offset {offset} exceeds buffer len {}", buf.len());
            if !self.is_active() {
                return;
            }
            let Some(addr) = buf.gpu_address().checked_add(offset as u64) else {
                self.state.latch_error(format!(
                    "CUDA buffer address overflow: {:#x} + {offset}",
                    buf.gpu_address()
                ));
                return;
            };
            self.retained.borrow_mut().buffers.push(buf.backing_arc());
            if let Err(e) = self.slots.borrow_mut().set_buffer_addr(index, addr) {
                self.state.latch_error(e.to_string());
            }
        }

        /// Retain `buf` on the parent command buffer (`CUdeviceptr` is already context-resident).
        pub fn use_resource(&self, buf: &Buffer, _write: bool) {
            if self.is_active() {
                self.retained.borrow_mut().buffers.push(buf.backing_arc());
            }
        }

        pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
            assert_inline_bytes_len(bytes.len());
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            if !self.is_active() {
                return;
            }
            if let Err(e) = self.slots.borrow_mut().set_bytes(index, bytes) {
                self.state.latch_error(e.to_string());
            }
        }

        pub fn set_value<T: Pod>(&self, index: usize, value: T) {
            assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
            if !self.is_active() {
                return;
            }
            if let Err(e) = self.slots.borrow_mut().set_value(index, value) {
                self.state.latch_error(e.to_string());
            }
        }

        pub fn set_threadgroup_memory_length(&self, _index: usize, len: usize) {
            if self.is_active() {
                self.dynamic_smem.set(len);
            }
        }

        fn launch_threadgroups_checked(
            &self,
            groups: MTLSize,
            threads_per_group: MTLSize,
        ) -> core::result::Result<(), String> {
            if groups.width == 0
                || groups.height == 0
                || groups.depth == 0
                || threads_per_group.width == 0
                || threads_per_group.height == 0
                || threads_per_group.depth == 0
            {
                return Ok(());
            }
            let pipe_ref = self.pipeline.borrow();
            let Some(bound) = pipe_ref.as_ref() else {
                return Err("CUDA dispatch with no pipeline bound".into());
            };
            let Some(expected_sizes) = bound.param_sizes.as_deref() else {
                return Err(
                    "CUDA driver lacks cuFuncGetParamInfo; refusing unchecked kernel launch".into(),
                );
            };
            let to_u32 = |v: usize, label: &str| -> core::result::Result<u32, String> {
                u32::try_from(v).map_err(|_| {
                    Error::InvalidArgument(format!("CUDA {label} {v} exceeds u32::MAX")).to_string()
                })
            };
            let gx = to_u32(groups.width, "grid.x")?;
            let gy = to_u32(groups.height, "grid.y")?;
            let gz = to_u32(groups.depth, "grid.z")?;
            let bx = to_u32(threads_per_group.width, "block.x")?;
            let by = to_u32(threads_per_group.height, "block.y")?;
            let bz = to_u32(threads_per_group.depth, "block.z")?;
            let smem = to_u32(self.dynamic_smem.get(), "shared_mem_bytes")?;
            let props = &self.stream.device.props;
            let limit = props.max_grid_dim;
            if gx > limit.x || gy > limit.y || gz > limit.z {
                return Err(format!("CUDA grid ({gx}, {gy}, {gz}) exceeds {limit:?}"));
            }
            let limit = props.max_block_dim;
            let threads = (bx as usize).checked_mul(by as usize).and_then(|n| n.checked_mul(bz as usize));
            if bx > limit.x || by > limit.y || bz > limit.z || threads.is_none_or(|n| n > bound.max_threads) {
                return Err(format!("CUDA block ({bx}, {by}, {bz}) exceeds the pipeline/device limit"));
            }
            let shared_limit = props.max_shared_mem_per_block.max(0) as usize;
            if bound.static_smem.checked_add(smem as usize).is_none_or(|n| n > shared_limit) {
                return Err(format!("CUDA shared memory exceeds the device limit of {shared_limit} bytes"));
            }
            self.stream.device.make_current().map_err(|e| e.to_string())?;
            self.ensure_not_capturing_current()?;
            let mut slots = self.slots.borrow_mut();
            let mut params = slots
                .build_kernel_params_checked(expected_sizes)
                .map_err(|e| e.to_string())?;
            let params_ptr = if params.is_empty() {
                core::ptr::null_mut()
            } else {
                params.as_mut_ptr()
            };
            // SAFETY: Context is current and stream is verified not capturing; `bound.func`
            // (module retained in `bound._module` and `self.retained`) and `self.stream.stream`
            // are live; `params` was validated against `cuFuncGetParamInfo` exact parameter count
            // and byte widths and points into `slots` (borrowed across `cuLaunchKernel`).
            let rc = unsafe {
                (self.stream.device.api.cu_launch_kernel)(
                    bound.func,
                    gx,
                    gy,
                    gz,
                    bx,
                    by,
                    bz,
                    smem,
                    self.stream.stream,
                    params_ptr,
                    core::ptr::null_mut(),
                )
            };
            check_cuda(rc, "cuLaunchKernel").map_err(|e| e.to_string())
        }

        pub fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
            self.state.guard_dispatch(
                self.ended.get(),
                "CUDA dispatch called after end_encoding",
                || self.launch_threadgroups_checked(groups, threads_per_group),
            );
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
            self.state.guard_dispatch(
                self.ended.get(),
                "CUDA indirect dispatch called after end_encoding",
                || {
                    self.stream.device.make_current().map_err(|e| e.to_string())?;
                    self.ensure_not_capturing_current()?;
                    self.retained.borrow_mut().buffers.push(indirect.backing_arc());
                    // Synchronize prior stream producers before reading `{grid.x, grid.y, grid.z}` on host.
                    // SAFETY: `self.stream.stream` is a live non-capturing `CUstream`.
                    let rc =
                        unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
                    check_cuda(rc, "cuStreamSynchronize").map_err(|e| e.to_string())?;
                    let mut dims = [0u32; 3];
                    indirect.read(indirect_offset / 4, &mut dims).map_err(|e| e.to_string())?;
                    self.launch_threadgroups_checked(
                        MTLSize::new(dims[0] as usize, dims[1] as usize, dims[2] as usize),
                        threads_per_group,
                    )
                },
            );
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
                *self.pipeline.borrow_mut() = None;
                self.dynamic_smem.set(0);
            }
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use super::graph::{CudaEvent, CudaGraph, CudaGraphExec};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use runtime::{CommandBuffer, CommandQueue, ComputeEncoder};
