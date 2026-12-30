//! Safe RAII CUDA execution handles: streams, events, modules, functions, and graphs.

use super::ffi::Dim3;
use super::{CaptureMode, CaptureStatus, DeviceInner, KernelArgs};
use crate::{Error, Result, SpillFlags};
use std::sync::Arc;

#[cfg(target_os = "linux")]
use super::ffi::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_CAPTURE_MODE_RELAXED,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_STATUS_ACTIVE,
    CU_STREAM_CAPTURE_STATUS_INVALIDATED, CU_STREAM_CAPTURE_STATUS_NONE, CUDA_ERROR_NOT_FOUND,
    CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CUstream, check_cuda,
};
#[cfg(target_os = "linux")]
use core::ffi::c_int;
#[cfg(target_os = "linux")]
use core::marker::PhantomData;
#[cfg(target_os = "linux")]
use std::ffi::CString;

// ---------------------------------------------------------------------------------------
// CudaStream

/// Safe RAII handle to a CUDA stream (`CUstream`).
pub struct CudaStream {
    #[cfg(target_os = "linux")]
    stream: CUstream,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaStream(..)")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.stream.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.stream` was created by `cuStreamCreate` and is destroyed once.
            let _ = unsafe { (self.inner.api.cu_stream_destroy)(self.stream) };
        }
    }
}

// SAFETY: CUDA streams are thread-safe handles in the CUDA Driver API.
unsafe impl Send for CudaStream {}
// SAFETY: Same as `Send`.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_raw(stream: CUstream, inner: Arc<DeviceInner>) -> Self {
        Self { stream, inner }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn raw(&self) -> CUstream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.stream` is a live `CUstream` on `self.inner.ctx`.
            check_cuda(
                unsafe { (self.inner.api.cu_stream_synchronize)(self.stream) },
                "cuStreamSynchronize",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn is_complete(&self) -> Result<bool> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.stream` is a live `CUstream`.
            match unsafe { (self.inner.api.cu_stream_query)(self.stream) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                rc => check_cuda(rc, "cuStreamQuery").map(|()| false),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Both `self.stream` and `event.event` are live handles; flags must be 0.
            check_cuda(
                unsafe { (self.inner.api.cu_stream_wait_event)(self.stream, event.event, 0) },
                "cuStreamWaitEvent",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = event;
            Err(Error::NoDevice)
        }
    }

    /// Launch `func` on this stream with grid/block dimensions, dynamic shared memory, and safe [`KernelArgs`].
    pub fn launch(
        &self,
        func: &CudaFunction,
        grid: Dim3,
        block: Dim3,
        shared_mem_bytes: u32,
        args: &mut KernelArgs,
    ) -> Result<()> {
        if grid.x == 0 || grid.y == 0 || grid.z == 0 || block.x == 0 || block.y == 0 || block.z == 0 {
            return Err(Error::InvalidArgument(format!(
                "zero grid/block dimension in CUDA launch: grid={grid:?}, block={block:?}"
            )));
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut ptrs = args.as_param_ptrs();
            let params_ptr = if ptrs.is_empty() { core::ptr::null_mut() } else { ptrs.as_mut_ptr() };
            // SAFETY: Context is current; `func.func` and `self.stream` are live; `ptrs` remains
            // valid for the duration of `cuLaunchKernel` and points to initialized parameter slots.
            check_cuda(
                unsafe {
                    (self.inner.api.cu_launch_kernel)(
                        func.func,
                        grid.x,
                        grid.y,
                        grid.z,
                        block.x,
                        block.y,
                        block.z,
                        shared_mem_bytes,
                        self.stream,
                        params_ptr,
                        core::ptr::null_mut(),
                    )
                },
                "cuLaunchKernel",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (func, shared_mem_bytes, args);
            Err(Error::NoDevice)
        }
    }

    /// Begin CUDA stream graph capture (`cuStreamBeginCapture_v2`).
    pub fn begin_capture(&self, mode: CaptureMode) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let raw_mode = match mode {
                CaptureMode::Global => CU_STREAM_CAPTURE_MODE_GLOBAL,
                CaptureMode::ThreadLocal => CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                CaptureMode::Relaxed => CU_STREAM_CAPTURE_MODE_RELAXED,
            };
            // SAFETY: `self.stream` is a live non-null stream and `raw_mode` is a valid enum value.
            check_cuda(
                unsafe { (self.inner.api.cu_stream_begin_capture)(self.stream, raw_mode) },
                "cuStreamBeginCapture_v2",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = mode;
            Err(Error::NoDevice)
        }
    }

    /// End CUDA stream graph capture (`cuStreamEndCapture`) and return the captured [`CudaGraph`].
    pub fn end_capture(&self) -> Result<CudaGraph> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut graph: CUgraph = core::ptr::null_mut();
            // SAFETY: `self.stream` is a live capturing stream and `graph` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_stream_end_capture)(self.stream, &raw mut graph) };
            check_cuda(rc, "cuStreamEndCapture")?;
            Ok(CudaGraph::from_raw(graph, Arc::clone(&self.inner)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Query whether this stream is currently capturing a graph (`cuStreamIsCapturing`).
    pub fn capture_status(&self) -> Result<CaptureStatus> {
        #[cfg(target_os = "linux")]
        {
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
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }
}

// ---------------------------------------------------------------------------------------
// CudaEvent

/// Safe RAII handle to a CUDA event (`CUevent`).
pub struct CudaEvent {
    #[cfg(target_os = "linux")]
    event: CUevent,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaEvent(..)")
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.event.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.event` was created by `cuEventCreate` and is destroyed once.
            let _ = unsafe { (self.inner.api.cu_event_destroy)(self.event) };
        }
    }
}

// SAFETY: CUDA events are thread-safe handles in the CUDA Driver API.
unsafe impl Send for CudaEvent {}
// SAFETY: Same as `Send`.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_raw(event: CUevent, inner: Arc<DeviceInner>) -> Self {
        Self { event, inner }
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.event` and `stream.stream` are live CUDA handles.
            check_cuda(
                unsafe { (self.inner.api.cu_event_record)(self.event, stream.stream) },
                "cuEventRecord",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.event` is a live `CUevent`.
            check_cuda(
                unsafe { (self.inner.api.cu_event_synchronize)(self.event) },
                "cuEventSynchronize",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn is_complete(&self) -> Result<bool> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.event` is a live `CUevent`.
            match unsafe { (self.inner.api.cu_event_query)(self.event) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                rc => check_cuda(rc, "cuEventQuery").map(|()| false),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Elapsed time in milliseconds between `self` (start) and `end` (`cuEventElapsedTime`).
    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut ms = 0.0f32;
            // SAFETY: Both events are live and `ms` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_event_elapsed_time)(&raw mut ms, self.event, end.event) };
            check_cuda(rc, "cuEventElapsedTime")?;
            Ok(ms)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = end;
            Err(Error::NoDevice)
        }
    }
}

// ---------------------------------------------------------------------------------------
// CudaModule & CudaFunction

#[cfg(target_os = "linux")]
pub(crate) struct ModuleInner {
    pub module: CUmodule,
    pub device: Arc<DeviceInner>,
}

#[cfg(target_os = "linux")]
impl Drop for ModuleInner {
    fn drop(&mut self) {
        if !self.module.is_null() && self.device.make_current().is_ok() {
            // SAFETY: `self.module` was loaded via `cuModuleLoadDataEx` and is unloaded once.
            let _ = unsafe { (self.device.api.cu_module_unload)(self.module) };
        }
    }
}

#[cfg(target_os = "linux")]
// SAFETY: `CUmodule` is immutable after load; `ModuleInner` keeps its context alive via `Arc`.
unsafe impl Send for ModuleInner {}
#[cfg(target_os = "linux")]
// SAFETY: Same as `Send`.
unsafe impl Sync for ModuleInner {}

#[cfg(not(target_os = "linux"))]
pub(crate) struct ModuleInner {
    _device: Arc<DeviceInner>,
}

/// Safe RAII handle to a loaded CUDA module (`CUmodule`).
pub struct CudaModule {
    inner: Arc<ModuleInner>,
}

impl core::fmt::Debug for CudaModule {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaModule(..)")
    }
}

impl CudaModule {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_inner(inner: Arc<ModuleInner>) -> Self {
        Self { inner }
    }

    /// Look up a kernel entry point by symbol name (`cuModuleGetFunction`).
    pub fn function(&self, name: &str) -> Result<CudaFunction> {
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(Error::InvalidArgument(format!("invalid CUDA kernel function name: {name:?}")));
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.device.make_current()?;
            let c_name = CString::new(name)
                .map_err(|_| Error::InvalidArgument("function name contains NUL".into()))?;
            let mut func: CUfunction = core::ptr::null_mut();
            // SAFETY: `self.inner.module` is live and `c_name` is a valid NUL-terminated string.
            let rc = unsafe {
                (self.inner.device.api.cu_module_get_function)(
                    &raw mut func,
                    self.inner.module,
                    c_name.as_ptr(),
                )
            };
            if rc == CUDA_ERROR_NOT_FOUND {
                return Err(Error::FunctionNotFound(name.to_string()));
            }
            check_cuda(rc, "cuModuleGetFunction")?;
            Ok(CudaFunction { func, name: name.to_string(), _module: Arc::clone(&self.inner) })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = &self.inner;
            Err(Error::NoDevice)
        }
    }
}

/// Safe handle to a kernel function (`CUfunction`), retaining its parent [`CudaModule`].
pub struct CudaFunction {
    #[cfg(target_os = "linux")]
    func: CUfunction,
    name: String,
    _module: Arc<ModuleInner>,
}

impl core::fmt::Debug for CudaFunction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaFunction").field("name", &self.name).finish()
    }
}

// SAFETY: `CUfunction` is immutable and kept valid by `Arc<ModuleInner>`.
unsafe impl Send for CudaFunction {}
// SAFETY: Same as `Send`.
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    #[cfg(target_os = "linux")]
    fn get_attr(&self, attr: c_int) -> Result<usize> {
        self._module.device.make_current()?;
        let mut val: c_int = 0;
        // SAFETY: `self.func` is live (parent module retained) and `val` is a valid out-pointer.
        let rc = unsafe { (self._module.device.api.cu_func_get_attribute)(&raw mut val, attr, self.func) };
        check_cuda(rc, "cuFuncGetAttribute")?;
        Ok(val.max(0) as usize)
    }

    pub fn max_threads_per_block(&self) -> Result<usize> {
        #[cfg(target_os = "linux")]
        {
            self.get_attr(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn static_shared_mem_bytes(&self) -> Result<usize> {
        #[cfg(target_os = "linux")]
        {
            self.get_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn local_mem_bytes(&self) -> Result<usize> {
        #[cfg(target_os = "linux")]
        {
            self.get_attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn num_regs(&self) -> Result<usize> {
        #[cfg(target_os = "linux")]
        {
            self.get_attr(CU_FUNC_ATTRIBUTE_NUM_REGS)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Report register-spill telemetry mapped to [`SpillFlags`] (`local_mem_bytes() > 0`).
    pub fn spill_flags(&self) -> Result<SpillFlags> {
        Ok(SpillFlags {
            register_spill: self.local_mem_bytes()? > 0,
            thread_invariant_register_spill: false,
        })
    }
}

// ---------------------------------------------------------------------------------------
// CudaGraph & CudaGraphExec

/// Safe RAII handle to a CUDA graph (`CUgraph`), destroyed via `cuGraphDestroy` on drop.
pub struct CudaGraph {
    #[cfg(target_os = "linux")]
    graph: CUgraph,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(target_os = "linux")]
    _not_sync: PhantomData<core::cell::Cell<()>>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaGraph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaGraph(..)")
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.graph.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.graph` was created by `cuGraphCreate` or `cuStreamEndCapture`.
            let _ = unsafe { (self.inner.api.cu_graph_destroy)(self.graph) };
        }
    }
}

// SAFETY: Exclusive ownership of a `CUgraph` may be transferred across threads (not `Sync`).
unsafe impl Send for CudaGraph {}

impl CudaGraph {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_raw(graph: CUgraph, inner: Arc<DeviceInner>) -> Self {
        Self { graph, inner, _not_sync: PhantomData }
    }

    /// Instantiate this graph into an executable [`CudaGraphExec`].
    pub fn instantiate(&self) -> Result<CudaGraphExec> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut exec: CUgraphExec = core::ptr::null_mut();
            let rc = if let Some(inst) = self.inner.api.cu_graph_instantiate_with_flags {
                // SAFETY: `self.graph` is live and `exec` is a valid out-pointer; flags = 0.
                unsafe { inst(&raw mut exec, self.graph, 0) }
            } else if let Some(inst_v2) = self.inner.api.cu_graph_instantiate_v2 {
                // SAFETY: `self.graph` is live; null optional error-node and log buffers.
                unsafe {
                    inst_v2(&raw mut exec, self.graph, core::ptr::null_mut(), core::ptr::null_mut(), 0)
                }
            } else {
                return Err(Error::Unsupported("CUDA driver lacks cuGraphInstantiate".into()));
            };
            check_cuda(rc, "cuGraphInstantiate")?;
            Ok(CudaGraphExec { exec, inner: Arc::clone(&self.inner), _not_sync: PhantomData })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }
}

/// Safe RAII handle to an instantiated executable CUDA graph (`CUgraphExec`).
pub struct CudaGraphExec {
    #[cfg(target_os = "linux")]
    exec: CUgraphExec,
    #[cfg(target_os = "linux")]
    inner: Arc<DeviceInner>,
    #[cfg(target_os = "linux")]
    _not_sync: PhantomData<core::cell::Cell<()>>,
    #[cfg(not(target_os = "linux"))]
    _inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaGraphExec(..)")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.exec.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.exec` was created by `cuGraphInstantiate*` and is destroyed once.
            let _ = unsafe { (self.inner.api.cu_graph_exec_destroy)(self.exec) };
        }
    }
}

// SAFETY: Exclusive ownership of `CUgraphExec` may be moved across threads (not `Sync`).
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    /// Launch this executable graph onto `stream` (`cuGraphLaunch`).
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: `self.exec` and `stream.stream` are live handles on `self.inner.ctx`.
            check_cuda(
                unsafe { (self.inner.api.cu_graph_launch)(self.exec, stream.stream) },
                "cuGraphLaunch",
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = stream;
            Err(Error::NoDevice)
        }
    }
}
