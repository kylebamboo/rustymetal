//! Safe RAII CUDA synchronization and graph replay handles: `CudaEvent`, `CudaGraph`, `CudaGraphExec`.

use super::command::CommandQueue;
use super::device::DeviceInner;
use super::ffi::{
    CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUevent, CUgraph, CUgraphExec, check_cuda,
};
use crate::{Error, Result};
use core::cell::Cell;
use core::marker::PhantomData;
use std::sync::Arc;

/// Safe RAII handle to a CUDA event (`CUevent`).
pub struct CudaEvent {
    pub(crate) event: CUevent,
    inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaEvent(..)")
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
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
    pub(crate) fn from_raw(event: CUevent, inner: Arc<DeviceInner>) -> Self {
        Self { event, inner }
    }

    pub fn record(&self, queue: &CommandQueue) -> Result<()> {
        self.inner.make_current()?;
        // SAFETY: `self.event` and `queue.raw_stream()` are live CUDA handles.
        let rc = unsafe { (self.inner.api.cu_event_record)(self.event, queue.raw_stream()) };
        check_cuda(rc, "cuEventRecord")
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.make_current()?;
        // SAFETY: `self.event` is a live `CUevent`.
        let rc = unsafe { (self.inner.api.cu_event_synchronize)(self.event) };
        check_cuda(rc, "cuEventSynchronize")
    }

    pub fn is_complete(&self) -> Result<bool> {
        self.inner.make_current()?;
        // SAFETY: `self.event` is a live `CUevent`.
        match unsafe { (self.inner.api.cu_event_query)(self.event) } {
            CUDA_SUCCESS => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            rc => check_cuda(rc, "cuEventQuery").map(|()| false),
        }
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        self.inner.make_current()?;
        let mut ms = 0.0f32;
        // SAFETY: Both events are live and `ms` is a valid out-pointer.
        let rc = unsafe { (self.inner.api.cu_event_elapsed_time)(&raw mut ms, self.event, end.event) };
        check_cuda(rc, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

/// Safe RAII handle to a CUDA graph (`CUgraph`), destroyed via `cuGraphDestroy`.
pub struct CudaGraph {
    graph: CUgraph,
    inner: Arc<DeviceInner>,
    _not_sync: PhantomData<Cell<()>>,
}

impl core::fmt::Debug for CudaGraph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaGraph(..)")
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.graph.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.graph` was created by `cuGraphCreate` or `cuStreamEndCapture`.
            let _ = unsafe { (self.inner.api.cu_graph_destroy)(self.graph) };
        }
    }
}

// SAFETY: Exclusive ownership of a `CUgraph` may be transferred across threads (not `Sync`).
unsafe impl Send for CudaGraph {}

impl CudaGraph {
    pub(crate) fn from_raw(graph: CUgraph, inner: Arc<DeviceInner>) -> Self {
        Self { graph, inner, _not_sync: PhantomData }
    }

    pub fn instantiate(&self) -> Result<CudaGraphExec> {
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
}

/// Safe RAII handle to an instantiated executable CUDA graph (`CUgraphExec`).
pub struct CudaGraphExec {
    exec: CUgraphExec,
    inner: Arc<DeviceInner>,
    _not_sync: PhantomData<Cell<()>>,
}

impl core::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaGraphExec(..)")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() && self.inner.make_current().is_ok() {
            // SAFETY: `self.exec` was created by `cuGraphInstantiate*` and is destroyed once.
            let _ = unsafe { (self.inner.api.cu_graph_exec_destroy)(self.exec) };
        }
    }
}

// SAFETY: Exclusive ownership of `CUgraphExec` may be moved across threads (not `Sync`).
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, queue: &CommandQueue) -> Result<()> {
        self.inner.make_current()?;
        // SAFETY: `self.exec` and `queue.raw_stream()` are live handles on `self.inner.ctx`.
        let rc = unsafe { (self.inner.api.cu_graph_launch)(self.exec, queue.raw_stream()) };
        check_cuda(rc, "cuGraphLaunch")
    }
}
