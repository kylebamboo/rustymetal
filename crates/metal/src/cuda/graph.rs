//! Safe RAII CUDA synchronization and graph replay handles: `CudaEvent`, `CaptureGuard`,
//! `CudaGraph`, `CudaGraphExec`, and deduplicated `GraphRetained`.

use super::buffer::slot_cap::{EventDrainProof, ERR_SLOT_EVENT_MISMATCH};
use super::buffer::{BufferBacking, PinnedHostBufInner, RegisteredHostMemInner};
use super::capture_state::{
    CaptureNoAllocGuard, GraphExecLifecycle, GraphRetainedCore, StreamCaptureReservation,
    check_capture_no_alloc,
};
use super::command::{CommandQueue, StreamInner};
use super::compile::ModuleInner;
use super::device::DeviceInner;
use super::ffi::{
    CU_EVENT_DISABLE_TIMING, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUevent, CUgraph, CUgraphExec,
    check_cuda,
};
use crate::{Error, Result};
use core::cell::Cell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

static NEXT_EVENT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EVENT_RECORD_GEN: AtomicU64 = AtomicU64::new(1);

struct EventRecordState {
    recorded_stream: Option<Arc<StreamInner>>,
    record_gen: u64,
}

/// Deduplicated owner retention set shared across a captured [`CudaGraph`] and every instantiated
/// [`CudaGraphExec`].
pub(crate) type GraphRetained =
    GraphRetainedCore<ModuleInner, BufferBacking, PinnedHostBufInner, RegisteredHostMemInner>;

/// Safe RAII handle to a CUDA event (`CUevent`) tracking its recorded stream and monotonic
/// recording generation for C0 fence binding and gate coordination.
pub struct CudaEvent {
    id: u64,
    pub(crate) event: CUevent,
    inner: Arc<DeviceInner>,
    record_state: Mutex<EventRecordState>,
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

// SAFETY: CUDA events are thread-safe handles; `recorded_stream` is synchronized via `Mutex`.
unsafe impl Send for CudaEvent {}
// SAFETY: Same as `Send`.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub(crate) fn from_raw(event: CUevent, inner: Arc<DeviceInner>) -> Self {
        let id = NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            event,
            inner,
            record_state: Mutex::new(EventRecordState { recorded_stream: None, record_gen: 0 }),
        }
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn device_arc(&self) -> Arc<DeviceInner> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn with_record_lock<R>(
        &self,
        f: impl FnOnce(u64, Option<u64>) -> Result<R>,
    ) -> Result<R> {
        let st = self.record_state.lock().unwrap_or_else(PoisonError::into_inner);
        let stream_id = st.recorded_stream.as_ref().map(|s| s.gate.stream_id());
        f(st.record_gen, stream_id)
    }

    pub(crate) fn record_under_lock<T>(
        &self,
        stream: Arc<StreamInner>,
        record_fn: impl FnOnce() -> Result<T>,
    ) -> Result<(u64, T)> {
        let mut st = self.record_state.lock().unwrap_or_else(PoisonError::into_inner);
        let val = record_fn()?;
        let rec_gen = NEXT_EVENT_RECORD_GEN.fetch_add(1, Ordering::SeqCst);
        st.recorded_stream = Some(stream);
        st.record_gen = rec_gen;
        Ok((rec_gen, val))
    }

    pub fn record(&self, queue: &CommandQueue) -> Result<()> {
        let permit = queue.acquire_ordinary_permit()?;
        self.inner.make_current()?;
        let raw_stream = queue.raw_stream_with_permit(&permit);
        let _ = self.record_under_lock(queue.stream_arc(), || {
            // SAFETY: `self.event` and stream are live CUDA handles under `permit`.
            let rc = unsafe { (self.inner.api.cu_event_record)(self.event, raw_stream) };
            check_cuda(rc, "cuEventRecord")
        })?;
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        check_capture_no_alloc()?;
        let stream = self
            .record_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recorded_stream
            .clone();
        let _permit = match stream {
            Some(s) => Some(s.gate.try_acquire_ordinary()?),
            None => None,
        };
        self.inner.make_current()?;
        // SAFETY: `self.event` is a live `CUevent` and any recorded stream is non-capturing.
        let rc = unsafe { (self.inner.api.cu_event_synchronize)(self.event) };
        check_cuda(rc, "cuEventSynchronize")
    }

    /// Synchronize this event and mint an unforgeable C0 [`EventDrainProof`] bound to the exact
    /// recording generation observed before and after `cuEventSynchronize`.
    pub fn synchronize_with_proof(&self) -> Result<EventDrainProof> {
        check_capture_no_alloc()?;
        let (stream, gen_before) = {
            let st = self.record_state.lock().unwrap_or_else(PoisonError::into_inner);
            (st.recorded_stream.clone(), st.record_gen)
        };
        if gen_before == 0 {
            return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
        }
        let _permit = match stream {
            Some(s) => Some(s.gate.try_acquire_ordinary()?),
            None => None,
        };
        self.inner.make_current()?;
        // SAFETY: `self.event` is a live `CUevent` and any recorded stream is non-capturing.
        let rc = unsafe { (self.inner.api.cu_event_synchronize)(self.event) };
        check_cuda(rc, "cuEventSynchronize")?;
        let gen_after = self.record_state.lock().unwrap_or_else(PoisonError::into_inner).record_gen;
        if gen_after != gen_before {
            return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
        }
        Ok(EventDrainProof::new(self.id, gen_before))
    }

    pub fn is_complete(&self) -> Result<bool> {
        let stream = self
            .record_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recorded_stream
            .clone();
        let _permit = match stream {
            Some(s) => Some(s.gate.try_acquire_ordinary()?),
            None => None,
        };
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

/// `!Send + !Sync` RAII guard owning an active `CaptureMode::ThreadLocal` stream capture.
///
/// Dropping before [`Self::end_capture`] (including on panic unwind) unconditionally ends capture
/// and destroys any returned `CUgraph`, releasing a verified stream reservation or marking the
/// stream unusable and leaking retained owners if teardown cannot be confirmed.
pub struct CaptureGuard {
    stream: Arc<StreamInner>,
    reservation: Option<StreamCaptureReservation>,
    _no_alloc: CaptureNoAllocGuard,
    active: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl core::fmt::Debug for CaptureGuard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CaptureGuard").field("active", &self.active).finish()
    }
}

impl CaptureGuard {
    pub(crate) fn new(
        stream: Arc<StreamInner>,
        reservation: StreamCaptureReservation,
        no_alloc: CaptureNoAllocGuard,
    ) -> Self {
        Self {
            stream,
            reservation: Some(reservation),
            _no_alloc: no_alloc,
            active: true,
            _not_send_sync: PhantomData,
        }
    }

    /// End stream capture and return a [`CudaGraph`] sealing all deduplicated retained owners.
    pub fn end_capture(mut self) -> Result<CudaGraph> {
        self.active = false;
        super::command::clear_capture_prealloc_cb();
        let reservation = self.reservation.take().ok_or_else(|| {
            Error::Internal("CaptureGuard reservation already consumed".into())
        })?;
        let capture_failed = self.stream.is_capture_failed();
        let retained = self.stream.take_capture_retained();
        let stream = &self.stream;
        let (graph, retained) = super::slot::finish_capture_reservation(
            reservation,
            capture_failed,
            retained,
            || stream.end_capture_raw(),
            |graph| {
                if !graph.is_null() && stream.device.make_current().is_ok() {
                    // SAFETY: `graph` was just returned by `cuStreamEndCapture` and must be
                    // destroyed because capture failed or teardown state is unconfirmed.
                    let _ = unsafe { (stream.device.api.cu_graph_destroy)(graph) };
                }
            },
        )?;
        Ok(CudaGraph::from_raw_with_retained(
            graph,
            Arc::clone(&self.stream.device),
            retained.seal(),
        ))
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        super::command::clear_capture_prealloc_cb();
        let retained = self.stream.take_capture_retained();
        // Zero allocations in unwind body: unconditionally call `cuStreamEndCapture` and destroy
        // any returned graph even if invalidated or returning an error.
        let verified_clean = self.stream.abort_capture_raw();
        if let Some(reservation) = self.reservation.take() {
            if verified_clean {
                reservation.release_verified();
            } else {
                reservation.mark_unusable();
                core::mem::forget(retained);
            }
        } else if !verified_clean {
            core::mem::forget(retained);
        }
    }
}

/// Safe RAII handle to a CUDA graph (`CUgraph`), destroyed via `cuGraphDestroy`.
pub struct CudaGraph {
    graph: CUgraph,
    inner: Arc<DeviceInner>,
    retained: Arc<GraphRetained>,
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
        Self::from_raw_with_retained(graph, inner, GraphRetained::new().seal())
    }

    pub(crate) fn from_raw_with_retained(
        graph: CUgraph,
        inner: Arc<DeviceInner>,
        retained: Arc<GraphRetained>,
    ) -> Self {
        Self { graph, inner, retained, _not_sync: PhantomData }
    }

    pub fn retained_counts(&self) -> (usize, usize, usize, usize) {
        self.retained.counts()
    }

    pub fn instantiate(&self) -> Result<CudaGraphExec> {
        self.inner.make_current()?;
        let mut launch_ev: CUevent = core::ptr::null_mut();
        // SAFETY: Context is current; precreate `last_launch_event` before instantiating exec.
        let ev_rc = unsafe {
            (self.inner.api.cu_event_create)(&raw mut launch_ev, CU_EVENT_DISABLE_TIMING)
        };
        check_cuda(ev_rc, "cuEventCreate")?;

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
            // SAFETY: Clean up precreated event on unsupported driver.
            let _ = unsafe { (self.inner.api.cu_event_destroy)(launch_ev) };
            return Err(Error::Unsupported("CUDA driver lacks cuGraphInstantiate".into()));
        };
        if rc != CUDA_SUCCESS {
            // SAFETY: Clean up precreated event on instantiate failure.
            let _ = unsafe { (self.inner.api.cu_event_destroy)(launch_ev) };
            check_cuda(rc, "cuGraphInstantiate")?;
        }
        Ok(CudaGraphExec {
            exec,
            inner: Arc::clone(&self.inner),
            retained: Some(Arc::clone(&self.retained)),
            last_launch_event: launch_ev,
            last_launch_stream: Mutex::new(None),
            lifecycle: Mutex::new(GraphExecLifecycle::new()),
            _not_sync: PhantomData,
        })
    }
}

/// Safe RAII handle to an instantiated executable CUDA graph (`CUgraphExec`).
///
/// Shares `Arc<GraphRetained>` with its source graph and drains `last_launch_event` (fallback
/// stream -> context) before `cuGraphExecDestroy`, applying `drain_or_leak` on sync failure.
pub struct CudaGraphExec {
    exec: CUgraphExec,
    inner: Arc<DeviceInner>,
    retained: Option<Arc<GraphRetained>>,
    last_launch_event: CUevent,
    last_launch_stream: Mutex<Option<Arc<StreamInner>>>,
    lifecycle: Mutex<GraphExecLifecycle>,
    _not_sync: PhantomData<Cell<()>>,
}

impl core::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaGraphExec(..)")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        let retained = self.retained.take();
        let stream = self.last_launch_stream.lock().unwrap_or_else(PoisonError::into_inner).take();
        let mut lc = self.lifecycle.lock().unwrap_or_else(PoisonError::into_inner);
        let ctx_ok = self.inner.make_current().is_ok();
        let ev = self.last_launch_event;
        let exec = self.exec;
        let api = self.inner.api;

        // Keep stream + device + retained alive together if drain fails.
        let gate = stream.as_ref().map(|s| &s.gate);
        let raw_stream = stream.as_ref().map(|s| s.stream);
        let owners = (retained, stream.clone(), Arc::clone(&self.inner));
        let drained = super::slot::drop_graph_exec_handles(
            &mut lc,
            ctx_ok,
            gate,
            exec,
            ev,
            Some(owners),
            |event| {
                // SAFETY: `event` was recorded on `s.stream`, context is current, and `_permit`
                // proves `s` is not actively capturing.
                unsafe { (api.cu_event_synchronize)(event) == CUDA_SUCCESS }
            },
            || {
                let Some(raw) = raw_stream else {
                    return false;
                };
                // SAFETY: `raw` is a live non-capturing `CUstream` under `_permit`.
                unsafe { (api.cu_stream_synchronize)(raw) == CUDA_SUCCESS }
            },
            || {
                // Final fallback to context-wide synchronize gated on ContextAdmission
                // (`_permit` from `sync_event` / `sync_stream` is already dropped).
                self.inner.try_drop_ctx_synchronize()
            },
            |handle| {
                // SAFETY: Destroy exec only after confirmed drain.
                let _ = unsafe { (api.cu_graph_exec_destroy)(handle) };
            },
            |event| {
                // SAFETY: Destroy precreated launch event only after confirmed drain.
                let _ = unsafe { (api.cu_event_destroy)(event) };
            },
        );
        self.exec = core::ptr::null_mut();
        self.last_launch_event = core::ptr::null_mut();
        let _ = drained;
    }
}

// SAFETY: Exclusive ownership of `CUgraphExec` may be moved across threads (not `Sync`).
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, queue: &CommandQueue) -> Result<()> {
        if !Arc::ptr_eq(&queue.device_arc(), &self.inner) {
            return Err(Error::InvalidArgument(
                "cuda_graph: CudaGraphExec launched on a stream from a different CUDA device/context".into(),
            ));
        }
        let permit = queue.acquire_ordinary_permit()?;
        self.inner.make_current()?;
        // Lock single-stream affinity BEFORE mutating lifecycle or `last_launch_stream` so a
        // rejected/failed launch on a second stream can never overwrite an in-flight first stream.
        let target_stream = queue.stream_arc();
        {
            let mut bound_stream =
                self.last_launch_stream.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(prev) = bound_stream.as_ref()
                && !Arc::ptr_eq(prev, &target_stream)
            {
                return Err(Error::InvalidArgument(
                    "cuda_graph: CudaGraphExec is bound to a single stream; multi-stream launch is unsupported".into(),
                ));
            }
            let mut lc = self.lifecycle.lock().unwrap_or_else(PoisonError::into_inner);
            lc.check_and_prepare_launch(queue.stream_id())?;
            if bound_stream.is_none() {
                *bound_stream = Some(target_stream);
            }
        }
        let raw_stream = queue.raw_stream_with_permit(&permit);
        // SAFETY: `self.exec` and `raw_stream` are live handles on `self.inner.ctx` under `permit`.
        let launch_rc = unsafe { (self.inner.api.cu_graph_launch)(self.exec, raw_stream) };
        if launch_rc != CUDA_SUCCESS {
            let mut lc = self.lifecycle.lock().unwrap_or_else(PoisonError::into_inner);
            lc.record_launch_outcome(false, false);
            return check_cuda(launch_rc, "cuGraphLaunch");
        }
        // SAFETY: `self.last_launch_event` and `raw_stream` are live under `permit`.
        let rec_rc = unsafe { (self.inner.api.cu_event_record)(self.last_launch_event, raw_stream) };
        {
            let mut lc = self.lifecycle.lock().unwrap_or_else(PoisonError::into_inner);
            lc.record_launch_outcome(true, rec_rc == CUDA_SUCCESS);
        }
        check_cuda(rec_rc, "cuEventRecord")
    }
}
