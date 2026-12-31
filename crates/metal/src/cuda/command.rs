//! CUDA `CommandQueue`, `CommandBuffer`, `ComputeEncoder`, and capture-safe stream reservation.
//!
//! `CUstream` ownership is reference-counted via [`StreamInner`], coordinated by [`StreamGate`]
//! so ordinary submissions, direct DMA copies, event records, and graph launches are strictly
//! excluded while `CaptureMode::ThreadLocal` capture is active, and pre-existing command buffers
//! or encoders fail closed on a stale generation even after capture ends.

pub use super::slot::{InlineSlot, MAX_INLINE_BYTES, MAX_SLOTS, SlotArg, SlotTable};
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) use super::slot::{CommandState, drain_or_leak};

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod encoder;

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
// Linux/Windows CUDA CommandQueue & CommandBuffer

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(super) mod runtime {
    use super::*;
    use crate::CommandBufferStatus;
    use crate::cuda::{
        buffer::{BufferBacking, StreamDrainProof, slot_cap::next_fence_seq},
        capture_state::{
            CaptureNoAllocGuard, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC,
            ERR_CAPTURE_MODE_THREAD_LOCAL, OrdinaryPermit, StreamGate, check_capture_no_alloc,
        },
        compile::ModuleInner,
        device::DeviceInner,
        ffi::{
            CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            CU_STREAM_CAPTURE_STATUS_ACTIVE, CU_STREAM_CAPTURE_STATUS_INVALIDATED,
            CU_STREAM_CAPTURE_STATUS_NONE, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUevent,
            CUfunction, CUgraph, CUstream, check_cuda,
        },
        graph::{CaptureGuard, CudaEvent, GraphRetained},
    };
    use crate::{CommandBufferTimes, Error, Result};
    use core::cell::{Cell, RefCell};
    use core::ffi::c_int;
    use core::marker::PhantomData;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::rc::Rc;
    use std::sync::{Arc, Mutex, PoisonError};

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub(super) enum CommandMode {
        Ordinary { generation: u64 },
        Capture { token: u64 },
    }

    /// Reference-counted `CUstream` owner shared by `CommandQueue`, `CommandBuffer`,
    /// `ComputeEncoder`, `CaptureGuard`, `CudaEvent`, and `CudaGraphExec`.
    pub(crate) struct StreamInner {
        pub stream: CUstream,
        pub device: Arc<DeviceInner>,
        pub gate: Arc<StreamGate>,
        capture_retained: Mutex<Option<GraphRetained>>,
        capture_failed: AtomicBool,
    }

    impl StreamInner {
        pub(crate) fn new(stream: CUstream, device: Arc<DeviceInner>) -> Arc<Self> {
            let gate = StreamGate::new(Arc::clone(&device.admission));
            Arc::new(Self {
                stream,
                device,
                gate,
                capture_retained: Mutex::new(None),
                capture_failed: AtomicBool::new(false),
            })
        }

        pub(crate) fn latch_capture_failed(&self) {
            self.capture_failed.store(true, Ordering::Release);
            self.gate.latch_capture_failed();
        }

        pub(crate) fn is_capture_failed(&self) -> bool {
            self.capture_failed.load(Ordering::Acquire) || self.gate.is_capture_failed()
        }

        pub(crate) fn reset_capture_failed(&self) {
            self.capture_failed.store(false, Ordering::Release);
            self.gate.reset_capture_failed();
        }

        /// Query `CUstreamCaptureStatus` on this stream. Caller must have made `self.device` current.
        pub(super) fn capture_status_current(&self) -> Result<CaptureStatus> {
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

        pub(super) fn retain_capture_module(&self, module: Arc<ModuleInner>) -> Result<()> {
            let mut slot = self.capture_retained.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(retained) = slot.as_mut() {
                retained.try_retain_module(module)?;
            }
            Ok(())
        }

        pub(super) fn retain_capture_buffer(&self, backing: Arc<BufferBacking>) -> Result<()> {
            let mut slot = self.capture_retained.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(retained) = slot.as_mut() {
                if let Some(reg) = backing.registered_inner() {
                    retained.try_retain_registered(reg)?;
                }
                retained.try_retain_buffer(backing)?;
            }
            Ok(())
        }

        pub(crate) fn take_capture_retained(&self) -> GraphRetained {
            self.capture_retained
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .unwrap_or_default()
        }

        /// End capture via `cuStreamEndCapture` and verify stream returned to `CaptureStatus::None`.
        pub(crate) fn end_capture_raw(
            &self,
        ) -> core::result::Result<(CUgraph, bool), (Error, bool)> {
            if let Err(e) = self.device.make_current() {
                return Err((e, false));
            }
            let mut graph: CUgraph = core::ptr::null_mut();
            // SAFETY: Context is current and this thread holds the active capture reservation.
            let rc = unsafe { (self.device.api.cu_stream_end_capture)(self.stream, &raw mut graph) };
            let status_clean = matches!(self.capture_status_current(), Ok(CaptureStatus::None));
            if rc != CUDA_SUCCESS {
                if !graph.is_null() {
                    // SAFETY: Destroy any partial/invalidated graph returned on error.
                    let _ = unsafe { (self.device.api.cu_graph_destroy)(graph) };
                }
                let err = check_cuda(rc, "cuStreamEndCapture")
                    .err()
                    .unwrap_or_else(|| Error::Internal("cuStreamEndCapture failed".into()));
                return Err((err, status_clean));
            }
            if graph.is_null() {
                return Err((Error::ObjectCreation("cuStreamEndCapture"), status_clean));
            }
            Ok((graph, status_clean))
        }

        /// Unwind/early-drop capture abort (zero allocations): unconditionally ends capture and
        /// destroys any returned `CUgraph`. Returns `true` iff stream state is verified `None`.
        pub(crate) fn abort_capture_raw(&self) -> bool {
            if self.device.make_current().is_err() {
                return false;
            }
            let mut graph: CUgraph = core::ptr::null_mut();
            // SAFETY: Context is current; unconditionally end capture on unwind.
            let _ = unsafe { (self.device.api.cu_stream_end_capture)(self.stream, &raw mut graph) };
            if !graph.is_null() {
                // SAFETY: Destroy any returned graph on abort/unwind.
                let _ = unsafe { (self.device.api.cu_graph_destroy)(graph) };
            }
            matches!(self.capture_status_current(), Ok(CaptureStatus::None))
        }
    }

    impl Drop for StreamInner {
        fn drop(&mut self) {
            if !self.stream.is_null() && !self.gate.is_unusable() && self.device.make_current().is_ok() {
                // SAFETY: `self.stream` was created by `cuStreamCreate` and is destroyed once
                // after all holders drop (never destroyed if marked unusable after failed teardown).
                let _ = unsafe { (self.device.api.cu_stream_destroy)(self.stream) };
            }
        }
    }

    // SAFETY: CUDA streams are thread-safe handles coordinated by `StreamGate`.
    unsafe impl Send for StreamInner {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for StreamInner {}

    pub(super) struct RetainedResources {
        pub(super) modules: Vec<Arc<ModuleInner>>,
        pub(super) buffers: Vec<Arc<BufferBacking>>,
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
                // If capture is active on this stream, never sync or reenter the gate on drop:
                // leak owners conservatively rather than deadlocking or violating capture rules.
                let Ok(permit) = self.stream.gate.try_acquire_ordinary() else {
                    return false;
                };
                if self.stream.device.make_current().is_err() {
                    return false;
                }
                // SAFETY: `self.stream.stream` is a live non-capturing `CUstream` under `permit`.
                let stream_rc =
                    unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
                drop(permit);
                if stream_rc == CUDA_SUCCESS {
                    return true;
                }
                // Release `StreamGate` permit strictly before acquiring `ContextAdmission`.
                self.stream.device.try_drop_ctx_synchronize()
            });
        }
    }

    thread_local! {
        static CAPTURE_PREALLOC_CB: RefCell<
            Option<(u64, Rc<CommandState>, Rc<RefCell<RetainedResources>>)>,
        > = const { RefCell::new(None) };
    }

    pub(crate) fn clear_capture_prealloc_cb() {
        CAPTURE_PREALLOC_CB.with(|slot| {
            slot.borrow_mut().take();
        });
    }

    pub(super) struct BoundPipeline {
        pub(super) func: CUfunction,
        pub(super) _module: Arc<ModuleInner>,
        pub(super) param_sizes: Option<Arc<[usize]>>,
        pub(super) max_threads: usize,
        pub(super) static_smem: usize,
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
            Self { stream: StreamInner::new(stream, device) }
        }

        pub(crate) fn clone_handle(&self) -> Self {
            Self { stream: Arc::clone(&self.stream) }
        }

        pub(crate) fn stream_arc(&self) -> Arc<StreamInner> {
            Arc::clone(&self.stream)
        }

        pub(crate) fn stream_id(&self) -> u64 {
            self.stream.gate.stream_id()
        }

        pub(crate) fn device_arc(&self) -> Arc<DeviceInner> {
            Arc::clone(&self.stream.device)
        }

        pub fn belongs_to_device(&self, device: &crate::cuda::device::Device) -> bool {
            Arc::ptr_eq(&self.stream.device, &device.inner)
        }

        pub(crate) fn acquire_ordinary_permit(&self) -> Result<OrdinaryPermit> {
            self.stream.gate.try_acquire_ordinary()
        }

        pub(crate) fn raw_stream_with_permit(&self, _permit: &OrdinaryPermit) -> CUstream {
            self.stream.stream
        }

        pub(crate) fn capture_status_current_with_permit(
            &self,
            _permit: &OrdinaryPermit,
        ) -> Result<CaptureStatus> {
            self.stream.capture_status_current()
        }

        pub(crate) fn create_event_for_transfer(&self) -> Result<CudaEvent> {
            self.stream.device.make_current()?;
            let mut event: CUevent = core::ptr::null_mut();
            // SAFETY: Context is current; `event` is a valid out-pointer.
            let rc = unsafe {
                (self.stream.device.api.cu_event_create)(&raw mut event, CU_EVENT_DISABLE_TIMING)
            };
            check_cuda(rc, "cuEventCreate")?;
            Ok(CudaEvent::from_raw(event, Arc::clone(&self.stream.device)))
        }

        /// Begin exclusive `CaptureMode::ThreadLocal` CUDA stream graph capture.
        ///
        /// Refuses `Global`/`Relaxed` before any driver call, drains previously submitted stream
        /// work, advances the stream generation to invalidate pre-existing encoders, and returns
        /// a `!Send + !Sync` [`CaptureGuard`] that activates `CAPTURE_NO_ALLOC`.
        pub fn begin_capture(&self, mode: CaptureMode) -> Result<CaptureGuard> {
            if mode != CaptureMode::ThreadLocal {
                return Err(Error::Unsupported(ERR_CAPTURE_MODE_THREAD_LOCAL.into()));
            }
            // Preallocate fixed-capacity retention bookkeeping & capture CommandBuffer Rc state
            // strictly before entering capture/CAPTURE_NO_ALLOC (zero heap growth during capture).
            let prealloc_retained = GraphRetained::with_fixed_capacity(128, 1024, 16, 32);
            let prealloc_state = Rc::new(CommandState::new());
            let prealloc_cb_retained =
                Rc::new(RefCell::new(RetainedResources::new(Arc::clone(&self.stream))));
            let reservation = self.stream.gate.begin_capture_reservation(mode, || {
                self.stream.device.make_current()?;
                // SAFETY: All ordinary permits have drained; synchronize prior stream work before capture.
                let rc =
                    unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
                check_cuda(rc, "cuStreamSynchronize")
            })?;

            *self.stream.capture_retained.lock().unwrap_or_else(PoisonError::into_inner) =
                Some(prealloc_retained);
            self.stream.reset_capture_failed();

            if let Err(e) = self.stream.device.make_current() {
                let _ = self.stream.take_capture_retained();
                reservation.release_verified();
                return Err(e);
            }
            // SAFETY: Exclusive stream reservation is held, prior work drained, and mode is ThreadLocal.
            let rc = unsafe {
                (self.stream.device.api.cu_stream_begin_capture)(
                    self.stream.stream,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if let Err(e) = check_cuda(rc, "cuStreamBeginCapture_v2") {
                let _ = self.stream.take_capture_retained();
                reservation.release_verified();
                return Err(e);
            }
            CAPTURE_PREALLOC_CB.with(|slot| {
                *slot.borrow_mut() =
                    Some((self.stream.gate.stream_id(), prealloc_state, prealloc_cb_retained));
            });
            let no_alloc = CaptureNoAllocGuard::enter();
            Ok(CaptureGuard::new(Arc::clone(&self.stream), reservation, no_alloc))
        }

        pub fn command_buffer(&self) -> Result<CommandBuffer> {
            // If this thread owns the active capture reservation on this stream, return a
            // capture-mode CommandBuffer reusing pre-allocated Rc state (zero heap allocations).
            if let Some(token) = self.stream.gate.active_capture_token_for_current_thread() {
                let stream_id = self.stream.gate.stream_id();
                let (state, retained) = CAPTURE_PREALLOC_CB.with(|slot| {
                    let guard = slot.borrow();
                    if let Some((sid, st, ret)) = guard.as_ref()
                        && *sid == stream_id
                        && Rc::strong_count(st) == 1
                    {
                        st.reset_for_capture();
                        return Ok((Rc::clone(st), Rc::clone(ret)));
                    }
                    Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
                })?;
                return Ok(CommandBuffer {
                    stream: Arc::clone(&self.stream),
                    mode: CommandMode::Capture { token },
                    start_ev: core::ptr::null_mut(),
                    end_ev: core::ptr::null_mut(),
                    state,
                    host_start: 0.0,
                    host_end: Cell::new(0.0),
                    retained,
                    _not_send_sync: PhantomData,
                });
            }

            let permit = self.stream.gate.try_acquire_ordinary()?;
            let generation = permit.generation();
            self.stream.device.make_current()?;
            if self.stream.capture_status_current()? != CaptureStatus::None {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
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
            // SAFETY: Both `start_ev` and stream are live CUDA handles under `permit`.
            let rc = unsafe {
                (self.stream.device.api.cu_event_record)(
                    start_ev,
                    self.raw_stream_with_permit(&permit),
                )
            };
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
                mode: CommandMode::Ordinary { generation },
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
            let _ = self.synchronize_with_proof()?;
            Ok(())
        }

        /// Synchronize this stream (`cuStreamSynchronize`) outside `CAPTURE_NO_ALLOC` and mint an
        /// unforgeable C0 [`StreamDrainProof`] whose sequence predates the synchronize call.
        pub fn synchronize_with_proof(&self) -> Result<StreamDrainProof> {
            check_capture_no_alloc()?;
            let permit = self.stream.gate.try_acquire_ordinary()?;
            self.stream.device.make_current()?;
            let drained_before_seq = next_fence_seq();
            // SAFETY: `self.stream.stream` is a live non-capturing `CUstream` under `permit`.
            let rc = unsafe {
                (self.stream.device.api.cu_stream_synchronize)(self.raw_stream_with_permit(&permit))
            };
            check_cuda(rc, "cuStreamSynchronize")?;
            Ok(StreamDrainProof::new(self.stream_id(), drained_before_seq))
        }

        pub fn is_complete(&self) -> Result<bool> {
            let permit = self.stream.gate.try_acquire_ordinary()?;
            self.stream.device.make_current()?;
            // SAFETY: `self.stream.stream` is a live non-capturing `CUstream` under `permit`.
            match unsafe {
                (self.stream.device.api.cu_stream_query)(self.raw_stream_with_permit(&permit))
            } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                rc => check_cuda(rc, "cuStreamQuery").map(|()| false),
            }
        }

        pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
            let permit = self.stream.gate.try_acquire_ordinary()?;
            self.stream.device.make_current()?;
            // SAFETY: Both stream and `event.event` are live handles under `permit`; flags = 0.
            let rc = unsafe {
                (self.stream.device.api.cu_stream_wait_event)(
                    self.raw_stream_with_permit(&permit),
                    event.event,
                    0,
                )
            };
            check_cuda(rc, "cuStreamWaitEvent")
        }

        pub fn capture_status(&self) -> Result<CaptureStatus> {
            self.stream.device.make_current()?;
            self.stream.capture_status_current()
        }
    }

    /// Stream-scoped submission batch matching `metal::CommandBuffer` (`!Send`, `!Sync`).
    pub struct CommandBuffer {
        stream: Arc<StreamInner>,
        mode: CommandMode,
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
            // Capture-mode command buffers own no external events and NEVER sync on drop.
            if matches!(self.mode, CommandMode::Capture { .. }) {
                return;
            }
            if self.stream.device.make_current().is_ok() {
                if !self.state.synced() && !self.retained.borrow().is_empty() {
                    let synced = if let Ok(_permit) = self.stream.gate.try_acquire_ordinary() {
                        if self.state.end_recorded() {
                            // SAFETY: `self.end_ev` was recorded on `self.stream.stream`.
                            unsafe {
                                (self.stream.device.api.cu_event_synchronize)(self.end_ev)
                                    == CUDA_SUCCESS
                            }
                        } else {
                            // SAFETY: Drain uncommitted dispatches on `self.stream.stream`.
                            unsafe {
                                (self.stream.device.api.cu_stream_synchronize)(self.stream.stream)
                                    == CUDA_SUCCESS
                            }
                        }
                    } else {
                        false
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
        pub fn compute_encoder(&self) -> Result<super::encoder::ComputeEncoder> {
            self.state.try_open_encoder()?;
            Ok(super::encoder::ComputeEncoder {
                stream: Arc::clone(&self.stream),
                mode: self.mode,
                pipeline: RefCell::new(None),
                slots: RefCell::new(SlotTable::new()),
                dynamic_smem: Cell::new(0),
                ended: Cell::new(false),
                state: Rc::clone(&self.state),
                retained: Rc::clone(&self.retained),
                _not_send_sync: PhantomData,
            })
        }

        pub fn compute_encoder_concurrent(&self) -> Result<super::encoder::ComputeEncoder> {
            self.compute_encoder()
        }

        pub fn commit(&self) {
            if !self.state.begin_commit() {
                return;
            }
            match self.mode {
                CommandMode::Capture { token } => {
                    // Suppress external `end_ev` recording during capture; verify reservation token.
                    let res = self.stream.gate.verify_capture_token(token).map_err(|e| e.to_string());
                    if res.is_err() || self.state.status() == CommandBufferStatus::Error {
                        self.stream.latch_capture_failed();
                    }
                    self.state.finish_commit(res);
                }
                CommandMode::Ordinary { generation } => {
                    let record_res = match self.stream.gate.try_acquire_ordinary_checked(generation)
                    {
                        Err(e) => Err(e.to_string()),
                        Ok(_permit) => match self.stream.device.make_current() {
                            Err(e) => Err(e.to_string()),
                            Ok(()) => {
                                // SAFETY: `self.end_ev` and stream are live under `_permit`.
                                let rc = unsafe {
                                    (self.stream.device.api.cu_event_record)(
                                        self.end_ev,
                                        self.stream.stream,
                                    )
                                };
                                check_cuda(rc, "cuEventRecord").map_err(|e| e.to_string())
                            }
                        },
                    };
                    self.state.finish_commit(record_res);
                }
            }
        }

        pub fn wait_until_completed(&self) {
            self.state.close_encoding();
            if matches!(self.mode, CommandMode::Capture { .. }) {
                self.stream.latch_capture_failed();
                self.state.latch_error(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into());
                return;
            }
            let sync_res = if self.state.end_recorded() {
                Some(match self.stream.gate.try_acquire_ordinary() {
                    Err(e) => Err(e.to_string()),
                    Ok(_permit) => match self.stream.device.make_current() {
                        Err(e) => Err(e.to_string()),
                        Ok(()) => {
                            // SAFETY: `self.end_ev` was recorded by `commit()` and is live.
                            let rc = unsafe {
                                (self.stream.device.api.cu_event_synchronize)(self.end_ev)
                            };
                            self.host_end.set(crate::sys::host_time());
                            check_cuda(rc, "cuEventSynchronize").map_err(|e| e.to_string())
                        }
                    },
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
            if matches!(self.mode, CommandMode::Capture { .. })
                || self.status() != CommandBufferStatus::Completed
            {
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
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use encoder::{ComputeEncoder, FastCheckedBind};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use super::graph::{CaptureGuard, CudaEvent, CudaGraph, CudaGraphExec};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use runtime::{StreamInner, clear_capture_prealloc_cb};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use runtime::{CommandBuffer, CommandQueue};
