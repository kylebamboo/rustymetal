//! Cross-platform CUDA graph capture reservation, `CAPTURE_NO_ALLOC` TLS guard,
//! non-recyclable/poisoned buffer flags, deduplicated `GraphRetainedCore`, `GraphExecLifecycle`,
//! and 2-slot `StepControlBlock` ordering state machine.
//!
//! Always compiled (including on macOS and non-CUDA Linux) so every lifetime, concurrency,
//! unwind, and quarantine invariant is unit-tested on CPU without a CUDA SDK or GPU.

use super::command::CaptureMode;
use crate::{Error, Result};
use core::cell::Cell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, ThreadId};

/// Pinned diagnostic for unsupported `CaptureMode::{Global, Relaxed}`.
pub const ERR_CAPTURE_MODE_THREAD_LOCAL: &str =
    "cuda_graph: only CaptureMode::ThreadLocal is supported";
/// Pinned diagnostic for forbidden host/device allocation, indirect dispatch, or sync during capture.
pub const ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC: &str =
    "cuda_graph: forbidden host/device allocation or sync during stream capture";
/// Pinned diagnostic for dynamic NTK RoPE under graph capture.
pub const ERR_CAPTURE_DYNAMIC_NTK: &str =
    "cuda_graph: dynamic NTK RoPE is unsupported for graph capture";

// ---------------------------------------------------------------------------------------
// Thread-local CAPTURE_NO_ALLOC guard

thread_local! {
    static CAPTURE_NO_ALLOC_DEPTH: Cell<usize> = const { Cell::new(0) };
    static ACTIVE_CAPTURE_STREAM_ID: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Returns `true` when the calling thread is inside a `CAPTURE_NO_ALLOC` / stream-capture scope.
#[inline]
pub fn capture_no_alloc_active() -> bool {
    CAPTURE_NO_ALLOC_DEPTH.with(|d| d.get() > 0)
}

/// Fail closed with [`ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC`] if the calling thread is inside a
/// `CAPTURE_NO_ALLOC` scope.
#[inline]
pub fn check_capture_no_alloc() -> Result<()> {
    if capture_no_alloc_active() {
        Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
    } else {
        Ok(())
    }
}

/// Returns the stream ID currently capturing on this thread, if any.
pub fn current_thread_capture_stream() -> Option<u64> {
    ACTIVE_CAPTURE_STREAM_ID.with(Cell::get)
}

/// RAII guard activating `CAPTURE_NO_ALLOC` on the current thread (`!Send`, `!Sync`).
///
/// Restores thread-local depth unconditionally on normal exit and panic unwind.
pub struct CaptureNoAllocGuard {
    _not_send_sync: PhantomData<*mut ()>,
}

impl CaptureNoAllocGuard {
    pub fn enter() -> Self {
        CAPTURE_NO_ALLOC_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self { _not_send_sync: PhantomData }
    }
}

impl Drop for CaptureNoAllocGuard {
    fn drop(&mut self) {
        CAPTURE_NO_ALLOC_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Enter a thread-local `CAPTURE_NO_ALLOC` scope.
pub fn enter_capture_no_alloc() -> CaptureNoAllocGuard {
    CaptureNoAllocGuard::enter()
}

// ---------------------------------------------------------------------------------------
// Shared buffer non-recyclable & destination-poison latches

/// Shared atomic lifetime flags attached to a GPU buffer backing (`Buffer` / `BufferBacking`).
///
/// - `non_recyclable`: permanently latched once a backing is bound into a captured graph or
///   indirect pointer table (or quarantined on failed DMA drain); `Storage::drop` consults this
///   before BOTH `POOL.put` and `PREFILL_SCRATCH` reuse.
/// - `poisoned`: permanently latched when an in-place async transfer fails to prove drain; rejects
///   all subsequent reads, writes, copies, binds, and checked GPU address extraction.
#[derive(Debug, Default)]
pub struct BufferFlags {
    non_recyclable: AtomicBool,
    poisoned: AtomicBool,
}

impl BufferFlags {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_non_recyclable(&self) -> bool {
        self.non_recyclable.load(Ordering::Acquire)
    }

    pub fn mark_non_recyclable(&self) {
        self.non_recyclable.store(true, Ordering::Release);
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn mark_poisoned(&self) {
        self.non_recyclable.store(true, Ordering::Release);
        self.poisoned.store(true, Ordering::Release);
    }

    pub fn check_usable(&self) -> Result<()> {
        if self.is_poisoned() {
            Err(Error::Internal(
                "buffer backing is permanently poisoned after unconfirmed async DMA drain".into(),
            ))
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------------------
// Context-before-stream admission + per-stream capture reservation gate

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CAPTURE_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Context-wide admission lock coordinating `cuCtxSynchronize` with active stream captures.
///
/// Lock order is strictly `ContextAdmission` BEFORE `StreamGate`.
#[derive(Default)]
pub struct ContextAdmission {
    state: Mutex<ContextAdmissionState>,
    cv: Condvar,
}

#[derive(Default)]
struct ContextAdmissionState {
    active_captures: usize,
    sync_in_progress: bool,
}

pub struct ContextCapturePermit {
    admission: Arc<ContextAdmission>,
}

impl Drop for ContextCapturePermit {
    fn drop(&mut self) {
        let mut st = self.admission.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.active_captures = st.active_captures.saturating_sub(1);
        self.admission.cv.notify_all();
    }
}

pub struct ContextSyncPermit {
    admission: Arc<ContextAdmission>,
}

impl Drop for ContextSyncPermit {
    fn drop(&mut self) {
        let mut st = self.admission.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.sync_in_progress = false;
        self.admission.cv.notify_all();
    }
}

impl ContextAdmission {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Acquire a context capture permit (refused if this thread is already capturing).
    pub fn acquire_capture(self: &Arc<Self>) -> Result<ContextCapturePermit> {
        if current_thread_capture_stream().is_some() {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while st.sync_in_progress {
            st = self.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        st.active_captures += 1;
        Ok(ContextCapturePermit { admission: Arc::clone(self) })
    }

    /// Acquire a context-wide sync permit (`cuCtxSynchronize`), refusing while any stream in this
    /// context holds an active capture reservation or while this thread is in `CAPTURE_NO_ALLOC`.
    pub fn try_acquire_sync(self: &Arc<Self>) -> Result<ContextSyncPermit> {
        check_capture_no_alloc()?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.active_captures > 0 || st.sync_in_progress {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        st.sync_in_progress = true;
        Ok(ContextSyncPermit { admission: Arc::clone(self) })
    }

    /// Non-blocking context sync permit for `Drop`/drain fallbacks.
    ///
    /// Returns `None` immediately when `CAPTURE_NO_ALLOC` is active, any stream in this context
    /// holds a capture reservation, or another sync is already in progress; callers MUST fall
    /// straight into `drain_or_leak` when `None` is returned.
    pub fn try_acquire_drop_sync(self: &Arc<Self>) -> Option<ContextSyncPermit> {
        if capture_no_alloc_active() {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.active_captures > 0 || st.sync_in_progress {
            return None;
        }
        st.sync_in_progress = true;
        Some(ContextSyncPermit { admission: Arc::clone(self) })
    }
}

struct StreamGateState {
    active_ordinary: usize,
    capture_pending: bool,
    capture_token: Option<u64>,
    capture_thread: Option<ThreadId>,
    generation: u64,
    unusable: bool,
}

/// Per-stream race-free admission gate separating ordinary submissions from exclusive capture.
pub struct StreamGate {
    stream_id: u64,
    admission: Arc<ContextAdmission>,
    state: Mutex<StreamGateState>,
    cv: Condvar,
    capture_failed: AtomicBool,
}

/// RAII permit held across every ordinary (non-capture) driver call on a stream.
pub struct OrdinaryPermit {
    gate: Arc<StreamGate>,
    generation: u64,
}

impl OrdinaryPermit {
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

impl Drop for OrdinaryPermit {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.active_ordinary = st.active_ordinary.saturating_sub(1);
        if st.active_ordinary == 0 {
            self.gate.cv.notify_all();
        }
    }
}

/// Exclusive capture reservation held on a stream from before `cuStreamBeginCapture` through
/// verified teardown (`!Send + !Sync`).
pub struct StreamCaptureReservation {
    gate: Arc<StreamGate>,
    _ctx_permit: ContextCapturePermit,
    token: u64,
    generation: u64,
    released: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl StreamCaptureReservation {
    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn stream_id(&self) -> u64 {
        self.gate.stream_id
    }

    /// Release a verified reservation after `cuStreamEndCapture` confirms stream state.
    pub fn release_verified(mut self) {
        self.released = true;
        ACTIVE_CAPTURE_STREAM_ID.with(|id| id.set(None));
        let mut st = self.gate.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.capture_token == Some(self.token) {
            st.capture_token = None;
            st.capture_thread = None;
            st.capture_pending = false;
        }
        self.gate.cv.notify_all();
    }

    /// Permanently poison the stream when `end_capture` teardown cannot confirm stream state.
    pub fn mark_unusable(mut self) {
        self.released = true;
        ACTIVE_CAPTURE_STREAM_ID.with(|id| id.set(None));
        let mut st = self.gate.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.unusable = true;
        st.capture_pending = false;
        self.gate.cv.notify_all();
    }
}

impl Drop for StreamCaptureReservation {
    fn drop(&mut self) {
        if !self.released {
            // Unreleased drop implies unconfirmed teardown: fail closed.
            ACTIVE_CAPTURE_STREAM_ID.with(|id| id.set(None));
            let mut st = self.gate.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.unusable = true;
            st.capture_pending = false;
            self.gate.cv.notify_all();
        }
    }
}

impl StreamGate {
    pub fn new(admission: Arc<ContextAdmission>) -> Arc<Self> {
        Arc::new(Self {
            stream_id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            admission,
            state: Mutex::new(StreamGateState {
                active_ordinary: 0,
                capture_pending: false,
                capture_token: None,
                capture_thread: None,
                generation: 1,
                unusable: false,
            }),
            cv: Condvar::new(),
            capture_failed: AtomicBool::new(false),
        })
    }

    pub fn latch_capture_failed(&self) {
        self.capture_failed.store(true, Ordering::Release);
    }

    pub fn is_capture_failed(&self) -> bool {
        self.capture_failed.load(Ordering::Acquire)
    }

    pub fn reset_capture_failed(&self) {
        self.capture_failed.store(false, Ordering::Release);
    }

    pub fn stream_id(&self) -> u64 {
        self.stream_id
    }

    pub fn current_generation(&self) -> u64 {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).generation
    }

    pub fn is_unusable(&self) -> bool {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).unusable
    }

    /// Returns the active capture token if and only if THIS thread owns the capture reservation.
    pub fn active_capture_token_for_current_thread(&self) -> Option<u64> {
        let me = thread::current().id();
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !st.unusable && st.capture_thread == Some(me) { st.capture_token } else { None }
    }

    /// Acquire an ordinary submission permit, failing closed immediately if the stream is
    /// unusable, reserved for capture, or awaiting capture drain.
    pub fn try_acquire_ordinary(self: &Arc<Self>) -> Result<OrdinaryPermit> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.unusable {
            return Err(Error::Internal(
                "CUDA stream is permanently unusable after failed capture teardown".into(),
            ));
        }
        if st.capture_pending || st.capture_token.is_some() {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        st.active_ordinary += 1;
        Ok(OrdinaryPermit { gate: Arc::clone(self), generation: st.generation })
    }

    /// Acquire an ordinary submission permit that also enforces exact `expected_gen` (rejecting
    /// pre-existing `CommandBuffer`/`ComputeEncoder` handles even after capture ends).
    pub fn try_acquire_ordinary_checked(
        self: &Arc<Self>,
        expected_gen: u64,
    ) -> Result<OrdinaryPermit> {
        let permit = self.try_acquire_ordinary()?;
        if permit.generation != expected_gen {
            return Err(Error::Internal(
                "stale CUDA command buffer/encoder invalidated by stream capture".into(),
            ));
        }
        Ok(permit)
    }

    /// Verify that `token` matches this stream's active capture reservation on the current thread.
    pub fn verify_capture_token(&self, token: u64) -> Result<()> {
        let me = thread::current().id();
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.unusable || st.capture_token != Some(token) || st.capture_thread != Some(me) {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        Ok(())
    }

    /// Begin an exclusive `CaptureMode::ThreadLocal` reservation on this stream.
    ///
    /// Enforces context-before-stream lock order, waits for active ordinary calls to leave the
    /// gate, advances `generation`, drains previously submitted stream work via `drain_stream`,
    /// and publishes the capture token.
    pub fn begin_capture_reservation(
        self: &Arc<Self>,
        mode: CaptureMode,
        drain_stream: impl FnOnce() -> Result<()>,
    ) -> Result<StreamCaptureReservation> {
        if mode != CaptureMode::ThreadLocal {
            return Err(Error::Unsupported(ERR_CAPTURE_MODE_THREAD_LOCAL.into()));
        }
        if current_thread_capture_stream().is_some() {
            return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
        }
        let ctx_permit = self.admission.acquire_capture()?;
        let generation = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.unusable {
                return Err(Error::Internal(
                    "CUDA stream is permanently unusable after failed capture teardown".into(),
                ));
            }
            if st.capture_pending || st.capture_token.is_some() {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
            }
            st.capture_pending = true;
            while st.active_ordinary > 0 {
                st = self.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            st.generation = st.generation.saturating_add(1);
            st.generation
        };

        if let Err(err) = drain_stream() {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.capture_pending = false;
            self.cv.notify_all();
            return Err(err);
        }

        let token = NEXT_CAPTURE_TOKEN.fetch_add(1, Ordering::Relaxed);
        self.capture_failed.store(false, Ordering::Release);
        {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.capture_token = Some(token);
            st.capture_thread = Some(thread::current().id());
        }
        ACTIVE_CAPTURE_STREAM_ID.with(|id| id.set(Some(self.stream_id)));
        Ok(StreamCaptureReservation {
            gate: Arc::clone(self),
            _ctx_permit: ctx_permit,
            token,
            generation,
            released: false,
            _not_send_sync: PhantomData,
        })
    }
}

// ---------------------------------------------------------------------------------------
// Deduplicated GraphRetainedCore + GraphExecLifecycle + ScbTwoSlotState

/// Deduplicated owner retention table for a captured `CudaGraph` and all instantiated execs.
///
/// Deduplicates by `Arc::as_ptr` per owner category (`modules`, `buffers`, `pinned`, `registered`).
/// When constructed with [`Self::with_fixed_capacity`], [`Self::try_retain_module`],
/// [`Self::try_retain_buffer`], [`Self::try_retain_pinned`], and [`Self::try_retain_registered`]
/// fail closed instead of growing heap storage under `CAPTURE_NO_ALLOC`.
#[derive(Debug)]
pub struct GraphRetainedCore<M, B, P, R> {
    modules: Vec<Arc<M>>,
    buffers: Vec<Arc<B>>,
    pinned: Vec<Arc<P>>,
    registered: Vec<Arc<R>>,
    fixed_cap: bool,
}

impl<M, B, P, R> Default for GraphRetainedCore<M, B, P, R> {
    fn default() -> Self {
        Self::new()
    }
}

fn push_dedup<T>(vec: &mut Vec<Arc<T>>, item: Arc<T>) -> bool {
    if vec.iter().any(|existing| Arc::ptr_eq(existing, &item)) {
        false
    } else {
        vec.push(item);
        true
    }
}

fn try_push_dedup<T>(vec: &mut Vec<Arc<T>>, item: Arc<T>, fixed_cap: bool) -> Result<bool> {
    if vec.iter().any(|existing| Arc::ptr_eq(existing, &item)) {
        return Ok(false);
    }
    if fixed_cap && vec.len() >= vec.capacity() {
        return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()));
    }
    vec.push(item);
    Ok(true)
}

impl<M, B, P, R> GraphRetainedCore<M, B, P, R> {
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            buffers: Vec::new(),
            pinned: Vec::new(),
            registered: Vec::new(),
            fixed_cap: false,
        }
    }

    pub fn with_capacity(mods: usize, bufs: usize, pinned: usize, reg: usize) -> Self {
        Self {
            modules: Vec::with_capacity(mods),
            buffers: Vec::with_capacity(bufs),
            pinned: Vec::with_capacity(pinned),
            registered: Vec::with_capacity(reg),
            fixed_cap: false,
        }
    }

    /// Pre-size retention vectors with fail-closed capacity enforcement (zero `Vec` growth under
    /// `CAPTURE_NO_ALLOC`).
    pub fn with_fixed_capacity(mods: usize, bufs: usize, pinned: usize, reg: usize) -> Self {
        Self {
            modules: Vec::with_capacity(mods),
            buffers: Vec::with_capacity(bufs),
            pinned: Vec::with_capacity(pinned),
            registered: Vec::with_capacity(reg),
            fixed_cap: true,
        }
    }

    pub fn retain_module(&mut self, m: Arc<M>) -> bool {
        push_dedup(&mut self.modules, m)
    }

    pub fn retain_buffer(&mut self, b: Arc<B>) -> bool {
        push_dedup(&mut self.buffers, b)
    }

    pub fn retain_pinned(&mut self, p: Arc<P>) -> bool {
        push_dedup(&mut self.pinned, p)
    }

    pub fn retain_registered(&mut self, r: Arc<R>) -> bool {
        push_dedup(&mut self.registered, r)
    }

    pub fn try_retain_module(&mut self, m: Arc<M>) -> Result<bool> {
        try_push_dedup(&mut self.modules, m, self.fixed_cap)
    }

    pub fn try_retain_buffer(&mut self, b: Arc<B>) -> Result<bool> {
        try_push_dedup(&mut self.buffers, b, self.fixed_cap)
    }

    pub fn try_retain_pinned(&mut self, p: Arc<P>) -> Result<bool> {
        try_push_dedup(&mut self.pinned, p, self.fixed_cap)
    }

    pub fn try_retain_registered(&mut self, r: Arc<R>) -> Result<bool> {
        try_push_dedup(&mut self.registered, r, self.fixed_cap)
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        (self.modules.len(), self.buffers.len(), self.pinned.len(), self.registered.len())
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
            && self.buffers.is_empty()
            && self.pinned.is_empty()
            && self.registered.is_empty()
    }

    pub fn seal(self) -> Arc<Self> {
        Arc::new(self)
    }
}

/// Pure launch-event freshness, single-stream affinity, and drain-before-destroy state machine
/// for `CudaGraphExec`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphExecLifecycle {
    pub launched_ever: bool,
    pub last_launch_valid: bool,
    pub bound_stream_id: Option<u64>,
}

impl GraphExecLifecycle {
    pub const fn new() -> Self {
        Self { launched_ever: false, last_launch_valid: false, bound_stream_id: None }
    }

    /// Enforce single-stream affinity BEFORE mutating lifecycle state, then invalidate prior
    /// launch-event evidence prior to calling `cuGraphLaunch` on the bound stream.
    ///
    /// Rejects any launch targeting a different stream without mutating `bound_stream_id`,
    /// `launched_ever`, or `last_launch_valid`, guaranteeing `Drop` always drains the actual
    /// previously-launched stream.
    pub fn check_and_prepare_launch(&mut self, stream_id: u64) -> Result<()> {
        if let Some(bound) = self.bound_stream_id
            && bound != stream_id
        {
            return Err(Error::InvalidArgument(
                "cuda_graph: CudaGraphExec is bound to a single stream; multi-stream launch is unsupported".into(),
            ));
        }
        self.bound_stream_id = Some(stream_id);
        self.last_launch_valid = false;
        Ok(())
    }

    /// Invalidate prior launch event evidence BEFORE attempting a new `cuGraphLaunch`.
    pub fn mark_before_launch(&mut self) {
        self.last_launch_valid = false;
    }

    /// Update launch/event state AFTER attempting `cuGraphLaunch` and `cuEventRecord`.
    pub fn record_launch_outcome(&mut self, launch_ok: bool, record_ok: bool) {
        self.launched_ever = true;
        self.last_launch_valid = launch_ok && record_ok;
    }

    /// Execute `CudaGraphExec::drop` drain order:
    /// 1. If never launched -> `destroy_exec()`, drop `owners`, return `true`.
    /// 2. If `last_launch_valid` -> try `sync_event()`.
    /// 3. Fallback `sync_stream()` -> fallback `sync_ctx()`.
    /// 4. If confirmed drained -> call `destroy_exec()`, drop `owners`, return `true`.
    /// 5. Otherwise skip `destroy_exec()`, `core::mem::forget(owners)`, return `false` (zero UAF).
    pub fn drain_and_retire<O>(
        &mut self,
        owners: Option<O>,
        sync_event: impl FnOnce() -> bool,
        sync_stream: impl FnOnce() -> bool,
        sync_ctx: impl FnOnce() -> bool,
        destroy_exec: impl FnOnce(),
    ) -> bool {
        let confirmed = !self.launched_ever
            || (self.last_launch_valid && sync_event())
            || sync_stream()
            || sync_ctx();
        if confirmed {
            destroy_exec();
            drop(owners);
            true
        } else {
            core::mem::forget(owners);
            false
        }
    }
}

/// Pure 2-slot pinned `StepControlBlock` copy-event ordering and quarantine state machine.
///
/// Guarantees `launch(t-1) < h2d(t) < launch(t)` across slots `0` and `1` without host races
/// on in-flight GPU reads, quarantining any slot whose copy or event record cannot be confirmed.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ScbSlotState {
    pub in_flight: bool,
    pub event_valid: bool,
    pub quarantined: bool,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ScbTwoSlotState {
    slots: [ScbSlotState; 2],
    next: usize,
}

impl ScbTwoSlotState {
    pub const fn new() -> Self {
        Self { slots: [ScbSlotState { in_flight: false, event_valid: false, quarantined: false }; 2], next: 0 }
    }

    pub fn slot(&self, idx: usize) -> ScbSlotState {
        self.slots[idx]
    }

    /// Select the next usable slot (`0` or `1`), wait on its `copy_done[i]` if `in_flight`,
    /// write/enqueue H2D, and record `copy_done[i]`. Returns the chosen slot index on success, or
    /// quarantines the slot and returns an error on any wait/H2D/record failure.
    pub fn submit_step(
        &mut self,
        wait_event: impl FnOnce(usize) -> Result<()>,
        enqueue_h2d: impl FnOnce(usize) -> Result<()>,
        record_event: impl FnOnce(usize) -> Result<()>,
    ) -> Result<usize> {
        let idx = if !self.slots[self.next].quarantined {
            self.next
        } else if !self.slots[1 - self.next].quarantined {
            1 - self.next
        } else {
            return Err(Error::Internal(
                "all pinned StepControlBlock slots are quarantined after unconfirmed copy drain".into(),
            ));
        };
        if self.slots[idx].in_flight {
            if !self.slots[idx].event_valid {
                self.slots[idx].quarantined = true;
                return Err(Error::Internal(
                    "pinned StepControlBlock slot missing valid copy_done event; quarantined".into(),
                ));
            }
            if let Err(e) = wait_event(idx) {
                self.slots[idx].quarantined = true;
                self.slots[idx].event_valid = false;
                return Err(e);
            }
            self.slots[idx].in_flight = false;
            self.slots[idx].event_valid = false;
        }
        // Mark in_flight before driver entry so any uncertain failure cannot reuse the slot.
        self.slots[idx].in_flight = true;
        self.slots[idx].event_valid = false;
        if let Err(e) = enqueue_h2d(idx) {
            self.slots[idx].quarantined = true;
            return Err(e);
        }
        if let Err(e) = record_event(idx) {
            self.slots[idx].quarantined = true;
            return Err(e);
        }
        self.slots[idx].event_valid = true;
        self.next = 1 - idx;
        Ok(idx)
    }
}
