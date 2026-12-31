//! Fixed `[SlotArg; 32]` kernel argument staging table for `cuLaunchKernel` `kernelParams`.
//!
//! Compiled and unit-tested on both macOS and Linux with zero CUDA SDK dependency.
//! [`InlineSlot`] encapsulates its 8-byte-aligned backing storage and byte length so safe callers
//! can never forge an out-of-bounds slice, and [`SlotTable::build_kernel_params_checked`] enforces
//! exact parameter count, zero interior holes, and exact byte-width parity against
//! `cuFuncGetParamInfo` before passing `void**` to `cuLaunchKernel`.

use super::ffi::CUdeviceptr;
pub use crate::limits::MAX_INLINE_BYTES;
use crate::{Error, Pod, Result};
use core::ffi::c_void;

#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
use crate::CommandBufferStatus;
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
use core::cell::{Cell, RefCell};

/// Maximum indexed argument slots supported by [`SlotTable`] (matches Metal's 31 buffer slots + headroom).
pub const MAX_SLOTS: usize = 32;

/// Inline fixed-size small-payload capacity in 64-bit words (`256 B`, covering all standard kernel
/// parameter structs including `Layout3` without heap allocation during `CAPTURE_NO_ALLOC`).
pub const INLINE_SMALL_WORDS: usize = 32;
pub const INLINE_SMALL_BYTES: usize = INLINE_SMALL_WORDS * size_of::<u64>();

/// Encapsulated 8-byte-aligned inline constant payload (<= [`MAX_INLINE_BYTES`]).
///
/// Payloads up to [`INLINE_SMALL_BYTES`] (`256 B`) live inline with zero heap allocation so
/// `CAPTURE_NO_ALLOC` encoding never touches the global allocator; larger payloads fall back to
/// heap storage ONLY outside `CAPTURE_NO_ALLOC`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineSlot {
    small: [u64; INLINE_SMALL_WORDS],
    heap: Vec<u64>,
    len: usize,
}

impl InlineSlot {
    /// Pack arbitrary bytes into an 8-byte-aligned [`InlineSlot`].
    pub fn new(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_INLINE_BYTES {
            return Err(Error::InvalidArgument(format!(
                "inline slot length {} exceeds {MAX_INLINE_BYTES}-byte limit",
                bytes.len()
            )));
        }
        let mut small = [0u64; INLINE_SMALL_WORDS];
        if bytes.len() <= INLINE_SMALL_BYTES {
            if !bytes.is_empty() {
                let dst = small.as_mut_ptr().cast::<u8>();
                // SAFETY: `bytes.len() <= INLINE_SMALL_BYTES == size_of_val(&small)` and `dst`
                // points to fresh stack storage that cannot alias `bytes`.
                unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
            }
            return Ok(Self { small, heap: Vec::new(), len: bytes.len() });
        }
        super::capture_state::check_capture_no_alloc()?;
        let word_count = bytes.len().div_ceil(size_of::<u64>()).max(1);
        let mut heap = vec![0u64; word_count];
        let dst = heap.as_mut_ptr().cast::<u8>();
        // SAFETY: `dst` points to `word_count * 8 >= bytes.len()` writable zeroed bytes and
        // cannot alias `bytes`.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        Ok(Self { small, heap, len: bytes.len() })
    }

    /// Byte length of the packed inline argument.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the inline payload is zero bytes long.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Read back the exact byte payload stored in this inline slot.
    pub fn as_bytes(&self) -> &[u8] {
        let p = if self.len <= INLINE_SMALL_BYTES {
            self.small.as_ptr().cast::<u8>()
        } else {
            self.heap.as_ptr().cast::<u8>()
        };
        // SAFETY: `InlineSlot::new` guarantees `self.len` fits within the zero-initialized backing
        // words for both inline (`<= INLINE_SMALL_BYTES`) and heap (`> INLINE_SMALL_BYTES`) paths.
        unsafe { core::slice::from_raw_parts(p, self.len) }
    }

    pub(crate) fn as_param_ptr(&mut self) -> *mut c_void {
        if self.len <= INLINE_SMALL_BYTES {
            self.small.as_mut_ptr().cast::<c_void>()
        } else {
            self.heap.as_mut_ptr().cast::<c_void>()
        }
    }
}

/// One staged kernel argument bound at an indexed slot (`set_buffer` / `set_bytes` / `set_value`).
///
/// `Inline(InlineSlot)` stays unboxed intentionally so `<= 256 B` kernel parameter structs incur
/// zero heap allocation inside `CAPTURE_NO_ALLOC`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum SlotArg {
    #[default]
    Empty,
    /// 64-bit CUDA device pointer (`CUdeviceptr + byte_offset`).
    Buffer(CUdeviceptr),
    /// Encapsulated inline constant bytes (<= [`MAX_INLINE_BYTES`]), stored 8-byte-aligned.
    Inline(InlineSlot),
}

impl SlotArg {
    /// Pack arbitrary bytes into an 8-byte-aligned [`SlotArg::Inline`].
    pub fn inline_bytes(bytes: &[u8]) -> Result<Self> {
        InlineSlot::new(bytes).map(Self::Inline)
    }

    /// Exact byte width of the bound argument (`None` for [`SlotArg::Empty`]).
    pub fn byte_len(&self) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Buffer(_) => Some(size_of::<CUdeviceptr>()),
            Self::Inline(inline) => Some(inline.len()),
        }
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
            Self::Inline(inline) => Some(inline.as_bytes()),
        }
    }

    fn as_param_ptr(&mut self) -> Option<*mut c_void> {
        match self {
            Self::Empty => None,
            Self::Buffer(ptr) => Some(core::ptr::from_mut(ptr).cast::<c_void>()),
            Self::Inline(inline) => Some(inline.as_param_ptr()),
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

    /// Zero-allocation version of [`Self::build_kernel_params_checked`], writing validated `void*`
    /// parameter pointers directly into `out[..expected_sizes.len()]` and returning the count.
    pub fn build_kernel_params_checked_into(
        &mut self,
        expected_sizes: &[usize],
        out: &mut [*mut c_void; MAX_SLOTS],
    ) -> Result<usize> {
        if expected_sizes.len() > MAX_SLOTS {
            return Err(Error::InvalidArgument(format!(
                "kernel expects {} arguments exceeding {MAX_SLOTS}-slot limit",
                expected_sizes.len()
            )));
        }
        let bound = self.bound_len();
        if bound > expected_sizes.len() {
            return Err(Error::InvalidArgument(format!(
                "extra CUDA kernel argument bound: kernel expects {} slot(s), highest bound slot is {}",
                expected_sizes.len(),
                bound - 1
            )));
        }
        for (i, &expected_len) in expected_sizes.iter().enumerate() {
            let slot = &mut self.slots[i];
            let Some(actual_len) = slot.byte_len() else {
                return Err(Error::InvalidArgument(format!(
                    "unbound CUDA kernel argument slot {i} (expected {expected_len} bytes)"
                )));
            };
            if actual_len != expected_len {
                return Err(Error::InvalidArgument(format!(
                    "CUDA kernel argument slot {i} width mismatch: bound {actual_len} bytes, expected {expected_len} bytes"
                )));
            }
            let Some(ptr) = slot.as_param_ptr() else {
                return Err(Error::InvalidArgument(format!(
                    "unbound CUDA kernel argument slot {i}"
                )));
            };
            out[i] = ptr;
        }
        Ok(expected_sizes.len())
    }

    /// Validate bound slots against the kernel's expected ABI parameter widths (`expected_sizes`)
    /// and assemble the `void*` parameter table for `cuLaunchKernel`.
    pub fn build_kernel_params_checked(
        &mut self,
        expected_sizes: &[usize],
    ) -> Result<Vec<*mut c_void>> {
        let mut out = [core::ptr::null_mut(); MAX_SLOTS];
        let count = self.build_kernel_params_checked_into(expected_sizes, &mut out)?;
        Ok(out[..count].to_vec())
    }
}

// ---------------------------------------------------------------------------------------
// Shared command-buffer status & first-error latch (compiled & unit-tested cross-platform)

/// Shared lifecycle, encoding-open gate, and first-error latch between a `CommandBuffer`
/// and every `ComputeEncoder` created from it (shared via `Rc<CommandState>`).
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) struct CommandState {
    status: Cell<CommandBufferStatus>,
    encoding_open: Cell<bool>,
    committed: Cell<bool>,
    end_recorded: Cell<bool>,
    synced: Cell<bool>,
    error_latch: RefCell<Option<String>>,
}

#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
impl CommandState {
    pub(crate) fn new() -> Self {
        Self {
            status: Cell::new(CommandBufferStatus::Enqueued),
            encoding_open: Cell::new(true),
            committed: Cell::new(false),
            end_recorded: Cell::new(false),
            synced: Cell::new(false),
            error_latch: RefCell::new(None),
        }
    }

    pub(crate) fn encoding_open(&self) -> bool {
        self.encoding_open.get()
    }

    pub(crate) fn close_encoding(&self) {
        self.encoding_open.set(false);
    }

    /// Reset a pre-allocated capture `CommandState` before reuse inside `CAPTURE_NO_ALLOC`.
    #[allow(dead_code)]
    pub(crate) fn reset_for_capture(&self) {
        self.status.set(CommandBufferStatus::Enqueued);
        self.encoding_open.set(true);
        self.committed.set(false);
        self.end_recorded.set(false);
        self.synced.set(false);
        self.error_latch.borrow_mut().take();
    }

    pub(crate) fn try_open_encoder(&self) -> Result<()> {
        if !self.encoding_open.get() {
            return Err(Error::Internal("CUDA command buffer is closed for encoding".into()));
        }
        Ok(())
    }

    /// Close encoding and claim the one-shot `commit()` transition.
    ///
    /// Returns `true` only for the first `commit()` attempt while encoding is still open;
    /// repeated `commit()` calls or commits after `wait()`/`drop()` return `false` (strict no-op).
    pub(crate) fn begin_commit(&self) -> bool {
        let was_open = self.encoding_open.replace(false);
        let already_committed = self.committed.replace(true);
        was_open && !already_committed
    }

    /// Gate a compute dispatch against encoder-ended, command-buffer-closed, and already-errored
    /// state.
    ///
    /// Invokes `launch` ONLY when `!encoder_ended && self.encoding_open() && self.status() != Error`.
    pub(crate) fn guard_dispatch(
        &self,
        encoder_ended: bool,
        ended_msg: &'static str,
        launch: impl FnOnce() -> core::result::Result<(), String>,
    ) {
        if encoder_ended {
            self.latch_error(ended_msg.into());
            return;
        }
        if !self.encoding_open.get() {
            self.latch_error("CUDA dispatch called after command buffer closed".into());
            return;
        }
        if self.status() == CommandBufferStatus::Error {
            return;
        }
        if let Err(msg) = launch() {
            self.latch_error(msg);
        }
    }

    pub(crate) fn latch_error(&self, msg: String) {
        let mut slot = self.error_latch.borrow_mut();
        if slot.is_none() {
            *slot = Some(msg);
        }
        self.status.set(CommandBufferStatus::Error);
    }

    pub(crate) fn status(&self) -> CommandBufferStatus {
        if self.error_latch.borrow().is_some() {
            CommandBufferStatus::Error
        } else {
            self.status.get()
        }
    }

    pub(crate) fn error_message(&self) -> Option<String> {
        self.error_latch.borrow().clone()
    }

    pub(crate) fn end_recorded(&self) -> bool {
        self.end_recorded.get()
    }

    pub(crate) fn synced(&self) -> bool {
        self.synced.get()
    }

    /// Record the outcome of `commit()` (`cuEventRecord`), never clearing a prior error.
    pub(crate) fn finish_commit(&self, record_result: core::result::Result<(), String>) {
        match record_result {
            Ok(()) => {
                self.end_recorded.set(true);
                if self.status() != CommandBufferStatus::Error {
                    self.status.set(CommandBufferStatus::Committed);
                }
            }
            Err(msg) => {
                self.latch_error(msg);
            }
        }
    }

    /// Record the outcome of `wait_until_completed()`, closing encoding, never overwriting `Error`
    /// with `Completed`, and never completing on an unrecorded end event.
    pub(crate) fn finish_wait(&self, sync_result: Option<core::result::Result<(), String>>) -> bool {
        self.close_encoding();
        let had_error = self.status() == CommandBufferStatus::Error;
        match sync_result {
            Some(Ok(())) => {
                self.synced.set(true);
                if had_error {
                    self.status.set(CommandBufferStatus::Error);
                } else {
                    self.status.set(CommandBufferStatus::Completed);
                }
                true
            }
            Some(Err(msg)) => {
                self.latch_error(msg);
                false
            }
            None => {
                if !had_error {
                    self.latch_error("CUDA command buffer waited without commit".into());
                }
                self.status.set(CommandBufferStatus::Error);
                false
            }
        }
    }
}

/// Shared production capture-end teardown used by `CaptureGuard::end_capture` and tested directly
/// on CPU/macOS builds without requiring a live CUDA driver.
///
/// Always invokes `end_capture_raw`, destroys any partial `G` when `capture_failed` or
/// `!verified_clean`, releases or poisons `reservation` accordingly, and leaks `retained` if
/// teardown leaves unconfirmed stream state.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) fn finish_capture_reservation<G, R>(
    reservation: super::capture_state::StreamCaptureReservation,
    capture_failed: bool,
    retained: R,
    end_capture_raw: impl FnOnce() -> core::result::Result<(G, bool), (Error, bool)>,
    destroy_graph: impl FnOnce(G),
) -> Result<(G, R)> {
    match end_capture_raw() {
        Ok((graph, verified_clean)) => {
            if capture_failed {
                destroy_graph(graph);
                if verified_clean {
                    reservation.release_verified();
                } else {
                    reservation.mark_unusable();
                    core::mem::forget(retained);
                }
                return Err(Error::Internal(
                    "cuda_graph: stream capture failed due to a latched encoder or retention error"
                        .into(),
                ));
            }
            if verified_clean {
                reservation.release_verified();
                Ok((graph, retained))
            } else {
                destroy_graph(graph);
                reservation.mark_unusable();
                core::mem::forget(retained);
                Err(Error::Internal(
                    "CUDA stream capture teardown left unconfirmed stream state".into(),
                ))
            }
        }
        Err((err, verified_clean)) => {
            if verified_clean {
                reservation.release_verified();
            } else {
                reservation.mark_unusable();
                core::mem::forget(retained);
            }
            Err(err)
        }
    }
}

/// Shared production `CudaGraphExec::drop` drain-and-destroy sequence invoked directly by
/// `impl Drop for CudaGraphExec` and exercised on CPU/macOS builds with mocked driver calls.
///
/// Enforces `!capture_no_alloc_active()`, `ctx_ok`, and `StreamGate::try_acquire_ordinary()`
/// (releasing the stream permit before context fallback), then runs `cu_graph_exec_destroy`,
/// `cu_event_destroy`, and drops `owners` strictly in that order ONLY when GPU drain is confirmed.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn drop_graph_exec_handles<E, V, O>(
    lc: &mut super::capture_state::GraphExecLifecycle,
    ctx_ok: bool,
    gate: Option<&std::sync::Arc<super::capture_state::StreamGate>>,
    exec: *mut E,
    ev: *mut V,
    owners: Option<O>,
    cu_event_synchronize: impl FnOnce(*mut V) -> bool,
    cu_stream_synchronize: impl FnOnce() -> bool,
    cu_ctx_synchronize: impl FnOnce() -> bool,
    cu_graph_exec_destroy: impl FnOnce(*mut E),
    cu_event_destroy: impl FnOnce(*mut V),
) -> bool {
    lc.drain_and_retire(
        owners,
        || {
            if super::capture_state::capture_no_alloc_active() || !ctx_ok || ev.is_null() {
                return false;
            }
            let Some(g) = gate else {
                return false;
            };
            let Ok(_permit) = g.try_acquire_ordinary() else {
                return false;
            };
            cu_event_synchronize(ev)
        },
        || {
            if super::capture_state::capture_no_alloc_active() || !ctx_ok {
                return false;
            }
            let Some(g) = gate else {
                return false;
            };
            let Ok(_permit) = g.try_acquire_ordinary() else {
                return false;
            };
            cu_stream_synchronize()
        },
        cu_ctx_synchronize,
        || {
            if ctx_ok {
                if !exec.is_null() {
                    cu_graph_exec_destroy(exec);
                }
                if !ev.is_null() {
                    cu_event_destroy(ev);
                }
            }
        },
    )
}

/// Release retained GPU resource owners ONLY when `confirm_drain()` confirms GPU completion;
/// otherwise intentionally leak them via `core::mem::forget` rather than unloading/unmapping
/// live GPU memory. Returns `true` when owners were dropped (or already empty), `false` if leaked.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) fn drain_or_leak<M, B>(
    modules: &mut Vec<M>,
    buffers: &mut Vec<B>,
    confirm_drain: impl FnOnce() -> bool,
) -> bool {
    if modules.is_empty() && buffers.is_empty() {
        return true;
    }
    if confirm_drain() {
        modules.clear();
        buffers.clear();
        true
    } else {
        core::mem::forget(core::mem::take(modules));
        core::mem::forget(core::mem::take(buffers));
        false
    }
}
