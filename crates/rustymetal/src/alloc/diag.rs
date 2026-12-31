//! Evaluator diagnostics re-exported as `rustymetal::alloc::*`: dispatch, barrier and command
//! buffer counters, the per-kernel profiler and trace, the host/GPU timeline, and test-only
//! overrides of the attention schedule (each changes the schedule, never a bit). None of these
//! touch the buffer pool; they read or set statics in `crate::eval`.

use super::CbRecord;
#[doc(hidden)]
pub use crate::eval::profile::train_attribution::Report as TrainAttributionReport;
pub(crate) use crate::eval::profile::train_attribution::window::Window as TrainAttributionWindow;
use std::sync::atomic::Ordering;

/// GPU dispatches `eval` has encoded so far (process-wide diagnostics).
pub fn dispatches() -> usize {
    crate::eval::DISPATCHES.load(Ordering::Relaxed)
}

/// Memory barriers `eval` has encoded so far between dependent dispatches (process-wide
/// diagnostics; dispatches without one may overlap the previous dispatch).
pub fn barriers() -> usize {
    crate::eval::BARRIERS.load(Ordering::Relaxed)
}

/// Command buffers `eval` has committed so far (process-wide diagnostics and tests).
#[doc(hidden)]
pub fn command_buffers() -> usize {
    crate::eval::COMMAND_BUFFERS.load(Ordering::Relaxed)
}

/// GPU execution time of every command buffer `eval` has completed so far, in seconds.
/// Process-wide: the difference of two readings times a workload only while no other
/// thread is evaluating (concurrent evals add their own, possibly overlapping, time).
pub fn gpu_seconds() -> f64 {
    crate::eval::GPU_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

/// Turn per-dispatch GPU profiling on or off (diagnostics). While on, `eval` runs every
/// node or fused region in its own command buffer (slower, same bits) and attributes its
/// GPU time to a kernel-class label; see [`kernel_profile`].
pub fn set_kernel_profile(on: bool) {
    crate::eval::profile::PROFILE.store(on, Ordering::Relaxed);
}

/// Take the profile collected so far: (kernel class, dispatching nodes, GPU seconds),
/// largest time first. Clears the table.
pub fn kernel_profile() -> Vec<(String, usize, f64)> {
    let mut tab = std::mem::take(&mut *crate::eval::profile::PROFILE_TABLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    tab.sort_by(|a, b| b.2.total_cmp(&a.2));
    tab
}

/// Turn the per-dispatch trace of profile mode on or off (diagnostics). Off by default: the
/// trace grows by a line per dispatch until [`kernel_trace`] drains it. Either way, clears it.
pub fn set_kernel_trace(on: bool) {
    crate::eval::profile::TRACE.store(on, Ordering::Relaxed);
    crate::eval::profile::PROFILE_TRACE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
}

/// Take the per-dispatch trace collected so far (profile mode with [`set_kernel_trace`] on):
/// (node or region detail, GPU seconds) in dispatch order. Clears it.
pub fn kernel_trace() -> Vec<(String, f64)> {
    std::mem::take(&mut *crate::eval::profile::PROFILE_TRACE.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
}

/// Record a host/GPU timeline of evaluations (diagnostics): host-clock marks at eval's phase
/// boundaries and every command buffer's commit, wait and GPU timestamps; see [`timeline`].
/// Recording only reads clocks: the schedule is unchanged.
#[doc(hidden)]
pub fn set_timeline(on: bool) {
    crate::eval::timeline::ON.store(on, Ordering::Relaxed);
}

/// Take the timeline recorded so far: (mark, host seconds) in order, and per command buffer
/// its record. Clears it.
#[doc(hidden)]
pub fn timeline() -> (Vec<(&'static str, f64)>, Vec<CbRecord>) {
    crate::eval::timeline::take()
}

/// Add a mark to the timeline (when recording), e.g. around a caller's own phases.
#[doc(hidden)]
pub fn timeline_mark(tag: &'static str) {
    crate::eval::timeline::mark(tag);
}

/// Force the query rows per chunk of the prefill attention schedule (0 restores the
/// default sizing). Diagnostics and tests: it changes the schedule only, never a bit.
#[doc(hidden)]
pub fn set_attention_chunk_rows(rows: usize) {
    crate::eval::ATTN_CHUNK_ROWS.store(rows, Ordering::Relaxed);
}

/// Force the decode attention scratch cap in bytes (0 restores SCRATCH_CAP): head rows run in
/// passes under it, and a row past it runs the scratch-free fused kernel (exact attention) or is
/// refused (KV-cache attention). Tests: it changes the schedule only, never a bit.
#[doc(hidden)]
pub fn set_attention_scratch_cap(bytes: usize) {
    crate::eval::SCRATCH_CAP_FORCE.store(bytes, Ordering::Relaxed);
}

/// Force the P·V tile of the prefill attention schedule: 0 the rule, 1 the 64x64 tile, 2 the
/// 32x64 one. Tests: it changes the schedule only, never a bit.
#[doc(hidden)]
pub fn set_attention_pv_tile(tile: usize) {
    crate::eval::PV_TILE_FORCE.store(tile, Ordering::Relaxed);
}

/// Reset the per-step high-water mark ([`step_peak_bytes`]) to current [`super::live_bytes`].
pub fn reset_step_peak() {
    let live = u64::try_from(super::LIVE_BYTES.load(Ordering::Relaxed)).unwrap_or(0);
    super::STEP_PEAK_BYTES.store(live, Ordering::Relaxed);
}

/// Highest live buffer bytes observed since the last [`reset_step_peak`] (or [`super::reset_peak`]).
pub fn step_peak_bytes() -> u64 {
    super::STEP_PEAK_BYTES.load(Ordering::Relaxed)
}

/// Whether per-dispatch GPU profiling is currently enabled (diagnostics and tests).
#[doc(hidden)]
pub fn kernel_profile_active() -> bool {
    crate::eval::profile::PROFILE.load(Ordering::Relaxed)
}

/// Whether per-dispatch GPU trace recording is currently enabled (diagnostics and tests).
#[doc(hidden)]
pub fn kernel_trace_active() -> bool {
    crate::eval::profile::TRACE.load(Ordering::Relaxed)
}

/// `write_slice` evaluations so far that reused their destination's buffer in place.
pub fn in_place_writes() -> usize {
    crate::eval::IN_PLACE_WRITES.load(Ordering::Relaxed)
}

static ALLOC_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static LOCAL_ALLOC_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(super) fn record_alloc_call() {
    ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    LOCAL_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
}

/// Monotonic count of `Storage::alloc*` / `Storage::from_*` allocations since process start.
pub fn total_alloc_calls() -> u64 {
    ALLOC_CALLS.load(Ordering::Relaxed)
}

/// Per-thread twin of [`total_alloc_calls`] for parallel unit tests.
#[cfg(test)]
pub(crate) fn local_alloc_calls() -> u64 {
    LOCAL_ALLOC_CALLS.with(std::cell::Cell::get)
}
