//! Graph-capture-compatible `LoopGuard` forced-close drain policy (`1..=8`-token `[B, 1]` drain
//! via `drain_forced_close(1)` + latched `> 8` eager bypass + `max_swa_append_tokens` preservation).

use super::{GuardPhase, LoopGuardState};
pub use crate::eval::cuda_graph::MAX_CAPTURE_FORCED_CLOSE_LEN;
#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static TEST_GRAPH_CAPTURE_DECODE: Cell<bool> = const { Cell::new(false) };
}

/// Pure readiness predicate tying `LoopGuard` capture close policy strictly to BOTH landed
/// Fast/SCB CUDA kernels AND the static SCB decode encoder (`cuda-s5a`).
#[inline]
pub(in crate::serve) const fn graph_capture_decode_ready(
    kernels_available: bool,
    static_encoder_available: bool,
) -> bool {
    kernels_available && static_encoder_available
}

/// Returns `true` when homogeneous `[B, 1]` graph-capture decode mode is active.
pub(in crate::serve) fn graph_capture_decode_active() -> bool {
    #[cfg(test)]
    if TEST_GRAPH_CAPTURE_DECODE.with(Cell::get) {
        return true;
    }
    graph_capture_decode_ready(
        crate::eval::cuda_graph::cuda_graph_decode_enabled(),
        crate::eval::cuda_graph::cuda_static_scb_decode_encoder_available(),
    )
}

/// Test-only RAII scope forcing homogeneous `[B, 1]` graph-capture decode policy on CPU/Metal
/// tests so `batch_step` / `paged/batch` `LoopGuard` drain killers exercise the real scheduler.
#[cfg(test)]
pub(in crate::serve) struct ForceGraphCaptureDecodeGuard {
    prev: bool,
}

#[cfg(test)]
impl ForceGraphCaptureDecodeGuard {
    pub(in crate::serve) fn enter(enabled: bool) -> Self {
        let prev = TEST_GRAPH_CAPTURE_DECODE.with(|c| c.replace(enabled));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for ForceGraphCaptureDecodeGuard {
    fn drop(&mut self) {
        TEST_GRAPH_CAPTURE_DECODE.with(|c| c.set(self.prev));
    }
}

impl LoopGuardState {
    #[cfg(test)]
    pub(in crate::serve) fn set_protocol_tokens_for_test(&mut self, tokens: super::ProtocolCloseTokens) {
        self.protocol_tokens = tokens;
    }

    /// Current queued forced-close token count without mutating guard state.
    pub fn pending_forced_close_len(&self) -> usize {
        match &self.phase {
            GuardPhase::InjectingClose { queue, .. } => queue.len(),
            _ => 0,
        }
    }

    /// Whether the active forced-close sequence latched the `> 8` eager bypass at trigger time.
    pub fn is_eager_close_latched(&self) -> bool {
        self.eager_close_latched
    }

    /// Whether the active forced-close queue is eligible for 1-token-per-step `[B, 1]` graph
    /// capture draining (`1..=8` tokens and not latched eager).
    pub fn is_capture_eligible_close(&self) -> bool {
        let len = self.pending_forced_close_len();
        !self.eager_close_latched && (1..=MAX_CAPTURE_FORCED_CLOSE_LEN).contains(&len)
    }

    /// Plan the bulk `forced_run` appended onto the current decode step under `graph_capture_active`.
    ///
    /// - Under active graph capture for a `1..=8`-token unlatched protocol close: returns empty so
    ///   the trigger token consumes its own `[B, 1]` step and each close token drains 1-per-step on
    ///   subsequent `[B, 1]` ticks without making the batch ragged.
    /// - Under eager decode or a latched `> 8`-token close: delegates to `close_run(remaining, max_run)`
    ///   preserving `remaining` budget and SWA `max_swa_append_tokens()` caps until empty.
    pub(in crate::serve) fn close_run_for_decode(
        &mut self,
        remaining: usize,
        max_run: usize,
        graph_capture_active: bool,
    ) -> Vec<u32> {
        if graph_capture_active && self.is_capture_eligible_close() {
            return Vec::new();
        }
        self.close_run(remaining, max_run)
    }

    /// Pop one forced-close token for a single `[B, 1]` captured step using `drain_forced_close(1)`,
    /// preserving `remaining` budget hard-stop semantics and `max_swa_append_tokens()` caps.
    ///
    /// Returns `Some((token, is_hard_stop))`, or `None` if no close token is pending or if the
    /// SWA append cap forbids appending a token on this step.
    pub fn drain_capture_close_step(
        &mut self,
        remaining: usize,
        max_swa_append: Option<usize>,
    ) -> Option<(u32, bool)> {
        if max_swa_append == Some(0) || remaining == 0 {
            return None;
        }
        let pending = self.pending_forced_close_len();
        if pending == 0 {
            return None;
        }
        if pending > remaining {
            self.hard_stop = true;
            let stop = match &mut self.phase {
                GuardPhase::InjectingClose { queue, .. } => {
                    let s = self.protocol_tokens.hard_stop_id.or_else(|| queue.front().copied());
                    queue.clear();
                    queue.extend(s);
                    self.drain_forced_close(1).into_iter().next()
                }
                _ => None,
            };
            return stop.map(|tok| (tok, true));
        }
        self.drain_forced_close(1).into_iter().next().map(|tok| (tok, self.hard_stop))
    }
}
