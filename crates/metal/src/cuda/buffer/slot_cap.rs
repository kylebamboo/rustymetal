//! C0-owned unforgeable compute-fence state machine ([`SlotCapCore`]), drain proof tokens
//! ([`StreamDrainProof`], [`EventDrainProof`]), and drop-time drain-or-quarantine decision logic.
//!
//! Range exclusivity and ordinary `Buffer` write coordination live in [`super::range_table`] and
//! are re-exported here so existing imports stay intact.

pub use super::range_table::{
    ERR_SLOT_OVERLAP, OrdinaryWriteGuard, SlotRangeClaim, SlotRangeTable,
};
use crate::cuda::capture_state::BufferFlags;
use crate::{Error, Result};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
use core::sync::atomic::{AtomicU64, Ordering};

/// Pinned diagnostic for H2D writes to a consumed slot without an installed compute fence.
pub const ERR_SLOT_UNFENCED_WRITE: &str = "cuda_slot: unfenced write to consumed device slot";
/// Pinned diagnostic for H2D writes whose upload stream disagrees with the installed compute fence.
pub const ERR_SLOT_STREAM_MISMATCH: &str =
    "cuda_slot: upload stream does not match installed compute fence";
/// Pinned diagnostic for waiting on an event that does not match the recorded compute consumer.
pub const ERR_SLOT_EVENT_MISMATCH: &str = "cuda_slot: fence event mismatch";

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
static NEXT_FENCE_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) fn next_fence_seq() -> u64 {
    NEXT_FENCE_SEQ.fetch_add(1, Ordering::SeqCst)
}

/// Unforgeable C0 completion proof minted ONLY after a verified `CommandQueue::synchronize`
/// (`cuStreamSynchronize == CUDA_SUCCESS`).
///
/// `drained_before_seq` is snapshotted strictly BEFORE `cuStreamSynchronize` begins, establishing
/// a strict happens-before proof for any fence/DMA operation stamped with `seq < drained_before_seq`
/// on `stream_id`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StreamDrainProof {
    stream_id: u64,
    drained_before_seq: u64,
}

impl StreamDrainProof {
    #[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
    pub(crate) const fn new(stream_id: u64, drained_before_seq: u64) -> Self {
        Self { stream_id, drained_before_seq }
    }

    #[inline]
    pub const fn stream_id(self) -> u64 {
        self.stream_id
    }

    #[inline]
    pub const fn drained_before_seq(self) -> u64 {
        self.drained_before_seq
    }
}

/// Unforgeable C0 completion proof minted ONLY after a verified `CudaEvent::synchronize`
/// (`cuEventSynchronize == CUDA_SUCCESS`) whose recording generation did not change during sync.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EventDrainProof {
    event_id: u64,
    record_gen: u64,
}

impl EventDrainProof {
    #[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
    pub(crate) const fn new(event_id: u64, record_gen: u64) -> Self {
        Self { event_id, record_gen }
    }

    #[inline]
    pub const fn event_id(self) -> u64 {
        self.event_id
    }

    #[inline]
    pub const fn record_gen(self) -> u64 {
        self.record_gen
    }
}

/// C0-private compute-fence state for a single exclusive device slot capability.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotFenceState {
    InitialUnconsumed,
    ConsumedAwaitingFence {
        compute_stream_id: u64,
        event_id: u64,
        event_record_gen: u64,
        recorded_seq: u64,
    },
    FencedForStream {
        compute_stream_id: u64,
        h2d_stream_id: u64,
        event_id: u64,
        event_record_gen: u64,
        recorded_seq: u64,
        fenced_seq: u64,
    },
    Quarantined,
}

/// Pending async H2D DMA submission tracked by C0 so drop-time cleanup drains or quarantines
/// even when no compute consumer has yet been recorded.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PendingH2dWrite {
    pub stream_id: u64,
    pub write_seq: u64,
}

/// Drop disposition decided by C0 [`SlotCapCore::resolve_drop`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotDropDisposition {
    ReleaseClean,
    QuarantineLeak,
}

/// Pure C0 state machine enforcing compute-fence ordering, exact event recording-generation
/// binding, checked bounds, idempotent same-stream/same-recording retries, proof-verified clears,
/// and drop-time drain-or-quarantine semantics.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotCapCore {
    fence: SlotFenceState,
    pending_h2d_write: Option<PendingH2dWrite>,
}

impl Default for SlotCapCore {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotCapCore {
    pub const fn new() -> Self {
        Self { fence: SlotFenceState::InitialUnconsumed, pending_h2d_write: None }
    }

    pub const fn fence_state(&self) -> SlotFenceState {
        self.fence
    }

    pub const fn pending_h2d_write(&self) -> Option<PendingH2dWrite> {
        self.pending_h2d_write
    }

    pub const fn is_busy_for_drop(&self) -> bool {
        !matches!(self.fence, SlotFenceState::InitialUnconsumed) || self.pending_h2d_write.is_some()
    }

    /// Validate `wait_compute_consumed(h2d_stream_id, event_id, event_record_gen, event_recorded_stream_id)`.
    ///
    /// Rejects externally re-recorded events (mismatched `event_record_gen` or recorded stream).
    /// Returns `Ok(true)` if the driver `cuStreamWaitEvent` must be issued, or `Ok(false)` for an
    /// idempotent same-stream / same-event-recording retry already in `FencedForStream`.
    pub fn validate_wait_compute_consumed(
        &self,
        h2d_stream_id: u64,
        event_id: u64,
        event_record_gen: u64,
        event_recorded_stream_id: Option<u64>,
    ) -> Result<bool> {
        match self.fence {
            SlotFenceState::ConsumedAwaitingFence {
                compute_stream_id,
                event_id: expected_ev,
                event_record_gen: expected_gen,
                ..
            } => {
                if event_id != expected_ev
                    || event_record_gen == 0
                    || event_record_gen != expected_gen
                    || event_recorded_stream_id != Some(compute_stream_id)
                {
                    return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
                }
                if let Some(pending) = self.pending_h2d_write
                    && pending.stream_id != h2d_stream_id
                {
                    return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
                }
                Ok(true)
            }
            SlotFenceState::FencedForStream {
                compute_stream_id,
                h2d_stream_id: expected_stream,
                event_id: expected_ev,
                event_record_gen: expected_gen,
                ..
            } => {
                if event_id != expected_ev
                    || event_record_gen == 0
                    || event_record_gen != expected_gen
                    || event_recorded_stream_id != Some(compute_stream_id)
                {
                    return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
                }
                if h2d_stream_id != expected_stream {
                    return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
                }
                if let Some(pending) = self.pending_h2d_write
                    && pending.stream_id != h2d_stream_id
                {
                    return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
                }
                Ok(false)
            }
            SlotFenceState::InitialUnconsumed => {
                Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
            }
            SlotFenceState::Quarantined => Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            )),
        }
    }

    /// Record that `cuStreamWaitEvent(h2d_stream_id, event)` succeeded for `(event_id, event_record_gen)`.
    pub fn commit_wait_compute_consumed(
        &mut self,
        h2d_stream_id: u64,
        event_id: u64,
        event_record_gen: u64,
        fenced_seq: u64,
    ) {
        if let SlotFenceState::ConsumedAwaitingFence {
            compute_stream_id,
            event_id: exp_ev,
            event_record_gen: exp_gen,
            recorded_seq,
        } = self.fence
            && exp_ev == event_id
            && exp_gen == event_record_gen
        {
            self.fence = SlotFenceState::FencedForStream {
                compute_stream_id,
                h2d_stream_id,
                event_id,
                event_record_gen,
                recorded_seq,
                fenced_seq,
            };
        }
    }

    /// Validate compute fence state and checked source/destination byte bounds before H2D DMA.
    pub fn validate_copy_from_pinned(
        &self,
        rel_dst_off: usize,
        src_off: usize,
        bytes: usize,
        src_len: usize,
        slot_len: usize,
        h2d_stream_id: u64,
    ) -> Result<()> {
        match self.fence {
            SlotFenceState::InitialUnconsumed => {}
            SlotFenceState::FencedForStream { h2d_stream_id: fenced_stream, .. }
                if fenced_stream == h2d_stream_id => {}
            SlotFenceState::FencedForStream { .. } => {
                return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
            }
            SlotFenceState::ConsumedAwaitingFence { .. } => {
                return Err(Error::InvalidArgument(ERR_SLOT_UNFENCED_WRITE.into()));
            }
            SlotFenceState::Quarantined => {
                return Err(Error::Internal(
                    "cuda_slot: device slot capability is permanently quarantined".into(),
                ));
            }
        }
        if let Some(pending) = self.pending_h2d_write
            && pending.stream_id != h2d_stream_id
        {
            return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
        }
        let Some(rel_end) = rel_dst_off.checked_add(bytes) else {
            return Err(Error::OutOfBounds { offset: rel_dst_off, len: bytes, capacity: slot_len });
        };
        if rel_end > slot_len {
            return Err(Error::OutOfBounds { offset: rel_dst_off, len: bytes, capacity: slot_len });
        }
        let Some(src_end) = src_off.checked_add(bytes) else {
            return Err(Error::OutOfBounds { offset: src_off, len: bytes, capacity: src_len });
        };
        if src_end > src_len {
            return Err(Error::OutOfBounds { offset: src_off, len: bytes, capacity: src_len });
        }
        Ok(())
    }

    /// Latch pending async H2D write after `cuMemcpyHtoDAsync_v2` succeeds.
    pub fn commit_copy_from_pinned(&mut self, h2d_stream_id: u64, write_seq: u64) {
        if !matches!(self.fence, SlotFenceState::Quarantined) {
            self.pending_h2d_write = Some(PendingH2dWrite { stream_id: h2d_stream_id, write_seq });
        }
    }

    /// Validate `record_compute_consumed` before driver `cuEventRecord`.
    ///
    /// Rejects switching to a different `compute_stream_id` while an active compute dependency
    /// remains on another stream (`ConsumedAwaitingFence` / `FencedForStream`), while preserving
    /// same-stream FIFO reuse.
    pub fn validate_record_compute_consumed(&self, compute_stream_id: u64) -> Result<()> {
        match self.fence {
            SlotFenceState::Quarantined => Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            )),
            SlotFenceState::ConsumedAwaitingFence { compute_stream_id: cur, .. }
            | SlotFenceState::FencedForStream { compute_stream_id: cur, .. }
                if cur != compute_stream_id =>
            {
                Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
            }
            SlotFenceState::InitialUnconsumed
            | SlotFenceState::ConsumedAwaitingFence { .. }
            | SlotFenceState::FencedForStream { .. } => Ok(()),
        }
    }

    /// Record that `cuEventRecord(ev, compute_queue)` succeeded at `(event_record_gen, recorded_seq)`.
    pub fn commit_record_compute_consumed(
        &mut self,
        compute_stream_id: u64,
        event_id: u64,
        event_record_gen: u64,
        recorded_seq: u64,
    ) {
        if !matches!(self.fence, SlotFenceState::Quarantined) {
            self.fence = SlotFenceState::ConsumedAwaitingFence {
                compute_stream_id,
                event_id,
                event_record_gen,
                recorded_seq,
            };
        }
    }

    /// Clear compute dependency ONLY when `drained_stream_id` matches `compute_stream_id` and
    /// `drained_before_seq > recorded_seq`.
    pub fn clear_compute_with_seq(
        &mut self,
        drained_stream_id: u64,
        drained_before_seq: u64,
    ) -> Result<bool> {
        match self.fence {
            SlotFenceState::InitialUnconsumed => Ok(false),
            SlotFenceState::Quarantined => Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            )),
            SlotFenceState::ConsumedAwaitingFence { compute_stream_id, recorded_seq, .. }
            | SlotFenceState::FencedForStream { compute_stream_id, recorded_seq, .. } => {
                if drained_stream_id != compute_stream_id {
                    return Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()));
                }
                if drained_before_seq <= recorded_seq {
                    return Err(Error::InvalidArgument(
                        "cuda_slot: stale stream drain proof predates compute consumption".into(),
                    ));
                }
                self.fence = SlotFenceState::InitialUnconsumed;
                Ok(true)
            }
        }
    }

    /// Clear compute dependency ONLY when `(event_id, record_gen)` matches the exact recorded
    /// compute-consumed event generation.
    pub fn clear_compute_with_event_gen(
        &mut self,
        event_id: u64,
        record_gen: u64,
    ) -> Result<bool> {
        match self.fence {
            SlotFenceState::InitialUnconsumed => Ok(false),
            SlotFenceState::Quarantined => Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            )),
            SlotFenceState::ConsumedAwaitingFence {
                event_id: exp_ev,
                event_record_gen: exp_gen,
                ..
            }
            | SlotFenceState::FencedForStream {
                event_id: exp_ev,
                event_record_gen: exp_gen,
                ..
            } => {
                if event_id != exp_ev || record_gen == 0 || record_gen != exp_gen {
                    return Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()));
                }
                self.fence = SlotFenceState::InitialUnconsumed;
                Ok(true)
            }
        }
    }

    /// Clear transitive compute dependency AND/OR pending H2D DMA ONLY when `drained_stream_id`
    /// matches the fenced/writing H2D stream and `drained_before_seq` strictly post-dates the wait
    /// / DMA submission. Returns `Ok(true)` iff `FencedForStream -> InitialUnconsumed`.
    pub fn clear_h2d_with_seq(
        &mut self,
        drained_stream_id: u64,
        drained_before_seq: u64,
    ) -> Result<bool> {
        if matches!(self.fence, SlotFenceState::Quarantined) {
            return Err(Error::Internal(
                "cuda_slot: device slot capability is permanently quarantined".into(),
            ));
        }
        if let Some(pending) = self.pending_h2d_write
            && pending.stream_id == drained_stream_id
            && drained_before_seq > pending.write_seq
        {
            self.pending_h2d_write = None;
        }
        if let SlotFenceState::FencedForStream { h2d_stream_id, fenced_seq, .. } = self.fence
            && h2d_stream_id == drained_stream_id
            && drained_before_seq > fenced_seq
        {
            self.fence = SlotFenceState::InitialUnconsumed;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Verify a C0 [`StreamDrainProof`] to clear compute fence state.
    pub fn clear_compute_with_proof(&mut self, proof: &StreamDrainProof) -> Result<bool> {
        self.clear_compute_with_seq(proof.stream_id, proof.drained_before_seq)
    }

    /// Verify a C0 [`EventDrainProof`] to clear compute fence state.
    pub fn clear_compute_with_event_proof(&mut self, proof: &EventDrainProof) -> Result<bool> {
        self.clear_compute_with_event_gen(proof.event_id, proof.record_gen)
    }

    /// Verify a C0 [`StreamDrainProof`] to clear H2D fence and pending H2D write state.
    pub fn clear_h2d_with_proof(&mut self, proof: &StreamDrainProof) -> Result<bool> {
        self.clear_h2d_with_seq(proof.stream_id, proof.drained_before_seq)
    }

    /// Permanently quarantine this capability.
    pub fn quarantine(&mut self) {
        self.fence = SlotFenceState::Quarantined;
    }

    /// C0 drop-time safety decision:
    /// - If already clean (`InitialUnconsumed` and no pending H2D write): releases range claim.
    /// - If busy/fenced: requires `!capture_no_alloc && try_drain()` to release; otherwise
    ///   permanently quarantines the range in `table` and poisons `flags`.
    pub fn resolve_drop(
        &mut self,
        table: &SlotRangeTable,
        claim: SlotRangeClaim,
        flags: &BufferFlags,
        capture_no_alloc: bool,
        try_drain: impl FnOnce() -> bool,
    ) -> SlotDropDisposition {
        if matches!(self.fence, SlotFenceState::Quarantined) {
            table.mark_quarantined(claim.start, claim.end);
            flags.mark_poisoned();
            return SlotDropDisposition::QuarantineLeak;
        }
        if !self.is_busy_for_drop() {
            table.release(claim.start, claim.end);
            return SlotDropDisposition::ReleaseClean;
        }
        let drained = !capture_no_alloc && try_drain();
        if drained {
            self.fence = SlotFenceState::InitialUnconsumed;
            self.pending_h2d_write = None;
            table.release(claim.start, claim.end);
            SlotDropDisposition::ReleaseClean
        } else {
            self.fence = SlotFenceState::Quarantined;
            table.mark_quarantined(claim.start, claim.end);
            flags.mark_poisoned();
            SlotDropDisposition::QuarantineLeak
        }
    }
}
