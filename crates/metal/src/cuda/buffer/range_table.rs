//! C0-owned exclusive device-slot range claim table ([`SlotRangeTable`]) and ordinary write
//! coordination guard ([`OrdinaryWriteGuard`]).
//!
//! Coordinates C0 exclusive device-slot claims against both overlapping C0 claims and ordinary
//! `Buffer` destination writes/DMA/memset/GDS submissions (`active_claims == 0` fast path with
//! zero mutex acquisition, Dekker-fenced against concurrent claims, and draining overlapping prior
//! async ordinary writes before handing out an exclusive slot capability).

use crate::cuda::capture_state::BufferFlags;
use crate::{Error, Result};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

/// Pinned diagnostic for overlapping exclusive device slot claims or ordinary writes.
pub const ERR_SLOT_OVERLAP: &str = "cuda_slot: overlapping exclusive device slot range";

/// Validated exclusive byte range `[start, end)` claimed inside a [`SlotRangeTable`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotRangeClaim {
    pub start: usize,
    pub end: usize,
}

impl SlotRangeClaim {
    #[inline]
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ClaimEntry {
    start: usize,
    end: usize,
    quarantined: bool,
}

#[derive(Debug, Default)]
struct SlotRangeState {
    claimed: Vec<ClaimEntry>,
    pending_async: Vec<(usize, usize, u64)>,
    async_gen: u64,
}

fn record_pending_async(
    list: &mut Vec<(usize, usize, u64)>,
    mut start: usize,
    mut end: usize,
    mut write_gen: u64,
) {
    let mut i = 0;
    while i < list.len() {
        let (a, b, ag) = list[i];
        if start <= b && a <= end {
            start = start.min(a);
            end = end.max(b);
            write_gen = write_gen.max(ag);
            list.swap_remove(i);
        } else {
            i += 1;
        }
    }
    list.push((start, end, write_gen));
}

/// RAII scope guard held across an ordinary `Buffer` write/DMA/memset/GDS submission so concurrent
/// `claim_exclusive_slot` / `claim_two_ring_slots` calls cannot race with in-flight writes.
#[derive(Debug)]
pub struct OrdinaryWriteGuard<'a> {
    table: Option<&'a SlotRangeTable>,
}

impl OrdinaryWriteGuard<'_> {
    const fn noop() -> Self {
        Self { table: None }
    }
}

impl Drop for OrdinaryWriteGuard<'_> {
    fn drop(&mut self) {
        if let Some(table) = self.table.take()
            && table.in_flight_writes.fetch_sub(1, Ordering::SeqCst) == 1
            && table.claim_waiters.load(Ordering::SeqCst) > 0
        {
            let _lock = table.state.lock().unwrap_or_else(PoisonError::into_inner);
            table.cv.notify_all();
        }
    }
}

struct TentativeClaimRollback<'a> {
    table: &'a SlotRangeTable,
    ranges: Vec<(usize, usize)>,
    restore_untracked_async: bool,
    active: bool,
}

impl Drop for TentativeClaimRollback<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        if self.restore_untracked_async {
            self.table.has_untracked_async.store(true, Ordering::SeqCst);
        }
        let mut st = self.table.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut removed = 0usize;
        for &(s, e) in &self.ranges {
            if let Some(pos) =
                st.claimed.iter().position(|c| c.start == s && c.end == e && !c.quarantined)
            {
                st.claimed.swap_remove(pos);
                removed += 1;
            }
        }
        if removed > 0 {
            self.table.active_claims.fetch_sub(removed, Ordering::SeqCst);
        }
    }
}

/// Exclusive non-overlapping byte-range claim table owned by a device buffer backing.
///
/// Clean capability drops release their `[start, end)` interval; quarantined capabilities mark
/// their interval permanently quarantined so overlapping arena reclaims are refused forever.
#[derive(Debug, Default)]
pub struct SlotRangeTable {
    active_claims: AtomicUsize,
    in_flight_writes: AtomicUsize,
    claim_waiters: AtomicUsize,
    has_untracked_async: AtomicBool,
    state: Mutex<SlotRangeState>,
    cv: Condvar,
}

impl SlotRangeTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fast-path overlap check for ordinary destination writes (zero mutex lock when no C0 claims
    /// exist on this backing).
    pub fn check_unclaimed(&self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let Some(end) = start.checked_add(len) else {
            return Err(Error::OutOfBounds { offset: start, len, capacity: usize::MAX });
        };
        if self.active_claims.load(Ordering::SeqCst) == 0 {
            return Ok(());
        }
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.claimed.iter().any(|c| start < c.end && c.start < end) {
            return Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()));
        }
        Ok(())
    }

    /// Enter an ordinary `Buffer` destination write scope over `[start, start + len)`.
    ///
    /// Fast-pathed with zero mutex acquisition when `active_claims == 0` while Dekker-fencing
    /// against concurrent `try_claim*` calls and recording async write ranges so future claims
    /// drain overlapping outstanding async writes before taking exclusive ownership.
    pub fn begin_ordinary_write(
        &self,
        start: usize,
        len: usize,
        capacity: usize,
        is_async: bool,
    ) -> Result<OrdinaryWriteGuard<'_>> {
        if len == 0 {
            return Ok(OrdinaryWriteGuard::noop());
        }
        let Some(end) = start.checked_add(len) else {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        };
        if end > capacity {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        }
        self.in_flight_writes.fetch_add(1, Ordering::SeqCst);
        let guard = OrdinaryWriteGuard { table: Some(self) };
        if is_async {
            self.has_untracked_async.store(true, Ordering::SeqCst);
        }
        if self.active_claims.load(Ordering::SeqCst) == 0 {
            return Ok(guard);
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.claimed.iter().any(|c| start < c.end && c.start < end) {
            return Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()));
        }
        if is_async {
            st.async_gen = st.async_gen.saturating_add(1);
            let write_gen = st.async_gen;
            record_pending_async(&mut st.pending_async, start, end, write_gen);
        }
        Ok(guard)
    }

    fn try_claim_ranges_with_drain(
        &self,
        ranges_to_add: &[(usize, usize)],
        flags: &BufferFlags,
        drain_prior_async: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let overlaps = |s: usize, e: usize| st.claimed.iter().any(|c| s < c.end && c.start < e);
        if ranges_to_add.iter().any(|&(s, e)| overlaps(s, e)) {
            return Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()));
        }
        flags.check_usable()?;
        for &(start, end) in ranges_to_add {
            st.claimed.push(ClaimEntry { start, end, quarantined: false });
        }
        self.active_claims.fetch_add(ranges_to_add.len(), Ordering::SeqCst);

        self.claim_waiters.fetch_add(1, Ordering::SeqCst);
        while self.in_flight_writes.load(Ordering::SeqCst) > 0 {
            st = self.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        self.claim_waiters.fetch_sub(1, Ordering::SeqCst);

        let had_untracked = self.has_untracked_async.swap(false, Ordering::SeqCst);
        let overlaps_pending = st
            .pending_async
            .iter()
            .any(|&(a, b, _)| ranges_to_add.iter().any(|&(s, e)| s < b && a < e));
        let drain_cutoff = st.async_gen;
        if had_untracked || overlaps_pending {
            drop(st);
            let mut rollback = TentativeClaimRollback {
                table: self,
                ranges: ranges_to_add.to_vec(),
                restore_untracked_async: had_untracked,
                active: true,
            };
            drain_prior_async()?;
            rollback.active = false;
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.pending_async.retain(|&(_, _, g)| g > drain_cutoff);
        }
        Ok(())
    }

    /// Atomically claim `[start, start + len)` within `capacity` bytes, running
    /// `drain_prior_async` if any prior ordinary async write may overlap the range.
    pub fn try_claim_with_drain(
        &self,
        start: usize,
        len: usize,
        capacity: usize,
        flags: &BufferFlags,
        drain_prior_async: impl FnOnce() -> Result<()>,
    ) -> Result<SlotRangeClaim> {
        if len == 0 {
            return Err(Error::InvalidArgument("cuda_slot: slot length must be non-zero".into()));
        }
        let Some(end) = start.checked_add(len) else {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        };
        if end > capacity {
            return Err(Error::OutOfBounds { offset: start, len, capacity });
        }
        self.try_claim_ranges_with_drain(&[(start, end)], flags, drain_prior_async)?;
        Ok(SlotRangeClaim { start, end })
    }

    /// Atomically claim `[start, start + len)` within `capacity` bytes (refusing if undrained
    /// ordinary async writes exist on this backing).
    pub fn try_claim(
        &self,
        start: usize,
        len: usize,
        capacity: usize,
        flags: &BufferFlags,
    ) -> Result<SlotRangeClaim> {
        self.try_claim_with_drain(start, len, capacity, flags, || {
            Err(Error::Internal(
                "cuda_slot: outstanding async buffer writes must be drained before claiming slot"
                    .into(),
            ))
        })
    }

    /// Atomically claim two disjoint ping-pong slots `[base, base + slot_len)` and
    /// `[base + slot_stride, base + slot_stride + slot_len)` within `capacity` bytes, running
    /// `drain_prior_async` if any prior ordinary async write may overlap either slot.
    pub fn try_claim_two_with_drain(
        &self,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
        capacity: usize,
        flags: &BufferFlags,
        drain_prior_async: impl FnOnce() -> Result<()>,
    ) -> Result<[SlotRangeClaim; 2]> {
        if slot_len == 0 {
            return Err(Error::InvalidArgument("cuda_slot: slot length must be non-zero".into()));
        }
        if slot_len > slot_stride {
            return Err(Error::InvalidArgument(
                "cuda_slot: slot length exceeds slot stride".into(),
            ));
        }
        let Some(ring_bytes) = slot_stride.checked_mul(2) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: usize::MAX, capacity });
        };
        let Some(ring_end) = base_offset.checked_add(ring_bytes) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: ring_bytes, capacity });
        };
        if ring_end > capacity {
            return Err(Error::OutOfBounds { offset: base_offset, len: ring_bytes, capacity });
        }
        let Some(s0_end) = base_offset.checked_add(slot_len) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: slot_len, capacity });
        };
        let Some(s1_start) = base_offset.checked_add(slot_stride) else {
            return Err(Error::OutOfBounds { offset: base_offset, len: slot_stride, capacity });
        };
        let Some(s1_end) = s1_start.checked_add(slot_len) else {
            return Err(Error::OutOfBounds { offset: s1_start, len: slot_len, capacity });
        };
        self.try_claim_ranges_with_drain(
            &[(base_offset, s0_end), (s1_start, s1_end)],
            flags,
            drain_prior_async,
        )?;
        Ok([
            SlotRangeClaim { start: base_offset, end: s0_end },
            SlotRangeClaim { start: s1_start, end: s1_end },
        ])
    }

    /// Atomically claim two disjoint ping-pong slots (refusing if undrained async writes exist).
    pub fn try_claim_two(
        &self,
        base_offset: usize,
        slot_stride: usize,
        slot_len: usize,
        capacity: usize,
        flags: &BufferFlags,
    ) -> Result<[SlotRangeClaim; 2]> {
        self.try_claim_two_with_drain(base_offset, slot_stride, slot_len, capacity, flags, || {
            Err(Error::Internal(
                "cuda_slot: outstanding async buffer writes must be drained before claiming slot"
                    .into(),
            ))
        })
    }

    /// Release a previously claimed non-quarantined `[start, end)` interval on clean drop.
    pub fn release(&self, start: usize, end: usize) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) =
            st.claimed.iter().position(|c| c.start == start && c.end == end && !c.quarantined)
        {
            st.claimed.swap_remove(pos);
            self.active_claims.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Permanently quarantine a claimed `[start, end)` interval so it can never be released or
    /// reclaimed on this buffer backing.
    pub fn mark_quarantined(&self, start: usize, end: usize) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = st.claimed.iter_mut().find(|c| c.start == start && c.end == end) {
            entry.quarantined = true;
        }
    }

    /// Returns `true` iff `[start, end)` is permanently quarantined in this table.
    pub fn is_quarantined(&self, start: usize, end: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.claimed.iter().any(|c| c.start == start && c.end == end && c.quarantined)
    }

    /// Number of currently active (or permanently quarantined) claimed ranges.
    pub fn active_count(&self) -> usize {
        self.active_claims.load(Ordering::Acquire)
    }
}
