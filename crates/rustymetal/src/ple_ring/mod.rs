//! Multi-dtype 2-slot table ring channels (`TableRingChannel`, `HostVecRingChannel`,
//! `MetalUmaTableChannel`, and `CudaTableRingCore` / `CudaPinnedGraphTableChannel`) for streamed
//! PLE/Engram staging and zero-copy publication.
//!
//! Strictly `#![deny(unsafe_code)]` and a dependency sink within `crates/rustymetal` (imports
//! only `kernels::metal`, `reference::dtype::Dtype`, and `std`) so `M2 ple_store -> M1 ple_ring`
//! adds zero SCC growth, zero `KernelsBypass`, and zero extra downward DAG paths.

#![deny(unsafe_code)]
#![allow(dead_code)]

pub mod cuda;
mod host;

#[allow(unused_imports)]
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use cuda::CudaPinnedGraphTableChannel;
#[allow(unused_imports)]
pub use cuda::{
    ComputeLaunchLease, CudaRingOps, CudaTableRingCore, DeviceRingBacking, HostSlotWriteGuard,
    PublishedSlotToken, StagedHostSlot,
};
pub use host::HostVecRingChannel;

use core::fmt;
use kernels::metal::{Error, Result as MetalResult};
use reference::dtype::Dtype;
use std::sync::Arc;

/// Fixed double-buffered slot count for PLE/Engram table rings.
pub const RING_SLOTS: usize = 2;

/// Element byte width for supported PLE/Engram table ring dtypes (`F32`/`F16`/`BF16`).
pub fn ple_ring_elem_bytes(dt: Dtype) -> MetalResult<usize> {
    match dt {
        Dtype::F32 => Ok(4),
        Dtype::F16 | Dtype::BF16 => Ok(2),
        other => Err(Error::InvalidArgument(format!(
            "ple_ring: requires float dtype (F32/F16/BF16), got {other:?}"
        ))),
    }
}

/// Transport strategy implemented by a [`TableRingChannel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StagingTransportMode {
    /// Apple Silicon UMA `Unpooled` `StorageModeShared` 2-slot ring (`EvalTicket::wait` + `Arc::get_mut`).
    MetalUmaZeroCopy,
    /// CUDA 2-device-slot pinned-to-graph-fixed ping-pong ring (`CudaPinnedGraphTableChannel`).
    CudaPinnedToGraphFixed,
    /// Pure-host 2-slot `Vec<u8>` reference/pipeline ring.
    HostReference,
}

/// Metadata describing a published slot payload.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DeviceTableBinding {
    pub slot: usize,
    pub generation: u64,
    pub dtype: Dtype,
    pub active_elems: usize,
    pub byte_len: usize,
    pub transport: StagingTransportMode,
}

/// Typed state-machine and bounds errors for [`TableRingChannel`] implementations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RingSlotError {
    InvalidDtype(Dtype),
    ByteOverflow,
    SlotOutOfRange { slot: usize },
    SlotInFlight { slot: usize },
    NoAvailableSlot,
    StaleGeneration { slot: usize, expected: u64, got: u64 },
    SlotNotPublished { slot: usize },
    SlotReaderActive { slot: usize },
    PayloadExceedsCapacity { requested: usize, capacity: usize },
    SlotStorageAliased { slot: usize, strong_count: usize },
    SlotPoisoned { slot: usize },
    StorageError(String),
}

impl fmt::Display for RingSlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDtype(dt) => write!(f, "ple_ring: requires float dtype (F32/F16/BF16), got {dt:?}"),
            Self::ByteOverflow => write!(f, "ple_ring: active_elems * dtype size overflow"),
            Self::SlotOutOfRange { slot } => write!(f, "ple_ring: slot {slot} out of range ({RING_SLOTS})"),
            Self::SlotInFlight { slot } => write!(f, "ple_ring: slot {slot} is already in flight"),
            Self::NoAvailableSlot => write!(f, "ple_ring: no free ring slot available"),
            Self::StaleGeneration { slot, expected, got } => {
                write!(f, "ple_ring: slot {slot} stale generation (expected {expected}, got {got})")
            }
            Self::SlotNotPublished { slot } => write!(f, "ple_ring: slot {slot} is not published"),
            Self::SlotReaderActive { slot } => write!(f, "ple_ring: slot {slot} has an active reader"),
            Self::PayloadExceedsCapacity { requested, capacity } => {
                write!(f, "ple_ring: payload {requested} B exceeds slot capacity {capacity} B")
            }
            Self::SlotStorageAliased { slot, strong_count } => {
                write!(f, "ple_ring: slot {slot} storage still aliased (strong_count={strong_count})")
            }
            Self::SlotPoisoned { slot } => write!(f, "ple_ring: slot {slot} is poisoned after GPU error"),
            Self::StorageError(msg) => write!(f, "ple_ring: storage error: {msg}"),
        }
    }
}

impl std::error::Error for RingSlotError {}

/// Checked byte length for `active_elems` in float `dt` (`F32`, `F16`, or `BF16`).
pub fn checked_payload_bytes(active_elems: usize, dt: Dtype) -> Result<usize, RingSlotError> {
    if !matches!(dt, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
        return Err(RingSlotError::InvalidDtype(dt));
    }
    active_elems
        .checked_mul(dt.size())
        .ok_or(RingSlotError::ByteOverflow)
}

/// Overwrite `dst` with canonical `+0.0` bits in `dt` (`Dtype::{F32, F16, BF16}`).
pub fn write_canonical_zero_span(dst: &mut [u8], dt: Dtype) -> Result<(), RingSlotError> {
    match dt {
        Dtype::F32 => {
            if !dst.len().is_multiple_of(4) {
                return Err(RingSlotError::ByteOverflow);
            }
            let z = Dtype::F32.store(0.0_f32).to_le_bytes();
            for chunk in dst.as_chunks_mut::<4>().0 {
                *chunk = z;
            }
            Ok(())
        }
        Dtype::F16 | Dtype::BF16 => {
            if !dst.len().is_multiple_of(2) {
                return Err(RingSlotError::ByteOverflow);
            }
            let z = (dt.store(0.0_f32) as u16).to_le_bytes();
            for chunk in dst.as_chunks_mut::<2>().0 {
                *chunk = z;
            }
            Ok(())
        }
        Dtype::U32 => Err(RingSlotError::InvalidDtype(dt)),
    }
}

/// Write a slice of `u32` F32 bit words into `dst` (little-endian).
pub fn write_u32_words_le(dst: &mut [u8], words: &[u32]) -> Result<(), RingSlotError> {
    let want = words.len().checked_mul(4).ok_or(RingSlotError::ByteOverflow)?;
    if dst.len() != want {
        return Err(RingSlotError::ByteOverflow);
    }
    for (chunk, &w) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_le_bytes();
    }
    Ok(())
}

/// Write a slice of `u16` F16/BF16 bit words into `dst` (little-endian).
pub fn write_u16_words_le(dst: &mut [u8], words: &[u16]) -> Result<(), RingSlotError> {
    let want = words.len().checked_mul(2).ok_or(RingSlotError::ByteOverflow)?;
    if dst.len() != want {
        return Err(RingSlotError::ByteOverflow);
    }
    for (chunk, &w) in dst.as_chunks_mut::<2>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_le_bytes();
    }
    Ok(())
}

/// Multi-dtype 2-slot ring channel contract for host/device PLE table publication.
pub trait TableRingChannel: Send {
    type WriteGuard<'a>
    where
        Self: 'a;

    fn transport_mode(&self) -> StagingTransportMode;

    fn slot_count(&self) -> usize {
        RING_SLOTS
    }

    fn is_slot_in_flight(&self, slot: usize) -> bool;

    fn acquire_write_slot(
        &mut self,
        slot: usize,
        dt: Dtype,
        active_elems: usize,
    ) -> Result<Self::WriteGuard<'_>, RingSlotError>;

    fn cancel_published_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError>;

    fn release_read_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError>;
}

/// Backing storage contract supplied by M1 `ple`/`array` (`Storage::alloc_unpooled`) or tests.
pub trait RingStorageBacking: Send + Sync {
    fn byte_len(&self) -> usize;
    fn is_unique(&self) -> bool {
        true
    }
    fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), String>;
}

/// Lifecycle state of one [`MetalUmaTableChannel`] slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MetalSlotState {
    Empty,
    Retired,
    AwaitingFence { generation: u64 },
    Poisoned,
}

struct MetalUmaSlot<S> {
    storage: Option<Arc<S>>,
    state: MetalSlotState,
    active_bytes: usize,
}

impl<S> MetalUmaSlot<S> {
    fn empty() -> Self {
        Self { storage: None, state: MetalSlotState::Empty, active_bytes: 0 }
    }
}

/// Published Metal UMA ring slot handle returned to the M1 `ple` consumer adapter.
pub struct MetalPublishedSlot<S> {
    pub binding: DeviceTableBinding,
    pub storage: Arc<S>,
}

/// 2-slot `Unpooled` `StorageModeShared` ring gated by explicit consuming `EvalTicket::wait()`
/// retirement plus `Arc::get_mut` uniqueness.
pub struct MetalUmaTableChannel<S: RingStorageBacking> {
    slot_capacity_bytes: usize,
    slots: [MetalUmaSlot<S>; RING_SLOTS],
    next_slot: usize,
    next_generation: u64,
}

impl<S: RingStorageBacking> MetalUmaTableChannel<S> {
    pub fn new(slot_capacity_bytes: usize) -> Self {
        Self {
            slot_capacity_bytes,
            slots: [MetalUmaSlot::empty(), MetalUmaSlot::empty()],
            next_slot: 0,
            next_generation: 1,
        }
    }

    pub const fn transport_mode(&self) -> StagingTransportMode {
        StagingTransportMode::MetalUmaZeroCopy
    }

    pub const fn slot_capacity_bytes(&self) -> usize {
        self.slot_capacity_bytes
    }

    pub fn slot_state(&self, slot: usize) -> Option<MetalSlotState> {
        self.slots.get(slot).map(|s| s.state)
    }

    pub fn slot_storage(&self, slot: usize) -> Option<&Arc<S>> {
        self.slots.get(slot)?.storage.as_ref()
    }

    /// Attempt to publish `payload` into an eligible (`Empty` or `Retired` with exclusive backing)
    /// slot. Returns `Ok(None)` if `payload` exceeds `slot_capacity_bytes` or neither slot is
    /// eligible (leaving existing slot identities and bytes completely untouched).
    pub fn try_publish_bytes(
        &mut self,
        dt: Dtype,
        active_elems: usize,
        payload: &[u8],
        alloc_storage: impl FnOnce(usize) -> Result<S, String>,
    ) -> Result<Option<MetalPublishedSlot<S>>, RingSlotError> {
        let byte_len = checked_payload_bytes(active_elems, dt)?;
        if payload.len() != byte_len {
            return Err(RingSlotError::ByteOverflow);
        }
        if byte_len > self.slot_capacity_bytes || self.slot_capacity_bytes == 0 {
            return Ok(None);
        }
        let chosen = (0..RING_SLOTS)
            .map(|off| (self.next_slot + off) % RING_SLOTS)
            .find(|&idx| match self.slots[idx].state {
                MetalSlotState::Empty => true,
                MetalSlotState::Retired => self.slots[idx]
                    .storage
                    .as_ref()
                    .is_some_and(|a| Arc::strong_count(a) == 1 && a.is_unique()),
                MetalSlotState::AwaitingFence { .. } | MetalSlotState::Poisoned => false,
            });
        let Some(slot_idx) = chosen else {
            return Ok(None);
        };
        if self.slots[slot_idx].storage.is_none() {
            let s = alloc_storage(self.slot_capacity_bytes).map_err(RingSlotError::StorageError)?;
            if s.byte_len() < byte_len {
                return Err(RingSlotError::PayloadExceedsCapacity {
                    requested: byte_len,
                    capacity: s.byte_len(),
                });
            }
            self.slots[slot_idx].storage = Some(Arc::new(s));
        }
        let Some(arc) = self.slots[slot_idx].storage.as_mut() else {
            return Ok(None);
        };
        if !arc.is_unique() {
            return Ok(None);
        }
        let Some(unique) = Arc::get_mut(arc) else {
            return Ok(None);
        };
        unique
            .write_bytes(0, payload)
            .map_err(RingSlotError::StorageError)?;
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.next_slot = (slot_idx + 1) % RING_SLOTS;
        self.slots[slot_idx].state = MetalSlotState::AwaitingFence { generation };
        self.slots[slot_idx].active_bytes = byte_len;
        let binding = DeviceTableBinding {
            slot: slot_idx,
            generation,
            dtype: dt,
            active_elems,
            byte_len,
            transport: StagingTransportMode::MetalUmaZeroCopy,
        };
        Ok(Some(MetalPublishedSlot { binding, storage: Arc::clone(arc) }))
    }

    /// Retire a slot after its exact matching consuming `EvalTicket::wait()` returned `Ok(())`.
    pub fn retire_generation(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        match self.slots[slot].state {
            MetalSlotState::AwaitingFence { generation: cur } if cur == generation => {
                self.slots[slot].state = MetalSlotState::Retired;
                Ok(())
            }
            MetalSlotState::AwaitingFence { generation: cur } => Err(RingSlotError::StaleGeneration {
                slot,
                expected: cur,
                got: generation,
            }),
            MetalSlotState::Poisoned => Err(RingSlotError::SlotPoisoned { slot }),
            MetalSlotState::Empty | MetalSlotState::Retired => {
                Err(RingSlotError::StaleGeneration { slot, expected: 0, got: generation })
            }
        }
    }

    /// Permanently poison a slot whose consuming `eval_submit` or `EvalTicket::wait` failed.
    pub fn poison_generation(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        match self.slots[slot].state {
            MetalSlotState::AwaitingFence { generation: cur } if cur == generation => {
                self.slots[slot].state = MetalSlotState::Poisoned;
                Ok(())
            }
            MetalSlotState::AwaitingFence { generation: cur } => Err(RingSlotError::StaleGeneration {
                slot,
                expected: cur,
                got: generation,
            }),
            MetalSlotState::Poisoned => Ok(()),
            MetalSlotState::Empty | MetalSlotState::Retired => {
                Err(RingSlotError::StaleGeneration { slot, expected: 0, got: generation })
            }
        }
    }
}

#[cfg(test)]
mod tests;
