//! Pure-host 2-slot ring channel (`HostVecRingChannel`), borrowed RAII write guard, and
//! owned move-out producer/consumer leases (`HostWriteLease`, `HostReadLease`).

#![deny(unsafe_code)]
#![allow(dead_code)]

use super::{
    DeviceTableBinding, RING_SLOTS, RingSlotError, StagingTransportMode, TableRingChannel,
    checked_payload_bytes,
};
use reference::dtype::Dtype;
use std::sync::{Arc, Mutex, PoisonError};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HostSlotState {
    Free,
    Writing { generation: u64, dtype: Dtype, active_elems: usize, byte_len: usize },
    Published { binding: DeviceTableBinding },
    Reading { binding: DeviceTableBinding },
}

/// Pure-host 2-slot reference/pipelining channel with explicit `slot_in_flight: [bool; 2]` guard,
/// RAII write-guard unwind rollback, and move-out lease support for lock-free I/O and decode.
pub struct HostVecRingChannel {
    slot_in_flight: [bool; RING_SLOTS],
    states: [HostSlotState; RING_SLOTS],
    buffers: [Option<Vec<u8>>; RING_SLOTS],
    next_generation: u64,
}

impl HostVecRingChannel {
    pub fn new(initial_slot_bytes: usize) -> Self {
        let mk = || {
            let mut v = Vec::new();
            if initial_slot_bytes > 0 {
                v.reserve_exact(initial_slot_bytes);
            }
            Some(v)
        };
        Self {
            slot_in_flight: [false; RING_SLOTS],
            states: [HostSlotState::Free; RING_SLOTS],
            buffers: [mk(), mk()],
            next_generation: 1,
        }
    }

    fn alloc_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        g
    }

    pub fn slot_in_flight_flags(&self) -> [bool; RING_SLOTS] {
        self.slot_in_flight
    }

    pub fn published_binding(&self, slot: usize) -> Option<DeviceTableBinding> {
        match self.states.get(slot)? {
            HostSlotState::Published { binding } | HostSlotState::Reading { binding } => Some(*binding),
            _ => None,
        }
    }

    /// Borrow a published slot for reading, transitioning `Published -> Reading`.
    pub fn acquire_read_slot(
        &mut self,
        slot: usize,
        generation: u64,
    ) -> Result<(DeviceTableBinding, &[u8]), RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        let binding = match self.states[slot] {
            HostSlotState::Published { binding } if binding.generation == generation => binding,
            HostSlotState::Published { binding } => {
                return Err(RingSlotError::StaleGeneration {
                    slot,
                    expected: binding.generation,
                    got: generation,
                });
            }
            HostSlotState::Reading { binding } if binding.generation == generation => {
                return Err(RingSlotError::SlotReaderActive { slot });
            }
            HostSlotState::Reading { binding } => {
                return Err(RingSlotError::StaleGeneration {
                    slot,
                    expected: binding.generation,
                    got: generation,
                });
            }
            _ => return Err(RingSlotError::SlotNotPublished { slot }),
        };
        self.states[slot] = HostSlotState::Reading { binding };
        let buf = self.buffers[slot]
            .as_deref()
            .ok_or_else(|| RingSlotError::StorageError(format!("slot {slot} buffer missing")))?;
        let slice = buf
            .get(..binding.byte_len)
            .ok_or(RingSlotError::ByteOverflow)?;
        Ok((binding, slice))
    }

    /// Move a slot's owned `Vec<u8>` out under a mutex so producer I/O runs unlocked.
    pub fn take_write_lease(
        shared: &Arc<Mutex<Self>>,
        slot: usize,
        dt: Dtype,
        active_elems: usize,
    ) -> Result<HostWriteLease, RingSlotError> {
        let byte_len = checked_payload_bytes(active_elems, dt)?;
        let mut ring = shared.lock().unwrap_or_else(PoisonError::into_inner);
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        if ring.slot_in_flight[slot] || ring.states[slot] != HostSlotState::Free {
            return Err(RingSlotError::SlotInFlight { slot });
        }
        let mut buf = ring.buffers[slot]
            .take()
            .ok_or_else(|| RingSlotError::StorageError(format!("slot {slot} buffer detached")))?;
        buf.resize(byte_len, 0);
        let generation = ring.alloc_generation();
        ring.slot_in_flight[slot] = true;
        ring.states[slot] = HostSlotState::Writing { generation, dtype: dt, active_elems, byte_len };
        drop(ring);
        Ok(HostWriteLease {
            shared: Arc::clone(shared),
            slot,
            generation,
            dtype: dt,
            active_elems,
            byte_len,
            buf: Some(buf),
            published: false,
        })
    }

    /// Move a published slot's owned `Vec<u8>` out under a mutex so consumer decoding runs unlocked.
    pub fn take_read_lease(
        shared: &Arc<Mutex<Self>>,
        slot: usize,
        generation: u64,
    ) -> Result<HostReadLease, RingSlotError> {
        let mut ring = shared.lock().unwrap_or_else(PoisonError::into_inner);
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        let binding = match ring.states[slot] {
            HostSlotState::Published { binding } if binding.generation == generation => binding,
            HostSlotState::Published { binding } => {
                return Err(RingSlotError::StaleGeneration {
                    slot,
                    expected: binding.generation,
                    got: generation,
                });
            }
            HostSlotState::Reading { .. } => return Err(RingSlotError::SlotReaderActive { slot }),
            _ => return Err(RingSlotError::SlotNotPublished { slot }),
        };
        let buf = ring.buffers[slot]
            .take()
            .ok_or_else(|| RingSlotError::StorageError(format!("slot {slot} buffer detached")))?;
        ring.states[slot] = HostSlotState::Reading { binding };
        drop(ring);
        Ok(HostReadLease {
            shared: Arc::clone(shared),
            binding,
            buf: Some(buf),
            released: false,
        })
    }
}

/// Borrowed RAII write guard for [`HostVecRingChannel`]; aborts and clears `slot_in_flight` on drop
/// unless [`Self::publish`] succeeds.
pub struct HostVecWriteGuard<'a> {
    ring: &'a mut HostVecRingChannel,
    slot: usize,
    generation: u64,
    dtype: Dtype,
    active_elems: usize,
    byte_len: usize,
    published: bool,
}

impl HostVecWriteGuard<'_> {
    pub const fn slot(&self) -> usize {
        self.slot
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8], RingSlotError> {
        let buf = self.ring.buffers[self.slot]
            .as_mut()
            .ok_or_else(|| RingSlotError::StorageError(format!("slot {} buffer missing", self.slot)))?;
        buf.get_mut(..self.byte_len)
            .ok_or(RingSlotError::ByteOverflow)
    }

    pub fn publish(mut self) -> Result<DeviceTableBinding, RingSlotError> {
        let expected_state = HostSlotState::Writing {
            generation: self.generation,
            dtype: self.dtype,
            active_elems: self.active_elems,
            byte_len: self.byte_len,
        };
        if self.ring.states[self.slot] != expected_state {
            return Err(RingSlotError::StaleGeneration {
                slot: self.slot,
                expected: self.generation,
                got: 0,
            });
        }
        let binding = DeviceTableBinding {
            slot: self.slot,
            generation: self.generation,
            dtype: self.dtype,
            active_elems: self.active_elems,
            byte_len: self.byte_len,
            transport: StagingTransportMode::HostReference,
        };
        self.ring.states[self.slot] = HostSlotState::Published { binding };
        self.published = true;
        Ok(binding)
    }
}

impl Drop for HostVecWriteGuard<'_> {
    fn drop(&mut self) {
        if !self.published
            && matches!(
                self.ring.states[self.slot],
                HostSlotState::Writing { generation, .. } if generation == self.generation
            )
        {
            self.ring.states[self.slot] = HostSlotState::Free;
            self.ring.slot_in_flight[self.slot] = false;
        }
    }
}

impl TableRingChannel for HostVecRingChannel {
    type WriteGuard<'a> = HostVecWriteGuard<'a>;

    fn transport_mode(&self) -> StagingTransportMode {
        StagingTransportMode::HostReference
    }

    fn is_slot_in_flight(&self, slot: usize) -> bool {
        self.slot_in_flight.get(slot).copied().unwrap_or(false)
    }

    fn acquire_write_slot(
        &mut self,
        slot: usize,
        dt: Dtype,
        active_elems: usize,
    ) -> Result<Self::WriteGuard<'_>, RingSlotError> {
        let byte_len = checked_payload_bytes(active_elems, dt)?;
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        if self.slot_in_flight[slot] || self.states[slot] != HostSlotState::Free {
            return Err(RingSlotError::SlotInFlight { slot });
        }
        let buf = self.buffers[slot]
            .as_mut()
            .ok_or_else(|| RingSlotError::StorageError(format!("slot {slot} buffer detached")))?;
        if buf.len() < byte_len {
            buf.resize(byte_len, 0);
        }
        let generation = self.alloc_generation();
        self.slot_in_flight[slot] = true;
        self.states[slot] = HostSlotState::Writing { generation, dtype: dt, active_elems, byte_len };
        Ok(HostVecWriteGuard {
            ring: self,
            slot,
            generation,
            dtype: dt,
            active_elems,
            byte_len,
            published: false,
        })
    }

    fn cancel_published_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        match self.states[slot] {
            HostSlotState::Published { binding } if binding.generation == generation => {
                self.states[slot] = HostSlotState::Free;
                self.slot_in_flight[slot] = false;
                Ok(())
            }
            HostSlotState::Published { binding } => Err(RingSlotError::StaleGeneration {
                slot,
                expected: binding.generation,
                got: generation,
            }),
            HostSlotState::Reading { .. } => Err(RingSlotError::SlotReaderActive { slot }),
            _ => Err(RingSlotError::SlotNotPublished { slot }),
        }
    }

    fn release_read_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        match self.states[slot] {
            HostSlotState::Reading { binding } | HostSlotState::Published { binding }
                if binding.generation == generation =>
            {
                self.states[slot] = HostSlotState::Free;
                self.slot_in_flight[slot] = false;
                Ok(())
            }
            HostSlotState::Reading { binding } | HostSlotState::Published { binding } => {
                Err(RingSlotError::StaleGeneration {
                    slot,
                    expected: binding.generation,
                    got: generation,
                })
            }
            _ => Err(RingSlotError::SlotNotPublished { slot }),
        }
    }
}

/// Owned move-out write lease for concurrent [`HostVecRingChannel`] producer threads.
pub struct HostWriteLease {
    shared: Arc<Mutex<HostVecRingChannel>>,
    slot: usize,
    generation: u64,
    dtype: Dtype,
    active_elems: usize,
    byte_len: usize,
    buf: Option<Vec<u8>>,
    published: bool,
}

impl HostWriteLease {
    pub const fn slot(&self) -> usize {
        self.slot
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        match &mut self.buf {
            Some(b) => &mut b[..self.byte_len],
            None => &mut [],
        }
    }

    pub fn publish(mut self) -> Result<DeviceTableBinding, RingSlotError> {
        let buf = self
            .buf
            .take()
            .ok_or_else(|| RingSlotError::StorageError("write lease buffer already taken".into()))?;
        let mut ring = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let expected = HostSlotState::Writing {
            generation: self.generation,
            dtype: self.dtype,
            active_elems: self.active_elems,
            byte_len: self.byte_len,
        };
        if ring.states[self.slot] != expected {
            ring.buffers[self.slot] = Some(buf);
            return Err(RingSlotError::StaleGeneration {
                slot: self.slot,
                expected: self.generation,
                got: 0,
            });
        }
        let binding = DeviceTableBinding {
            slot: self.slot,
            generation: self.generation,
            dtype: self.dtype,
            active_elems: self.active_elems,
            byte_len: self.byte_len,
            transport: StagingTransportMode::HostReference,
        };
        ring.buffers[self.slot] = Some(buf);
        ring.states[self.slot] = HostSlotState::Published { binding };
        self.published = true;
        Ok(binding)
    }
}

impl Drop for HostWriteLease {
    fn drop(&mut self) {
        if !self.published {
            let mut ring = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(buf) = self.buf.take() {
                ring.buffers[self.slot] = Some(buf);
            }
            if matches!(
                ring.states[self.slot],
                HostSlotState::Writing { generation, .. } if generation == self.generation
            ) {
                ring.states[self.slot] = HostSlotState::Free;
                ring.slot_in_flight[self.slot] = false;
            }
        }
    }
}

/// Owned move-out read lease for concurrent [`HostVecRingChannel`] consumer threads.
pub struct HostReadLease {
    shared: Arc<Mutex<HostVecRingChannel>>,
    binding: DeviceTableBinding,
    buf: Option<Vec<u8>>,
    released: bool,
}

impl HostReadLease {
    pub const fn binding(&self) -> DeviceTableBinding {
        self.binding
    }

    pub fn as_bytes(&self) -> &[u8] {
        match &self.buf {
            Some(b) => &b[..self.binding.byte_len.min(b.len())],
            None => &[],
        }
    }

    pub fn release(mut self) -> Result<(), RingSlotError> {
        let buf = self.buf.take();
        let mut ring = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = self.binding.slot;
        if let Some(b) = buf {
            ring.buffers[slot] = Some(b);
        }
        self.released = true;
        ring.release_read_slot(slot, self.binding.generation)
    }
}

impl Drop for HostReadLease {
    fn drop(&mut self) {
        if !self.released {
            let mut ring = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let slot = self.binding.slot;
            if let Some(b) = self.buf.take() {
                ring.buffers[slot] = Some(b);
            }
            let _ = ring.release_read_slot(slot, self.binding.generation);
            self.released = true;
        }
    }
}
