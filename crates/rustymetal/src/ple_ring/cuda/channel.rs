//! [`TableRingChannel`] trait implementation and fail-closed `Drop` (`drain_or_leak` +
//! `CAPTURE_NO_ALLOC` guard + C0 proof clearing) for [`CudaTableRingCore`].

#![deny(unsafe_code)]
#![allow(dead_code)]

use super::ops::SlotPhase;
use super::{CudaRingOps, CudaTableRingCore, HostSlotWriteGuard, PublishedSlotToken};
use crate::ple_ring::{
    RING_SLOTS, RingSlotError, StagingTransportMode, TableRingChannel, checked_payload_bytes,
};
use reference::dtype::Dtype;
use std::sync::PoisonError;

impl<O: CudaRingOps> CudaTableRingCore<O> {
    fn lookup_published_token(
        &self,
        slot: usize,
        generation: u64,
    ) -> Result<PublishedSlotToken, RingSlotError> {
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.poisoned {
            return Err(RingSlotError::SlotPoisoned { slot });
        }
        match st.phase[slot] {
            SlotPhase::Published { epoch, step_id, active_bytes } if epoch == generation => {
                Ok(PublishedSlotToken {
                    ring_id: self.ring_id,
                    slot,
                    epoch,
                    step_id,
                    active_bytes,
                })
            }
            SlotPhase::Published { epoch, .. } => {
                Err(RingSlotError::StaleGeneration { slot, expected: epoch, got: generation })
            }
            SlotPhase::Launching { .. } => Err(RingSlotError::SlotReaderActive { slot }),
            _ => Err(RingSlotError::SlotNotPublished { slot }),
        }
    }
}

impl<O: CudaRingOps> TableRingChannel for CudaTableRingCore<O> {
    type WriteGuard<'a>
        = HostSlotWriteGuard<'a, O>
    where
        Self: 'a;

    fn transport_mode(&self) -> StagingTransportMode {
        StagingTransportMode::CudaPinnedToGraphFixed
    }

    fn is_slot_in_flight(&self, slot: usize) -> bool {
        if slot >= RING_SLOTS {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.poisoned || st.phase[slot] != SlotPhase::Idle
    }

    fn acquire_write_slot(
        &mut self,
        slot: usize,
        dt: Dtype,
        active_elems: usize,
    ) -> Result<Self::WriteGuard<'_>, RingSlotError> {
        let byte_len = checked_payload_bytes(active_elems, dt)?;
        if dt != self.dtype {
            return Err(RingSlotError::InvalidDtype(dt));
        }
        if slot >= RING_SLOTS {
            return Err(RingSlotError::SlotOutOfRange { slot });
        }
        if byte_len > self.slot_capacity_bytes {
            return Err(RingSlotError::PayloadExceedsCapacity {
                requested: byte_len,
                capacity: self.slot_capacity_bytes,
            });
        }
        {
            let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.poisoned {
                return Err(RingSlotError::SlotPoisoned { slot });
            }
            if st.phase[slot] != SlotPhase::Idle {
                return Err(RingSlotError::SlotInFlight { slot });
            }
        }
        self.wait_and_borrow_host_slot(slot, byte_len)
            .map_err(|e| RingSlotError::StorageError(e.to_string()))
    }

    fn cancel_published_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        let tok = self.lookup_published_token(slot, generation)?;
        CudaTableRingCore::cancel_published_slot(self, &tok)
            .map_err(|e| RingSlotError::StorageError(e.to_string()))
    }

    /// Release a published slot through the full C0-safe launch lease sequence
    /// (`prepare_gpu_layer_wait` + `ComputeLaunchLease::mark_gpu_layer_queued`), preserving
    /// `ring_id`, epoch checking, H2D ready-event waits, and compute-consumed fence recording.
    fn release_read_slot(&mut self, slot: usize, generation: u64) -> Result<(), RingSlotError> {
        let tok = self.lookup_published_token(slot, generation)?;
        let lease = self
            .prepare_gpu_layer_wait(&tok)
            .map_err(|e| RingSlotError::StorageError(e.to_string()))?;
        lease
            .mark_gpu_layer_queued()
            .map_err(|e| RingSlotError::StorageError(e.to_string()))
    }
}

impl<O: CudaRingOps> Drop for CudaTableRingCore<O> {
    fn drop(&mut self) {
        let Some(res) = self.resources.take() else { return };
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut compute_stream_proof: Option<O::StreamProof> = None;
        let mut compute_event_proofs: [Option<O::EventProof>; 2] = [None, None];
        let mut h2d_stream_proof: Option<O::StreamProof> = None;

        let all_drained = if st.poisoned {
            false
        } else if self.ops.check_capture_no_alloc().is_err()
            || self.ops.make_current(&res.device).is_err()
        {
            st.poisoned = true;
            false
        } else {
            let mut ok = true;
            let need_compute_stream = st.needs_compute_sync
                || st.compute_launch_uncertain[0]
                || st.compute_launch_uncertain[1]
                || (0..2).any(|s| st.device_slot_in_use[s] && !st.compute_event_valid[s]);
            if need_compute_stream {
                match self.ops.queue_synchronize(&res.compute_queue) {
                    Ok(proof) => compute_stream_proof = Some(proof),
                    Err(_) => ok = false,
                }
            }
            for (s, ev_proof_slot) in compute_event_proofs.iter_mut().enumerate() {
                if ok && st.device_slot_in_use[s] && st.compute_event_valid[s] {
                    match self.ops.event_synchronize(&res.compute_consumed_events[s]) {
                        Ok(proof) => *ev_proof_slot = Some(proof),
                        Err(_) => ok = false,
                    }
                }
            }
            if ok && (st.needs_h2d_sync || st.slot_dma_pending[0] || st.slot_dma_pending[1]) {
                match self.ops.queue_synchronize(&res.h2d_queue) {
                    Ok(proof) => h2d_stream_proof = Some(proof),
                    Err(_) => ok = false,
                }
            }
            if ok {
                for (s, ev_proof_opt) in compute_event_proofs.iter().enumerate() {
                    if let Some(cap) = st.slot_caps[s].as_mut() {
                        if let Some(ref cp) = compute_stream_proof
                            && self.ops.cap_clear_compute_with_proof(cap, cp).is_err()
                        {
                            ok = false;
                        }
                        if ok
                            && let Some(ep) = ev_proof_opt
                            && self.ops.cap_clear_compute_with_event_proof(cap, ep).is_err()
                        {
                            ok = false;
                        }
                        if ok
                            && let Some(ref hp) = h2d_stream_proof
                            && self.ops.cap_clear_h2d_with_proof(cap, hp).is_err()
                        {
                            ok = false;
                        }
                    }
                }
            }
            ok
        };

        if all_drained {
            st.slot_caps = [None, None];
            st.pinned_slots = [None, None];
            drop(st);
            drop(res);
        } else {
            st.poisoned = true;
            let caps = core::mem::take(&mut st.slot_caps);
            let leaked_pinned = core::mem::take(&mut st.pinned_slots);
            drop(st);
            for cap in caps.into_iter().flatten() {
                self.ops.cap_quarantine(cap);
            }
            self.ops.on_drain_or_leak(
                &res.device,
                &res.device_ring,
                &res.h2d_queue,
                &res.compute_queue,
            );
            core::mem::forget((leaked_pinned, res));
        }
    }
}
