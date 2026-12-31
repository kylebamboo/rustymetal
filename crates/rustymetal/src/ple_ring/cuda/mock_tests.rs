//! In-memory cross-OS `MockCudaOps` harness exercising C0's real `SlotRangeTable` & `SlotCapCore`,
//! per-generation `h2d_ready_events` visibility tracking, `CAPTURE_NO_ALLOC` sync refusal,
//! thread-local CUDA context affinity (`TLS_CTX`), barriers, unwind hooks, and fault injection.

#![deny(unsafe_code)]

#[cfg(test)]
pub(super) mod harness {
    use super::super::*;
    use core::cell::Cell;
    use kernels::metal::copy_pod_to_bytes;
    use kernels::metal::cuda::{
        BufferFlags, CaptureStatus, SlotCapCore, SlotDropDisposition, SlotRangeClaim,
        SlotRangeTable, capture_no_alloc_active,
    };
    use kernels::metal::{Error, Pod, Result};
    use std::collections::HashMap;
    use std::sync::{Arc, Barrier, Mutex, PoisonError};

    thread_local! {
        pub(in super::super) static TLS_CTX: Cell<u64> = const { Cell::new(0) };
    }

    #[derive(Clone, Debug)]
    pub(in super::super) struct PendingH2dCopy {
        pub h2d_queue_id: u64,
        pub buf_id: u64,
        pub dst_start: usize,
        pub payload: Vec<u8>,
        pub write_seq: u64,
    }

    #[derive(Copy, Clone, Debug)]
    pub(in super::super) struct MockEventRecord {
        pub queue_id: u64,
        pub record_gen: u64,
        pub recorded_seq: u64,
    }

    #[derive(Copy, Clone, Debug)]
    pub(in super::super) struct MockStreamProof {
        pub stream_id: u64,
        pub drained_before_seq: u64,
    }

    #[derive(Copy, Clone, Debug)]
    pub(in super::super) struct MockEventProof {
        pub event_id: u64,
        pub record_gen: u64,
    }

    #[derive(Default)]
    pub(in super::super) struct MockFaults {
        pub fail_make_current: bool,
        pub fail_make_current_nth: Option<usize>,
        pub fail_event_record_nth: Option<usize>,
        pub panic_event_record_nth: Option<usize>,
        pub panic_record_compute_consumed: bool,
        pub fail_record_compute_consumed: bool,
        pub fail_h2d_sync: bool,
        pub fail_compute_sync: bool,
        pub fail_event_sync: bool,
        pub fail_capture_status_nth: Option<usize>,
        pub before_copy_barrier: Option<(Arc<Barrier>, Arc<Barrier>)>,
        pub before_first_record_barrier: Option<(Arc<Barrier>, Arc<Barrier>)>,
    }

    #[derive(Default)]
    pub(in super::super) struct MockState {
        pub next_id: u64,
        pub next_seq: u64,
        pub next_event_gen: u64,
        pub host_allocs: HashMap<u64, Vec<u8>>,
        pub device_allocs: HashMap<u64, Vec<u8>>,
        pub pending_h2d: Vec<PendingH2dCopy>,
        pub event_records: HashMap<u64, MockEventRecord>,
        /// `(waiting_queue_id, event_id) -> (record_gen, recorded_seq)` of the latest wait issued.
        pub queue_event_waits: HashMap<(u64, u64), (u64, u64)>,
        /// Ordered log of `(waiting_queue_id, event_id, record_gen)` recorded by `queue_wait_event`.
        pub ready_wait_log: Vec<(u64, u64, u64)>,
        pub queue_capture: HashMap<u64, CaptureStatus>,
        pub events_complete: HashMap<u64, bool>,
        pub mem_alloc_host: usize,
        pub mem_free_host: usize,
        pub mem_alloc_dev: usize,
        pub mem_free_dev: usize,
        pub make_current_calls: usize,
        pub copy_calls: usize,
        pub event_record_calls: usize,
        pub event_is_complete_calls: usize,
        pub event_sync_calls: usize,
        pub h2d_sync_calls: usize,
        pub compute_sync_calls: usize,
        pub capture_status_calls: usize,
        pub quarantined_caps: usize,
        pub leaked_on_sync_error: bool,
        pub h2d_queue_ids: Vec<u64>,
        pub faults: MockFaults,
    }

    impl MockState {
        fn next_id(&mut self) -> u64 {
            self.next_id += 1;
            self.next_id
        }

        fn next_seq(&mut self) -> u64 {
            self.next_seq += 1;
            self.next_seq
        }

        fn next_event_gen(&mut self) -> u64 {
            self.next_event_gen += 1;
            self.next_event_gen
        }

        fn flush_h2d_up_to(&mut self, queue_id: u64, max_seq: u64) {
            let mut remaining = Vec::new();
            let pending = core::mem::take(&mut self.pending_h2d);
            for item in pending {
                if item.h2d_queue_id == queue_id && item.write_seq <= max_seq {
                    if let Some(dev) = self.device_allocs.get_mut(&item.buf_id) {
                        let end = item.dst_start + item.payload.len();
                        dev[item.dst_start..end].copy_from_slice(&item.payload);
                    }
                } else {
                    remaining.push(item);
                }
            }
            self.pending_h2d = remaining;
        }
    }

    #[derive(Clone)]
    pub(in super::super) struct MockCudaOps {
        pub st: Arc<Mutex<MockState>>,
    }

    impl MockCudaOps {
        pub fn new() -> Self {
            Self { st: Arc::new(Mutex::new(MockState::default())) }
        }

        pub fn new_device(&self) -> MockDevice {
            let ctx_id = self.st.lock().unwrap_or_else(PoisonError::into_inner).next_id();
            MockDevice { ctx_id }
        }

        pub fn new_queue_for(&self, dev: &MockDevice) -> MockQueue {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.queue_capture.insert(id, CaptureStatus::None);
            MockQueue { id, ctx_id: dev.ctx_id }
        }

        pub fn new_borrowed_buf(
            &self,
            dev: &MockDevice,
            bytes: usize,
            read_only: bool,
        ) -> Arc<MockDeviceBuf> {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.device_allocs.insert(id, vec![0u8; bytes]);
            st.mem_alloc_dev += 1;
            Arc::new(MockDeviceBuf {
                id,
                ctx_id: dev.ctx_id,
                len: bytes,
                gpu_addr: 0x1000_0000 + id * 0x10_0000,
                read_only,
                claimed: Arc::new(SlotRangeTable::new()),
                flags: Arc::new(BufferFlags::new()),
                st: Arc::clone(&self.st),
            })
        }

        /// Return the current recording generation of `event`, if recorded.
        pub fn event_record_gen(&self, event: &MockEvent) -> Option<u64> {
            let st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            st.event_records.get(&event.id).map(|r| r.record_gen)
        }

        /// Read device bytes visible to `compute_queue` ONLY when `compute_queue` has waited on
        /// the selected slot's exact `ready_event` at exact publication generation `expected_gen`
        /// (plus any bytes already globally committed by an explicit `h2d_queue` host synchronize).
        pub fn read_compute_visible_slice(
            &self,
            compute_queue: &MockQueue,
            ready_event: &MockEvent,
            expected_gen: u64,
            buf: &MockDeviceBuf,
            off: usize,
            len: usize,
        ) -> Vec<u8> {
            let st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let mut out = st
                .device_allocs
                .get(&buf.id)
                .map(|b| b[off..off + len].to_vec())
                .unwrap_or_default();
            if out.is_empty() {
                return out;
            }
            let Some(&(waited_gen, waited_seq)) =
                st.queue_event_waits.get(&(compute_queue.id, ready_event.id))
            else {
                return out;
            };
            let Some(rec) = st.event_records.get(&ready_event.id) else {
                return out;
            };
            if waited_gen != expected_gen || rec.record_gen != expected_gen {
                return out;
            }
            for item in &st.pending_h2d {
                if item.h2d_queue_id == rec.queue_id
                    && item.buf_id == buf.id
                    && item.write_seq <= waited_seq
                {
                    let item_end = item.dst_start + item.payload.len();
                    let ov_start = off.max(item.dst_start);
                    let ov_end = (off + len).min(item_end);
                    if ov_start < ov_end {
                        let dst = &mut out[ov_start - off..ov_end - off];
                        let src =
                            &item.payload[ov_start - item.dst_start..ov_end - item.dst_start];
                        dst.copy_from_slice(src);
                    }
                }
            }
            out
        }

        fn check_ctx(&self, expected: u64) -> Result<()> {
            let cur = TLS_CTX.with(Cell::get);
            if cur != expected {
                return Err(Error::Internal(format!(
                    "CUDA_ERROR_INVALID_CONTEXT (201): expected {expected}, got {cur}"
                )));
            }
            Ok(())
        }

        pub fn set_capture(&self, q: &MockQueue, status: CaptureStatus) {
            self.st.lock().unwrap_or_else(PoisonError::into_inner).queue_capture.insert(q.id, status);
        }

        pub fn set_all_events_complete(&self, complete: bool) {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            for v in st.events_complete.values_mut() {
                *v = complete;
            }
        }
    }

    #[derive(Clone, Debug)]
    pub(in super::super) struct MockDevice {
        pub ctx_id: u64,
    }

    #[derive(Clone, Debug)]
    pub(in super::super) struct MockQueue {
        pub id: u64,
        pub ctx_id: u64,
    }

    #[derive(Clone, Debug)]
    pub(in super::super) struct MockEvent {
        pub id: u64,
        pub ctx_id: u64,
    }

    pub(in super::super) struct MockPinnedBuf {
        pub id: u64,
        pub len: usize,
        st: Arc<Mutex<MockState>>,
    }

    impl Drop for MockPinnedBuf {
        fn drop(&mut self) {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            if st.host_allocs.remove(&self.id).is_some() {
                st.mem_free_host += 1;
            }
        }
    }

    pub(in super::super) struct MockDeviceBuf {
        pub id: u64,
        pub ctx_id: u64,
        pub len: usize,
        pub gpu_addr: u64,
        pub read_only: bool,
        pub claimed: Arc<SlotRangeTable>,
        pub flags: Arc<BufferFlags>,
        st: Arc<Mutex<MockState>>,
    }

    impl Drop for MockDeviceBuf {
        fn drop(&mut self) {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            if st.device_allocs.remove(&self.id).is_some() {
                st.mem_free_dev += 1;
            }
        }
    }

    pub(in super::super) struct MockDeviceSlotCap {
        buf_id: u64,
        ctx_id: u64,
        claim: SlotRangeClaim,
        claimed: Arc<SlotRangeTable>,
        flags: Arc<BufferFlags>,
        core: SlotCapCore,
        released_or_quarantined: bool,
        st: Arc<Mutex<MockState>>,
    }

    impl Drop for MockDeviceSlotCap {
        fn drop(&mut self) {
            if self.released_or_quarantined {
                return;
            }
            self.released_or_quarantined = true;
            let disp = self.core.resolve_drop(
                &self.claimed,
                self.claim,
                &self.flags,
                capture_no_alloc_active(),
                || {
                    let st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
                    !st.faults.fail_compute_sync && !st.faults.fail_h2d_sync && !st.faults.fail_make_current
                },
            );
            if disp == SlotDropDisposition::QuarantineLeak {
                self.st.lock().unwrap_or_else(PoisonError::into_inner).quarantined_caps += 1;
            }
        }
    }

    impl CudaRingOps for MockCudaOps {
        type Device = MockDevice;
        type Queue = MockQueue;
        type Event = MockEvent;
        type PinnedBuf = MockPinnedBuf;
        type DeviceBuf = MockDeviceBuf;
        type DeviceSlotCap = MockDeviceSlotCap;
        type StreamProof = MockStreamProof;
        type EventProof = MockEventProof;

        fn make_current(&self, device: &MockDevice) -> Result<()> {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            st.make_current_calls += 1;
            let n = st.make_current_calls;
            if st.faults.fail_make_current || st.faults.fail_make_current_nth == Some(n) {
                return Err(Error::Internal("injected cuCtxSetCurrent failure".into()));
            }
            TLS_CTX.with(|c| c.set(device.ctx_id));
            Ok(())
        }

        fn alloc_pinned(&self, device: &MockDevice, bytes: usize) -> Result<MockPinnedBuf> {
            self.check_ctx(device.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.host_allocs.insert(id, vec![0u8; bytes]);
            st.mem_alloc_host += 1;
            Ok(MockPinnedBuf { id, len: bytes, st: Arc::clone(&self.st) })
        }

        fn alloc_device(&self, device: &MockDevice, bytes: usize) -> Result<MockDeviceBuf> {
            self.check_ctx(device.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.device_allocs.insert(id, vec![0u8; bytes]);
            st.mem_alloc_dev += 1;
            Ok(MockDeviceBuf {
                id,
                ctx_id: device.ctx_id,
                len: bytes,
                gpu_addr: 0x2000_0000 + id * 0x10_0000,
                read_only: false,
                claimed: Arc::new(SlotRangeTable::new()),
                flags: Arc::new(BufferFlags::new()),
                st: Arc::clone(&self.st),
            })
        }

        fn new_queue(&self, device: &MockDevice) -> Result<MockQueue> {
            self.check_ctx(device.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.queue_capture.insert(id, CaptureStatus::None);
            st.h2d_queue_ids.push(id);
            Ok(MockQueue { id, ctx_id: device.ctx_id })
        }

        fn new_event_disable_timing(&self, device: &MockDevice) -> Result<MockEvent> {
            self.check_ctx(device.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let id = st.next_id();
            st.events_complete.insert(id, true);
            Ok(MockEvent { id, ctx_id: device.ctx_id })
        }

        fn device_buf_len(&self, buf: &MockDeviceBuf) -> usize { buf.len }
        fn device_buf_gpu_address(&self, buf: &MockDeviceBuf) -> u64 { buf.gpu_addr }
        fn device_buf_is_read_only(&self, buf: &MockDeviceBuf) -> bool { buf.read_only }

        fn check_queue_device_match(&self, device: &MockDevice, queue: &MockQueue) -> Result<()> {
            if device.ctx_id != queue.ctx_id {
                return Err(Error::InvalidArgument("queue device mismatch".into()));
            }
            Ok(())
        }

        fn check_buffer_device_match(&self, device: &MockDevice, buf: &MockDeviceBuf) -> Result<()> {
            if device.ctx_id != buf.ctx_id {
                return Err(Error::InvalidArgument("buffer device mismatch".into()));
            }
            Ok(())
        }

        fn claim_two_ring_slots(
            &self,
            buf: &MockDeviceBuf,
            base_offset: usize,
            slot_stride: usize,
            slot_len: usize,
        ) -> Result<[MockDeviceSlotCap; 2]> {
            let [c0, c1] = buf.claimed.try_claim_two(base_offset, slot_stride, slot_len, buf.len, &buf.flags)?;
            let mk = |claim| MockDeviceSlotCap {
                buf_id: buf.id,
                ctx_id: buf.ctx_id,
                claim,
                claimed: Arc::clone(&buf.claimed),
                flags: Arc::clone(&buf.flags),
                core: SlotCapCore::new(),
                released_or_quarantined: false,
                st: Arc::clone(&self.st),
            };
            Ok([mk(c0), mk(c1)])
        }

        fn pinned_write_bytes(&self, pinned: &mut MockPinnedBuf, offset: usize, src: &[u8]) -> Result<()> {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let buf = st.host_allocs.get_mut(&pinned.id)
                .ok_or_else(|| Error::Internal("missing host buf".into()))?;
            buf[offset..offset + src.len()].copy_from_slice(src);
            Ok(())
        }

        fn pinned_write_pod<T: Pod>(&self, pinned: &mut MockPinnedBuf, elem_offset: usize, src: &[T]) -> Result<()> {
            let off = elem_offset * size_of::<T>();
            let bytes = core::mem::size_of_val(src);
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let buf = st.host_allocs.get_mut(&pinned.id)
                .ok_or_else(|| Error::Internal("missing host buf".into()))?;
            copy_pod_to_bytes(src, &mut buf[off..off + bytes])
        }

        fn capture_status(&self, queue: &MockQueue) -> Result<CaptureStatus> {
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            st.capture_status_calls += 1;
            let n = st.capture_status_calls;
            if st.faults.fail_capture_status_nth == Some(n) {
                return Err(Error::Internal("injected capture_status failure".into()));
            }
            Ok(*st.queue_capture.get(&queue.id).unwrap_or(&CaptureStatus::None))
        }

        fn check_capture_no_alloc(&self) -> Result<()> {
            kernels::metal::cuda::check_capture_no_alloc()
        }

        fn queue_wait_event(&self, queue: &MockQueue, event: &MockEvent) -> Result<()> {
            self.check_ctx(queue.ctx_id)?;
            if queue.ctx_id != event.ctx_id {
                return Err(Error::InvalidArgument("event context mismatch".into()));
            }
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let rec = st
                .event_records
                .get(&event.id)
                .copied()
                .ok_or_else(|| Error::InvalidArgument("waiting on unrecorded ready event".into()))?;
            st.queue_event_waits.insert((queue.id, event.id), (rec.record_gen, rec.recorded_seq));
            st.ready_wait_log.push((queue.id, event.id, rec.record_gen));
            Ok(())
        }

        fn queue_synchronize(&self, queue: &MockQueue) -> Result<MockStreamProof> {
            self.check_capture_no_alloc()?;
            self.check_ctx(queue.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            if *st.queue_capture.get(&queue.id).unwrap_or(&CaptureStatus::None) != CaptureStatus::None {
                return Err(Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
            }
            let is_h2d = st.h2d_queue_ids.contains(&queue.id);
            let drained_before_seq = st.next_seq();
            if is_h2d {
                st.h2d_sync_calls += 1;
                if st.faults.fail_h2d_sync {
                    return Err(Error::Internal("injected h2d_queue synchronize failure".into()));
                }
                st.flush_h2d_up_to(queue.id, drained_before_seq);
            } else {
                st.compute_sync_calls += 1;
                if st.faults.fail_compute_sync {
                    return Err(Error::Internal("injected compute_queue synchronize failure".into()));
                }
            }
            Ok(MockStreamProof { stream_id: queue.id, drained_before_seq })
        }

        fn event_record(&self, event: &MockEvent, queue: &MockQueue) -> Result<()> {
            self.check_ctx(queue.ctx_id)?;
            let (should_panic, should_fail, barrier) = {
                let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
                st.event_record_calls += 1;
                let n = st.event_record_calls;
                if st.faults.panic_event_record_nth == Some(n) {
                    (Some(n), None, None)
                } else if st.faults.fail_event_record_nth == Some(n) {
                    (None, Some(n), None)
                } else {
                    let record_gen = st.next_event_gen();
                    let recorded_seq = st.next_seq();
                    st.event_records.insert(
                        event.id,
                        MockEventRecord { queue_id: queue.id, record_gen, recorded_seq },
                    );
                    st.events_complete.insert(event.id, true);
                    (None, None, st.faults.before_first_record_barrier.take())
                }
            };
            if let Some(n) = should_panic {
                panic!("injected panic during event_record #{n}");
            }
            if let Some(n) = should_fail {
                return Err(Error::Internal(format!("injected event_record failure #{n}")));
            }
            if let Some((enter, release)) = barrier {
                enter.wait();
                release.wait();
            }
            Ok(())
        }

        fn event_is_complete(&self, event: &MockEvent) -> Result<bool> {
            self.check_ctx(event.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            st.event_is_complete_calls += 1;
            Ok(*st.events_complete.get(&event.id).unwrap_or(&true))
        }

        fn event_synchronize(&self, event: &MockEvent) -> Result<MockEventProof> {
            self.check_capture_no_alloc()?;
            self.check_ctx(event.ctx_id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            st.event_sync_calls += 1;
            if st.faults.fail_event_sync {
                return Err(Error::Internal("injected event_synchronize failure".into()));
            }
            st.events_complete.insert(event.id, true);
            let record_gen = st.event_records.get(&event.id).map_or(0, |r| r.record_gen);
            Ok(MockEventProof { event_id: event.id, record_gen })
        }

        fn cap_wait_compute_consumed(
            &self,
            cap: &mut MockDeviceSlotCap,
            h2d_queue: &MockQueue,
            event: &MockEvent,
        ) -> Result<()> {
            self.check_ctx(cap.ctx_id)?;
            cap.flags.check_usable()?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let (rec_gen, rec_stream) = match st.event_records.get(&event.id) {
                Some(r) => (r.record_gen, Some(r.queue_id)),
                None => (0, None),
            };
            if cap.core.validate_wait_compute_consumed(h2d_queue.id, event.id, rec_gen, rec_stream)? {
                let fenced_seq = st.next_seq();
                cap.core.commit_wait_compute_consumed(h2d_queue.id, event.id, rec_gen, fenced_seq);
            }
            Ok(())
        }

        fn cap_copy_from_pinned_async(
            &self,
            cap: &mut MockDeviceSlotCap,
            rel_dst_off: usize,
            src: &MockPinnedBuf,
            src_off: usize,
            bytes: usize,
            h2d_queue: &MockQueue,
        ) -> Result<()> {
            let barrier = self.st.lock().unwrap_or_else(PoisonError::into_inner).faults.before_copy_barrier.take();
            if let Some((enter, release)) = barrier {
                enter.wait();
                release.wait();
            }
            self.check_ctx(cap.ctx_id)?;
            cap.flags.check_usable()?;
            cap.core.validate_copy_from_pinned(rel_dst_off, src_off, bytes, src.len, cap.claim.len(), h2d_queue.id)?;
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let payload = st.host_allocs.get(&src.id)
                .ok_or_else(|| Error::Internal("missing host buf".into()))?[src_off..src_off + bytes]
                .to_vec();
            let write_seq = st.next_seq();
            let dst_start = cap.claim.start + rel_dst_off;
            st.pending_h2d.retain(|p| {
                !(p.h2d_queue_id == h2d_queue.id
                    && p.buf_id == cap.buf_id
                    && p.dst_start == dst_start
                    && p.payload.len() == payload.len())
            });
            st.pending_h2d.push(PendingH2dCopy {
                h2d_queue_id: h2d_queue.id,
                buf_id: cap.buf_id,
                dst_start,
                payload,
                write_seq,
            });
            st.copy_calls += 1;
            cap.core.commit_copy_from_pinned(h2d_queue.id, write_seq);
            Ok(())
        }

        fn cap_record_compute_consumed(
            &self,
            cap: &mut MockDeviceSlotCap,
            event: &MockEvent,
            compute_queue: &MockQueue,
        ) -> Result<()> {
            self.check_ctx(compute_queue.ctx_id)?;
            cap.flags.check_usable()?;
            cap.core.validate_record_compute_consumed(compute_queue.id)?;
            let (should_panic, should_fail) = {
                let st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
                (st.faults.panic_record_compute_consumed, st.faults.fail_record_compute_consumed)
            };
            if should_panic {
                panic!("injected panic during cap_record_compute_consumed");
            }
            if should_fail {
                return Err(Error::Internal("injected record_compute_consumed failure".into()));
            }
            let mut st = self.st.lock().unwrap_or_else(PoisonError::into_inner);
            let record_gen = st.next_event_gen();
            let recorded_seq = st.next_seq();
            st.event_records.insert(
                event.id,
                MockEventRecord { queue_id: compute_queue.id, record_gen, recorded_seq },
            );
            cap.core.commit_record_compute_consumed(compute_queue.id, event.id, record_gen, recorded_seq);
            Ok(())
        }

        fn cap_clear_compute_with_proof(
            &self,
            cap: &mut MockDeviceSlotCap,
            proof: &MockStreamProof,
        ) -> Result<bool> {
            cap.core.clear_compute_with_seq(proof.stream_id, proof.drained_before_seq)
        }

        fn cap_clear_compute_with_event_proof(
            &self,
            cap: &mut MockDeviceSlotCap,
            proof: &MockEventProof,
        ) -> Result<bool> {
            cap.core.clear_compute_with_event_gen(proof.event_id, proof.record_gen)
        }

        fn cap_clear_h2d_with_proof(
            &self,
            cap: &mut MockDeviceSlotCap,
            proof: &MockStreamProof,
        ) -> Result<bool> {
            cap.core.clear_h2d_with_seq(proof.stream_id, proof.drained_before_seq)
        }

        fn cap_quarantine(&self, mut cap: MockDeviceSlotCap) {
            cap.core.quarantine();
            cap.claimed.mark_quarantined(cap.claim.start, cap.claim.end);
            cap.flags.mark_poisoned();
            cap.released_or_quarantined = true;
            self.st.lock().unwrap_or_else(PoisonError::into_inner).quarantined_caps += 1;
            core::mem::forget(cap);
        }

        fn on_drain_or_leak_slot(&self, _pinned: &MockPinnedBuf) {
            self.st.lock().unwrap_or_else(PoisonError::into_inner).leaked_on_sync_error = true;
        }

        fn on_drain_or_leak(
            &self,
            _device: &MockDevice,
            _device_ring: &DeviceRingBacking<MockDeviceBuf>,
            _h2d_queue: &MockQueue,
            _compute_queue: &MockQueue,
        ) {
            self.st.lock().unwrap_or_else(PoisonError::into_inner).leaked_on_sync_error = true;
        }
    }
}
