//! Cross-OS killer tests for `CudaTableRingCore<O>` (all 8 mandatory suites from `dev-plan.md` §5.2
//! plus `TableRingChannel` trait-bound verification and `CAPTURE_NO_ALLOC` fail-closed teardown).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::mock_tests::harness::{MockCudaOps, TLS_CTX};
use super::*;
use crate::ple_ring::{RING_SLOTS, RingSlotError, TableRingChannel};
use core::cell::Cell;
use kernels::metal::Error;
use kernels::metal::cuda::{
    CaptureStatus, ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH,
    ERR_SLOT_UNFENCED_WRITE, enter_capture_no_alloc,
};
use kernels::step_control::StepControlBlock;
use reference::dtype::Dtype;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Barrier};

/// Non-periodic byte payload mixing high byte-index bits and `step` plus explicit IEEE-754 / BF16
/// special words (`+0.0`, `-0.0`, `+Inf`, `-Inf`, quiet/signaling NaN payloads, and +/- subnormals)
/// seeded both within the first 256 B and near the tail of large slots (so any 256 B clamp fails).
fn fill_pattern(dtype: Dtype, step: u64, byte_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; byte_len];
    let s = step as usize;
    for (i, b) in out.iter_mut().enumerate() {
        let hi = (i >> 8).wrapping_mul(0x5B) ^ (i >> 12).wrapping_mul(0xA3);
        let lo = i.wrapping_mul(17) ^ s.wrapping_mul(31) ^ (s >> 3);
        *b = (lo.wrapping_add(hi) ^ ((s.wrapping_mul(7).wrapping_add(i >> 6)) & 0xFF)) as u8;
    }
    let write_specials = |buf: &mut [u8], base_byte: usize, rot: usize| match dtype {
        Dtype::F32 => {
            const WORDS: [u32; 12] = [
                0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000,
                0x7FC0_1234, 0xFFC0_ABCD, 0x7F80_0001, 0xFF80_5678,
                0x0000_0001, 0x007F_FFFF, 0x8000_0001, 0x807F_FFFF,
            ];
            for (k, &w) in WORDS.iter().enumerate() {
                let off = base_byte + ((k + rot) % WORDS.len()) * 4;
                if off + 4 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        Dtype::F16 => {
            const WORDS: [u16; 12] = [
                0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E01, 0xFE55,
                0x7C01, 0xFC2A, 0x0001, 0x03FF, 0x8001, 0x83FF,
            ];
            for (k, &w) in WORDS.iter().enumerate() {
                let off = base_byte + ((k + rot) % WORDS.len()) * 2;
                if off + 2 <= buf.len() {
                    buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        Dtype::BF16 => {
            const WORDS: [u16; 12] = [
                0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0xFFDA,
                0x7F81, 0xFF85, 0x0001, 0x007F, 0x8001, 0x807F,
            ];
            for (k, &w) in WORDS.iter().enumerate() {
                let off = base_byte + ((k + rot) % WORDS.len()) * 2;
                if off + 2 <= buf.len() {
                    buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        Dtype::U32 => {}
    };
    write_specials(&mut out, 0, s % 12);
    if byte_len >= 512 {
        write_specials(&mut out, byte_len - 64, (s + 5) % 12);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Suite 1: 2,000-step full-payload overlap, SCB ple_slot_idx selector, ready-wait visibility,
// zero steady-state stream drains, TLS_CTX==0 worker affinity, capture & CAPTURE_NO_ALLOC guards

#[test]
fn cuda_ring_2000_step_overlap_tls_ctx_clobber_cancel_and_dtypes() {
    // Sanity-check that the 17,920 B BF16 fixture has no 256 B period.
    let probe0 = fill_pattern(Dtype::BF16, 0, 17_920);
    let probe2 = fill_pattern(Dtype::BF16, 2, 17_920);
    assert_ne!(probe0[0..256], probe0[256..512]);
    assert_ne!(probe0[256..], probe2[256..]);

    for (dtype, max_elems, borrowed) in [
        (Dtype::F32, 64, false),   // 256 B owned
        (Dtype::F16, 128, true),   // 256 B borrowed
        (Dtype::BF16, 8960, true), // Gemma 4 full 17,920 B borrowed
    ] {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let compute_q = ops.new_queue_for(&dev);
        let slot_cap = max_elems * dtype.size();
        let stride = (slot_cap + 63) & !63;
        let base_off = if borrowed { 256 } else { 0 };
        let arena = borrowed.then(|| ops.new_borrowed_buf(&dev, base_off + stride * 2 + 512, false));
        let ring = Arc::new(if let Some(ref a) = arena {
            CudaTableRingCore::new_borrowed_with_ops(
                ops.clone(), dev.clone(), compute_q.clone(), Arc::clone(a), base_off, max_elems, dtype,
            ).unwrap()
        } else {
            CudaTableRingCore::new_owned_with_ops(
                ops.clone(), dev.clone(), compute_q.clone(), max_elems, dtype,
            ).unwrap()
        });
        assert_eq!(ring.slot_capacity_bytes(), slot_cap);
        assert_eq!(ring.slot_stride_bytes(), stride);
        assert_eq!(ring.device_ring_base_offset(), base_off);
        assert_eq!(ring.transport_mode(), StagingTransportMode::CudaPinnedToGraphFixed);

        let active_bytes = slot_cap; // Full slot payload — zero 256 B clamping!
        let ring_bg = Arc::clone(&ring);
        let first_tok = std::thread::spawn(move || {
            assert_eq!(TLS_CTX.with(Cell::get), 0);
            let mut g = ring_bg.wait_and_borrow_host_slot(0, active_bytes).unwrap();
            g.write_bytes(0, &fill_pattern(dtype, 0, active_bytes)).unwrap();
            g.publish(0).unwrap()
        }).join().unwrap();

        // Missing ready-event wait check: before prepare_gpu_layer_wait, step 0's payload MUST NOT
        // yet be visible to the compute stream!
        let pre_wait = ops.read_device_slice(
            ring.device_ring_buffer().unwrap(),
            ring.slot_device_offset(0).unwrap(),
            active_bytes,
        );
        assert_ne!(pre_wait, fill_pattern(dtype, 0, active_bytes));

        let mut prev_tok = Some(first_tok);
        let mut last_wait_gen = 0u64;
        for step in 0u64..2000 {
            let cur_tok = prev_tok.take().unwrap();
            let s = CudaTableRingCore::<MockCudaOps>::slot_for_step(step);
            assert_eq!(cur_tok.slot(), s);
            let expected_pat = fill_pattern(dtype, step, active_bytes);

            let lease = ring.prepare_gpu_layer_wait(&cur_tok).unwrap();
            {
                let st = ops.st.lock().unwrap();
                let &(_ev_id, wait_gen) = st.ready_wait_log.last().expect("ready wait must be logged");
                assert!(wait_gen > last_wait_gen, "ready-event generation must advance every step");
                last_wait_gen = wait_gen;
            }
            assert!(ring.wait_and_borrow_host_slot(s, active_bytes).is_err());

            if step + 1 < 2000 {
                let next_step = step + 1;
                let next_s = CudaTableRingCore::<MockCudaOps>::slot_for_step(next_step);
                let pat = fill_pattern(dtype, next_step, active_bytes);
                let tok_next = if next_step % 500 == 0 {
                    let r = Arc::clone(&ring);
                    std::thread::spawn(move || {
                        assert_eq!(TLS_CTX.with(Cell::get), 0);
                        let mut g = r.wait_and_borrow_host_slot(next_s, active_bytes).unwrap();
                        g.write_bytes(0, &pat).unwrap();
                        g.publish(next_step).unwrap()
                    }).join().unwrap()
                } else {
                    let mut g = ring.wait_and_borrow_host_slot(next_s, active_bytes).unwrap();
                    g.write_bytes(0, &pat).unwrap();
                    g.publish(next_step).unwrap()
                };
                prev_tok = Some(tok_next);
            }

            // Drive the compute read selector end-to-end through StepControlBlock wire encoding.
            let mut scb = StepControlBlock::new(1, 0).unwrap();
            scb.step_epoch = step as u32;
            scb.set_ple_slot(cur_tok.slot()).unwrap();
            let decoded = StepControlBlock::from_bytes(&scb.to_bytes());
            let selected_slot = decoded.ple_slot_idx as usize;
            assert_eq!(selected_slot, s);

            let dev_off = ring.slot_device_offset(selected_slot).unwrap();
            let got = ops.read_device_slice(ring.device_ring_buffer().unwrap(), dev_off, active_bytes);
            assert_eq!(got, expected_pat, "0-ULP mismatch at step {step} ({dtype:?})");
            lease.mark_gpu_layer_queued().unwrap();
        }

        // Steady-state 2,000-step loop MUST perform zero stream drains before teardown!
        {
            let st = ops.st.lock().unwrap();
            assert_eq!(st.h2d_sync_calls, 0, "steady-state loop must not sync h2d_queue ({dtype:?})");
            assert_eq!(st.compute_sync_calls, 0, "steady-state loop must not sync compute_queue ({dtype:?})");
            assert_eq!(st.ready_wait_log.len(), 2000);
        }
        drop(ring);
        let st = ops.st.lock().unwrap();
        assert!(!st.leaked_on_sync_error);
        assert_eq!(st.mem_free_host, 2);
        assert_eq!(st.mem_free_dev, usize::from(!borrowed));
    }

    // Dtype / alignment / RAII abort / CaptureStatus / CAPTURE_NO_ALLOC fail-closed recovery.
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    assert!(CudaTableRingCore::new_owned_with_ops(ops.clone(), dev.clone(), cq.clone(), 16, Dtype::U32).is_err());
    let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq.clone(), 16, Dtype::F32).unwrap();
    assert!(ring.wait_and_borrow_host_slot(0, 6).is_err());
    {
        let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
        g.write_pod(0, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    }
    {
        let g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
        let _staged = g.finish_write();
    }
    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    g.write_pod(0, &[5.0_f32, 6.0, 7.0, 8.0]).unwrap();
    let tok = g.publish(10).unwrap();
    assert!(ring.wait_and_borrow_host_slot(0, 16).is_err());
    for cap_status in [CaptureStatus::Active, CaptureStatus::Invalidated] {
        ops.set_capture(&cq, cap_status);
        let copies_before = ops.st.lock().unwrap().copy_calls;
        let recs_before = ops.st.lock().unwrap().event_record_calls;
        assert_eq!(ring.prepare_gpu_layer_wait(&tok).err().unwrap(), Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
        assert_eq!(ring.cancel_published_slot(&tok).err().unwrap(), Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
        let g1 = ring.wait_and_borrow_host_slot(1, 16).unwrap();
        assert_eq!(g1.publish(11).err().unwrap(), Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
        assert_eq!(ops.st.lock().unwrap().copy_calls, copies_before);
        assert_eq!(ops.st.lock().unwrap().event_record_calls, recs_before);
        ops.set_capture(&cq, CaptureStatus::None);
    }
    ring.cancel_published_slot(&tok).unwrap();
    let tok2 = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(12).unwrap();
    let lease = ring.prepare_gpu_layer_wait(&tok2).unwrap();
    let compute_syncs_before = ops.st.lock().unwrap().compute_sync_calls;
    {
        let _no_alloc = enter_capture_no_alloc();
        assert_eq!(lease.mark_gpu_layer_queued().err().unwrap(), Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
        assert_eq!(
            ops.st.lock().unwrap().compute_sync_calls,
            compute_syncs_before,
            "lease drop inside CAPTURE_NO_ALLOC must not call queue_synchronize"
        );
    }
    assert!(ring.is_poisoned(), "failed recovery inside CAPTURE_NO_ALLOC must poison ring fail-closed");
    assert!(ring.wait_and_borrow_host_slot(0, 16).is_err());
    drop(ring);
    let st = ops.st.lock().unwrap();
    assert!(st.leaked_on_sync_error);
    assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
}

// ---------------------------------------------------------------------------------------
// Suite 2: Deterministic Publishing barriers exclude competing borrow & cancel

#[test]
fn cuda_ring_publishing_barrier_excludes_borrow_and_cancel() {
    for barrier_before_copy in [true, false] {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let ring = Arc::new(CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap());

        let tok0 = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(0).unwrap();
        ring.prepare_gpu_layer_wait(&tok0).unwrap().mark_gpu_layer_queued().unwrap();
        ops.set_all_events_complete(true);

        let enter = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        {
            let mut st = ops.st.lock().unwrap();
            if barrier_before_copy {
                st.faults.before_copy_barrier = Some((Arc::clone(&enter), Arc::clone(&release)));
            } else {
                st.faults.before_first_record_barrier = Some((Arc::clone(&enter), Arc::clone(&release)));
            }
        }
        let staged = ring.wait_and_borrow_host_slot(0, 16).unwrap().finish_write();
        let is_complete_before = ops.st.lock().unwrap().event_is_complete_calls;
        let (ring_c, ops_c, enter_c, release_c) =
            (Arc::clone(&ring), ops.clone(), Arc::clone(&enter), Arc::clone(&release));
        let handle = std::thread::spawn(move || {
            enter_c.wait();
            assert!(ring_c.wait_and_borrow_host_slot(0, 16).is_err());
            assert!(ring_c.cancel_published_slot(&tok0).is_err());
            assert_eq!(ops_c.st.lock().unwrap().event_is_complete_calls, is_complete_before);
            release_c.wait();
        });
        let tok1 = ring.publish_host_slot(staged, 1).unwrap();
        handle.join().unwrap();
        ring.prepare_gpu_layer_wait(&tok1).unwrap().mark_gpu_layer_queued().unwrap();
    }
}

// ---------------------------------------------------------------------------------------
// Suite 3: Cross-ring PublishedSlotToken & StagedHostSlot refusal

#[test]
fn cuda_ring_cross_ring_token_and_staged_handle_refused() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let ring_a = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev.clone(), cq.clone(), 16, Dtype::F32).unwrap();
    let ring_b = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap();
    assert_ne!(ring_a.ring_id(), ring_b.ring_id());

    let tok_a = ring_a.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).unwrap();
    let tok_b = ring_b.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).unwrap();
    assert_eq!((tok_a.slot(), tok_a.epoch()), (tok_b.slot(), tok_b.epoch()));

    assert_eq!(ring_b.cancel_published_slot(&tok_a).err().unwrap(), Error::InvalidArgument(ERR_PUBLISHED_TOKEN_WRONG_RING.into()));
    assert_eq!(ring_b.prepare_gpu_layer_wait(&tok_a).err().unwrap(), Error::InvalidArgument(ERR_PUBLISHED_TOKEN_WRONG_RING.into()));

    ring_a.prepare_gpu_layer_wait(&tok_a).unwrap().mark_gpu_layer_queued().unwrap();
    ring_b.prepare_gpu_layer_wait(&tok_b).unwrap().mark_gpu_layer_queued().unwrap();

    let _guard_b = ring_b.wait_and_borrow_host_slot(0, 16).unwrap();
    let staged_a = ring_a.wait_and_borrow_host_slot(0, 16).unwrap().finish_write();
    assert_eq!(
        ring_b.publish_host_slot(staged_a, 2).err().unwrap(),
        Error::InvalidArgument(ERR_STAGED_SLOT_WRONG_RING.into())
    );
    drop(_guard_b);

    let ta2 = ring_a.wait_and_borrow_host_slot(0, 16).unwrap().publish(3).unwrap();
    let tb2 = ring_b.wait_and_borrow_host_slot(0, 16).unwrap().publish(3).unwrap();
    ring_a.prepare_gpu_layer_wait(&ta2).unwrap().mark_gpu_layer_queued().unwrap();
    ring_b.prepare_gpu_layer_wait(&tb2).unwrap().mark_gpu_layer_queued().unwrap();
}

// ---------------------------------------------------------------------------------------
// Suite 4: Panic unwind after copy & during mark on BorrowedFixed quarantines & pins arena

#[test]
fn cuda_ring_unwind_after_copy_and_during_mark_quarantines_borrowed_fixed() {
    {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let arena = ops.new_borrowed_buf(&dev, 4096, false);
        let ring = CudaTableRingCore::new_borrowed_with_ops(
            ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), 64, 16, Dtype::F32,
        ).unwrap();
        {
            let mut st = ops.st.lock().unwrap();
            st.faults.panic_event_record_nth = Some(1);
            st.faults.fail_h2d_sync = true;
        }
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
            g.write_pod(0, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
            let _ = g.publish(1);
        })).is_err());
        assert!(ring.is_poisoned());
        drop(ring);
        let st = ops.st.lock().unwrap();
        assert!(st.leaked_on_sync_error);
        assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
        assert!(st.quarantined_caps >= 1);
        drop(st);
        assert!(Arc::strong_count(&arena) > 1);
        assert_eq!(
            CudaTableRingCore::new_borrowed_with_ops(ops, dev, cq, arena, 64, 16, Dtype::F32).err().unwrap(),
            Error::InvalidArgument(ERR_SLOT_OVERLAP.into())
        );
    }

    {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let arena = ops.new_borrowed_buf(&dev, 4096, false);
        let ring = CudaTableRingCore::new_borrowed_with_ops(
            ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), 128, 16, Dtype::F32,
        ).unwrap();
        let tok = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).unwrap();
        let lease = ring.prepare_gpu_layer_wait(&tok).unwrap();
        {
            let mut st = ops.st.lock().unwrap();
            st.faults.panic_record_compute_consumed = true;
            st.faults.fail_compute_sync = true;
        }
        assert!(catch_unwind(AssertUnwindSafe(move || { let _ = lease.mark_gpu_layer_queued(); })).is_err());
        assert!(ring.is_poisoned());
        drop(ring);
        let st = ops.st.lock().unwrap();
        assert!(st.leaked_on_sync_error);
        assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
        assert!(st.quarantined_caps >= 1);
        drop(st);
        assert!(Arc::strong_count(&arena) > 1);
        assert_eq!(
            CudaTableRingCore::new_borrowed_with_ops(ops, dev, cq, arena, 128, 16, Dtype::F32).err().unwrap(),
            Error::InvalidArgument(ERR_SLOT_OVERLAP.into())
        );
    }
}

// ---------------------------------------------------------------------------------------
// Suite 5: Retry fence reconciliation after cancel & recovered event_record failure

#[test]
fn cuda_ring_retry_after_cancel_and_recovered_record_error_reconciles_fence() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev.clone(), cq.clone(), 16, Dtype::F32).unwrap();

    // Path A: consume -> republish -> cancel_published_slot -> republish on SAME slot 0.
    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    g.write_bytes(0, &fill_pattern(Dtype::F32, 1, 16)).unwrap();
    let t0 = g.publish(1).unwrap();
    ring.prepare_gpu_layer_wait(&t0).unwrap().mark_gpu_layer_queued().unwrap();

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    g.write_bytes(0, &fill_pattern(Dtype::F32, 2, 16)).unwrap();
    let t1 = g.publish(2).unwrap();
    ring.cancel_published_slot(&t1).unwrap();

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    let pat3 = fill_pattern(Dtype::F32, 3, 16);
    g.write_bytes(0, &pat3).unwrap();
    let t2 = g.publish(3).unwrap();
    // Compute must NOT observe pat3 until prepare_gpu_layer_wait waits on h2d_ready_events[0].
    assert_ne!(ops.read_device_slice(ring.device_ring_buffer().unwrap(), 0, 16), pat3);
    let lease2 = ring.prepare_gpu_layer_wait(&t2).unwrap();
    assert_eq!(ops.read_device_slice(ring.device_ring_buffer().unwrap(), 0, 16), pat3);
    lease2.mark_gpu_layer_queued().unwrap();

    // Path B: consume -> republish -> recovered event_record failure (h2d sync Ok) -> borrow -> republish.
    let next_rec = ops.st.lock().unwrap().event_record_calls + 1;
    ops.st.lock().unwrap().faults.fail_event_record_nth = Some(next_rec);
    assert!(ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(4).is_err());
    ops.st.lock().unwrap().faults.fail_event_record_nth = None;
    assert!(!ring.is_poisoned());

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    let pat5 = fill_pattern(Dtype::F32, 5, 16);
    g.write_bytes(0, &pat5).unwrap();
    let t5 = g.publish(5).unwrap();
    let lease5 = ring.prepare_gpu_layer_wait(&t5).unwrap();
    assert_eq!(ops.read_device_slice(ring.device_ring_buffer().unwrap(), 0, 16), pat5);
    lease5.mark_gpu_layer_queued().unwrap();

    // Path C: Direct C0 fence check — idempotent retry allowed, wrong-stream/re-recorded event refused.
    let buf = ops.new_borrowed_buf(&dev, 512, false);
    ops.make_current(&dev).unwrap();
    let [mut cap0, _cap1] = ops.claim_two_ring_slots(&buf, 0, 128, 64).unwrap();
    let (q_a, q_b) = (ops.new_queue_for(&dev), ops.new_queue_for(&dev));
    let (ev_a, ev_b) = (ops.new_event_disable_timing(&dev).unwrap(), ops.new_event_disable_timing(&dev).unwrap());
    let pin = ops.alloc_pinned(&dev, 64).unwrap();
    ops.cap_record_compute_consumed(&mut cap0, &ev_a, &cq).unwrap();
    assert_eq!(
        ops.cap_copy_from_pinned_async(&mut cap0, 0, &pin, 0, 64, &q_a).err().unwrap(),
        Error::InvalidArgument(ERR_SLOT_UNFENCED_WRITE.into())
    );
    ops.cap_wait_compute_consumed(&mut cap0, &q_a, &ev_a).unwrap();
    ops.cap_wait_compute_consumed(&mut cap0, &q_a, &ev_a).unwrap();
    assert_eq!(
        ops.cap_wait_compute_consumed(&mut cap0, &q_a, &ev_b).err().unwrap(),
        Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into())
    );
    assert_eq!(
        ops.cap_copy_from_pinned_async(&mut cap0, 0, &pin, 0, 64, &q_b).err().unwrap(),
        Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into())
    );
    // Re-recording ev_a externally on q_b invalidates the fence generation and is refused!
    ops.event_record(&ev_a, &q_b).unwrap();
    assert_eq!(
        ops.cap_wait_compute_consumed(&mut cap0, &q_a, &ev_a).err().unwrap(),
        Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into())
    );
}

// ---------------------------------------------------------------------------------------
// Suite 6: Stale cancel & post-launch pre-record fault injection

#[test]
fn cuda_ring_stale_cancel_and_post_launch_pre_record_fault_injection() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap();
    let tok0 = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(0).unwrap();
    let lease0 = ring.prepare_gpu_layer_wait(&tok0).unwrap();
    let syncs_before = ops.st.lock().unwrap().h2d_sync_calls;
    assert!(ring.cancel_published_slot(&tok0).is_err());
    assert_eq!(ops.st.lock().unwrap().h2d_sync_calls, syncs_before);
    lease0.mark_gpu_layer_queued().unwrap();

    let tok2 = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(2).unwrap();
    assert!(ring.cancel_published_slot(&tok0).is_err());
    assert_eq!(ops.st.lock().unwrap().h2d_sync_calls, syncs_before);
    { let _lease2 = ring.prepare_gpu_layer_wait(&tok2).unwrap(); }
    assert!(!ring.is_poisoned());

    let tok3 = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(3).unwrap();
    ops.st.lock().unwrap().faults.fail_compute_sync = true;
    { let _lease3 = ring.prepare_gpu_layer_wait(&tok3).unwrap(); }
    assert!(ring.is_poisoned());
    drop(ring);
    let st = ops.st.lock().unwrap();
    assert!(st.leaked_on_sync_error);
    assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));

    for fail_make_current in [true, false] {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let arena = ops.new_borrowed_buf(&dev, 2048, false);
        let ring = CudaTableRingCore::new_borrowed_with_ops(
            ops.clone(), dev, cq, Arc::clone(&arena), 0, 16, Dtype::F32,
        ).unwrap();
        let tok = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).unwrap();
        let lease = ring.prepare_gpu_layer_wait(&tok).unwrap();
        {
            let mut st = ops.st.lock().unwrap();
            st.faults.fail_compute_sync = true;
            if fail_make_current {
                st.faults.fail_make_current = true;
            } else {
                let next_cap = st.capture_status_calls + 1;
                st.faults.fail_capture_status_nth = Some(next_cap);
            }
        }
        assert!(lease.mark_gpu_layer_queued().is_err());
        assert!(ring.is_poisoned());
        drop(ring);
        let st = ops.st.lock().unwrap();
        assert!(st.leaked_on_sync_error);
        assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
        assert!(Arc::strong_count(&arena) > 1);
    }
}

// ---------------------------------------------------------------------------------------
// Suite 7: Partial-error & Drop drain_or_leak (including Drop under CAPTURE_NO_ALLOC)

#[test]
fn cuda_ring_partial_error_and_drop_drain_or_leak_fault_injection() {
    {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap();
        ops.st.lock().unwrap().faults.fail_event_record_nth = Some(1);
        assert!(ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).is_err());
        ops.st.lock().unwrap().faults.fail_event_record_nth = None;
        let syncs_after_err = ops.st.lock().unwrap().h2d_sync_calls;
        assert!(syncs_after_err >= 1);
        let is_complete_before = ops.st.lock().unwrap().event_is_complete_calls;
        let _g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
        assert_eq!(ops.st.lock().unwrap().h2d_sync_calls, syncs_after_err + 1);
        assert_eq!(ops.st.lock().unwrap().event_is_complete_calls, is_complete_before);
    }

    {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let cq = ops.new_queue_for(&dev);
        let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap();
        {
            let mut st = ops.st.lock().unwrap();
            st.faults.fail_event_record_nth = Some(2);
            st.faults.fail_h2d_sync = true;
        }
        assert!(ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(1).is_err());
        assert!(ring.is_poisoned());
        drop(ring);
        let st = ops.st.lock().unwrap();
        assert!(st.leaked_on_sync_error);
        assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
    }

    for borrowed in [false, true] {
        for mode in ["happy", "fail_event_sync", "fail_h2d_sync", "fail_make_current", "capture_no_alloc"] {
            let ops = MockCudaOps::new();
            let dev = ops.new_device();
            let cq = ops.new_queue_for(&dev);
            let arena = borrowed.then(|| ops.new_borrowed_buf(&dev, 2048, false));
            let ring = match &arena {
                Some(a) => CudaTableRingCore::new_borrowed_with_ops(ops.clone(), dev, cq, Arc::clone(a), 0, 16, Dtype::F32).unwrap(),
                None => CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::F32).unwrap(),
            };
            let tok = ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(0).unwrap();
            ring.prepare_gpu_layer_wait(&tok).unwrap().mark_gpu_layer_queued().unwrap();
            let (h2d_before, comp_before, ev_before) = {
                let st = ops.st.lock().unwrap();
                (st.h2d_sync_calls, st.compute_sync_calls, st.event_sync_calls)
            };
            match mode {
                "fail_event_sync" => ops.st.lock().unwrap().faults.fail_event_sync = true,
                "fail_h2d_sync" => ops.st.lock().unwrap().faults.fail_h2d_sync = true,
                "fail_make_current" => ops.st.lock().unwrap().faults.fail_make_current = true,
                _ => {}
            }
            if mode == "capture_no_alloc" {
                let _no_alloc = enter_capture_no_alloc();
                drop(ring);
                let st = ops.st.lock().unwrap();
                assert_eq!((st.h2d_sync_calls, st.compute_sync_calls, st.event_sync_calls), (h2d_before, comp_before, ev_before));
                assert!(st.leaked_on_sync_error);
                assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
                continue;
            }
            drop(ring);
            let st = ops.st.lock().unwrap();
            if mode == "happy" {
                assert!(!st.leaked_on_sync_error);
                assert_eq!(st.mem_free_host, 2);
                assert_eq!(st.mem_free_dev, usize::from(!borrowed));
            } else {
                assert!(st.leaked_on_sync_error, "mode={mode} borrowed={borrowed}");
                assert_eq!((st.mem_free_host, st.mem_free_dev), (0, 0));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Suite 8: Borrowed overflow (usize::MAX & !63), exact fit, C0 guards & TableRingChannel trait bound

#[test]
fn cuda_ring_borrowed_overflow_and_c0_capability_guards() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let arena = ops.new_borrowed_buf(&dev, 256, false);

    let aligned_max = usize::MAX & !63;
    for bad_base in [aligned_max, 128 + 64, 32] {
        assert!(CudaTableRingCore::new_borrowed_with_ops(
            ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), bad_base, 16, Dtype::F32,
        ).is_err());
    }
    assert_eq!(ops.st.lock().unwrap().mem_alloc_host, 0);
    assert_eq!(arena.claimed.active_count(), 0);

    let ring = CudaTableRingCore::new_borrowed_with_ops(
        ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), 128, 16, Dtype::F32,
    ).unwrap();
    assert_eq!(ring.slot_device_offset(0).unwrap(), 128);
    assert_eq!(ring.slot_device_offset(1).unwrap(), 192);
    assert_eq!(arena.claimed.active_count(), 2);

    assert_eq!(
        CudaTableRingCore::new_borrowed_with_ops(
            ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), 128, 16, Dtype::F32,
        ).err().unwrap(),
        Error::InvalidArgument(ERR_SLOT_OVERLAP.into())
    );
    let ring_prefix = CudaTableRingCore::new_borrowed_with_ops(
        ops.clone(), dev.clone(), cq.clone(), Arc::clone(&arena), 0, 16, Dtype::F32,
    ).unwrap();
    assert_eq!(arena.claimed.active_count(), 4);
    drop(ring_prefix);
    drop(ring);
    assert_eq!(arena.claimed.active_count(), 0);

    let ro = ops.new_borrowed_buf(&dev, 256, true);
    assert!(CudaTableRingCore::new_borrowed_with_ops(ops, dev, cq, ro, 0, 16, Dtype::F32).is_err());
}

fn exercise_generic_table_ring_channel<C: TableRingChannel>(
    ch: &mut C,
    dtype: Dtype,
    elems: usize,
    publish_guard: impl Fn(C::WriteGuard<'_>, u64) -> u64,
) {
    assert_eq!(ch.transport_mode(), StagingTransportMode::CudaPinnedToGraphFixed);
    assert_eq!(ch.slot_count(), RING_SLOTS);
    assert!(!ch.is_slot_in_flight(0));
    assert!(!ch.is_slot_in_flight(1));

    // Wrong dtype, out-of-range slot, and over-capacity errors map to typed RingSlotError.
    assert!(matches!(ch.acquire_write_slot(0, Dtype::U32, elems), Err(RingSlotError::InvalidDtype(_))));
    assert!(matches!(ch.acquire_write_slot(RING_SLOTS, dtype, elems), Err(RingSlotError::SlotOutOfRange { .. })));
    assert!(matches!(ch.acquire_write_slot(0, dtype, elems + 1), Err(RingSlotError::PayloadExceedsCapacity { .. })));

    // Dropping WriteGuard without publish cleanly restores Idle.
    {
        let _g = ch.acquire_write_slot(0, dtype, elems).unwrap();
    }
    assert!(!ch.is_slot_in_flight(0));

    // Publish slot 0 -> in-flight, stale cancel/release refused, matching release_read_slot succeeds.
    let gen0 = {
        let g = ch.acquire_write_slot(0, dtype, elems).unwrap();
        publish_guard(g, 1)
    };
    assert!(ch.is_slot_in_flight(0));
    assert!(matches!(ch.acquire_write_slot(0, dtype, elems), Err(RingSlotError::SlotInFlight { slot: 0 })));
    assert!(matches!(ch.cancel_published_slot(0, gen0 + 9), Err(RingSlotError::StaleGeneration { slot: 0, .. })));
    assert!(matches!(ch.release_read_slot(0, gen0 + 9), Err(RingSlotError::StaleGeneration { slot: 0, .. })));
    ch.release_read_slot(0, gen0).unwrap();
    assert!(!ch.is_slot_in_flight(0));

    // Publish slot 1 and cancel via TableRingChannel::cancel_published_slot.
    let gen1 = {
        let g = ch.acquire_write_slot(1, dtype, elems).unwrap();
        publish_guard(g, 2)
    };
    assert!(ch.is_slot_in_flight(1));
    ch.cancel_published_slot(1, gen1).unwrap();
    assert!(!ch.is_slot_in_flight(1));
    assert!(matches!(ch.cancel_published_slot(1, gen1), Err(RingSlotError::SlotNotPublished { slot: 1 })));

    // Re-publish slot 0 after release_read_slot (exercises C0 compute fence wait -> copy -> release).
    let gen0_next = {
        let g = ch.acquire_write_slot(0, dtype, elems).unwrap();
        publish_guard(g, 3)
    };
    assert!(gen0_next > gen0);
    ch.release_read_slot(0, gen0_next).unwrap();
    assert!(!ch.is_slot_in_flight(0));
}

#[test]
fn cuda_ring_implements_table_ring_channel_trait_preserving_c0_fence_safety() {
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    fn _assert_live_impls_trait<C: TableRingChannel>() {}
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    let _ = _assert_live_impls_trait::<CudaPinnedGraphTableChannel>;

    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let mut ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::BF16).unwrap();
    exercise_generic_table_ring_channel(&mut ring, Dtype::BF16, 16, |mut g, step| {
        let pat = fill_pattern(Dtype::BF16, step, 32);
        g.write_bytes(0, &pat).unwrap();
        let (binding, tok) = g.publish_binding(step).unwrap();
        assert_eq!(binding.generation, tok.epoch());
        assert_eq!(binding.transport, StagingTransportMode::CudaPinnedToGraphFixed);
        binding.generation
    });
    assert_eq!(ops.st.lock().unwrap().ready_wait_log.len(), 2);
}
