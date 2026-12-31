//! Cross-OS killer tests for `CudaTableRingCore<O>` (all 8 mandatory suites from `dev-plan.md` §5.2).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::mock_tests::harness::{MockCudaOps, TLS_CTX};
use super::*;
use core::cell::Cell;
use kernels::metal::Error;
use kernels::metal::cuda::{
    CaptureStatus, ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH,
    ERR_SLOT_UNFENCED_WRITE, enter_capture_no_alloc,
};
use reference::dtype::Dtype;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Barrier};

fn fill_pattern(step: u64, byte_len: usize) -> Vec<u8> {
    (0..byte_len)
        .map(|i| ((step as usize).wrapping_mul(31).wrapping_add(i * 17) ^ (step >> 3) as usize) as u8)
        .collect()
}

// ---------------------------------------------------------------------------------------
// Suite 1: 2,000-step overlap, TLS_CTX==0 worker affinity, clobber guard, cancel, capture, dtypes

#[test]
fn cuda_ring_2000_step_overlap_tls_ctx_clobber_cancel_and_dtypes() {
    for (dtype, max_elems, borrowed) in [
        (Dtype::F32, 64, false),   // 256 B owned
        (Dtype::F16, 128, true),   // 256 B borrowed
        (Dtype::BF16, 8960, true), // Gemma 4 17,920 B borrowed
    ] {
        let ops = MockCudaOps::new();
        let dev = ops.new_device();
        let compute_q = ops.new_queue_for(&dev);
        let slot_cap = max_elems * dtype.size();
        let stride = (slot_cap + 63) & !63;
        let base_off = if borrowed { 256 } else { 0 };
        let ring = Arc::new(if borrowed {
            let arena = ops.new_borrowed_buf(&dev, base_off + stride * 2 + 512, false);
            CudaTableRingCore::new_borrowed_with_ops(
                ops.clone(), dev.clone(), compute_q.clone(), arena, base_off, max_elems, dtype,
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

        let active_bytes = slot_cap.min(256);
        let ring_bg = Arc::clone(&ring);
        let first_tok = std::thread::spawn(move || {
            assert_eq!(TLS_CTX.with(Cell::get), 0);
            let mut g = ring_bg.wait_and_borrow_host_slot(0, active_bytes).unwrap();
            g.write_bytes(0, &fill_pattern(0, active_bytes)).unwrap();
            g.publish(0).unwrap()
        }).join().unwrap();

        let mut prev_tok = Some(first_tok);
        for step in 0u64..2000 {
            let cur_tok = prev_tok.take().unwrap();
            let s = CudaTableRingCore::<MockCudaOps>::slot_for_step(step);
            assert_eq!(cur_tok.slot(), s);
            let lease = ring.prepare_gpu_layer_wait(&cur_tok).unwrap();
            assert!(ring.wait_and_borrow_host_slot(s, active_bytes).is_err());

            if step + 1 < 2000 {
                let next_step = step + 1;
                let next_s = CudaTableRingCore::<MockCudaOps>::slot_for_step(next_step);
                let pat = fill_pattern(next_step, active_bytes);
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
            let dev_off = ring.slot_device_offset(s).unwrap();
            let got = ops.read_device_slice(ring.device_ring_buffer().unwrap(), dev_off, active_bytes);
            assert_eq!(got, fill_pattern(step, active_bytes), "0-ULP mismatch at step {step} ({dtype:?})");
            lease.mark_gpu_layer_queued().unwrap();
        }
    }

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
    {
        let _no_alloc = enter_capture_no_alloc();
        assert_eq!(lease.mark_gpu_layer_queued().err().unwrap(), Error::Internal(ERR_CAPTURE_FORBIDDEN.into()));
    }
    let _g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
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
// Suite 3: Cross-ring PublishedSlotToken & StagedHostSlot refusal (Round-2 Finding 1)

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
    // Case 1: Panic right after cap_copy_from_pinned_async (during event_record) + h2d sync Err.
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

    // Case 2: Panic inside mark_gpu_layer_queued (during cap_record_compute_consumed) + compute sync Err.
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
// Suite 5: Retry fence reconciliation after cancel & recovered event_record failure (Finding 3)

#[test]
fn cuda_ring_retry_after_cancel_and_recovered_record_error_reconciles_fence() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let ring = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev.clone(), cq.clone(), 16, Dtype::F32).unwrap();

    // Path A: consume -> republish -> cancel_published_slot -> republish on SAME slot 0.
    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    g.write_bytes(0, &fill_pattern(1, 16)).unwrap();
    let t0 = g.publish(1).unwrap();
    ring.prepare_gpu_layer_wait(&t0).unwrap().mark_gpu_layer_queued().unwrap();

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    g.write_bytes(0, &fill_pattern(2, 16)).unwrap();
    let t1 = g.publish(2).unwrap();
    ring.cancel_published_slot(&t1).unwrap();

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    let pat3 = fill_pattern(3, 16);
    g.write_bytes(0, &pat3).unwrap();
    let t2 = g.publish(3).unwrap();
    assert_eq!(ops.read_device_slice(ring.device_ring_buffer().unwrap(), 0, 16), pat3);
    ring.prepare_gpu_layer_wait(&t2).unwrap().mark_gpu_layer_queued().unwrap();

    // Path B: consume -> republish -> recovered event_record failure (h2d sync Ok) -> borrow -> republish.
    let next_rec = ops.st.lock().unwrap().event_record_calls + 1;
    ops.st.lock().unwrap().faults.fail_event_record_nth = Some(next_rec);
    assert!(ring.wait_and_borrow_host_slot(0, 16).unwrap().publish(4).is_err());
    ops.st.lock().unwrap().faults.fail_event_record_nth = None;
    assert!(!ring.is_poisoned());

    let mut g = ring.wait_and_borrow_host_slot(0, 16).unwrap();
    let pat5 = fill_pattern(5, 16);
    g.write_bytes(0, &pat5).unwrap();
    let t5 = g.publish(5).unwrap();
    assert_eq!(ops.read_device_slice(ring.device_ring_buffer().unwrap(), 0, 16), pat5);
    ring.prepare_gpu_layer_wait(&t5).unwrap().mark_gpu_layer_queued().unwrap();

    // Path C: Direct C0 fence check — idempotent same-stream/same-event retry allowed,
    // wrong-stream copy and wrong-event wait refused before DMA.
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
// Suite 7: Partial-error & Drop drain_or_leak fault-injection matrix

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
        for mode in ["happy", "fail_event_sync", "fail_h2d_sync", "fail_make_current"] {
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
            match mode {
                "fail_event_sync" => ops.st.lock().unwrap().faults.fail_event_sync = true,
                "fail_h2d_sync" => ops.st.lock().unwrap().faults.fail_h2d_sync = true,
                "fail_make_current" => ops.st.lock().unwrap().faults.fail_make_current = true,
                _ => {}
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
// Suite 8: Borrowed overflow (usize::MAX & !63), exact fit, and C0 capability guards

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
