//! `TableRingChannel` trait verification, cross-ring generation isolation, and mock wait-binding
//! regression tests for [`CudaTableRingCore`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::mock_tests::harness::MockCudaOps;
use super::tests::fill_pattern;
use super::*;
use crate::ple_ring::{RING_SLOTS, RingSlotError, TableRingChannel};
use reference::dtype::Dtype;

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

#[test]
fn cuda_ring_table_ring_channel_cross_ring_generations_refused_without_wait_or_drain() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let cq = ops.new_queue_for(&dev);
    let mut ring_a = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev.clone(), cq.clone(), 16, Dtype::BF16).unwrap();
    let mut ring_b = CudaTableRingCore::new_owned_with_ops(ops.clone(), dev, cq, 16, Dtype::BF16).unwrap();

    // Both fresh rings publish slot 0 at equal local step count (step = 1).
    let gen_a = {
        let mut g = TableRingChannel::acquire_write_slot(&mut ring_a, 0, Dtype::BF16, 16).unwrap();
        g.write_bytes(0, &fill_pattern(Dtype::BF16, 1, 32)).unwrap();
        g.publish_binding(1).unwrap().0.generation
    };
    let gen_b = {
        let mut g = TableRingChannel::acquire_write_slot(&mut ring_b, 0, Dtype::BF16, 16).unwrap();
        g.write_bytes(0, &fill_pattern(Dtype::BF16, 1, 32)).unwrap();
        g.publish_binding(1).unwrap().0.generation
    };
    assert_ne!(gen_a, gen_b, "fresh rings at equal local step counts must emit distinct generations");

    let (waits_before, h2d_syncs_before, comp_syncs_before, ev_syncs_before) = {
        let st = ops.st.lock().unwrap();
        (st.ready_wait_log.len(), st.h2d_sync_calls, st.compute_sync_calls, st.event_sync_calls)
    };

    // Passing ring A's generation to ring B via BOTH TableRingChannel methods must fail with
    // StaleGeneration, leave ring B published, and perform ZERO waits or drains.
    assert_eq!(
        TableRingChannel::cancel_published_slot(&mut ring_b, 0, gen_a),
        Err(RingSlotError::StaleGeneration { slot: 0, expected: gen_b, got: gen_a })
    );
    assert_eq!(
        TableRingChannel::release_read_slot(&mut ring_b, 0, gen_a),
        Err(RingSlotError::StaleGeneration { slot: 0, expected: gen_b, got: gen_a })
    );
    assert!(TableRingChannel::is_slot_in_flight(&ring_b, 0));
    {
        let st = ops.st.lock().unwrap();
        assert_eq!(st.ready_wait_log.len(), waits_before, "cross-ring refusal must issue zero waits");
        assert_eq!(st.h2d_sync_calls, h2d_syncs_before, "cross-ring refusal must issue zero H2D drains");
        assert_eq!(st.compute_sync_calls, comp_syncs_before, "cross-ring refusal must issue zero compute drains");
        assert_eq!(st.event_sync_calls, ev_syncs_before, "cross-ring refusal must issue zero event drains");
    }

    // Matching generations release/cancel each ring cleanly.
    TableRingChannel::release_read_slot(&mut ring_b, 0, gen_b).unwrap();
    assert!(!TableRingChannel::is_slot_in_flight(&ring_b, 0));
    TableRingChannel::cancel_published_slot(&mut ring_a, 0, gen_a).unwrap();
    assert!(!TableRingChannel::is_slot_in_flight(&ring_a, 0));
}

#[test]
fn cuda_ring_mock_rejects_wrong_queue_and_wrong_event_wait_substitutions() {
    let ops = MockCudaOps::new();
    let dev = ops.new_device();
    let compute_q = ops.new_queue_for(&dev);
    let ring = CudaTableRingCore::new_owned_with_ops(
        ops.clone(),
        dev.clone(),
        compute_q.clone(),
        64,
        Dtype::BF16,
    )
    .unwrap();
    let active_bytes = 64 * Dtype::BF16.size();

    let pat0 = fill_pattern(Dtype::BF16, 0, active_bytes);
    let mut g0 = ring.wait_and_borrow_host_slot(0, active_bytes).unwrap();
    g0.write_bytes(0, &pat0).unwrap();
    let tok0 = g0.publish(0).unwrap();

    let h2d_q = ring.test_h2d_queue().unwrap().clone();
    let ready_ev = ring.test_h2d_ready_event(0).unwrap().clone();
    let host_free_ev = ring.test_h2d_host_free_event(0).unwrap().clone();
    let cur_gen = ops.event_record_gen(&ready_ev).unwrap();
    let host_free_gen = ops.event_record_gen(&host_free_ev).unwrap();
    let dev_buf = ring.device_ring_buffer().unwrap();
    let off0 = ring.slot_device_offset(0).unwrap();

    // Baseline: before any wait, compute_queue must NOT observe pat0.
    assert_ne!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, cur_gen, dev_buf, off0, active_bytes),
        pat0
    );

    // Regression 1: redirecting the ready-event wait onto h2d_queue MUST NOT expose DMA bytes to
    // compute_queue and MUST NOT match the expected (compute_queue_id, ready_event_id, cur_gen) log.
    ops.make_current(&dev).unwrap();
    ops.queue_wait_event(&h2d_q, &ready_ev).unwrap();
    assert_eq!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(h2d_q.id, ready_ev.id, cur_gen))
    );
    assert_ne!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(compute_q.id, ready_ev.id, cur_gen))
    );
    assert_ne!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, cur_gen, dev_buf, off0, active_bytes),
        pat0,
        "wrong-queue wait on h2d_queue must not make DMA bytes visible to compute_queue"
    );

    // Regression 2: substituting h2d_host_free_events[0] on compute_queue MUST NOT expose DMA
    // bytes bound to h2d_ready_events[0] and MUST NOT match the expected log tuple.
    ops.queue_wait_event(&compute_q, &host_free_ev).unwrap();
    assert_eq!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(compute_q.id, host_free_ev.id, host_free_gen))
    );
    assert_ne!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(compute_q.id, ready_ev.id, cur_gen))
    );
    assert_ne!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, cur_gen, dev_buf, off0, active_bytes),
        pat0,
        "wrong-event wait on host_free_event must not satisfy ready_event visibility"
    );

    // Genuine prepare_gpu_layer_wait logs exact (compute_queue_id, ready_event_id, cur_gen) and
    // exposes pat0 bit-for-bit to compute_queue.
    let lease0 = ring.prepare_gpu_layer_wait(&tok0).unwrap();
    assert_eq!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(compute_q.id, ready_ev.id, cur_gen))
    );
    assert_eq!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, cur_gen, dev_buf, off0, active_bytes),
        pat0
    );
    lease0.mark_gpu_layer_queued().unwrap();

    // Republish slot 0 with a new generation: prior wait on cur_gen MUST NOT expose pat2 until
    // prepare_gpu_layer_wait waits on the new generation gen2.
    let pat2 = fill_pattern(Dtype::BF16, 2, active_bytes);
    let mut g2 = ring.wait_and_borrow_host_slot(0, active_bytes).unwrap();
    g2.write_bytes(0, &pat2).unwrap();
    let tok2 = g2.publish(2).unwrap();
    let gen2 = ops.event_record_gen(&ready_ev).unwrap();
    assert!(gen2 > cur_gen);
    assert_ne!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, gen2, dev_buf, off0, active_bytes),
        pat2,
        "stale ready_event wait generation must not expose newly published payload"
    );
    let lease2 = ring.prepare_gpu_layer_wait(&tok2).unwrap();
    assert_eq!(
        ops.st.lock().unwrap().ready_wait_log.last(),
        Some(&(compute_q.id, ready_ev.id, gen2))
    );
    assert_eq!(
        ops.read_compute_visible_slice(&compute_q, &ready_ev, gen2, dev_buf, off0, active_bytes),
        pat2
    );
    lease2.mark_gpu_layer_queued().unwrap();
}
