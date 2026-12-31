#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::array::UnpooledArrayStorage;
use crate::offload::OffloadWeightFormat;
use crate::ple::PleTable;
use crate::ple_store::PleTensorDescriptor;
use crate::tmp_path::TmpPath;
use crate::{Array, BinaryOp, Device, Dtype, Error};
use std::sync::Mutex;

#[test]
fn host_ring_refuses_overwrite_until_matching_read_release() {
    let mut ring = HostVecRingChannel::new(64);
    assert_eq!(ring.transport_mode(), StagingTransportMode::HostReference);
    assert_eq!(ring.slot_in_flight_flags(), [false, false]);

    // 1. Acquire slot 0 -> Writing; double acquire of slot 0 fails; opposite slot 1 succeeds.
    {
        let mut g0 = ring.acquire_write_slot(0, Dtype::F32, 4).unwrap();
        let gen0 = g0.generation();
        write_u32_words_le(g0.as_mut_bytes().unwrap(), &[1, 2, 3, 4]).unwrap();
        // Drop guard without publish -> RAII unwind rollback frees slot 0!
        let _ = gen0;
    }
    assert_eq!(ring.slot_in_flight_flags(), [false, false]);

    // 2. Acquire + publish slot 0, verify double acquire refused while Published.
    let b0 = {
        let mut g0 = ring.acquire_write_slot(0, Dtype::F32, 4).unwrap();
        write_u32_words_le(g0.as_mut_bytes().unwrap(), &[10, 20, 30, 40]).unwrap();
        g0.publish().unwrap()
    };
    assert_eq!(ring.slot_in_flight_flags(), [true, false]);
    assert!(matches!(
        ring.acquire_write_slot(0, Dtype::F32, 4),
        Err(RingSlotError::SlotInFlight { slot: 0 })
    ));

    // Opposite slot 1 can progress independently.
    let b1 = {
        let mut g1 = ring.acquire_write_slot(1, Dtype::BF16, 4).unwrap();
        write_u16_words_le(g1.as_mut_bytes().unwrap(), &[0x3f80, 0x4000, 0x4040, 0x4080]).unwrap();
        g1.publish().unwrap()
    };
    assert_eq!(ring.slot_in_flight_flags(), [true, true]);

    // 3. Stale cancel / out-of-range release refused.
    assert!(matches!(
        ring.cancel_published_slot(0, b0.generation + 99),
        Err(RingSlotError::StaleGeneration { slot: 0, .. })
    ));
    assert!(matches!(
        ring.release_read_slot(RING_SLOTS, b0.generation),
        Err(RingSlotError::SlotOutOfRange { slot: 2 })
    ));

    // 4. Matching cancel_published_slot rolls back slot 1 while no reader owns it.
    ring.cancel_published_slot(1, b1.generation).unwrap();
    assert_eq!(ring.slot_in_flight_flags(), [true, false]);
    // Stale cancel on now-free slot 1 fails.
    assert!(matches!(
        ring.cancel_published_slot(1, b1.generation),
        Err(RingSlotError::SlotNotPublished { slot: 1 })
    ));

    // 5. Reader acquires slot 0 -> Published -> Reading; cancel while reader active is refused!
    let (rb, bytes) = ring.acquire_read_slot(0, b0.generation).unwrap();
    assert_eq!(rb, b0);
    assert_eq!(bytes.len(), 16);
    assert!(matches!(
        ring.cancel_published_slot(0, b0.generation),
        Err(RingSlotError::SlotReaderActive { slot: 0 })
    ));
    assert!(matches!(
        ring.acquire_write_slot(0, Dtype::F32, 4),
        Err(RingSlotError::SlotInFlight { slot: 0 })
    ));
    // Stale release cannot clear slot 0.
    assert!(matches!(
        ring.release_read_slot(0, b0.generation + 1),
        Err(RingSlotError::StaleGeneration { slot: 0, .. })
    ));

    // 6. Matching read release frees slot 0 -> reuse succeeds with a higher generation.
    ring.release_read_slot(0, b0.generation).unwrap();
    assert_eq!(ring.slot_in_flight_flags(), [false, false]);
    let b0_next = {
        let mut g0 = ring.acquire_write_slot(0, Dtype::F16, 4).unwrap();
        write_canonical_zero_span(g0.as_mut_bytes().unwrap(), Dtype::F16).unwrap();
        g0.publish().unwrap()
    };
    assert!(b0_next.generation > b0.generation);
    ring.release_read_slot(0, b0_next.generation).unwrap();
    assert_eq!(ring.slot_in_flight_flags(), [false, false]);
}

#[test]
fn metal_uma_adapter_third_publish_requires_successful_retirement() {
    let path = TmpPath::new("ple-metal-ring-retire", "table.bin");
    let rows = 8usize;
    let cols = 4usize;
    let mut raw = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        for c in 0..cols {
            let v = ((r + 1) * 10 + c + 1) as f32;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&path, &raw).unwrap();
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "per_layer_token_embd.weight".into(),
        shard_path: path.to_path_buf(),
        data_offset: 0,
        rows,
        cols,
        row_bytes: cols * 4,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    };
    let table = PleTable::from_streamed_descriptor(desc, 0, Dtype::F32, u64::MAX).unwrap();
    let add_one = |rows_arr: &Array| -> crate::Result<(Vec<Array>, Array)> {
        let one = Array::scalar(1.0_f32, rows_arr.device())?;
        let sum = rows_arr.try_binary(&one, BinaryOp::Add)?;
        Ok((vec![sum.clone()], sum))
    };

    // Case A: Abandon both slots without retirement -> drop ALL Array aliases -> 3rd publish MUST
    // use owned storage, leaving both ring slot identities and old bytes intact.
    {
        let ring = Mutex::new(MetalUmaTableChannel::<UnpooledArrayStorage>::new(16 * 1024));
        let t0 = table.submit_step_rows(0, &[Some(0)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out0 = t0
            .finish_with_metal_consumer_for_test(Device::Gpu, &ring, add_one, true, |t| t.wait())
            .unwrap();
        let b0 = out0.ring_binding.expect("slot 0 used");
        assert_eq!(b0.slot, 0);
        drop(out0);

        let t1 = table.submit_step_rows(0, &[Some(1)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out1 = t1
            .finish_with_metal_consumer_for_test(Device::Gpu, &ring, add_one, true, |t| t.wait())
            .unwrap();
        let b1 = out1.ring_binding.expect("slot 1 used");
        assert_eq!(b1.slot, 1);
        drop(out1);

        let (id0_before, id1_before, bytes0_before, bytes1_before) = {
            let ch = ring.lock().unwrap();
            assert_eq!(ch.slot_state(0), Some(MetalSlotState::AwaitingFence { generation: b0.generation }));
            assert_eq!(ch.slot_state(1), Some(MetalSlotState::AwaitingFence { generation: b1.generation }));
            let s0 = ch.slot_storage(0).unwrap();
            let s1 = ch.slot_storage(1).unwrap();
            (
                s0.storage_id(),
                s1.storage_id(),
                s0.read_bytes(0, cols * 4).unwrap(),
                s1.read_bytes(0, cols * 4).unwrap(),
            )
        };

        let t2 = table.submit_step_rows(0, &[Some(2)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out2 = t2.finish_with_metal_consumer(Device::Gpu, &ring, add_one).unwrap();
        assert!(out2.ring_binding.is_none(), "3rd publish must use owned fallback");
        assert_ne!(out2.rows_storage_id, Some(id0_before));
        assert_ne!(out2.rows_storage_id, Some(id1_before));
        assert_eq!(out2.output.to_vec().unwrap(), vec![32.0, 33.0, 34.0, 35.0]);
        {
            let ch = ring.lock().unwrap();
            assert_eq!(ch.slot_storage(0).unwrap().storage_id(), id0_before);
            assert_eq!(ch.slot_storage(1).unwrap().storage_id(), id1_before);
            assert_eq!(ch.slot_storage(0).unwrap().read_bytes(0, cols * 4).unwrap(), bytes0_before);
            assert_eq!(ch.slot_storage(1).unwrap().read_bytes(0, cols * 4).unwrap(), bytes1_before);
        }
    }

    // Case B: Deterministic wait failure poisons slot 0, slot 1 abandoned -> 3rd publish uses owned
    // fallback and propagates the GPU error on the failed run.
    {
        let ring = Mutex::new(MetalUmaTableChannel::<UnpooledArrayStorage>::new(16 * 1024));
        let t0 = table.submit_step_rows(0, &[Some(3)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let err = t0
            .finish_with_metal_consumer_for_test(Device::Gpu, &ring, add_one, false, |ticket| {
                // Retain the real ticket through cleanup (`InFlight::drop` awaits safely), then fail.
                drop(ticket);
                Err(Error::Internal("injected Metal wait failure".into()))
            })
            .err()
            .expect("wait failure must propagate");
        assert!(err.to_string().contains("injected Metal wait failure"));
        assert_eq!(ring.lock().unwrap().slot_state(0), Some(MetalSlotState::Poisoned));

        let t1 = table.submit_step_rows(0, &[Some(4)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out1 = t1
            .finish_with_metal_consumer_for_test(Device::Gpu, &ring, add_one, true, |t| t.wait())
            .unwrap();
        assert_eq!(out1.ring_binding.unwrap().slot, 1);
        drop(out1);

        let t2 = table.submit_step_rows(0, &[Some(5)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out2 = t2.finish_with_metal_consumer(Device::Gpu, &ring, add_one).unwrap();
        assert!(out2.ring_binding.is_none(), "poisoned + abandoned slots must force owned fallback");
        assert_eq!(out2.output.to_vec().unwrap(), vec![62.0, 63.0, 64.0, 65.0]);
    }

    // Case C: Successful matching EvalTicket::wait() + retained alias blocks reuse; releasing alias
    // permits reusing the exact same Unpooled storage_id!
    {
        let ring = Mutex::new(MetalUmaTableChannel::<UnpooledArrayStorage>::new(16 * 1024));
        let t0 = table.submit_step_rows(0, &[Some(0)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        // Consumer returns BOTH evaluated sum AND a retained view alias of `rows_arr`.
        let out0 = t0
            .finish_with_metal_consumer(Device::Gpu, &ring, |rows_arr| {
                let one = Array::scalar(1.0_f32, rows_arr.device())?;
                let sum = rows_arr.try_binary(&one, BinaryOp::Add)?;
                Ok((vec![sum.clone()], (sum, rows_arr.clone())))
            })
            .unwrap();
        let b0 = out0.ring_binding.expect("slot 0 used");
        let id0 = out0.rows_storage_id.unwrap();
        assert_eq!(ring.lock().unwrap().slot_state(0), Some(MetalSlotState::Retired));

        // Fill slot 1 and retire cleanly (no alias kept).
        let t1 = table.submit_step_rows(0, &[Some(1)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out1 = t1.finish_with_metal_consumer(Device::Gpu, &ring, add_one).unwrap();
        let id1 = out1.rows_storage_id.unwrap();
        assert_eq!(out1.ring_binding.unwrap().slot, 1);
        drop(out1);

        // Slot 1 is free and reused first, then slot 0 is STILL blocked because `out0.output.1`
        // holds an alias of slot 0's `Arc<Storage>`!
        let t2 = table.submit_step_rows(0, &[Some(2)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out2 = t2
            .finish_with_metal_consumer_for_test(Device::Gpu, &ring, add_one, true, |t| t.wait())
            .unwrap();
        assert_eq!(out2.ring_binding.unwrap().slot, 1);
        assert_eq!(out2.rows_storage_id, Some(id1), "retired + unaliased slot 1 must be reused");
        drop(out2);

        // Now slot 1 is AwaitingFence and slot 0 is Retired BUT aliased -> must use owned fallback!
        let t3 = table.submit_step_rows(0, &[Some(3)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out3 = t3.finish_with_metal_consumer(Device::Gpu, &ring, add_one).unwrap();
        assert!(out3.ring_binding.is_none(), "retained alias on retired slot 0 must block reuse");
        drop(out3);

        // Drop `out0` alias -> slot 0 becomes unique and MUST be reused on next publish!
        let _ = b0;
        drop(out0);
        let t4 = table.submit_step_rows(0, &[Some(4)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let out4 = t4.finish_with_metal_consumer(Device::Gpu, &ring, add_one).unwrap();
        assert_eq!(out4.ring_binding.unwrap().slot, 0);
        assert_eq!(out4.rows_storage_id, Some(id0), "slot 0 must be reused after wait + alias drop");
        assert_eq!(out4.output.to_vec().unwrap(), vec![52.0, 53.0, 54.0, 55.0]);
    }

    // Case D: Ordinary lazy `PleStepTicket::finish` stays owned across three publishes.
    let mut ids = Vec::new();
    for r in 0..3u64 {
        let tkt = table.submit_step_rows(0, &[Some(r)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let arr = tkt.finish(Device::Gpu).unwrap();
        ids.push(arr.ready_storage_id().unwrap());
        assert_eq!(arr.to_vec().unwrap()[0], ((r + 1) * 10 + 1) as f32);
    }
    assert_eq!(ids.len(), 3);
}
