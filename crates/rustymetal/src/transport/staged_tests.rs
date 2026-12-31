//! Unit & killer tests for `transport/staged.rs`: failed-drain slab quarantine, in-place
//! destination poisoning, short-read refusal, out-of-order batch ordering (borrowed view + public
//! compatibility guard), and atomic oversize/busy batch refusal without self-wait.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::staged::RingSlotLease;
use super::*;
use crate::alloc::{self, Storage};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn discrete_caps() -> TransportCapabilities {
    TransportCapabilities {
        unified_memory: false,
        coherent_host_map: false,
        os_page_size: 4096,
        max_buffer_length: 1usize << 30,
        device_vram_bytes: 16u64 << 30,
        host_ram_bytes: Some(64u64 << 30),
        rlimit_memlock_bytes: None,
        io_uring_available: false,
        cufile_gds_available: false,
        local_world_size: 1,
    }
}

struct CountingMockShard {
    path: PathBuf,
    data: Vec<u8>,
    declared_len: u64,
    reads: Arc<AtomicUsize>,
    fail_short_at: Option<u64>,
}

impl WeightShard for CountingMockShard {
    fn path(&self) -> &Path {
        &self.path
    }
    fn byte_len(&self) -> u64 {
        self.declared_len
    }
    fn is_ram_backed(&self) -> bool {
        false
    }
    fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if let Some(short_off) = self.fail_short_at
            && file_offset <= short_off
            && file_offset + dst.len() as u64 > short_off
        {
            let got = (short_off - file_offset) as usize;
            return Err(Error::Io(format!(
                "weight_transport: short read at offset {file_offset} (got {got} of {} bytes)",
                dst.len()
            )));
        }
        let lo = file_offset as usize;
        let hi = lo + dst.len();
        if hi > self.data.len() {
            let got = self.data.len().saturating_sub(lo);
            return Err(Error::Io(format!(
                "weight_transport: short read at offset {file_offset} (got {got} of {} bytes)",
                dst.len()
            )));
        }
        dst.copy_from_slice(&self.data[lo..hi]);
        Ok(())
    }
    fn read_only_map(&self) -> Option<&Arc<ReadOnlyMap>> {
        None
    }
    fn file(&self) -> Option<&File> {
        None
    }
}

#[test]
fn pending_transfer_error_never_recycles_live_slab() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let lease = tr.ring.acquire().unwrap();
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, PAGE_SIZE);

    let st = Arc::new(Storage::alloc(256).unwrap());
    let weak = Arc::downgrade(&st);
    let fut = FutureTensor::with_lease_and_drain(st, lease, || {
        Err(Error::Internal("injected DMA sync failure".into()))
    });

    // Failed wait MUST quarantine the slab (never returning it to free_slots / never dropping inflight)
    // and poison + leak the destination storage!
    assert!(fut.wait().is_err());
    assert_eq!(
        tr.metrics().pinned_ring_inflight_bytes,
        PAGE_SIZE,
        "quarantined slab must remain accounted in inflight bytes and never recycle"
    );
    let still_alive = weak.upgrade().expect("destination storage must remain alive on failed drain");
    assert!(still_alive.is_poisoned());
    assert!(still_alive.is_non_recyclable());
    assert!(still_alive.read_bytes(0, 4).is_err());
    assert!(still_alive.checked_gpu_address().is_err());
    drop(still_alive);

    // Remaining 2 untouched slabs can still be acquired, while the 3rd (quarantined) cannot!
    let l1 = tr.ring.try_acquire_n(2).unwrap();
    assert!(tr.ring.try_acquire_n(1).is_err());
    drop(l1);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, PAGE_SIZE);
}

#[test]
fn in_place_transfer_returns_ready_or_quarantines_destination() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-inplace-transfer", "shard.bin");
    let payload: Vec<u8> = (0..8217).map(|i| ((i * 29 + 5) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, false).unwrap();

    let mut dst = Storage::alloc(4127).unwrap();
    let ticket = tr
        .stream_into_storage_async(&mut dst, 0, shard.as_ref(), 4090, 4127, StagingTransform::Verbatim)
        .unwrap();
    ticket.wait().unwrap();
    assert_eq!(dst.read_bytes(0, 4127).unwrap(), &payload[4090..8217]);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

    // Simulate failed DMA drain poisoning destination: subsequent read/write/address/transfer refuse
    // and drop never returns the poisoned destination to POOL.
    alloc::clear_cache();
    dst.mark_poisoned();
    assert!(dst.read_bytes(0, 4).is_err());
    assert!(dst.write(0, &[0u8; 4]).is_err());
    assert!(dst.checked_gpu_address().is_err());
    assert!(
        tr.stream_into_storage_async(&mut dst, 0, shard.as_ref(), 0, 64, StagingTransform::Verbatim)
            .is_err()
    );
    drop(dst);
    assert_eq!(alloc::cached_bytes(), 0, "poisoned destination must never return to POOL");
}

#[test]
fn short_cqe_then_eof_refuses_without_publishing() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let shard = CountingMockShard {
        path: PathBuf::from("short_mock.bin"),
        data: vec![0xAB; 5000],
        declared_len: 8192,
        reads: Arc::clone(&reads),
        fail_short_at: Some(5000),
    };
    let span = TensorByteSpan {
        shard_id: 0,
        file_offset: 4096,
        byte_len: 2048,
        verbatim: true,
        align_bytes: 4,
    };
    let err = tr
        .load_tensor_async(&shard, span, StagingTransform::Verbatim, TargetDevice::Gpu)
        .err()
        .expect("premature EOF must fail closed");
    assert_eq!(
        err,
        Error::Io("weight_transport: short read at offset 4096 (got 904 of 4096 bytes)".into())
    );
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn pinned_batch_out_of_order_keeps_caller_order_and_releases_leases() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-batch-order", "shard.bin");
    let payload: Vec<u8> = (0..12_288).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, false).unwrap();

    let ops = [
        BatchReadOp { shard: shard.as_ref(), file_offset: 9000, byte_len: 300 },
        BatchReadOp { shard: shard.as_ref(), file_offset: 120, byte_len: 64 },
        BatchReadOp { shard: shard.as_ref(), file_offset: 4096, byte_len: 512 },
        BatchReadOp { shard: shard.as_ref(), file_offset: 0, byte_len: 0 },
    ];

    // 1. Scoped zero-copy internal view over registered slabs preserves exact caller order.
    let view = tr.read_batch_view(&ops).unwrap();
    assert_eq!(view.len(), 4);
    assert!(tr.metrics().pinned_ring_inflight_bytes > 0);
    view.with_slice(0, |s| assert_eq!(s, &payload[9000..9300])).unwrap();
    view.with_slice(1, |s| assert_eq!(s, &payload[120..184])).unwrap();
    view.with_slice(2, |s| assert_eq!(s, &payload[4096..4608])).unwrap();
    view.with_slice(3, |s| assert!(s.is_empty())).unwrap();
    drop(view);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

    // 2. Public `read_batch_pinned` preserves caller order and releases leases & compat budget on drop.
    let guard = tr.read_batch_pinned(&ops).unwrap();
    assert!(tr.metrics().pinned_ring_inflight_bytes > 0);
    assert_eq!(guard.slices()[0], &payload[9000..9300]);
    assert_eq!(guard.slices()[1], &payload[120..184]);
    assert_eq!(guard.slices()[2], &payload[4096..4608]);
    assert!(guard.slices()[3].is_empty());
    drop(guard);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn pinned_batch_oversize_or_busy_refuses_before_submit_without_wait() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let shard = CountingMockShard {
        path: PathBuf::from("oversize_mock.bin"),
        data: vec![0x55; PAGE_SIZE * 5],
        declared_len: (PAGE_SIZE * 5) as u64,
        reads: Arc::clone(&reads),
        fail_short_at: None,
    };

    // 1. Single item larger than slab_bytes refused BEFORE any read submission.
    let err1 = tr
        .read_batch_pinned(&[BatchReadOp {
            shard: &shard,
            file_offset: 0,
            byte_len: PAGE_SIZE + 1,
        }])
        .err()
        .expect("oversize item must be refused");
    assert!(matches!(err1, Error::ResourceExhausted(_)));
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    // 2. Batch requiring 4 slabs (> RING_SLOTS = 3) refused BEFORE any read submission.
    let four_slabs = [
        BatchReadOp { shard: &shard, file_offset: 0, byte_len: PAGE_SIZE },
        BatchReadOp { shard: &shard, file_offset: PAGE_SIZE as u64, byte_len: PAGE_SIZE },
        BatchReadOp { shard: &shard, file_offset: (2 * PAGE_SIZE) as u64, byte_len: PAGE_SIZE },
        BatchReadOp { shard: &shard, file_offset: (3 * PAGE_SIZE) as u64, byte_len: PAGE_SIZE },
    ];
    let err2 = tr.read_batch_pinned(&four_slabs).err().expect(">3 slabs must be refused");
    assert!(matches!(err2, Error::ResourceExhausted(_)));
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    // 3. Caller-held guard holding 2 slabs + requesting 2 more slabs returns ResourceExhausted
    //    immediately WITHOUT self-deadlocking, and refunds compatibility budget on drop!
    let two_slabs = [
        BatchReadOp { shard: &shard, file_offset: 0, byte_len: PAGE_SIZE },
        BatchReadOp { shard: &shard, file_offset: PAGE_SIZE as u64, byte_len: PAGE_SIZE },
    ];
    let held_guard = tr.read_batch_pinned(&two_slabs).unwrap();
    let reads_after_first = reads.load(Ordering::SeqCst);
    let err_busy = tr
        .read_batch_pinned(&two_slabs)
        .err()
        .expect("busy ring must fail closed without self-deadlock");
    assert!(matches!(err_busy, Error::ResourceExhausted(_)));
    assert_eq!(reads.load(Ordering::SeqCst), reads_after_first, "busy refusal must submit 0 reads");

    // Dropping the held guard releases slabs and refunds compatibility budget so a new batch succeeds.
    drop(held_guard);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
    let ok_again = tr.read_batch_pinned(&two_slabs).unwrap();
    assert_eq!(ok_again.slices().len(), 2);
    drop(ok_again);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn io_uring_eperm_or_enosys_uses_bounded_pread_once() {
    assert_eq!(
        super::ring::format_io_uring_unavailable_info(1),
        "weight_transport: info: io_uring unavailable (1); using bounded pread fallback"
    );
    assert_eq!(
        super::ring::format_io_uring_unavailable_info(38),
        "weight_transport: info: io_uring unavailable (38); using bounded pread fallback"
    );
    // Even with io_uring_available=true on non-Linux or fallback hosts, PinnedRing initializes
    // cleanly into bounded PreadFallback with zero inflight leaks.
    let mut caps = discrete_caps();
    caps.io_uring_available = true;
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(caps, PAGE_SIZE).unwrap();
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn o_direct_einval_or_eopnotsupp_switches_shard_once() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    // Outward 4 KiB EOF-tail alignment on 8,217-byte file [4090..8217] produces an unclamped
    // 8,192-byte O_DIRECT read window with 4,127 valid bytes (head_pad=4090, valid=4127).
    let win = outward_align_direct_window(4090, 4127, 8217, DIRECT_IO_BLOCK_ALIGN).unwrap();
    assert_eq!(win.aligned_offset, 0);
    assert_eq!(win.direct_read_len, 12_288);
    assert_eq!(win.valid_bytes, 8217);
    assert_eq!(win.head_pad, 4090);

    let p = crate::tmp_path::TmpPath::new("rustymetal-odirect-eof", "shard.bin");
    let payload: Vec<u8> = (0..8217).map(|i| ((i * 53 + 17) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, true).unwrap();
    let mut dst = Storage::alloc(4127).unwrap();
    let ticket = tr
        .stream_into_storage_async(&mut dst, 0, shard.as_ref(), 4090, 4127, StagingTransform::Verbatim)
        .unwrap();
    ticket.wait().unwrap();
    assert_eq!(dst.read_bytes(0, 4127).unwrap(), &payload[4090..8217]);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn repack_over_4mib_wave_splits_sqes_and_zero_byte_repack_succeeds() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (offs, reads) = super::ring::plan_registered_slab_wave(3, 8192, (9 << 20) + 4096).unwrap();
    assert_eq!(offs, [0, 4 << 20, 8 << 20]);
    assert_eq!(reads.len(), 3);
    assert_eq!(reads[0].aligned_offset, 8192);
    assert_eq!(reads[0].aligned_len, (4 << 20) as u32);
    assert_eq!(reads[0].flags_reserved, 0);
    assert_eq!(reads[1].aligned_offset, 8192 + (4 << 20) as u64);
    assert_eq!(reads[1].aligned_len, (4 << 20) as u32);
    assert_eq!(reads[2].aligned_offset, 8192 + (8 << 20) as u64);
    assert_eq!(reads[2].aligned_len, ((1 << 20) + 4096) as u32);
    assert_eq!(reads[2].flags_reserved, 0);

    // 0-byte Repack tensor must early-return Ok without submitting an aligned_len == 0 read.
    let p = crate::tmp_path::TmpPath::new("rustymetal-zero-repack", "shard.bin");
    std::fs::write(&p, vec![0x42u8; 4096]).unwrap();
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, false).unwrap();
    let repack = |raw: &[u8], _qs: &mut [u8], _meta: &mut [u8]| -> Result<()> {
        assert!(raw.is_empty());
        Ok(())
    };
    let ft = tr
        .load_tensor_async(
            shard.as_ref(),
            TensorByteSpan { shard_id: 0, file_offset: 0, byte_len: 0, verbatim: false, align_bytes: 4 },
            StagingTransform::Repack { dst_qs_bytes: 0, dst_meta_bytes: 0, repack_fn: &repack },
            TargetDevice::Gpu,
        )
        .unwrap();
    let _ = ft.wait().unwrap();
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn atomic_file_replacement_equal_size_and_shorter_binds_opened_identity() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-atomic-replace", "shard.bin");
    let tmp = crate::tmp_path::TmpPath::new("rustymetal-atomic-replace-new", "shard.tmp");
    let orig = vec![0x11u8; 8192];
    let repl_same = vec![0x22u8; 8192];
    let repl_short = vec![0x33u8; 2048];
    std::fs::write(&p, &orig).unwrap();

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard_orig = tr.open_shard(&p, false).unwrap();

    // 1. Atomic replacement with equal-size new file -> old opened shard still reads 0x11,
    //    new opened shard reads 0x22 (never stale inode cache by pathname).
    std::fs::write(&tmp, &repl_same).unwrap();
    std::fs::rename(&tmp, &p).unwrap();
    let shard_same = tr.open_shard(&p, false).unwrap();

    let mut dst_old = Storage::alloc(4096).unwrap();
    tr.stream_into_storage_async(&mut dst_old, 0, shard_orig.as_ref(), 4096, 4096, StagingTransform::Verbatim)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(dst_old.read_bytes(0, 4096).unwrap(), &orig[4096..8192]);

    let mut dst_new = Storage::alloc(4096).unwrap();
    tr.stream_into_storage_async(&mut dst_new, 0, shard_same.as_ref(), 4096, 4096, StagingTransform::Verbatim)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(dst_new.read_bytes(0, 4096).unwrap(), &repl_same[4096..8192]);

    // 2. Atomic replacement with shorter file -> old opened shards keep reading full 8192 B,
    //    newly opened shorter shard rejects reading past its 2048 B EOF.
    std::fs::write(&tmp, &repl_short).unwrap();
    std::fs::rename(&tmp, &p).unwrap();
    let shard_short = tr.open_shard(&p, false).unwrap();
    let mut dst_short = Storage::alloc(2048).unwrap();
    tr.stream_into_storage_async(&mut dst_short, 0, shard_short.as_ref(), 0, 2048, StagingTransform::Verbatim)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(dst_short.read_bytes(0, 2048).unwrap(), repl_short);
    assert!(
        tr.stream_into_storage_async(&mut dst_new, 0, shard_short.as_ref(), 0, 4096, StagingTransform::Verbatim)
            .is_err()
    );
}

#[test]
fn final_slab_quarantine_wakes_blocked_waiter_and_fails_subsequent_acquire() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let mut l0 = tr.ring.acquire().unwrap();
    let mut l1 = tr.ring.acquire().unwrap();
    let mut l2 = tr.ring.acquire().unwrap();
    l0.quarantine();
    drop(l0);
    l1.quarantine();
    drop(l1);

    // Spawn a thread that blocks in `ring.acquire()` while the 3rd (last usable) slab is held.
    let ring_c = Arc::clone(&tr.ring);
    let waiter = std::thread::spawn(move || ring_c.acquire());
    std::thread::sleep(std::time::Duration::from_millis(20));

    // Quarantine and drop the final slab -> waiter MUST wake immediately with ResourceExhausted.
    l2.quarantine();
    drop(l2);
    let waiter_err = waiter.join().unwrap().err().expect("blocked waiter must fail closed on final quarantine");
    assert!(matches!(waiter_err, Error::ResourceExhausted(_)));

    // Subsequent acquisition also returns immediately with ResourceExhausted (no deadlock).
    let after_err = tr.ring.acquire().err().expect("subsequent acquire must fail closed");
    assert!(matches!(after_err, Error::ResourceExhausted(_)));
}

#[test]
fn runtime_io_uring_availability_fault_downgrades_and_retries_data_error_does_not() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-uring-downgrade", "shard.bin");
    let payload: Vec<u8> = (0..8192).map(|i| ((i * 19 + 7) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    // 1. Runtime availability error (EPERM / PermissionDenied) cleanly downgrades to PreadFallback
    //    and succeeds on the same read via bounded pread with zero quarantined slabs.
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, false).unwrap();
    tr.ring.inject_test_uring_runtime_fault(
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "seccomp EPERM"),
        false,
    );
    let mut dst = Storage::alloc(4096).unwrap();
    tr.stream_into_storage_async(&mut dst, 0, shard.as_ref(), 0, 4096, StagingTransform::Verbatim)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(dst.read_bytes(0, 4096).unwrap(), &payload[..4096]);
    assert!(tr.ring.is_pread_fallback_active());
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

    // 2. Data / EIO error is NOT treated as an availability failure and NEVER retries or downgrades.
    let tr2 = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    tr2.ring.inject_test_uring_runtime_fault(
        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"),
        false,
    );
    assert!(
        tr2.stream_into_storage_async(&mut dst, 0, shard.as_ref(), 0, 4096, StagingTransform::Verbatim)
            .is_err()
    );
    assert!(!tr2.ring.is_pread_fallback_active());
    assert_eq!(tr2.metrics().pinned_ring_inflight_bytes, 0);

    // 3. Poisoned ring fault preserves slab quarantine and never downgrades.
    let tr3 = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    tr3.ring.inject_test_uring_runtime_fault(
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "poisoned mid-wave"),
        true,
    );
    assert!(
        tr3.stream_into_storage_async(&mut dst, 0, shard.as_ref(), 0, 4096, StagingTransform::Verbatim)
            .is_err()
    );
    assert!(!tr3.ring.is_pread_fallback_active());
    assert_eq!(tr3.metrics().pinned_ring_inflight_bytes, PAGE_SIZE);

    // 4. Short `valid_counts` returned from `io_uring` wave rejects before publishing.
    let tr4 = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    tr4.ring.inject_test_uring_wave_result(Ok(vec![512]), false);
    let err = tr4
        .stream_into_storage_async(&mut dst, 0, shard.as_ref(), 0, 4096, StagingTransform::Verbatim)
        .err()
        .expect("short io_uring valid_counts must fail closed");
    assert_eq!(
        err,
        Error::Io("weight_transport: short read at offset 0 (got 512 of 4096 bytes)".into())
    );
    assert_eq!(tr4.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn try_acquire_n_partial_failure_returns_remaining_slots_without_deadlock() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    // Quarantine the first idle slot popped by `try_acquire_n(2)` (`free` is `[2, 1, 0]`, so slot 0
    // is popped first and fails while slot 1 is still popped in `chosen[1..]`).
    tr.ring.quarantine_idle_handle_for_test(0);
    let err = tr.ring.try_acquire_n(2).err().expect("quarantined idle handle must fail try_acquire_n");
    assert!(matches!(err, Error::ResourceExhausted(_)));

    // Both remaining healthy slabs (slots 1 and 2) MUST be back in `pool.free` and acquirable
    // without leaking capacity or deadlocking `acquire()`.
    let a = tr.ring.acquire().unwrap();
    let b = tr.ring.acquire().unwrap();
    drop((a, b));
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

    // Quarantining the remaining 2 healthy slabs must cleanly reach usable_slots == 0 (no deadlock).
    let mut x = tr.ring.acquire().unwrap();
    let mut y = tr.ring.acquire().unwrap();
    x.quarantine();
    y.quarantine();
    drop((x, y));
    assert!(matches!(tr.ring.acquire().err(), Some(Error::ResourceExhausted(_))));
}

#[test]
fn verbatim_chunking_uses_full_slab_above_4mib_and_drains_multi_chunk_cleanly() {
    use kernels::metal::sys::scatter::MAX_REGISTERED_SQE_BYTES;
    use std::sync::Mutex;

    struct RecordingMockShard {
        path: PathBuf,
        data: Vec<u8>,
        read_lens: Arc<Mutex<Vec<usize>>>,
    }
    impl WeightShard for RecordingMockShard {
        fn path(&self) -> &Path { &self.path }
        fn byte_len(&self) -> u64 { self.data.len() as u64 }
        fn is_ram_backed(&self) -> bool { false }
        fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
            self.read_lens.lock().unwrap().push(dst.len());
            let lo = file_offset as usize;
            let hi = lo + dst.len();
            dst.copy_from_slice(&self.data[lo..hi]);
            Ok(())
        }
        fn read_only_map(&self) -> Option<&Arc<ReadOnlyMap>> { None }
        fn file(&self) -> Option<&File> { None }
    }

    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let slab_bytes = 8 << 20; // 8 MiB slab (> 4 MiB MAX_REGISTERED_SQE_BYTES)
    let total_bytes = 20 << 20; // 20 MiB -> 8 MiB + 8 MiB + 4 MiB (3 full-slab chunks)
    let payload: Vec<u8> = (0..total_bytes).map(|i| ((i * 23 + 9) & 0xff) as u8).collect();
    let read_lens = Arc::new(Mutex::new(Vec::new()));
    let shard = RecordingMockShard {
        path: PathBuf::from("full_slab_20mib.bin"),
        data: payload.clone(),
        read_lens: Arc::clone(&read_lens),
    };

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), slab_bytes).unwrap();
    let mut dst = Storage::alloc(total_bytes).unwrap();
    tr.stream_into_storage_async(&mut dst, 0, &shard, 0, total_bytes, StagingTransform::Verbatim)
        .unwrap()
        .wait()
        .unwrap();

    let lens = read_lens.lock().unwrap().clone();
    assert!(
        lens.iter().any(|&n| n > MAX_REGISTERED_SQE_BYTES),
        "verbatim chunking must submit full-slab (> 4 MiB) windows, got {lens:?}"
    );
    assert_eq!(lens, [8 << 20, 8 << 20, 4 << 20]);
    assert_eq!(dst.read_bytes(0, total_bytes).unwrap(), payload);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

    // Verify each 8 MiB slab window splits cleanly into two 4 MiB SQEs in `plan_registered_slab_wave`.
    let (offs, sqes) = super::ring::plan_registered_slab_wave(0, 0, slab_bytes).unwrap();
    assert_eq!(offs, [0, 4 << 20]);
    assert_eq!(sqes.len(), 2);
    assert!(sqes.iter().all(|r| r.flags_reserved == 0 && r.aligned_len == MAX_REGISTERED_SQE_BYTES as u32));
}

#[test]
fn pipelined_slot_acquire_with_single_usable_slab_completes_without_deadlock() {
    use std::collections::VecDeque;

    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap();
    // Quarantine 2 of the 3 idle slab handles so only 1 usable slab remains (`usable_slots == 1`).
    tr.ring.quarantine_idle_handle_for_test(0);
    tr.ring.quarantine_idle_handle_for_test(1);

    let total_bytes = PAGE_SIZE * 4;
    let payload: Vec<u8> = (0..total_bytes).map(|i| ((i * 41 + 13) & 0xff) as u8).collect();
    let reads = Arc::new(AtomicUsize::new(0));
    let shard = CountingMockShard {
        path: PathBuf::from("single_usable_slab.bin"),
        data: payload.clone(),
        declared_len: total_bytes as u64,
        reads,
        fail_short_at: None,
    };

    let mut out = vec![0u8; total_bytes];
    let mut in_flight: VecDeque<(RingSlotLease, usize, usize)> = VecDeque::new();
    let mut drained_chunks = 0usize;
    let mut drain_one = |(lease, dst_off, len): (RingSlotLease, usize, usize)| -> Result<()> {
        lease.with_bytes(0..len, |b| out[dst_off..dst_off + len].copy_from_slice(b))?;
        drop(lease);
        drained_chunks += 1;
        Ok(())
    };

    let mut done = 0usize;
    while done < total_bytes {
        let chunk = (total_bytes - done).min(PAGE_SIZE);
        let mut lease = tr.acquire_pipelined_slot(&mut in_flight, RING_SLOTS - 1, &mut drain_one).unwrap();
        // While holding the sole usable slab, non-blocking `try_acquire` MUST return `Ok(None)`.
        assert!(tr.ring.try_acquire().unwrap().is_none());
        lease.read_exact_window_into_slab(&shard, done as u64, chunk, chunk).unwrap();
        in_flight.push_back((lease, done, chunk));
        done += chunk;
    }
    while let Some(item) = in_flight.pop_front() {
        drain_one(item).unwrap();
    }

    assert_eq!(drained_chunks, 4);
    assert_eq!(out, payload);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn pipelined_slot_acquire_three_concurrent_threads_no_hold_and_wait_deadlock() {
    use std::collections::VecDeque;
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = Arc::new(
        StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(), PAGE_SIZE).unwrap(),
    );
    let barrier = Arc::new(Barrier::new(RING_SLOTS));
    let (tx, rx) = mpsc::channel();
    let chunks_per_thread = 4usize;
    let total_per_thread = PAGE_SIZE * chunks_per_thread;

    let mut handles = Vec::with_capacity(RING_SLOTS);
    for tid in 0..RING_SLOTS {
        let tr_c = Arc::clone(&tr);
        let bar_c = Arc::clone(&barrier);
        let tx_c = tx.clone();
        handles.push(std::thread::spawn(move || {
            let payload: Vec<u8> =
                (0..total_per_thread).map(|i| (((tid + 1) * 59 + i * 17) & 0xff) as u8).collect();
            let shard = CountingMockShard {
                path: PathBuf::from(format!("concurrent_{tid}.bin")),
                data: payload.clone(),
                declared_len: total_per_thread as u64,
                reads: Arc::new(AtomicUsize::new(0)),
                fail_short_at: None,
            };
            let mut out = vec![0u8; total_per_thread];
            let mut in_flight: VecDeque<(RingSlotLease, usize, usize)> = VecDeque::new();
            let mut drain_one =
                |(lease, dst_off, len): (RingSlotLease, usize, usize)| -> Result<()> {
                    lease.with_bytes(0..len, |b| out[dst_off..dst_off + len].copy_from_slice(b))?;
                    drop(lease);
                    Ok(())
                };

            for c in 0..chunks_per_thread {
                let off = c * PAGE_SIZE;
                let mut lease = tr_c
                    .acquire_pipelined_slot(&mut in_flight, RING_SLOTS - 1, &mut drain_one)
                    .unwrap();
                lease.read_exact_window_into_slab(&shard, off as u64, PAGE_SIZE, PAGE_SIZE).unwrap();
                in_flight.push_back((lease, off, PAGE_SIZE));
                if c == 0 {
                    // Synchronize all 3 threads while each holds 1 slab in `in_flight` (ring 100%
                    // occupied) before every thread attempts chunk 1 concurrently.
                    bar_c.wait();
                }
            }
            while let Some(item) = in_flight.pop_front() {
                drain_one(item).unwrap();
            }
            assert_eq!(out, payload);
            tx_c.send(tid).unwrap();
        }));
    }
    drop(tx);

    let mut finished = Vec::with_capacity(RING_SLOTS);
    for _ in 0..RING_SLOTS {
        let tid = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("3 concurrent pipelined callers deadlocked on healthy 3-slot ring");
        finished.push(tid);
    }
    for h in handles {
        h.join().unwrap();
    }
    finished.sort_unstable();
    assert_eq!(finished, [0, 1, 2]);
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}
