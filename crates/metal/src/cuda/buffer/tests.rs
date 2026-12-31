//! CPU unit tests for C0 `SlotRangeTable` exclusive claims, ordinary write coordination,
//! `SlotCapCore` compute-fence ordering, recording-generation binding, proof-verified clears,
//! drop-time drain/quarantine, and overflow refusal.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::slot_cap::{
    ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH, ERR_SLOT_UNFENCED_WRITE,
    EventDrainProof, SlotCapCore, SlotDropDisposition, SlotFenceState, SlotRangeTable,
    StreamDrainProof,
};
use crate::Error;
use crate::cuda::capture_state::BufferFlags;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

#[test]
fn slot_cap_rejects_overlap_overflow_and_unfenced_write() {
    let table = SlotRangeTable::new();
    let flags = BufferFlags::new();

    // 1. Overflow and misaligned/out-of-bounds range claims fail with zero leaks.
    let aligned_max = usize::MAX & !63;
    assert!(matches!(
        table.try_claim(aligned_max, 128, 4096, &flags),
        Err(Error::OutOfBounds { .. })
    ));
    assert!(matches!(
        table.try_claim_two(aligned_max, 128, 128, 4096, &flags),
        Err(Error::OutOfBounds { .. })
    ));
    assert!(matches!(
        table.try_claim_two(0, 128, 0, 4096, &flags),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        table.try_claim_two(0, 64, 128, 4096, &flags),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(table.active_count(), 0);

    // 2. Exact-fit two-slot ring claim succeeds; overlapping claims are rejected with pinned error.
    let [c0, c1] = table.try_claim_two(128, 256, 192, 128 + 512, &flags).unwrap();
    assert_eq!((c0.start, c0.end), (128, 320));
    assert_eq!((c1.start, c1.end), (384, 576));
    assert_eq!(table.active_count(), 2);

    assert_eq!(
        table.try_claim(300, 64, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert_eq!(
        table.try_claim_two(0, 256, 192, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert_eq!(table.active_count(), 2);

    table.release(c0.start, c0.end);
    table.release(c1.start, c1.end);
    assert_eq!(table.active_count(), 0);
    let [r0, r1] = table.try_claim_two(128, 256, 192, 128 + 512, &flags).unwrap();
    assert_eq!(table.active_count(), 2);

    // 3. C0 compute-fence state machine: recording generation, proof-verified clears, retries.
    let mut cap = SlotCapCore::new();
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);
    assert!(!cap.is_busy_for_drop());

    cap.validate_copy_from_pinned(0, 0, 128, 192, 192, 10).unwrap();
    assert!(matches!(
        cap.validate_copy_from_pinned(usize::MAX - 16, 0, 64, 192, 192, 10),
        Err(Error::OutOfBounds { .. })
    ));
    assert!(matches!(
        cap.validate_copy_from_pinned(0, usize::MAX - 16, 64, 192, 192, 10),
        Err(Error::OutOfBounds { .. })
    ));

    // Mint an early proof BEFORE record_compute_consumed -> must be refused as stale!
    let stale_compute_proof = StreamDrainProof::new(20, 5);
    cap.validate_record_compute_consumed(20).unwrap();
    cap.commit_record_compute_consumed(20, 77, 1, 10);
    assert!(cap.is_busy_for_drop());
    assert_eq!(
        cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10),
        Err(Error::InvalidArgument(ERR_SLOT_UNFENCED_WRITE.into()))
    );

    // Premature / stale / wrong-stream / wrong-event clears MUST be refused.
    assert!(cap.clear_compute_with_proof(&stale_compute_proof).is_err());
    assert_eq!(
        cap.clear_compute_with_proof(&StreamDrainProof::new(21, 99)),
        Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
    );
    assert_eq!(
        cap.clear_compute_with_event_proof(&EventDrainProof::new(78, 1)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    assert_eq!(
        cap.clear_compute_with_event_proof(&EventDrainProof::new(77, 2)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    // H2D proof does NOT clear ConsumedAwaitingFence.
    assert!(!cap.clear_h2d_with_proof(&StreamDrainProof::new(10, 99)).unwrap());
    assert!(matches!(cap.fence_state(), SlotFenceState::ConsumedAwaitingFence { .. }));

    // Externally re-recorded event (new record_gen OR different stream) MUST be refused!
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 77, 2, Some(20)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 77, 1, Some(99)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 78, 1, Some(20)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );

    // Exact matching wait transitions to FencedForStream; same-stream/same-recording retry is idempotent.
    assert!(cap.validate_wait_compute_consumed(10, 77, 1, Some(20)).unwrap());
    cap.commit_wait_compute_consumed(10, 77, 1, 20);
    assert!(!cap.validate_wait_compute_consumed(10, 77, 1, Some(20)).unwrap());

    // Re-recorded event or wrong stream on retry/copy refused before DMA.
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 77, 2, Some(20)),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_wait_compute_consumed(11, 77, 1, Some(20)),
        Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 11),
        Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
    );
    cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10).unwrap();
    cap.commit_copy_from_pinned(10, 25);

    // Stale or wrong-stream H2D proof cannot clear FencedForStream or pending_h2d_write.
    assert!(!cap.clear_h2d_with_proof(&StreamDrainProof::new(11, 99)).unwrap());
    assert!(!cap.clear_h2d_with_proof(&StreamDrainProof::new(10, 20)).unwrap());
    assert!(cap.pending_h2d_write().is_some());
    // Fresh matching H2D proof clears BOTH FencedForStream and pending_h2d_write.
    assert!(cap.clear_h2d_with_proof(&StreamDrainProof::new(10, 30)).unwrap());
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);
    assert!(!cap.is_busy_for_drop());

    // Fresh compute stream proof and fresh event proof both clear ConsumedAwaitingFence.
    cap.commit_record_compute_consumed(20, 88, 3, 40);
    assert!(cap.clear_compute_with_proof(&StreamDrainProof::new(20, 41)).unwrap());
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);

    cap.commit_record_compute_consumed(20, 88, 4, 50);
    assert!(cap.clear_compute_with_event_proof(&EventDrainProof::new(88, 4)).unwrap());
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);

    // Quarantine is terminal and leaves range permanently claimed in table.
    cap.quarantine();
    table.mark_quarantined(r0.start, r0.end);
    flags.mark_poisoned();
    assert!(table.is_quarantined(r0.start, r0.end));
    table.release(r0.start, r0.end); // Must NOT release quarantined entry!
    assert_eq!(table.active_count(), 2);
    assert_eq!(cap.fence_state(), SlotFenceState::Quarantined);
    assert!(cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10).is_err());
    assert!(cap.validate_wait_compute_consumed(10, 88, 4, Some(20)).is_err());
    assert!(cap.validate_record_compute_consumed(20).is_err());
    assert!(cap.clear_h2d_with_proof(&StreamDrainProof::new(10, 999)).is_err());
    assert!(cap.clear_compute_with_proof(&StreamDrainProof::new(20, 999)).is_err());
    assert_eq!(
        table.try_claim(r0.start, 64, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert!(table.try_claim(0, 64, 1024, &flags).is_err());
    let _ = r1;
}

#[test]
fn ordinary_writes_coordinate_with_claims_for_owned_and_borrowed_backings() {
    // Test both single-owner (OwnedAlloc) and shared-Arc (BorrowedFixed / DecodeArena) shapes.
    for shared_arc in [false, true] {
        let backing_table = Arc::new(SlotRangeTable::new());
        let backing_flags = Arc::new(BufferFlags::new());
        let cap_bytes = 65_536usize;
        let driver_submissions = AtomicUsize::new(0);

        let submit_ordinary = |tbl: &SlotRangeTable, off: usize, len: usize, is_async: bool| {
            let _guard = tbl.begin_ordinary_write(off, len, cap_bytes, is_async)?;
            driver_submissions.fetch_add(1, Ordering::Relaxed);
            Ok::<(), Error>(())
        };

        // Fast-path write when active_claims == 0 succeeds, and marks async writes for drain.
        submit_ordinary(&backing_table, 0, 1152, true).unwrap();
        assert_eq!(driver_submissions.load(Ordering::Relaxed), 1);

        // Claiming two DecodeArena PLE slots at [4096, 4096+17920) and [22016, 22016+17920)
        // must fail closed if prior async drain fails, leaving active_count == 0.
        assert!(
            backing_table
                .try_claim_two_with_drain(4096, 17_920, 17_920, cap_bytes, &backing_flags, || {
                    Err(Error::Internal("injected drain fail".into()))
                })
                .is_err()
        );
        assert_eq!(backing_table.active_count(), 0);

        // Once prior async drain succeeds, the 2-slot ring claim succeeds.
        let drained_once = AtomicBool::new(false);
        let [s0, s1] = backing_table
            .try_claim_two_with_drain(4096, 17_920, 17_920, cap_bytes, &backing_flags, || {
                drained_once.store(true, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert!(drained_once.load(Ordering::SeqCst));
        assert_eq!(backing_table.active_count(), 2);

        let retained_arena_owner = shared_arc.then(|| Arc::clone(&backing_table));
        let writer_handle: &SlotRangeTable = retained_arena_owner.as_deref().unwrap_or(&backing_table);

        // Disjoint DecodeArena uploads (e.g. d_scb at 0..1152 and tail scratch at 40960..42000)
        // succeed while slots are claimed.
        submit_ordinary(writer_handle, 0, 1152, true).unwrap();
        submit_ordinary(writer_handle, 40_960, 1040, false).unwrap();
        assert_eq!(driver_submissions.load(Ordering::Relaxed), 3);

        // Partial and full overlaps (sync and async) are refused with ERR_SLOT_OVERLAP and ZERO
        // driver submissions!
        for (off, len, is_async) in [
            (4096, 64, true),       // exact start of slot 0
            (4000, 128, true),      // partial head overlap on slot 0
            (21_952, 128, false),   // partial straddle across slot 0 / slot 1 boundary
            (22_016, 17_920, true), // full exact slot 1 overlap
            (0, cap_bytes, true),   // full buffer memset overlap
        ] {
            let subs_before = driver_submissions.load(Ordering::Relaxed);
            assert_eq!(
                submit_ordinary(writer_handle, off, len, is_async),
                Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into())),
                "shared_arc={shared_arc} off={off} len={len}"
            );
            assert_eq!(
                writer_handle.check_unclaimed(off, len),
                Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
            );
            assert_eq!(
                driver_submissions.load(Ordering::Relaxed),
                subs_before,
                "overlapping ordinary write must perform zero driver submissions"
            );
        }

        // Concurrent ordinary write submission vs try_claim serialization:
        // Hold an OrdinaryWriteGuard over a disjoint range [0, 64); a concurrent claim of [50000, 50128)
        // must wait until the write guard drops before completing!
        let entered = Arc::new(Barrier::new(2));
        let write_done = Arc::new(AtomicBool::new(false));
        let tbl_bg = Arc::clone(&backing_table);
        let flags_bg = Arc::clone(&backing_flags);
        let entered_bg = Arc::clone(&entered);
        let write_done_bg = Arc::clone(&write_done);

        let guard = backing_table.begin_ordinary_write(0, 64, cap_bytes, false).unwrap();
        let handle = std::thread::spawn(move || {
            entered_bg.wait();
            let claim = tbl_bg
                .try_claim_with_drain(50_000, 128, cap_bytes, &flags_bg, || Ok(()))
                .unwrap();
            assert!(
                write_done_bg.load(Ordering::SeqCst),
                "try_claim must wait for in-flight OrdinaryWriteGuard before succeeding"
            );
            tbl_bg.release(claim.start, claim.end);
        });
        entered.wait();
        std::thread::yield_now();
        write_done.store(true, Ordering::SeqCst);
        drop(guard);
        handle.join().unwrap();

        backing_table.release(s0.start, s0.end);
        backing_table.release(s1.start, s1.end);
        assert_eq!(backing_table.active_count(), 0);
    }
}

#[test]
fn slot_cap_drop_while_busy_enforces_clean_drain_or_permanent_quarantine() {
    // 1. Busy (ConsumedAwaitingFence) + failed drain -> QuarantineLeak + range permanently locked.
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(0, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();
        cap.commit_record_compute_consumed(20, 1, 1, 10);
        let drain_called = AtomicBool::new(false);
        let disp = cap.resolve_drop(&table, claim, &flags, false, || {
            drain_called.store(true, Ordering::SeqCst);
            false
        });
        assert!(drain_called.load(Ordering::SeqCst));
        assert_eq!(disp, SlotDropDisposition::QuarantineLeak);
        assert_eq!(cap.fence_state(), SlotFenceState::Quarantined);
        assert!(table.is_quarantined(0, 256));
        assert!(flags.is_poisoned());
        assert_eq!(
            table.try_claim(0, 256, 1024, &flags),
            Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
        );
    }

    // 2. Busy (pending H2D write) + CAPTURE_NO_ALLOC -> QuarantineLeak with ZERO drain sync calls.
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(256, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();
        cap.commit_copy_from_pinned(10, 5);
        assert!(cap.is_busy_for_drop());
        let drain_called = AtomicBool::new(false);
        let disp = cap.resolve_drop(&table, claim, &flags, true, || {
            drain_called.store(true, Ordering::SeqCst);
            true
        });
        assert!(!drain_called.load(Ordering::SeqCst), "drop under CAPTURE_NO_ALLOC must not sync");
        assert_eq!(disp, SlotDropDisposition::QuarantineLeak);
        assert!(table.is_quarantined(256, 512));
        assert!(flags.is_poisoned());
    }

    // 3. Busy (ConsumedAwaitingFence) + successful drain -> ReleaseClean + range reclaimable!
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(0, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();
        cap.commit_record_compute_consumed(20, 2, 1, 10);
        let disp = cap.resolve_drop(&table, claim, &flags, false, || true);
        assert_eq!(disp, SlotDropDisposition::ReleaseClean);
        assert_eq!(table.active_count(), 0);
        assert!(!flags.is_poisoned());
        let reclaimed = table.try_claim(0, 256, 1024, &flags).unwrap();
        assert_eq!(reclaimed, claim);
        table.release(reclaimed.start, reclaimed.end);
    }

    // 4. Clean (already cleared with valid proof) -> ReleaseClean with ZERO drain callback!
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(0, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();
        cap.commit_record_compute_consumed(20, 3, 1, 10);
        assert!(cap.clear_compute_with_proof(&StreamDrainProof::new(20, 11)).unwrap());
        let drain_called = AtomicBool::new(false);
        let disp = cap.resolve_drop(&table, claim, &flags, false, || {
            drain_called.store(true, Ordering::SeqCst);
            true
        });
        assert!(!drain_called.load(Ordering::SeqCst));
        assert_eq!(disp, SlotDropDisposition::ReleaseClean);
        assert_eq!(table.active_count(), 0);
    }
}

#[test]
fn untracked_async_sentinel_prevents_concurrent_disjoint_claim_skip_and_survives_drain_failure() {
    // Phase 1: C1 clears `has_untracked_async` and drops `self.state` while draining; concurrent
    // disjoint claimer C2 MUST still drain before succeeding (cannot skip before C1 completes).
    {
        let table = Arc::new(SlotRangeTable::new());
        let flags = Arc::new(BufferFlags::new());
        let _w = table.begin_ordinary_write(0, 64, 4096, true).unwrap();
        drop(_w);

        let enter_drain = Arc::new(Barrier::new(2));
        let release_drain = Arc::new(Barrier::new(2));
        let tbl_c1 = Arc::clone(&table);
        let flags_c1 = Arc::clone(&flags);
        let enter_c1 = Arc::clone(&enter_drain);
        let release_c1 = Arc::clone(&release_drain);
        let c1_drained = Arc::new(AtomicBool::new(false));
        let c1_drained_bg = Arc::clone(&c1_drained);

        let c1 = std::thread::spawn(move || {
            tbl_c1
                .try_claim_with_drain(512, 256, 4096, &flags_c1, || {
                    enter_c1.wait();
                    release_c1.wait();
                    c1_drained_bg.store(true, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap()
        });

        enter_drain.wait();
        // While C1 is mid-drain (after swapping `has_untracked_async` and unlocking `self.state`),
        // disjoint claimer C2 MUST observe the `(0, usize::MAX, gen)` sentinel and run its drain!
        let c2_drained = AtomicBool::new(false);
        let c2_claim = table
            .try_claim_with_drain(1024, 256, 4096, &flags, || {
                c2_drained.store(true, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert!(
            c2_drained.load(Ordering::SeqCst),
            "disjoint claimer C2 must not skip draining while C1's drain is still in flight"
        );
        release_drain.wait();
        let c1_claim = c1.join().unwrap();
        assert!(c1_drained.load(Ordering::SeqCst));
        table.release(c1_claim.start, c1_claim.end);
        table.release(c2_claim.start, c2_claim.end);
        assert_eq!(table.active_count(), 0);
    }

    // Phase 2: If C1's drain fails (or panics), the `(0, usize::MAX, gen)` sentinel persists so
    // disjoint claimer C2 still drains; only after a drain succeeds can a subsequent claimer skip.
    {
        let table = Arc::new(SlotRangeTable::new());
        let flags = Arc::new(BufferFlags::new());
        let _w = table.begin_ordinary_write(0, 64, 4096, true).unwrap();
        drop(_w);

        let enter_fail = Arc::new(Barrier::new(2));
        let release_fail = Arc::new(Barrier::new(2));
        let tbl_c1 = Arc::clone(&table);
        let flags_c1 = Arc::clone(&flags);
        let enter_c1 = Arc::clone(&enter_fail);
        let release_c1 = Arc::clone(&release_fail);

        let c1 = std::thread::spawn(move || {
            tbl_c1.try_claim_with_drain(512, 256, 4096, &flags_c1, || {
                enter_c1.wait();
                release_c1.wait();
                Err(Error::Internal("injected C1 drain failure".into()))
            })
        });

        enter_fail.wait();
        // Concurrent C2 failing its drain too must ALSO leave the sentinel intact.
        let c2_attempted_fail = AtomicBool::new(false);
        assert!(
            table
                .try_claim_with_drain(1536, 256, 4096, &flags, || {
                    c2_attempted_fail.store(true, Ordering::SeqCst);
                    Err(Error::Internal("injected C2 drain failure".into()))
                })
                .is_err()
        );
        assert!(c2_attempted_fail.load(Ordering::SeqCst));
        release_fail.wait();
        assert!(c1.join().unwrap().is_err());
        assert_eq!(table.active_count(), 0);

        // Panicking drain must also preserve the sentinel.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = table.try_claim_with_drain(512, 256, 4096, &flags, || -> crate::Result<()> {
                panic!("injected drain panic");
            });
        }));
        assert!(panic_res.is_err());
        assert_eq!(table.active_count(), 0);

        // Disjoint claimer C3 after C1 failure + panic MUST still drain before claiming.
        let c3_drained = AtomicBool::new(false);
        let c3_claim = table
            .try_claim_with_drain(2048, 256, 4096, &flags, || {
                c3_drained.store(true, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert!(
            c3_drained.load(Ordering::SeqCst),
            "sentinel must persist across failed/panicking drains until a drain succeeds"
        );

        // Once C3's drain succeeded, sentinel is pruned and disjoint C4 needs zero drain.
        let c4_drained = AtomicBool::new(false);
        let c4_claim = table
            .try_claim_with_drain(2560, 256, 4096, &flags, || {
                c4_drained.store(true, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert!(!c4_drained.load(Ordering::SeqCst));
        table.release(c3_claim.start, c3_claim.end);
        table.release(c4_claim.start, c4_claim.end);
        assert_eq!(table.active_count(), 0);
    }
}

#[test]
fn slot_cap_rejects_cross_stream_overwrites_and_preserves_same_stream_reuse() {
    const H2D_A: u64 = 10;
    const H2D_B: u64 = 11;
    const COMP_A: u64 = 20;
    const COMP_B: u64 = 21;

    // 1. Stalled H2D stream A: B cannot overwrite pending_h2d_write, replace wait fence, clear
    //    via B-only proof, or drop/reclaim the slot while A remains undrained.
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(0, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();

        // H2D stream A issues copy -> pending_h2d_write = Some(H2D_A).
        cap.validate_copy_from_pinned(0, 0, 128, 256, 256, H2D_A).unwrap();
        cap.commit_copy_from_pinned(H2D_A, 10);

        // Same-stream FIFO H2D reuse on H2D_A is allowed.
        cap.validate_copy_from_pinned(0, 0, 128, 256, 256, H2D_A).unwrap();
        cap.commit_copy_from_pinned(H2D_A, 12);

        // Cross-stream H2D copy on H2D_B is rejected before driver submission.
        assert_eq!(
            cap.validate_copy_from_pinned(0, 0, 128, 256, 256, H2D_B),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );

        // Compute stream A consumes slot -> ConsumedAwaitingFence while pending_h2d_write(H2D_A) persists.
        cap.validate_record_compute_consumed(COMP_A).unwrap();
        cap.commit_record_compute_consumed(COMP_A, 101, 1, 20);

        // Wait replacement bypass: H2D_B cannot install a wait while H2D_A still has pending DMA!
        assert_eq!(
            cap.validate_wait_compute_consumed(H2D_B, 101, 1, Some(COMP_A)),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );

        // Same-stream H2D_A wait succeeds and transitions to FencedForStream.
        assert!(cap.validate_wait_compute_consumed(H2D_A, 101, 1, Some(COMP_A)).unwrap());
        cap.commit_wait_compute_consumed(H2D_A, 101, 1, 30);

        // H2D_B still refused on retry wait and copy, and B-only proof clears NOTHING.
        assert_eq!(
            cap.validate_wait_compute_consumed(H2D_B, 101, 1, Some(COMP_A)),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );
        assert_eq!(
            cap.validate_copy_from_pinned(0, 0, 128, 256, 256, H2D_B),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );
        assert!(!cap.clear_h2d_with_proof(&StreamDrainProof::new(H2D_B, 999)).unwrap());
        assert_eq!(cap.pending_h2d_write().map(|p| p.stream_id), Some(H2D_A));
        assert!(cap.is_busy_for_drop());

        // Drop with stalled stream A (drain returns false) quarantines and blocks reclaim!
        let disp = cap.resolve_drop(&table, claim, &flags, false, || false);
        assert_eq!(disp, SlotDropDisposition::QuarantineLeak);
        assert!(table.is_quarantined(claim.start, claim.end));
        assert!(flags.is_poisoned());
        assert_eq!(
            table.try_claim(claim.start, claim.len(), 1024, &flags),
            Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
        );
    }

    // 2. Stalled compute stream A: COMP_B cannot overwrite active compute dependency in either
    //    ConsumedAwaitingFence or FencedForStream, blocking B-only proof clear and premature reclaim;
    //    same-stream COMP_A FIFO reuse works, and COMP_B is allowed only after COMP_A is drained.
    {
        let table = SlotRangeTable::new();
        let flags = BufferFlags::new();
        let claim = table.try_claim(0, 256, 1024, &flags).unwrap();
        let mut cap = SlotCapCore::new();

        cap.validate_record_compute_consumed(COMP_A).unwrap();
        cap.commit_record_compute_consumed(COMP_A, 201, 1, 10);

        // Cross-stream COMP_B refused in ConsumedAwaitingFence.
        assert_eq!(
            cap.validate_record_compute_consumed(COMP_B),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );
        // B-only compute proof refused.
        assert_eq!(
            cap.clear_compute_with_proof(&StreamDrainProof::new(COMP_B, 999)),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );

        // Same-stream COMP_A FIFO reuse allowed in ConsumedAwaitingFence.
        cap.validate_record_compute_consumed(COMP_A).unwrap();
        cap.commit_record_compute_consumed(COMP_A, 201, 2, 15);

        // Install fence for H2D_A -> FencedForStream.
        assert!(cap.validate_wait_compute_consumed(H2D_A, 201, 2, Some(COMP_A)).unwrap());
        cap.commit_wait_compute_consumed(H2D_A, 201, 2, 20);

        // Cross-stream COMP_B STILL refused in FencedForStream!
        assert_eq!(
            cap.validate_record_compute_consumed(COMP_B),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );
        // Same-stream COMP_A FIFO reuse allowed in FencedForStream.
        cap.validate_record_compute_consumed(COMP_A).unwrap();
        cap.commit_record_compute_consumed(COMP_A, 201, 3, 25);

        // Draining COMP_A with a fresh proof clears the dependency, allowing COMP_B and clean drop.
        assert!(cap.clear_compute_with_proof(&StreamDrainProof::new(COMP_A, 30)).unwrap());
        cap.validate_record_compute_consumed(COMP_B).unwrap();
        cap.commit_record_compute_consumed(COMP_B, 202, 1, 35);
        assert!(cap.clear_compute_with_proof(&StreamDrainProof::new(COMP_B, 40)).unwrap());
        let disp = cap.resolve_drop(&table, claim, &flags, false, || false);
        assert_eq!(disp, SlotDropDisposition::ReleaseClean);
        let reclaimed = table.try_claim(0, 256, 1024, &flags).unwrap();
        table.release(reclaimed.start, reclaimed.end);
    }

    // 3. After H2D_A is drained via proof, switching to H2D_B succeeds cleanly.
    {
        let mut cap = SlotCapCore::new();
        cap.validate_copy_from_pinned(0, 0, 64, 256, 256, H2D_A).unwrap();
        cap.commit_copy_from_pinned(H2D_A, 10);
        assert_eq!(
            cap.validate_copy_from_pinned(0, 0, 64, 256, 256, H2D_B),
            Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
        );
        assert!(!cap.clear_h2d_with_proof(&StreamDrainProof::new(H2D_A, 15)).unwrap());
        assert!(cap.pending_h2d_write().is_none());
        cap.validate_copy_from_pinned(0, 0, 64, 256, 256, H2D_B).unwrap();
        cap.commit_copy_from_pinned(H2D_B, 20);
    }
}
