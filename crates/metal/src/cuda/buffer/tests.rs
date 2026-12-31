//! CPU unit tests for C0 `SlotRangeTable` exclusive claims and `SlotCapCore` compute-fence
//! ordering, retry reconciliation, overflow refusal, and quarantine retention.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::slot_cap::{
    ERR_SLOT_EVENT_MISMATCH, ERR_SLOT_OVERLAP, ERR_SLOT_STREAM_MISMATCH, ERR_SLOT_UNFENCED_WRITE,
    SlotCapCore, SlotFenceState, SlotRangeTable,
};
use crate::Error;
use crate::cuda::capture_state::BufferFlags;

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

    // 2. Exact-fit two-slot ring claim succeeds, overlapping claims are rejected with pinned error.
    let [c0, c1] = table.try_claim_two(128, 256, 192, 128 + 512, &flags).unwrap();
    assert_eq!((c0.start, c0.end), (128, 320));
    assert_eq!((c1.start, c1.end), (384, 576));
    assert_eq!(table.active_count(), 2);

    // Overlapping single and double claims fail before mutating active_count.
    assert_eq!(
        table.try_claim(300, 64, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert_eq!(
        table.try_claim_two(0, 256, 192, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert_eq!(table.active_count(), 2);

    // Releasing both claims allows reclaiming the exact same range.
    table.release(c0.start, c0.end);
    table.release(c1.start, c1.end);
    assert_eq!(table.active_count(), 0);
    let [r0, r1] = table.try_claim_two(128, 256, 192, 128 + 512, &flags).unwrap();
    assert_eq!(table.active_count(), 2);

    // 3. C0 compute-fence state machine: Initial -> Consumed -> Fenced -> Drain / Retry / Errors.
    let mut cap = SlotCapCore::new();
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);
    // InitialUnconsumed permits copy on any stream, still validates overflow/OOB.
    cap.validate_copy_from_pinned(0, 0, 128, 192, 192, 10).unwrap();
    assert!(matches!(
        cap.validate_copy_from_pinned(usize::MAX - 16, 0, 64, 192, 192, 10),
        Err(Error::OutOfBounds { .. })
    ));
    assert!(matches!(
        cap.validate_copy_from_pinned(0, usize::MAX - 16, 64, 192, 192, 10),
        Err(Error::OutOfBounds { .. })
    ));

    // Recording compute consumption locks out unfenced writes before DMA.
    cap.validate_record_compute_consumed().unwrap();
    cap.commit_record_compute_consumed(77);
    assert_eq!(cap.fence_state(), SlotFenceState::ConsumedAwaitingFence { event_id: 77 });
    assert_eq!(
        cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10),
        Err(Error::InvalidArgument(ERR_SLOT_UNFENCED_WRITE.into()))
    );
    // Wrong event refused.
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 78),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    // Verified h2d drain does NOT clear ConsumedAwaitingFence!
    assert!(!cap.mark_h2d_stream_drained(10));
    assert_eq!(cap.fence_state(), SlotFenceState::ConsumedAwaitingFence { event_id: 77 });

    // Matching wait transitions to FencedForStream; same-stream/same-event retry is idempotent!
    assert!(cap.validate_wait_compute_consumed(10, 77).unwrap());
    cap.commit_wait_compute_consumed(10, 77);
    assert_eq!(cap.fence_state(), SlotFenceState::FencedForStream { stream_id: 10, event_id: 77 });
    assert!(!cap.validate_wait_compute_consumed(10, 77).unwrap());

    // Wrong event or wrong upload stream refused before DMA.
    assert_eq!(
        cap.validate_wait_compute_consumed(10, 99),
        Err(Error::InvalidArgument(ERR_SLOT_EVENT_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_wait_compute_consumed(11, 77),
        Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
    );
    assert_eq!(
        cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 11),
        Err(Error::InvalidArgument(ERR_SLOT_STREAM_MISMATCH.into()))
    );
    // Matching upload stream permitted.
    cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10).unwrap();

    // Verified h2d drain clears ONLY for matching stream.
    assert!(!cap.mark_h2d_stream_drained(11));
    assert_eq!(cap.fence_state(), SlotFenceState::FencedForStream { stream_id: 10, event_id: 77 });
    assert!(cap.mark_h2d_stream_drained(10));
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);

    // Verified compute drain clears ConsumedAwaitingFence.
    cap.commit_record_compute_consumed(88);
    cap.mark_compute_drained();
    assert_eq!(cap.fence_state(), SlotFenceState::InitialUnconsumed);

    // Quarantine is terminal and leaves range permanently claimed in table.
    cap.quarantine();
    flags.mark_poisoned();
    assert_eq!(cap.fence_state(), SlotFenceState::Quarantined);
    assert!(cap.validate_copy_from_pinned(0, 0, 64, 192, 192, 10).is_err());
    assert!(cap.validate_wait_compute_consumed(10, 88).is_err());
    assert!(cap.validate_record_compute_consumed().is_err());
    assert!(!cap.mark_h2d_stream_drained(10));
    cap.mark_compute_drained();
    assert_eq!(cap.fence_state(), SlotFenceState::Quarantined);

    // Overlapping claim against quarantined range returns ERR_SLOT_OVERLAP; non-overlapping claim
    // against poisoned backing is also refused.
    assert_eq!(
        table.try_claim(r0.start, 64, 1024, &flags),
        Err(Error::InvalidArgument(ERR_SLOT_OVERLAP.into()))
    );
    assert!(table.try_claim(0, 64, 1024, &flags).is_err());
    let _ = r1;
}
