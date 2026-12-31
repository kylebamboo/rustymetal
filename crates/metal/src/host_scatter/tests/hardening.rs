#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::linux_abi::{
    IORING_ASYNC_CANCEL_ALL, IORING_ASYNC_CANCEL_ANY, SqSubmitTracker,
};
use super::super::pread_pool::{PreadShard, PreadWorkerPool};
use super::super::*;
use super::{DropCounter, make_fixture_bytes};
use crate::tmp_path::TmpPath;
use crate::win32_abi::{WAIT_TIMEOUT, ntstatus_is_error};
use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

struct OversizedSlab {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: test-only descriptor rejected at construction (`len > isize::MAX`); never dereferenced.
unsafe impl Send for OversizedSlab {}
// SAFETY: test-only descriptor rejected at construction (`len > isize::MAX`); never dereferenced.
unsafe impl Sync for OversizedSlab {}
// SAFETY: test-only descriptor used strictly to prove `RegisteredSlabHandle::new` rejects `len > isize::MAX`.
unsafe impl RegisteredSlab for OversizedSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn byte_len(&self) -> usize {
        self.len
    }
}

struct SentinelSlab {
    inner: AlignedBounceSlab,
}

impl SentinelSlab {
    fn new(len: usize, fill: u8) -> Self {
        let mut inner = AlignedBounceSlab::new(len).unwrap();
        inner.as_mut_slice().fill(fill);
        Self { inner }
    }
}

// SAFETY: backed by `AlignedBounceSlab` (stable 4096-aligned initialized allocation `<= isize::MAX`).
unsafe impl RegisteredSlab for SentinelSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.inner.as_mut_ptr()
    }
    fn byte_len(&self) -> usize {
        self.inner.byte_len()
    }
}

#[test]
fn registered_slab_enforces_isize_bound_and_exposes_initialized_pre_read_and_partial_fill_slices() {
    let over_isize = (isize::MAX as usize) + 1;
    assert!(over_isize.is_multiple_of(DIRECT_ALIGN));
    assert_eq!(AlignedBounceSlab::new(over_isize).err().unwrap().kind(), ErrorKind::InvalidInput);

    let dummy = AlignedBounceSlab::new(DIRECT_ALIGN).unwrap();
    let bad = OversizedSlab { ptr: dummy.as_mut_ptr(), len: over_isize };
    assert_eq!(RegisteredSlabHandle::new(Box::new(bad)).err().unwrap().kind(), ErrorKind::InvalidInput);

    // Pre-read lease on fresh zero-initialized AlignedBounceSlab.
    let zero_handle =
        RegisteredSlabHandle::new(Box::new(AlignedBounceSlab::new(BOUNCE_SLOT_STRIDE).unwrap()))
            .unwrap();
    {
        let lease = zero_handle.try_acquire_consumer_lease().unwrap();
        assert_eq!(lease.byte_len(), BOUNCE_SLOT_STRIDE);
        assert!(lease.as_slice().iter().all(|&b| b == 0));
    }

    // Pre-read and partial-fill leases on sentinel-initialized slab (`0xA5`).
    let sentinel_handle =
        RegisteredSlabHandle::new(Box::new(SentinelSlab::new(BOUNCE_SLOT_STRIDE, 0xA5))).unwrap();
    {
        let pre_lease = sentinel_handle.try_acquire_consumer_lease().unwrap();
        assert!(pre_lease.as_slice().iter().all(|&b| b == 0xA5));
    }

    // Simulate a partial DMA fill of the first 4096 bytes while leaving [4096..8192) untouched.
    let dma = sentinel_handle.try_begin_dma().unwrap();
    let pattern = make_fixture_bytes(DIRECT_ALIGN);
    // SAFETY: `dma` holds exclusive `DmaInFlight` access to this 8192-byte initialized slab.
    unsafe {
        core::ptr::copy_nonoverlapping(pattern.as_ptr(), sentinel_handle.as_mut_ptr(), DIRECT_ALIGN);
    }
    dma.release_clean();

    let post_lease = sentinel_handle.try_acquire_consumer_lease().unwrap();
    let bytes = post_lease.as_slice();
    assert_eq!(&bytes[..DIRECT_ALIGN], pattern.as_slice());
    assert!(bytes[DIRECT_ALIGN..].iter().all(|&b| b == 0xA5));
}

#[test]
fn uring_cancel_flags_and_tracker_reject_stale_inflight_and_leak_poisoned_zero_inflight() {
    assert_eq!(IORING_ASYNC_CANCEL_ALL, 1 << 0);
    assert_eq!(IORING_ASYNC_CANCEL_ANY, 1 << 2);
    assert_eq!(IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL, 5);

    // Reject unresolved inflight or published_unsubmitted SQEs (e.g. after caught unwind).
    let mut t_inflight = SqSubmitTracker::default();
    t_inflight.record_published(2).unwrap();
    t_inflight.record_submitted(2).unwrap();
    assert_eq!(t_inflight.ensure_usable().unwrap_err().kind(), ErrorKind::BrokenPipe);

    let mut t_unsub = SqSubmitTracker::default();
    t_unsub.record_published(1).unwrap();
    assert_eq!(t_unsub.ensure_usable().unwrap_err().kind(), ErrorKind::BrokenPipe);

    // Over-reap and over-submit both return Err and poison+retire the tracker.
    assert!(t_inflight.record_reaped(3).is_err());
    assert!(t_inflight.poisoned && t_inflight.retired);
    assert!(t_unsub.record_submitted(2).is_err());
    assert!(t_unsub.poisoned && t_unsub.retired);

    // Poisoned ring with inflight == 0 MUST still quarantine and leak (never detach/unmap).
    let slab_drops = Arc::new(AtomicUsize::new(0));
    let ring_drops = Arc::new(AtomicUsize::new(0));
    let fd_drops = Arc::new(AtomicUsize::new(0));
    let quarantined = Arc::new(AtomicBool::new(false));
    let q_flag = Arc::clone(&quarantined);
    {
        let mut inflight = 0usize;
        let mut poisoned = true;
        let mut slabs = vec![DropCounter { drops: Arc::clone(&slab_drops) }];
        let mut ring = Some(DropCounter { drops: Arc::clone(&ring_drops) });
        let mut handles = vec![DropCounter { drops: Arc::clone(&fd_drops) }];
        let drained = drain_or_leak_resources(
            &mut inflight,
            &mut poisoned,
            &mut slabs,
            &mut ring,
            &mut handles,
            |_| q_flag.store(true, Ordering::Release),
            |_| true,
        );
        assert!(!drained && poisoned);
        assert!(slabs.is_empty() && ring.is_none() && handles.is_empty());
    }
    assert!(quarantined.load(Ordering::Acquire));
    assert_eq!(slab_drops.load(Ordering::Acquire), 0);
    assert_eq!(ring_drops.load(Ordering::Acquire), 0);
    assert_eq!(fd_drops.load(Ordering::Acquire), 0);
}

#[test]
fn production_iocp_reap_loop_bounds_mixed_failure_drain_and_poisons_immediately_on_overcount() {
    struct MockIocpCtx {
        pending_iocp: usize,
        poisoned: bool,
        slabs: Vec<DropCounter>,
        res: Option<DropCounter>,
        shards: Vec<DropCounter>,
        infinite_waits: usize,
        bounded_drain_polls: usize,
        bounded_drain_calls: usize,
        immediate_poison_calls: usize,
        ok_entries: usize,
    }

    impl MockIocpCtx {
        fn new(pending_iocp: usize, drops: &Arc<AtomicUsize>) -> Self {
            Self {
                pending_iocp,
                poisoned: false,
                slabs: vec![DropCounter { drops: Arc::clone(drops) }],
                res: Some(DropCounter { drops: Arc::clone(drops) }),
                shards: vec![DropCounter { drops: Arc::clone(drops) }],
                infinite_waits: 0,
                bounded_drain_polls: 0,
                bounded_drain_calls: 0,
                immediate_poison_calls: 0,
                ok_entries: 0,
            }
        }

        fn cancel_and_bounded_timeout_drain(&mut self) -> bool {
            self.bounded_drain_calls += 1;
            let mut tracker = BoundedDrainTracker::default();
            let polls = &mut self.bounded_drain_polls;
            drain_or_leak_resources(
                &mut self.pending_iocp,
                &mut self.poisoned,
                &mut self.slabs,
                &mut self.res,
                &mut self.shards,
                |_| {},
                |pending| loop {
                    *polls += 1;
                    match tracker.record_poll(pending, false, 0, WAIT_TIMEOUT) {
                        DrainStepDecision::Continue => continue,
                        DrainStepDecision::Done => return true,
                        DrainStepDecision::AbortPoison => return false,
                    }
                },
            )
        }

        fn poison_and_leak_immediately(&mut self) {
            self.immediate_poison_calls += 1;
            self.poisoned = true;
            let _ = drain_or_leak_resources(
                &mut self.pending_iocp,
                &mut self.poisoned,
                &mut self.slabs,
                &mut self.res,
                &mut self.shards,
                |_| {},
                |_| false,
            );
        }
    }

    // Case A: 4 pending, 3 removed including a failure, then only timeouts.
    // Production `drive_iocp_reap_loop` MUST account all 3 entries (pending -> 1), NEVER re-enter
    // INFINITE wait, switch to bounded drain (3 timeouts -> poison/leak), and preserve first error.
    let drops_a = Arc::new(AtomicUsize::new(0));
    {
        let mut ctx = MockIocpCtx::new(4, &drops_a);
        let mut entries = [0usize; IOCP_BATCH_CAPACITY];
        let err = drive_iocp_reap_loop(
            &mut ctx,
            4,
            &mut entries,
            |c, buf| {
                c.infinite_waits += 1;
                buf[0] = 0xC000_0001; // failing NTSTATUS
                buf[1] = 0; // success
                buf[2] = 0; // success
                Ok(3)
            },
            |c, &status| {
                if ntstatus_is_error(status) {
                    Err(io::Error::other("first mixed-batch NTSTATUS error"))
                } else {
                    c.ok_entries += 1;
                    Ok(())
                }
            },
            |c, p| c.pending_iocp = p,
            |c| c.cancel_and_bounded_timeout_drain(),
            |c| c.poison_and_leak_immediately(),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "first mixed-batch NTSTATUS error");
        assert_eq!(ctx.infinite_waits, 1, "must never re-enter INFINITE wait after failed batch");
        assert_eq!(ctx.ok_entries, 2, "must account remaining ok entries in mixed batch");
        assert_eq!(ctx.pending_iocp, 1, "pending count decremented 4 -> 1 before drain");
        assert_eq!(ctx.bounded_drain_calls, 1);
        assert_eq!(ctx.bounded_drain_polls, MAX_DRAIN_TIMEOUTS);
        assert_eq!(ctx.immediate_poison_calls, 0);
        assert!(ctx.poisoned);
    }
    assert_eq!(drops_a.load(Ordering::Acquire), 0, "resources must be leaked on failed drain");

    // Case B: Over-count (pending = 2, removed = 3) MUST immediately poison/leak without drain.
    let drops_b = Arc::new(AtomicUsize::new(0));
    {
        let mut ctx = MockIocpCtx::new(2, &drops_b);
        let mut entries = [0usize; IOCP_BATCH_CAPACITY];
        let err = drive_iocp_reap_loop(
            &mut ctx,
            2,
            &mut entries,
            |c, _| {
                c.infinite_waits += 1;
                Ok(3)
            },
            |_, _| Ok(()),
            |c, p| c.pending_iocp = p,
            |c| c.cancel_and_bounded_timeout_drain(),
            |c| c.poison_and_leak_immediately(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("removed > pending_iocp"));
        assert_eq!(ctx.infinite_waits, 1);
        assert_eq!(ctx.bounded_drain_calls, 0, "over-count must not trust subsequent drain polls");
        assert_eq!(ctx.immediate_poison_calls, 1);
        assert!(ctx.poisoned);
    }
    assert_eq!(drops_b.load(Ordering::Acquire), 0, "resources must be leaked immediately on over-count");
}

#[test]
fn pread_pool_worker_panic_waits_for_delayed_sibling_and_refuses_later_work_including_inline() {
    let dir = TmpPath::dir("rmx-scatter-panic", "work");
    let shard = dir.join("panic.bin");
    let data = make_fixture_bytes(8 * DIRECT_ALIGN);
    std::fs::write(&shard, &data).unwrap();
    let file = crate::fs_ops::open_nofollow(&shard).unwrap();

    let barrier = Arc::new(Barrier::new(2));
    let sibling_finished = Arc::new(AtomicBool::new(false));
    let sibling_entered = Arc::new(AtomicUsize::new(0));
    let b_c = Arc::clone(&barrier);
    let sf_c = Arc::clone(&sibling_finished);
    let se_c = Arc::clone(&sibling_entered);

    let pool = PreadWorkerPool::build_with_hooks(
        vec![PreadShard { file: Arc::new(file), len: data.len() as u64 }],
        ScatterBackendKind::LinuxPreadPool,
        2,
        false,
        |id, task| std::thread::Builder::new().name(format!("rmx-panic-test-{id}")).spawn(task),
        |_| Ok(()),
        Some(Arc::new(move |job_idx| {
            let slot = se_c.fetch_add(1, Ordering::AcqRel);
            if slot < 2 {
                b_c.wait();
                if job_idx == 1 {
                    panic!("injected scatter worker panic");
                }
                // Delayed sibling keeps running after partner panics; caller MUST wait for it.
                std::thread::sleep(Duration::from_millis(30));
                sf_c.store(true, Ordering::Release);
            }
        })),
    )
    .unwrap();
    let alive = pool.alive_workers_counter();

    // Multi-job wave (3 separate non-contiguous jobs on 2 workers).
    let multi = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 8192 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 16_384 },
    ];
    let mut callbacks = 0usize;
    let err = pool
        .read_scatter(&multi, &mut |_, _| {
            callbacks += 1;
            Ok(())
        })
        .unwrap_err();
    assert!(err.to_string().contains("panicked"));
    assert_eq!(callbacks, 0);
    assert!(
        sibling_finished.load(Ordering::Acquire),
        "caller must wait for in-progress sibling worker before returning"
    );
    // Surviving sibling worker is still alive (did NOT panic out-of-bounds).
    assert_eq!(alive.load(Ordering::Acquire), 1);

    // Subsequent work MUST be deterministically refused, INCLUDING 1-span caller-inline jobs!
    let inline_read = [AlignedDiskRead {
        file_idx: 0,
        flags_reserved: 0,
        aligned_len: 4096,
        aligned_offset: 0,
    }];
    let err_inline = pool.read_scatter(&inline_read, &mut |_, _| { callbacks += 1; Ok(()) }).unwrap_err();
    assert_eq!(err_inline.kind(), ErrorKind::BrokenPipe);
    let err_multi = pool.read_scatter(&multi, &mut |_, _| { callbacks += 1; Ok(()) }).unwrap_err();
    assert_eq!(err_multi.kind(), ErrorKind::BrokenPipe);
    assert_eq!(callbacks, 0);

    drop(pool);
    assert_eq!(alive.load(Ordering::Acquire), 0, "surviving worker must join cleanly on drop");
}

#[test]
fn pread_pool_bounded_waves_preserve_indices_cap_slots_and_reject_invalid_tail_with_zero_work() {
    let dir = TmpPath::dir("rmx-scatter-waves", "work");
    let shard = dir.join("waves.bin");
    let data = make_fixture_bytes(16 * DIRECT_ALIGN);
    std::fs::write(&shard, &data).unwrap();

    // 531 reads (> 2 * DEFAULT_WAVE_SLOTS = 512) in non-sorted order spanning multiple pages.
    const TOTAL_READS: usize = DEFAULT_WAVE_SLOTS * 2 + 19;
    let reads: Vec<AlignedDiskRead> = (0..TOTAL_READS)
        .map(|i| {
            let page = (i * 7 + 3) % 16;
            AlignedDiskRead {
                file_idx: 0,
                flags_reserved: 0,
                aligned_len: DIRECT_ALIGN as u32,
                aligned_offset: (page * DIRECT_ALIGN) as u64,
            }
        })
        .collect();

    let check_pool = |pool: &PreadWorkerPool| {
        // Invalid final item after > DEFAULT_WAVE_SLOTS valid items MUST do zero work.
        let mut with_bad_tail = reads.clone();
        with_bad_tail.push(AlignedDiskRead {
            file_idx: 0,
            flags_reserved: 0,
            aligned_len: DIRECT_ALIGN as u32,
            aligned_offset: data.len() as u64,
        });
        let wakeups_before = pool.condvar_wakeups();
        let mut bad_cb = 0usize;
        let err = pool
            .read_scatter(&with_bad_tail, &mut |_, _| {
                bad_cb += 1;
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(bad_cb, 0);
        assert_eq!(pool.condvar_wakeups(), wakeups_before);
        assert_eq!(pool.allocated_slots(), 0, "invalid batch must allocate zero bounce slots");

        // Valid multi-wave read: exact 0-ULP parity at every original index, bounded slots.
        let mut seen = vec![false; TOTAL_READS];
        pool.read_scatter(&reads, &mut |orig_idx, bytes| {
            assert!(!seen[orig_idx], "duplicate callback for orig_idx {orig_idx}");
            seen[orig_idx] = true;
            let off = reads[orig_idx].aligned_offset as usize;
            assert_eq!(bytes, &data[off..off + DIRECT_ALIGN]);
            Ok(())
        })
        .unwrap();
        assert!(seen.into_iter().all(|v| v));
        assert!(
            pool.allocated_slots() <= DEFAULT_WAVE_SLOTS,
            "slot high-water {} exceeded DEFAULT_WAVE_SLOTS ({DEFAULT_WAVE_SLOTS})",
            pool.allocated_slots()
        );
    };

    let tier3 =
        PreadWorkerPool::open_fallback(core::slice::from_ref(&shard), ScatterBackendKind::LinuxPreadPool)
            .unwrap();
    check_pool(&tier3);

    #[cfg(target_os = "macos")]
    {
        let f = crate::fs_ops::open_nofollow(&shard).unwrap();
        let darwin = PreadWorkerPool::from_darwin_shards(
            vec![PreadShard { file: Arc::new(f), len: data.len() as u64 }],
            ScatterBackendKind::DarwinBufferedPool,
        )
        .unwrap();
        check_pool(&darwin);
    }
}

#[test]
fn worker_init_failure_preserves_errno_joins_all_workers_and_performs_no_reads() {
    let dir = TmpPath::dir("rmx-scatter-init-err", "work");
    let shard = dir.join("init.bin");
    std::fs::write(&shard, vec![0x55u8; DIRECT_ALIGN]).unwrap();
    let file = crate::fs_ops::open_nofollow(&shard).unwrap();

    let live_counter = Arc::new(AtomicUsize::new(0));
    let spawned = Arc::new(AtomicUsize::new(0));
    let live_c = Arc::clone(&live_counter);
    let spawned_c = Arc::clone(&spawned);

    let injected_errno = crate::posix_consts::ERRNO_EPERM;
    let res = PreadWorkerPool::build_with_hooks(
        vec![PreadShard { file: Arc::new(file), len: DIRECT_ALIGN as u64 }],
        ScatterBackendKind::LinuxPreadPool,
        4,
        false,
        move |id, task| {
            spawned_c.fetch_add(1, Ordering::AcqRel);
            let live = Arc::clone(&live_c);
            std::thread::Builder::new().name(format!("rmx-init-err-{id}")).spawn(move || {
                live.fetch_add(1, Ordering::AcqRel);
                task();
                live.fetch_sub(1, Ordering::AcqRel);
            })
        },
        move |id| {
            if id == 1 {
                Err(io::Error::from_raw_os_error(injected_errno))
            } else {
                Ok(())
            }
        },
        None,
    );
    let err = res.err().expect("second-worker init error must fail pool open");
    assert_eq!(err.raw_os_error(), Some(injected_errno));
    assert_eq!(spawned.load(Ordering::Acquire), 4, "all workers spawned before handshake failed");
    assert_eq!(live_counter.load(Ordering::Acquire), 0, "all spawned workers must be joined");
}

#[test]
fn callback_kind_query_and_nested_read_scatter_fail_promptly_without_deadlock() {
    let dir = TmpPath::dir("rmx-scatter-reentry", "work");
    let shard = dir.join("reentry.bin");
    let data = make_fixture_bytes(4 * DIRECT_ALIGN);
    std::fs::write(&shard, &data).unwrap();

    let backends: Vec<Box<dyn ScatterReadBackend>> = vec![
        open_scatter_backend(core::slice::from_ref(&shard)).unwrap(),
        open_pread_pool_fallback(core::slice::from_ref(&shard)).unwrap(),
    ];

    let outer_reads = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 8192 },
    ];
    let nested_read = [AlignedDiskRead {
        file_idx: 0,
        flags_reserved: 0,
        aligned_len: 4096,
        aligned_offset: 4096,
    }];

    for backend in &backends {
        let expected_kind = backend.kind();
        let mut got = vec![Vec::new(); 2];
        let mut nested_callbacks = 0usize;
        backend
            .read_scatter(&outer_reads, &mut |idx, bytes| {
                // Lock-free metadata queries inside callback must never deadlock.
                assert_eq!(backend.kind(), expected_kind);
                assert_eq!(backend.shard_count(), 1);
                assert_eq!(backend.shard_len(0), Some(data.len() as u64));

                // Nested `read_scatter` on the same backend must fail promptly (ResourceBusy).
                let nested_err = backend
                    .read_scatter(&nested_read, &mut |_, _| {
                        nested_callbacks += 1;
                        Ok(())
                    })
                    .unwrap_err();
                assert_eq!(nested_err.kind(), ErrorKind::ResourceBusy);

                got[idx] = bytes.to_vec();
                Ok(())
            })
            .unwrap();
        assert_eq!(nested_callbacks, 0);
        assert_eq!(got[0], &data[0..4096]);
        assert_eq!(got[1], &data[8192..12_288]);
    }

    // Verify `WaveGate` serializes distinct threads cleanly while rejecting same-thread reentry.
    let gate = Arc::new(WaveGate::new());
    let g1 = gate.acquire().unwrap();
    assert_eq!(gate.acquire().err().unwrap().kind(), ErrorKind::ResourceBusy);
    let gate_t = Arc::clone(&gate);
    let acquired_by_other = Arc::new(AtomicBool::new(false));
    let acq_c = Arc::clone(&acquired_by_other);
    let t = std::thread::spawn(move || {
        let _g2 = gate_t.acquire().unwrap();
        acq_c.store(true, Ordering::Release);
    });
    std::thread::sleep(Duration::from_millis(15));
    assert!(!acquired_by_other.load(Ordering::Acquire));
    drop(g1);
    t.join().unwrap();
    assert!(acquired_by_other.load(Ordering::Acquire));
}
