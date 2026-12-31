#![allow(clippy::unwrap_used, clippy::expect_used)]

#[cfg(target_os = "macos")]
mod darwin_policy;
mod hardening;

use super::linux_abi::{
    IoCqringOffsets, IoSqringOffsets, IoUringCqe, IoUringParams, IoUringSqe, IoUringSyncCancelReg,
    IoVec, KernelTimespec, LINUX_EACCES, LINUX_EINVAL, LINUX_ENOMEM, LINUX_ENOSYS, LINUX_EPERM,
    SqSubmitTracker, should_downgrade_to_read_op, should_fallback_to_pread,
};
use super::pread_pool::PreadWorkerPool;
use super::*;
use crate::fs_ops::{NOFOLLOW_REFUSAL_MSG, is_nofollow_err};
use crate::tmp_path::TmpPath;
use crate::win32_abi::{
    ERROR_HANDLE_EOF, ERROR_INVALID_HANDLE, ERROR_IO_PENDING, FileStorageInfo, OverlappedEntry,
    ReadFileOutcome, WAIT_TIMEOUT, classify_readfile_result, ntstatus_is_error,
    plan_iocp_open_flags, should_use_unbuffered_sector_size,
};
use core::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn make_fixture_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| (((i * 73) ^ (i >> 5) ^ 0xA5) & 0xFF) as u8).collect()
}

struct DropCounter {
    drops: Arc<AtomicUsize>,
}

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
    }
}

struct TrackedRegisteredSlab {
    inner: AlignedBounceSlab,
    drops: Arc<AtomicUsize>,
}

impl Drop for TrackedRegisteredSlab {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
    }
}

// SAFETY: delegates to `AlignedBounceSlab` which satisfies all `RegisteredSlab` invariants.
unsafe impl RegisteredSlab for TrackedRegisteredSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.inner.as_mut_ptr()
    }
    fn byte_len(&self) -> usize {
        self.inner.byte_len()
    }
}

struct RawAddrSlab {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: test-only descriptor pointing to an existing allocation; never dereferenced here,
// only used to verify `REGISTERED_SLAB_REGISTRY` rejects overlapping/quarantined address ranges.
unsafe impl Send for RawAddrSlab {}
// SAFETY: test-only address descriptor.
unsafe impl Sync for RawAddrSlab {}
// SAFETY: test-only address descriptor with 4096-aligned non-null pointer & length.
unsafe impl RegisteredSlab for RawAddrSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn byte_len(&self) -> usize {
        self.len
    }
}

#[test]
fn unaligned_safetensors_straddle_and_non_4k_eof_zero_ulp_parity() {
    const DATA_START: usize = 4120;
    const ROWS: usize = 64;
    const ROW_BYTES: usize = 256;
    const TOTAL_LEN: usize = DATA_START + ROWS * ROW_BYTES; // 20,504 B (non-4K EOF)

    let dir = TmpPath::dir("rmx-scatter-f1", "work");
    let shard = dir.join("shard0.safetensors");
    let data = make_fixture_bytes(TOTAL_LEN);
    std::fs::write(&shard, &data).unwrap();

    let backend = open_scatter_backend(core::slice::from_ref(&shard)).unwrap();
    assert_eq!(backend.shard_count(), 1);
    assert_eq!(backend.shard_len(0), Some(TOTAL_LEN as u64));

    // Individual 4096 B read, 8192 B 4K-straddle read (row 15: [7960, 8216)), and non-4K EOF
    // straddle read (row 63: [20248, 20504) -> aligned_off = 16384, aligned_len = 8192, valid = 4120).
    let row0_win = outward_align_direct_window(DATA_START as u64, ROW_BYTES, TOTAL_LEN as u64, DIRECT_ALIGN).unwrap();
    let row15_off = DATA_START + 15 * ROW_BYTES;
    let row15_win = outward_align_direct_window(row15_off as u64, ROW_BYTES, TOTAL_LEN as u64, DIRECT_ALIGN).unwrap();
    assert_eq!(row15_win.direct_read_len, 8192);
    let row63_off = DATA_START + 63 * ROW_BYTES;
    let row63_win = outward_align_direct_window(row63_off as u64, ROW_BYTES, TOTAL_LEN as u64, DIRECT_ALIGN).unwrap();
    assert_eq!(
        row63_win,
        DirectReadWindow { aligned_offset: 16_384, direct_read_len: 8_192, valid_bytes: 4_120, head_pad: 3_864 }
    );

    let direct_reads = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: row0_win.direct_read_len as u32, aligned_offset: row0_win.aligned_offset },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: row15_win.direct_read_len as u32, aligned_offset: row15_win.aligned_offset },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: row63_win.direct_read_len as u32, aligned_offset: row63_win.aligned_offset },
    ];
    let mut got_direct: Vec<Vec<u8>> = vec![Vec::new(); 3];
    backend
        .read_scatter(&direct_reads, &mut |idx, bytes| {
            got_direct[idx] = bytes.to_vec();
            Ok(())
        })
        .unwrap();
    assert_eq!(&got_direct[0][row0_win.head_pad..row0_win.head_pad + ROW_BYTES], &data[DATA_START..DATA_START + ROW_BYTES]);
    assert_eq!(&got_direct[1][row15_win.head_pad..row15_win.head_pad + ROW_BYTES], &data[row15_off..row15_off + ROW_BYTES]);
    assert_eq!(got_direct[2].len(), 4120);
    assert_eq!(&got_direct[2][row63_win.head_pad..row63_win.head_pad + ROW_BYTES], &data[row63_off..row63_off + ROW_BYTES]);

    // Coalesce all 64 rows in reverse order and verify 0-ULP byte-exact parity.
    let mut reqs: Vec<ScatterSpanRequest> = (0..ROWS)
        .rev()
        .map(|r| ScatterSpanRequest {
            file_idx: 0,
            byte_offset: (DATA_START + r * ROW_BYTES) as u64,
            byte_len: ROW_BYTES as u32,
        })
        .collect();
    reqs.push(ScatterSpanRequest { file_idx: 0, byte_offset: TOTAL_LEN as u64, byte_len: 0 });
    let plan = build_coalesced_4k_reads(&reqs, &[TOTAL_LEN as u64]).unwrap();
    assert!(plan.reads.len() < ROWS, "coalescing should merge adjacent 256B rows");
    assert_eq!(plan.mappings[ROWS].read_idx, None);

    let mut buffers = vec![Vec::new(); plan.reads.len()];
    backend
        .read_scatter(&plan.reads, &mut |idx, bytes| {
            buffers[idx] = bytes.to_vec();
            Ok(())
        })
        .unwrap();
    for (req_i, map) in plan.mappings.iter().enumerate() {
        let req = reqs[req_i];
        if req.byte_len == 0 {
            assert_eq!(map.read_idx, None);
            continue;
        }
        let ridx = map.read_idx.unwrap();
        let got = &buffers[ridx][map.slice_offset..map.slice_offset + map.slice_len];
        let want = &data[req.byte_offset as usize..req.byte_offset as usize + req.byte_len as usize];
        assert_eq!(got, want, "0-ULP mismatch at req {req_i}");
    }
}

#[test]
fn contiguous_4k_spans_coalesce_across_8k_bounce_stride() {
    const FULL_PAGES: usize = 40;
    const TAIL_BYTES: usize = 1700;
    const TOTAL_LEN: usize = FULL_PAGES * DIRECT_ALIGN + TAIL_BYTES; // 165,540 B

    let dir = TmpPath::dir("rmx-scatter-f2", "work");
    let shard = dir.join("pages.bin");
    // Distinct page-tagged bytes so any off-by-slot or bounce-stride mis-indexing fails immediately.
    let mut data = vec![0u8; TOTAL_LEN];
    for (off, byte) in data.iter_mut().enumerate() {
        let page = off / DIRECT_ALIGN;
        let within = off % DIRECT_ALIGN;
        *byte = ((page.wrapping_mul(37)) ^ (within.wrapping_mul(13)) ^ (within >> 4)) as u8;
    }
    std::fs::write(&shard, &data).unwrap();

    // Raw 4 KiB requests for pages 0..=35 and 38..=40 (bypassing build_coalesced_4k_reads).
    let mut raw_reads = Vec::with_capacity(39);
    for page in (0..=35).chain(38..=40) {
        raw_reads.push(AlignedDiskRead {
            file_idx: 0,
            flags_reserved: 0,
            aligned_len: DIRECT_ALIGN as u32,
            aligned_offset: (page * DIRECT_ALIGN) as u64,
        });
    }

    let check_backend = |backend: &dyn ScatterReadBackend| {
        let mut seen = vec![false; raw_reads.len()];
        backend
            .read_scatter(&raw_reads, &mut |idx, bytes| {
                assert!(!seen[idx], "duplicate callback idx {idx}");
                seen[idx] = true;
                let off = raw_reads[idx].aligned_offset as usize;
                let want_len = (TOTAL_LEN - off).min(DIRECT_ALIGN);
                assert_eq!(bytes.len(), want_len, "slot_want mismatch at idx {idx}");
                assert_eq!(bytes, &data[off..off + want_len], "0-ULP mismatch at idx {idx}");
                Ok(())
            })
            .unwrap();
        assert!(seen.into_iter().all(|v| v));
    };

    let active = open_scatter_backend(core::slice::from_ref(&shard)).unwrap();
    check_backend(active.as_ref());

    #[cfg(target_os = "macos")]
    {
        use super::darwin_nocache::{plan_packed_spans, preadv_exact_slices_with};
        use super::pread_pool::PreadShard;

        // Verify exact span grouping: 32 + 4 + 3 (final span = 4096 + 4096 + 1700 = 9892 B).
        let expected = validate_aligned_reads(&raw_reads, &[TOTAL_LEN as u64], BOUNCE_SLOT_STRIDE).unwrap();
        let sorted: Vec<(usize, AlignedDiskRead, usize)> = raw_reads
            .iter()
            .zip(expected.iter())
            .enumerate()
            .map(|(i, (&r, &w))| (i, r, w))
            .collect();
        let spans = plan_packed_spans(&sorted);
        let counts: Vec<usize> = spans.iter().map(|s| s.count).collect();
        assert_eq!(counts, vec![32, 4, 3]);
        assert_eq!(spans[0].start_offset, 0);
        assert_eq!(spans[1].start_offset, (32 * DIRECT_ALIGN) as u64);
        assert_eq!(spans[2].start_offset, (38 * DIRECT_ALIGN) as u64);
        let final_span_bytes: usize =
            sorted[spans[2].start_sorted..spans[2].start_sorted + 3].iter().map(|t| t.2).sum();
        assert_eq!(final_span_bytes, 4096 + 4096 + TAIL_BYTES);

        // Verify live DarwinNocachePool AND DarwinBufferedPool (via Policy::Disabled / forced F_NOCACHE).
        let f_nc = crate::fs_ops::open_nofollow(&shard).unwrap();
        crate::file_nocache::set_file_nocache_io(&f_nc, true).unwrap();
        crate::file_nocache::set_file_rdahead_io(&f_nc, false).unwrap();
        let nc_pool = PreadWorkerPool::from_darwin_shards(
            vec![PreadShard { file: Arc::new(f_nc), len: TOTAL_LEN as u64 }],
            ScatterBackendKind::DarwinNocachePool,
        )
        .unwrap();
        assert_eq!(nc_pool.kind(), ScatterBackendKind::DarwinNocachePool);
        check_backend(&nc_pool);
        assert_eq!(nc_pool.last_wave_stats().0, vec![32, 4, 3]);

        let (buf_pool, cause) = darwin_policy::open_with_injected_nocache_failure(&shard);
        assert_eq!(buf_pool.kind(), ScatterBackendKind::DarwinBufferedPool);
        assert!(cause.is_some());
        check_backend(buf_pool.as_ref());

        // Exercise scripted short transfers across a slot boundary AND ending inside the 1,700 B EOF slot.
        let span_off = (38 * DIRECT_ALIGN) as u64;
        let span_src = &data[span_off as usize..TOTAL_LEN];
        let mut b0 = vec![0u8; BOUNCE_SLOT_STRIDE];
        let mut b1 = vec![0u8; BOUNCE_SLOT_STRIDE];
        let mut b2 = vec![0u8; BOUNCE_SLOT_STRIDE];
        let mut slices: [&mut [u8]; 3] = [&mut b0[..4096], &mut b1[..4096], &mut b2[..TAIL_BYTES]];
        let mut step = 0usize;
        let mut observed: Vec<(i64, Vec<usize>)> = Vec::new();
        preadv_exact_slices_with(span_off, &mut slices, |off, active| {
            let lens: Vec<usize> = active.iter().map(|s| s.len()).collect();
            observed.push((off, lens));
            step += 1;
            if step == 1 {
                // Inject EINTR at initial offset.
                return Err(io::Error::from(ErrorKind::Interrupted));
            }
            let base = (off as usize) - (span_off as usize);
            let want_copy = match step {
                2 => 5000, // crosses slot 0 (4096) into slot 1 (+904)
                3 => 3692, // finishes slot 1 (3192) + 500 bytes into 1700 B EOF slot 2
                _ => 1200, // finishes final 1200 bytes of slot 2
            };
            let mut rem = want_copy;
            let mut src_pos = base;
            for dst in active.iter_mut() {
                let take = rem.min(dst.len());
                dst[..take].copy_from_slice(&span_src[src_pos..src_pos + take]);
                src_pos += take;
                rem -= take;
                if rem == 0 {
                    break;
                }
            }
            Ok(want_copy)
        })
        .unwrap();
        assert_eq!(
            observed,
            vec![
                (span_off as i64, vec![4096, 4096, 1700]),
                (span_off as i64, vec![4096, 4096, 1700]),
                ((span_off + 5000) as i64, vec![3192, 1700]),
                ((span_off + 8692) as i64, vec![1200]),
            ]
        );
        assert_eq!(&b0[..4096], &span_src[..4096]);
        assert_eq!(&b1[..4096], &span_src[4096..8192]);
        assert_eq!(&b2[..TAIL_BYTES], &span_src[8192..8192 + TAIL_BYTES]);
    }
}

#[test]
fn forced_tier3_linux_pread_pool_fallback_parity_and_clean_teardown() {
    assert!(should_fallback_to_pread(LINUX_ENOSYS));
    assert!(should_fallback_to_pread(LINUX_EPERM));
    assert!(should_fallback_to_pread(LINUX_EACCES));
    assert!(!should_fallback_to_pread(LINUX_EINVAL));

    const TOTAL_LEN: usize = 20_504;
    let dir = TmpPath::dir("rmx-scatter-f3", "work");
    let shard = dir.join("tier3.bin");
    let data = make_fixture_bytes(TOTAL_LEN);
    std::fs::write(&shard, &data).unwrap();

    let pool = PreadWorkerPool::open_fallback(
        core::slice::from_ref(&shard),
        ScatterBackendKind::LinuxPreadPool,
    )
    .unwrap();
    assert_eq!(pool.kind(), ScatterBackendKind::LinuxPreadPool);
    let alive = pool.alive_workers_counter();

    let reads = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 8192, aligned_offset: 4096 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 8192, aligned_offset: 16_384 },
    ];
    let mut got = vec![Vec::new(); reads.len()];
    pool.read_scatter(&reads, &mut |idx, bytes| {
        got[idx] = bytes.to_vec();
        Ok(())
    })
    .unwrap();
    assert_eq!(got[0], &data[0..4096]);
    assert_eq!(got[1], &data[4096..12_288]);
    assert_eq!(got[2], &data[16_384..TOTAL_LEN]);

    drop(pool);
    assert_eq!(alive.load(Ordering::Acquire), 0, "all worker threads must exit cleanly on Drop");

    // Also verify public `open_pread_pool_fallback` entry point.
    let boxed = open_pread_pool_fallback(core::slice::from_ref(&shard)).unwrap();
    assert_eq!(boxed.kind(), ScatterBackendKind::LinuxPreadPool);
}

#[test]
fn simulated_mid_wave_reap_failure_triggers_drain_or_leak_without_unmap_or_double_free() {
    // Case A: clean drain drops all resources exactly once.
    let slab_drops_ok = Arc::new(AtomicUsize::new(0));
    let ring_drops_ok = Arc::new(AtomicUsize::new(0));
    let handle_drops_ok = Arc::new(AtomicUsize::new(0));
    {
        let mut inflight = 3usize;
        let mut poisoned = false;
        let mut slabs = vec![DropCounter { drops: Arc::clone(&slab_drops_ok) }];
        let mut ring = Some(DropCounter { drops: Arc::clone(&ring_drops_ok) });
        let mut handles = vec![DropCounter { drops: Arc::clone(&handle_drops_ok) }];
        let drained = drain_or_leak_resources(
            &mut inflight,
            &mut poisoned,
            &mut slabs,
            &mut ring,
            &mut handles,
            |_| {},
            |cnt| {
                *cnt = 0;
                true
            },
        );
        assert!(drained && !poisoned && inflight == 0);
    }
    assert_eq!(slab_drops_ok.load(Ordering::Acquire), 1);
    assert_eq!(ring_drops_ok.load(Ordering::Acquire), 1);
    assert_eq!(handle_drops_ok.load(Ordering::Acquire), 1);

    // Case B: failed drain marks poisoned and intentionally leaks slab/ring/handles (`drop_count == 0`).
    let slab_drops_fail = Arc::new(AtomicUsize::new(0));
    let ring_drops_fail = Arc::new(AtomicUsize::new(0));
    let handle_drops_fail = Arc::new(AtomicUsize::new(0));
    {
        let mut inflight = 2usize;
        let mut poisoned = false;
        let mut slabs = vec![DropCounter { drops: Arc::clone(&slab_drops_fail) }];
        let mut ring = Some(DropCounter { drops: Arc::clone(&ring_drops_fail) });
        let mut handles = vec![DropCounter { drops: Arc::clone(&handle_drops_fail) }];
        let drained = drain_or_leak_resources(
            &mut inflight,
            &mut poisoned,
            &mut slabs,
            &mut ring,
            &mut handles,
            |_| {},
            |_| false,
        );
        assert!(!drained && poisoned && inflight == 2);
        assert!(slabs.is_empty() && ring.is_none() && handles.is_empty());
    }
    assert_eq!(slab_drops_fail.load(Ordering::Acquire), 0);
    assert_eq!(ring_drops_fail.load(Ordering::Acquire), 0);
    assert_eq!(handle_drops_fail.load(Ordering::Acquire), 0);
}

#[test]
fn symlink_and_non_regular_shard_refused_with_nofollow_msg() {
    let dir = TmpPath::dir("rmx-scatter-f5", "work");
    let target = dir.join("real.bin");
    let subdir = dir.join("subdir");
    std::fs::write(&target, vec![0x77u8; 4096]).unwrap();
    std::fs::create_dir(&subdir).unwrap();

    for path in [&subdir] {
        for err in [
            open_scatter_backend(core::slice::from_ref(path)).err().unwrap(),
            open_pread_pool_fallback(core::slice::from_ref(path)).err().unwrap(),
        ] {
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
            assert_eq!(err.to_string(), NOFOLLOW_REFUSAL_MSG);
            assert!(is_nofollow_err(&err));
        }
    }

    #[cfg(unix)]
    {
        let link = dir.join("sym.bin");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        for err in [
            open_scatter_backend(core::slice::from_ref(&link)).err().unwrap(),
            open_pread_pool_fallback(core::slice::from_ref(&link)).err().unwrap(),
        ] {
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
            assert_eq!(err.to_string(), NOFOLLOW_REFUSAL_MSG);
            assert!(is_nofollow_err(&err));
        }
    }
}

#[test]
fn registered_slab_exclusivity_duplicate_backing_and_post_quarantine_cross_ring_refusal() {
    let drops_a = Arc::new(AtomicUsize::new(0));
    let drops_b = Arc::new(AtomicUsize::new(0));
    let slab_a = RegisteredSlabHandle::new(Box::new(TrackedRegisteredSlab {
        inner: AlignedBounceSlab::new(8192).unwrap(),
        drops: Arc::clone(&drops_a),
    }))
    .unwrap();
    let slab_b = RegisteredSlabHandle::new(Box::new(TrackedRegisteredSlab {
        inner: AlignedBounceSlab::new(8192).unwrap(),
        drops: Arc::clone(&drops_b),
    }))
    .unwrap();
    let addr_a = slab_a.as_mut_ptr();
    let len_a = slab_a.byte_len();

    // (a) Duplicate handle or overlapping address range rejected within a batch or across rings.
    assert_eq!(
        RegisteredSlabSet::attach(vec![slab_a.clone(), slab_a.clone()]).err().unwrap().kind(),
        ErrorKind::InvalidInput
    );
    let alias_a = RegisteredSlabHandle::new(Box::new(RawAddrSlab { ptr: addr_a, len: len_a })).unwrap();
    let set1 = RegisteredSlabSet::attach(vec![slab_a.clone(), slab_b.clone()]).unwrap();
    assert_eq!(
        RegisteredSlabSet::attach(vec![slab_a.clone()]).err().unwrap().kind(),
        ErrorKind::ResourceBusy
    );
    assert_eq!(
        RegisteredSlabSet::attach(vec![alias_a.clone()]).err().unwrap().kind(),
        ErrorKind::ResourceBusy
    );

    // (b) Mutual exclusion between ConsumerActive and DmaInFlight.
    {
        let dma = slab_a.try_begin_dma().unwrap();
        assert_eq!(slab_a.try_acquire_consumer_lease().err().unwrap().kind(), ErrorKind::ResourceBusy);
        dma.release_clean();
    }
    {
        let lease = slab_a.try_acquire_consumer_lease().unwrap();
        assert_eq!(lease.as_slice().len(), len_a);
        assert_eq!(slab_a.try_begin_dma().err().unwrap().kind(), ErrorKind::ResourceBusy);
    }

    // (c)+(d) Interleaving: slab B holds active SlabConsumerLease while slab A fails DMA drain,
    // triggering ring-wide quarantine across both A and B. Dropping B's lease MUST preserve
    // Quarantined on B, and neither backing is ever dropped or re-attachable.
    let lease_b = slab_b.try_acquire_consumer_lease().unwrap();
    let mut dma_a = Some(slab_a.try_begin_dma().unwrap());
    let mut inflight = 1usize;
    let mut poisoned = false;
    let mut handles = set1.into_handles_for_leak();
    let mut ring: Option<()> = Some(());
    let mut fds: Vec<()> = Vec::new();
    let drained = drain_or_leak_resources(
        &mut inflight,
        &mut poisoned,
        &mut handles,
        &mut ring,
        &mut fds,
        quarantine_slab_slice,
        |_| false,
    );
    assert!(!drained && poisoned);
    if let Some(g) = dma_a.take() {
        g.mark_quarantined();
    }
    // Drop slab B's consumer lease AFTER quarantine; conditional CAS preserves Quarantined!
    drop(lease_b);

    assert!(slab_a.is_quarantined());
    assert!(slab_b.is_quarantined());
    assert_eq!(slab_a.try_acquire_consumer_lease().err().unwrap().kind(), ErrorKind::BrokenPipe);
    assert_eq!(slab_b.try_acquire_consumer_lease().err().unwrap().kind(), ErrorKind::BrokenPipe);
    assert_eq!(
        RegisteredSlabSet::attach(vec![slab_a.clone()]).err().unwrap().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(
        RegisteredSlabSet::attach(vec![slab_b.clone()]).err().unwrap().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(
        RegisteredSlabSet::attach(vec![alias_a]).err().unwrap().kind(),
        ErrorKind::BrokenPipe
    );

    // Dropping caller's clones still keeps backing live (`drop_count == 0`) because leaked set holds Arc.
    drop(slab_a);
    drop(slab_b);
    assert_eq!(drops_a.load(Ordering::Acquire), 0);
    assert_eq!(drops_b.load(Ordering::Acquire), 0);
}

#[test]
fn partial_submission_with_unsubmitted_suffix_retires_ring_and_blocks_stale_wave() {
    let mut tracker = SqSubmitTracker::default();
    let mut enter_calls = 0usize;

    // Publish 4 SQEs, accept 2, then fail retry with -ENOMEM leaving 2 unsubmitted suffix SQEs.
    tracker.record_published(4).unwrap();
    enter_calls += 1;
    tracker.record_submitted(2).unwrap();
    assert_eq!(tracker.published_unsubmitted, 2);
    assert_eq!(tracker.inflight, 2);

    // Reap the 2 accepted CQEs cleanly.
    tracker.record_reaped(2).unwrap();
    assert_eq!(tracker.inflight, 0);
    tracker.finish_submit_failure(true);
    assert!(tracker.retired && !tracker.poisoned);

    // Next wave is rejected immediately with zero io_uring_enter calls.
    let before = enter_calls;
    let err = tracker.record_published(1).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::BrokenPipe);
    assert_eq!(enter_calls, before);

    // Also verify failed drain sets both poisoned and retired.
    let mut t2 = SqSubmitTracker::default();
    t2.record_published(3).unwrap();
    t2.record_submitted(1).unwrap();
    t2.finish_submit_failure(false);
    assert!(t2.poisoned && t2.retired);
    assert_eq!(t2.ensure_usable().unwrap_err().kind(), ErrorKind::BrokenPipe);
}

#[test]
fn iocp_mixed_batch_failure_accounts_all_removed_packets_and_bounds_failed_drain() {
    // Subtest A: pending_iocp = 4; batch 1 removes 3 packets where entry[0] fails (negative NTSTATUS)
    // and entries[1..=2] succeed -> pending_iocp == 1, then batch 2 drains remaining packet to 0.
    let mut acc = IocpBatchAccountant::new(4);
    let batch1 = [0xC000_0001usize, 0usize, 0usize];
    let mut ok_count = 0usize;
    assert!(acc.process_batch(&batch1, |&status| {
        if ntstatus_is_error(status) {
            Err(io::Error::other("simulated NTSTATUS error"))
        } else {
            ok_count += 1;
            Ok(())
        }
    }));
    assert_eq!(ok_count, 2);
    assert_eq!(acc.pending_iocp, 1);
    assert!(acc.first_err.is_some());
    assert!(!acc.protocol_corrupt);

    let batch2 = [0usize];
    assert!(acc.process_batch(&batch2, |_| Ok(())));
    assert_eq!(acc.pending_iocp, 0);

    // Subtest B: bounded drain aborts deterministically at MAX_DRAIN_TIMEOUTS (3) and MAX_DRAIN_ERRORS (4).
    let drops_timeout = Arc::new(AtomicUsize::new(0));
    {
        let mut pending = 2usize;
        let mut poisoned = false;
        let mut slabs = vec![DropCounter { drops: Arc::clone(&drops_timeout) }];
        let mut ring = Some(());
        let mut handles: Vec<()> = Vec::new();
        let mut tracker = BoundedDrainTracker::default();
        let mut polls = 0usize;
        let drained = drain_or_leak_resources(
            &mut pending,
            &mut poisoned,
            &mut slabs,
            &mut ring,
            &mut handles,
            |_| {},
            |p| loop {
                polls += 1;
                match tracker.record_poll(p, false, 0, WAIT_TIMEOUT) {
                    DrainStepDecision::Continue => continue,
                    DrainStepDecision::Done => return true,
                    DrainStepDecision::AbortPoison => return false,
                }
            },
        );
        assert!(!drained && poisoned);
        assert_eq!(polls, MAX_DRAIN_TIMEOUTS);
    }
    assert_eq!(drops_timeout.load(Ordering::Acquire), 0);

    let mut tracker_err = BoundedDrainTracker::default();
    let mut pending2 = 2usize;
    let mut err_polls = 0usize;
    loop {
        err_polls += 1;
        if tracker_err.record_poll(&mut pending2, false, 0, ERROR_INVALID_HANDLE)
            == DrainStepDecision::AbortPoison
        {
            break;
        }
    }
    assert_eq!(err_polls, MAX_DRAIN_ERRORS);
}

#[test]
fn read_scatter_validates_direct_requests_upfront_with_zero_submissions() {
    let dir = TmpPath::dir("rmx-scatter-val", "work");
    let shard = dir.join("valid.bin");
    std::fs::write(&shard, vec![0x11u8; 8192]).unwrap();

    let backends: Vec<Box<dyn ScatterReadBackend>> = vec![
        open_scatter_backend(core::slice::from_ref(&shard)).unwrap(),
        open_pread_pool_fallback(core::slice::from_ref(&shard)).unwrap(),
    ];

    let invalid_cases = [
        // Oversized 12 KiB bounce read (> BOUNCE_SLOT_STRIDE = 8192)
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 12_288, aligned_offset: 0 }, ErrorKind::InvalidInput),
        // Past-EOF offset (== shard_len and > shard_len)
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 8192 }, ErrorKind::UnexpectedEof),
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 12_288 }, ErrorKind::UnexpectedEof),
        // Out-of-range file_idx
        (AlignedDiskRead { file_idx: 1, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 }, ErrorKind::InvalidInput),
        // Non-zero flags_reserved
        (AlignedDiskRead { file_idx: 0, flags_reserved: 1, aligned_len: 4096, aligned_offset: 0 }, ErrorKind::InvalidInput),
        // Unaligned offset & unaligned len
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 512 }, ErrorKind::InvalidInput),
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 512, aligned_offset: 0 }, ErrorKind::InvalidInput),
        // Zero length
        (AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 0, aligned_offset: 0 }, ErrorKind::InvalidInput),
    ];

    for backend in &backends {
        for (bad, want_kind) in invalid_cases {
            let mut callbacks = 0usize;
            // Place a valid read before the bad read to prove zero partial submission occurs.
            let batch = [
                AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
                bad,
            ];
            let err = backend
                .read_scatter(&batch, &mut |_, _| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(err.kind(), want_kind, "wrong error kind for {bad:?}: {err:?}");
            assert_eq!(callbacks, 0, "callback must never fire when upfront validation rejects");
        }
    }
}

#[test]
fn linux_and_win32_abi_layouts_and_pure_state_machines() {
    assert_eq!(size_of::<IoSqringOffsets>(), 40);
    assert_eq!(align_of::<IoSqringOffsets>(), 8);
    assert_eq!(size_of::<IoCqringOffsets>(), 40);
    assert_eq!(align_of::<IoCqringOffsets>(), 8);
    assert_eq!(size_of::<IoUringParams>(), 120);
    assert_eq!(align_of::<IoUringParams>(), 8);
    assert_eq!(offset_of!(IoUringParams, sq_off), 40);
    assert_eq!(offset_of!(IoUringParams, cq_off), 80);
    assert_eq!(size_of::<IoUringSqe>(), 64);
    assert_eq!(align_of::<IoUringSqe>(), 8);
    assert_eq!(offset_of!(IoUringSqe, user_data), 32);
    assert_eq!(size_of::<IoUringCqe>(), 16);
    assert_eq!(align_of::<IoUringCqe>(), 8);
    assert_eq!(size_of::<IoVec>(), 16);
    assert_eq!(size_of::<KernelTimespec>(), 16);
    assert_eq!(size_of::<IoUringSyncCancelReg>(), 64);

    assert_eq!(size_of::<OverlappedEntry>(), 32);
    assert_eq!(align_of::<OverlappedEntry>(), 8);
    assert_eq!(size_of::<FileStorageInfo>(), 28);
    assert_eq!(align_of::<FileStorageInfo>(), 4);

    assert!(should_use_unbuffered_sector_size(512, DIRECT_ALIGN));
    assert!(should_use_unbuffered_sector_size(4096, DIRECT_ALIGN));
    assert!(!should_use_unbuffered_sector_size(0, DIRECT_ALIGN));
    assert!(!should_use_unbuffered_sector_size(8192, DIRECT_ALIGN));
    assert!(!should_use_unbuffered_sector_size(1500, DIRECT_ALIGN));

    assert_ne!(plan_iocp_open_flags(true), plan_iocp_open_flags(false));
    assert_eq!(classify_readfile_result(1, 0, true), ReadFileOutcome::SyncComplete);
    assert_eq!(classify_readfile_result(1, 0, false), ReadFileOutcome::Pending);
    assert_eq!(classify_readfile_result(0, ERROR_IO_PENDING, true), ReadFileOutcome::Pending);
    assert_eq!(classify_readfile_result(0, ERROR_HANDLE_EOF, true), ReadFileOutcome::Eof);
    assert_eq!(classify_readfile_result(0, ERROR_INVALID_HANDLE, true), ReadFileOutcome::Failed(ERROR_INVALID_HANDLE));

    assert!(!ntstatus_is_error(0));
    assert!(ntstatus_is_error(0xC000_0001));
    assert!(should_downgrade_to_read_op(LINUX_ENOMEM));
    assert!(should_downgrade_to_read_op(LINUX_EPERM));
    assert!(should_downgrade_to_read_op(LINUX_EACCES));
    assert!(should_downgrade_to_read_op(LINUX_EINVAL));
    assert!(!should_downgrade_to_read_op(LINUX_ENOSYS));
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_single_span_wave_runs_on_caller_without_wakeups() {
    use super::pread_pool::PreadShard;

    let dir = TmpPath::dir("rmx-scatter-darwin-inline", "work");
    let shard = dir.join("inline.bin");
    let data = make_fixture_bytes(10 * DIRECT_ALIGN);
    std::fs::write(&shard, &data).unwrap();

    let file = crate::fs_ops::open_nofollow(&shard).unwrap();
    let pool = PreadWorkerPool::from_darwin_shards(
        vec![PreadShard { file: Arc::new(file), len: data.len() as u64 }],
        ScatterBackendKind::DarwinNocachePool,
    )
    .unwrap();
    let alive = pool.alive_workers_counter();
    let caller_tid = std::thread::current().id();

    // 1-span wave (4 contiguous 4 KiB pages): executes inline on caller thread with 0 condvar wakeups.
    let single_span = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 4096 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 8192 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 12_288 },
    ];
    let mut got = vec![Vec::new(); single_span.len()];
    pool.read_scatter(&single_span, &mut |i, b| {
        got[i] = b.to_vec();
        Ok(())
    })
    .unwrap();
    assert_eq!(pool.condvar_wakeups(), 0);
    let (iovs, tids) = pool.last_wave_stats();
    assert_eq!(iovs, vec![4]);
    assert_eq!(tids, vec![caller_tid]);
    for (i, buf) in got.iter().enumerate() {
        assert_eq!(buf.as_slice(), &data[i * 4096..(i + 1) * 4096]);
    }

    // Multi-span wave (pages 0, 3, 6 -> 3 separate spans): dispatches to worker pool.
    let multi_span = [
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 6 * 4096 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 },
        AlignedDiskRead { file_idx: 0, flags_reserved: 0, aligned_len: 4096, aligned_offset: 3 * 4096 },
    ];
    let mut got_m = vec![Vec::new(); 3];
    pool.read_scatter(&multi_span, &mut |i, b| {
        got_m[i] = b.to_vec();
        Ok(())
    })
    .unwrap();
    assert_eq!(pool.condvar_wakeups(), 1);
    let (iovs_m, tids_m) = pool.last_wave_stats();
    assert_eq!(iovs_m, vec![1, 1, 1]);
    assert!(tids_m.iter().all(|&t| t != caller_tid), "multi-span wave should execute on helpers");
    assert_eq!(got_m[0], &data[6 * 4096..7 * 4096]);
    assert_eq!(got_m[1], &data[0..4096]);
    assert_eq!(got_m[2], &data[3 * 4096..4 * 4096]);

    drop(pool);
    assert_eq!(alive.load(Ordering::Acquire), 0);
}

#[path = "tests/slab_bridge.rs"]
mod slab_bridge;
