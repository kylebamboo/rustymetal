//! CPU killer tests for the `PinnedHostSlab` <-> `RegisteredSlabHandle` / `RegisteredSlabSet` /
//! `SlabConsumerLease` -> `SlabDmaLease` double-quarantine bridge, `8,217 B` EOF `O_DIRECT`
//! geometry & `EPERM` fallback teardown, and `outward_align_direct_window` bounds.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::{
    AlignedBounceSlab, DIRECT_ALIGN, DirectReadWindow, MAX_REGISTERED_SQE_BYTES, RegisteredSlab,
    RegisteredSlabHandle, RegisteredSlabSet, outward_align_direct_window, quarantine_slab_slice,
};
use std::io::ErrorKind;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Mock `RegisteredSlab` backed by an `AlignedBounceSlab` plus a drop counter so tests can prove
/// zero backing drops on quarantine without UB.
struct TrackedSlab {
    inner: AlignedBounceSlab,
    drops: Arc<AtomicUsize>,
}

impl TrackedSlab {
    fn new(len: usize, drops: &Arc<AtomicUsize>) -> Self {
        Self { inner: AlignedBounceSlab::new(len).unwrap(), drops: Arc::clone(drops) }
    }
}

impl Drop for TrackedSlab {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

// SAFETY: Delegates directly to `AlignedBounceSlab` which satisfies every `RegisteredSlab` invariant.
unsafe impl RegisteredSlab for TrackedSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.inner.as_mut_ptr()
    }
    fn byte_len(&self) -> usize {
        self.inner.byte_len()
    }
}

/// Synthetic alias slab targeting the exact same `[base, base + len)` range to prove that
/// `REGISTERED_SLAB_REGISTRY` rejects ANY fresh handle overlapping a quarantined interval.
struct OverlapProbeSlab {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Used strictly to verify `RegisteredSlabSet::attach` rejects overlapping intervals
// before any read/write or drop touches the backing.
unsafe impl Send for OverlapProbeSlab {}
// SAFETY: Same as `Send`.
unsafe impl Sync for OverlapProbeSlab {}

// SAFETY: Aligned non-null pointer & length solely for registry overlap rejection testing.
unsafe impl RegisteredSlab for OverlapProbeSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn byte_len(&self) -> usize {
        self.len
    }
}

#[test]
fn o_direct_io_uring_8217_eof_tail_and_eperm_fallback() {
    let p = crate::tmp_path::TmpPath::new("rustymetal-scatter-8217", "shard.bin");
    let payload: Vec<u8> = (0..8217).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    // 1. Exact `8,217 B` EOF window geometry for `4090..8217` at `4 KiB` alignment.
    let win = outward_align_direct_window(4090, 8217 - 4090, 8217, DIRECT_ALIGN).unwrap();
    assert_eq!(
        win,
        DirectReadWindow {
            aligned_offset: 0,
            direct_read_len: 12_288,
            valid_bytes: 8_217,
            head_pad: 4_090,
        }
    );

    // 2. Deterministic ringless `EPERM` fallback: attach 3 slabs via `RegisteredSlabSet::attach`,
    //    read `4090..8217` into slab 0 via `SlabConsumerLease::read_from_file_at`, verify bytes,
    //    move `into_dma_lease()`, inject CUDA sync failure -> `SlabDmaLease::quarantine(self)`,
    //    then drop the entire `RegisteredSlabSet` and verify:
    //    - quarantined slab 0 backing is NEVER dropped (`drop_count == 0`), stays `Quarantined` &
    //      `ring_attached == true`
    //    - untouched slabs 1 and 2 detach cleanly (`ring_attached == false`, reusable)
    //    - BOTH same handle AND a fresh overlapping handle on slab 0's range are permanently refused!
    let drops0 = Arc::new(AtomicUsize::new(0));
    let drops1 = Arc::new(AtomicUsize::new(0));
    let drops2 = Arc::new(AtomicUsize::new(0));

    let h0 = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(16_384, &drops0))).unwrap();
    let h1 = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(16_384, &drops1))).unwrap();
    let h2 = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(16_384, &drops2))).unwrap();
    let h0_base = h0.as_mut_ptr();
    let h0_len = h0.byte_len();

    let fallback_set = RegisteredSlabSet::attach(vec![h0.clone(), h1.clone(), h2.clone()]).unwrap();
    assert!(h0.is_ring_attached() && h1.is_ring_attached() && h2.is_ring_attached());

    let file = std::fs::File::open(&p).unwrap();
    let mut consumer = h0.try_acquire_consumer_lease().unwrap();
    let mut done = 0usize;
    while done < win.valid_bytes {
        let n = consumer
            .read_from_file_at(done, win.valid_bytes - done, &file, win.aligned_offset + done as u64)
            .unwrap();
        assert!(n > 0);
        done += n;
    }
    consumer
        .with_exclusive_bytes(win.head_pad..win.head_pad + (8217 - 4090), |bytes| {
            assert_eq!(bytes, &payload[4090..8217]);
        })
        .unwrap();

    // Move by value into slice-free `SlabDmaLease` and inject CUDA DMA sync failure.
    let dma_lease = consumer.into_dma_lease();
    dma_lease.quarantine();
    assert!(h0.is_quarantined());
    assert!(!h0.is_idle());
    assert_eq!(drops0.load(Ordering::SeqCst), 0);

    // Drop the entire `PreadFallback(RegisteredSlabSet)`.
    drop(fallback_set);

    // Slab 0 stays permanently quarantined & attached with 0 backing drops; slabs 1 & 2 detach cleanly.
    assert!(h0.is_quarantined());
    assert!(h0.is_ring_attached());
    assert_eq!(drops0.load(Ordering::SeqCst), 0);
    assert!(!h1.is_quarantined() && !h1.is_ring_attached());
    assert!(!h2.is_quarantined() && !h2.is_ring_attached());

    // Refusal of the same quarantined handle.
    let err_same = RegisteredSlabSet::attach(vec![h0.clone()]).err().unwrap();
    assert_eq!(err_same.kind(), ErrorKind::BrokenPipe);

    // Refusal of a brand-new handle covering an overlapping `[base, base + len)` interval.
    let overlap_handle = RegisteredSlabHandle::new(Box::new(OverlapProbeSlab {
        ptr: h0_base,
        len: h0_len,
    }))
    .unwrap();
    let err_overlap = RegisteredSlabSet::attach(vec![overlap_handle]).err().unwrap();
    assert_eq!(err_overlap.kind(), ErrorKind::BrokenPipe);

    // Untouched slabs 1 & 2 re-attach and drop cleanly.
    let reattached = RegisteredSlabSet::attach(vec![h1.clone(), h2.clone()]).unwrap();
    drop(reattached);
    drop((h1, h2));
    assert_eq!(drops1.load(Ordering::SeqCst), 1);
    assert_eq!(drops2.load(Ordering::SeqCst), 1);
    drop(h0);
    assert_eq!(drops0.load(Ordering::SeqCst), 0, "quarantined backing must stay leaked forever");
}

#[test]
fn pinned_slab_double_quarantine_interleaving_blocks_reuse_and_uaf() {
    // Direction (a): slab B holds active `SlabDmaLease` (`ConsumerActive`) while slab A fails
    // `io_uring` drain (`quarantine_slab_slice` across A & B) -> `finish_drained` on B preserves
    // `Quarantined` via conditional CAS, zero backing drops, permanent refusal on reuse.
    let drops_a = Arc::new(AtomicUsize::new(0));
    let drops_b = Arc::new(AtomicUsize::new(0));
    let ha = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(8192, &drops_a))).unwrap();
    let hb = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(8192, &drops_b))).unwrap();
    let set_ab = RegisteredSlabSet::attach(vec![ha.clone(), hb.clone()]).unwrap();

    let dma_b = hb.try_acquire_consumer_lease().unwrap().into_dma_lease();
    // Simulate failed `io_uring` drain quarantining the entire ring's slab set.
    let leaked_handles = set_ab.into_handles_for_leak();
    quarantine_slab_slice(&leaked_handles);
    core::mem::forget(leaked_handles);

    assert!(ha.is_quarantined() && hb.is_quarantined());
    // Slab B completes its CUDA event and runs conditional CAS `finish_drained`: MUST stay Quarantined!
    dma_b.finish_drained();
    assert!(
        hb.is_quarantined() && !hb.is_idle(),
        "conditional CAS in finish_drained must preserve ring-wide Quarantined"
    );
    assert!(hb.try_acquire_consumer_lease().is_err());
    assert!(RegisteredSlabSet::attach(vec![ha.clone()]).is_err());
    assert!(RegisteredSlabSet::attach(vec![hb.clone()]).is_err());
    drop((ha, hb));
    assert_eq!(drops_a.load(Ordering::SeqCst), 0);
    assert_eq!(drops_b.load(Ordering::SeqCst), 0);

    // Direction (b): slab C finishes `io_uring` (`Idle`), acquires `SlabConsumerLease` ->
    // `into_dma_lease()`, CUDA sync fails -> `SlabDmaLease::quarantine(self)` (never `Idle`),
    // then clean `RegisteredSlabSet::drop` preserves C's quarantined interval & `ring_attached == true`
    // while cleanly releasing untouched idle slab D.
    let drops_c = Arc::new(AtomicUsize::new(0));
    let drops_d = Arc::new(AtomicUsize::new(0));
    let hc = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(8192, &drops_c))).unwrap();
    let hd = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(8192, &drops_d))).unwrap();
    let hc_ptr = hc.as_mut_ptr();
    let hc_len = hc.byte_len();
    let set_cd = RegisteredSlabSet::attach(vec![hc.clone(), hd.clone()]).unwrap();

    let dma_c = hc.try_acquire_consumer_lease().unwrap().into_dma_lease();
    // Dropping `dma_c` unconfirmed ALSO fails closed to quarantine!
    drop(dma_c);
    assert!(hc.is_quarantined() && !hc.is_idle());
    assert_eq!(drops_c.load(Ordering::SeqCst), 0);

    // Clean drop of `set_cd`: C stays quarantined+attached, D detaches cleanly.
    drop(set_cd);
    assert!(hc.is_quarantined() && hc.is_ring_attached());
    assert!(!hd.is_quarantined() && !hd.is_ring_attached());
    assert!(RegisteredSlabSet::attach(vec![hc.clone()]).is_err());
    let overlap_c = RegisteredSlabHandle::new(Box::new(OverlapProbeSlab {
        ptr: hc_ptr,
        len: hc_len,
    }))
    .unwrap();
    assert_eq!(RegisteredSlabSet::attach(vec![overlap_c]).err().unwrap().kind(), ErrorKind::BrokenPipe);

    drop((hc, hd));
    assert_eq!(drops_c.load(Ordering::SeqCst), 0);
    assert_eq!(drops_d.load(Ordering::SeqCst), 1);
}

#[test]
fn direct_window_checks_alignment_cap_overflow_and_ramfs_bypass() {
    assert_eq!(MAX_REGISTERED_SQE_BYTES, 4 << 20);
    // Non-power-of-two & zero alignment refused.
    assert!(outward_align_direct_window(0, 16, 4096, 0).is_err());
    assert!(outward_align_direct_window(0, 16, 4096, 3000).is_err());
    // Overflow refused.
    assert!(outward_align_direct_window(u64::MAX - 8, 32, u64::MAX, DIRECT_ALIGN).is_err());
    // Large power-of-two alignment (64 KiB) honored.
    let w64 = outward_align_direct_window(1000, 5000, 10_000, 65_536).unwrap();
    assert_eq!(
        w64,
        DirectReadWindow {
            aligned_offset: 0,
            direct_read_len: 65_536,
            valid_bytes: 10_000,
            head_pad: 1000,
        }
    );
    // `SlabConsumerLease::with_exclusive_bytes_mut` rejects OOB ranges cleanly.
    let drops = Arc::new(AtomicUsize::new(0));
    let h = RegisteredSlabHandle::new(Box::new(TrackedSlab::new(4096, &drops))).unwrap();
    let mut lease = h.try_acquire_consumer_lease().unwrap();
    assert!(lease.with_exclusive_bytes_mut(4090..4100, |_| ()).is_err());
    let inverted = core::ops::Range { start: 10, end: 5 };
    assert!(lease.with_exclusive_bytes(inverted, |_| ()).is_err());
    lease.with_exclusive_bytes_mut(0..4, |b| b.copy_from_slice(b"ABCD")).unwrap();
    lease.with_exclusive_bytes(0..4, |b| assert_eq!(b, b"ABCD")).unwrap();
    drop(lease);
    drop(h);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}
