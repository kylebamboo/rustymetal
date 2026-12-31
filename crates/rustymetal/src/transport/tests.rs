//! Unit tests for `transport` internals: sub-64 MiB multi-chunk streaming, 3-slot backpressure,
//! and DMA-safe drop ordering before destination `Storage` release.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Barrier;

fn discrete_caps(page_size: usize) -> TransportCapabilities {
    TransportCapabilities {
        unified_memory: false,
        coherent_host_map: false,
        os_page_size: page_size,
        max_buffer_length: 1usize << 30,
        device_vram_bytes: 16u64 << 30,
        host_ram_bytes: Some(64u64 << 30),
        rlimit_memlock_bytes: None,
        io_uring_available: false,
        cufile_gds_available: false,
        local_world_size: 1,
    }
}

#[test]
fn small_ring_multi_chunk_streaming_and_backpressure_work_cleanly() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-transport-chunk", "shard.bin");
    let payload: Vec<u8> = (0..(96 * 1024 + 317)).map(|i| ((i * 41 + 13) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(4096), PAGE_SIZE).unwrap();
    let shard = tr.open_shard(&p, false).unwrap();

    // Unaligned offset (137) + multi-chunk length (> 3 * 16 KiB) exercises outward 4 KiB
    // alignment slicing and slot reuse across all 3 ring slots.
    let off = 137u64;
    let len = 80 * 1024 + 73;
    let fut = tr
        .load_tensor_async(
            shard.as_ref(),
            TensorByteSpan { shard_id: 0, file_offset: off, byte_len: len, verbatim: true, align_bytes: 4 },
            StagingTransform::Verbatim,
            TargetDevice::Gpu,
        )
        .unwrap();
    let st = fut.wait().unwrap();
    assert_eq!(st.read_bytes(0, len).unwrap(), &payload[off as usize..off as usize + len]);
    let m = tr.metrics();
    assert_eq!(m.pinned_ring_capacity_bytes, RING_SLOTS * PAGE_SIZE);
    assert_eq!(m.pinned_ring_inflight_bytes, 0);
    assert_eq!(m.h2d_bytes_copied, len as u64);

    // Real 3-slot Condvar backpressure: hold all 3 slots, spawn a 4th acquirer, release 1 slot.
    let l0 = tr.ring.acquire();
    let l1 = tr.ring.acquire();
    let l2 = tr.ring.acquire();
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, RING_SLOTS * PAGE_SIZE);
    let ring_clone = Arc::clone(&tr.ring);
    let started = Arc::new(Barrier::new(2));
    let started2 = Arc::clone(&started);
    let acquired_4th = Arc::new(AtomicBool::new(false));
    let acquired_4th_2 = Arc::clone(&acquired_4th);
    let t = std::thread::spawn(move || {
        started2.wait();
        let l3 = ring_clone.acquire();
        acquired_4th_2.store(true, Ordering::SeqCst);
        drop(l3);
    });
    started.wait();
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(!acquired_4th.load(Ordering::SeqCst), "4th acquirer must block while 3 slots are in flight");
    drop(l0);
    t.join().unwrap();
    assert!(acquired_4th.load(Ordering::SeqCst));
    drop((l1, l2));
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
}

#[test]
fn dropping_future_tensor_early_drains_synchronously_before_storage_release() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let tr = StagedPinnedRingTransport::new_for_test_small_ring(discrete_caps(4096), PAGE_SIZE).unwrap();
    let lease = tr.ring.acquire().unwrap();
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, PAGE_SIZE);

    let st = Arc::new(Storage::alloc(128).unwrap());
    let weak = Arc::downgrade(&st);
    let drained = Arc::new(AtomicBool::new(false));
    let storage_alive_during_drain = Arc::new(AtomicBool::new(false));
    let drained2 = Arc::clone(&drained);
    let alive2 = Arc::clone(&storage_alive_during_drain);
    let weak2 = weak.clone();

    let fut = FutureTensor::with_lease_and_drain(st, lease, move || {
        // Storage MUST still be alive while the synchronous DMA/I/O drain executes!
        alive2.store(weak2.upgrade().is_some(), Ordering::SeqCst);
        drained2.store(true, Ordering::SeqCst);
        Ok(())
    });

    // Drop without calling wait(): simulates mid-load error/unwind.
    drop(fut);
    assert!(drained.load(Ordering::SeqCst), "Drop must drain pending transfer");
    assert!(
        storage_alive_during_drain.load(Ordering::SeqCst),
        "destination Storage must outlive synchronous drain"
    );
    assert!(weak.upgrade().is_none(), "Storage must be released once drain finishes");
    assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0, "ring slab lease must be released on drop");
}

#[test]
fn resolve_tier_enforces_min_os_page_bytes_floor() {
    assert_eq!(crate::filemap::MIN_OS_PAGE_BYTES, 4096);
    assert!(resolve_tier(TransportPolicy::Auto, &discrete_caps(4096), false).is_ok());
    assert!(resolve_tier(TransportPolicy::Auto, &discrete_caps(PAGE_SIZE), false).is_ok());
    for bad in [0usize, 2048, 6144] {
        assert_eq!(
            resolve_tier(TransportPolicy::Auto, &discrete_caps(bad), false),
            Err(Error::Unsupported(format!("weight_transport: unsupported OS page size {bad}")))
        );
    }
}
