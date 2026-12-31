#![allow(clippy::unwrap_used, clippy::expect_used)]

use metal::sys::scatter::{AlignedDiskRead, ScatterBackendKind, ScatterReadBackend};
use rustymetal::offload::OffloadWeightFormat;
use rustymetal::ple_store::{
    PleTensorDescriptor, RowKey, RowWords, ScatterHookPoint, ScatterPrefetchPool, ShardedRowCache,
    StreamedPleStore, TableLayout, WTINYLFU_SHARDS, WTINYLFU_WAYS_PER_SET,
};
use rustymetal::{Device, Dtype};
use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

#[path = "scatter_rework_fixture.rs"]
mod fixture;
use fixture::{SCATTER_FRAGMENT_BYTES, SCATTER_WAIT, ScatterCallLog, pause_scatter_hook, scatter_f32_desc};

struct SimpleMemBackend {
    shard: Vec<u8>,
}

impl ScatterReadBackend for SimpleMemBackend {
    fn kind(&self) -> ScatterBackendKind { ScatterBackendKind::DarwinBufferedPool }
    fn shard_count(&self) -> usize { 1 }
    fn shard_len(&self, idx: usize) -> Option<u64> { (idx == 0).then_some(self.shard.len() as u64) }
    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        for (i, r) in reads.iter().enumerate() {
            let off = r.aligned_offset as usize;
            let valid = (self.shard.len() - off).min(r.aligned_len as usize);
            on_slot(i, &self.shard[off..off + valid])?;
        }
        Ok(())
    }
}

#[test]
fn scatter_backpressure_lost_wakeup_129_misses_completes_and_reuses_slots() {
    // 193 distinct 4-KiB-spaced rows -> 4 waves (64, 64, 64, 1) exercising 2-slot backpressure.
    // Force exact lost-wakeup schedule deterministically via ScatterScheduleHook:
    // Decode holds Wave 0 until IO fills both slots and pauses on Wave 2 right after failed probes;
    // then Decode releases AND notifies BOTH slots before IO locks `shared.0`.
    let n_rows = 193usize;
    let cols = 4usize;
    let stride = 8_192usize; // force distinct non-coalescing reads so every row is a physical read
    let mut shard = vec![0_u8; n_rows * stride];
    for r in 0..n_rows {
        let base = r * stride;
        for c in 0..cols {
            let v = (r * 10 + c + 1) as f32;
            shard[base + c * 4..base + (c + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    // Use 1 table per row? Better: row_bytes = stride (8192 B, 2048 F32 cols -> 1 read per row!).
    let wide_cols = stride / 4;
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "bp".into(),
        shard_path: PathBuf::from("bp.bin"),
        data_offset: 0,
        rows: n_rows,
        cols: wide_cols,
        row_bytes: stride,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    };
    let mut store = StreamedPleStore::open_with_backend(
        BTreeMap::from([(0u16, desc)]),
        0,
        Dtype::F32,
        Box::new(SimpleMemBackend { shard }),
    )
    .unwrap();

    #[derive(Default)]
    struct SyncState {
        io_paused_after_probe: bool,
        decode_released: usize,
        forced_once: bool,
    }
    let sync = Arc::new((Mutex::new(SyncState::default()), Condvar::new()));
    let sync_hook = Arc::clone(&sync);
    store.set_schedule_hook(Some(Arc::new(move |pt| match pt {
        ScatterHookPoint::DecodeBeforeAcquire => {
            let mut s = sync_hook.0.lock().unwrap();
            if !s.forced_once && s.decode_released == 0 {
                while !s.io_paused_after_probe {
                    s = sync_hook.1.wait(s).unwrap();
                }
            }
        }
        ScatterHookPoint::IoAfterProbeBusy => {
            let mut s = sync_hook.0.lock().unwrap();
            if !s.forced_once {
                s.io_paused_after_probe = true;
                sync_hook.1.notify_all();
                while s.decode_released < 2 {
                    s = sync_hook.1.wait(s).unwrap();
                }
                s.forced_once = true;
            }
        }
        ScatterHookPoint::DecodeAfterReleaseNotify => {
            let mut s = sync_hook.0.lock().unwrap();
            s.decode_released += 1;
            sync_hook.1.notify_all();
        }
    })));

    let reqs: Vec<(u16, Option<u64>)> = (0..n_rows as u64).map(|r| (0u16, Some(r))).collect();
    for step in 0..2 {
        store.submit_step(&reqs, 1, n_rows, wide_cols, Dtype::F32).unwrap();
        let vals = store.finish_step(Device::Cpu).unwrap().to_vec().unwrap();
        assert_eq!(vals.len(), n_rows * wide_cols);
        for r in [0usize, 63, 64, 127, 128, 192] {
            for c in 0..cols {
                assert_eq!(vals[r * wide_cols + c], (r * 10 + c + 1) as f32, "step {step} row {r} col {c}");
            }
        }
        assert_eq!(store.ring_in_flight_flags(), [false, false], "both slots must be released after step {step}");
    }
    assert!(sync.0.lock().unwrap().forced_once, "deterministic lost-wakeup schedule must have triggered");
}

#[test]
fn scatter_shape_overflow_drains_blocked_io_before_changed_damp_retry() {
    struct BlockingOnceBackend {
        shard: Vec<u8>,
        gate: Arc<(Mutex<(bool, bool)>, Condvar)>,
        io_completed: Arc<AtomicBool>,
        block_first: AtomicBool,
    }
    impl ScatterReadBackend for BlockingOnceBackend {
        fn kind(&self) -> ScatterBackendKind { ScatterBackendKind::DarwinBufferedPool }
        fn shard_count(&self) -> usize { 1 }
        fn shard_len(&self, idx: usize) -> Option<u64> { (idx == 0).then_some(self.shard.len() as u64) }
        fn read_scatter(
            &self,
            reads: &[AlignedDiskRead],
            on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
        ) -> io::Result<()> {
            if self.block_first.swap(false, Ordering::AcqRel) {
                let mut g = self.gate.0.lock().unwrap();
                g.0 = true; // entered I/O
                self.gate.1.notify_all();
                while !g.1 {
                    g = self.gate.1.wait(g).unwrap();
                }
            }
            for (i, r) in reads.iter().enumerate() {
                let off = r.aligned_offset as usize;
                let valid = (self.shard.len() - off).min(r.aligned_len as usize);
                on_slot(i, &self.shard[off..off + valid])?;
            }
            self.io_completed.store(true, Ordering::Release);
            Ok(())
        }
    }

    let cols = 4usize;
    let mut shard = vec![0_u8; 4096];
    for c in 0..cols {
        shard[c * 4..(c + 1) * 4].copy_from_slice(&((c + 2) as f32).to_le_bytes());
    }
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let io_completed = Arc::new(AtomicBool::new(false));
    let backend = BlockingOnceBackend {
        shard,
        gate: Arc::clone(&gate),
        io_completed: Arc::clone(&io_completed),
        block_first: AtomicBool::new(true),
    };
    let descs = BTreeMap::from([(
        0u16,
        PleTensorDescriptor {
            table_id: 0,
            tensor_name: "ovf".into(),
            shard_path: PathBuf::from("ovf.bin"),
            data_offset: 0,
            rows: 4,
            cols,
            row_bytes: cols * 4,
            format: OffloadWeightFormat::Dense(Dtype::F32),
            scale: None,
            has_scale_tensor: false,
        },
    )]);
    let layout = TableLayout::from_descriptors(&descs, Some(&[4096])).unwrap();
    let mut pool = ScatterPrefetchPool::new(Box::new(backend), layout).unwrap();
    let mut cache = ShardedRowCache::with_budget_bytes(0, Dtype::F32).unwrap();
    let mut overlay = BTreeMap::new();

    // Submit batch 1 with damp = None; wait until worker is blocked inside read_scatter.
    let _ = pool
        .submit_step_with_overlay(&cache, &overlay, &[(0, Some(0))], 1, cols)
        .unwrap();
    {
        let mut g = gate.0.lock().unwrap();
        while !g.0 {
            g = gate.1.wait(g).unwrap();
        }
    }
    let gate_unblock = Arc::clone(&gate);
    let unblocker = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(25));
        let mut g = gate_unblock.0.lock().unwrap();
        g.1 = true;
        gate_unblock.1.notify_all();
    });

    // Overflow shape product MUST drain workers before returning Err!
    let err = pool
        .finish_step_packed_bytes(&mut cache, &overlay, &BTreeMap::new(), false, &[usize::MAX, 2])
        .unwrap_err()
        .to_string();
    assert!(err.contains("output shape overflow"), "unexpected overflow error: {err}");
    assert!(
        io_completed.load(Ordering::Acquire),
        "finish_step_packed_bytes must drain in-flight I/O before returning Err"
    );
    assert_eq!(pool.ring_in_flight_flags(), [false, false]);
    unblocker.join().unwrap();

    // Retry the SAME key with changed damp 0.25 -> must get exact damped words & release both slots!
    overlay.insert(RowKey { table_id: 0, row_idx: 0 }, 0.25_f32);
    let _ = pool
        .submit_step_with_overlay(&cache, &overlay, &[(0, Some(0))], 1, cols)
        .unwrap();
    let (dt, bytes) = pool
        .finish_step_packed_bytes(&mut cache, &overlay, &BTreeMap::new(), false, &[1, cols])
        .unwrap();
    assert_eq!(dt, Dtype::F32);
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![0.5, 0.75, 1.0, 1.25]);
    assert_eq!(pool.ring_in_flight_flags(), [false, false]);
}

#[test]
fn wtinylfu_fill_invalidate_and_mixed_width_reuse_stay_within_budget_and_alloc_bounds() {
    let min_budget = ShardedRowCache::min_active_budget_bytes();
    let mut cache = ShardedRowCache::with_budget_bytes(min_budget, Dtype::F32).unwrap();
    assert_eq!(cache.shard_count(), WTINYLFU_SHARDS);
    assert_eq!(cache.sets_per_shard(), 1);

    // Gather 16 distinct keys per shard (all 64 shards full -> 1024 narrow cells).
    let mut per_shard: Vec<Vec<RowKey>> = vec![Vec::new(); WTINYLFU_SHARDS];
    let mut row = 0u64;
    while per_shard.iter().any(|v| v.len() < WTINYLFU_WAYS_PER_SET) {
        let rk = RowKey { table_id: 0, row_idx: row };
        if let Some((sh, _)) = cache.key_location(rk)
            && per_shard[sh].len() < WTINYLFU_WAYS_PER_SET
        {
            per_shard[sh].push(rk);
        }
        row += 1;
    }
    let narrow_row = RowWords::from_f32_slice(&[1.0_f32; 64], Dtype::F32).unwrap(); // 256 B
    for keys in &per_shard {
        for &rk in keys {
            cache.insert_sorted_misses([(rk, narrow_row.clone())]);
        }
    }
    assert_eq!(cache.len(), WTINYLFU_SHARDS * WTINYLFU_WAYS_PER_SET);
    assert!(cache.total_footprint_bytes() <= min_budget);

    // Invalidate 2 entries per shard: intrusive free list MUST allocate 0 B!
    let (inv_count, inv_alloc) = metal::test_alloc::requested_bytes(|| {
        let mut n = 0usize;
        for keys in &per_shard {
            if cache.invalidate(keys[0]) {
                n += 1;
            }
            if cache.invalidate(keys[1]) {
                n += 1;
            }
        }
        n
    });
    assert_eq!(inv_count, WTINYLFU_SHARDS * 2);
    assert_eq!(inv_alloc, 0, "invalidating narrow entries must allocate 0 B (no dynamic free_narrow growth)");
    assert!(cache.total_footprint_bytes() <= min_budget);

    // Re-insert into the invalidated narrow slots: narrow_slab reuse MUST allocate 0 B (excluding row clone)!
    let fresh_rows: Vec<(RowKey, RowWords)> = per_shard
        .iter()
        .flat_map(|keys| [(keys[0], narrow_row.clone()), (keys[1], narrow_row.clone())])
        .collect();
    let (_, reuse_alloc) = metal::test_alloc::requested_bytes(|| {
        cache.insert_sorted_misses(fresh_rows);
    });
    assert_eq!(reuse_alloc, 0, "reusing invalidated narrow slab cells must allocate 0 B");
    assert_eq!(cache.len(), WTINYLFU_SHARDS * WTINYLFU_WAYS_PER_SET);
    assert!(cache.total_footprint_bytes() <= min_budget);

    // Wide rows (512 B > 256 B) + invalidation (0 B alloc) + mixed-width reuse within budget!
    let wide_row = RowWords::from_f32_slice(&[2.5_f32; 128], Dtype::F32).unwrap(); // 512 B
    let target_keys = &per_shard[0];
    for &rk in target_keys {
        cache.invalidate(rk);
    }
    let w_ins: Vec<(RowKey, RowWords)> = (0..4).map(|i| (target_keys[i], wide_row.clone())).collect();
    cache.insert_sorted_misses(w_ins);
    assert!(cache.total_footprint_bytes() <= min_budget);
    let (_, wide_inv_alloc) = metal::test_alloc::requested_bytes(|| {
        for &rk in &target_keys[..4] {
            assert!(cache.invalidate(rk));
        }
    });
    assert_eq!(wide_inv_alloc, 0, "invalidating wide entries must allocate 0 B");
    // Mixed-width reuse: narrow rows cleanly reclaim empty wide_pool and fit inside min_budget!
    let back_narrow: Vec<(RowKey, RowWords)> =
        target_keys.iter().map(|&rk| (rk, narrow_row.clone())).collect();
    cache.insert_sorted_misses(back_narrow);
    assert_eq!(cache.len(), WTINYLFU_SHARDS * WTINYLFU_WAYS_PER_SET);
    assert!(cache.total_footprint_bytes() <= min_budget);
}

#[test]
fn scatter_wide_rows_cap_physical_fragments_per_call_and_fail_on_late_fragment() {
    struct CappedFragmentBackend {
        shard: Vec<u8>,
        max_reads_seen: Arc<AtomicUsize>,
        total_reads_seen: Arc<AtomicUsize>,
        fail_on_global_read: Option<usize>,
    }
    impl ScatterReadBackend for CappedFragmentBackend {
        fn kind(&self) -> ScatterBackendKind { ScatterBackendKind::DarwinBufferedPool }
        fn shard_count(&self) -> usize { 1 }
        fn shard_len(&self, idx: usize) -> Option<u64> { (idx == 0).then_some(self.shard.len() as u64) }
        fn read_scatter(
            &self,
            reads: &[AlignedDiskRead],
            on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
        ) -> io::Result<()> {
            if reads.len() > 64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("backend rejects > 64 physical reads per call (got {})", reads.len()),
                ));
            }
            self.max_reads_seen.fetch_max(reads.len(), Ordering::Relaxed);
            for (i, r) in reads.iter().enumerate() {
                let global_idx = self.total_reads_seen.fetch_add(1, Ordering::Relaxed);
                if self.fail_on_global_read == Some(global_idx) {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("injected late fragment failure at read #{global_idx}"),
                    ));
                }
                let off = r.aligned_offset as usize;
                let valid = (self.shard.len() - off).min(r.aligned_len as usize);
                on_slot(i, &self.shard[off..off + valid])?;
            }
            Ok(())
        }
    }

    // Part A: 64 Gemma 4 wide BF16 rows (17,920 B = 8,960 cols each -> >= 192 fragments total).
    // Backend strictly rejects any call > 64 reads!
    let cols = 8_960usize;
    let row_bytes = cols * 2; // 17,920 B
    let n_rows = 64usize;
    let mut shard = vec![0_u8; n_rows * row_bytes];
    for r in 0..n_rows {
        for c in 0..cols {
            let bits = reference::dtype::Dtype::BF16.store(((r + (c % 31)) as f32) * 0.25) as u16;
            let off = r * row_bytes + c * 2;
            shard[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let max_reads = Arc::new(AtomicUsize::new(0));
    let total_reads = Arc::new(AtomicUsize::new(0));
    let backend = CappedFragmentBackend {
        shard: shard.clone(),
        max_reads_seen: Arc::clone(&max_reads),
        total_reads_seen: Arc::clone(&total_reads),
        fail_on_global_read: None,
    };
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "gemma4_64wide".into(),
        shard_path: PathBuf::from("g4_64.bin"),
        data_offset: 0,
        rows: n_rows,
        cols,
        row_bytes,
        format: OffloadWeightFormat::Dense(Dtype::BF16),
        scale: None,
        has_scale_tensor: false,
    };
    let mut store = StreamedPleStore::open_with_backend(
        BTreeMap::from([(0u16, desc)]),
        0,
        Dtype::BF16,
        Box::new(backend),
    )
    .unwrap();
    let reqs: Vec<(u16, Option<u64>)> = (0..n_rows as u64).map(|r| (0u16, Some(r))).collect();
    store.submit_step(&reqs, 1, n_rows, cols, Dtype::BF16).unwrap();
    let got_bits = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert!(max_reads.load(Ordering::Relaxed) <= 64, "physical reads per call must stay <= 64");
    assert!(total_reads.load(Ordering::Relaxed) >= 192, "64 wide rows must issue >= 192 fragments");
    assert_eq!(got_bits.len(), n_rows * cols);
    for r in [0usize, 20, 21, 41, 42, 63] {
        let want0 = reference::dtype::Dtype::BF16.store((r as f32) * 0.25);
        let want_last = reference::dtype::Dtype::BF16.store(((r + ((cols - 1) % 31)) as f32) * 0.25);
        assert_eq!(got_bits[r * cols], want0);
        assert_eq!(got_bits[r * cols + cols - 1], want_last);
    }

    // Part B + C: Single super-wide row requiring 66 aligned 8-KiB fragments (540,672 B = 135,168 F32s).
    // First succeeds with chunked <= 64-read submissions and decodes once; then fails cleanly on
    // late fragment #65 (in the 2nd chunk) without caching or leaking ring slots!
    let huge_cols = 66 * 2048; // 66 * 8,192 B
    let huge_row_bytes = huge_cols * 4;
    let mut huge_shard = vec![0_u8; huge_row_bytes];
    for c in 0..huge_cols {
        huge_shard[c * 4..(c + 1) * 4].copy_from_slice(&(((c % 251) as f32) * 0.5).to_le_bytes());
    }
    let mk_huge_desc = || PleTensorDescriptor {
        table_id: 0,
        tensor_name: "super_wide".into(),
        shard_path: PathBuf::from("super_wide.bin"),
        data_offset: 0,
        rows: 1,
        cols: huge_cols,
        row_bytes: huge_row_bytes,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    };
    let max_ok = Arc::new(AtomicUsize::new(0));
    let tot_ok = Arc::new(AtomicUsize::new(0));
    let mut store_ok = StreamedPleStore::open_with_backend(
        BTreeMap::from([(0u16, mk_huge_desc())]),
        0,
        Dtype::F32,
        Box::new(CappedFragmentBackend {
            shard: huge_shard.clone(),
            max_reads_seen: Arc::clone(&max_ok),
            total_reads_seen: Arc::clone(&tot_ok),
            fail_on_global_read: None,
        }),
    )
    .unwrap();
    store_ok.submit_step(&[(0, Some(0))], 1, 1, huge_cols, Dtype::F32).unwrap();
    let huge_vals = store_ok.finish_step(Device::Cpu).unwrap().to_vec().unwrap();
    assert_eq!(max_ok.load(Ordering::Relaxed), 64);
    assert_eq!(tot_ok.load(Ordering::Relaxed), 66);
    assert_eq!(huge_vals[0], 0.0);
    assert_eq!(huge_vals[64 * 2048], ((64 * 2048) % 251) as f32 * 0.5);
    assert_eq!(huge_vals[huge_cols - 1], ((huge_cols - 1) % 251) as f32 * 0.5);

    // Late fragment #65 failure (inside second chunk `64..66`) fails cleanly before publication.
    let mut store_fail = StreamedPleStore::open_with_backend(
        BTreeMap::from([(0u16, mk_huge_desc())]),
        ShardedRowCache::min_active_budget_bytes(),
        Dtype::F32,
        Box::new(CappedFragmentBackend {
            shard: huge_shard,
            max_reads_seen: Arc::new(AtomicUsize::new(0)),
            total_reads_seen: Arc::new(AtomicUsize::new(0)),
            fail_on_global_read: Some(65),
        }),
    )
    .unwrap();
    store_fail.submit_step(&[(0, Some(0))], 1, 1, huge_cols, Dtype::F32).unwrap();
    assert!(store_fail.finish_step(Device::Cpu).is_err());
    assert!(!store_fail.cache_contains(&RowKey { table_id: 0, row_idx: 0 }));
    assert_eq!(store_fail.ring_in_flight_flags(), [false, false]);
}

#[test]
fn scatter_cancel_under_two_slot_backpressure_retries_same_keys_with_new_damp() {
    const ROWS: usize = 193;
    const COLS: usize = SCATTER_FRAGMENT_BYTES / 4;
    let call_sizes = Arc::new(Mutex::new(Vec::new()));
    let mut store = StreamedPleStore::open_with_backend(
        BTreeMap::from([(0, scatter_f32_desc(0, 0, ROWS, COLS))]),
        0,
        Dtype::F32,
        Box::new(ScatterCallLog {
            shard: (1..=ROWS * COLS)
                .flat_map(|word| (word as f32).to_le_bytes())
                .collect(),
            call_sizes: Arc::clone(&call_sizes),
            omit_after_decode: Mutex::new(None),
        }),
    )
    .unwrap();
    let rows: Vec<u64> = (0..ROWS as u64).collect();
    let requests: Vec<_> = rows.iter().map(|&row| (0, Some(row))).collect();
    let undo = store.apply_overlay(0, &rows, 0.5).unwrap();
    let (pause_decode, decode_parked, release_decode) = pause_scatter_hook();
    let (pause_io, io_parked, release_io) = pause_scatter_hook();
    let claimed_waves = Arc::new(AtomicUsize::new(0));
    let hook_waves = Arc::clone(&claimed_waves);
    store.set_schedule_hook(Some(Arc::new(move |point| match point {
        ScatterHookPoint::DecodeBeforeAcquire => {
            hook_waves.fetch_add(1, Ordering::Relaxed);
            pause_decode();
        }
        ScatterHookPoint::IoAfterProbeBusy => pause_io(),
        ScatterHookPoint::DecodeAfterReleaseNotify => {}
    })));

    let (draining, wait_draining) = mpsc::channel();
    let (drained, wait_drained) = mpsc::channel();
    let (finished, wait_finished) = mpsc::channel();
    let owner = std::thread::spawn(move || {
        store
            .submit_step(&requests, 1, ROWS, COLS, Dtype::F32)
            .unwrap();
        // Wave one is claimed by decode, wave two is queued, and I/O is probing
        // for wave three with wave four still pending. The hook precedes the read lease.
        decode_parked
            .recv_timeout(SCATTER_WAIT)
            .expect("decode did not claim its first wave");
        io_parked
            .recv_timeout(SCATTER_WAIT)
            .expect("I/O did not hit both busy slots");
        assert_eq!(store.ring_in_flight_flags(), [true, true]);
        assert_eq!(*call_sizes.lock().unwrap(), [64, 64]);
        draining.send(()).unwrap();
        store.cancel_and_drain();
        drained.send(()).unwrap();

        assert_eq!(store.ring_in_flight_flags(), [false, false]);
        assert_eq!(
            claimed_waves.load(Ordering::Relaxed),
            1,
            "queued decode wave survived cancel"
        );
        assert_eq!(
            *call_sizes.lock().unwrap(),
            [64, 64],
            "pending I/O survived cancel"
        );
        store.set_schedule_hook(None);
        store.restore_overlay(&undo);
        store.apply_overlay(0, &rows, 0.25).unwrap();
        store
            .submit_step(&requests, 1, ROWS, COLS, Dtype::F32)
            .unwrap();
        let words = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(words.len(), ROWS * COLS);
        for (index, word) in words.into_iter().enumerate() {
            assert_eq!(
                word,
                (((index + 1) as f32) * 0.25).to_bits(),
                "retry word {index}"
            );
        }
        assert_eq!(*call_sizes.lock().unwrap(), [64, 64, 64, 64, 64, 1]);
        assert_eq!(store.ring_in_flight_flags(), [false, false]);
        drop(store);
        finished.send(()).unwrap();
    });
    wait_draining
        .recv_timeout(SCATTER_WAIT)
        .expect("cancel schedule was not reached");
    assert_eq!(
        wait_drained.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout),
        "cancel returned with both workers still parked",
    );
    release_io.send(()).unwrap();
    release_decode.send(()).unwrap();
    wait_drained
        .recv_timeout(SCATTER_WAIT)
        .expect("cancel failed to drain the ring");
    wait_finished
        .recv_timeout(SCATTER_WAIT)
        .expect("retry or teardown did not complete");
    owner.join().unwrap();
}

#[test]
fn scatter_reversed_callbacks_missing_in_second_chunk_abort_cache_commit() {
    const SMALL_COLS: usize = 4;
    const WIDE_FRAGMENTS: usize = 66;
    const WIDE_COLS: usize = WIDE_FRAGMENTS * SCATTER_FRAGMENT_BYTES / 4;
    const OUT_COLS: usize = SMALL_COLS * 2 + WIDE_COLS;
    let cold = RowKey {
        table_id: 0,
        row_idx: 0,
    };
    let warm = RowKey {
        table_id: 0,
        row_idx: 1,
    };
    let small_words = [-8.0_f32, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0];
    let mut shard: Vec<u8> = small_words.into_iter().flat_map(f32::to_le_bytes).collect();
    shard.resize(SCATTER_FRAGMENT_BYTES, 0);
    shard.extend((1..=WIDE_COLS).flat_map(|word| (word as f32).to_le_bytes()));
    let call_sizes = Arc::new(Mutex::new(Vec::new()));
    let (decoded, wait_decoded) = mpsc::channel();
    let mut store = StreamedPleStore::open_with_backend(
        BTreeMap::from([
            (0, scatter_f32_desc(0, 0, 2, SMALL_COLS)),
            (
                1,
                scatter_f32_desc(1, SCATTER_FRAGMENT_BYTES as u64, 1, WIDE_COLS),
            ),
        ]),
        ShardedRowCache::min_active_budget_bytes(),
        Dtype::F32,
        Box::new(ScatterCallLog {
            shard,
            call_sizes: Arc::clone(&call_sizes),
            // The wide row begins one fragment into the shard. Omit its final fragment.
            omit_after_decode: Mutex::new(Some((
                (WIDE_FRAGMENTS * SCATTER_FRAGMENT_BYTES) as u64,
                wait_decoded,
            ))),
        }),
    )
    .unwrap();
    store
        .submit_step(&[(0, Some(1))], 1, 1, SMALL_COLS, Dtype::F32)
        .unwrap();
    store.finish_step(Device::Cpu).unwrap();
    assert!(store.cache_contains(&warm));
    assert!(!store.cache_contains(&cold));
    call_sizes.lock().unwrap().clear();

    let decoded = Mutex::new(Some(decoded));
    store.set_schedule_hook(Some(Arc::new(move |point| {
        if point == ScatterHookPoint::DecodeAfterReleaseNotify
            && let Some(decoded) = decoded.lock().unwrap().take()
        {
            decoded.send(()).unwrap();
        }
    })));
    let cache_stats = |store: &StreamedPleStore| {
        (
            store.cache_hits(),
            store.cache_misses(),
            store.cache_bytes_used(),
            store.cache_total_footprint_bytes(),
        )
    };
    let before = cache_stats(&store);
    let requests = [(0, Some(0)), (1, Some(0)), (0, Some(1))];
    store
        .submit_step(&requests, 1, 1, OUT_COLS, Dtype::F32)
        .unwrap();
    let error = store.finish_step(Device::Cpu).unwrap_err().to_string();
    assert!(
        error.contains("missing scatter completion for read_idx 65"),
        "unexpected error: {error}"
    );
    assert_eq!(*call_sizes.lock().unwrap(), [1, 64, 2]);
    assert!(store.cache_contains(&warm));
    assert!(
        !store.cache_contains(&cold),
        "decoded sibling was admitted after the failed step"
    );
    assert_eq!(cache_stats(&store), before);
    assert_eq!(store.ring_in_flight_flags(), [false, false]);

    store
        .submit_step(&requests, 1, 1, OUT_COLS, Dtype::F32)
        .unwrap();
    let words = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(words.len(), OUT_COLS);
    let small_bits = small_words.map(f32::to_bits);
    assert_eq!(words[..SMALL_COLS], small_bits[..SMALL_COLS]);
    for (index, &word) in words[SMALL_COLS..SMALL_COLS + WIDE_COLS].iter().enumerate() {
        assert_eq!(word, ((index + 1) as f32).to_bits(), "wide word {index}");
    }
    assert_eq!(words[SMALL_COLS + WIDE_COLS..], small_bits[SMALL_COLS..]);
    assert_eq!(*call_sizes.lock().unwrap(), [1, 64, 2, 1, 64, 2]);
    assert!(
        store.cache_contains(&cold),
        "successful retry must admit the small row"
    );
    assert_eq!(store.cache_hits(), before.0 + 1);
    assert_eq!(store.cache_misses(), before.1 + 2);
    assert_eq!(store.ring_in_flight_flags(), [false, false]);
}
