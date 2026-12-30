//! Unit tests for [`super::Pool`] and [`super::PrefillScratchPin`]: pool cap/eviction
//! invariants, pin suppression of `clear_prefill_scratch()`, force-clears (`clear_cache()`, zero
//! cap), and unwinding pin drop.

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Tests that reshape the process-wide pool (`clear_cache`, `set_max_cached_bytes`) take this lock.
static SERIAL: Mutex<()> = Mutex::new(());

/// Park a fresh prefill scratch in the resident slot and report its byte size.
fn park_scratch(pages: usize) -> usize {
    clear_prefill_scratch_force();
    let s = Storage::alloc_prefill_scratch(pages * PAGE_SIZE).expect("alloc prefill scratch");
    let len = s.buffer().len();
    drop(s);
    assert!(prefill_scratch_slot().is_some(), "drop must park the scratch");
    len
}

#[test]
fn pinned_scratch_survives_clear_and_releases_after_drop() {
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(default.max(4 * PAGE_SIZE));
    let len = park_scratch(2);
    assert!(cached_bytes() >= len);
    {
        let _pin = pin_prefill_scratch();
        clear_prefill_scratch();
        assert!(prefill_scratch_slot().is_some(), "pinned scratch must survive clear_prefill_scratch");
        assert!(cached_bytes() >= len);
        // A nested pin keeps it pinned until every guard is dropped.
        drop(pin_prefill_scratch());
        clear_prefill_scratch();
        assert!(prefill_scratch_slot().is_some(), "one remaining pin must still suppress clear");
    }
    clear_prefill_scratch();
    assert!(prefill_scratch_slot().is_none(), "unpinned clear_prefill_scratch must release the scratch");
    set_max_cached_bytes(default);
}

#[test]
fn prefill_scratch_stats_tracks_cold_alloc_pinned_reuse_and_unpinned_realloc() {
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(default.max(4 * PAGE_SIZE));
    clear_prefill_scratch_force();

    let (a0, r0) = prefill_scratch_stats();
    assert!(Storage::alloc_prefill_scratch(usize::MAX).is_err());
    assert_eq!(prefill_scratch_stats(), (a0, r0));

    let s = Storage::alloc_prefill_scratch(2 * PAGE_SIZE).expect("cold alloc prefill scratch");
    assert_eq!(prefill_scratch_stats(), (a0 + 1, r0));
    drop(s);

    {
        let _pin = pin_prefill_scratch();
        clear_prefill_scratch();
        let s = Storage::alloc_prefill_scratch(2 * PAGE_SIZE).expect("pinned reuse prefill scratch");
        assert_eq!(prefill_scratch_stats(), (a0 + 1, r0 + 1));
        drop(s);
    }

    clear_prefill_scratch();
    let s = Storage::alloc_prefill_scratch(2 * PAGE_SIZE).expect("realloc prefill scratch");
    assert_eq!(prefill_scratch_stats(), (a0 + 2, r0 + 1));
    drop(s);

    clear_prefill_scratch_force();
    set_max_cached_bytes(default);
}

#[test]
fn clear_cache_and_zero_cap_force_clear_pinned_scratch() {
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(default.max(4 * PAGE_SIZE));
    let _pin = pin_prefill_scratch();
    park_scratch(2);
    clear_cache();
    assert!(prefill_scratch_slot().is_none(), "clear_cache must force-clear a pinned scratch");
    assert_eq!(cached_bytes(), 0, "clear_cache must release all cached bytes");
    park_scratch(2);
    set_max_cached_bytes(0);
    assert!(prefill_scratch_slot().is_none(), "zero cap must force-clear a pinned scratch");
    assert_eq!(cached_bytes(), 0, "zero cap must release all cached bytes");
    let s = Storage::alloc_prefill_scratch(2 * PAGE_SIZE).expect("alloc prefill scratch");
    drop(s);
    assert!(prefill_scratch_slot().is_none(), "zero cap must not park a dropped scratch");
    set_max_cached_bytes(default);
}

#[test]
fn panic_unwind_drops_pin_so_scratch_releases() {
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(default.max(4 * PAGE_SIZE));
    let len = park_scratch(2);
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _pin = pin_prefill_scratch();
        clear_prefill_scratch();
        assert!(prefill_scratch_slot().is_some());
        panic!("unwind through a pinned decode phase");
    }));
    assert!(result.is_err());
    assert!(cached_bytes() >= len);
    clear_prefill_scratch();
    assert!(prefill_scratch_slot().is_none(), "unwind must drop the pin and let clear release the scratch");
    set_max_cached_bytes(default);
}

/// Fixed-chunk GPU attention is bit-identical while a decode keeps the resident prefill scratch
/// alive under a pin, and after the pin drops and a fresh scratch is allocated.
#[test]
fn fixed_chunk_attention_bits_hold_while_decode_keeps_scratch_resident() {
    use crate::{Array, AttnMask, Device};
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(default.max(64 << 20));
    clear_prefill_scratch_force();
    let (h, d, tq, tk) = (2usize, 16usize, 64usize, 128usize);
    let mut r = 0x1234_5678_9abc_def1u64;
    let mut data = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                ((r >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect()
    };
    let q = Array::from_slice(&data(h * tq * d), &[1, h, tq, d], Device::Gpu).unwrap();
    let k = Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap();
    let v = Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap();
    for x in [&q, &k, &v] {
        x.eval().unwrap();
    }
    let scale = 1.0 / (d as f32).sqrt();
    let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
    let want = 64 << 10; // page(tq * h * tk * 4) score scratch
    let run_chunk = || {
        let o = Array::attention(&q, &k, &v, scale, mask);
        o.eval().unwrap();
        let bits = o.to_bits().unwrap();
        assert!(prefill_scratch_slot().as_ref().is_some_and(|b| b.len() >= want), "chunk attention must park a prefill scratch");
        bits
    };
    let reference = run_chunk();
    // A 1-token decode runs the unconditional clear_prefill_scratch(); the pin keeps the scratch.
    let q1 = q.slice(2, tq - 1, tq).contiguous();
    q1.eval().unwrap();
    {
        let _pin = pin_prefill_scratch();
        let dec = Array::attention(&q1, &k, &v, scale, AttnMask::Causal { offset: (tk - 1) as u32, window: 0 });
        dec.eval().unwrap();
        assert!(prefill_scratch_slot().as_ref().is_some_and(|b| b.len() >= want), "decode must not drop a pinned scratch");
        assert_eq!(run_chunk(), reference, "fixed-chunk attention bits must hold under scratch retention");
    }
    clear_prefill_scratch();
    assert!(prefill_scratch_slot().is_none(), "unpinned clear must release the scratch");
    assert_eq!(run_chunk(), reference, "fixed-chunk attention bits must hold on a fresh scratch");
    clear_prefill_scratch_force();
    set_max_cached_bytes(default);
}

/// Review finding: the byte count lived outside the lock, so `clear_cache` racing with
/// drops could wrap it. It must always equal the bytes actually in the free lists.
#[test]
fn pool_accounting_stays_exact_under_concurrency() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    std::thread::scope(|s| {
        for t in 0..8 {
            s.spawn(move || {
                for i in 0..300 {
                    let a = Storage::alloc((1 + (t + i) % 5) * PAGE_SIZE).unwrap();
                    let b = Storage::alloc(PAGE_SIZE).unwrap();
                    drop(a);
                    if i % 37 == t {
                        clear_cache();
                    }
                    drop(b);
                }
            });
        }
    });
    let p = pool();
    let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len()).sum();
    assert_eq!(p.bytes, listed, "accounted bytes must equal pooled bytes");
    assert!(p.bytes <= max_cached_bytes());
}

/// Review fix: every value is a real cap once set, including `usize::MAX` (no limit),
/// which used to mean "not set" and restored the machine default. Restores the default.
#[test]
fn any_set_cap_is_kept() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let default = max_cached_bytes();
    set_max_cached_bytes(usize::MAX);
    assert_eq!(max_cached_bytes(), usize::MAX);
    set_max_cached_bytes(default);
    assert_eq!(max_cached_bytes(), default);
}

#[test]
fn default_cap_scales_with_ram() {
    let gib = 1u64 << 30;
    assert_eq!(default_max_cached_bytes(Some(48 * gib)), 3 << 30);
    assert_eq!(default_max_cached_bytes(Some(64 * gib)), 4 << 30);
    assert_eq!(default_max_cached_bytes(Some(512 * gib)), 4 << 30);
    assert_eq!(default_max_cached_bytes(Some(8 * gib)), 512 << 20);
    assert_eq!(default_max_cached_bytes(None), 1 << 30);
}

/// Lowering the cap (`set_max_cached_bytes`) trims the pool now, least recently
/// requested size classes first, and stops as soon as it fits. Local pool.
#[test]
fn shrink_evicts_least_recently_requested_first() {
    let dev = &crate::context().unwrap().device;
    let big = 64 * PAGE_SIZE;
    let alloc = |p: &mut Pool, pg: usize| p.take(pg * PAGE_SIZE).unwrap_or_else(|| dev.new_buffer(pg * PAGE_SIZE, ResourceOptions::SHARED).unwrap());
    let mut p = Pool::new();
    let (s3, h1, h2) = (alloc(&mut p, 3), alloc(&mut p, 1), alloc(&mut p, 2)); // 3 pages requested first
    for b in [s3, h1, h2] {
        assert!(p.put(b, big).is_empty());
    }
    let released = p.shrink_to(3 * PAGE_SIZE);
    assert_eq!(released.iter().map(|b| b.len() / PAGE_SIZE).collect::<Vec<_>>(), [3], "the least recently requested class goes first");
    assert_eq!(p.bytes, 3 * PAGE_SIZE, "stops once it fits");
    assert!(p.shrink_to(usize::MAX - 1).is_empty());
    assert_eq!(p.shrink_to(0).len(), 2);
    assert_eq!(p.bytes, 0);
}

/// Eviction by request recency (see `Pool`). Measured motivation: at 8k-token decode
/// a pool full of stale large buffers (a KV cache's pre-growth capacities) refused every
/// returning buffer, so each step allocated ~200 fresh Metal buffers; two earlier
/// policies (largest-first, then ">= incoming size") each had a mirror-image failure.
/// Runs on a local pool (the global one is shared with concurrently running tests).
#[test]
fn full_pool_evicts_least_recently_requested_sizes() {
    let dev = &crate::context().unwrap().device;
    let cap = 6 * PAGE_SIZE;
    let pages = |r: &[Buffer]| r.iter().map(|b| b.len() / PAGE_SIZE).collect::<Vec<_>>();
    let held = |p: &Pool| -> Vec<usize> {
        let mut v: Vec<usize> = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len() / PAGE_SIZE).collect();
        v.sort_unstable();
        v
    };
    // alloc = request (take) then a fresh buffer on a miss, as Storage::alloc does
    let alloc = |p: &mut Pool, pg: usize| p.take(pg * PAGE_SIZE).unwrap_or_else(|| dev.new_buffer(pg * PAGE_SIZE, ResourceOptions::SHARED).unwrap());
    // 1. a stale large buffer gives way to hot small ones
    let mut p = Pool::new();
    let stale = alloc(&mut p, 4);
    assert!(p.put(stale, cap).is_empty());
    let (a, b, c) = (alloc(&mut p, 1), alloc(&mut p, 1), alloc(&mut p, 1)); // hot small class
    assert!(p.put(a, cap).is_empty());
    assert!(p.put(b, cap).is_empty()); // full: 6 pages
    assert_eq!(pages(&p.put(c, cap)), [4], "the stale 4-page class is evicted");
    // 2. a pool full of stale small buffers gives way to a hot larger one (review case)
    let mut p = Pool::new();
    let smalls: Vec<Buffer> = (0..6).map(|_| alloc(&mut p, 1)).collect();
    for s in smalls {
        assert!(p.put(s, cap).is_empty());
    }
    let hot = alloc(&mut p, 2); // requested now
    assert_eq!(pages(&p.put(hot, cap)), [1, 1], "stale small ones are evicted, the hot 2-page buffer is kept");
    assert!(held(&p).contains(&2));
    // 3. a returning stale large buffer does not flush out hot small ones: it is dropped
    let mut p = Pool::new();
    let old = alloc(&mut p, 3); // requested long ago
    let small: Vec<Buffer> = (0..5).map(|_| alloc(&mut p, 1)).collect();
    for s in small {
        assert!(p.put(s, cap).is_empty());
    }
    drop(alloc(&mut p, 1)); // the small class stays hot
    assert_eq!(pages(&p.put(old, cap)), [3], "the stale incoming buffer is not kept");
    assert_eq!(held(&p), [1, 1, 1, 1]);
    // 5. eviction never happens unless it makes room (no loss of both)
    let mut p = Pool::new();
    let a = alloc(&mut p, 1); // class A, requested first (oldest)
    let mid = alloc(&mut p, 3); // the incoming class, requested in between
    let c = alloc(&mut p, 4); // class C, requested last
    assert!(p.put(a, cap).is_empty());
    assert!(p.put(c, cap).is_empty()); // 5 pages idle
    assert_eq!(pages(&p.put(mid, cap)), [3], "evicting A alone cannot make room: keep A, drop the incoming");
    assert_eq!(held(&p), [1, 4]);
    // 5b. timestamp ties (e.g. after clear_cache or REQUESTED_KEEP pruning, last_request == 0)
    // never evict a smaller idle buffer only to also drop the incoming one
    let mut p = Pool::new();
    let b1 = dev.new_buffer(PAGE_SIZE, ResourceOptions::SHARED).unwrap();
    let b2a = dev.new_buffer(2 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
    let b2b = dev.new_buffer(2 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
    let b3 = dev.new_buffer(3 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
    assert!(p.put(b1, cap).is_empty());
    assert!(p.put(b2a, cap).is_empty());
    assert!(p.put(b3, cap).is_empty());
    assert_eq!(p.bytes, cap);
    assert_eq!(pages(&p.put(b2b, cap)), [2], "tie at last_request==0 must not evict 1-page buffer and also drop incoming 2-page buffer");
    assert_eq!(held(&p), [1, 2, 3]);
    // 4. a recurring large buffer stays across steps
    let mut p = Pool::new();
    for _ in 0..3 {
        let l = alloc(&mut p, 3);
        let s: Vec<Buffer> = (0..3).map(|_| alloc(&mut p, 1)).collect();
        for x in s {
            drop(p.put(x, cap));
        }
        assert!(p.put(l, cap).is_empty(), "the recurring large buffer is kept");
    }
    let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len()).sum();
    assert_eq!(p.bytes, listed);
    assert!(p.bytes <= cap);
    assert_eq!(pages(&p.put(dev.new_buffer(7 * PAGE_SIZE, ResourceOptions::SHARED).unwrap(), cap)), [7], "larger than the cap");
}

#[test]
fn step_peak_bytes_tracks_high_water_independently_of_run_peak() {
    let _gpu = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_peak();
    let base = u64::try_from(live_bytes()).unwrap_or(0);
    assert_eq!(step_peak_bytes(), base);

    let big = Storage::alloc_unpooled(4 * PAGE_SIZE).expect("alloc 4 pages");
    let big_live = u64::try_from(live_bytes()).unwrap_or(0);
    assert_eq!(big_live, base + (4 * PAGE_SIZE) as u64);
    assert_eq!(step_peak_bytes(), big_live);
    assert_eq!(peak_bytes() as u64, big_live);
    drop(big);
    assert_eq!(step_peak_bytes(), big_live, "step peak must hold high-water mark after drop");

    reset_step_peak();
    assert_eq!(step_peak_bytes(), base, "reset_step_peak must anchor at live_bytes");
    assert_eq!(peak_bytes() as u64, big_live, "reset_step_peak must not alter run peak_bytes");

    let small = Storage::alloc_unpooled(PAGE_SIZE).expect("alloc 1 page");
    let small_live = u64::try_from(live_bytes()).unwrap_or(0);
    assert_eq!(small_live, base + PAGE_SIZE as u64);
    assert_eq!(step_peak_bytes(), small_live);
    assert_eq!(peak_bytes() as u64, big_live);
    drop(small);
    assert_eq!(step_peak_bytes(), small_live);
}
