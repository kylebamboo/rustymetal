use super::{LazySlot, State, VisionResidencySnapshot};
use crate::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

fn verified<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|error| panic!("projector slot test failed: {error:?}"))
}

#[test]
fn projector_slot_single_flight_across_eight_threads() {
    let loads = Arc::new(AtomicUsize::new(0));
    let loader_count = Arc::clone(&loads);
    let slot = LazySlot::new(64, move || {
        loader_count.fetch_add(1, Ordering::SeqCst);
        Ok((42, 64))
    });
    let start = Barrier::new(8);
    let acquired = Barrier::new(9);
    let release = Barrier::new(9);
    assert!(!slot.is_loaded());
    assert_eq!(slot.resident_bytes(), 0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                let lease = slot.acquire();
                acquired.wait();
                release.wait();
                assert_eq!(*verified(verified(lease).lock()), 42);
            });
        }
        acquired.wait();
        let all_leased = matches!(*slot.state(), State::Loaded { in_flight: 8, .. });
        release.wait();
        assert!(all_leased);
    });
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(matches!(*slot.state(), State::Loaded { in_flight: 0, .. }));
    assert_eq!(slot.resident_bytes(), 64);
}

#[test]
fn projector_slot_load_error_allows_waiters_to_retry() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let loader_attempts = Arc::clone(&attempts);
    let loading = Arc::new(Barrier::new(2));
    let start = Barrier::new(8);
    let fail = Arc::new(Barrier::new(2));
    let (loader_started, loader_fail) = (Arc::clone(&loading), Arc::clone(&fail));
    let slot = LazySlot::new(32, move || {
        if loader_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
            loader_started.wait();
            loader_fail.wait();
            return Err(Error::Io("projector test I/O failure".into()));
        }
        Ok((12, 32))
    });

    std::thread::scope(|scope| {
        let first = scope.spawn(|| slot.acquire().err());
        loading.wait();
        assert!(matches!(*slot.state(), State::Loading));
        assert!(!slot.is_loaded());
        assert_eq!(slot.resident_bytes(), 0);

        let mut waiters = Vec::new();
        for _ in 0..7 {
            waiters.push(scope.spawn(|| {
                start.wait();
                let lease = verified(slot.acquire());
                assert_eq!(*verified(lease.lock()), 12);
            }));
        }
        start.wait();
        fail.wait();
        assert!(
            matches!(verified(first.join()), Some(Error::Io(ref message)) if message == "projector test I/O failure")
        );
        for waiter in waiters {
            verified(waiter.join());
        }
    });
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(slot.resident_bytes(), 32);
}

#[test]
fn projector_slot_idle_eviction_requires_no_in_flight_encode() {
    let slot = LazySlot::new(32, || Ok((12, 32)));
    let ttl = Duration::from_secs(1);
    let lease = verified(slot.acquire());
    assert_eq!(slot.evict_idle(Instant::now() + ttl, ttl), None);
    drop(lease);
    assert_eq!(slot.evict_idle(Instant::now(), ttl), None);
    assert_eq!(slot.evict_idle(Instant::now() + ttl, ttl), Some(32));
    assert_eq!(slot.vision_residency(), VisionResidencySnapshot {
        vision_loads: 1,
        vision_evictions: 1,
        ..Default::default()
    });
    assert_eq!(slot.evict_idle(Instant::now() + ttl, ttl), None);
    assert_eq!(*verified(verified(slot.acquire()).lock()), 12);
    assert_eq!(slot.vision_residency(), VisionResidencySnapshot {
        is_vision_loaded: true,
        vision_resident_bytes: 32,
        vision_loads: 2,
        vision_evictions: 1,
    });
}

#[test]
fn unreserved_projector_headroom_precedes_load_and_can_retry() {
    let attempts = AtomicUsize::new(0);
    let slot = LazySlot::new(32, move || Ok((attempts.fetch_add(1, Ordering::Relaxed), 32)));
    let refuse = || Err(Error::ResourceExhausted("mocked low headroom".into()));
    assert!(matches!(
        slot.acquire_with(refuse),
        Err(Error::ResourceExhausted(message)) if message == "mocked low headroom"
    ));
    assert_eq!(slot.vision_residency(), VisionResidencySnapshot::default());
    let lease = verified(slot.acquire());
    assert_eq!(*verified(lease.lock()), 0);
    let hit = verified(slot.acquire_with(refuse));
    assert_eq!(*verified(hit.lock()), 0);
    assert_eq!(slot.vision_residency().vision_loads, 1);
}
