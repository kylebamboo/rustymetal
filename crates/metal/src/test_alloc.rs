//! Scoped Rust heap accounting for tests in crates that forbid unsafe code.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};

thread_local! {
    static REQUESTED_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
    static LIVE: RefCell<Option<Live>> = const { RefCell::new(None) };
}

/// Install as the global allocator of the test binary only.
pub struct TestAllocator;

// SAFETY: The recorder uses non-allocating thread-local state and never changes the
// pointers or layouts passed through to the system allocator.
unsafe impl GlobalAlloc for TestAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: The caller supplies a layout valid for allocation.
        let ptr = unsafe { System.alloc(layout) };
        record_live(0, ptr.addr(), layout.size());
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: The caller supplies a layout valid for allocation.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        record_live(0, ptr.addr(), layout.size());
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_live(ptr.addr(), 0, 0);
        // SAFETY: The caller supplies a live allocation and its original layout, from the allocator above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: The caller supplies a live allocation, its original layout, and a valid new size.
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            record_live(ptr.addr(), new.addr(), new_size);
        }
        new
    }
}

fn record(size: usize) {
    let _ = REQUESTED_BYTES.try_with(|bytes| {
        if let Some(total) = bytes.get() {
            bytes.set(Some(total.saturating_add(size)));
        }
    });
}

struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        REQUESTED_BYTES.set(None);
    }
}

/// Count allocation and reallocation requests on this thread, including freed temporaries.
/// The active test binary must install `TestAllocator`.
pub fn requested_bytes<T>(f: impl FnOnce() -> T) -> (T, usize) {
    assert!(
        REQUESTED_BYTES.get().is_none(),
        "nested allocation observations"
    );
    REQUESTED_BYTES.set(Some(0));
    let _reset = Reset;
    let result = f();
    (result, REQUESTED_BYTES.get().unwrap_or_default())
}

/// Requested Rust allocation sizes observed on one thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapUsage {
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub largest_allocation: usize,
    pub matching_allocations: usize,
}

struct Live {
    slots: [(usize, usize); 512],
    usage: HeapUsage,
    overflowed: bool,
    allocation_size: Option<usize>,
}

fn record_live(old: usize, new: usize, bytes: usize) {
    let _ = LIVE.try_with(|state| {
        let mut state = state.borrow_mut();
        let Some(live) = &mut *state else { return };
        if old != 0
            && let Some(slot) = live.slots.iter_mut().find(|(addr, _)| *addr == old)
        {
            live.usage.live_bytes -= slot.1;
            *slot = (0, 0);
        }
        if new != 0 {
            if live.allocation_size == Some(bytes) {
                live.usage.matching_allocations += 1;
            }
            if let Some(slot) = live.slots.iter_mut().find(|(addr, _)| *addr == 0) {
                *slot = (new, bytes);
                live.usage.live_bytes += bytes;
                live.usage.peak_bytes = live.usage.peak_bytes.max(live.usage.live_bytes);
                live.usage.largest_allocation = live.usage.largest_allocation.max(bytes);
            } else {
                live.overflowed = true;
            }
        }
    });
}

/// Measure allocations made on this thread while `f` runs. Freeing an allocation made before
/// the measurement does not affect its totals. Use only with the test allocator installed.
pub fn heap_usage<T>(f: impl FnOnce() -> T) -> (T, HeapUsage) {
    observe_heap(None, f)
}

/// Measure heap use and count requests for a particular allocation size.
pub fn heap_usage_with_size<T>(bytes: usize, f: impl FnOnce() -> T) -> (T, HeapUsage) {
    observe_heap(Some(bytes), f)
}

fn observe_heap<T>(allocation_size: Option<usize>, f: impl FnOnce() -> T) -> (T, HeapUsage) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LIVE.with(|state| {
                state.replace(None);
            });
        }
    }
    LIVE.with(|state| {
        let mut state = state.borrow_mut();
        assert!(state.is_none(), "nested heap observations");
        *state = Some(Live {
            slots: [(0, 0); 512],
            usage: HeapUsage::default(),
            overflowed: false,
            allocation_size,
        });
    });
    let _reset = Reset;
    let result = f();
    let (usage, overflowed) = LIVE.with(|state| {
        state
            .borrow()
            .as_ref()
            .map_or((HeapUsage::default(), false), |live| {
                (live.usage, live.overflowed)
            })
    });
    assert!(
        !overflowed,
        "heap observation exceeded 512 live allocations"
    );
    (result, usage)
}
