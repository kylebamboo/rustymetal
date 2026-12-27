//! Scoped Rust heap accounting for tests in crates that forbid unsafe code.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static REQUESTED_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Install as the global allocator of the test binary only.
pub struct TestAllocator;

// SAFETY: The recorder uses non-allocating thread-local state and never changes the
// pointers or layouts passed through to the system allocator.
unsafe impl GlobalAlloc for TestAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: The caller supplies a layout valid for allocation.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: The caller supplies a layout valid for allocation.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies a live allocation and its original layout, from the allocator above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: The caller supplies a live allocation, its original layout, and a valid new size.
        unsafe { System.realloc(ptr, layout, new_size) }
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
    assert!(REQUESTED_BYTES.get().is_none(), "nested allocation observations");
    REQUESTED_BYTES.set(Some(0));
    let _reset = Reset;
    let result = f();
    (result, REQUESTED_BYTES.get().unwrap_or_default())
}
