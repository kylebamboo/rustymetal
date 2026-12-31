//! Unit-test deterministic allocation fault injection and process-wide GPU counter lock.

#[cfg(not(test))]
pub(super) fn check() -> crate::Result<()> {
    Ok(())
}

#[cfg(test)]
mod test_impl {
    use std::cell::Cell;

    /// Unit tests that count process-wide command buffers, dispatches or barriers, or run
    /// many evaluations, take this lock so they never overlap.
    pub(crate) static GPU_COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    thread_local! {
        /// Allocations still allowed before every one fails; `None`: no limit.
        static LEFT: Cell<Option<usize>> = const { Cell::new(None) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    /// Let `n` more allocations on this thread succeed, then fail every one (persistently,
    /// as a real out-of-memory would on a retry) until [`clear`].
    pub(crate) fn fail_after(n: usize) {
        LEFT.set(Some(n));
    }

    pub(crate) fn clear() {
        LEFT.set(None);
    }

    /// Allocations on this thread so far.
    pub(crate) fn count() -> usize {
        COUNT.get()
    }

    pub(in crate::alloc) fn check() -> crate::Result<()> {
        COUNT.set(COUNT.get() + 1);
        match LEFT.get() {
            Some(0) => Err(kernels::metal::Error::Unsupported("injected allocation failure".into())),
            Some(n) => {
                LEFT.set(Some(n - 1));
                Ok(())
            }
            None => Ok(()),
        }
    }
}

#[cfg(test)]
pub(crate) use test_impl::*;
