//! Process-wide preparation budget for HTTP encoded video.

use super::MAX_PREPARATION;
use std::sync::atomic::{AtomicUsize, Ordering};

const POOL_BYTES: usize = 268_435_456;
static RESERVED_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Reserves one clip's worst-case preparation memory until its prepared frames are dropped.
pub(crate) struct VideoPrepLease {
    reserved: &'static AtomicUsize,
}

impl VideoPrepLease {
    pub(crate) fn acquire() -> Option<Self> {
        Self::acquire_from(&RESERVED_BYTES)
    }

    fn acquire_from(reserved: &'static AtomicUsize) -> Option<Self> {
        let mut used = reserved.load(Ordering::Relaxed);
        loop {
            if used > POOL_BYTES - MAX_PREPARATION {
                return None;
            }
            match reserved.compare_exchange_weak(
                used,
                used + MAX_PREPARATION,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self { reserved }),
                Err(current) => used = current,
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn reserved_video_bytes() -> usize {
    RESERVED_BYTES.load(Ordering::Acquire)
}

impl Drop for VideoPrepLease {
    fn drop(&mut self) {
        self.reserved.fetch_sub(MAX_PREPARATION, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn encoded_video_http_four_concurrent_leases_release_on_drop_and_unwind() {
        static RESERVED: AtomicUsize = AtomicUsize::new(0);
        let ready = Barrier::new(5);
        let release = Barrier::new(5);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let lease = VideoPrepLease::acquire_from(&RESERVED);
                    ready.wait();
                    release.wait();
                    assert!(lease.is_some());
                });
            }
            ready.wait();
            let fifth = VideoPrepLease::acquire_from(&RESERVED);
            let peak = RESERVED.load(Ordering::Acquire);
            release.wait();
            assert!(fifth.is_none());
            assert_eq!(peak, POOL_BYTES);
        });
        assert_eq!(RESERVED.load(Ordering::Acquire), 0);
        let unwind = std::panic::catch_unwind(|| {
            let lease = VideoPrepLease::acquire_from(&RESERVED);
            assert!(lease.is_some());
            panic!("unwind with a video lease");
        });
        assert!(unwind.is_err());
        assert_eq!(RESERVED.load(Ordering::Acquire), 0);
    }
}
