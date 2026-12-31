//! Exclusive registered-slab lease, process-wide overlap/quarantine registry, page-aligned
//! bounce slab, and fail-safe `drain_or_leak_resources` for host scatter I/O.

use super::DIRECT_ALIGN;
use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
use std::sync::{Mutex, PoisonError};

const STATE_IDLE: u8 = 0;
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
const STATE_DMA_IN_FLIGHT: u8 = 1;
const STATE_CONSUMER_ACTIVE: u8 = 2;
const STATE_QUARANTINED: u8 = 3;

/// Externally owned DMA-capable host slab (for example `cuda-s5b` `PinnedHostBuf` or
/// [`AlignedBounceSlab`]) that can be registered directly with `IORING_REGISTER_BUFFERS`.
///
/// # Safety
/// - `as_mut_ptr()` MUST return the same stable, non-null pointer on every call for the entire
///   lifetime of `self`, aligned to at least [`DIRECT_ALIGN`] (`4096`).
/// - That pointer MUST refer to a single allocated object of `byte_len()` bytes that is valid for
///   both reads and writes and **fully initialized** for the entire lifetime of `self` (including
///   before any scatter read and after any partial fill).
/// - `byte_len()` MUST be non-zero, a multiple of [`DIRECT_ALIGN`], `<= isize::MAX as usize`, and
///   constant over `self`'s lifetime.
/// - Exclusive ownership of the backing allocation is transferred into [`RegisteredSlabHandle::new`]:
///   callers MUST NOT retain side-channel pointers or aliases that read, mutate, or free the
///   backing memory outside [`SlabConsumerLease`] or the attached ring.
pub unsafe trait RegisteredSlab: Send + Sync + 'static {
    fn as_mut_ptr(&self) -> *mut u8;
    fn byte_len(&self) -> usize;
}

/// Owned page-aligned anonymous host memory slab for bounce-buffered scatter waves.
///
/// Allocated directly via `crate::sys::map_anon_aligned` so it never disturbs `HOSTMEM_LIVE`.
pub struct AlignedBounceSlab {
    ptr: *mut u8,
    byte_len: usize,
    map_len: usize,
}

// SAFETY: `AlignedBounceSlab` uniquely owns its anonymous mapping with no interior aliasing;
// moving it across threads transfers exclusive ownership.
unsafe impl Send for AlignedBounceSlab {}
// SAFETY: `&AlignedBounceSlab` only exposes read-only slices/metadata; mutation requires `&mut`
// or external synchronization (e.g. a ring mutex / DMA lease).
unsafe impl Sync for AlignedBounceSlab {}

impl AlignedBounceSlab {
    /// Allocate a zero-initialized page-aligned bounce slab of `byte_len` bytes (`byte_len > 0`,
    /// `<= isize::MAX`, multiple of [`DIRECT_ALIGN`]).
    pub fn new(byte_len: usize) -> io::Result<Self> {
        if byte_len == 0
            || byte_len > isize::MAX as usize
            || !byte_len.is_multiple_of(DIRECT_ALIGN)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "bounce slab byte_len ({byte_len}) must be a non-zero <= isize::MAX multiple of {DIRECT_ALIGN}"
                ),
            ));
        }
        let os_page = crate::sys::vm_page_size().unwrap_or(DIRECT_ALIGN);
        let align = os_page.max(DIRECT_ALIGN);
        let map_len = byte_len
            .checked_next_multiple_of(align)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidInput, "bounce slab size overflow")
            })?;
        // OS anonymous mappings (`mmap(MAP_ANON/MAP_ANONYMOUS)` / `VirtualAlloc`) guarantee
        // zero-initialized pages, satisfying `RegisteredSlab`'s initialized-memory contract.
        let ptr = crate::sys::map_anon_aligned(map_len, align).ok_or_else(|| {
            io::Error::new(ErrorKind::OutOfMemory, "failed to allocate aligned bounce slab")
        })?;
        Ok(Self { ptr, byte_len, map_len })
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub const fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.byte_len <= self.map_len` readable initialized
        // bytes for the lifetime of `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.cast_const(), self.byte_len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned through `&mut self` and valid for `self.byte_len`
        // writable bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }
}

impl Drop for AlignedBounceSlab {
    fn drop(&mut self) {
        crate::sys::unmap_anon(self.ptr, self.map_len);
    }
}

// SAFETY: `AlignedBounceSlab::new` guarantees one stable, non-null, `>= DIRECT_ALIGN`-aligned,
// zero-initialized anonymous mapping with constant non-zero `byte_len <= isize::MAX` and unique
// ownership for the entire lifetime of `self`.
unsafe impl RegisteredSlab for AlignedBounceSlab {
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

struct RegisteredSlabInner {
    _slab: Box<dyn RegisteredSlab>,
    base: *mut u8,
    start: usize,
    end: usize,
    ring_attached: AtomicBool,
    access_state: AtomicU8,
}

// SAFETY: `RegisteredSlabInner` owns `_slab: Box<dyn RegisteredSlab>` (`Send + Sync`) and caches
// its validated stable `base` pointer once; all reads/writes through `base` are serialized by the
// atomic `access_state` machine (`Idle` / `DmaInFlight` / `ConsumerActive` / `Quarantined`).
unsafe impl Send for RegisteredSlabInner {}
// SAFETY: shared references only coordinate through atomic state transitions and expose `&[u8]`
// strictly while `ConsumerActive` excludes concurrent DMA.
unsafe impl Sync for RegisteredSlabInner {}

/// Exclusive lease controller around a [`RegisteredSlab`] enforcing single-ring attachment,
/// mutual exclusion between kernel DMA and CPU/GPU consumers, and permanent quarantine on
/// unconfirmed DMA drain.
#[derive(Clone)]
pub struct RegisteredSlabHandle {
    inner: Arc<RegisteredSlabInner>,
}

impl RegisteredSlabHandle {
    /// Take exclusive ownership of `slab` after validating alignment, non-zero length,
    /// `len <= isize::MAX`, and address bounds.
    pub fn new(slab: Box<dyn RegisteredSlab>) -> io::Result<Self> {
        let ptr = slab.as_mut_ptr();
        let len = slab.byte_len();
        let start = ptr as usize;
        if ptr.is_null()
            || len == 0
            || len > isize::MAX as usize
            || !start.is_multiple_of(DIRECT_ALIGN)
            || !len.is_multiple_of(DIRECT_ALIGN)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "registered slab must be non-null, non-empty, <= isize::MAX, and 4096-byte aligned",
            ));
        }
        let end = start.checked_add(len).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, "registered slab address range overflows usize")
        })?;
        Ok(Self {
            inner: Arc::new(RegisteredSlabInner {
                _slab: slab,
                base: ptr,
                start,
                end,
                ring_attached: AtomicBool::new(false),
                access_state: AtomicU8::new(STATE_IDLE),
            }),
        })
    }

    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.inner.base
    }

    pub fn byte_len(&self) -> usize {
        self.inner.end - self.inner.start
    }

    pub fn is_quarantined(&self) -> bool {
        self.inner.access_state.load(Ordering::Acquire) == STATE_QUARANTINED
    }

    pub fn is_ring_attached(&self) -> bool {
        self.inner.ring_attached.load(Ordering::Acquire)
    }

    /// Acquire exclusive CPU/GPU consumer access (`Idle -> ConsumerActive`).
    ///
    /// Fails with `BrokenPipe` if permanently quarantined, or `ResourceBusy` if DMA or another
    /// consumer currently holds the slab.
    pub fn try_acquire_consumer_lease(&self) -> io::Result<SlabConsumerLease> {
        match self.inner.access_state.compare_exchange(
            STATE_IDLE,
            STATE_CONSUMER_ACTIVE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(SlabConsumerLease { inner: Arc::clone(&self.inner) }),
            Err(STATE_QUARANTINED) => Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "registered slab is permanently quarantined after unconfirmed DMA drain",
            )),
            Err(_) => Err(io::Error::new(
                ErrorKind::ResourceBusy,
                "registered slab is currently in use by DMA or another consumer",
            )),
        }
    }

    /// Transition `Idle -> DmaInFlight` before submitting any kernel DMA targeting this slab.
    #[cfg(any(
        all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
        test
    ))]
    pub(crate) fn try_begin_dma(&self) -> io::Result<SlabDmaGuard> {
        match self.inner.access_state.compare_exchange(
            STATE_IDLE,
            STATE_DMA_IN_FLIGHT,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(SlabDmaGuard { inner: Arc::clone(&self.inner), active: true }),
            Err(STATE_QUARANTINED) => Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "registered slab is permanently quarantined after unconfirmed DMA drain",
            )),
            Err(_) => Err(io::Error::new(
                ErrorKind::ResourceBusy,
                "registered slab is held by an active consumer or DMA wave",
            )),
        }
    }

    /// Permanently transition this handle into the absorbing `Quarantined` state.
    #[cfg(any(
        all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
        test
    ))]
    pub(crate) fn mark_quarantined(&self) {
        self.inner.access_state.store(STATE_QUARANTINED, Ordering::Release);
    }
}

/// Scoped CPU/GPU consumer lease preventing overlapping kernel DMA while held.
pub struct SlabConsumerLease {
    inner: Arc<RegisteredSlabInner>,
}

impl SlabConsumerLease {
    pub fn as_ptr(&self) -> *const u8 {
        self.inner.base.cast_const()
    }

    pub fn byte_len(&self) -> usize {
        self.inner.end - self.inner.start
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `RegisteredSlab` guarantees a single stable, readable, fully initialized
        // allocation of `byte_len <= isize::MAX` bytes for the lifetime of `self.inner`;
        // `SlabConsumerLease` was acquired via `Idle -> ConsumerActive`, excluding concurrent DMA.
        unsafe { core::slice::from_raw_parts(self.as_ptr(), self.byte_len()) }
    }
}

impl Drop for SlabConsumerLease {
    fn drop(&mut self) {
        // Conditional CAS (`ConsumerActive -> Idle`) strictly preserves ring-wide `Quarantined`
        // if another slab in the same ring failed to drain while this lease was active.
        let _ = self.inner.access_state.compare_exchange(
            STATE_CONSUMER_ACTIVE,
            STATE_IDLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// RAII guard for an active `DmaInFlight` transition; releases back to `Idle` ONLY when
/// [`Self::release_clean`] is called after confirmed `inflight == 0`.
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
pub(crate) struct SlabDmaGuard {
    inner: Arc<RegisteredSlabInner>,
    active: bool,
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
impl SlabDmaGuard {
    /// Release `DmaInFlight -> Idle` after confirming zero in-flight kernel operations.
    pub(crate) fn release_clean(mut self) {
        self.active = false;
        let _ = self.inner.access_state.compare_exchange(
            STATE_DMA_IN_FLIGHT,
            STATE_IDLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Leave the handle permanently quarantined (used on unconfirmed drain).
    pub(crate) fn mark_quarantined(mut self) {
        self.active = false;
        self.inner.access_state.store(STATE_QUARANTINED, Ordering::Release);
    }
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
impl Drop for SlabDmaGuard {
    fn drop(&mut self) {
        if self.active {
            // Fail closed on panic unwind while DMA may still be live.
            self.inner.access_state.store(STATE_QUARANTINED, Ordering::Release);
        }
    }
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
#[derive(Copy, Clone, Debug)]
struct SlabRangeRecord {
    start: usize,
    end: usize,
    quarantined: bool,
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
static REGISTERED_SLAB_REGISTRY: Mutex<Vec<SlabRangeRecord>> = Mutex::new(Vec::new());

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < b_end && b_start < a_end
}

/// Ring-owned attachment guard enforcing process-wide non-overlapping `[start, end)` intervals
/// and permanent range retention on quarantine.
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
pub(crate) struct RegisteredSlabSet {
    slabs: Vec<RegisteredSlabHandle>,
    quarantined: bool,
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
impl RegisteredSlabSet {
    pub(crate) fn attach(slabs: Vec<RegisteredSlabHandle>) -> io::Result<Self> {
        if slabs.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "with_registered_slabs requires at least one registered slab",
            ));
        }
        for (i, a) in slabs.iter().enumerate() {
            if a.is_quarantined() {
                return Err(io::Error::new(
                    ErrorKind::BrokenPipe,
                    "cannot attach permanently quarantined registered slab",
                ));
            }
            for b in &slabs[i + 1..] {
                if ranges_overlap(a.inner.start, a.inner.end, b.inner.start, b.inner.end) {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "duplicate or overlapping registered slab backing in batch",
                    ));
                }
            }
        }

        let mut reg = REGISTERED_SLAB_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
        for s in &slabs {
            for rec in reg.iter() {
                if ranges_overlap(s.inner.start, s.inner.end, rec.start, rec.end) {
                    let kind = if rec.quarantined {
                        ErrorKind::BrokenPipe
                    } else {
                        ErrorKind::ResourceBusy
                    };
                    return Err(io::Error::new(
                        kind,
                        "registered slab address range overlaps an active or quarantined ring slab",
                    ));
                }
            }
        }

        for (attached_count, s) in slabs.iter().enumerate() {
            if s.inner
                .ring_attached
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
                || s.is_quarantined()
            {
                for prev in &slabs[..attached_count] {
                    prev.inner.ring_attached.store(false, Ordering::Release);
                }
                return Err(io::Error::new(
                    ErrorKind::ResourceBusy,
                    "registered slab is already attached to another ring or quarantined",
                ));
            }
        }

        for s in &slabs {
            reg.push(SlabRangeRecord {
                start: s.inner.start,
                end: s.inner.end,
                quarantined: false,
            });
        }
        Ok(Self { slabs, quarantined: false })
    }

    #[allow(dead_code)]
    pub(crate) fn slabs(&self) -> &[RegisteredSlabHandle] {
        &self.slabs
    }

    /// Detach all non-quarantined ranges cleanly when `inflight == 0`.
    #[allow(dead_code)]
    pub(crate) fn detach_clean(mut self) {
        if self.quarantined {
            return;
        }
        detach_slab_slice(&self.slabs);
        self.slabs.clear();
    }

    /// Extract the inner handles for `drain_or_leak_resources` after setting quarantine.
    pub(crate) fn into_handles_for_leak(mut self) -> Vec<RegisteredSlabHandle> {
        self.quarantined = true;
        core::mem::take(&mut self.slabs)
    }
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
impl Drop for RegisteredSlabSet {
    fn drop(&mut self) {
        if !self.quarantined && !self.slabs.is_empty() {
            detach_slab_slice(&self.slabs);
        }
    }
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
pub(crate) fn quarantine_slab_slice(slabs: &[RegisteredSlabHandle]) {
    let mut reg = REGISTERED_SLAB_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    for s in slabs {
        s.mark_quarantined();
        for rec in reg.iter_mut() {
            if rec.start == s.inner.start && rec.end == s.inner.end {
                rec.quarantined = true;
            }
        }
    }
}

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
fn detach_slab_slice(slabs: &[RegisteredSlabHandle]) {
    let mut reg = REGISTERED_SLAB_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    for s in slabs {
        reg.retain(|rec| rec.quarantined || rec.start != s.inner.start || rec.end != s.inner.end);
        s.inner.ring_attached.store(false, Ordering::Release);
    }
}

/// Fail-safe DMA/IOCP cleanup helper mirroring `cuda/slot.rs::drain_or_leak`.
///
/// If `*inflight == 0 && !*poisoned`, returns `true` immediately. Otherwise if `!*poisoned`, runs
/// `try_drain(inflight)`; if drain confirms `*inflight == 0`, returns `true`. If already poisoned
/// or drain cannot be confirmed, marks `*poisoned = true`, runs `on_quarantine(slabs)`, and
/// intentionally leaks `slabs`, `ring`, and `handles` via `core::mem::forget` so live kernel
/// DMA/IOCP buffers are never unmapped or double-freed.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn drain_or_leak_resources<S, R, H>(
    inflight: &mut usize,
    poisoned: &mut bool,
    slabs: &mut Vec<S>,
    ring: &mut Option<R>,
    handles: &mut Vec<H>,
    mut on_quarantine: impl FnMut(&[S]),
    mut try_drain: impl FnMut(&mut usize) -> bool,
) -> bool {
    if *inflight == 0 && !*poisoned {
        return true;
    }
    if !*poisoned && try_drain(inflight) && *inflight == 0 {
        return true;
    }
    *poisoned = true;
    on_quarantine(slabs);
    core::mem::forget(core::mem::take(slabs));
    core::mem::forget(ring.take());
    core::mem::forget(core::mem::take(handles));
    false
}
