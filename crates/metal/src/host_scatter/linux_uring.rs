//! Linux `io_uring` scatter backend (Tier 1 `IORING_OP_READ_FIXED` + Tier 2 `IORING_OP_READ`).
//!
//! Zero external crates: uses raw `SYS_io_uring_{setup,enter,register}` syscalls via `linux_abi`,
//! enforces TOCTOU-free `O_NOFOLLOW`/`O_DIRECT` shard opening, tracks partial SQE submissions via
//! `SqSubmitTracker`, and applies `drain_or_leak_resources` + slab quarantine on unconfirmed drain.

use super::linux_abi::{
    IORING_ASYNC_CANCEL_ALL, IORING_ASYNC_CANCEL_ANY, IORING_ENTER_GETEVENTS,
    IORING_FEAT_SINGLE_MMAP, IORING_OFF_CQ_RING, IORING_OFF_SQ_RING, IORING_OFF_SQES,
    IORING_OP_READ, IORING_OP_READ_FIXED, IORING_REGISTER_BUFFERS, IORING_REGISTER_FILES,
    IORING_REGISTER_SYNC_CANCEL, IORING_SETUP_SUBMIT_ALL, IORING_UNREGISTER_BUFFERS,
    IORING_UNREGISTER_FILES, IOSQE_FIXED_FILE, IoUringCqe, IoUringParams, IoUringSqe,
    IoUringSyncCancelReg, IoVec, KernelTimespec, LINUX_EINVAL, LinuxShard, MAP_FAILED,
    MAP_POPULATE, MAP_SHARED, MAX_DRAIN_EINTR, MAX_DRAIN_ZERO_PROGRESS, PROT_READ, PROT_WRITE,
    SqSubmitTracker, close, mmap, munmap, open_linux_shard, should_downgrade_to_read_op,
    sys_io_uring_enter, sys_io_uring_register, sys_io_uring_setup,
};
pub(crate) use super::linux_abi::probe_io_uring_available;
use super::{
    AlignedBounceSlab, AlignedDiskRead, BOUNCE_SLOT_STRIDE, DEFAULT_WAVE_SLOTS, DIRECT_ALIGN,
    RegisteredSlabHandle, RegisteredSlabSet, ScatterBackendKind, ScatterReadBackend, WaveGate,
    drain_or_leak_resources, quarantine_slab_slice, validate_aligned_reads,
};
use crate::posix_consts::ERRNO_EINTR;
use core::ffi::{c_int, c_void};
use core::ptr;
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

struct RingMappings {
    ring_fd: c_int,
    sq_ring: *mut u8,
    sq_ring_len: usize,
    cq_ring: *mut u8,
    cq_ring_map_len: usize, // 0 sentinel when IORING_FEAT_SINGLE_MMAP shares sq_ring
    sqes: *mut IoUringSqe,
    sqes_len: usize,
    params: IoUringParams,
    files_registered: bool,
    buffers_registered: bool,
}

// SAFETY: `RingMappings` uniquely owns its `ring_fd` and kernel `mmap` regions and is accessed
// exclusively behind `IoUringScatter`'s `Mutex`.
unsafe impl Send for RingMappings {}

fn mmap_ring_region(ring_fd: c_int, len: usize, offset: i64) -> io::Result<*mut c_void> {
    // SAFETY: `ring_fd` is a valid `io_uring` fd and `offset` is one of `IORING_OFF_{SQ_RING,CQ_RING,SQES}`.
    let ptr = unsafe {
        mmap(ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, offset)
    };
    if ptr == MAP_FAILED || ptr.is_null() { Err(io::Error::last_os_error()) } else { Ok(ptr) }
}

impl RingMappings {
    fn setup(queue_depth: u32) -> io::Result<Self> {
        let mut params = IoUringParams { flags: IORING_SETUP_SUBMIT_ALL, ..IoUringParams::default() };
        let ring_fd = match sys_io_uring_setup(queue_depth, &mut params) {
            Ok(fd) => fd,
            Err(e) if e.raw_os_error() == Some(LINUX_EINVAL) => {
                params = IoUringParams::default();
                sys_io_uring_setup(queue_depth, &mut params)?
            }
            Err(e) => return Err(e),
        };
        let sq_ring_sz = params.sq_off.array as usize + (params.sq_entries as usize) * size_of::<u32>();
        let cq_ring_sz = params.cq_off.cqes as usize + (params.cq_entries as usize) * size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        let sq_map_len = if single_mmap { sq_ring_sz.max(cq_ring_sz) } else { sq_ring_sz };
        let sqes_len = (params.sq_entries as usize) * size_of::<IoUringSqe>();

        let mut mappings = Self {
            ring_fd,
            sq_ring: ptr::null_mut(),
            sq_ring_len: 0,
            cq_ring: ptr::null_mut(),
            cq_ring_map_len: 0,
            sqes: ptr::null_mut(),
            sqes_len: 0,
            params,
            files_registered: false,
            buffers_registered: false,
        };
        mappings.sq_ring = mmap_ring_region(ring_fd, sq_map_len, IORING_OFF_SQ_RING)?.cast();
        mappings.sq_ring_len = sq_map_len;
        if single_mmap {
            mappings.cq_ring = mappings.sq_ring;
        } else {
            mappings.cq_ring = mmap_ring_region(ring_fd, cq_ring_sz, IORING_OFF_CQ_RING)?.cast();
            mappings.cq_ring_map_len = cq_ring_sz;
        }
        mappings.sqes = mmap_ring_region(ring_fd, sqes_len, IORING_OFF_SQES)?.cast();
        mappings.sqes_len = sqes_len;

        // Populate identity `sq_array[i] = i` for full compatibility with Linux >= 5.1.
        for i in 0..params.sq_entries {
            // SAFETY: `params.sq_off.array + i * 4` is within the mapped `sq_ring`.
            unsafe {
                mappings.sq_ring.add(params.sq_off.array as usize).cast::<u32>().add(i as usize).write(i);
            }
        }
        Ok(mappings)
    }

    fn sq_tail(&self) -> &AtomicU32 {
        // SAFETY: `sq_off.tail` is a 4-byte aligned `u32` inside `sq_ring`.
        unsafe { &*self.sq_ring.add(self.params.sq_off.tail as usize).cast::<AtomicU32>() }
    }

    fn sq_mask(&self) -> u32 {
        // SAFETY: `sq_off.ring_mask` is a valid `u32` inside `sq_ring`.
        unsafe { *self.sq_ring.add(self.params.sq_off.ring_mask as usize).cast::<u32>() }
    }

    fn cq_head(&self) -> &AtomicU32 {
        // SAFETY: `cq_off.head` is a 4-byte aligned `u32` inside `cq_ring`.
        unsafe { &*self.cq_ring.add(self.params.cq_off.head as usize).cast::<AtomicU32>() }
    }

    fn cq_tail(&self) -> &AtomicU32 {
        // SAFETY: `cq_off.tail` is a 4-byte aligned `u32` inside `cq_ring`.
        unsafe { &*self.cq_ring.add(self.params.cq_off.tail as usize).cast::<AtomicU32>() }
    }

    fn cq_mask(&self) -> u32 {
        // SAFETY: `cq_off.ring_mask` is a valid `u32` inside `cq_ring`.
        unsafe { *self.cq_ring.add(self.params.cq_off.ring_mask as usize).cast::<u32>() }
    }

    fn cqes_ptr(&self) -> *const IoUringCqe {
        // SAFETY: `cq_off.cqes` points to `cq_entries` `IoUringCqe` records inside `cq_ring`.
        unsafe { self.cq_ring.add(self.params.cq_off.cqes as usize).cast::<IoUringCqe>() }
    }

    fn write_sqe(&self, slot: u32, sqe: IoUringSqe) {
        // SAFETY: `slot < sq_entries` because callers mask with `sq_mask()`.
        unsafe { self.sqes.add(slot as usize).write(sqe) };
    }

    fn register_files(&mut self, fds: &[c_int]) -> io::Result<()> {
        // SAFETY: `fds` is a valid slice of open file descriptors for `IORING_REGISTER_FILES`.
        unsafe { sys_io_uring_register(self.ring_fd, IORING_REGISTER_FILES, fds.as_ptr().cast(), fds.len() as u32)? };
        self.files_registered = true;
        Ok(())
    }

    fn register_buffers(&mut self, iovecs: &[IoVec]) -> io::Result<()> {
        // SAFETY: `iovecs` describes live pinned/anonymous buffers for `IORING_REGISTER_BUFFERS`.
        unsafe { sys_io_uring_register(self.ring_fd, IORING_REGISTER_BUFFERS, iovecs.as_ptr().cast(), iovecs.len() as u32)? };
        self.buffers_registered = true;
        Ok(())
    }

    fn unregister_all(&mut self) {
        if self.buffers_registered {
            // SAFETY: unregisters buffers previously registered on `self.ring_fd`.
            let _ = unsafe { sys_io_uring_register(self.ring_fd, IORING_UNREGISTER_BUFFERS, ptr::null(), 0) };
            self.buffers_registered = false;
        }
        if self.files_registered {
            // SAFETY: unregisters files previously registered on `self.ring_fd`.
            let _ = unsafe { sys_io_uring_register(self.ring_fd, IORING_UNREGISTER_FILES, ptr::null(), 0) };
            self.files_registered = false;
        }
    }

    fn try_sync_cancel(&self) {
        let cancel = IoUringSyncCancelReg {
            fd: -1,
            flags: IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL,
            timeout: KernelTimespec { tv_sec: 1, tv_nsec: 0 },
            ..IoUringSyncCancelReg::default()
        };
        // SAFETY: `cancel` is a valid 64-byte `io_uring_sync_cancel_reg` for `ring_fd`.
        let _ = unsafe { sys_io_uring_register(self.ring_fd, IORING_REGISTER_SYNC_CANCEL, (&raw const cancel).cast(), 1) };
    }
}

impl Drop for RingMappings {
    fn drop(&mut self) {
        self.unregister_all();
        if !self.sqes.is_null() && self.sqes_len > 0 {
            // SAFETY: `sqes` was mapped with `sqes_len` in `setup`.
            let _ = unsafe { munmap(self.sqes.cast(), self.sqes_len) };
        }
        if !self.cq_ring.is_null() && self.cq_ring_map_len > 0 {
            // SAFETY: `cq_ring` was separately mapped with `cq_ring_map_len` in `setup`.
            let _ = unsafe { munmap(self.cq_ring.cast(), self.cq_ring_map_len) };
        }
        if !self.sq_ring.is_null() && self.sq_ring_len > 0 {
            // SAFETY: `sq_ring` was mapped with `sq_ring_len` in `setup`.
            let _ = unsafe { munmap(self.sq_ring.cast(), self.sq_ring_len) };
        }
        // SAFETY: `ring_fd` is uniquely owned by `self` and closed once.
        let _ = unsafe { close(self.ring_fd) };
    }
}

struct IoUringState {
    ring: Option<RingMappings>,
    shards: Vec<LinuxShard>,
    bounce_slabs: Vec<AlignedBounceSlab>,
    registered_slabs: Option<RegisteredSlabSet>,
    tracker: SqSubmitTracker,
    wave_slots: usize,
}

impl IoUringState {
    fn drain_inflight_cqes(&mut self) -> bool {
        let Some(ring) = self.ring.as_ref() else {
            return self.tracker.inflight == 0;
        };
        if self.tracker.inflight == 0 {
            return true;
        }
        ring.try_sync_cancel();
        let mut eintr_retries = 0usize;
        let mut zero_progress = 0usize;
        while self.tracker.inflight > 0 {
            let reaped = match drain_ready_cqes(ring, &mut self.tracker, |_, _| {}) {
                Ok(n) => n,
                Err(_) => return false,
            };
            if self.tracker.inflight == 0 {
                return true;
            }
            if reaped > 0 {
                eintr_retries = 0;
                zero_progress = 0;
                continue;
            }
            match sys_io_uring_enter(ring.ring_fd, 0, 1, IORING_ENTER_GETEVENTS) {
                Ok(_) => {
                    eintr_retries = 0;
                    zero_progress += 1;
                    if zero_progress >= MAX_DRAIN_ZERO_PROGRESS {
                        return false;
                    }
                }
                Err(e) if e.raw_os_error() == Some(ERRNO_EINTR) => {
                    eintr_retries += 1;
                    if eintr_retries >= MAX_DRAIN_EINTR {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
        true
    }

    fn drain_or_leak(&mut self) -> bool {
        if self.tracker.inflight == 0 && !self.tracker.poisoned {
            return true;
        }
        if !self.tracker.poisoned {
            let drained = self.drain_inflight_cqes();
            if drained && self.tracker.inflight == 0 && !self.tracker.poisoned {
                return true;
            }
        }
        let mut inflight = self.tracker.inflight;
        let mut poisoned = true;
        if let Some(set) = self.registered_slabs.take() {
            let mut handles = set.into_handles_for_leak();
            let _ = drain_or_leak_resources(
                &mut inflight,
                &mut poisoned,
                &mut handles,
                &mut self.ring,
                &mut self.shards,
                quarantine_slab_slice,
                |_| false,
            );
        } else {
            let _ = drain_or_leak_resources(
                &mut inflight,
                &mut poisoned,
                &mut self.bounce_slabs,
                &mut self.ring,
                &mut self.shards,
                |_| {},
                |_| false,
            );
        }
        self.tracker.inflight = inflight;
        self.tracker.poisoned = poisoned;
        self.tracker.retired = true;
        false
    }
}

impl Drop for IoUringState {
    fn drop(&mut self) {
        if self.tracker.inflight > 0 || self.tracker.poisoned {
            let _ = self.drain_or_leak();
        }
        if !self.tracker.poisoned {
            if let Some(ring) = self.ring.as_mut() {
                ring.unregister_all();
            }
            if let Some(set) = self.registered_slabs.take() {
                set.detach_clean();
            }
        }
    }
}

fn drain_ready_cqes(
    ring: &RingMappings,
    tracker: &mut SqSubmitTracker,
    mut on_cqe: impl FnMut(u64, i32),
) -> io::Result<usize> {
    let mask = ring.cq_mask();
    let mut head = ring.cq_head().load(Ordering::Relaxed);
    let tail = ring.cq_tail().load(Ordering::Acquire);
    let cqes = ring.cqes_ptr();
    let mut count = 0usize;
    while head != tail {
        // SAFETY: `(head & mask) < cq_entries` within mapped CQ ring.
        let cqe = unsafe { *cqes.add((head & mask) as usize) };
        head = head.wrapping_add(1);
        count += 1;
        on_cqe(cqe.user_data, cqe.res);
    }
    if count > 0 {
        ring.cq_head().store(head, Ordering::Release);
        tracker.record_reaped(count)?;
    }
    Ok(count)
}

/// Linux `io_uring` scatter backend supporting both owned bounce waves and external registered
/// slabs (`cuda-s5b`).
pub struct IoUringScatter {
    kind: ScatterBackendKind,
    shard_lens: Vec<u64>,
    wave_gate: WaveGate,
    state: Mutex<IoUringState>,
}

impl IoUringScatter {
    /// Open `shard_paths` using Tier 1 `IoUringFixed` (or Tier 2 `IoUringRead` when `RLIMIT_MEMLOCK`
    /// blocks registration).
    pub fn open(shard_paths: &[PathBuf]) -> io::Result<Self> {
        let shards: Vec<LinuxShard> =
            shard_paths.iter().map(|p| open_linux_shard(p)).collect::<io::Result<_>>()?;
        let shard_lens: Vec<u64> = shards.iter().map(|s| s.len).collect();
        let wave_slots = DEFAULT_WAVE_SLOTS;
        let slab = AlignedBounceSlab::new(wave_slots * BOUNCE_SLOT_STRIDE)?;
        let mut ring = RingMappings::setup(wave_slots as u32)?;

        let fds: Vec<c_int> = shards.iter().map(|s| s.file.as_raw_fd()).collect();
        let iov = [IoVec { iov_base: slab.as_mut_ptr().cast(), iov_len: slab.byte_len() }];
        let kind = if !fds.is_empty() {
            match ring.register_files(&fds).and_then(|()| ring.register_buffers(&iov)) {
                Ok(()) => ScatterBackendKind::IoUringFixed,
                Err(e) if e.raw_os_error().is_some_and(should_downgrade_to_read_op) => {
                    ring.unregister_all();
                    ScatterBackendKind::IoUringRead
                }
                Err(e) => return Err(e),
            }
        } else {
            ScatterBackendKind::IoUringFixed
        };

        Ok(Self {
            kind,
            shard_lens,
            wave_gate: WaveGate::new(),
            state: Mutex::new(IoUringState {
                ring: Some(ring),
                shards,
                bounce_slabs: vec![slab],
                registered_slabs: None,
                tracker: SqSubmitTracker::default(),
                wave_slots,
            }),
        })
    }

    /// Open `shard_paths` with caller-supplied exclusive [`RegisteredSlabHandle`]s registered via
    /// `IORING_REGISTER_BUFFERS` (for `cuda-s5b` pinned host rings).
    pub fn with_registered_slabs(
        shard_paths: &[PathBuf],
        slabs: Vec<RegisteredSlabHandle>,
        queue_depth: Option<usize>,
    ) -> io::Result<Self> {
        if slabs.len() > usize::from(u16::MAX) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("registered slab count {} exceeds u16::MAX ({})", slabs.len(), u16::MAX),
            ));
        }
        let slab_set = RegisteredSlabSet::attach(slabs)?;
        let shards: Vec<LinuxShard> =
            shard_paths.iter().map(|p| open_linux_shard(p)).collect::<io::Result<_>>()?;
        let shard_lens: Vec<u64> = shards.iter().map(|s| s.len).collect();
        let qd = queue_depth.unwrap_or(DEFAULT_WAVE_SLOTS).clamp(1, 4096);
        let mut ring = RingMappings::setup(qd as u32)?;

        let iovecs: Vec<IoVec> = slab_set
            .slabs()
            .iter()
            .map(|h| IoVec { iov_base: h.as_mut_ptr().cast(), iov_len: h.byte_len() })
            .collect();
        ring.register_buffers(&iovecs)?;
        let fds: Vec<c_int> = shards.iter().map(|s| s.file.as_raw_fd()).collect();
        if !fds.is_empty() {
            let _ = ring.register_files(&fds);
        }

        Ok(Self {
            kind: ScatterBackendKind::IoUringFixed,
            shard_lens,
            wave_gate: WaveGate::new(),
            state: Mutex::new(IoUringState {
                ring: Some(ring),
                shards,
                bounce_slabs: Vec::new(),
                registered_slabs: Some(slab_set),
                tracker: SqSubmitTracker::default(),
                wave_slots: qd,
            }),
        })
    }

    /// Scatter-read directly into registered slab `slab_idx` at `dst_offsets` using
    /// `IORING_OP_READ_FIXED`, returning `valid_bytes` per read.
    pub fn read_scatter_into_registered_slab(
        &self,
        slab_idx: usize,
        dst_offsets: &[usize],
        reads: &[AlignedDiskRead],
    ) -> io::Result<Vec<usize>> {
        if reads.len() != dst_offsets.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "dst_offsets length must match reads length",
            ));
        }
        let buf_idx = u16::try_from(slab_idx).map_err(|_| {
            io::Error::new(ErrorKind::InvalidInput, "registered slab_idx exceeds u16::MAX")
        })?;
        let _gate = self.wave_gate.acquire()?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.tracker.ensure_usable()?;
        let slab = st
            .registered_slabs
            .as_ref()
            .and_then(|s| s.slabs().get(slab_idx))
            .cloned()
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid registered slab_idx"))?;
        let slab_len = slab.byte_len();
        let expected = validate_aligned_reads(reads, &self.shard_lens, slab_len)?;
        if reads.is_empty() {
            return Ok(Vec::new());
        }
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(reads.len());
        for (i, (&off, r)) in dst_offsets.iter().zip(reads.iter()).enumerate() {
            let len = r.aligned_len as usize;
            let end = off.checked_add(len).ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidInput, format!("read[{i}]: dst_offset overflow"))
            })?;
            if !off.is_multiple_of(DIRECT_ALIGN) || end > slab_len {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("read[{i}]: dst range [{off}, {end}) invalid for slab len {slab_len}"),
                ));
            }
            ranges.push((off, end));
        }
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "overlapping dst_offsets in registered slab scatter wave",
                ));
            }
        }

        let dma_guard = slab.try_begin_dma()?;
        let base_ptr = slab.as_mut_ptr();
        let res = execute_uring_waves(&mut st, reads, &expected, base_ptr, Some(buf_idx), |i| {
            dst_offsets[i]
        });
        if st.tracker.poisoned {
            dma_guard.mark_quarantined();
        } else {
            dma_guard.release_clean();
        }
        res.map(|()| expected)
    }
}

impl ScatterReadBackend for IoUringScatter {
    fn kind(&self) -> ScatterBackendKind {
        self.kind
    }

    fn shard_count(&self) -> usize {
        self.shard_lens.len()
    }

    fn shard_len(&self, file_idx: usize) -> Option<u64> {
        self.shard_lens.get(file_idx).copied()
    }

    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let expected = validate_aligned_reads(reads, &self.shard_lens, BOUNCE_SLOT_STRIDE)?;
        let _gate = self.wave_gate.acquire()?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.tracker.ensure_usable()?;
        if reads.is_empty() {
            return Ok(());
        }
        let wave_slots = st.wave_slots;
        let base_ptr = st
            .bounce_slabs
            .first()
            .ok_or_else(|| io::Error::new(ErrorKind::BrokenPipe, "missing bounce slab"))?
            .as_mut_ptr();
        let buf_index = if self.kind == ScatterBackendKind::IoUringFixed { Some(0u16) } else { None };

        for wave_start in (0..reads.len()).step_by(wave_slots) {
            let wave_end = (wave_start + wave_slots).min(reads.len());
            let wave_reads = &reads[wave_start..wave_end];
            let wave_expected = &expected[wave_start..wave_end];
            execute_uring_waves(&mut st, wave_reads, wave_expected, base_ptr, buf_index, |slot| {
                slot * BOUNCE_SLOT_STRIDE
            })?;
            // Wave is completely reaped (`inflight == 0`), so immutable borrows are DMA-safe.
            for (slot, &valid) in wave_expected.iter().enumerate() {
                // SAFETY: `slot * BOUNCE_SLOT_STRIDE + valid <= wave_slots * BOUNCE_SLOT_STRIDE`
                // and kernel DMA for this wave has completely finished.
                let slice = unsafe {
                    core::slice::from_raw_parts(
                        base_ptr.add(slot * BOUNCE_SLOT_STRIDE).cast_const(),
                        valid,
                    )
                };
                on_slot(wave_start + slot, slice)?;
            }
        }
        Ok(())
    }
}

struct UringWaveGuard<'a> {
    st: &'a mut IoUringState,
    active: bool,
}

impl Drop for UringWaveGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && (self.st.tracker.inflight > 0
                || self.st.tracker.published_unsubmitted > 0
                || self.st.tracker.poisoned)
        {
            let drained = self.st.drain_or_leak();
            self.st.tracker.finish_submit_failure(drained);
        }
    }
}

fn execute_uring_waves(
    st: &mut IoUringState,
    reads: &[AlignedDiskRead],
    expected: &[usize],
    base_ptr: *mut u8,
    buf_index: Option<u16>,
    dst_off_for: impl Fn(usize) -> usize,
) -> io::Result<()> {
    let mut guard = UringWaveGuard { st, active: true };
    let mut progress = vec![0usize; reads.len()];
    let mut pending: Vec<usize> = (0..reads.len()).collect();
    let mut pending_head = 0usize;

    while pending_head < pending.len() {
        let wave_cap = guard.st.wave_slots;
        let batch_end = (pending_head + wave_cap).min(pending.len());
        let batch_start = pending_head;
        pending_head = batch_end;
        let batch_len = batch_end - batch_start;

        // Publish SQEs for this batch.
        {
            let st = &mut *guard.st;
            let Some(ring) = st.ring.as_ref() else {
                return Err(io::Error::new(ErrorKind::BrokenPipe, "io_uring ring unavailable"));
            };
            let mask = ring.sq_mask();
            let mut tail = ring.sq_tail().load(Ordering::Relaxed);
            for &idx in &pending[batch_start..batch_end] {
                let r = reads[idx];
                let done = progress[idx];
                let rem_valid = expected[idx] - done;
                let direct = st.shards[r.file_idx as usize].direct_io;
                let req_len = if direct {
                    if !done.is_multiple_of(DIRECT_ALIGN) {
                        return Err(io::Error::other("unaligned O_DIRECT short read offset"));
                    }
                    rem_valid.next_multiple_of(DIRECT_ALIGN)
                } else {
                    rem_valid
                };
                let (fd, sqe_flags) = if ring.files_registered {
                    (i32::from(r.file_idx), IOSQE_FIXED_FILE)
                } else {
                    (st.shards[r.file_idx as usize].file.as_raw_fd(), 0u8)
                };
                let addr = (base_ptr as usize + dst_off_for(idx) + done) as u64;
                let sqe = IoUringSqe {
                    opcode: if buf_index.is_some() { IORING_OP_READ_FIXED } else { IORING_OP_READ },
                    flags: sqe_flags,
                    fd,
                    off: r.aligned_offset + done as u64,
                    addr,
                    len: req_len as u32,
                    user_data: idx as u64,
                    buf_index: buf_index.unwrap_or(0),
                    ..IoUringSqe::default()
                };
                ring.write_sqe(tail & mask, sqe);
                tail = tail.wrapping_add(1);
            }
            ring.sq_tail().store(tail, Ordering::Release);
            st.tracker.record_published(batch_len)?;
        }

        // Submit all published SQEs, handling partial accepts and EINTR.
        while guard.st.tracker.published_unsubmitted > 0 {
            let ring_fd = guard.st.ring.as_ref().map_or(-1, |r| r.ring_fd);
            let to_submit = guard.st.tracker.published_unsubmitted as u32;
            match sys_io_uring_enter(ring_fd, to_submit, 0, 0) {
                Ok(n) if n > 0 => {
                    if let Err(e) = guard.st.tracker.record_submitted(n) {
                        let _ = guard.st.drain_or_leak();
                        return Err(e);
                    }
                }
                Ok(_) => {
                    let drained = guard.st.drain_or_leak();
                    guard.st.tracker.finish_submit_failure(drained);
                    return Err(io::Error::other("io_uring_enter returned 0 progress"));
                }
                Err(e) if e.raw_os_error() == Some(ERRNO_EINTR) => continue,
                Err(e) => {
                    let drained = guard.st.drain_or_leak();
                    guard.st.tracker.finish_submit_failure(drained);
                    return Err(e);
                }
            }
        }

        // Reap all inflight CQEs before inspecting errors or retrying short reads.
        let mut first_err: Option<io::Error> = None;
        let mut retry_indices: Vec<usize> = Vec::new();
        while guard.st.tracker.inflight > 0 {
            let reap_res = {
                let st = &mut *guard.st;
                match st.ring.as_ref() {
                    Some(ring) => drain_ready_cqes(ring, &mut st.tracker, |ud, res| {
                        let idx = ud as usize;
                        if idx >= reads.len() {
                            first_err.get_or_insert_with(|| {
                                io::Error::other("invalid io_uring user_data")
                            });
                            return;
                        }
                        if res < 0 {
                            first_err.get_or_insert_with(|| io::Error::from_raw_os_error(-res));
                        } else if res == 0 {
                            first_err.get_or_insert_with(|| {
                                io::Error::new(
                                    ErrorKind::UnexpectedEof,
                                    "premature EOF in io_uring read",
                                )
                            });
                        } else {
                            let got = (res as usize).min(expected[idx] - progress[idx]);
                            progress[idx] += got;
                            if progress[idx] < expected[idx] {
                                retry_indices.push(idx);
                            }
                        }
                    }),
                    None => Ok(0),
                }
            };
            let reaped_now = match reap_res {
                Ok(n) => n,
                Err(e) => {
                    let _ = guard.st.drain_or_leak();
                    return Err(e);
                }
            };
            if guard.st.tracker.inflight == 0 {
                break;
            }
            if reaped_now > 0 {
                continue;
            }
            let ring_fd = guard.st.ring.as_ref().map_or(-1, |r| r.ring_fd);
            match sys_io_uring_enter(ring_fd, 0, 1, IORING_ENTER_GETEVENTS) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(ERRNO_EINTR) => continue,
                Err(e) => {
                    let _ = guard.st.drain_or_leak();
                    return Err(e);
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        pending.extend(retry_indices);
    }
    guard.active = false;
    Ok(())
}
