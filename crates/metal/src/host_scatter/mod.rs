//! Cross-OS zero-dependency host scatter I/O substrate (`metal::sys::scatter`).
//!
//! Provides unified random-access scatter reads across:
//! - Linux (`io_uring` Tier 1 `IORING_OP_READ_FIXED`, Tier 2 `IORING_OP_READ`, Tier 3 `pread` pool),
//! - Windows (IOCP `FILE_FLAG_OVERLAPPED` unbuffered/buffered),
//! - macOS (`DarwinNocachePool` / `DarwinBufferedPool` with policy-aware opener and `preadv` span
//!   coalescing).

use crate::{Error, Result};
use std::io::{self, ErrorKind};
use std::path::PathBuf;
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread::ThreadId;

#[cfg(target_os = "macos")]
mod darwin_nocache;
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
pub(crate) mod linux_abi;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod linux_uring;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod linux_uring_wave;
mod pread_pool;
mod slab_lease;
#[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
mod windows_iocp;

#[cfg(test)]
mod tests;

#[cfg(target_os = "macos")]
pub use darwin_nocache::{
    DarwinCacheCause, DarwinCacheOp, DarwinCachePolicy, DarwinScatterOpenError,
    QOS_CLASS_USER_INITIATED, open_darwin_scatter_backend,
};
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use linux_uring::IoUringScatter;
pub use slab_lease::{
    AlignedBounceSlab, RegisteredSlab, RegisteredSlabHandle, RegisteredSlabSet, SlabConsumerLease,
    SlabDmaLease,
};
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) use slab_lease::drain_or_leak_resources;
#[allow(unused_imports)]
pub(crate) use slab_lease::quarantine_slab_slice;

/// Maximum per-SQE length (`4 MiB`) for registered-slab `io_uring` transfers.
pub const MAX_REGISTERED_SQE_BYTES: usize = 4 << 20;
/// Maximum queue depth (`32`) for registered-slab `io_uring` transfers.
pub const MAX_REGISTERED_QD: usize = 32;

/// Logical block alignment required for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` scatter I/O (`4 KiB`).
pub const DIRECT_ALIGN: usize = 4096;
/// Bounce slot stride in bytes (`8 KiB`), covering `256 B` rows straddling a `4 KiB` sector boundary.
pub const BOUNCE_SLOT_STRIDE: usize = 8192;
/// Default scatter wave depth (`256` slots -> `2 MiB` owned page-aligned bounce slab).
pub const DEFAULT_WAVE_SLOTS: usize = 256;
/// Maximum vectors per Darwin `preadv` coalesced span (`<= Darwin IOV_MAX = 1024`).
pub const MAX_SPAN_IOVS: usize = 32;

/// Maximum entries dequeued per `GetQueuedCompletionStatusEx` call.
#[allow(dead_code)]
pub(crate) const IOCP_BATCH_CAPACITY: usize = 64;
/// Bounded IOCP cleanup drain wait timeout (`5 s` per poll; never `INFINITE`).
#[allow(dead_code)]
pub(crate) const DRAIN_WAIT_MS: u32 = 5_000;
/// Maximum consecutive `WAIT_TIMEOUT` polls during IOCP cleanup drain before poison/leak.
#[allow(dead_code)]
pub(crate) const MAX_DRAIN_TIMEOUTS: usize = 3;
/// Maximum consecutive Win32/zero-progress errors during IOCP cleanup drain before poison/leak.
#[allow(dead_code)]
pub(crate) const MAX_DRAIN_ERRORS: usize = 4;

/// A single block-aligned disk read request within a scatter wave.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AlignedDiskRead {
    pub file_idx: u16,
    /// Reserved flags field; MUST be `0`.
    pub flags_reserved: u16,
    /// Non-zero multiple of [`DIRECT_ALIGN`] (`<= slot capacity`).
    pub aligned_len: u32,
    /// Multiple of [`DIRECT_ALIGN`] strictly `< shard_len`.
    pub aligned_offset: u64,
}

/// Outward-aligned `O_DIRECT`-safe window preserving an unclamped block-multiple read length
/// alongside the EOF-clamped `valid_bytes` count.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DirectReadWindow {
    pub aligned_offset: u64,
    /// Unclamped multiple of `block_align` (never clamped to `file_len` for non-empty reads).
    pub direct_read_len: usize,
    /// Valid bytes readable at `aligned_offset`: `(file_len - aligned_offset).min(direct_read_len)`.
    pub valid_bytes: usize,
    /// Byte offset of requested `file_offset` within the aligned read buffer.
    pub head_pad: usize,
}

/// Unaligned byte-span request fed into [`build_coalesced_4k_reads`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScatterSpanRequest {
    pub file_idx: u16,
    pub byte_offset: u64,
    pub byte_len: u32,
}

/// Mapping from an input [`ScatterSpanRequest`] back into the coalesced [`AlignedDiskRead`] list.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CoalescedSpanMapping {
    pub request_idx: usize,
    /// `None` for empty (`byte_len == 0`) spans.
    pub read_idx: Option<usize>,
    pub slice_offset: usize,
    pub slice_len: usize,
}

/// Output of [`build_coalesced_4k_reads`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoalescedReadPlan {
    pub reads: Vec<AlignedDiskRead>,
    pub mappings: Vec<CoalescedSpanMapping>,
}

/// Active OS scatter backend label.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScatterBackendKind {
    IoUringFixed,
    IoUringRead,
    LinuxPreadPool,
    WinIocpUnbuffered,
    WinIocpBuffered,
    DarwinNocachePool,
    DarwinBufferedPool,
}

/// Unified cross-OS random-access scatter read interface.
pub trait ScatterReadBackend: Send + Sync {
    fn kind(&self) -> ScatterBackendKind;
    fn shard_count(&self) -> usize;
    fn shard_len(&self, file_idx: usize) -> Option<u64>;
    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()>;
}

/// Pinned symlink/reparse/non-regular refusal error matching `fs_ops::NOFOLLOW_REFUSAL_MSG`.
pub(crate) fn nofollow_refusal() -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, crate::fs_ops::NOFOLLOW_REFUSAL_MSG)
}

/// Upfront checked validation of a scatter read batch before any syscall, SQE/IOCP write,
/// worker enqueue, or pointer arithmetic.
///
/// Returns `expected_valid` per read (`1 <= expected_valid <= r.aligned_len as usize`), or fails
/// closed on the first invalid item with zero submissions.
pub fn validate_aligned_reads(
    reads: &[AlignedDiskRead],
    shard_lens: &[u64],
    max_slot_bytes: usize,
) -> io::Result<Vec<usize>> {
    if reads.is_empty() {
        return Ok(Vec::new());
    }
    let align_u64 = DIRECT_ALIGN as u64;
    let mut expected = Vec::with_capacity(reads.len());
    for (idx, r) in reads.iter().enumerate() {
        if r.flags_reserved != 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read[{idx}]: non-zero flags_reserved ({})", r.flags_reserved),
            ));
        }
        let Some(&shard_len) = shard_lens.get(r.file_idx as usize) else {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read[{idx}]: file_idx {} out of range ({})", r.file_idx, shard_lens.len()),
            ));
        };
        let len = r.aligned_len as usize;
        if len == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read[{idx}]: aligned_len must be non-zero"),
            ));
        }
        if !r.aligned_offset.is_multiple_of(align_u64) || !len.is_multiple_of(DIRECT_ALIGN) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "read[{idx}]: offset {} and len {} must be multiples of {DIRECT_ALIGN}",
                    r.aligned_offset, len
                ),
            ));
        }
        if len > max_slot_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read[{idx}]: aligned_len {len} exceeds slot capacity {max_slot_bytes}"),
            ));
        }
        if r.aligned_offset.checked_add(u64::from(r.aligned_len)).is_none() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read[{idx}]: aligned_offset + aligned_len overflows u64"),
            ));
        }
        if r.aligned_offset >= shard_len {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                format!(
                    "read[{idx}]: aligned_offset {} is at or past shard length {shard_len}",
                    r.aligned_offset
                ),
            ));
        }
        let valid = (shard_len - r.aligned_offset).min(u64::from(r.aligned_len)) as usize;
        expected.push(valid);
    }
    Ok(expected)
}

/// Round `[file_offset, file_offset + chunk_len)` outward to `block_align` without clamping
/// `direct_read_len` to `file_len` at non-4K EOFs (safe for Linux `O_DIRECT` and Windows
/// `FILE_FLAG_NO_BUFFERING`).
///
/// Matches `transport::outward_align_window` on empty (`chunk_len == 0`) windows:
/// - `file_offset <= file_len` -> `Ok(DirectReadWindow { aligned_offset: file_offset, direct_read_len: 0, valid_bytes: 0, head_pad: 0 })`
/// - `file_offset > file_len` -> `Err(Error::Io("unexpected EOF: ..."))`
pub fn outward_align_direct_window(
    file_offset: u64,
    chunk_len: usize,
    file_len: u64,
    block_align: usize,
) -> Result<DirectReadWindow> {
    if !block_align.is_power_of_two() || block_align == 0 {
        return Err(Error::InvalidArgument(format!("invalid block alignment {block_align}")));
    }
    let end = file_offset
        .checked_add(chunk_len as u64)
        .ok_or_else(|| Error::Io(format!("read offset overflow at {file_offset} + {chunk_len}")))?;
    if end > file_len {
        return Err(Error::Io(format!(
            "unexpected EOF: requested [{file_offset}, {end}) past shard length {file_len}"
        )));
    }
    if chunk_len == 0 {
        return Ok(DirectReadWindow {
            aligned_offset: file_offset,
            direct_read_len: 0,
            valid_bytes: 0,
            head_pad: 0,
        });
    }
    let align_u64 = block_align as u64;
    let aligned_offset = file_offset & !(align_u64 - 1);
    let head_pad = usize::try_from(file_offset - aligned_offset)
        .map_err(|_| Error::Internal("head_pad overflow".into()))?;
    let aligned_end = end
        .div_ceil(align_u64)
        .checked_mul(align_u64)
        .ok_or_else(|| Error::Io(format!("direct read alignment overflow at end {end}")))?;
    let raw_direct_len = aligned_end - aligned_offset;
    let direct_read_len =
        usize::try_from(raw_direct_len).map_err(|_| Error::Allocation { bytes: chunk_len })?;
    let valid_bytes = usize::try_from((file_len - aligned_offset).min(raw_direct_len))
        .map_err(|_| Error::Allocation { bytes: chunk_len })?;
    Ok(DirectReadWindow { aligned_offset, direct_read_len, valid_bytes, head_pad })
}

/// Sort unaligned scatter span requests by `(file_idx, aligned_offset)` and greedily coalesce
/// adjacent or overlapping spans within [`BOUNCE_SLOT_STRIDE`] (`8 KiB`) windows.
pub fn build_coalesced_4k_reads(
    requests: &[ScatterSpanRequest],
    shard_lens: &[u64],
) -> io::Result<CoalescedReadPlan> {
    struct NonEmptyItem {
        request_idx: usize,
        file_idx: u16,
        byte_offset: u64,
        byte_len: usize,
        aligned_offset: u64,
        aligned_end: u64,
    }

    let mut mappings = vec![
        CoalescedSpanMapping { request_idx: 0, read_idx: None, slice_offset: 0, slice_len: 0 };
        requests.len()
    ];
    let mut items = Vec::with_capacity(requests.len());

    for (req_idx, req) in requests.iter().enumerate() {
        let Some(&shard_len) = shard_lens.get(req.file_idx as usize) else {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("request[{req_idx}]: file_idx {} out of range", req.file_idx),
            ));
        };
        let win = outward_align_direct_window(
            req.byte_offset,
            req.byte_len as usize,
            shard_len,
            DIRECT_ALIGN,
        )
        .map_err(|e| match e {
            Error::InvalidArgument(m) => io::Error::new(ErrorKind::InvalidInput, m),
            Error::Io(m) if m.starts_with("unexpected EOF") => {
                io::Error::new(ErrorKind::UnexpectedEof, m)
            }
            other => io::Error::new(ErrorKind::InvalidInput, other.to_string()),
        })?;
        if req.byte_len == 0 {
            mappings[req_idx] = CoalescedSpanMapping {
                request_idx: req_idx,
                read_idx: None,
                slice_offset: 0,
                slice_len: 0,
            };
            continue;
        }
        if win.direct_read_len > BOUNCE_SLOT_STRIDE {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "request[{req_idx}]: aligned window {} exceeds BOUNCE_SLOT_STRIDE ({BOUNCE_SLOT_STRIDE})",
                    win.direct_read_len
                ),
            ));
        }
        let aligned_end = win
            .aligned_offset
            .checked_add(win.direct_read_len as u64)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "aligned window overflow"))?;
        items.push(NonEmptyItem {
            request_idx: req_idx,
            file_idx: req.file_idx,
            byte_offset: req.byte_offset,
            byte_len: req.byte_len as usize,
            aligned_offset: win.aligned_offset,
            aligned_end,
        });
    }

    items.sort_by_key(|it| (it.file_idx, it.aligned_offset, it.byte_offset, it.request_idx));

    let mut reads: Vec<AlignedDiskRead> = Vec::new();
    let mut cur_file: Option<u16> = None;
    let mut cur_off: u64 = 0;
    let mut cur_end: u64 = 0;

    for it in items {
        let can_merge = cur_file == Some(it.file_idx)
            && it.aligned_offset <= cur_end
            && it.aligned_end.max(cur_end) - cur_off <= BOUNCE_SLOT_STRIDE as u64;
        let read_idx = if can_merge {
            let new_end = cur_end.max(it.aligned_end);
            cur_end = new_end;
            let idx = reads.len() - 1;
            reads[idx].aligned_len = (cur_end - cur_off) as u32;
            idx
        } else {
            cur_file = Some(it.file_idx);
            cur_off = it.aligned_offset;
            cur_end = it.aligned_end;
            reads.push(AlignedDiskRead {
                file_idx: it.file_idx,
                flags_reserved: 0,
                aligned_len: (cur_end - cur_off) as u32,
                aligned_offset: cur_off,
            });
            reads.len() - 1
        };
        let slice_offset = usize::try_from(it.byte_offset - cur_off).map_err(|_| {
            io::Error::new(ErrorKind::InvalidInput, "coalesced slice_offset overflow")
        })?;
        mappings[it.request_idx] = CoalescedSpanMapping {
            request_idx: it.request_idx,
            read_idx: Some(read_idx),
            slice_offset,
            slice_len: it.byte_len,
        };
    }

    Ok(CoalescedReadPlan { reads, mappings })
}

/// Non-short-circuiting IOCP completion-batch accountant ensuring every removed packet in
/// `0..removed` decrements `pending_iocp` even when an earlier entry reports an error.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct IocpBatchAccountant {
    pub pending_iocp: usize,
    pub first_err: Option<io::Error>,
    pub protocol_corrupt: bool,
}

#[allow(dead_code)]
impl IocpBatchAccountant {
    pub(crate) const fn new(pending_iocp: usize) -> Self {
        Self { pending_iocp, first_err: None, protocol_corrupt: false }
    }

    /// Process all `entries` unconditionally. Returns `false` only on protocol corruption
    /// (`entries.len() > pending_iocp`).
    pub(crate) fn process_batch<E>(
        &mut self,
        entries: &[E],
        mut handle_entry: impl FnMut(&E) -> io::Result<()>,
    ) -> bool {
        if entries.len() > self.pending_iocp {
            self.protocol_corrupt = true;
            return false;
        }
        for entry in entries {
            self.pending_iocp -= 1;
            if let Err(err) = handle_entry(entry) {
                self.first_err.get_or_insert(err);
            }
        }
        true
    }
}

/// Decision returned by [`BoundedDrainTracker::record_poll`].
#[allow(dead_code)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DrainStepDecision {
    Continue,
    Done,
    AbortPoison,
}

/// Strictly bounded IOCP cleanup drain tracker (`MAX_DRAIN_TIMEOUTS = 3`, `MAX_DRAIN_ERRORS = 4`).
#[allow(dead_code)]
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct BoundedDrainTracker {
    pub consecutive_timeouts: usize,
    pub consecutive_errors: usize,
}

#[allow(dead_code)]
impl BoundedDrainTracker {
    pub(crate) fn record_poll(
        &mut self,
        pending_iocp: &mut usize,
        ok: bool,
        removed: usize,
        last_error: u32,
    ) -> DrainStepDecision {
        const WAIT_TIMEOUT_CODE: u32 = 258;
        if ok {
            if removed > *pending_iocp {
                return DrainStepDecision::AbortPoison;
            }
            if removed > 0 {
                *pending_iocp -= removed;
                self.consecutive_timeouts = 0;
                self.consecutive_errors = 0;
                return if *pending_iocp == 0 {
                    DrainStepDecision::Done
                } else {
                    DrainStepDecision::Continue
                };
            }
            self.consecutive_errors += 1;
            return if self.consecutive_errors >= MAX_DRAIN_ERRORS {
                DrainStepDecision::AbortPoison
            } else {
                DrainStepDecision::Continue
            };
        }
        if last_error == WAIT_TIMEOUT_CODE {
            self.consecutive_timeouts += 1;
            if self.consecutive_timeouts >= MAX_DRAIN_TIMEOUTS {
                DrainStepDecision::AbortPoison
            } else {
                DrainStepDecision::Continue
            }
        } else {
            self.consecutive_errors += 1;
            if self.consecutive_errors >= MAX_DRAIN_ERRORS {
                DrainStepDecision::AbortPoison
            } else {
                DrainStepDecision::Continue
            }
        }
    }
}

/// Non-reentrant exclusive execution gate shared across scatter backends.
///
/// Serializes concurrent threads cleanly while rejecting same-thread reentrant calls (for example
/// nested `read_scatter` inside an `on_slot` callback) immediately with `ErrorKind::ResourceBusy`
/// instead of deadlocking.
pub(crate) struct WaveGate {
    owner: Mutex<Option<ThreadId>>,
    cv: Condvar,
}

impl WaveGate {
    pub(crate) const fn new() -> Self {
        Self { owner: Mutex::new(None), cv: Condvar::new() }
    }

    pub(crate) fn acquire(&self) -> io::Result<WaveGateGuard<'_>> {
        let me = std::thread::current().id();
        let mut owner = self.owner.lock().unwrap_or_else(PoisonError::into_inner);
        while let Some(holder) = *owner {
            if holder == me {
                return Err(io::Error::new(
                    ErrorKind::ResourceBusy,
                    "reentrant scatter read inside on_slot callback is not permitted",
                ));
            }
            owner = self.cv.wait(owner).unwrap_or_else(PoisonError::into_inner);
        }
        *owner = Some(me);
        Ok(WaveGateGuard { gate: self })
    }
}

pub(crate) struct WaveGateGuard<'a> {
    gate: &'a WaveGate,
}

impl Drop for WaveGateGuard<'_> {
    fn drop(&mut self) {
        let mut owner = self.gate.owner.lock().unwrap_or_else(PoisonError::into_inner);
        *owner = None;
        self.gate.cv.notify_one();
    }
}

/// Production IOCP wave-reap decision loop shared by `windows_iocp::execute_iocp_wave` and
/// cross-OS regression tests.
///
/// - Accounts every removed packet in `0..n` via [`IocpBatchAccountant::process_batch`].
/// - On over-count (`n > entries.len()` or `removed > pending_iocp`), immediately poisons and
///   leaks resources without trusting subsequent drain counts.
/// - When a batch records an error and packets remain pending, preserves the first error and
///   switches immediately to bounded cancellation/drain (never re-entering `INFINITE` wait).
#[cfg(any(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"), test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_iocp_reap_loop<C, E>(
    ctx: &mut C,
    pending_iocp: usize,
    entries: &mut [E],
    mut wait_infinite: impl FnMut(&mut C, &mut [E]) -> io::Result<usize>,
    mut handle_entry: impl FnMut(&mut C, &E) -> io::Result<()>,
    mut set_pending: impl FnMut(&mut C, usize),
    mut cancel_and_bounded_drain_or_leak: impl FnMut(&mut C) -> bool,
    mut poison_and_leak_immediately: impl FnMut(&mut C),
) -> io::Result<()> {
    let mut accountant = IocpBatchAccountant::new(pending_iocp);
    while accountant.pending_iocp > 0 {
        let n = match wait_infinite(ctx, entries) {
            Ok(n) => n,
            Err(err) => {
                set_pending(ctx, accountant.pending_iocp);
                let _ = cancel_and_bounded_drain_or_leak(ctx);
                return Err(err);
            }
        };
        if n > entries.len() {
            set_pending(ctx, accountant.pending_iocp);
            poison_and_leak_immediately(ctx);
            return Err(io::Error::other("IOCP removed count exceeded entries buffer"));
        }
        let batch_ok = accountant.process_batch(&entries[..n], |entry| handle_entry(ctx, entry));
        set_pending(ctx, accountant.pending_iocp);
        if !batch_ok {
            poison_and_leak_immediately(ctx);
            return Err(io::Error::other("IOCP protocol corruption: removed > pending_iocp"));
        }
        if let Some(err) = accountant.first_err.take() {
            if accountant.pending_iocp > 0 {
                let _ = cancel_and_bounded_drain_or_leak(ctx);
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Returns `true` iff `err` represents a runtime `io_uring` availability/policy failure
/// (`ENOSYS`, `EPERM`, `EACCES`, `EOPNOTSUPP`, `Unsupported`, `PermissionDenied`) eligible for
/// clean `RegisteredSlabSet` downgrade + bounded `pread` retry — never matching data or EOF errors.
pub fn is_io_uring_availability_error(err: &io::Error) -> bool {
    if matches!(err.kind(), ErrorKind::Unsupported | ErrorKind::PermissionDenied) {
        return true;
    }
    #[cfg(unix)]
    if let Some(code) = err.raw_os_error() {
        use crate::posix_consts::{ERRNO_ENOSYS, ERRNO_ENOTSUP, ERRNO_EPERM};
        const ERRNO_EACCES: i32 = 13;
        return matches!(code, ERRNO_ENOSYS | ERRNO_EPERM | ERRNO_EACCES | ERRNO_ENOTSUP);
    }
    false
}

/// Live probe indicating whether Linux `io_uring_setup` is usable in the current environment.
/// Returns `false` on macOS and Windows.
pub fn io_uring_available() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        linux_uring::probe_io_uring_available()
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        false
    }
}

/// Open the highest-tier scatter backend available on the current OS for `shard_paths`.
pub fn open_scatter_backend(shard_paths: &[PathBuf]) -> io::Result<Box<dyn ScatterReadBackend>> {
    #[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        match linux_uring::IoUringScatter::open(shard_paths) {
            Ok(uring) => Ok(Box::new(uring)),
            Err(err)
                if err
                    .raw_os_error()
                    .is_some_and(linux_abi::should_fallback_to_pread) =>
            {
                open_pread_pool_fallback(shard_paths)
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
    {
        Ok(Box::new(windows_iocp::WindowsIocpScatter::open(shard_paths)?))
    }
    #[cfg(target_os = "macos")]
    {
        let (backend, _cause) =
            darwin_nocache::open_darwin_scatter_backend(shard_paths, DarwinCachePolicy::Preferred)
                .map_err(DarwinScatterOpenError::into_io_error)?;
        Ok(backend)
    }
}

/// Force the cross-OS Tier-3 guarded `pread` worker pool (`ScatterBackendKind::LinuxPreadPool`).
pub fn open_pread_pool_fallback(shard_paths: &[PathBuf]) -> io::Result<Box<dyn ScatterReadBackend>> {
    let pool = pread_pool::PreadWorkerPool::open_fallback(
        shard_paths,
        ScatterBackendKind::LinuxPreadPool,
    )?;
    Ok(Box::new(pool))
}
