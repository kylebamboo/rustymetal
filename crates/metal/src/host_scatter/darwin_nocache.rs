//! macOS Darwin scatter opener (`Disabled | Preferred | Required`), TOCTOU-safe verified
//! buffered fallback, worker QoS helper, and `preadv` multi-slot span coalescing.

use super::pread_pool::{PreadShard, PreadWorkerPool};
use super::{
    AlignedDiskRead, MAX_SPAN_IOVS, ScatterBackendKind, ScatterReadBackend, nofollow_refusal,
};
use crate::file_nocache::{set_file_nocache_io, set_file_rdahead_io};
use crate::fs_ops::{self, FileId, is_nofollow_err};
use core::ffi::{c_int, c_void};
use core::fmt;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Darwin `QOS_CLASS_USER_INITIATED` (`<sys/qos.h>`).
pub const QOS_CLASS_USER_INITIATED: u32 = 0x19;

#[repr(C)]
#[derive(Copy, Clone)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}
const _: () = assert!(size_of::<IoVec>() == 16);
const _: () = assert!(align_of::<IoVec>() == 8);

#[link(name = "System")]
unsafe extern "C" {
    fn preadv(fd: c_int, iov: *const IoVec, iovcnt: c_int, offset: i64) -> isize;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
}

/// Tag the calling Darwin worker thread with `QOS_CLASS_USER_INITIATED (0x19)`.
pub(crate) fn set_thread_qos_user_initiated() -> io::Result<()> {
    // SAFETY: `QOS_CLASS_USER_INITIATED` (`0x19`) and relative priority `0` are valid Darwin QoS
    // arguments for the current thread.
    let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(rc))
    }
}

/// Darwin host page-cache policy for [`open_darwin_scatter_backend`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DarwinCachePolicy {
    /// Open `DarwinBufferedPool` directly with zero `F_NOCACHE` / `F_RDAHEAD` calls.
    Disabled,
    /// Attempt `F_NOCACHE=true` then `F_RDAHEAD=false` per shard; on first control refusal,
    /// capture the structured [`DarwinCacheCause`], selectively reopen affected descriptors with
    /// live-handle `file_id` verification, and fall back to `DarwinBufferedPool`.
    Preferred,
    /// Attempt `F_NOCACHE=true` then `F_RDAHEAD=false` per shard; on first control refusal,
    /// abort immediately with [`DarwinScatterOpenError::CacheControlRefused`] (zero reopens,
    /// worker starts, or reads).
    Required,
}

/// Which Darwin `fcntl` cache-control operation failed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DarwinCacheOp {
    /// `fcntl(fd, F_NOCACHE, 1)`
    NoCache,
    /// `fcntl(fd, F_RDAHEAD, 0)`
    ReadAhead,
}

/// Structured cause captured at the first Darwin cache-control refusal before any reopen.
#[derive(Debug)]
pub struct DarwinCacheCause {
    /// Zero-based index into the caller's `shard_paths` slice.
    pub shard_idx: usize,
    /// Exact caller-supplied path spelling for `shard_idx`.
    pub path: PathBuf,
    /// Failing control operation (`F_NOCACHE` or `F_RDAHEAD`).
    pub op: DarwinCacheOp,
    /// Original OS `std::io::Error` preserving `raw_os_error()` and display text.
    pub error: io::Error,
}

/// Typed error returned by [`open_darwin_scatter_backend`].
#[derive(Debug)]
pub enum DarwinScatterOpenError {
    /// Policy was [`DarwinCachePolicy::Required`] and a cache-control `fcntl` failed.
    CacheControlRefused(DarwinCacheCause),
    /// Initial open, metadata/regular check, identity check, verified reopen, or worker startup failed.
    Io(io::Error),
}

impl DarwinScatterOpenError {
    /// Convert into `std::io::Error` for generic cross-OS callers.
    pub fn into_io_error(self) -> io::Error {
        match self {
            Self::CacheControlRefused(cause) => cause.error,
            Self::Io(err) => err,
        }
    }
}

impl fmt::Display for DarwinScatterOpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CacheControlRefused(c) => {
                let op = match c.op {
                    DarwinCacheOp::NoCache => "F_NOCACHE",
                    DarwinCacheOp::ReadAhead => "F_RDAHEAD",
                };
                write!(f, "{op} refused for {} (shard {}): {}", c.path.display(), c.shard_idx, c.error)
            }
            Self::Io(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DarwinScatterOpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CacheControlRefused(c) => Some(&c.error),
            Self::Io(err) => Some(err),
        }
    }
}

/// Policy-aware safe Darwin scatter opener (`metal::sys::scatter::open_darwin_scatter_backend`).
pub fn open_darwin_scatter_backend(
    shard_paths: &[PathBuf],
    policy: DarwinCachePolicy,
) -> std::result::Result<
    (Box<dyn ScatterReadBackend>, Option<DarwinCacheCause>),
    DarwinScatterOpenError,
> {
    let mut ops = DefaultDarwinOpenOps;
    open_darwin_scatter_backend_with(shard_paths, policy, &mut ops)
}

/// Internal invocation-local seam so unit tests exercise the exact production opener,
/// live-handle identity verification, and worker startup cleanup without global state.
pub(crate) trait DarwinOpenOps {
    fn open_nofollow(&mut self, shard_idx: usize, is_reopen: bool, path: &Path) -> io::Result<File>;
    fn file_id(&mut self, shard_idx: usize, is_reopen: bool, file: &File) -> io::Result<FileId>;
    fn set_nocache(&mut self, shard_idx: usize, file: &File, enable: bool) -> io::Result<()>;
    fn set_rdahead(&mut self, shard_idx: usize, file: &File, enable: bool) -> io::Result<()>;
    fn start_pool(
        &mut self,
        kind: ScatterBackendKind,
        shards: Vec<PreadShard>,
    ) -> io::Result<Box<dyn ScatterReadBackend>>;
}

struct DefaultDarwinOpenOps;

impl DarwinOpenOps for DefaultDarwinOpenOps {
    fn open_nofollow(&mut self, _shard_idx: usize, _is_reopen: bool, path: &Path) -> io::Result<File> {
        fs_ops::open_nofollow(path)
    }

    fn file_id(&mut self, _shard_idx: usize, _is_reopen: bool, file: &File) -> io::Result<FileId> {
        fs_ops::file_id(file)
    }

    fn set_nocache(&mut self, _shard_idx: usize, file: &File, enable: bool) -> io::Result<()> {
        set_file_nocache_io(file, enable)
    }

    fn set_rdahead(&mut self, _shard_idx: usize, file: &File, enable: bool) -> io::Result<()> {
        set_file_rdahead_io(file, enable)
    }

    fn start_pool(
        &mut self,
        kind: ScatterBackendKind,
        shards: Vec<PreadShard>,
    ) -> io::Result<Box<dyn ScatterReadBackend>> {
        let pool = PreadWorkerPool::from_darwin_shards(shards, kind)?;
        Ok(Box::new(pool))
    }
}

struct OpenedDarwinShard {
    file: File,
    len: u64,
    id: FileId,
}

fn open_verified_darwin_handle(
    ops: &mut impl DarwinOpenOps,
    shard_idx: usize,
    is_reopen: bool,
    path: &Path,
) -> io::Result<(File, u64, FileId)> {
    let file = match ops.open_nofollow(shard_idx, is_reopen, path) {
        Ok(f) => f,
        Err(e) if is_nofollow_err(&e) => return Err(nofollow_refusal()),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(nofollow_refusal());
    }
    let len = meta.len();
    let id = ops.file_id(shard_idx, is_reopen, &file)?;
    Ok((file, len, id))
}

pub(crate) fn open_darwin_scatter_backend_with(
    shard_paths: &[PathBuf],
    policy: DarwinCachePolicy,
    ops: &mut impl DarwinOpenOps,
) -> std::result::Result<
    (Box<dyn ScatterReadBackend>, Option<DarwinCacheCause>),
    DarwinScatterOpenError,
> {
    // Phase 1: open and verify every initial descriptor in caller order before any control call.
    let mut opened = Vec::with_capacity(shard_paths.len());
    for (idx, path) in shard_paths.iter().enumerate() {
        let (file, len, id) = open_verified_darwin_handle(ops, idx, false, path)
            .map_err(DarwinScatterOpenError::Io)?;
        opened.push(OpenedDarwinShard { file, len, id });
    }

    if policy == DarwinCachePolicy::Disabled {
        let shards = opened
            .into_iter()
            .map(|s| PreadShard { file: Arc::new(s.file), len: s.len })
            .collect();
        let backend = ops
            .start_pool(ScatterBackendKind::DarwinBufferedPool, shards)
            .map_err(DarwinScatterOpenError::Io)?;
        return Ok((backend, None));
    }

    // Phase 2: apply F_NOCACHE=true then F_RDAHEAD=false per shard in stable input order.
    let mut nocache_applied: usize = 0;
    let mut refusal: Option<DarwinCacheCause> = None;
    for (idx, shard) in opened.iter().enumerate() {
        if let Err(error) = ops.set_nocache(idx, &shard.file, true) {
            refusal = Some(DarwinCacheCause {
                shard_idx: idx,
                path: shard_paths[idx].clone(),
                op: DarwinCacheOp::NoCache,
                error,
            });
            break;
        }
        nocache_applied = idx + 1;
        if let Err(error) = ops.set_rdahead(idx, &shard.file, false) {
            refusal = Some(DarwinCacheCause {
                shard_idx: idx,
                path: shard_paths[idx].clone(),
                op: DarwinCacheOp::ReadAhead,
                error,
            });
            break;
        }
    }

    let Some(cause) = refusal else {
        let shards = opened
            .into_iter()
            .map(|s| PreadShard { file: Arc::new(s.file), len: s.len })
            .collect();
        let backend = ops
            .start_pool(ScatterBackendKind::DarwinNocachePool, shards)
            .map_err(DarwinScatterOpenError::Io)?;
        return Ok((backend, None));
    };

    if policy == DarwinCachePolicy::Required {
        return Err(DarwinScatterOpenError::CacheControlRefused(cause));
    }

    // Phase 3 (Preferred fallback): selectively reopen ONLY descriptors with F_NOCACHE=true
    // (`0..nocache_applied`) in original order while keeping each original descriptor live during
    // exact FileId comparison (at most 1 extra fd open at a time).
    for idx in 0..nocache_applied {
        let (reopened_file, reopened_len, reopened_id) =
            open_verified_darwin_handle(ops, idx, true, &shard_paths[idx])
                .map_err(DarwinScatterOpenError::Io)?;
        if reopened_id != opened[idx].id {
            return Err(DarwinScatterOpenError::Io(nofollow_refusal()));
        }
        opened[idx].file = reopened_file;
        opened[idx].len = reopened_len;
    }

    let shards = opened
        .into_iter()
        .map(|s| PreadShard { file: Arc::new(s.file), len: s.len })
        .collect();
    let backend = ops
        .start_pool(ScatterBackendKind::DarwinBufferedPool, shards)
        .map_err(DarwinScatterOpenError::Io)?;
    Ok((backend, Some(cause)))
}

// ---------------------------------------------------------------------------------------
// Multi-slot contiguous span planner & exact `preadv` retry wrapper

/// Contiguous multi-slot span on a single shard (`1..=MAX_SPAN_IOVS` slots).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedSpan {
    pub shard_idx: usize,
    pub start_offset: u64,
    pub start_sorted: usize,
    pub count: usize,
}

/// Group LBA-sorted `(orig_idx, read, slot_want)` items into contiguous spans on the same shard
/// where `next.aligned_offset == prev.aligned_offset + prev.slot_want` (checked) and
/// `count <= MAX_SPAN_IOVS` (`32`).
pub(crate) fn plan_packed_spans(sorted: &[(usize, AlignedDiskRead, usize)]) -> Vec<PackedSpan> {
    let mut spans: Vec<PackedSpan> = Vec::new();
    for (pos, &(_, read, slot_want)) in sorted.iter().enumerate() {
        let can_extend = spans.last().is_some_and(|cur| {
            let (_, prev_read, prev_want) = sorted[pos - 1];
            cur.shard_idx == read.file_idx as usize
                && cur.count < MAX_SPAN_IOVS
                && prev_read.aligned_offset.checked_add(prev_want as u64) == Some(read.aligned_offset)
        });
        if can_extend {
            if let Some(cur) = spans.last_mut() {
                cur.count += 1;
            }
        } else {
            spans.push(PackedSpan {
                shard_idx: read.file_idx as usize,
                start_offset: read.aligned_offset,
                start_sorted: pos,
                count: 1,
            });
        }
        let _ = slot_want;
    }
    spans
}

/// Fill every slice in `slices` (each sized to its exact validated `slot_want`, never bounce slot
/// capacity) starting at `offset` via Darwin `preadv(2)`, retrying `EINTR` and short reads.
pub(crate) fn preadv_exact_slices(
    file: &File,
    offset: u64,
    slices: &mut [&mut [u8]],
) -> io::Result<()> {
    let fd = file.as_raw_fd();
    preadv_exact_slices_with(offset, slices, |cur_off, active| {
        let mut iovs = [IoVec { iov_base: core::ptr::null_mut(), iov_len: 0 }; MAX_SPAN_IOVS];
        let count = active.len();
        for (dst, s) in iovs.iter_mut().zip(active.iter_mut()) {
            dst.iov_base = s.as_mut_ptr().cast::<c_void>();
            dst.iov_len = s.len();
        }
        // SAFETY: `fd` is a live open descriptor borrowed from `file`, `iovs[..count]` points into
        // disjoint live mutable slices borrowed for this synchronous call, and `count <= MAX_SPAN_IOVS`.
        let r = unsafe { preadv(fd, iovs.as_ptr(), count as c_int, cur_off) };
        if r < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(r as usize)
        }
    })
}

/// Core exact `preadv` retry loop parameterized by `transfer` for deterministic short-read testing.
pub(crate) fn preadv_exact_slices_with<F>(
    offset: u64,
    slices: &mut [&mut [u8]],
    mut transfer: F,
) -> io::Result<()>
where
    F: FnMut(i64, &mut [&mut [u8]]) -> io::Result<usize>,
{
    if slices.is_empty() {
        return Ok(());
    }
    if slices.len() > MAX_SPAN_IOVS {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("preadv span vector count {} exceeds MAX_SPAN_IOVS ({MAX_SPAN_IOVS})", slices.len()),
        ));
    }
    let mut cur_off = offset;
    let mut head_idx = 0usize;
    let mut head_skip = 0usize;

    while head_idx < slices.len() {
        let off_i64 = i64::try_from(cur_off).map_err(|_| {
            io::Error::new(ErrorKind::InvalidInput, format!("preadv offset {cur_off} exceeds i64::MAX"))
        })?;
        // Build active remaining disjoint mutable borrows: head trimmed by `head_skip`, tail at
        // exact `slot_want` lengths.
        let mut active_storage: Vec<&mut [u8]> = Vec::with_capacity(slices.len() - head_idx);
        for (i, s) in slices[head_idx..].iter_mut().enumerate() {
            if i == 0 {
                active_storage.push(&mut s[head_skip..]);
            } else {
                active_storage.push(&mut s[..]);
            }
        }
        let n = match transfer(off_i64, &mut active_storage) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("premature EOF in Darwin preadv at offset {cur_off}"),
                ));
            }
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        drop(active_storage);
        cur_off = cur_off.checked_add(n as u64).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, "preadv file offset overflow")
        })?;
        let mut rem_skip = n;
        while rem_skip > 0 {
            if head_idx >= slices.len() {
                return Err(io::Error::other("preadv transferred more bytes than requested"));
            }
            let slot_rem = slices[head_idx].len() - head_skip;
            if rem_skip >= slot_rem {
                rem_skip -= slot_rem;
                head_idx += 1;
                head_skip = 0;
            } else {
                head_skip += rem_skip;
                rem_skip = 0;
            }
        }
    }
    Ok(())
}
