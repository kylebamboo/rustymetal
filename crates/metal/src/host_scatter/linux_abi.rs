//! Zero-dependency Linux `io_uring` kernel ABI definitions, compile-time layout assertions,
//! Linux syscall wrappers, and pure `SqSubmitTracker` partial-submission retirement logic.
//!
//! Compiled on glibc Linux (`x86_64`/`aarch64`) AND under `#[cfg(test)]` on all 64-bit hosts
//! so every `size_of` / `align_of` / `offset_of` invariant and state transition is verified on
//! macOS and Windows test runs as well.

#![allow(dead_code)]

use core::ffi::{c_int, c_long, c_void};
use core::mem::offset_of;
use std::io::{self, ErrorKind};

// ---------------------------------------------------------------------------------------
// Syscall numbers & constants (identical on Linux x86_64 and aarch64)

pub(crate) const SYS_IO_URING_SETUP: c_long = 425;
pub(crate) const SYS_IO_URING_ENTER: c_long = 426;
pub(crate) const SYS_IO_URING_REGISTER: c_long = 427;

pub(crate) const IORING_SETUP_SUBMIT_ALL: u32 = 1 << 7;
pub(crate) const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;

pub(crate) const IORING_OFF_SQ_RING: i64 = 0;
pub(crate) const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
pub(crate) const IORING_OFF_SQES: i64 = 0x1000_0000;

pub(crate) const IORING_REGISTER_BUFFERS: u32 = 0;
pub(crate) const IORING_UNREGISTER_BUFFERS: u32 = 1;
pub(crate) const IORING_REGISTER_FILES: u32 = 2;
pub(crate) const IORING_UNREGISTER_FILES: u32 = 3;
pub(crate) const IORING_REGISTER_SYNC_CANCEL: u32 = 24;

pub(crate) const IORING_ASYNC_CANCEL_ALL: u32 = 1 << 0;
pub(crate) const IORING_ASYNC_CANCEL_ANY: u32 = 1 << 2;
pub(crate) const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
pub(crate) const IOSQE_FIXED_FILE: u8 = 1 << 0;

pub(crate) const IORING_OP_READ_FIXED: u8 = 4;
pub(crate) const IORING_OP_READ: u8 = 22;

pub(crate) const PROT_READ: c_int = 1;
pub(crate) const PROT_WRITE: c_int = 2;
pub(crate) const MAP_SHARED: c_int = 0x01;
pub(crate) const MAP_POPULATE: c_int = 0x08000;
pub(crate) const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

pub(crate) const MAX_DRAIN_EINTR: usize = 64;
pub(crate) const MAX_DRAIN_ZERO_PROGRESS: usize = 64;

// Linux errno constants (explicit for cross-OS testability of pure tier-selection helpers).
pub(crate) const LINUX_EPERM: i32 = 1;
pub(crate) const LINUX_EINTR: i32 = 4;
pub(crate) const LINUX_ENOMEM: i32 = 12;
pub(crate) const LINUX_EACCES: i32 = 13;
pub(crate) const LINUX_EINVAL: i32 = 22;
pub(crate) const LINUX_ENOSYS: i32 = 38;
pub(crate) const LINUX_EOPNOTSUPP: i32 = 95;

// ---------------------------------------------------------------------------------------
// Kernel `<linux/io_uring.h>` ABI structs with compile-time layout assertions

/// `<linux/io_uring.h>` `struct io_sqring_offsets` (40 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoSqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub flags: u32,
    pub dropped: u32,
    pub array: u32,
    pub resv1: u32,
    pub user_addr: u64,
}
const _: () = assert!(size_of::<IoSqringOffsets>() == 40);
const _: () = assert!(align_of::<IoSqringOffsets>() == 8);
const _: () = assert!(offset_of!(IoSqringOffsets, head) == 0);
const _: () = assert!(offset_of!(IoSqringOffsets, tail) == 4);
const _: () = assert!(offset_of!(IoSqringOffsets, ring_mask) == 8);
const _: () = assert!(offset_of!(IoSqringOffsets, ring_entries) == 12);
const _: () = assert!(offset_of!(IoSqringOffsets, array) == 24);
const _: () = assert!(offset_of!(IoSqringOffsets, user_addr) == 32);

/// `<linux/io_uring.h>` `struct io_cqring_offsets` (40 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoCqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub overflow: u32,
    pub cqes: u32,
    pub flags: u32,
    pub resv1: u32,
    pub user_addr: u64,
}
const _: () = assert!(size_of::<IoCqringOffsets>() == 40);
const _: () = assert!(align_of::<IoCqringOffsets>() == 8);
const _: () = assert!(offset_of!(IoCqringOffsets, head) == 0);
const _: () = assert!(offset_of!(IoCqringOffsets, tail) == 4);
const _: () = assert!(offset_of!(IoCqringOffsets, ring_mask) == 8);
const _: () = assert!(offset_of!(IoCqringOffsets, cqes) == 20);
const _: () = assert!(offset_of!(IoCqringOffsets, user_addr) == 32);

/// `<linux/io_uring.h>` `struct io_uring_params` (120 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoUringParams {
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub flags: u32,
    pub sq_thread_cpu: u32,
    pub sq_thread_idle: u32,
    pub features: u32,
    pub wq_fd: u32,
    pub resv: [u32; 3],
    pub sq_off: IoSqringOffsets,
    pub cq_off: IoCqringOffsets,
}
const _: () = assert!(size_of::<IoUringParams>() == 120);
const _: () = assert!(align_of::<IoUringParams>() == 8);
const _: () = assert!(offset_of!(IoUringParams, flags) == 8);
const _: () = assert!(offset_of!(IoUringParams, features) == 20);
const _: () = assert!(offset_of!(IoUringParams, sq_off) == 40);
const _: () = assert!(offset_of!(IoUringParams, cq_off) == 80);

/// `<linux/io_uring.h>` `struct io_uring_sqe` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoUringSqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub rw_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub pad2: u64,
}
const _: () = assert!(size_of::<IoUringSqe>() == 64);
const _: () = assert!(align_of::<IoUringSqe>() == 8);
const _: () = assert!(offset_of!(IoUringSqe, opcode) == 0);
const _: () = assert!(offset_of!(IoUringSqe, fd) == 4);
const _: () = assert!(offset_of!(IoUringSqe, off) == 8);
const _: () = assert!(offset_of!(IoUringSqe, addr) == 16);
const _: () = assert!(offset_of!(IoUringSqe, len) == 24);
const _: () = assert!(offset_of!(IoUringSqe, user_data) == 32);
const _: () = assert!(offset_of!(IoUringSqe, buf_index) == 40);

/// `<linux/io_uring.h>` `struct io_uring_cqe` (16 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}
const _: () = assert!(size_of::<IoUringCqe>() == 16);
const _: () = assert!(align_of::<IoUringCqe>() == 8);
const _: () = assert!(offset_of!(IoUringCqe, user_data) == 0);
const _: () = assert!(offset_of!(IoUringCqe, res) == 8);
const _: () = assert!(offset_of!(IoUringCqe, flags) == 12);

/// POSIX `struct iovec` (16 bytes, 8-byte aligned on 64-bit).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct IoVec {
    pub iov_base: *mut c_void,
    pub iov_len: usize,
}
const _: () = assert!(size_of::<IoVec>() == 16);
const _: () = assert!(align_of::<IoVec>() == 8);
const _: () = assert!(offset_of!(IoVec, iov_base) == 0);
const _: () = assert!(offset_of!(IoVec, iov_len) == 8);

/// `<linux/time_types.h>` `struct __kernel_timespec` (16 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct KernelTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}
const _: () = assert!(size_of::<KernelTimespec>() == 16);
const _: () = assert!(align_of::<KernelTimespec>() == 8);

/// `<linux/io_uring.h>` `struct io_uring_sync_cancel_reg` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct IoUringSyncCancelReg {
    pub addr: u64,
    pub fd: i32,
    pub flags: u32,
    pub timeout: KernelTimespec,
    pub opcode: u8,
    pub pad: [u8; 7],
    pub pad2: [u64; 3],
}
const _: () = assert!(size_of::<IoUringSyncCancelReg>() == 64);
const _: () = assert!(align_of::<IoUringSyncCancelReg>() == 8);
const _: () = assert!(offset_of!(IoUringSyncCancelReg, fd) == 8);
const _: () = assert!(offset_of!(IoUringSyncCancelReg, timeout) == 16);
const _: () = assert!(offset_of!(IoUringSyncCancelReg, opcode) == 32);

// ---------------------------------------------------------------------------------------
// Pure tier-selection & partial-submission retirement state machine

/// Returns `true` when `io_uring_setup` failure should fall back to Tier-3 `LinuxPreadPool`.
pub(crate) const fn should_fallback_to_pread(errno: i32) -> bool {
    matches!(errno, LINUX_ENOSYS | LINUX_EPERM | LINUX_EACCES)
}

/// Returns `true` when `IORING_REGISTER_{BUFFERS,FILES}` failure should downgrade to Tier-2 `IoUringRead`.
pub(crate) const fn should_downgrade_to_read_op(errno: i32) -> bool {
    matches!(errno, LINUX_ENOMEM | LINUX_EPERM | LINUX_EACCES | LINUX_EINVAL)
}

/// Tracks SQE publication, submission acceptance, completion reaping, and permanent retirement
/// whenever a non-`EINTR` submit failure leaves `published_unsubmitted > 0` stale SQEs in the ring.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SqSubmitTracker {
    pub published_unsubmitted: usize,
    pub inflight: usize,
    pub retired: bool,
    pub poisoned: bool,
}

impl SqSubmitTracker {
    /// Reject any new wave once the ring is poisoned, permanently retired, or still has
    /// unresolved in-flight or unsubmitted SQEs (for example after a caught unwind).
    pub(crate) fn ensure_usable(&self) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "io_uring scatter backend is poisoned after unconfirmed DMA drain",
            ));
        }
        if self.retired {
            return Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "io_uring scatter backend is retired after partial SQE submission failure",
            ));
        }
        if self.inflight > 0 || self.published_unsubmitted > 0 {
            return Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "io_uring scatter backend has unresolved in-flight or unsubmitted SQEs",
            ));
        }
        Ok(())
    }

    /// Record `count` SQEs published into the SQ tail ring.
    pub(crate) fn record_published(&mut self, count: usize) -> io::Result<()> {
        self.ensure_usable()?;
        self.published_unsubmitted = self
            .published_unsubmitted
            .checked_add(count)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "published SQE count overflow"))?;
        Ok(())
    }

    /// Record `submitted` SQEs accepted by `io_uring_enter`.
    pub(crate) fn record_submitted(&mut self, submitted: usize) -> io::Result<()> {
        if submitted > self.published_unsubmitted {
            self.poisoned = true;
            self.retired = true;
            return Err(io::Error::other("io_uring_enter accepted more SQEs than published"));
        }
        self.published_unsubmitted -= submitted;
        self.inflight += submitted;
        Ok(())
    }

    /// Record `reaped` CQEs drained from the CQ ring.
    pub(crate) fn record_reaped(&mut self, reaped: usize) -> io::Result<()> {
        if reaped > self.inflight {
            self.poisoned = true;
            self.retired = true;
            return Err(io::Error::other("io_uring reaped more CQEs than inflight"));
        }
        self.inflight -= reaped;
        Ok(())
    }

    /// Finalize state after a non-`EINTR` submit error or `0`-progress submit.
    ///
    /// If `drained && inflight == 0`, any leftover `published_unsubmitted > 0` permanently marks
    /// `retired = true` (preventing any future `io_uring_enter` from submitting the stale suffix)
    /// while permitting clean resource drop. If drain failed (`!drained || inflight > 0`), marks
    /// both `poisoned = true` and `retired = true`.
    pub(crate) fn finish_submit_failure(&mut self, drained: bool) {
        if drained && self.inflight == 0 {
            if self.published_unsubmitted > 0 {
                self.retired = true;
            }
        } else {
            self.poisoned = true;
            self.retired = true;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Linux-only raw syscall wrappers

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe extern "C" {
    fn syscall(num: c_long, ...) -> c_long;
    pub(crate) fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    pub(crate) fn munmap(addr: *mut c_void, len: usize) -> c_int;
    pub(crate) fn close(fd: c_int) -> c_int;
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn sys_io_uring_setup(entries: u32, params: &mut IoUringParams) -> io::Result<c_int> {
    // SAFETY: `params` is a valid writable 120-byte `io_uring_params` matching Linux kernel ABI.
    let r = unsafe {
        syscall(SYS_IO_URING_SETUP, entries as c_long, (&raw mut *params).addr() as c_long)
    };
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(r as c_int) }
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn sys_io_uring_enter(
    ring_fd: c_int,
    to_submit: u32,
    min_complete: u32,
    flags: u32,
) -> io::Result<usize> {
    // SAFETY: `ring_fd` is an open `io_uring` fd; `sig` is null (`0`) and `sz` is `0`.
    let r = unsafe {
        syscall(
            SYS_IO_URING_ENTER,
            ring_fd as c_long,
            to_submit as c_long,
            min_complete as c_long,
            flags as c_long,
            0 as c_long,
            0 as c_long,
        )
    };
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(r as usize) }
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) unsafe fn sys_io_uring_register(
    ring_fd: c_int,
    opcode: u32,
    arg: *const c_void,
    nr_args: u32,
) -> io::Result<c_int> {
    // SAFETY: caller guarantees `ring_fd` is valid and `arg`/`nr_args` match `opcode`.
    let r = unsafe {
        syscall(
            SYS_IO_URING_REGISTER,
            ring_fd as c_long,
            opcode as c_long,
            arg.addr() as c_long,
            nr_args as c_long,
        )
    };
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(r as c_int) }
}

/// Probe whether `io_uring_setup` succeeds on this Linux kernel/container.
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn probe_io_uring_available() -> bool {
    let mut params = IoUringParams::default();
    match sys_io_uring_setup(2, &mut params) {
        Ok(fd) => {
            // SAFETY: `fd` was just returned by `io_uring_setup` and is owned here.
            let _ = unsafe { close(fd) };
            true
        }
        Err(_) => false,
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) struct LinuxShard {
    pub file: std::fs::File,
    pub buffered: Option<std::fs::File>,
    pub len: u64,
    pub direct_io: bool,
    pub direct_fallback_logged: bool,
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl LinuxShard {
    pub(crate) fn buffered_file(&self) -> &std::fs::File {
        self.buffered.as_ref().unwrap_or(&self.file)
    }

    pub(crate) fn downgrade_direct_to_buffered(&mut self, errno: i32) {
        if self.direct_io {
            self.direct_io = false;
            if let Some(buf) = self.buffered.take() {
                self.file = buf;
            }
            if !self.direct_fallback_logged {
                self.direct_fallback_logged = true;
                eprintln!(
                    "weight_transport: info: O_DIRECT unsupported on shard ({errno}); using buffered fd"
                );
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn open_linux_shard(path: &std::path::Path) -> io::Result<LinuxShard> {
    use super::nofollow_refusal;
    use crate::fs_ops::{self, is_nofollow_err};
    use crate::posix_consts::{
        ERRNO_EINVAL, ERRNO_ENOTSUP, ERRNO_EPERM, O_CLOEXEC, O_DIRECT, O_NOFOLLOW, O_NONBLOCK,
    };
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;

    let probe = match fs_ops::open_nofollow(path) {
        Ok(f) => f,
        Err(e) if is_nofollow_err(&e) => return Err(nofollow_refusal()),
        Err(e) => return Err(e),
    };
    let meta = probe.metadata()?;
    if !meta.is_file() {
        return Err(nofollow_refusal());
    }
    let len = meta.len();
    let probe_id = fs_ops::file_id(&probe)?;
    if crate::sys::is_tmpfs_or_ramfs(&probe).unwrap_or(false) {
        return Ok(LinuxShard {
            file: probe,
            buffered: None,
            len,
            direct_io: false,
            direct_fallback_logged: false,
        });
    }
    match OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK | O_DIRECT)
        .open(path)
    {
        Ok(direct) => {
            let dm = direct.metadata()?;
            if !dm.is_file() || fs_ops::file_id(&direct)? != probe_id {
                return Err(nofollow_refusal());
            }
            Ok(LinuxShard {
                file: direct,
                buffered: Some(probe),
                len,
                direct_io: true,
                direct_fallback_logged: false,
            })
        }
        Err(e) if is_nofollow_err(&e) => Err(nofollow_refusal()),
        Err(e) if matches!(e.raw_os_error(), Some(ERRNO_EINVAL | ERRNO_ENOTSUP | ERRNO_EPERM)) => {
            eprintln!(
                "weight_transport: info: O_DIRECT unsupported on shard ({}); using buffered fd",
                e.raw_os_error().unwrap_or(ERRNO_EINVAL)
            );
            Ok(LinuxShard {
                file: probe,
                buffered: None,
                len,
                direct_io: false,
                direct_fallback_logged: true,
            })
        }
        Err(e) => Err(e),
    }
}
