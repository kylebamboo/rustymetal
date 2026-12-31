//! Zero-dependency glibc Linux system wrappers (`x86_64` and `aarch64`).
//!
//! Mirrors [`crate::sys`] (`mmap`/`munmap`/`madvise`, `sigaction`, `epoll` [`Poller`],
//! monotonic `host_time`, `sysconf(_SC_PAGESIZE)`, and OS/arch POSIX constants) without any
//! external `libc` dependency. Struct layouts match glibc `<signal.h>` and `<sys/epoll.h>`.

use crate::{Error, Result};
pub use crate::sys_process::ProcessGroupChild;
pub use crate::dir_ops::{
    create_dir_at_private, open_dir_at_nofollow, remove_empty_dir_at, rename_exclusive_at, unlink_at,
};
pub use crate::file_lock::{FileLock, FileLockKind, nofile_limit};
pub use crate::fs_ops as fs;
pub use crate::host_scatter as scatter;
pub use crate::fs_ops::{is_nofollow_err, sync_dir, system_directory};
pub use crate::posix_consts::*;
use core::ffi::{CStr, c_int, c_long, c_void};
use core::mem::offset_of;
use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::Instant;

/// Cross-platform socket handle used by [`Poller`] (`RawFd` on Unix).
pub type SocketHandle = RawFd;

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn signal(sig: c_int, handler: usize) -> usize;
    fn sigaction(sig: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
    fn raise(sig: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn fstatfs(fd: c_int, buf: *mut StatFs) -> c_int;
    fn getrlimit(resource: c_int, rlp: *mut RLimit) -> c_int;
    fn epoll_create1(flags: c_int) -> c_int;
    fn epoll_ctl(epfd: c_int, op: c_int, fd: c_int, event: *mut EpollEvent) -> c_int;
    fn epoll_wait(epfd: c_int, events: *mut EpollEvent, maxevents: c_int, timeout: c_int) -> c_int;
}

/// Linux has no APFS `fclonefileat`; return `ENOSYS` so callers take their streaming fallback.
pub fn clone_file_exclusive(_src: &File, _dst_dir: &File, _dst_name: &CStr) -> std::io::Result<()> {
    Err(std::io::Error::from_raw_os_error(ERRNO_ENOSYS))
}

/// Darwin `F_NOCACHE` is unsupported on Linux.
pub fn set_file_nocache(_file: &File, _enable: bool) -> Result<()> {
    Err(Error::Unsupported("F_NOCACHE is macOS-only".into()))
}

/// Darwin `F_RDAHEAD` is unsupported on Linux.
pub fn set_file_rdahead(_file: &File, _enable: bool) -> Result<()> {
    Err(Error::Unsupported("F_RDAHEAD is macOS-only".into()))
}

/// Current process resident set size in bytes from `/proc/self/statm`. `None` if unavailable.
pub fn resident_size() -> Option<u64> {
    let page = u64::try_from(vm_page_size()?).ok().filter(|&p| p > 0)?;
    let text = std::fs::read_to_string("/proc/self/statm").ok()?;
    let rss_pages: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
    Some(rss_pages.saturating_mul(page))
}

// ---------------------------------------------------------------------------------------
// Signal handling (glibc Linux `struct sigaction`: 152 bytes on x86_64 and aarch64)

static INTERRUPT: AtomicI32 = AtomicI32::new(0);
const PROGRAMMATIC: i32 = -1;
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
static HOOKED_INT: AtomicBool = AtomicBool::new(false);
static HOOKED_TERM: AtomicBool = AtomicBool::new(false);

fn hooked(sig: c_int) -> &'static AtomicBool {
    if sig == SIGINT { &HOOKED_INT } else { &HOOKED_TERM }
}

/// glibc `<signal.h>` `struct sigaction` on 64-bit Linux (`x86_64` & `aarch64`): 152 bytes.
#[repr(C)]
#[derive(Default)]
struct SigAction {
    sa_handler: usize,
    sa_mask: [u64; 16],
    sa_flags: c_int,
    _pad: c_int,
    sa_restorer: usize,
}
const _: () = assert!(size_of::<SigAction>() == 152);
const _: () = assert!(align_of::<SigAction>() == 8);
const _: () = assert!(offset_of!(SigAction, sa_handler) == 0);
const _: () = assert!(offset_of!(SigAction, sa_mask) == 8);
const _: () = assert!(offset_of!(SigAction, sa_flags) == 136);
const _: () = assert!(offset_of!(SigAction, sa_restorer) == 144);

fn disposition(sig: c_int) -> Option<usize> {
    let mut old = SigAction::default();
    // SAFETY: null `act` only queries the current disposition into `old`, a valid 152-byte
    // glibc `struct sigaction`.
    let r = unsafe { sigaction(sig, core::ptr::null(), &raw mut old) };
    (r == 0).then_some(old.sa_handler)
}

extern "C" fn on_interrupt(sig: c_int) {
    INTERRUPT.store(sig, Ordering::SeqCst);
    for s in [SIGINT, SIGTERM] {
        if hooked(s).swap(false, Ordering::SeqCst) {
            // SAFETY: `signal` is async-signal-safe; restoring `SIG_DFL` lets a second signal terminate.
            unsafe { signal(s, SIG_DFL) };
        }
    }
}

pub fn install_interrupt_handler() {
    for s in [SIGINT, SIGTERM] {
        if disposition(s) == Some(SIG_IGN) {
            continue;
        }
        hooked(s).store(true, Ordering::SeqCst);
        // SAFETY: `on_interrupt` is an `extern "C" fn(c_int)` with static lifetime performing
        // only async-signal-safe atomic stores and `signal(s, SIG_DFL)`.
        unsafe { signal(s, on_interrupt as extern "C" fn(c_int) as usize) };
    }
}

pub fn interrupt_requested() -> bool {
    INTERRUPT.load(Ordering::SeqCst) != 0
}

pub fn request_interrupt() {
    let _ = INTERRUPT.compare_exchange(0, PROGRAMMATIC, Ordering::SeqCst, Ordering::SeqCst);
}

pub fn clear_interrupt() {
    INTERRUPT.store(0, Ordering::SeqCst);
}

pub fn clear_programmatic_interrupt() -> bool {
    INTERRUPT
        .compare_exchange(PROGRAMMATIC, 0, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}

pub fn interrupt_signal() -> Option<i32> {
    Some(INTERRUPT.load(Ordering::SeqCst)).filter(|&s| s > 0)
}

pub fn reraise_interrupt_signal() {
    if let Some(s) = interrupt_signal() {
        // SAFETY: valid signal number (`SIGINT`/`SIGTERM`); restoring default action then raising.
        unsafe {
            signal(s, SIG_DFL);
            raise(s);
        }
    }
}

pub fn register_atexit(cb: extern "C" fn()) {
    // SAFETY: `cb` is a valid C-ABI function pointer with static lifetime and no arguments.
    let _ = unsafe { atexit(cb) };
}

/// Monotonic host clock in seconds (safe `std::time::Instant` epoch on Linux).
pub fn host_time() -> f64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

// ---------------------------------------------------------------------------------------
// Linux VM / mmap constants and wrappers (`<sys/mman.h>`, `<unistd.h>`)

const PROT_READ: c_int = 0x01;
const PROT_WRITE: c_int = 0x02;
const MAP_PRIVATE: c_int = 0x0002;
const MAP_FIXED: c_int = 0x0010;
const MAP_ANONYMOUS: c_int = 0x0020;
const MADV_WILLNEED: c_int = 3;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const SC_PAGESIZE: c_int = 30;
const SC_PHYS_PAGES: c_int = 85;

/// Linux `<linux/magic.h>` magic number for `tmpfs`.
pub const TMPFS_MAGIC: u64 = 0x0102_1994;
/// Linux `<linux/magic.h>` magic number for `ramfs`.
pub const RAMFS_MAGIC: u64 = 0x8584_58f6;

/// glibc `<sys/statfs.h>` `struct statfs` on 64-bit Linux (`x86_64` & `aarch64`): 120 bytes.
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct StatFs {
    f_type: c_long,
    f_bsize: c_long,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [i32; 2],
    f_namelen: c_long,
    f_frsize: c_long,
    f_flags: c_long,
    f_spare: [c_long; 4],
}
const _: () = assert!(size_of::<StatFs>() == 120);
const _: () = assert!(align_of::<StatFs>() == 8);
const _: () = assert!(offset_of!(StatFs, f_type) == 0);
const _: () = assert!(offset_of!(StatFs, f_fsid) == 56);
const _: () = assert!(offset_of!(StatFs, f_flags) == 80);
const _: () = assert!(offset_of!(StatFs, f_spare) == 88);

/// Whether a Linux `statfs::f_type` filesystem magic corresponds to RAM-backed `tmpfs`/`ramfs`.
pub const fn is_ram_backed_magic(magic: u64) -> bool {
    magic == TMPFS_MAGIC || magic == RAMFS_MAGIC
}

/// Query the backing filesystem magic (`statfs::f_type`) for an open file descriptor via `fstatfs`.
pub fn fs_magic(file: &File) -> Result<u64> {
    let mut st = StatFs::default();
    loop {
        // SAFETY: `file.as_raw_fd()` is an open descriptor borrowed for the call; `st` is a
        // valid writable 120-byte glibc Linux `struct statfs`.
        let r = unsafe { fstatfs(file.as_raw_fd(), &raw mut st) };
        if r == 0 {
            return Ok(st.f_type as u64);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(Error::Io(format!("fstatfs: {err}")));
    }
}

/// Fd-based detection of RAM-backed `tmpfs` (`0x01021994`) or `ramfs` (`0x858458f6`).
pub fn is_tmpfs_or_ramfs(file: &File) -> Result<bool> {
    fs_magic(file).map(is_ram_backed_magic)
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}
const _: () = assert!(size_of::<RLimit>() == 16);
const _: () = assert!(align_of::<RLimit>() == 8);
const RLIMIT_MEMLOCK: c_int = 8;
const RLIM_INFINITY: u64 = u64::MAX;

/// Soft `RLIMIT_MEMLOCK` in bytes (`None` when unlimited or unavailable).
pub fn rlimit_memlock_bytes() -> Option<u64> {
    let mut rl = RLimit::default();
    // SAFETY: `rl` is a valid writable 16-byte Linux `struct rlimit`; `RLIMIT_MEMLOCK` is 8.
    let r = unsafe { getrlimit(RLIMIT_MEMLOCK, &raw mut rl) };
    (r == 0 && rl.rlim_cur != RLIM_INFINITY).then_some(rl.rlim_cur)
}

pub fn vm_page_size() -> Option<usize> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no pointer arguments and returns page size or -1.
    let r = unsafe { sysconf(SC_PAGESIZE) };
    usize::try_from(r).ok().filter(|&p| p > 0)
}

pub fn vm_alloc_granularity() -> Option<usize> {
    vm_page_size()
}

pub fn physical_memory() -> Option<u64> {
    let page = u64::try_from(vm_page_size()?).ok()?;
    // SAFETY: `sysconf(_SC_PHYS_PAGES)` has no pointer arguments and returns page count or -1.
    let pages = unsafe { sysconf(SC_PHYS_PAGES) };
    let pages = u64::try_from(pages).ok().filter(|&n| n > 0)?;
    Some(pages.saturating_mul(page))
}

pub fn sysctl_u64(_name: &CStr) -> Option<u64> {
    None
}

pub fn sysctl_string(_name: &CStr) -> Option<String> {
    None
}

/// Thermal state enum (Darwin `NSProcessInfoThermalState`; probe returns `None` on Linux).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

impl ThermalState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }
}

/// System power supply state (Darwin IOKit; probe returns `None` on Linux).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PowerSource {
    Ac,
    Battery,
    Ups,
}

impl PowerSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ac => "ac",
            Self::Battery => "battery",
            Self::Ups => "ups",
        }
    }
}

/// Thermal-state probe (unsupported on Linux; returns `None` cleanly).
pub fn thermal_state() -> Option<ThermalState> {
    None
}

/// Power-source probe (unsupported on Linux; returns `None` cleanly).
pub fn power_source() -> Option<PowerSource> {
    None
}

/// Host VM page accounting in bytes (Darwin Mach probe; unavailable on Linux).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmStats {
    pub file_backed_bytes: u64,
    pub page_size: u64,
    pub free_bytes: u64,
    pub inactive_bytes: u64,
    pub speculative_bytes: u64,
    pub purgeable_bytes: u64,
    pub active_bytes: u64,
    pub wired_bytes: u64,
    pub compressor_bytes: u64,
}

impl VmStats {
    pub fn available_bytes(&self) -> u64 {
        [
            self.free_bytes,
            self.inactive_bytes,
            self.speculative_bytes,
            self.purgeable_bytes,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }
}

pub fn vm_statistics() -> Option<VmStats> {
    None
}

/// One host process reported by [`peer_memory_hogs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerProc {
    pub pid: i32,
    pub name: String,
    pub rss_bytes: u64,
}

/// Outcome of [`peer_memory_hogs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerProbe {
    Ok(Vec<PeerProc>),
    Restricted,
}

pub fn peer_memory_hogs(_min_rss_bytes: u64) -> PeerProbe {
    PeerProbe::Ok(Vec::new())
}

pub(crate) fn map_private(file: &File, len: usize, offset: i64) -> Result<*mut u8> {
    // SAFETY: fresh mapping at a kernel-chosen address; `file` fd is open for the call; `offset`
    // is verified page-aligned by caller.
    let p = unsafe {
        mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE, file.as_raw_fd(), offset)
    };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

pub(crate) fn map_anon(len: usize) -> Option<*mut u8> {
    // SAFETY: fresh anonymous mapping at a kernel-chosen address; aliases nothing we own.
    let p = unsafe {
        mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
    };
    (p != MAP_FAILED && !p.is_null()).then_some(p.cast())
}

pub(crate) fn map_anon_aligned(len: usize, align: usize) -> Option<*mut u8> {
    let p = map_anon(len)?;
    if (p as usize).is_multiple_of(align) {
        return Some(p);
    }
    unmap_anon(p, len);
    map_anon_over(len, align)
}

pub(crate) fn map_anon_over(len: usize, align: usize) -> Option<*mut u8> {
    let span = len.checked_add(align)?;
    let base = map_anon(span)?;
    let head = (base as usize).next_multiple_of(align) - base as usize;
    let tail = span - head - len;
    if head > 0 {
        unmap_anon(base, head);
    }
    if tail > 0 {
        unmap_anon(base.wrapping_add(head + len), tail);
    }
    Some(base.wrapping_add(head))
}

pub(crate) fn map_readonly(file: &File, len: usize) -> Result<*const u8> {
    // SAFETY: fresh `PROT_READ` mapping at a kernel-chosen address; `file` fd is open.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("readonly mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

pub(crate) fn advise_willneed(ptr: *const u8, map_len: usize, page_size: usize, off: usize, len: usize) {
    if len == 0 || off >= map_len || !page_size.is_power_of_two() {
        return;
    }
    let aligned_off = off & !(page_size - 1);
    let end = off.saturating_add(len).min(map_len);
    let aligned_end = end.div_ceil(page_size).saturating_mul(page_size).min(map_len);
    if aligned_end <= aligned_off {
        return;
    }
    // SAFETY: `[aligned_off, aligned_end)` is within the caller's live `mmap` range and
    // `MADV_WILLNEED` is a non-mutating advisory VM hint.
    let _ = unsafe { madvise(ptr.add(aligned_off) as *mut c_void, aligned_end - aligned_off, MADV_WILLNEED) };
}

pub(crate) fn release_readonly(ptr: *const u8, map_len: usize, page_size: usize, file: &File, off: usize, len: usize) -> usize {
    if len == 0 || off >= map_len || !page_size.is_power_of_two() {
        return 0;
    }
    let aligned_off = off & !(page_size - 1);
    let aligned_end = off.saturating_add(len).div_ceil(page_size).saturating_mul(page_size).min(map_len);
    if aligned_end <= aligned_off {
        return 0;
    }
    let Ok(file_off) = i64::try_from(aligned_off) else { return 0 };
    let span = aligned_end - aligned_off;
    // SAFETY: `[aligned_off, aligned_end)` is page-aligned within the caller's live read-only
    // `MAP_PRIVATE` mapping of `file`; remapping the identical file range preserves all bytes.
    let p = unsafe {
        mmap(ptr.add(aligned_off) as *mut c_void, span, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.as_raw_fd(), file_off)
    };
    if p == MAP_FAILED || p as *const u8 != ptr.wrapping_add(aligned_off) { 0 } else { span }
}

pub(crate) fn protect_read_only(ptr: *mut u8, len: usize) -> Result<()> {
    // SAFETY: `(ptr, len)` is an owned live page-aligned `mmap` mapping; restricting it to
    // `PROT_READ` preserves all bytes and hardware-enforces immutability.
    let r = unsafe { mprotect(ptr.cast(), len, PROT_READ) };
    if r != 0 {
        return Err(Error::Io(format!(
            "mprotect(PROT_READ) of {len} bytes: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

pub(crate) fn unmap_anon(ptr: *mut u8, len: usize) {
    // SAFETY: `(ptr, len)` is an owned live mapping from `map_anon`.
    let _ = unsafe { munmap(ptr.cast(), len) };
}

pub(crate) fn unmap_file(ptr: *mut u8, len: usize) {
    // SAFETY: `(ptr, len)` is an owned live mapping from `map_private`/`map_readonly`.
    let _ = unsafe { munmap(ptr.cast(), len) };
}

// ---------------------------------------------------------------------------------------
// Safe Linux `epoll` event poller (per-arch `struct epoll_event` ABI)

#[cfg(target_arch = "x86_64")]
#[repr(C, packed)]
#[derive(Copy, Clone, Default)]
struct EpollEvent {
    events: u32,
    data: u64,
}
#[cfg(target_arch = "x86_64")]
const _: () = assert!(size_of::<EpollEvent>() == 12);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(align_of::<EpollEvent>() == 1);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(offset_of!(EpollEvent, events) == 0);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(offset_of!(EpollEvent, data) == 4);

#[cfg(target_arch = "aarch64")]
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct EpollEvent {
    events: u32,
    data: u64,
}
#[cfg(target_arch = "aarch64")]
const _: () = assert!(size_of::<EpollEvent>() == 16);
#[cfg(target_arch = "aarch64")]
const _: () = assert!(align_of::<EpollEvent>() == 8);
#[cfg(target_arch = "aarch64")]
const _: () = assert!(offset_of!(EpollEvent, events) == 0);
#[cfg(target_arch = "aarch64")]
const _: () = assert!(offset_of!(EpollEvent, data) == 8);

const EPOLL_CLOEXEC: c_int = 0x80000;
const EPOLL_CTL_ADD: c_int = 1;
const EPOLL_CTL_DEL: c_int = 2;
const EPOLL_CTL_MOD: c_int = 3;
const EPOLLIN: u32 = 0x001;
const EPOLLERR: u32 = 0x008;
const EPOLLHUP: u32 = 0x010;
const EPOLLRDHUP: u32 = 0x2000;
const EPOLLET: u32 = 0x8000_0000;
const EEXIST: i32 = 17;

/// Event returned by [`Poller::poll`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PollEvent {
    pub token: usize,
    pub readable: bool,
    pub eof: bool,
    pub error: bool,
}

/// Safe RAII wrapper over a Linux `epoll` file descriptor.
pub struct Poller {
    epfd: RawFd,
}

// SAFETY: Linux `epoll` file descriptors are kernel-synchronized for concurrent `epoll_ctl`
// and `epoll_wait` across threads.
unsafe impl Send for Poller {}
// SAFETY: same kernel-synchronized `epoll` fd guarantee as `Send`.
unsafe impl Sync for Poller {}

impl Poller {
    pub fn new() -> Result<Self> {
        // SAFETY: `epoll_create1(EPOLL_CLOEXEC)` takes only flags and returns a fresh fd or -1.
        let epfd = unsafe { epoll_create1(EPOLL_CLOEXEC) };
        if epfd < 0 {
            return Err(Error::Io(format!("epoll_create1: {}", std::io::Error::last_os_error())));
        }
        Ok(Poller { epfd })
    }

    pub fn register_read(&self, fd: RawFd, token: usize) -> Result<()> {
        if fd < 0 {
            return Err(Error::InvalidArgument("negative fd".into()));
        }
        let mut ev = EpollEvent {
            events: EPOLLIN | EPOLLRDHUP | EPOLLET,
            data: token as u64,
        };
        // SAFETY: `self.epfd` is a valid epoll fd, `fd >= 0`, and `ev` is a valid `epoll_event`.
        let r = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_ADD, fd, &raw mut ev) };
        if r == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(EEXIST) {
            // SAFETY: modifying an already-registered fd with a valid `epoll_event`.
            if unsafe { epoll_ctl(self.epfd, EPOLL_CTL_MOD, fd, &raw mut ev) } == 0 {
                return Ok(());
            }
            return Err(Error::Io(format!("epoll_ctl MOD: {}", std::io::Error::last_os_error())));
        }
        Err(Error::Io(format!("epoll_ctl ADD: {err}")))
    }

    pub fn register_tcp_read(&self, stream: &std::net::TcpStream, token: usize) -> std::io::Result<SocketHandle> {
        let fd = stream.as_raw_fd();
        self.register_read(fd, token).map_err(|e| std::io::Error::other(e.to_string()))?;
        Ok(fd)
    }

    pub fn deregister_read(&self, fd: RawFd) {
        if fd < 0 {
            return;
        }
        // SAFETY: Linux 2.6.9+ accepts a null `event` pointer for `EPOLL_CTL_DEL`.
        let _ = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_DEL, fd, core::ptr::null_mut()) };
    }

    pub fn poll(&self, out: &mut Vec<PollEvent>, timeout_ms: Option<u32>) -> Result<usize> {
        out.clear();
        let mut raw = [EpollEvent::default(); 64];
        let timeout: c_int = timeout_ms.map_or(-1, |ms| c_int::try_from(ms).unwrap_or(c_int::MAX));
        // SAFETY: `raw` is a valid 64-element output buffer for `epoll_wait`.
        let n = unsafe { epoll_wait(self.epfd, raw.as_mut_ptr(), 64, timeout) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return Ok(0);
            }
            return Err(Error::Io(format!("epoll_wait: {err}")));
        }
        let count = n as usize;
        for ev in &raw[..count] {
            // Copy fields by value (never take `&ev.data` on packed x86_64 `EpollEvent`).
            let events = ev.events;
            let data = ev.data;
            out.push(PollEvent {
                token: data as usize,
                readable: (events & (EPOLLIN | EPOLLRDHUP | EPOLLHUP)) != 0,
                eof: (events & (EPOLLHUP | EPOLLRDHUP)) != 0,
                error: (events & EPOLLERR) != 0,
            });
        }
        Ok(count)
    }
}

impl Drop for Poller {
    fn drop(&mut self) {
        // SAFETY: `self.epfd` is an owned descriptor created by `epoll_create1`, closed once.
        let _ = unsafe { close(self.epfd) };
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;

    #[test]
    fn clone_file_exclusive_returns_enosys_on_linux() {
        let dir = crate::tmp_path::TmpPath::dir("rustymetal-clone-linux", "work");
        let src_path = dir.join("src.bin");
        std::fs::write(&src_path, b"hello").unwrap();
        let src = File::open(&src_path).unwrap();
        let dir_fd = File::open(&*dir).unwrap();
        let err = clone_file_exclusive(&src, &dir_fd, c"dst.bin").expect_err("expected ENOSYS");
        assert_eq!(err.raw_os_error(), Some(ERRNO_ENOSYS));
    }

    #[test]
    fn epoll_poller_detects_peer_disconnect_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");

        let poller = Poller::new().expect("epoll");
        poller.register_read(server.as_raw_fd(), 42).expect("register");

        let mut events = Vec::new();
        assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

        drop(client);
        let n = poller.poll(&mut events, Some(200)).expect("poll eof");
        assert_eq!(n, 1);
        assert_eq!(events[0].token, 42);
        assert!(events[0].eof, "expected EPOLLHUP/EPOLLRDHUP on peer disconnect");
        poller.deregister_read(server.as_raw_fd());
    }

    #[test]
    fn interrupt_handler_records_the_signal_and_keeps_inherited_ignores() {
        // SAFETY: plain disposition changes of this test process.
        unsafe {
            signal(SIGTERM, SIG_IGN);
            signal(SIGINT, SIG_DFL);
        }
        install_interrupt_handler();
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN));
        assert_eq!(disposition(SIGINT), Some(on_interrupt as extern "C" fn(c_int) as usize));
        clear_interrupt();
        on_interrupt(SIGINT);
        assert!(interrupt_requested());
        assert_eq!(interrupt_signal(), Some(SIGINT));
        assert_eq!(disposition(SIGINT), Some(SIG_DFL));
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN));
        clear_interrupt();
        assert!(!interrupt_requested() && interrupt_signal().is_none());
        request_interrupt();
        assert!(interrupt_requested() && interrupt_signal().is_none());
        assert!(clear_programmatic_interrupt() && !interrupt_requested());
        assert!(!clear_programmatic_interrupt());
        on_interrupt(SIGTERM);
        request_interrupt();
        assert!(!clear_programmatic_interrupt());
        assert_eq!(interrupt_signal(), Some(SIGTERM));
        clear_interrupt();
        // SAFETY: restore default disposition.
        unsafe { signal(SIGTERM, SIG_DFL) };
    }

    #[test]
    fn fstatfs_reports_magic_and_detects_ram_backed_fs() {
        assert!(is_ram_backed_magic(TMPFS_MAGIC));
        assert!(is_ram_backed_magic(RAMFS_MAGIC));
        assert!(!is_ram_backed_magic(0));
        assert!(!is_ram_backed_magic(0xEF53)); // EXT4_SUPER_MAGIC

        let dir = crate::tmp_path::TmpPath::dir("rustymetal-fstatfs-linux", "work");
        let p = dir.join("probe.bin");
        std::fs::write(&p, b"abc").unwrap();
        let f = File::open(&p).unwrap();
        let magic = fs_magic(&f).expect("fstatfs on regular file");
        assert_ne!(magic, 0);
        assert_eq!(is_tmpfs_or_ramfs(&f).unwrap(), is_ram_backed_magic(magic));
    }

    #[test]
    fn set_file_rdahead_reports_unsupported() {
        let dir = crate::tmp_path::TmpPath::dir("rustymetal-frdahead-linux", "work");
        let p = dir.join("probe.bin");
        std::fs::write(&p, b"abc").unwrap();
        let f = File::open(&p).unwrap();
        assert_eq!(set_file_rdahead(&f, false), Err(Error::Unsupported("F_RDAHEAD is macOS-only".into())));
    }
}
