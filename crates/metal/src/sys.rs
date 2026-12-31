//! Small, safe wrappers over macOS system calls: sysctl queries (FP baseline records, page
//! size) and private file mappings (zero-copy safetensors).

use crate::{Error, Result};
pub use crate::sys_process::ProcessGroupChild;
pub use crate::clonefile::clone_file_exclusive;
pub use crate::dir_ops::{
    create_dir_at_private, open_dir_at_nofollow, remove_empty_dir_at, rename_exclusive_at, unlink_at,
};
pub use crate::file_lock::{DARWIN_OPEN_MAX, FileLock, FileLockKind, nofile_limit, raise_nofile_soft_limit};
pub use crate::file_nocache::{set_file_nocache, set_file_rdahead};
pub use crate::fs_ops as fs;
pub use crate::host_scatter as scatter;
pub use crate::fs_ops::{is_nofollow_err, sync_dir, system_directory};
pub use crate::posix_consts::*;
pub use crate::power_thermal::{PowerSource, ThermalState, power_source, thermal_state};
use core::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::{AsRawFd, RawFd};

/// Cross-platform socket handle used by [`Poller`] (`RawFd` on Unix).
pub type SocketHandle = RawFd;

#[link(name = "System")]
unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn signal(sig: c_int, handler: usize) -> usize;
    fn sigaction(sig: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
    fn raise(sig: c_int) -> c_int;
    fn kqueue() -> c_int;
    fn kevent(
        kq: c_int,
        changelist: *const Kevent,
        nchanges: c_int,
        eventlist: *mut Kevent,
        nevents: c_int,
        timeout: *const Timespec,
    ) -> c_int;
    fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn getrlimit(resource: c_int, rlp: *mut RLimit) -> c_int;
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> c_int;
    static mach_task_self_: u32;
    fn task_info(task: u32, flavor: c_int, info: *mut c_void, count: *mut u32) -> c_int;
    fn mach_host_self() -> u32;
    fn mach_port_deallocate(task: u32, name: u32) -> c_int;
    fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
    fn getpid() -> c_int;
    fn proc_listallpids(buffer: *mut c_void, size: c_int) -> c_int;
    fn proc_pidinfo(pid: c_int, flavor: c_int, arg: u64, buffer: *mut c_void, size: c_int) -> c_int;
    fn proc_name(pid: c_int, buffer: *mut c_void, size: u32) -> c_int;
}

/// `struct mach_task_basic_info` (`<mach/task_info.h>`, 4-byte packed).
#[repr(C, packed(4))]
#[derive(Default)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: [i32; 2],
    system_time: [i32; 2],
    policy: i32,
    suspend_count: i32,
}

const MACH_TASK_BASIC_INFO: c_int = 20;

/// This process's current resident set size in bytes (`task_info(MACH_TASK_BASIC_INFO)`), the
/// figure whose maximum `/usr/bin/time -l` reports. `None` if unavailable. Diagnostics.
pub fn resident_size() -> Option<u64> {
    let mut info = MachTaskBasicInfo::default();
    let mut count = (size_of::<MachTaskBasicInfo>() / size_of::<u32>()) as u32;
    // SAFETY: `mach_task_self_` is libSystem's initialised task port for this process; `info`
    // is a valid, writable `mach_task_basic_info` and `count` its size in `natural_t` words.
    let r = unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, (&raw mut info).cast(), &mut count) };
    (r == 0).then_some(info.resident_size)
}

/// The interrupt state in one word, so a signal and a programmatic clear cannot race: `0` none,
/// `-1` a programmatic request, `> 0` the signal that requested it.
static INTERRUPT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
const PROGRAMMATIC: i32 = -1;
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
/// Whether [`install_interrupt_handler`] hooked SIGINT / SIGTERM (not inherited as ignored).
static HOOKED_INT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HOOKED_TERM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn hooked(sig: c_int) -> &'static std::sync::atomic::AtomicBool {
    if sig == SIGINT { &HOOKED_INT } else { &HOOKED_TERM }
}

/// `struct sigaction` of `<sys/signal.h>` (user side): handler, mask, flags.
#[repr(C)]
#[derive(Default)]
struct SigAction {
    handler: usize,
    mask: u32,
    flags: c_int,
}

/// The current disposition of `sig` (`SIG_DFL` 0, `SIG_IGN` 1, or a handler address); `None` if
/// it cannot be read.
fn disposition(sig: c_int) -> Option<usize> {
    let mut old = SigAction::default();
    // SAFETY: a null `act` only reads the current action into `old`, a valid `struct sigaction`.
    let r = unsafe { sigaction(sig, core::ptr::null(), &raw mut old) };
    (r == 0).then_some(old.handler)
}

extern "C" fn on_interrupt(sig: c_int) {
    INTERRUPT.store(sig, std::sync::atomic::Ordering::SeqCst);
    for s in [SIGINT, SIGTERM] {
        // only the signals the installer hooked: one inherited as ignored stays ignored
        if hooked(s).swap(false, std::sync::atomic::Ordering::SeqCst) {
            // SAFETY: `signal` is async-signal-safe; restoring the default action makes a second
            // signal end the process as usual.
            unsafe { signal(s, SIG_DFL) };
        }
    }
}

/// Make the first SIGINT / SIGTERM only set the flag [`interrupt_requested`] reads (an
/// async-signal-safe store) and record which one it was ([`interrupt_signal`]), so a long job can
/// stop between steps and clean up; a second one takes the default action (ends the process). A
/// signal the process inherited as ignored (`SIG_IGN`, e.g. under `nohup`) stays ignored. For
/// command-line tools, not libraries.
pub fn install_interrupt_handler() {
    for s in [SIGINT, SIGTERM] {
        if disposition(s) == Some(SIG_IGN) {
            continue;
        }
        hooked(s).store(true, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: `on_interrupt` is an `extern "C" fn(c_int)` with static lifetime that only does
        // async-signal-safe work (atomic stores and `signal`).
        unsafe { signal(s, on_interrupt as extern "C" fn(c_int) as usize) };
    }
}

/// Whether an interrupt was requested ([`install_interrupt_handler`] or [`request_interrupt`]).
pub fn interrupt_requested() -> bool {
    INTERRUPT.load(std::sync::atomic::Ordering::SeqCst) != 0
}

/// Request an interrupt as the first SIGINT would (tests, programmatic cancellation; no signal
/// is recorded). A recorded signal is kept.
pub fn request_interrupt() {
    let _ = INTERRUPT.compare_exchange(0, PROGRAMMATIC, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
}

/// Forget a requested interrupt (and its signal), e.g. before the next job of a long-lived process.
pub fn clear_interrupt() {
    INTERRUPT.store(0, std::sync::atomic::Ordering::SeqCst);
}

/// Forget a programmatic request only: a signal recorded before, or landing during, the call is
/// kept (a single compare-exchange, so the two cannot interleave). Returns whether one was cleared.
pub fn clear_programmatic_interrupt() -> bool {
    INTERRUPT.compare_exchange(PROGRAMMATIC, 0, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok()
}

/// The signal that requested the interrupt, if one did.
pub fn interrupt_signal() -> Option<i32> {
    Some(INTERRUPT.load(std::sync::atomic::Ordering::SeqCst)).filter(|&s| s > 0)
}

/// After cleaning up, end the process by the signal that interrupted it (default action, then
/// re-raised), so a shell or `make` sees it was killed by that signal. Returns only if no signal
/// was recorded (or raising it did not end the process).
pub fn reraise_interrupt_signal() {
    if let Some(s) = interrupt_signal() {
        // SAFETY: plain calls with a valid signal number; the default action of SIGINT/SIGTERM
        // ends the process.
        unsafe {
            signal(s, SIG_DFL);
            raise(s);
        }
    }
}

/// Register a process-exit callback via `libSystem` `atexit` (used to flush dirty
/// `MTLBinaryArchive` shards from static contexts that never run `Drop`).
pub fn register_atexit(cb: extern "C" fn()) {
    // SAFETY: `cb` is a valid C-ABI function pointer with static lifetime and no arguments.
    let _ = unsafe { atexit(cb) };
}

#[repr(C)]
struct MachTimebaseInfo {
    numer: u32,
    denom: u32,
}

/// The host clock Metal stamps command buffers with (`mach_absolute_time`, as seconds; the
/// clock of `CACurrentMediaTime`), so host events line up with
/// [`crate::CommandBuffer::timestamps`]. Diagnostics.
pub fn host_time() -> f64 {
    let mut tb = MachTimebaseInfo { numer: 0, denom: 0 };
    // SAFETY: `tb` is a valid, writable mach_timebase_info_data_t.
    let ok = unsafe { mach_timebase_info(&raw mut tb) } == 0 && tb.denom != 0;
    // SAFETY: no arguments; reads a monotonic counter.
    let ticks = unsafe { mach_absolute_time() } as f64;
    if ok { ticks * f64::from(tb.numer) / f64::from(tb.denom) * 1e-9 } else { ticks * 1e-9 }
}

// <sys/mman.h> on Darwin
const PROT_READ: c_int = 0x01;
const PROT_WRITE: c_int = 0x02;
const MAP_PRIVATE: c_int = 0x0002;
const MAP_FIXED: c_int = 0x0010;
const MAP_ANON: c_int = 0x1000;
const MADV_WILLNEED: c_int = 3;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

/// Linux `<linux/magic.h>` magic number for `tmpfs` (shared cross-platform constant).
pub const TMPFS_MAGIC: u64 = 0x0102_1994;
/// Linux `<linux/magic.h>` magic number for `ramfs` (shared cross-platform constant).
pub const RAMFS_MAGIC: u64 = 0x8584_58f6;

/// Whether a Linux `statfs::f_type` filesystem magic corresponds to RAM-backed `tmpfs`/`ramfs`.
pub const fn is_ram_backed_magic(magic: u64) -> bool {
    magic == TMPFS_MAGIC || magic == RAMFS_MAGIC
}

/// Fd-based Linux `tmpfs`/`ramfs` detection (always `Ok(false)` on macOS UMA).
pub fn is_tmpfs_or_ramfs(_file: &std::fs::File) -> Result<bool> {
    Ok(false)
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}
const RLIMIT_MEMLOCK: c_int = 6;
const RLIM_INFINITY: u64 = 0x7fff_ffff_ffff_ffff;

/// Soft `RLIMIT_MEMLOCK` in bytes (`None` when unlimited or unavailable).
pub fn rlimit_memlock_bytes() -> Option<u64> {
    let mut rl = RLimit::default();
    // SAFETY: `rl` is a valid writable Darwin `struct rlimit`; `RLIMIT_MEMLOCK` is 6.
    let r = unsafe { getrlimit(RLIMIT_MEMLOCK, &raw mut rl) };
    (r == 0 && rl.rlim_cur != RLIM_INFINITY).then_some(rl.rlim_cur)
}

/// The kernel's VM page size (`hw.pagesize`).
pub fn vm_page_size() -> Option<usize> {
    let mut v: i64 = 0;
    let mut len = size_of::<i64>();
    // SAFETY: `v` is valid for `len` writable bytes; no new value is set.
    let r = unsafe { sysctlbyname(c"hw.pagesize".as_ptr(), (&raw mut v).cast(), &mut len, core::ptr::null_mut(), 0) };
    // hw.pagesize is reported as a 64-bit integer; accept a 32-bit answer too
    match (r, len) {
        (0, 8) => usize::try_from(v).ok(),
        (0, 4) => usize::try_from(v as i32).ok(),
        _ => None,
    }
}

/// The kernel's VM allocation granularity (equal to [`vm_page_size`] on macOS).
pub fn vm_alloc_granularity() -> Option<usize> {
    vm_page_size()
}

/// Physical memory in bytes (`hw.memsize`). `None` if unavailable.
pub fn physical_memory() -> Option<u64> {
    let mut v: u64 = 0;
    let mut len = size_of::<u64>();
    // SAFETY: `v` is valid for `len` writable bytes; no new value is set.
    let r = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut v).cast(), &mut len, core::ptr::null_mut(), 0) };
    (r == 0 && len == size_of::<u64>() && v > 0).then_some(v)
}

/// Integer sysctl (`iogpu.wired_limit_mb`, `hw.pagesize`, ...): 4- or 8-byte answer, `None` on
/// failure/negative. `0` is returned as-is: callers must treat it per key (e.g. wired limit 0 =
/// kernel default, not 0 MiB).
pub fn sysctl_u64(name: &CStr) -> Option<u64> {
    let mut buf = [0u8; 8];
    let mut len = buf.len();
    // SAFETY: `buf` is valid for `len` writable bytes; no new value is set.
    let r = unsafe { sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, core::ptr::null_mut(), 0) };
    match (r, len) {
        (0, 8) => Some(u64::from_ne_bytes(buf)),
        (0, 4) => u64::try_from(i32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]])).ok(),
        _ => None,
    }
}

/// `struct vm_statistics64` (`<mach/vm_statistics.h>`, rev6: 416 bytes, 8-byte aligned).
/// `counters` = zero_fill_count..purges; `vm_rev1` = decompressions..swapouts; `tail` =
/// total_uncompressed_pages_in_compressor..phantom_ghosts_added (rev1-rev5, all `uint64_t`).
#[repr(C, align(8))]
#[derive(Default, Copy, Clone)]
struct VmStatistics64 {
    free_count: u32, active_count: u32, inactive_count: u32, wire_count: u32, counters: [u64; 9],
    purgeable_count: u32, speculative_count: u32, vm_rev1: [u64; 4],
    compressor_page_count: u32, throttled_count: u32, external_page_count: u32, internal_page_count: u32,
    tail: [u64; 32], tail_more: [u64; 2],
}
const _: () = assert!(size_of::<VmStatistics64>() == 416);
const HOST_VM_INFO64: c_int = 4;

/// Host VM page accounting in bytes, from Mach `host_statistics64(HOST_VM_INFO64)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmStats {
    pub file_backed_bytes: u64,
    pub page_size: u64,
    pub free_bytes: u64, pub inactive_bytes: u64, pub speculative_bytes: u64, pub purgeable_bytes: u64,
    pub active_bytes: u64, pub wired_bytes: u64, pub compressor_bytes: u64,
}

impl VmStats {
    /// Reclaimable bytes: free + inactive + speculative + purgeable.
    pub fn available_bytes(&self) -> u64 {
        [self.free_bytes, self.inactive_bytes, self.speculative_bytes, self.purgeable_bytes].into_iter().fold(0u64, u64::saturating_add)
    }
}

/// Current host VM statistics. `None` if the page size or `host_statistics64` is unavailable.
pub fn vm_statistics() -> Option<VmStats> {
    let page = u64::try_from(vm_page_size()?).ok().filter(|&p| p > 0)?;
    let mut info = VmStatistics64::default();
    let mut count = (size_of::<VmStatistics64>() / size_of::<u32>()) as u32;
    // SAFETY: `mach_host_self()` returns a send right this process owns; `info` is a valid
    // writable `vm_statistics64` and `count` its size in `integer_t` words. The port right is
    // released immediately with `mach_port_deallocate`.
    let ok = unsafe {
        let host = mach_host_self();
        let r = host_statistics64(host, HOST_VM_INFO64, (&raw mut info).cast(), &mut count);
        let _ = mach_port_deallocate(mach_task_self_, host);
        r == 0
    };
    if !ok { return None; }
    let bytes = |pages: u32| u64::from(pages).saturating_mul(page);
    Some(VmStats {
        page_size: page,
        file_backed_bytes: bytes(info.external_page_count),
        free_bytes: bytes(info.free_count), inactive_bytes: bytes(info.inactive_count),
        speculative_bytes: bytes(info.speculative_count), purgeable_bytes: bytes(info.purgeable_count),
        active_bytes: bytes(info.active_count), wired_bytes: bytes(info.wire_count),
        compressor_bytes: bytes(info.compressor_page_count),
    })
}

/// `struct proc_taskinfo` (`<sys/proc_info.h>`, 96 bytes; `PROC_PIDTASKINFO` = 4).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProcTaskInfo {
    pti_virtual_size: u64, pti_resident_size: u64, pti_total_user: u64, pti_total_system: u64,
    pti_threads_user: u64, pti_threads_system: u64,
    pti_policy: i32, pti_faults: i32, pti_pageins: i32, pti_cow_faults: i32, pti_messages_sent: i32,
    pti_messages_received: i32, pti_syscalls_mach: i32, pti_syscalls_unix: i32, pti_csw: i32,
    pti_threadnum: i32, pti_numrunning: i32, pti_priority: i32,
}
const _: () = assert!(size_of::<ProcTaskInfo>() == 96);
const PROC_PIDTASKINFO: c_int = 4;

/// One host process reported by [`peer_memory_hogs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerProc { pub pid: i32, pub name: String, pub rss_bytes: u64 }

/// Outcome of [`peer_memory_hogs`]: the matching processes, or `Restricted` when the kernel
/// refuses the process listing with `EPERM` (e.g. a sandbox) — fail-open, non-fatal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerProbe { Ok(Vec<PeerProc>), Restricted }

const MAX_PIDS: usize = 4096;
const GPU_HEAVY_NAMES: &[&str] = &[
    "llama-server", "llama-cli", "llama_runner", "ollama", "mlx_lm", "lmstudio", "vllm", "rustymetal", "python3"];

fn is_eperm() -> bool {
    std::io::Error::last_os_error().raw_os_error() == Some(1) // EPERM
}

fn proc_display_name(pid: c_int) -> String {
    let mut buf = [0u8; 128];
    // SAFETY: `buf` is valid for 128 writable bytes; libproc writes a NUL-terminated name.
    let n = unsafe { proc_name(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if n <= 0 { return String::new(); }
    let len = (n as usize).min(buf.len());
    let end = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Other processes with resident memory >= `min_rss_bytes` or a known GPU/runtime name
/// (`GPU_HEAVY_NAMES`), excluding self, sorted by `(name, pid)`. `Restricted` when every query is
/// refused with `EPERM` (fail-open). Never panics.
pub fn peer_memory_hogs(min_rss_bytes: u64) -> PeerProbe {
    let mut pids = vec![0i32; MAX_PIDS];
    let bytes = (pids.len() * size_of::<i32>()) as c_int;
    // SAFETY: `pids` is a valid writable buffer of `bytes` bytes.
    let n = unsafe { proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
    if n < 0 {
        return if is_eperm() { PeerProbe::Restricted } else { PeerProbe::Ok(Vec::new()) };
    }
    pids.truncate((n as usize).min(pids.len()));
    // SAFETY: no arguments; returns this process's pid.
    let self_pid = unsafe { getpid() };
    let (mut out, mut inspected, mut refused) = (Vec::new(), 0usize, false);
    for pid in pids {
        if pid <= 0 || pid == self_pid {
            continue;
        }
        let mut ti = ProcTaskInfo::default();
        // SAFETY: `ti` is a valid writable `proc_taskinfo` of 96 bytes (PROC_PIDTASKINFO_SIZE).
        let got = unsafe { proc_pidinfo(pid, PROC_PIDTASKINFO, 0, (&raw mut ti).cast(), size_of::<ProcTaskInfo>() as c_int) };
        if got as usize != size_of::<ProcTaskInfo>() {
            refused |= got <= 0 && is_eperm();
            continue;
        }
        inspected += 1;
        let name = proc_display_name(pid);
        let lower = name.to_ascii_lowercase();
        let known = GPU_HEAVY_NAMES.iter().any(|k| lower.contains(k));
        if known || ti.pti_resident_size >= min_rss_bytes {
            out.push(PeerProc { pid, name, rss_bytes: ti.pti_resident_size });
        }
    }
    if inspected == 0 && refused { return PeerProbe::Restricted; }
    out.sort_by(|a, b| (a.name.as_str(), a.pid).cmp(&(b.name.as_str(), b.pid)));
    PeerProbe::Ok(out)
}

/// `mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, offset)`. `offset` is a
/// page-aligned file offset (Darwin rejects any other). The caller owns the returned
/// mapping and must release it with [`unmap`] using the same `len`.
pub(crate) fn map_private(file: &std::fs::File, len: usize, offset: i64) -> Result<*mut u8> {
    // SAFETY: a fresh mapping at a kernel-chosen address (aliases nothing we own); `fd` is
    // open for the duration of the call (the mapping holds its own file reference).
    // `offset` is a multiple of the VM page, checked by the caller, so the kernel accepts it.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE, file.as_raw_fd(), offset) };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

/// `mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)`: zero-filled
/// anonymous memory, returned to the system by [`unmap`] (never kept in a malloc free cache).
/// `None` if the kernel refuses (e.g. an impossible size).
pub(crate) fn map_anon(len: usize) -> Option<*mut u8> {
    // SAFETY: a fresh anonymous mapping at a kernel-chosen address; aliases nothing we own.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
    (p != MAP_FAILED && !p.is_null()).then_some(p.cast())
}

/// [`map_anon`] whose start is a multiple of `align` (a power of two and a multiple of the VM
/// page): the kernel's address when it is aligned (always when `align` is the VM page, e.g.
/// 16 KiB on Apple silicon), else [`map_anon_over`]. Released with [`unmap`]`(ptr, len)`.
pub(crate) fn map_anon_aligned(len: usize, align: usize) -> Option<*mut u8> {
    let p = map_anon(len)?;
    if (p as usize).is_multiple_of(align) {
        return Some(p);
    }
    unmap_anon(p, len);
    map_anon_over(len, align)
}

/// Map `len + align` anonymous bytes and unmap the unaligned head and the tail, leaving `len`
/// bytes that start at a multiple of `align` (for a VM page smaller than `align`, e.g. 4 KiB
/// pages: an Intel Mac or Rosetta). Head and tail are whole VM pages (`align` and the mapping's
/// start are multiples of the page). Released with [`unmap_anon`]`(ptr, len)`.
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

/// `mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0)`: hardware write-protected read-only file
/// mapping (never passed to Metal as a writable buffer). Released with [`unmap`].
pub(crate) fn map_readonly(file: &std::fs::File, len: usize) -> Result<*const u8> {
    // SAFETY: fresh PROT_READ mapping at a kernel-chosen address; `fd` is open during the call.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("readonly mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

/// Advisory asynchronous kernel page-in hint (`madvise(..., MADV_WILLNEED)`) for `[off, off + len)`
/// inside a live `[ptr, ptr + map_len)` mapping. Out-of-range spans are clamped safely.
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
    // SAFETY: `[aligned_off, aligned_end)` is page-aligned and strictly within `[0, map_len)` of
    // the caller's live `mmap` allocation; `MADV_WILLNEED` is a non-mutating advisory VM hint.
    let _ = unsafe { madvise(ptr.add(aligned_off) as *mut c_void, aligned_end - aligned_off, MADV_WILLNEED) };
}

/// Drop this process's resident pages of `[off, off + len)` (rounded outward to whole pages,
/// clamped to `[0, map_len)`) of a live read-only file mapping created by [`map_readonly`], by
/// mapping the same file range over it again (`mmap(MAP_FIXED)`, `PROT_READ`, `MAP_PRIVATE`).
/// The bytes are unchanged (the file's own pages, read again on the next access); only the
/// resident set shrinks. Darwin's `madvise(MADV_DONTNEED | MADV_FREE)`, `posix_madvise` and
/// `msync(MS_INVALIDATE)` leave a file mapping's pages resident, so a remap is the only call that
/// does this. Returns the number of bytes remapped (0 on failure, where the kernel keeps the old
/// mapping in place).
pub(crate) fn release_readonly(ptr: *const u8, map_len: usize, page_size: usize, file: &std::fs::File, off: usize, len: usize) -> usize {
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
    // SAFETY: `[aligned_off, aligned_end)` is page-aligned and within the caller's live
    // `PROT_READ, MAP_PRIVATE` mapping of `file` from offset 0, which no CPU or GPU path ever
    // writes, so it holds exactly the file's bytes. `MAP_FIXED` replaces that range atomically
    // (under the VM map lock) with a fresh read-only mapping of the same file bytes at the same
    // file offset, so any `&[u8]` borrowed into it keeps reading identical bytes; on failure
    // Darwin restores the previous mapping.
    let p = unsafe {
        mmap(ptr.add(aligned_off) as *mut c_void, span, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.as_raw_fd(), file_off)
    };
    if p == MAP_FAILED || p as *const u8 != ptr.wrapping_add(aligned_off) { 0 } else { span }
}

/// Mark a live page-aligned mapping hardware read-only (`mprotect(ptr, len, PROT_READ)`).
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

/// Release an anonymous mapping created by [`map_anon`] (or part of one). Never panics.
pub(crate) fn unmap_anon(ptr: *mut u8, len: usize) {
    // SAFETY: (ptr, len) is a live mapping from `map_anon`, released once.
    let _ = unsafe { munmap(ptr.cast(), len) };
}

/// Release a file mapping created by [`map_private`] or [`map_readonly`]. Never panics.
pub(crate) fn unmap_file(ptr: *mut u8, len: usize) {
    // SAFETY: (ptr, len) is a live mapping from `map_private` / `map_readonly`, released once.
    let _ = unsafe { munmap(ptr.cast(), len) };
}

/// String-valued sysctl (e.g. `kern.osproductversion`). `None` if unavailable.
pub fn sysctl_string(name: &CStr) -> Option<String> {
    let mut len = 0usize;
    // SAFETY: size query: `oldp` null, `oldlenp` valid; no new value is set.
    if unsafe { sysctlbyname(name.as_ptr(), core::ptr::null_mut(), &mut len, core::ptr::null_mut(), 0) } != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is valid for `len` writable bytes and `len` reports its size.
    if unsafe { sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, core::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

// ---------------------------------------------------------------------------------------
// Safe Darwin `kqueue` event poller (zero external crates; FFI confined to `crates/metal`)

#[repr(C)]
#[derive(Copy, Clone)]
struct Kevent {
    ident: usize,
    filter: i16,
    flags: u16,
    fflags: u32,
    data: isize,
    udata: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

const EVFILT_READ: i16 = -1;
const EV_ADD: u16 = 0x0001;
const EV_DELETE: u16 = 0x0002;
const EV_CLEAR: u16 = 0x0020;
const EV_ERROR: u16 = 0x4000;
const EV_EOF: u16 = 0x8000;

/// Event returned by [`Poller::poll`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PollEvent {
    pub token: usize,
    pub readable: bool,
    pub eof: bool,
    pub error: bool,
}

/// Safe RAII wrapper over a macOS `kqueue` file descriptor.
pub struct Poller {
    kq: RawFd,
}

// SAFETY: `kqueue` descriptors are kernel-synchronized for concurrent `kevent` registration and
// polling from separate threads on Darwin.
unsafe impl Send for Poller {}
// SAFETY: same kernel-synchronized `kqueue` descriptor guarantee as `Send`.
unsafe impl Sync for Poller {}

impl Poller {
    /// Create a new Darwin `kqueue` poller.
    pub fn new() -> Result<Self> {
        // SAFETY: `kqueue()` takes no arguments and returns a fresh fd or -1.
        let kq = unsafe { kqueue() };
        if kq < 0 {
            return Err(Error::Io(format!("kqueue: {}", std::io::Error::last_os_error())));
        }
        Ok(Poller { kq })
    }

    /// Register `fd` for edge-triggered read / peer-disconnect (`EVFILT_READ | EV_CLEAR`) events.
    pub fn register_read(&self, fd: RawFd, token: usize) -> Result<()> {
        let ev = Kevent {
            ident: usize::try_from(fd).map_err(|_| Error::InvalidArgument("negative fd".into()))?,
            filter: EVFILT_READ,
            flags: EV_ADD | EV_CLEAR,
            fflags: 0,
            data: 0,
            udata: token as *mut c_void,
        };
        loop {
            // SAFETY: `ev` is a valid single-element changelist; eventlist is null with 0 len.
            let r = unsafe { kevent(self.kq, &ev, 1, core::ptr::null_mut(), 0, core::ptr::null()) };
            if r >= 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(Error::Io(format!("kevent register_read: {err}")));
        }
    }

    /// Register `stream` for edge-triggered read / peer-disconnect events, returning its [`SocketHandle`].
    pub fn register_tcp_read(&self, stream: &std::net::TcpStream, token: usize) -> std::io::Result<SocketHandle> {
        let fd = stream.as_raw_fd();
        self.register_read(fd, token).map_err(|e| std::io::Error::other(e.to_string()))?;
        Ok(fd)
    }

    /// Remove `fd` from the poller (ignores `ENOENT` if the fd was already closed/removed).
    pub fn deregister_read(&self, fd: RawFd) {
        let Ok(ident) = usize::try_from(fd) else {
            return;
        };
        let ev = Kevent {
            ident,
            filter: EVFILT_READ,
            flags: EV_DELETE,
            fflags: 0,
            data: 0,
            udata: core::ptr::null_mut(),
        };
        loop {
            // SAFETY: `ev` is a valid single-element changelist; eventlist is null with 0 len.
            let r = unsafe { kevent(self.kq, &ev, 1, core::ptr::null_mut(), 0, core::ptr::null()) };
            if r >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    /// Wait up to `timeout_ms` (`None` = block indefinitely) for ready events, replacing `out`.
    pub fn poll(&self, out: &mut Vec<PollEvent>, timeout_ms: Option<u32>) -> Result<usize> {
        out.clear();
        let mut raw = [Kevent {
            ident: 0,
            filter: 0,
            flags: 0,
            fflags: 0,
            data: 0,
            udata: core::ptr::null_mut(),
        }; 64];
        let ts = timeout_ms.map(|ms| Timespec {
            tv_sec: i64::from(ms / 1000),
            tv_nsec: i64::from(ms % 1000) * 1_000_000,
        });
        let ts_ptr = ts.as_ref().map_or(core::ptr::null(), |t| &raw const *t);
        // SAFETY: `raw` is a valid 64-element output buffer; `ts_ptr` is either null or valid.
        let n = unsafe { kevent(self.kq, core::ptr::null(), 0, raw.as_mut_ptr(), 64, ts_ptr) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return Ok(0);
            }
            return Err(Error::Io(format!("kevent poll: {err}")));
        }
        let count = n as usize;
        for ev in &raw[..count] {
            out.push(PollEvent {
                token: ev.udata as usize,
                readable: ev.filter == EVFILT_READ,
                eof: (ev.flags & EV_EOF) != 0,
                error: (ev.flags & EV_ERROR) != 0,
            });
        }
        Ok(count)
    }
}

impl Drop for Poller {
    fn drop(&mut self) {
        // SAFETY: `self.kq` is an owned descriptor created by `kqueue()`, closed once in `Drop`.
        let _ = unsafe { close(self.kq) };
    }
}

#[cfg(test)]
#[path = "sys_tests.rs"]
mod tests;
