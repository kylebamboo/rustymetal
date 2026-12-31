//! Zero-dependency Windows (`x86_64-pc-windows-msvc`) system wrappers.
//!
//! Mirrors [`crate::sys`] (`VirtualAlloc`/`VirtualFree`, `CreateFileMappingW`/`MapViewOfFile`,
//! `SetConsoleCtrlHandler`, `WSAPoll` [`Poller`], `LockFileEx` [`FileLock`], `dir_ops`, and
//! hardened Win32 filesystem primitives) linking only `kernel32` and `ws2_32`.
//! Zero `c_long`/`c_ulong` types; all Win32 calls use `unsafe extern "system"`.

#[path = "sys_windows_fs.rs"]
mod win_fs;

pub use crate::sys_process::ProcessGroupChild;
pub use crate::fs_ops as fs;
pub use crate::host_scatter as scatter;
pub use crate::fs_ops::{is_nofollow_err, sync_dir, system_directory};
pub use win_fs::{
    FileLock, FileLockKind, create_dir_at_private, nofile_limit, open_dir_at_nofollow,
    remove_empty_dir_at, rename_exclusive_at, unlink_at,
};
pub(crate) use win_fs::{
    ensure_writable_windows, file_id_windows, file_stamp_windows, open_nofollow_windows,
    open_read_disk_windows, path_file_id_follow_windows, path_file_id_nofollow_windows,
    path_file_stamp_windows, reopen_for_positional_io_windows, sync_dir_handle_windows,
    sync_dir_windows,
};

use crate::win32_abi::{
    CTRL_BREAK_EVENT, CTRL_C_EVENT, FILE_MAP_COPY, FILE_MAP_READ, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, MemoryStatusEx, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, POLLERR, POLLHUP,
    POLLNVAL, POLLRDNORM, ProcessMemoryCountersEx, SystemInfo, WsaPollFd,
};
use crate::{Error, Result};
use core::ffi::{CStr, c_int, c_void};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::net::TcpStream;
use std::os::windows::io::{AsRawHandle, AsRawSocket, RawSocket};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Cross-platform socket handle used by [`Poller`] (`RawSocket` on Windows).
pub type SocketHandle = RawSocket;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;
    fn CreateFileMappingW(
        h_file: *mut c_void,
        lp_file_mapping_attributes: *mut c_void,
        fl_protect: u32,
        dw_maximum_size_high: u32,
        dw_maximum_size_low: u32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        h_file_mapping_object: *mut c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn SetConsoleCtrlHandler(
        handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
        add: i32,
    ) -> i32;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        ppsmem_counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
    fn GetSystemDirectoryW(lp_buffer: *mut u16, u_size: u32) -> u32;
}

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSAPoll(fd_array: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
    fn WSAGetLastError() -> i32;
}

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
}

// ---------------------------------------------------------------------------------------
// VM, memory introspection, and platform stubs

pub const TMPFS_MAGIC: u64 = 0x0102_1994;
pub const RAMFS_MAGIC: u64 = 0x8584_58f6;

pub const fn is_ram_backed_magic(magic: u64) -> bool {
    magic == TMPFS_MAGIC || magic == RAMFS_MAGIC
}

pub fn is_tmpfs_or_ramfs(_file: &File) -> Result<bool> {
    Ok(false)
}

pub fn rlimit_memlock_bytes() -> Option<u64> {
    None
}

pub fn clone_file_exclusive(_src: &File, _dst_dir: &File, _dst_name: &CStr) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "clone_file_exclusive is unsupported on Windows",
    ))
}

pub fn set_file_nocache(_file: &File, _enable: bool) -> Result<()> {
    Err(Error::Unsupported("F_NOCACHE is macOS-only".into()))
}

pub fn set_file_rdahead(_file: &File, _enable: bool) -> Result<()> {
    Err(Error::Unsupported("F_RDAHEAD is macOS-only".into()))
}

fn system_info() -> SystemInfo {
    let mut info = SystemInfo::default();
    // SAFETY: `info` is a valid 48-byte writable `SYSTEM_INFO`.
    unsafe { GetSystemInfo(&raw mut info) };
    info
}

pub fn vm_page_size() -> Option<usize> {
    let p = system_info().dw_page_size as usize;
    (p > 0).then_some(p)
}

pub fn vm_alloc_granularity() -> Option<usize> {
    let g = system_info().dw_allocation_granularity as usize;
    (g > 0).then_some(g)
}

/// Query the absolute Windows system directory (`System32`) via `GetSystemDirectoryW`.
pub(crate) fn system_directory_windows() -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    let mut cap = 260u32;
    let mut buf = vec![0u16; cap as usize];
    loop {
        // SAFETY: `buf` holds `cap` writable UTF-16 code units for `GetSystemDirectoryW`.
        let n = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), cap) };
        if n == 0 {
            return None;
        }
        if n < cap {
            let p = std::path::PathBuf::from(std::ffi::OsString::from_wide(&buf[..n as usize]));
            return p.is_absolute().then_some(p);
        }
        cap = n.saturating_add(1);
        buf.resize(cap as usize, 0);
    }
}

pub fn physical_memory() -> Option<u64> {
    let mut ms = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        ..MemoryStatusEx::default()
    };
    // SAFETY: `ms` is a valid 64-byte writable `MEMORYSTATUSEX` with `dw_length == 64`.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut ms) };
    (ok != 0 && ms.ull_total_phys > 0).then_some(ms.ull_total_phys)
}

pub fn resident_size() -> Option<u64> {
    let mut pmc = ProcessMemoryCountersEx {
        cb: size_of::<ProcessMemoryCountersEx>() as u32,
        ..ProcessMemoryCountersEx::default()
    };
    // SAFETY: `GetCurrentProcess()` returns the current process pseudo-handle; `pmc` is valid 80 bytes.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &raw mut pmc,
            size_of::<ProcessMemoryCountersEx>() as u32,
        )
    };
    (ok != 0).then_some(pmc.working_set_size as u64)
}

pub fn sysctl_u64(_name: &CStr) -> Option<u64> {
    None
}

pub fn sysctl_string(_name: &CStr) -> Option<String> {
    None
}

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

pub fn thermal_state() -> Option<ThermalState> {
    None
}

pub fn power_source() -> Option<PowerSource> {
    None
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerProc {
    pub pid: i32,
    pub name: String,
    pub rss_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerProbe {
    Ok(Vec<PeerProc>),
    Restricted,
}

pub fn peer_memory_hogs(_min_rss_bytes: u64) -> PeerProbe {
    PeerProbe::Ok(Vec::new())
}

// ---------------------------------------------------------------------------------------
// Win32 VM mappings (`VirtualAlloc`/`VirtualFree` & `CreateFileMappingW`/`MapViewOfFile`)

pub(crate) fn map_private(file: &File, view_len: usize, offset: i64) -> Result<*mut u8> {
    let off = u64::try_from(offset)
        .map_err(|_| Error::InvalidArgument(format!("negative map offset {offset}")))?;
    // SAFETY: `file.as_raw_handle()` is live; creates an unnamed copy-on-write mapping object.
    let h_map = unsafe {
        CreateFileMappingW(
            file.as_raw_handle(),
            core::ptr::null_mut(),
            PAGE_WRITECOPY,
            0,
            0,
            core::ptr::null(),
        )
    };
    if h_map.is_null() {
        return Err(Error::Io(format!(
            "CreateFileMappingW(PAGE_WRITECOPY): {}",
            io::Error::last_os_error()
        )));
    }
    let off_hi = (off >> 32) as u32;
    let off_lo = off as u32;
    // SAFETY: `h_map` is a valid mapping handle; caller aligned `off` to `dwAllocationGranularity`
    // and bounded `off + view_len <= file_len`.
    let view = unsafe { MapViewOfFile(h_map, FILE_MAP_COPY, off_hi, off_lo, view_len) };
    let map_err = if view.is_null() { Some(io::Error::last_os_error()) } else { None };
    // SAFETY: Section handle can be closed immediately; the mapped view retains the kernel section.
    let _ = unsafe { CloseHandle(h_map) };
    if let Some(err) = map_err {
        return Err(Error::Io(format!("MapViewOfFile(FILE_MAP_COPY, {view_len} bytes): {err}")));
    }
    Ok(view.cast::<u8>())
}

pub(crate) fn map_readonly(file: &File, view_len: usize) -> Result<*const u8> {
    // SAFETY: `file.as_raw_handle()` is live; creates an unnamed read-only file mapping object.
    let h_map = unsafe {
        CreateFileMappingW(
            file.as_raw_handle(),
            core::ptr::null_mut(),
            PAGE_READONLY,
            0,
            0,
            core::ptr::null(),
        )
    };
    if h_map.is_null() {
        return Err(Error::Io(format!(
            "CreateFileMappingW(PAGE_READONLY): {}",
            io::Error::last_os_error()
        )));
    }
    // SAFETY: `h_map` is a valid mapping handle; `view_len <= file_len` verified by caller.
    let view = unsafe { MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, view_len) };
    let map_err = if view.is_null() { Some(io::Error::last_os_error()) } else { None };
    // SAFETY: Section handle is closed immediately after mapping the view.
    let _ = unsafe { CloseHandle(h_map) };
    if let Some(err) = map_err {
        return Err(Error::Io(format!("MapViewOfFile(FILE_MAP_READ, {view_len} bytes): {err}")));
    }
    Ok(view.cast::<u8>())
}

pub(crate) fn map_anon(len: usize) -> Option<*mut u8> {
    // SAFETY: allocates fresh zero-initialized committed virtual memory from the OS.
    let p = unsafe { VirtualAlloc(core::ptr::null_mut(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    (!p.is_null()).then_some(p.cast::<u8>())
}

pub(crate) fn map_anon_aligned(len: usize, align: usize) -> Option<*mut u8> {
    let p = map_anon(len)?;
    if (p as usize).is_multiple_of(align) {
        return Some(p);
    }
    unmap_anon(p, len);
    None
}

pub(crate) fn advise_willneed(_ptr: *const u8, _map_len: usize, _page_size: usize, _off: usize, _len: usize) {}

pub(crate) fn release_readonly(
    _ptr: *const u8,
    _map_len: usize,
    _page_size: usize,
    _file: &File,
    _off: usize,
    _len: usize,
) -> usize {
    0
}

pub(crate) fn protect_read_only(ptr: *mut u8, len: usize) -> Result<()> {
    let mut old_protect: u32 = 0;
    // SAFETY: `(ptr, len)` is an owned live virtual allocation; restricting to `PAGE_READONLY`
    // preserves all bytes and hardware-enforces immutability.
    let ok = unsafe { VirtualProtect(ptr.cast(), len, PAGE_READONLY, &raw mut old_protect) };
    if ok == 0 {
        return Err(Error::Io(format!(
            "VirtualProtect(PAGE_READONLY) of {len} bytes: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(())
}

pub(crate) fn unmap_anon(ptr: *mut u8, _len: usize) {
    // SAFETY: `ptr` was returned by `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`;
    // `MEM_RELEASE` strictly requires `dwSize == 0`.
    let _ = unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
}

pub(crate) fn unmap_file(ptr: *mut u8, _len: usize) {
    // SAFETY: `ptr` was returned by `MapViewOfFile` and is unmapped once.
    let _ = unsafe { UnmapViewOfFile(ptr.cast()) };
}

// ---------------------------------------------------------------------------------------
// Console Ctrl-C interrupt handler & monotonic host_time

static INTERRUPT: AtomicI32 = AtomicI32::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);
const PROGRAMMATIC: i32 = -1;
const SIGINT_CODE: i32 = 2;
const SIGTERM_CODE: i32 = 15;

unsafe extern "system" fn console_ctrl_handler(ctrl_type: u32) -> i32 {
    let sig = if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
        SIGINT_CODE
    } else {
        SIGTERM_CODE
    };
    INTERRUPT.store(sig, Ordering::SeqCst);
    if HOOKED.swap(false, Ordering::SeqCst) {
        // SAFETY: unhooking our static handler on first Ctrl-C lets a second Ctrl-C terminate.
        let _ = unsafe { SetConsoleCtrlHandler(Some(console_ctrl_handler), 0) };
    }
    1
}

pub fn install_interrupt_handler() {
    if !HOOKED.swap(true, Ordering::SeqCst) {
        // SAFETY: `console_ctrl_handler` is a valid static `extern "system"` callback.
        if unsafe { SetConsoleCtrlHandler(Some(console_ctrl_handler), 1) } == 0 {
            HOOKED.store(false, Ordering::SeqCst);
        }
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
        std::process::exit(128 + s);
    }
}

pub fn register_atexit(cb: extern "C" fn()) {
    // SAFETY: `cb` is a valid C-ABI function pointer with static lifetime.
    let _ = unsafe { atexit(cb) };
}

pub fn host_time() -> f64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

// ---------------------------------------------------------------------------------------
// Safe Winsock2 `WSAPoll` event poller

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PollEvent {
    pub token: usize,
    pub readable: bool,
    pub eof: bool,
    pub error: bool,
}

pub struct Poller {
    sockets: Mutex<Vec<(SocketHandle, usize)>>,
}

impl Poller {
    pub fn new() -> Result<Self> {
        Ok(Self { sockets: Mutex::new(Vec::new()) })
    }

    pub fn register_tcp_read(&self, stream: &TcpStream, token: usize) -> io::Result<SocketHandle> {
        let sock = stream.as_raw_socket();
        let mut guard = self
            .sockets
            .lock()
            .map_err(|_| io::Error::other("poller mutex poisoned"))?;
        if let Some(entry) = guard.iter_mut().find(|(s, _)| *s == sock) {
            entry.1 = token;
        } else {
            guard.push((sock, token));
        }
        Ok(sock)
    }

    pub fn deregister_read(&self, sock: SocketHandle) {
        if let Ok(mut guard) = self.sockets.lock() {
            guard.retain(|(s, _)| *s != sock);
        }
    }

    pub fn poll(&self, out: &mut Vec<PollEvent>, timeout_ms: Option<u32>) -> Result<usize> {
        out.clear();
        let snapshot: Vec<(SocketHandle, usize)> = self
            .sockets
            .lock()
            .map_err(|_| Error::Internal("poller mutex poisoned".into()))?
            .clone();
        if snapshot.is_empty() {
            let sleep_ms = u64::from(timeout_ms.unwrap_or(25).min(25));
            if sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
            return Ok(0);
        }
        let mut fds: Vec<WsaPollFd> = snapshot
            .iter()
            .map(|&(sock, _)| WsaPollFd {
                fd: sock as usize,
                events: POLLRDNORM,
                revents: 0,
            })
            .collect();
        let count = u32::try_from(fds.len())
            .map_err(|_| Error::InvalidArgument("too many sockets registered in Poller".into()))?;
        let timeout: i32 = timeout_ms.map_or(-1, |ms| i32::try_from(ms).unwrap_or(i32::MAX));
        // SAFETY: `fds` is a valid mutable slice of `count` `WSAPOLLFD` entries.
        let n = unsafe { WSAPoll(fds.as_mut_ptr(), count, timeout) };
        if n < 0 {
            // SAFETY: reads Winsock thread-local error immediately after `WSAPoll`.
            let wsa_err = unsafe { WSAGetLastError() };
            return Err(Error::Io(format!("WSAPoll failed with WSA error {wsa_err}")));
        }
        for (pfd, &(_, token)) in fds.iter().zip(snapshot.iter()) {
            let rev = pfd.revents;
            if rev == 0 {
                continue;
            }
            out.push(PollEvent {
                token,
                readable: (rev & (POLLRDNORM | POLLHUP)) != 0,
                eof: (rev & POLLHUP) != 0,
                error: (rev & (POLLERR | POLLNVAL)) != 0,
            });
        }
        Ok(out.len())
    }
}

#[cfg(test)]
#[path = "sys_windows_tests.rs"]
mod tests;
