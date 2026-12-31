//! Zero-dependency Windows (`x86_64-pc-windows-msvc`) host memory, process-rusage, and
//! verified-termination wrappers.
//!
//! Mirrors [`crate::host`] on Windows using `GlobalMemoryStatusEx`, `K32GetProcessMemoryInfo`,
//! `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`, `GetProcessTimes`,
//! `QueryFullProcessImageNameW`, `GetExitCodeProcess`, and `TerminateProcess`.

use crate::win32_abi::{
    ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, FileTime, MemoryStatusEx,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE, ProcessMemoryCountersEx, STILL_ACTIVE,
    compute_windows_swap, image_path_basename, windows_proc_name_matches,
};
use core::ffi::c_void;
pub use crate::cuda::caps as probe;
pub use crate::diag_hook;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut c_void;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn GetProcessTimes(
        h_process: *mut c_void,
        lp_creation_time: *mut FileTime,
        lp_exit_time: *mut FileTime,
        lp_kernel_time: *mut FileTime,
        lp_user_time: *mut FileTime,
    ) -> i32;
    fn QueryFullProcessImageNameW(
        h_process: *mut c_void,
        dw_flags: u32,
        lp_exe_name: *mut u16,
        lpdw_size: *mut u32,
    ) -> i32;
    fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
    fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
    fn GetLastError() -> u32;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        ppsmem_counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
}

/// Host swap usage in bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SwapUsage {
    pub total_bytes: u64,
    pub avail_bytes: u64,
    pub used_bytes: u64,
    pub page_size: u32,
    pub encrypted: bool,
}

/// Current process physical memory footprint.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaskVmFootprint {
    pub phys_footprint: u64,
    pub peak_phys_footprint: Option<u64>,
    pub decompressions: Option<u32>,
    pub swapins: Option<u64>,
}

/// Resource usage snapshot for a single process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PidRusage {
    pub resident_size: u64,
    pub phys_footprint: u64,
    pub peak_phys_footprint: Option<u64>,
    pub start_abstime: u64,
}

/// Error from PID-targeted host probes or verified process termination.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    InvalidPid,
    NoSuchProcess,
    PermissionDenied,
    IdentityMismatch,
    Os(i32),
}

impl core::fmt::Display for HostError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            HostError::InvalidPid => write!(f, "invalid pid"),
            HostError::NoSuchProcess => write!(f, "no such process"),
            HostError::PermissionDenied => write!(f, "permission denied"),
            HostError::IdentityMismatch => write!(f, "process identity mismatch"),
            HostError::Os(code) => write!(f, "os error {code}"),
        }
    }
}

impl std::error::Error for HostError {}

struct ProcessHandle(*mut c_void);

impl Drop for ProcessHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `OpenProcess` and is closed once.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

fn last_win_err() -> u32 {
    // SAFETY: reads thread-local Win32 error code.
    unsafe { GetLastError() }
}

fn map_win_err(code: u32) -> HostError {
    match code {
        ERROR_ACCESS_DENIED => HostError::PermissionDenied,
        ERROR_INVALID_PARAMETER => HostError::NoSuchProcess,
        other => HostError::Os(other as i32),
    }
}

fn open_process(pid: u32, access: u32) -> core::result::Result<ProcessHandle, HostError> {
    // SAFETY: `OpenProcess` takes plain integer arguments and returns a handle or null.
    let h = unsafe { OpenProcess(access, 0, pid) };
    if h.is_null() {
        return Err(map_win_err(last_win_err()));
    }
    Ok(ProcessHandle(h))
}

fn query_creation_time(handle: *mut c_void) -> core::result::Result<u64, HostError> {
    let (mut create, mut exit, mut kernel, mut user) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    // SAFETY: `handle` is an open process handle; all 4 `FILETIME` pointers are valid stack locals.
    let ok = unsafe {
        GetProcessTimes(
            handle,
            &raw mut create,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if ok == 0 {
        return Err(map_win_err(last_win_err()));
    }
    Ok(create.to_u64())
}

fn query_image_basename(handle: *mut c_void) -> Option<String> {
    let mut buf = vec![0u16; 1024];
    let mut len = buf.len() as u32;
    // SAFETY: `handle` is a live process handle; `buf` holds `len` writable `u16` units.
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &raw mut len) };
    if ok == 0 || len == 0 {
        return None;
    }
    let path = String::from_utf16_lossy(&buf[..(len as usize).min(buf.len())]);
    image_path_basename(&path)
}

fn query_memory_counters(handle: *mut c_void) -> core::result::Result<ProcessMemoryCountersEx, HostError> {
    let mut pmc = ProcessMemoryCountersEx {
        cb: size_of::<ProcessMemoryCountersEx>() as u32,
        ..ProcessMemoryCountersEx::default()
    };
    // SAFETY: `handle` is a live process handle; `pmc` is a valid 80-byte writable struct.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            handle,
            &raw mut pmc,
            size_of::<ProcessMemoryCountersEx>() as u32,
        )
    };
    if ok == 0 {
        return Err(map_win_err(last_win_err()));
    }
    Ok(pmc)
}

/// Query host swap usage from `GlobalMemoryStatusEx` (clamped `PageFile - Phys`).
pub fn swap_usage() -> Option<SwapUsage> {
    let mut ms = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        ..MemoryStatusEx::default()
    };
    // SAFETY: `ms` is a valid 64-byte writable `MEMORYSTATUSEX` with `dw_length == 64`.
    if unsafe { GlobalMemoryStatusEx(&raw mut ms) } == 0 {
        return None;
    }
    let (total_bytes, avail_bytes, used_bytes) = compute_windows_swap(
        ms.ull_total_phys,
        ms.ull_avail_phys,
        ms.ull_total_page_file,
        ms.ull_avail_page_file,
    );
    let page_size = u32::try_from(crate::sys::vm_page_size().unwrap_or(4096)).unwrap_or(4096);
    Some(SwapUsage { total_bytes, avail_bytes, used_bytes, page_size, encrypted: false })
}

/// Query this process's private/working-set footprint via `GetProcessMemoryInfo`.
pub fn self_vm_footprint() -> Option<TaskVmFootprint> {
    // SAFETY: `GetCurrentProcess()` returns the current process pseudo-handle.
    let pmc = query_memory_counters(unsafe { GetCurrentProcess() }).ok()?;
    let phys_footprint = if pmc.private_usage > 0 {
        pmc.private_usage as u64
    } else {
        pmc.working_set_size as u64
    };
    Some(TaskVmFootprint {
        phys_footprint,
        peak_phys_footprint: Some(pmc.peak_working_set_size as u64),
        decompressions: None,
        swapins: None,
    })
}

pub fn self_phys_footprint() -> Option<u64> {
    self_vm_footprint().map(|v| v.phys_footprint)
}

/// Query resource usage and creation timestamp for `pid` (`> 0`).
pub fn pid_rusage(pid: i32) -> core::result::Result<PidRusage, HostError> {
    if pid <= 0 {
        return Err(HostError::InvalidPid);
    }
    let proc = open_process(pid as u32, PROCESS_QUERY_LIMITED_INFORMATION)?;
    let start_abstime = query_creation_time(proc.0)?;
    let pmc = query_memory_counters(proc.0)?;
    let resident_size = pmc.working_set_size as u64;
    let phys_footprint = if pmc.private_usage > 0 {
        pmc.private_usage as u64
    } else {
        resident_size
    };
    Ok(PidRusage {
        resident_size,
        phys_footprint,
        peak_phys_footprint: Some(pmc.peak_working_set_size as u64),
        start_abstime,
    })
}

/// Query the executable basename for `pid` via `QueryFullProcessImageNameW`.
pub fn proc_name_for_pid(pid: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    let proc = open_process(pid as u32, PROCESS_QUERY_LIMITED_INFORMATION).ok()?;
    query_image_basename(proc.0)
}

/// Platform-appropriate process basename comparison shared between daemon verification and
/// `signal_term_verified` (case-insensitive ASCII on Windows).
pub fn proc_name_matches(actual: &str, expected: &str) -> bool {
    windows_proc_name_matches(actual, expected)
}

/// Terminate `pid` only after refusing `pid <= 4`, opening ONE handle with
/// `PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE`, verifying `start_abstime`,
/// image basename, and `GetExitCodeProcess == STILL_ACTIVE (259)`, then calling
/// `TerminateProcess(h, 1)`.
pub fn signal_term_verified(
    pid: i32,
    expected_start_abstime: u64,
    expected_proc_name: &str,
) -> core::result::Result<(), HostError> {
    if pid <= 4 {
        return Err(HostError::InvalidPid);
    }
    if expected_start_abstime == 0 || expected_proc_name.is_empty() {
        return Err(HostError::IdentityMismatch);
    }
    let proc = open_process(
        pid as u32,
        PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE,
    )?;
    let actual_start = query_creation_time(proc.0)?;
    if actual_start != expected_start_abstime {
        return Err(HostError::IdentityMismatch);
    }
    let Some(actual_name) = query_image_basename(proc.0) else {
        return Err(HostError::IdentityMismatch);
    };
    if !proc_name_matches(&actual_name, expected_proc_name) {
        return Err(HostError::IdentityMismatch);
    }
    let mut exit_code: u32 = 0;
    // SAFETY: `proc.0` is an open handle with `PROCESS_QUERY_LIMITED_INFORMATION`.
    if unsafe { GetExitCodeProcess(proc.0, &raw mut exit_code) } == 0 {
        return Err(map_win_err(last_win_err()));
    }
    if exit_code != STILL_ACTIVE {
        return Err(HostError::NoSuchProcess);
    }
    // SAFETY: `proc.0` is the single verified handle whose PID > 4, creation time, basename,
    // and live `STILL_ACTIVE` status all matched before calling `TerminateProcess`.
    if unsafe { TerminateProcess(proc.0, 1) } == 0 {
        return Err(map_win_err(last_win_err()));
    }
    Ok(())
}
