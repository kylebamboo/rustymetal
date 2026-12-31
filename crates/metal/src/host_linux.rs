//! Zero-dependency Linux host memory, `/proc` process-rusage, and verified-signaling wrappers.
//!
//! Mirrors [`crate::host`] on glibc Linux (`x86_64` and `aarch64`).

use core::ffi::c_int;
pub use crate::cuda::caps as probe;
pub use crate::diag_hook;

unsafe extern "C" {
    fn kill(pid: c_int, sig: c_int) -> c_int;
}

const EPERM: c_int = 1;
const ESRCH: c_int = 3;
const SIGTERM: c_int = 15;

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

/// Error from PID-targeted host probes or verified process signaling.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    /// PID out of range (`<= 0` for probes, `<= 1` for signaling).
    InvalidPid,
    /// Target process does not exist (`ESRCH`).
    NoSuchProcess,
    /// Kernel refused access to target process (`EPERM`).
    PermissionDenied,
    /// Target PID's `start_abstime` or process name did not match expected identity.
    IdentityMismatch,
    /// Other OS error (`errno`).
    Os(i32),
}

impl core::fmt::Display for HostError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            HostError::InvalidPid => write!(f, "invalid pid"),
            HostError::NoSuchProcess => write!(f, "no such process (ESRCH)"),
            HostError::PermissionDenied => write!(f, "permission denied (EPERM)"),
            HostError::IdentityMismatch => write!(f, "process identity mismatch"),
            HostError::Os(code) => write!(f, "os error {code}"),
        }
    }
}

impl std::error::Error for HostError {}

fn last_errno() -> c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn map_errno(errno: c_int) -> HostError {
    match errno {
        EPERM => HostError::PermissionDenied,
        ESRCH => HostError::NoSuchProcess,
        other => HostError::Os(other),
    }
}

/// Query host swap usage from `/proc/meminfo`, or `None` if unavailable.
pub fn swap_usage() -> Option<SwapUsage> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (mut total_kb, mut free_kb) = (None, None);
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("SwapTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("SwapFree:") {
            free_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    let total_bytes = total_kb?.saturating_mul(1024);
    let avail_bytes = free_kb?.saturating_mul(1024);
    let used_bytes = total_bytes.saturating_sub(avail_bytes);
    let page_size = u32::try_from(crate::sys::vm_page_size().unwrap_or(4096)).unwrap_or(4096);
    Some(SwapUsage { total_bytes, avail_bytes, used_bytes, page_size, encrypted: false })
}

/// Query this process's resident footprint from `/proc/self/statm`. `None` if unavailable.
pub fn self_vm_footprint() -> Option<TaskVmFootprint> {
    let rss = crate::sys::resident_size()?;
    Some(TaskVmFootprint {
        phys_footprint: rss,
        peak_phys_footprint: None,
        decompressions: None,
        swapins: None,
    })
}

/// Query this process's current physical footprint in bytes. `None` if unavailable.
pub fn self_phys_footprint() -> Option<u64> {
    self_vm_footprint().map(|v| v.phys_footprint)
}

fn map_io_err(e: &std::io::Error) -> HostError {
    match e.kind() {
        std::io::ErrorKind::NotFound => HostError::NoSuchProcess,
        std::io::ErrorKind::PermissionDenied => HostError::PermissionDenied,
        _ => e.raw_os_error().map_or(HostError::NoSuchProcess, map_errno),
    }
}

/// Query `/proc/<pid>/stat` and `/proc/<pid>/statm` for `pid` (`> 0`).
pub fn pid_rusage(pid: i32) -> core::result::Result<PidRusage, HostError> {
    if pid <= 0 {
        return Err(HostError::InvalidPid);
    }
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).map_err(|e| map_io_err(&e))?;
    let after_comm = stat
        .rsplit_once(')')
        .map(|(_, rest)| rest)
        .ok_or(HostError::NoSuchProcess)?;
    // Fields after `(comm)` start at field 3 (`state`); field 22 (`starttime`) is index 19,
    // field 24 (`rss` in pages) is index 21.
    let mut fields = after_comm.split_whitespace();
    let start_abstime: u64 = fields
        .nth(19)
        .and_then(|s| s.parse().ok())
        .ok_or(HostError::NoSuchProcess)?;
    let rss_pages: u64 = fields.nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let page = u64::try_from(crate::sys::vm_page_size().unwrap_or(4096)).unwrap_or(4096);
    let rss = rss_pages.saturating_mul(page);
    Ok(PidRusage {
        resident_size: rss,
        phys_footprint: rss,
        peak_phys_footprint: None,
        start_abstime,
    })
}

/// Process name reported by `/proc/<pid>/comm`. Returns `None` if `pid <= 0` or unavailable.
pub fn proc_name_for_pid(pid: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    let name = std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()?
        .trim_end_matches(['\n', '\r'])
        .to_string();
    (!name.is_empty()).then_some(name)
}

/// Platform-appropriate process basename comparison shared between daemon verification and
/// `signal_term_verified` (exact match on Unix).
pub fn proc_name_matches(actual: &str, expected: &str) -> bool {
    actual == expected
}

/// Send `SIGTERM` to `pid` only after refusing `pid <= 1` and verifying `start_abstime`
/// and `proc_name` to prevent PID-reuse mis-signaling.
pub fn signal_term_verified(
    pid: i32,
    expected_start_abstime: u64,
    expected_proc_name: &str,
) -> core::result::Result<(), HostError> {
    if pid <= 1 {
        return Err(HostError::InvalidPid);
    }
    if expected_start_abstime == 0 || expected_proc_name.is_empty() {
        return Err(HostError::IdentityMismatch);
    }
    let rusage = pid_rusage(pid)?;
    if rusage.start_abstime != expected_start_abstime {
        return Err(HostError::IdentityMismatch);
    }
    let Some(actual_name) = proc_name_for_pid(pid) else {
        return Err(HostError::IdentityMismatch);
    };
    if !proc_name_matches(&actual_name, expected_proc_name) {
        return Err(HostError::IdentityMismatch);
    }
    // SAFETY: `pid > 1` has been verified to match both `expected_start_abstime` and
    // `expected_proc_name`; `SIGTERM` (15) is a valid POSIX signal number.
    let r = unsafe { kill(pid, SIGTERM) };
    if r == 0 { Ok(()) } else { Err(map_errno(last_errno())) }
}
