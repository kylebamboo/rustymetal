//! Safe Darwin host memory, process-rusage, and verified-signaling FFI wrappers.
//!
//! All `unsafe` Darwin calls live here (inside `crates/metal`) so downstream crates keep
//! `#![deny(unsafe_code)]`. Struct layouts and field offsets are verified at compile time
//! against arm64 macOS SDK headers (`<sys/sysctl.h>`, `<mach/task_info.h>`, `<sys/resource.h>`).

use core::ffi::{c_char, c_int, c_void};
use core::mem::offset_of;
pub use crate::cuda::caps as probe;
pub use crate::diag_hook;

#[link(name = "System")]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> c_int;
    static mach_task_self_: u32;
    fn task_info(
        target_task: u32,
        flavor: c_int,
        task_info_out: *mut c_void,
        task_info_out_cnt: *mut u32,
    ) -> c_int;
    fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut c_void) -> c_int;
    fn proc_name(pid: c_int, buffer: *mut c_void, buffersize: u32) -> c_int;
    fn kill(pid: c_int, sig: c_int) -> c_int;
}

const EPERM: c_int = 1;
const ESRCH: c_int = 3;
const SIGTERM: c_int = 15;

// ---------------------------------------------------------------------------------------
// Swap usage (`sysctlbyname("vm.swapusage")`)

/// `struct xsw_usage` (`<sys/sysctl.h>`, 32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct XswUsage {
    total: u64,
    avail: u64,
    used: u64,
    pagesize: u32,
    encrypted: c_int,
}
const _: () = assert!(size_of::<XswUsage>() == 32);

/// Host swap usage in bytes from `sysctlbyname("vm.swapusage")`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SwapUsage {
    pub total_bytes: u64,
    pub avail_bytes: u64,
    pub used_bytes: u64,
    pub page_size: u32,
    pub encrypted: bool,
}

/// Query current host swap usage (`vm.swapusage`). Returns `None` if unavailable.
pub fn swap_usage() -> Option<SwapUsage> {
    let mut raw = XswUsage::default();
    let mut len = size_of::<XswUsage>();
    // SAFETY: `raw` is a valid 32-byte writable stack `xsw_usage` buffer, `len` holds its size,
    // and `newp` is null (`newlen == 0`) so this is a read-only sysctl query.
    let r = unsafe {
        sysctlbyname(
            c"vm.swapusage".as_ptr(),
            (&raw mut raw).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    (r == 0 && len == size_of::<XswUsage>()).then_some(SwapUsage {
        total_bytes: raw.total,
        avail_bytes: raw.avail,
        used_bytes: raw.used,
        page_size: raw.pagesize,
        encrypted: raw.encrypted != 0,
    })
}

// ---------------------------------------------------------------------------------------
// Self physical footprint (`task_info(TASK_VM_INFO)`)

const TASK_VM_INFO: c_int = 22;
const TASK_VM_INFO_COUNT: u32 = 93;
const TASK_VM_INFO_REV1_COUNT: u32 = 38;
const TASK_VM_INFO_REV3_COUNT: u32 = 84;
const TASK_VM_INFO_REV5_COUNT: u32 = 87;
const TASK_VM_INFO_REV6_COUNT: u32 = 89;

/// `struct task_vm_info` (`<mach/task_info.h>`, `#pragma pack(push, 4)`, 372 bytes).
#[repr(C, packed(4))]
#[derive(Copy, Clone, Default)]
struct TaskVmInfo {
    virtual_size: u64,
    region_count: i32,
    page_size: i32,
    resident_size: u64,
    resident_size_peak: u64,
    vm_counters: [u64; 14],
    phys_footprint: u64,
    min_address: u64,
    max_address: u64,
    ledger_phys_footprint_peak: i64,
    ledger_extra: [i64; 20],
    limit_bytes_remaining: u64,
    decompressions: i32,
    ledger_swapins: i64,
    neural_tail: [i64; 2],
}

const _: () = assert!(size_of::<TaskVmInfo>() == 372);
const _: () = assert!(size_of::<TaskVmInfo>() / size_of::<u32>() == TASK_VM_INFO_COUNT as usize);
const _: () = assert!(offset_of!(TaskVmInfo, phys_footprint) == 144);
const _: () = assert!(offset_of!(TaskVmInfo, ledger_phys_footprint_peak) == 168);
const _: () = assert!(offset_of!(TaskVmInfo, decompressions) == 344);
const _: () = assert!(offset_of!(TaskVmInfo, ledger_swapins) == 348);

/// Current process physical memory footprint from `task_info(TASK_VM_INFO)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaskVmFootprint {
    pub phys_footprint: u64,
    pub peak_phys_footprint: Option<u64>,
    pub decompressions: Option<u32>,
    pub swapins: Option<u64>,
}

/// Query this process's `TASK_VM_INFO` footprint fields. Returns `None` if unavailable.
pub fn self_vm_footprint() -> Option<TaskVmFootprint> {
    let mut info = TaskVmInfo::default();
    let mut count = TASK_VM_INFO_COUNT;
    // SAFETY: `mach_task_self_` is libSystem's initialised task port for this process; `info`
    // is a valid 372-byte writable `task_vm_info` (`#[repr(C, packed(4))]`) and `count` holds
    // its capacity in `natural_t` (4-byte) words (`93`).
    let r = unsafe { task_info(mach_task_self_, TASK_VM_INFO, (&raw mut info).cast(), &mut count) };
    if r != 0 || count < TASK_VM_INFO_REV1_COUNT {
        return None;
    }
    // Copy packed fields by value (never take `&info.field`).
    let phys_footprint = info.phys_footprint;
    let peak_raw = info.ledger_phys_footprint_peak;
    let decomp_raw = info.decompressions;
    let swapins_raw = info.ledger_swapins;
    let peak_phys_footprint = (count >= TASK_VM_INFO_REV3_COUNT)
        .then(|| u64::try_from(peak_raw).ok())
        .flatten();
    let decompressions = (count >= TASK_VM_INFO_REV5_COUNT)
        .then(|| u32::try_from(decomp_raw).ok())
        .flatten();
    let swapins = (count >= TASK_VM_INFO_REV6_COUNT)
        .then(|| u64::try_from(swapins_raw).ok())
        .flatten();
    Some(TaskVmFootprint { phys_footprint, peak_phys_footprint, decompressions, swapins })
}

/// Query this process's current `phys_footprint` in bytes (`TASK_VM_INFO`). `None` if unavailable.
pub fn self_phys_footprint() -> Option<u64> {
    self_vm_footprint().map(|v| v.phys_footprint)
}

// ---------------------------------------------------------------------------------------
// Per-PID resource usage (`proc_pid_rusage`) & verified `SIGTERM`

const RUSAGE_INFO_V0: c_int = 0;
const RUSAGE_INFO_V4: c_int = 4;

/// `struct rusage_info_v0` (`<sys/resource.h>`, 96 bytes).
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct RusageInfoV0 {
    ri_uuid: [u8; 16],
    ri_user_time: u64,
    ri_system_time: u64,
    ri_pkg_idle_wkups: u64,
    ri_interrupt_wkups: u64,
    ri_pageins: u64,
    ri_wired_size: u64,
    ri_resident_size: u64,
    ri_phys_footprint: u64,
    ri_proc_start_abstime: u64,
    ri_proc_exit_abstime: u64,
}
const _: () = assert!(size_of::<RusageInfoV0>() == 96);
const _: () = assert!(offset_of!(RusageInfoV0, ri_phys_footprint) == 72);
const _: () = assert!(offset_of!(RusageInfoV0, ri_proc_start_abstime) == 80);

/// `struct rusage_info_v4` (`<sys/resource.h>`, 296 bytes).
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct RusageInfoV4 {
    v0: RusageInfoV0,
    v1_to_v3: [u64; 17],
    ri_logical_writes: u64,
    ri_lifetime_max_phys_footprint: u64,
    v4_tail: [u64; 6],
}

const _: () = assert!(size_of::<RusageInfoV4>() == 296);
const _: () = assert!(offset_of!(RusageInfoV4, ri_lifetime_max_phys_footprint) == 240);

/// Resource usage snapshot for a single process from `proc_pid_rusage`.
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

fn pid_rusage_v0(pid: i32) -> core::result::Result<PidRusage, HostError> {
    let mut v0 = RusageInfoV0::default();
    // SAFETY: `<libproc.h>` declares `rusage_info_t *buffer` (`void *` typedef), expecting a
    // direct pointer to the 96-byte writable `rusage_info_v0` struct, not a pointer-to-pointer.
    let r0 = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V0, (&raw mut v0).cast()) };
    if r0 == 0 {
        Ok(PidRusage {
            resident_size: v0.ri_resident_size,
            phys_footprint: v0.ri_phys_footprint,
            peak_phys_footprint: None,
            start_abstime: v0.ri_proc_start_abstime,
        })
    } else {
        Err(map_errno(last_errno()))
    }
}

/// Query `proc_pid_rusage` for `pid` (`> 0`), preferring `RUSAGE_INFO_V4` and falling back
/// to `RUSAGE_INFO_V0`. Maps `ESRCH` and `EPERM` to structured [`HostError`] variants.
pub fn pid_rusage(pid: i32) -> core::result::Result<PidRusage, HostError> {
    if pid <= 0 {
        return Err(HostError::InvalidPid);
    }
    let mut v4 = RusageInfoV4::default();
    // SAFETY: `<libproc.h>` declares `rusage_info_t *buffer` (`void *` typedef), expecting a
    // direct pointer to the `rusage_info_v4` struct (`296` bytes), not a pointer-to-pointer.
    let r4 = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V4, (&raw mut v4).cast()) };
    if r4 == 0 {
        return Ok(PidRusage {
            resident_size: v4.v0.ri_resident_size,
            phys_footprint: v4.v0.ri_phys_footprint,
            peak_phys_footprint: Some(v4.ri_lifetime_max_phys_footprint),
            start_abstime: v4.v0.ri_proc_start_abstime,
        });
    }
    let err4 = last_errno();
    if err4 == EPERM || err4 == ESRCH {
        return Err(map_errno(err4));
    }
    pid_rusage_v0(pid)
}

/// Process name reported by `libproc`'s `proc_name(pid)`. Returns `None` if `pid <= 0` or unavailable.
pub fn proc_name_for_pid(pid: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    let mut buf = [0u8; 128];
    // SAFETY: `buf` is valid for 128 writable bytes; `proc_name` writes a NUL-terminated name.
    let n = unsafe { proc_name(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if n <= 0 {
        return None;
    }
    let len = (n as usize).min(buf.len());
    let end = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
    let name = String::from_utf8_lossy(&buf[..end]).into_owned();
    (!name.is_empty()).then_some(name)
}

/// Platform-appropriate process basename comparison shared between daemon verification and
/// `signal_term_verified` (exact match on Unix).
pub fn proc_name_matches(actual: &str, expected: &str) -> bool {
    actual == expected
}

/// Send `SIGTERM` to `pid` only after refusing `pid <= 1` and re-verifying both
/// `start_abstime` (`proc_pid_rusage`) and `proc_name` to prevent PID-reuse mis-signaling.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;

    #[test]
    fn darwin_abi_struct_sizes_and_offsets() {
        assert_eq!(size_of::<XswUsage>(), 32);
        assert_eq!(align_of::<XswUsage>(), 8);
        assert_eq!(size_of::<TaskVmInfo>(), 372);
        assert_eq!(align_of::<TaskVmInfo>(), 4);
        assert_eq!(offset_of!(TaskVmInfo, phys_footprint), 144);
        assert_eq!(offset_of!(TaskVmInfo, ledger_phys_footprint_peak), 168);
        assert_eq!(offset_of!(TaskVmInfo, decompressions), 344);
        assert_eq!(offset_of!(TaskVmInfo, ledger_swapins), 348);
        assert_eq!(size_of::<RusageInfoV0>(), 96);
        assert_eq!(offset_of!(RusageInfoV0, ri_phys_footprint), 72);
        assert_eq!(offset_of!(RusageInfoV0, ri_proc_start_abstime), 80);
        assert_eq!(size_of::<RusageInfoV4>(), 296);
        assert_eq!(offset_of!(RusageInfoV4, ri_lifetime_max_phys_footprint), 240);
    }

    #[test]
    fn swap_usage_and_self_footprint_match_pid_rusage() {
        let Some(swap) = swap_usage() else {
            panic!("vm.swapusage returned None on macOS");
        };
        assert!(swap.page_size > 0, "expected positive swap page_size");
        assert!(swap.used_bytes <= swap.total_bytes.saturating_add(u64::from(swap.page_size)));

        let Some(vm) = self_vm_footprint() else {
            panic!("TASK_VM_INFO returned None on macOS");
        };
        let Some(self_pf) = self_phys_footprint() else {
            panic!("self_phys_footprint returned None on macOS");
        };
        assert!(vm.phys_footprint > 0 && self_pf > 0);
        if let Some(peak) = vm.peak_phys_footprint {
            assert!(peak >= vm.phys_footprint, "peak {peak} < phys_footprint {}", vm.phys_footprint);
        }

        let self_pid = std::process::id() as i32;
        let rusage = pid_rusage(self_pid).unwrap_or_else(|e| panic!("pid_rusage(self): {e}"));
        let rusage_v0 = pid_rusage_v0(self_pid).unwrap_or_else(|e| panic!("pid_rusage_v0(self): {e}"));
        assert!(rusage.phys_footprint > 0, "expected positive rusage phys_footprint");
        assert!(rusage.start_abstime > 0, "expected positive start_abstime");
        assert_eq!(rusage_v0.start_abstime, rusage.start_abstime);
        assert!(rusage_v0.phys_footprint > 0 && rusage_v0.peak_phys_footprint.is_none());
        let hi = self_pf.max(rusage.phys_footprint) as f64;
        let diff = self_pf.abs_diff(rusage.phys_footprint) as f64;
        assert!(
            diff / hi <= 0.10,
            "self_phys_footprint ({self_pf}) diverged >10% from pid_rusage ({})",
            rusage.phys_footprint
        );
    }

    #[test]
    fn pid_guards_and_errno_mapping() {
        for bad in [0, -1, -42, i32::MIN] {
            assert_eq!(pid_rusage(bad), Err(HostError::InvalidPid));
            assert_eq!(proc_name_for_pid(bad), None);
        }
        for bad_sig in [1, 0, -1, -99, i32::MIN] {
            assert_eq!(signal_term_verified(bad_sig, 12345, "rustymetal"), Err(HostError::InvalidPid));
        }
        assert_eq!(map_errno(EPERM), HostError::PermissionDenied);
        assert_eq!(map_errno(ESRCH), HostError::NoSuchProcess);
        assert_eq!(map_errno(22), HostError::Os(22));
        // Non-existent PID maps to ESRCH (or EPERM under strict sandboxing).
        let missing = pid_rusage(999_999);
        assert!(
            matches!(missing, Err(HostError::NoSuchProcess | HostError::PermissionDenied)),
            "unexpected result for bogus pid: {missing:?}"
        );
        // Identity mismatch on self must refuse without signaling.
        let self_pid = std::process::id() as i32;
        let self_ru = pid_rusage(self_pid).unwrap_or_else(|e| panic!("pid_rusage(self): {e}"));
        assert_eq!(signal_term_verified(self_pid, 0, "anything"), Err(HostError::IdentityMismatch));
        assert_eq!(
            signal_term_verified(self_pid, self_ru.start_abstime.wrapping_add(1), "anything"),
            Err(HostError::IdentityMismatch)
        );
        assert_eq!(
            signal_term_verified(self_pid, self_ru.start_abstime, "definitely-wrong-proc-name"),
            Err(HostError::IdentityMismatch)
        );
    }

    #[test]
    fn signal_term_verified_terminates_matching_child_only() {
        let mut child = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .unwrap_or_else(|e| panic!("spawn /bin/sleep: {e}"));
        let pid = child.id() as i32;
        let ru = pid_rusage(pid).unwrap_or_else(|e| panic!("pid_rusage(child): {e}"));
        assert!(ru.start_abstime > 0);
        let Some(name) = proc_name_for_pid(pid) else {
            let _ = child.kill();
            let _ = child.wait();
            panic!("proc_name_for_pid(child) returned None");
        };
        assert_eq!(
            signal_term_verified(pid, ru.start_abstime.wrapping_add(1), &name),
            Err(HostError::IdentityMismatch)
        );
        assert_eq!(
            signal_term_verified(pid, ru.start_abstime, "wrong-name"),
            Err(HostError::IdentityMismatch)
        );
        // Child must still be alive after rejected signals.
        assert!(child.try_wait().unwrap_or_else(|e| panic!("try_wait: {e}")).is_none());

        let sig_res = signal_term_verified(pid, ru.start_abstime, &name);
        assert_eq!(sig_res, Ok(()));
        let status = child.wait().unwrap_or_else(|e| panic!("wait child: {e}"));
        assert_eq!(status.signal(), Some(SIGTERM));
    }
}
