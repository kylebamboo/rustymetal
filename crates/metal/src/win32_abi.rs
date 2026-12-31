//! Win32 x86_64 MSVC ABI structs, constants, compile-time layout assertions, and pure-Rust
//! Windows path and error helpers.
//!
//! Compiled on `x86_64-pc-windows-msvc` and under `#[cfg(test)]` on 64-bit hosts so every
//! `size_of` / `align_of` / `offset_of` invariant and pure-Rust validation rule is verified
//! during macOS and Linux test runs as well as Windows builds.

#![allow(dead_code)]

use core::ffi::c_void;
use core::mem::offset_of;
use std::io::{self, ErrorKind};
use std::path::Path;

// ---------------------------------------------------------------------------------------
// Win32 constants (LLP64-safe fixed-width integers; zero c_long / c_ulong)

pub(crate) const ERROR_ACCESS_DENIED: u32 = 5;
pub(crate) const ERROR_INVALID_HANDLE: u32 = 6;
pub(crate) const ERROR_LOCK_VIOLATION: u32 = 33;
pub(crate) const ERROR_HANDLE_EOF: u32 = 38;
pub(crate) const ERROR_FILE_EXISTS: u32 = 80;
pub(crate) const ERROR_INVALID_PARAMETER: u32 = 87;
pub(crate) const ERROR_ALREADY_EXISTS: u32 = 183;
pub(crate) const WAIT_TIMEOUT: u32 = 258;
pub(crate) const STILL_ACTIVE: u32 = 259;
pub(crate) const ERROR_OPERATION_ABORTED: u32 = 995;
pub(crate) const ERROR_IO_PENDING: u32 = 997;
pub(crate) const ERROR_USER_MAPPED_FILE_U32: u32 = 1224;
pub(crate) const INFINITE: u32 = 0xFFFF_FFFF;

pub(crate) const INVALID_HANDLE_VALUE: *mut c_void = !0usize as *mut c_void;
pub(crate) const FILE_TYPE_DISK: u32 = 1;
pub(crate) const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
pub(crate) const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

pub(crate) const GENERIC_READ: u32 = 0x8000_0000;
pub(crate) const GENERIC_WRITE: u32 = 0x4000_0000;
pub(crate) const FILE_READ_DATA: u32 = 0x0000_0001;
pub(crate) const FILE_WRITE_DATA: u32 = 0x0000_0002;
pub(crate) const FILE_APPEND_DATA: u32 = 0x0000_0004;
pub(crate) const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
pub(crate) const SYNCHRONIZE: u32 = 0x0010_0000;
pub(crate) const FILE_SHARE_READ: u32 = 0x0000_0001;
pub(crate) const FILE_SHARE_WRITE: u32 = 0x0000_0002;
pub(crate) const FILE_SHARE_DELETE: u32 = 0x0000_0004;

pub(crate) const CREATE_NEW: u32 = 1;
pub(crate) const CREATE_ALWAYS: u32 = 2;
pub(crate) const OPEN_EXISTING: u32 = 3;
pub(crate) const OPEN_ALWAYS: u32 = 4;
pub(crate) const TRUNCATE_EXISTING: u32 = 5;

pub(crate) const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
pub(crate) const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
pub(crate) const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
pub(crate) const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
pub(crate) const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
pub(crate) const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
pub(crate) const FILE_SKIP_COMPLETION_PORT_ON_SUCCESS: u8 = 0x01;
pub(crate) const FILE_INFO_BY_HANDLE_CLASS_STORAGE: u32 = 16;

pub(crate) const VOLUME_NAME_GUID: u32 = 0x0000_0001;

pub(crate) const MEM_COMMIT: u32 = 0x0000_1000;
pub(crate) const MEM_RESERVE: u32 = 0x0000_2000;
pub(crate) const MEM_RELEASE: u32 = 0x0000_8000;

pub(crate) const PAGE_READONLY: u32 = 0x02;
pub(crate) const PAGE_READWRITE: u32 = 0x04;
pub(crate) const PAGE_WRITECOPY: u32 = 0x08;
pub(crate) const FILE_MAP_COPY: u32 = 0x01;
pub(crate) const FILE_MAP_READ: u32 = 0x04;

pub(crate) const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
pub(crate) const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;

pub(crate) const POLLERR: i16 = 0x0001;
pub(crate) const POLLHUP: i16 = 0x0002;
pub(crate) const POLLNVAL: i16 = 0x0004;
pub(crate) const POLLRDNORM: i16 = 0x0100;

pub(crate) const PROCESS_TERMINATE: u32 = 0x0001;
pub(crate) const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

pub(crate) const CTRL_C_EVENT: u32 = 0;
pub(crate) const CTRL_BREAK_EVENT: u32 = 1;

pub(crate) const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
pub(crate) const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
pub(crate) const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

/// `<winternl.h>` `OBJECT_INFORMATION_CLASS::ObjectBasicInformation`.
pub(crate) const OBJECT_BASIC_INFORMATION: u32 = 0;

/// Pinned refusal message for reparse points / non-disk handles on Windows (and cross-platform check).
pub(crate) const NOFOLLOW_REFUSAL_MSG: &str = "refused symlink/reparse point or non-disk handle";

// ---------------------------------------------------------------------------------------
// Win32 x86_64 MSVC ABI structs with compile-time size / align / offset assertions

/// `<sysinfoapi.h>` `MEMORYSTATUSEX` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct MemoryStatusEx {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub ull_total_phys: u64,
    pub ull_avail_phys: u64,
    pub ull_total_page_file: u64,
    pub ull_avail_page_file: u64,
    pub ull_total_virtual: u64,
    pub ull_avail_virtual: u64,
    pub ull_avail_extended_virtual: u64,
}
const _: () = assert!(size_of::<MemoryStatusEx>() == 64);
const _: () = assert!(align_of::<MemoryStatusEx>() == 8);
const _: () = assert!(offset_of!(MemoryStatusEx, dw_length) == 0);
const _: () = assert!(offset_of!(MemoryStatusEx, ull_total_phys) == 8);
const _: () = assert!(offset_of!(MemoryStatusEx, ull_total_page_file) == 24);
const _: () = assert!(offset_of!(MemoryStatusEx, ull_avail_page_file) == 32);

/// `<sysinfoapi.h>` `SYSTEM_INFO` on 64-bit Windows (48 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct SystemInfo {
    pub w_processor_architecture: u16,
    pub w_reserved: u16,
    pub dw_page_size: u32,
    pub lp_minimum_application_address: *mut c_void,
    pub lp_maximum_application_address: *mut c_void,
    pub dw_active_processor_mask: usize,
    pub dw_number_of_processors: u32,
    pub dw_processor_type: u32,
    pub dw_allocation_granularity: u32,
    pub w_processor_level: u16,
    pub w_processor_revision: u16,
}
impl Default for SystemInfo {
    fn default() -> Self {
        Self {
            w_processor_architecture: 0,
            w_reserved: 0,
            dw_page_size: 0,
            lp_minimum_application_address: core::ptr::null_mut(),
            lp_maximum_application_address: core::ptr::null_mut(),
            dw_active_processor_mask: 0,
            dw_number_of_processors: 0,
            dw_processor_type: 0,
            dw_allocation_granularity: 0,
            w_processor_level: 0,
            w_processor_revision: 0,
        }
    }
}
const _: () = assert!(size_of::<SystemInfo>() == 48);
const _: () = assert!(align_of::<SystemInfo>() == 8);
const _: () = assert!(offset_of!(SystemInfo, dw_page_size) == 4);
const _: () = assert!(offset_of!(SystemInfo, lp_minimum_application_address) == 8);
const _: () = assert!(offset_of!(SystemInfo, dw_allocation_granularity) == 40);

/// `<psapi.h>` `PROCESS_MEMORY_COUNTERS_EX` on 64-bit Windows (80 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct ProcessMemoryCountersEx {
    pub cb: u32,
    pub page_fault_count: u32,
    pub peak_working_set_size: usize,
    pub working_set_size: usize,
    pub quota_peak_paged_pool_usage: usize,
    pub quota_paged_pool_usage: usize,
    pub quota_peak_non_paged_pool_usage: usize,
    pub quota_non_paged_pool_usage: usize,
    pub pagefile_usage: usize,
    pub peak_pagefile_usage: usize,
    pub private_usage: usize,
}
const _: () = assert!(size_of::<ProcessMemoryCountersEx>() == 80);
const _: () = assert!(align_of::<ProcessMemoryCountersEx>() == 8);
const _: () = assert!(offset_of!(ProcessMemoryCountersEx, cb) == 0);
const _: () = assert!(offset_of!(ProcessMemoryCountersEx, working_set_size) == 16);
const _: () = assert!(offset_of!(ProcessMemoryCountersEx, private_usage) == 72);

/// `<minwindef.h>` `FILETIME` (8 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct FileTime {
    pub dw_low_date_time: u32,
    pub dw_high_date_time: u32,
}
const _: () = assert!(size_of::<FileTime>() == 8);
const _: () = assert!(align_of::<FileTime>() == 4);
const _: () = assert!(offset_of!(FileTime, dw_low_date_time) == 0);
const _: () = assert!(offset_of!(FileTime, dw_high_date_time) == 4);

impl FileTime {
    pub(crate) const fn to_u64(self) -> u64 {
        ((self.dw_high_date_time as u64) << 32) | (self.dw_low_date_time as u64)
    }

    /// Convert Windows 100-nanosecond FILETIME ticks into `(seconds, nanoseconds)`.
    pub(crate) const fn to_sec_nsec(self) -> (i64, i64) {
        let ticks = self.to_u64();
        let secs = (ticks / 10_000_000) as i64;
        let nsecs = ((ticks % 10_000_000) * 100) as i64;
        (secs, nsecs)
    }
}

/// `<fileapi.h>` `BY_HANDLE_FILE_INFORMATION` (52 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct ByHandleFileInformation {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FileTime,
    pub ft_last_access_time: FileTime,
    pub ft_last_write_time: FileTime,
    pub dw_volume_serial_number: u32,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
    pub n_number_of_links: u32,
    pub n_file_index_high: u32,
    pub n_file_index_low: u32,
}
const _: () = assert!(size_of::<ByHandleFileInformation>() == 52);
const _: () = assert!(align_of::<ByHandleFileInformation>() == 4);
const _: () = assert!(offset_of!(ByHandleFileInformation, dw_file_attributes) == 0);
const _: () = assert!(offset_of!(ByHandleFileInformation, ft_creation_time) == 4);
const _: () = assert!(offset_of!(ByHandleFileInformation, ft_last_write_time) == 20);
const _: () = assert!(offset_of!(ByHandleFileInformation, dw_volume_serial_number) == 28);
const _: () = assert!(offset_of!(ByHandleFileInformation, n_file_size_high) == 32);
const _: () = assert!(offset_of!(ByHandleFileInformation, n_file_index_high) == 44);
const _: () = assert!(offset_of!(ByHandleFileInformation, n_file_index_low) == 48);

/// `<minwinbase.h>` `OVERLAPPED` on 64-bit Windows (32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: *mut c_void,
}
impl Default for Overlapped {
    fn default() -> Self {
        Self {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: core::ptr::null_mut(),
        }
    }
}
const _: () = assert!(size_of::<Overlapped>() == 32);
const _: () = assert!(align_of::<Overlapped>() == 8);
const _: () = assert!(offset_of!(Overlapped, internal) == 0);
const _: () = assert!(offset_of!(Overlapped, internal_high) == 8);
const _: () = assert!(offset_of!(Overlapped, offset) == 16);
const _: () = assert!(offset_of!(Overlapped, offset_high) == 20);
const _: () = assert!(offset_of!(Overlapped, h_event) == 24);

/// `<minwinbase.h>` `OVERLAPPED_ENTRY` on 64-bit Windows (32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct OverlappedEntry {
    pub lp_completion_key: usize,
    pub lp_overlapped: *mut Overlapped,
    pub internal: usize,
    pub dw_number_of_bytes_transferred: u32,
}
impl Default for OverlappedEntry {
    fn default() -> Self {
        Self {
            lp_completion_key: 0,
            lp_overlapped: core::ptr::null_mut(),
            internal: 0,
            dw_number_of_bytes_transferred: 0,
        }
    }
}
const _: () = assert!(size_of::<OverlappedEntry>() == 32);
const _: () = assert!(align_of::<OverlappedEntry>() == 8);
const _: () = assert!(offset_of!(OverlappedEntry, lp_completion_key) == 0);
const _: () = assert!(offset_of!(OverlappedEntry, lp_overlapped) == 8);
const _: () = assert!(offset_of!(OverlappedEntry, internal) == 16);
const _: () = assert!(offset_of!(OverlappedEntry, dw_number_of_bytes_transferred) == 24);

/// `<winbase.h>` `FILE_STORAGE_INFO` (28 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct FileStorageInfo {
    pub logical_bytes_per_sector: u32,
    pub physical_bytes_per_sector_for_atomicity: u32,
    pub physical_bytes_per_sector_for_performance: u32,
    pub file_system_effective_physical_bytes_per_sector_for_atomicity: u32,
    pub flags: u32,
    pub byte_offset_for_sector_alignment: u32,
    pub byte_offset_for_partition_alignment: u32,
}
const _: () = assert!(size_of::<FileStorageInfo>() == 28);
const _: () = assert!(align_of::<FileStorageInfo>() == 4);
const _: () = assert!(offset_of!(FileStorageInfo, logical_bytes_per_sector) == 0);
const _: () = assert!(offset_of!(FileStorageInfo, flags) == 16);
const _: () = assert!(offset_of!(FileStorageInfo, byte_offset_for_partition_alignment) == 24);

/// `<winsock2.h>` `WSAPOLLFD` on 64-bit Windows (16 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct WsaPollFd {
    pub fd: usize,
    pub events: i16,
    pub revents: i16,
}
const _: () = assert!(size_of::<WsaPollFd>() == 16);
const _: () = assert!(align_of::<WsaPollFd>() == 8);
const _: () = assert!(offset_of!(WsaPollFd, fd) == 0);
const _: () = assert!(offset_of!(WsaPollFd, events) == 8);
const _: () = assert!(offset_of!(WsaPollFd, revents) == 10);

/// `<winternl.h>` `PUBLIC_OBJECT_BASIC_INFORMATION` (56 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(crate) struct PublicObjectBasicInformation {
    pub attributes: u32,
    pub granted_access: u32,
    pub handle_count: u32,
    pub pointer_count: u32,
    pub reserved: [u32; 10],
}
const _: () = assert!(size_of::<PublicObjectBasicInformation>() == 56);
const _: () = assert!(align_of::<PublicObjectBasicInformation>() == 4);
const _: () = assert!(offset_of!(PublicObjectBasicInformation, attributes) == 0);
const _: () = assert!(offset_of!(PublicObjectBasicInformation, granted_access) == 4);
const _: () = assert!(offset_of!(PublicObjectBasicInformation, reserved) == 16);

// ---------------------------------------------------------------------------------------
// Pure-Rust cross-platform helpers tested on macOS/Linux & used on Windows

/// Validate a single path component for Windows directory-relative operations (`dir_ops`).
/// Rejects empty, `.`, `..`, and any component containing `/`, `\`, `:`, or `\0`.
pub(crate) fn validate_win32_component(name: &str) -> io::Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.bytes().any(|b| matches!(b, b'/' | b'\\' | b':' | b'\0'))
    {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected a single file name",
        ));
    }
    Ok(())
}

/// Pure-Rust `CreateFileW` parameter plan for `open_nofollow_windows`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Win32OpenPlan {
    pub access: u32,
    pub disposition: u32,
    pub flags: u32,
    pub post_truncate: bool,
}

/// Compute Win32 `CreateFileW` access/disposition/flags for `open_nofollow_windows`.
///
/// Safety invariants:
/// - Always includes `FILE_READ_ATTRIBUTES` so `GetFileInformationByHandle` succeeds on write/append handles.
/// - Uses `FILE_APPEND_DATA | SYNCHRONIZE` (never `FILE_WRITE_DATA`/`GENERIC_WRITE`) for append opens.
/// - Never passes `CREATE_ALWAYS` or `TRUNCATE_EXISTING` with `FILE_FLAG_OPEN_REPARSE_POINT`,
///   deferring truncation (`post_truncate`) until after reparse-point and handle-type verification.
/// - Always sets `FILE_FLAG_BACKUP_SEMANTICS` so directory junctions/symlinks open as reparse
///   handles (yielding `nofollow_refusal()`) and real directories classify as `IsADirectory`.
pub(crate) const fn plan_open_nofollow_windows(
    opts: crate::fs_ops::OpenNofollowOptions,
) -> Win32OpenPlan {
    let mut access: u32 = FILE_READ_ATTRIBUTES;
    if opts.read {
        access |= GENERIC_READ;
    }
    if opts.append {
        access |= FILE_APPEND_DATA | SYNCHRONIZE;
    } else if opts.write {
        access |= GENERIC_WRITE;
    }
    let disposition = match (opts.create_new, opts.create) {
        (true, _) => CREATE_NEW,
        (false, true) => OPEN_ALWAYS,
        (false, false) => OPEN_EXISTING,
    };
    let flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS;
    let post_truncate = opts.truncate && !opts.create_new && !opts.directory;
    Win32OpenPlan {
        access,
        disposition,
        flags,
        post_truncate,
    }
}

/// Verify that a Win32 handle's NT `GrantedAccess` mask permits cursor-independent positional
/// I/O (`FILE_WRITE_DATA` for writes, `FILE_READ_DATA` for reads).
///
/// The NT kernel maps `GENERIC_READ`/`GENERIC_WRITE` into specific file rights in
/// `GrantedAccess`, so read-only, write-only, and `FILE_APPEND_DATA`-only handles are strictly
/// rejected when they lack the required data right.
pub(crate) const fn handle_grants_positional_io(granted_access: u32, write: bool) -> bool {
    let required = if write { FILE_WRITE_DATA } else { FILE_READ_DATA };
    (granted_access & required) != 0
}

/// Compute Win32 `ReOpenFile` `(desired_access, share_mode, flags)` for cursor-independent
/// positional I/O on an already-open file handle.
pub(crate) const fn plan_reopen_positional_io_windows(write: bool) -> (u32, u32, u32) {
    let access = if write {
        FILE_WRITE_DATA | SYNCHRONIZE
    } else {
        FILE_READ_DATA | SYNCHRONIZE
    };
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    (access, share, 0)
}

/// Extract the final executable basename from a Win32 full image path (`QueryFullProcessImageNameW`).
pub(crate) fn image_path_basename(full_path: &str) -> Option<String> {
    let trimmed = full_path.trim_end_matches(['\0', '\\', '/']);
    let name = trimmed.rsplit(['\\', '/']).next().unwrap_or("");
    (!name.is_empty()).then(|| name.to_string())
}

/// Case-insensitive Windows executable basename match shared by daemon verification and
/// `signal_term_verified`.
pub(crate) fn windows_proc_name_matches(actual: &str, expected: &str) -> bool {
    !actual.is_empty() && !expected.is_empty() && actual.eq_ignore_ascii_case(expected)
}

/// Clamped pagefile-minus-physical swap calculation from `MEMORYSTATUSEX`.
pub(crate) fn compute_windows_swap(
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
) -> (u64, u64, u64) {
    let total = total_page_file.saturating_sub(total_phys);
    let avail = avail_page_file.saturating_sub(avail_phys).min(total);
    let used = total.saturating_sub(avail);
    (total, avail, used)
}

/// Format an `ERROR_USER_MAPPED_FILE` (1224) replace error with the pinned Windows diagnostic.
pub(crate) fn format_user_mapped_replace_error(dst: &Path) -> crate::Error {
    crate::Error::Io(format!(
        "{}: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)",
        dst.display()
    ))
}

/// Compute `CreateFileW` flags for IOCP scatter shard opening (always reparse-refusing + overlapped).
pub(crate) const fn plan_iocp_open_flags(unbuffered: bool) -> u32 {
    let base = FILE_FLAG_OPEN_REPARSE_POINT
        | FILE_FLAG_BACKUP_SEMANTICS
        | FILE_FLAG_OVERLAPPED
        | FILE_FLAG_RANDOM_ACCESS;
    if unbuffered { base | FILE_FLAG_NO_BUFFERING } else { base }
}

/// Returns `true` iff `logical_sector_bytes` is compatible with `FILE_FLAG_NO_BUFFERING` at `direct_align`.
pub(crate) const fn should_use_unbuffered_sector_size(
    logical_sector_bytes: u32,
    direct_align: usize,
) -> bool {
    let sector = logical_sector_bytes as usize;
    sector > 0 && sector <= direct_align && direct_align.is_multiple_of(sector)
}

/// Outcome of a single overlapped `ReadFile` call for IOCP accounting.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReadFileOutcome {
    /// Completed synchronously AND skipped IOCP (`FILE_SKIP_COMPLETION_PORT_ON_SUCCESS`).
    SyncComplete,
    /// Completion packet will arrive on IOCP (`ERROR_IO_PENDING`, or sync without skip mode).
    Pending,
    /// Synchronous EOF (`ERROR_HANDLE_EOF`); no IOCP packet queued.
    Eof,
    /// Immediate Win32 error (`last_error`); no IOCP packet queued.
    Failed(u32),
}

/// Classify a `ReadFile` return value + `GetLastError()` for exact `pending_iocp` accounting.
pub(crate) const fn classify_readfile_result(
    ok: i32,
    last_error: u32,
    skip_on_success: bool,
) -> ReadFileOutcome {
    if ok != 0 {
        if skip_on_success { ReadFileOutcome::SyncComplete } else { ReadFileOutcome::Pending }
    } else if last_error == ERROR_IO_PENDING {
        ReadFileOutcome::Pending
    } else if last_error == ERROR_HANDLE_EOF {
        ReadFileOutcome::Eof
    } else {
        ReadFileOutcome::Failed(last_error)
    }
}

/// Returns `true` when an `OVERLAPPED_ENTRY.Internal` `NTSTATUS` indicates failure (`!NT_SUCCESS`).
pub(crate) const fn ntstatus_is_error(internal: usize) -> bool {
    ((internal as u32) as i32) < 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win32_ffi_struct_layouts_match_x86_64_msvc_abi() {
        assert_eq!(size_of::<MemoryStatusEx>(), 64);
        assert_eq!(align_of::<MemoryStatusEx>(), 8);
        assert_eq!(size_of::<SystemInfo>(), 48);
        assert_eq!(align_of::<SystemInfo>(), 8);
        assert_eq!(offset_of!(SystemInfo, dw_page_size), 4);
        assert_eq!(offset_of!(SystemInfo, dw_allocation_granularity), 40);
        assert_eq!(size_of::<ProcessMemoryCountersEx>(), 80);
        assert_eq!(align_of::<ProcessMemoryCountersEx>(), 8);
        assert_eq!(offset_of!(ProcessMemoryCountersEx, working_set_size), 16);
        assert_eq!(offset_of!(ProcessMemoryCountersEx, private_usage), 72);
        assert_eq!(size_of::<ByHandleFileInformation>(), 52);
        assert_eq!(align_of::<ByHandleFileInformation>(), 4);
        assert_eq!(offset_of!(ByHandleFileInformation, dw_volume_serial_number), 28);
        assert_eq!(offset_of!(ByHandleFileInformation, n_file_index_high), 44);
        assert_eq!(size_of::<Overlapped>(), 32);
        assert_eq!(align_of::<Overlapped>(), 8);
        assert_eq!(offset_of!(Overlapped, offset), 16);
        assert_eq!(size_of::<OverlappedEntry>(), 32);
        assert_eq!(align_of::<OverlappedEntry>(), 8);
        assert_eq!(offset_of!(OverlappedEntry, lp_overlapped), 8);
        assert_eq!(offset_of!(OverlappedEntry, internal), 16);
        assert_eq!(offset_of!(OverlappedEntry, dw_number_of_bytes_transferred), 24);
        assert_eq!(size_of::<FileStorageInfo>(), 28);
        assert_eq!(align_of::<FileStorageInfo>(), 4);
        assert_eq!(offset_of!(FileStorageInfo, logical_bytes_per_sector), 0);
        assert_eq!(offset_of!(FileStorageInfo, flags), 16);
        assert_eq!(size_of::<WsaPollFd>(), 16);
        assert_eq!(align_of::<WsaPollFd>(), 8);
        assert_eq!(size_of::<FileTime>(), 8);
        assert_eq!(align_of::<FileTime>(), 4);
        assert_eq!(size_of::<PublicObjectBasicInformation>(), 56);
        assert_eq!(align_of::<PublicObjectBasicInformation>(), 4);
        assert_eq!(offset_of!(PublicObjectBasicInformation, granted_access), 4);
    }

    #[test]
    fn win32_component_validation_and_helpers_reject_traversal_and_cwd() {
        for bad in ["", ".", "..", "a/b", "a\\b", "C:foo", "foo\0bar"] {
            assert_eq!(
                validate_win32_component(bad).err().map(|e| e.kind()),
                Some(ErrorKind::InvalidInput),
                "expected InvalidInput for {bad:?}"
            );
        }
        assert!(validate_win32_component("normal_file.bin").is_ok());

        assert_eq!(
            image_path_basename(r"C:\Program Files\RustyMetal\rustymetal.exe"),
            Some("rustymetal.exe".to_string())
        );
        assert_eq!(image_path_basename(""), None);

        assert_eq!(compute_windows_swap(16, 8, 24, 12), (8, 4, 4));
        assert_eq!(compute_windows_swap(16, 10, 12, 12), (0, 0, 0));

        assert!(windows_proc_name_matches("rustymetal.exe", "rustymetal.exe"));
        assert!(windows_proc_name_matches("RUSTYMETAL.EXE", "rustymetal.exe"));
        assert!(!windows_proc_name_matches("rustymetal.exe", "rustymetal"));
        assert!(!windows_proc_name_matches("notepad.exe", "rustymetal.exe"));
        assert!(!windows_proc_name_matches("", "rustymetal.exe"));

        let err = format_user_mapped_replace_error(Path::new("weights.gguf"));
        assert_eq!(
            err,
            crate::Error::Io(
                "weights.gguf: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)"
                    .into()
            )
        );
    }

    #[test]
    fn win32_open_nofollow_plan_enforces_read_attrs_sync_append_deferred_truncate_and_backup_semantics() {
        use crate::fs_ops::OpenNofollowOptions;

        let write_only = plan_open_nofollow_windows(
            OpenNofollowOptions::new().write(true).create(true).truncate(true),
        );
        assert_eq!(write_only.access, FILE_READ_ATTRIBUTES | GENERIC_WRITE);
        assert_eq!(write_only.disposition, OPEN_ALWAYS);
        assert_ne!(write_only.disposition, CREATE_ALWAYS);
        assert_ne!(write_only.disposition, TRUNCATE_EXISTING);
        assert!(write_only.post_truncate);
        assert_eq!(
            write_only.flags,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS
        );

        let trunc_existing = plan_open_nofollow_windows(
            OpenNofollowOptions::new().write(true).truncate(true),
        );
        assert_eq!(trunc_existing.disposition, OPEN_EXISTING);
        assert!(trunc_existing.post_truncate);

        let create_new = plan_open_nofollow_windows(
            OpenNofollowOptions::new().write(true).create_new(true).truncate(true),
        );
        assert_eq!(create_new.disposition, CREATE_NEW);
        assert!(!create_new.post_truncate);

        let append_only = plan_open_nofollow_windows(
            OpenNofollowOptions::new().create(true).append(true),
        );
        assert_eq!(append_only.access, FILE_READ_ATTRIBUTES | FILE_APPEND_DATA | SYNCHRONIZE);
        assert_eq!(append_only.access & GENERIC_WRITE, 0);
        assert_eq!(append_only.disposition, OPEN_ALWAYS);
        assert!(!append_only.post_truncate);

        let read_only = plan_open_nofollow_windows(OpenNofollowOptions::new().read(true));
        assert_eq!(read_only.access, FILE_READ_ATTRIBUTES | GENERIC_READ);
        assert_ne!(read_only.flags & FILE_FLAG_BACKUP_SEMANTICS, 0);

        let reopen_read = plan_reopen_positional_io_windows(false);
        assert_eq!(
            reopen_read,
            (
                FILE_READ_DATA | SYNCHRONIZE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                0
            )
        );
        let reopen_write = plan_reopen_positional_io_windows(true);
        assert_eq!(
            reopen_write,
            (
                FILE_WRITE_DATA | SYNCHRONIZE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                0
            )
        );

        assert!(handle_grants_positional_io(FILE_READ_DATA, false));
        assert!(!handle_grants_positional_io(FILE_READ_DATA, true));
        assert!(!handle_grants_positional_io(FILE_WRITE_DATA, false));
        assert!(handle_grants_positional_io(FILE_WRITE_DATA, true));
        assert!(handle_grants_positional_io(FILE_READ_DATA | FILE_WRITE_DATA, false));
        assert!(handle_grants_positional_io(FILE_READ_DATA | FILE_WRITE_DATA, true));
        let append_only_mask = FILE_READ_ATTRIBUTES | FILE_APPEND_DATA | SYNCHRONIZE;
        assert!(!handle_grants_positional_io(append_only_mask, false));
        assert!(!handle_grants_positional_io(append_only_mask, true));
        assert!(!handle_grants_positional_io(0, false));
        assert!(!handle_grants_positional_io(0, true));
    }
}
