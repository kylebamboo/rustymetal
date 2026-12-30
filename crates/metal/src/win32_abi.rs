//! Win32 x86_64 MSVC ABI structs, constants, compile-time layout assertions, and pure-Rust
//! Windows path / error / NVRTC probe helpers.
//!
//! Compiled on `x86_64-pc-windows-msvc` and under `#[cfg(test)]` on 64-bit hosts so every
//! `size_of` / `align_of` / `offset_of` invariant and pure-Rust validation rule is verified
//! during macOS and Linux test runs as well as Windows builds.

#![allow(dead_code)]

use core::ffi::c_void;
use core::mem::offset_of;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------------------
// Win32 constants (LLP64-safe fixed-width integers; zero c_long / c_ulong)

pub(crate) const ERROR_ACCESS_DENIED: u32 = 5;
pub(crate) const ERROR_INVALID_HANDLE: u32 = 6;
pub(crate) const ERROR_LOCK_VIOLATION: u32 = 33;
pub(crate) const ERROR_FILE_EXISTS: u32 = 80;
pub(crate) const ERROR_INVALID_PARAMETER: u32 = 87;
pub(crate) const ERROR_ALREADY_EXISTS: u32 = 183;
pub(crate) const ERROR_USER_MAPPED_FILE_U32: u32 = 1224;
pub(crate) const STILL_ACTIVE: u32 = 259;

pub(crate) const INVALID_HANDLE_VALUE: *mut c_void = !0usize as *mut c_void;
pub(crate) const FILE_TYPE_DISK: u32 = 1;
pub(crate) const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
pub(crate) const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

pub(crate) const GENERIC_READ: u32 = 0x8000_0000;
pub(crate) const GENERIC_WRITE: u32 = 0x4000_0000;
pub(crate) const FILE_APPEND_DATA: u32 = 0x0000_0004;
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

/// Pinned refusal message for reparse points / non-disk handles on Windows (and cross-platform check).
pub(crate) const NOFOLLOW_REFUSAL_MSG: &str = "refused symlink/reparse point or non-disk handle";

/// Pinned Windows missing-NVRTC diagnostic string.
pub(crate) const WINDOWS_NVRTC_MISSING_MSG: &str = "CUDA NVRTC library not found (nvrtc64_120_0.dll / nvrtc64_130_0.dll); set CUDA_PATH or install nvidia-cuda-nvrtc-cu12";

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

/// Extract the final executable basename from a Win32 full image path (`QueryFullProcessImageNameW`).
pub(crate) fn image_path_basename(full_path: &str) -> Option<String> {
    let trimmed = full_path.trim_end_matches(['\0', '\\', '/']);
    let name = trimmed.rsplit(['\\', '/']).next().unwrap_or("");
    (!name.is_empty()).then(|| name.to_string())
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

/// Ordered candidate explicit DLL paths for lazy Windows NVRTC probing (`nvrtc64_130_0.dll` /
/// `nvrtc64_120_0.dll`) from `%CUDA_PATH%\bin\*` and exe/wheel `nvidia\cuda_nvrtc\bin\*`.
/// Never includes the current working directory.
pub(crate) fn windows_nvrtc_candidate_paths(
    cuda_path: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Vec<PathBuf> {
    const DLLS: [&str; 2] = ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"];
    let mut out = Vec::new();
    if let Some(cp) = cuda_path
        && !cp.as_os_str().is_empty()
    {
        let bin = cp.join("bin");
        for dll in DLLS {
            out.push(bin.join(dll));
        }
    }
    if let Some(ed) = exe_dir
        && !ed.as_os_str().is_empty()
    {
        let wheel_here = ed.join("nvidia").join("cuda_nvrtc").join("bin");
        for dll in DLLS {
            out.push(wheel_here.join(dll));
        }
        if let Some(parent) = ed.parent() {
            let wheel_parent = parent.join("nvidia").join("cuda_nvrtc").join("bin");
            for dll in DLLS {
                out.push(wheel_parent.join(dll));
            }
        }
    }
    out
}

/// Format an `ERROR_USER_MAPPED_FILE` (1224) replace error with the pinned Windows diagnostic.
pub(crate) fn format_user_mapped_replace_error(dst: &Path) -> crate::Error {
    crate::Error::Io(format!(
        "{}: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)",
        dst.display()
    ))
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
        assert_eq!(size_of::<WsaPollFd>(), 16);
        assert_eq!(align_of::<WsaPollFd>(), 8);
        assert_eq!(size_of::<FileTime>(), 8);
        assert_eq!(align_of::<FileTime>(), 4);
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

        let cands = windows_nvrtc_candidate_paths(
            Some(Path::new("/opt/cuda")),
            Some(Path::new("/app/bin")),
        );
        assert_eq!(cands.len(), 6);
        assert!(cands[0].ends_with("bin/nvrtc64_130_0.dll"));
        assert!(cands[1].ends_with("bin/nvrtc64_120_0.dll"));
        assert!(cands.iter().all(|p| p.is_absolute()));

        let err = format_user_mapped_replace_error(Path::new("weights.gguf"));
        assert_eq!(
            err,
            crate::Error::Io(
                "weights.gguf: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)"
                    .into()
            )
        );
    }
}
