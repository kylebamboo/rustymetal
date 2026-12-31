//! Win32/NT directory-relative handle ABI layouts and pure buffer parser for `CheckpointDir`.
//!
//! Compiles on Windows x86_64-msvc and under `#[cfg(test)]` on macOS/Linux for layout and
//! record-parser verification.

#![cfg_attr(not(windows), allow(dead_code))]

use core::ffi::c_void;
use core::mem::offset_of;
use std::io::{self, ErrorKind};

pub const FILE_LIST_DIRECTORY: u32 = 0x0000_0001;
pub const FILE_TRAVERSE: u32 = 0x0000_0020;
pub const FILE_OPEN: u32 = 0x0000_0001;
pub const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
pub const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
pub const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
pub const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
pub const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
pub const FILE_ID_BOTH_DIRECTORY_INFO: u32 = 10;
pub const FILE_ID_BOTH_DIRECTORY_RESTART_INFO: u32 = 11;

/// Compute Win32 `ReOpenFile` `(desired_access, share_mode, flags_and_attributes)` for opening an
/// independent directory enumeration handle on an already-pinned directory handle.
///
/// Always includes `FILE_FLAG_BACKUP_SEMANTICS` (so Win32 does not pass `FILE_NON_DIRECTORY_FILE`
/// to `NtCreateFile` and reject directory handles) and `FILE_FLAG_OPEN_REPARSE_POINT`.
pub const fn plan_reopen_dir_enum_windows() -> (u32, u32, u32) {
    use crate::win32_abi::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, SYNCHRONIZE,
    };
    (
        FILE_LIST_DIRECTORY | SYNCHRONIZE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
    )
}

/// `UNICODE_STRING` (16 bytes on 64-bit Windows).
#[repr(C)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *mut u16,
}

/// `OBJECT_ATTRIBUTES` (48 bytes on 64-bit Windows).
#[repr(C)]
pub struct ObjectAttributes {
    pub length: u32,
    pub root_directory: *mut c_void,
    pub object_name: *mut UnicodeString,
    pub attributes: u32,
    pub security_descriptor: *mut c_void,
    pub security_quality_of_service: *mut c_void,
}

/// `IO_STATUS_BLOCK` (16 bytes on 64-bit Windows).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoStatusBlock {
    pub status: usize,
    pub information: usize,
}

/// Fixed header of `FILE_ID_BOTH_DIR_INFO` before variable-length UTF-16 `FileName` (`offset 104`).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct FileIdBothDirInfoHeader {
    pub next_entry_offset: u32,
    pub file_index: u32,
    pub creation_time: i64,
    pub last_access_time: i64,
    pub last_write_time: i64,
    pub change_time: i64,
    pub end_of_file: i64,
    pub allocation_size: i64,
    pub file_attributes: u32,
    pub file_name_length: u32,
    pub ea_size: u32,
    pub short_name_length: i8,
    pub _pad_short: u8,
    pub short_name: [u16; 12],
    pub _pad_id: u16,
    pub file_id: i64,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<UnicodeString>() == 16);
    assert!(offset_of!(UnicodeString, buffer) == 8);
    assert!(size_of::<ObjectAttributes>() == 48);
    assert!(offset_of!(ObjectAttributes, root_directory) == 8);
    assert!(offset_of!(ObjectAttributes, object_name) == 16);
    assert!(offset_of!(ObjectAttributes, attributes) == 24);
    assert!(size_of::<IoStatusBlock>() == 16);
    assert!(size_of::<FileIdBothDirInfoHeader>() == 104);
    assert!(offset_of!(FileIdBothDirInfoHeader, file_attributes) == 56);
    assert!(offset_of!(FileIdBothDirInfoHeader, file_name_length) == 60);
    assert!(offset_of!(FileIdBothDirInfoHeader, file_id) == 96);
};

/// Parse a `FILE_ID_BOTH_DIR_INFO` record buffer returned by `GetFileInformationByHandleEx`.
///
/// Validates record alignment, bounds, UTF-16 byte length, and strictly advancing offsets.
pub fn parse_file_id_both_dir_buffer(buf: &[u8]) -> io::Result<Vec<(String, u32)>> {
    const HDR_LEN: usize = size_of::<FileIdBothDirInfoHeader>();
    let mut out = Vec::new();
    let mut off = 0usize;
    loop {
        if off.checked_add(HDR_LEN).is_none_or(|end| end > buf.len()) {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "truncated FILE_ID_BOTH_DIR_INFO record header",
            ));
        }
        let u32_at = |rel: usize| -> u32 {
            let p = off + rel;
            u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]])
        };
        let next_off = u32_at(0) as usize;
        let attrs = u32_at(56);
        let name_bytes = u32_at(60) as usize;
        if !name_bytes.is_multiple_of(2) {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "odd UTF-16 byte length in FILE_ID_BOTH_DIR_INFO",
            ));
        }
        let name_start = off + HDR_LEN;
        let name_end = name_start.checked_add(name_bytes).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidData, "FILE_ID_BOTH_DIR_INFO name length overflow")
        })?;
        if name_end > buf.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "FILE_ID_BOTH_DIR_INFO name exceeds buffer",
            ));
        }
        let units: Vec<u16> = buf[name_start..name_end]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let name = String::from_utf16(&units).map_err(|_| {
            io::Error::new(ErrorKind::InvalidData, "invalid UTF-16 in FILE_ID_BOTH_DIR_INFO")
        })?;
        out.push((name, attrs));
        if next_off == 0 {
            break;
        }
        if next_off < HDR_LEN.saturating_add(name_bytes) {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid non-advancing NextEntryOffset in FILE_ID_BOTH_DIR_INFO",
            ));
        }
        off = off.checked_add(next_off).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidData, "FILE_ID_BOTH_DIR_INFO offset overflow")
        })?;
        if off >= buf.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "FILE_ID_BOTH_DIR_INFO NextEntryOffset out of bounds",
            ));
        }
    }
    Ok(out)
}
