//! Windows (`x86_64-pc-windows-msvc`) handle-relative pinned directory operations using
//! `NtCreateFile` with `OBJECT_ATTRIBUTES.RootDirectory` and `GetFileInformationByHandleEx`
//! (`FileIdBothDirectoryInfo`).

use super::{DirEntryInfo, DirEntryKind};
use crate::win32_abi::{
    ByHandleFileInformation, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_READ_ATTRIBUTES, FILE_READ_DATA, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    FILE_TYPE_DISK, INVALID_HANDLE_VALUE, NOFOLLOW_REFUSAL_MSG, SYNCHRONIZE,
};
use crate::win32_dir_abi::{
    FILE_DIRECTORY_FILE, FILE_ID_BOTH_DIRECTORY_INFO, FILE_ID_BOTH_DIRECTORY_RESTART_INFO,
    FILE_LIST_DIRECTORY, FILE_NON_DIRECTORY_FILE, FILE_OPEN, FILE_OPEN_REPARSE_POINT,
    FILE_SYNCHRONOUS_IO_NONALERT, FILE_TRAVERSE, IoStatusBlock, OBJ_CASE_INSENSITIVE,
    ObjectAttributes, UnicodeString, parse_file_id_both_dir_buffer,
};
use core::ffi::c_void;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

const ERROR_NO_MORE_FILES: u32 = 18;
const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xC000_003Au32 as i32;
const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const STATUS_NOT_A_DIRECTORY: i32 = 0xC000_0103u32 as i32;
const STATUS_FILE_IS_A_DIRECTORY: i32 = 0xC000_00BAu32 as i32;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtCreateFile(
        file_handle: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *mut ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *mut i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *mut c_void,
        ea_length: u32,
    ) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileType(h_file: *mut c_void) -> u32;
    fn GetFileInformationByHandle(
        h_file: *mut c_void,
        lp_file_information: *mut ByHandleFileInformation,
    ) -> i32;
    fn GetFileInformationByHandleEx(
        h_file: *mut c_void,
        file_information_class: u32,
        lp_file_information: *mut c_void,
        dw_buffer_size: u32,
    ) -> i32;
    fn ReOpenFile(
        h_original_file: *mut c_void,
        dw_desired_access: u32,
        dw_share_mode: u32,
        dw_flags_and_attributes: u32,
    ) -> *mut c_void;
    fn GetLastError() -> u32;
}

fn ntstatus_to_io(status: i32) -> io::Error {
    match status {
        STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND => {
            io::Error::new(ErrorKind::NotFound, format!("NTSTATUS 0x{:08x}", status as u32))
        }
        STATUS_ACCESS_DENIED => {
            io::Error::new(ErrorKind::PermissionDenied, format!("NTSTATUS 0x{:08x}", status as u32))
        }
        STATUS_NOT_A_DIRECTORY => {
            io::Error::new(ErrorKind::NotADirectory, format!("NTSTATUS 0x{:08x}", status as u32))
        }
        STATUS_FILE_IS_A_DIRECTORY => {
            io::Error::new(ErrorKind::IsADirectory, format!("NTSTATUS 0x{:08x}", status as u32))
        }
        _ => io::Error::other(format!("NtCreateFile failed with NTSTATUS 0x{:08x}", status as u32)),
    }
}

fn nt_open_relative(dir: &File, name: &str, expect_dir: bool) -> io::Result<File> {
    let mut wide: Vec<u16> = name.encode_utf16().collect();
    let byte_len = wide
        .len()
        .checked_mul(2)
        .and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "component name too long"))?;
    let mut uname = UnicodeString {
        length: byte_len,
        maximum_length: byte_len,
        buffer: wide.as_mut_ptr(),
    };
    let mut oa = ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: dir.as_raw_handle(),
        object_name: &raw mut uname,
        attributes: OBJ_CASE_INSENSITIVE,
        security_descriptor: core::ptr::null_mut(),
        security_quality_of_service: core::ptr::null_mut(),
    };
    let mut iosb = IoStatusBlock::default();
    let mut raw: *mut c_void = core::ptr::null_mut();
    let access = if expect_dir {
        FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE
    } else {
        FILE_READ_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE
    };
    let options = FILE_OPEN_REPARSE_POINT
        | FILE_SYNCHRONOUS_IO_NONALERT
        | if expect_dir { FILE_DIRECTORY_FILE } else { FILE_NON_DIRECTORY_FILE };
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `oa` borrows live `dir` handle and `uname` -> `wide` for the duration of `NtCreateFile`;
    // `raw` and `iosb` are valid out-pointers; `FILE_OPEN` opens existing targets only.
    let status = unsafe {
        NtCreateFile(
            &raw mut raw,
            access,
            &raw mut oa,
            &raw mut iosb,
            core::ptr::null_mut(),
            0,
            share,
            FILE_OPEN,
            options,
            core::ptr::null_mut(),
            0,
        )
    };
    if status < 0 || raw.is_null() {
        return Err(ntstatus_to_io(status));
    }
    // SAFETY: `raw` is a fresh owned Win32/NT handle returned by `NtCreateFile`.
    let file = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    // SAFETY: `file.as_raw_handle()` is live.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(io::Error::new(ErrorKind::InvalidInput, NOFOLLOW_REFUSAL_MSG));
    }
    let mut info = ByHandleFileInformation::default();
    // SAFETY: `file.as_raw_handle()` is live; `info` is a valid writable `BY_HANDLE_FILE_INFORMATION`.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &raw mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(io::Error::new(ErrorKind::InvalidInput, NOFOLLOW_REFUSAL_MSG));
    }
    let is_dir = (info.dw_file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if expect_dir && !is_dir {
        return Err(io::Error::new(ErrorKind::NotADirectory, "path is not a directory"));
    }
    if !expect_dir && is_dir {
        return Err(io::Error::new(ErrorKind::IsADirectory, "path is a directory"));
    }
    Ok(file)
}

pub(super) fn open_regular_at(dir: &File, name: &str) -> io::Result<File> {
    nt_open_relative(dir, name, false)
}

pub(super) fn open_child_dir_at(dir: &File, name: &str) -> io::Result<File> {
    nt_open_relative(dir, name, true)
}

pub(super) fn read_entries_at(dir: &File, max_entries: usize) -> io::Result<Vec<DirEntryInfo>> {
    // Reopen an independent directory handle on the SAME pinned kernel object via `ReOpenFile`
    // (zero path TOCTOU) so concurrent `Sync` `read_entries(&self)` calls never race on a shared
    // directory enumeration cursor.
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `dir.as_raw_handle()` is a live directory handle opened with full sharing;
    // `ReOpenFile` returns either `INVALID_HANDLE_VALUE` or a fresh owned handle.
    let raw_enum = unsafe {
        ReOpenFile(
            dir.as_raw_handle(),
            FILE_LIST_DIRECTORY | SYNCHRONIZE,
            share,
            0,
        )
    };
    if raw_enum == INVALID_HANDLE_VALUE || raw_enum.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw_enum` is a fresh owned Win32 handle returned by `ReOpenFile`.
    let enum_handle = unsafe { OwnedHandle::from_raw_handle(raw_enum) };

    // 64 KiB aligned buffer for `FILE_ID_BOTH_DIR_INFO` batches.
    let mut buf = vec![0u64; 8192];
    let byte_cap = buf.len() * size_of::<u64>();
    let mut out = Vec::new();
    let mut first = true;
    loop {
        let class = if first {
            FILE_ID_BOTH_DIRECTORY_RESTART_INFO
        } else {
            FILE_ID_BOTH_DIRECTORY_INFO
        };
        first = false;
        // SAFETY: `enum_handle.as_raw_handle()` is a live per-call directory handle and `buf` is
        // 8-byte aligned with capacity `byte_cap`.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                enum_handle.as_raw_handle(),
                class,
                buf.as_mut_ptr().cast::<c_void>(),
                byte_cap as u32,
            )
        };
        if ok == 0 {
            // SAFETY: reads thread-local Win32 error immediately after `GetFileInformationByHandleEx`.
            let code = unsafe { GetLastError() };
            if code == ERROR_NO_MORE_FILES {
                break;
            }
            return Err(io::Error::from_raw_os_error(code as i32));
        }
        // SAFETY: `buf` is a contiguous initialized slice of `byte_cap` bytes.
        let raw_bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), byte_cap) };
        let parsed = parse_file_id_both_dir_buffer(raw_bytes)?;
        for (name, attrs) in parsed {
            if name == "." || name == ".." {
                continue;
            }
            if out.len() >= max_entries {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("checkpoint directory exceeds {max_entries} entry limit"),
                ));
            }
            let kind = if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                DirEntryKind::Symlink
            } else if (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 {
                DirEntryKind::Directory
            } else {
                DirEntryKind::RegularFile
            };
            out.push(DirEntryInfo { name, kind });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}
