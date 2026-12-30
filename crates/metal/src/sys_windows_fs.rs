//! Windows (`x86_64-pc-windows-msvc`) filesystem, directory-relative `dir_ops`, and `FileLock`
//! FFI primitives (`CreateFileW`, `GetFileInformationByHandle`, `GetFileType`, `FlushFileBuffers`,
//! `GetFinalPathNameByHandleW`, `MoveFileExW`, `LockFileEx`, `UnlockFileEx`).

use crate::fs_ops::{FileId, FileStamp, OpenNofollowOptions};
use crate::win32_abi::{
    ByHandleFileInformation, ERROR_ACCESS_DENIED, ERROR_LOCK_VIOLATION, FILE_ATTRIBUTE_DIRECTORY,
    FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    FILE_TYPE_DISK, GENERIC_READ, INVALID_HANDLE_VALUE, LOCKFILE_EXCLUSIVE_LOCK,
    LOCKFILE_FAIL_IMMEDIATELY, NOFOLLOW_REFUSAL_MSG, OBJECT_BASIC_INFORMATION, OPEN_EXISTING,
    Overlapped, PublicObjectBasicInformation, VOLUME_NAME_GUID, handle_grants_positional_io,
    plan_open_nofollow_windows, plan_reopen_positional_io_windows, validate_win32_component,
};
use core::ffi::{CStr, c_void};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut c_void,
    ) -> *mut c_void;
    fn ReOpenFile(
        h_original_file: *mut c_void,
        dw_desired_access: u32,
        dw_share_mode: u32,
        dw_flags_and_attributes: u32,
    ) -> *mut c_void;
    fn GetFileInformationByHandle(
        h_file: *mut c_void,
        lp_file_information: *mut ByHandleFileInformation,
    ) -> i32;
    fn GetFileType(h_file: *mut c_void) -> u32;
    fn FlushFileBuffers(h_file: *mut c_void) -> i32;
    fn GetFinalPathNameByHandleW(
        h_file: *mut c_void,
        lpsz_file_path: *mut u16,
        cch_file_path: u32,
        dw_flags: u32,
    ) -> u32;
    fn CreateDirectoryW(lp_path_name: *const u16, lp_security_attributes: *mut c_void) -> i32;
    fn MoveFileExW(
        lp_existing_file_name: *const u16,
        lp_new_file_name: *const u16,
        dw_flags: u32,
    ) -> i32;
    fn DeleteFileW(lp_file_name: *const u16) -> i32;
    fn RemoveDirectoryW(lp_path_name: *const u16) -> i32;
    fn GetFileAttributesW(lp_file_name: *const u16) -> u32;
    fn SetFileAttributesW(lp_file_name: *const u16, dw_file_attributes: u32) -> i32;
    fn LockFileEx(
        h_file: *mut c_void,
        dw_flags: u32,
        dw_reserved: u32,
        n_number_of_bytes_to_lock_low: u32,
        n_number_of_bytes_to_lock_high: u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;
    fn UnlockFileEx(
        h_file: *mut c_void,
        dw_reserved: u32,
        n_number_of_bytes_to_unlock_low: u32,
        n_number_of_bytes_to_unlock_high: u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;
    fn GetLastError() -> u32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryObject(
        handle: *mut c_void,
        object_information_class: u32,
        object_information: *mut c_void,
        object_information_length: u32,
        return_length: *mut u32,
    ) -> i32;
}

fn to_wide(path: &Path) -> io::Result<Vec<u16>> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(io::Error::new(ErrorKind::InvalidInput, "path contains interior NUL"));
    }
    wide.push(0);
    Ok(wide)
}

fn nofollow_refusal() -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, NOFOLLOW_REFUSAL_MSG)
}

fn get_file_info_handle(handle: *mut c_void) -> io::Result<ByHandleFileInformation> {
    let mut info = ByHandleFileInformation::default();
    // SAFETY: `handle` is an open Win32 handle borrowed for this call; `info` is a valid 52-byte
    // writable `BY_HANDLE_FILE_INFORMATION`.
    let ok = unsafe { GetFileInformationByHandle(handle, &raw mut info) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

pub(crate) fn open_nofollow_windows(path: &Path, opts: OpenNofollowOptions) -> io::Result<File> {
    let wide = to_wide(path)?;
    let plan = plan_open_nofollow_windows(opts);
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; Win32 flags/access/disposition are valid
    // and never truncate before reparse-point verification.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            plan.access,
            share,
            core::ptr::null_mut(),
            plan.disposition,
            plan.flags,
            core::ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh valid Win32 handle returned by `CreateFileW`.
    let file = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    // SAFETY: `file.as_raw_handle()` is live; `GetFileType` queries handle class without side effects.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(nofollow_refusal());
    }
    let info = get_file_info_handle(file.as_raw_handle())?;
    if (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(nofollow_refusal());
    }
    let is_dir = (info.dw_file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if opts.directory && !is_dir {
        return Err(io::Error::new(ErrorKind::NotADirectory, "path is not a directory"));
    }
    if !opts.directory && is_dir {
        return Err(io::Error::new(ErrorKind::IsADirectory, "path is a directory"));
    }
    if plan.post_truncate {
        file.set_len(0)?;
    }
    Ok(file)
}

pub(crate) fn open_read_disk_windows(path: &Path) -> io::Result<File> {
    let wide = to_wide(path)?;
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; read-only open of existing file.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            share,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            core::ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh valid Win32 handle returned by `CreateFileW`.
    let file = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    // SAFETY: `file.as_raw_handle()` is live.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(nofollow_refusal());
    }
    Ok(file)
}

fn ensure_handle_grants_positional_io(handle: *mut c_void, write: bool) -> io::Result<()> {
    let mut info = PublicObjectBasicInformation::default();
    let mut return_len: u32 = 0;
    // SAFETY: `handle` is an open Win32 file handle borrowed for this call; `info` is a valid
    // writable 56-byte `PUBLIC_OBJECT_BASIC_INFORMATION` matching `OBJECT_BASIC_INFORMATION`.
    let status = unsafe {
        NtQueryObject(
            handle,
            OBJECT_BASIC_INFORMATION,
            (&raw mut info).cast::<c_void>(),
            size_of::<PublicObjectBasicInformation>() as u32,
            &raw mut return_len,
        )
    };
    if status < 0 || !handle_grants_positional_io(info.granted_access, write) {
        return Err(io::Error::from_raw_os_error(ERROR_ACCESS_DENIED as i32));
    }
    Ok(())
}

/// Reopen an existing file handle via `ReOpenFile` to obtain an independent kernel file object
/// with its own file position pointer (zero path TOCTOU; never mutates the caller's `&File` cursor
/// even under concurrent positional I/O or cloned handles).
///
/// Enforces original handle access rights via `NtQueryObject(ObjectBasicInformation)` before
/// calling `ReOpenFile` so read-only, write-only, and append-only handles cannot escalate access
/// through the file DACL.
///
/// # Precondition
/// Because `ReOpenFile` checks active Win32 sharing modes, `file` must have been opened with
/// compatible sharing flags (`FILE_SHARE_READ` / `FILE_SHARE_WRITE`, the default for `std::fs::File`
/// and `OpenNofollowOptions`). Handles opened with exclusive sharing (`share_mode(0)`) return a
/// sharing-violation error while leaving file contents and the caller's cursor unchanged.
pub(crate) fn reopen_for_positional_io_windows(file: &File, write: bool) -> io::Result<File> {
    ensure_handle_grants_positional_io(file.as_raw_handle(), write)?;
    let (access, share, flags) = plan_reopen_positional_io_windows(write);
    // SAFETY: `file.as_raw_handle()` is a live Win32 file handle whose granted access was verified
    // above; `ReOpenFile` returns either `INVALID_HANDLE_VALUE` or a fresh owned handle.
    let raw = unsafe { ReOpenFile(file.as_raw_handle(), access, share, flags) };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh valid Win32 handle returned by `ReOpenFile`.
    Ok(File::from(unsafe { OwnedHandle::from_raw_handle(raw) }))
}

pub(crate) fn file_id_windows(file: &File) -> io::Result<FileId> {
    let info = get_file_info_handle(file.as_raw_handle())?;
    Ok(FileId {
        dev: u64::from(info.dw_volume_serial_number),
        ino: (u64::from(info.n_file_index_high) << 32) | u64::from(info.n_file_index_low),
    })
}

fn open_metadata_info_windows(path: &Path, follow: bool) -> io::Result<ByHandleFileInformation> {
    let wide = to_wide(path)?;
    let mut flags = FILE_FLAG_BACKUP_SEMANTICS;
    if !follow {
        flags |= FILE_FLAG_OPEN_REPARSE_POINT;
    }
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; desired_access = 0 queries metadata only.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            share,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            flags,
            core::ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh valid Win32 handle returned by `CreateFileW`.
    let file = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    // SAFETY: `file.as_raw_handle()` is live.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(nofollow_refusal());
    }
    let info = get_file_info_handle(file.as_raw_handle())?;
    if !follow && (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(nofollow_refusal());
    }
    Ok(info)
}

fn info_to_file_id(info: &ByHandleFileInformation) -> FileId {
    FileId {
        dev: u64::from(info.dw_volume_serial_number),
        ino: (u64::from(info.n_file_index_high) << 32) | u64::from(info.n_file_index_low),
    }
}

fn info_to_file_stamp(info: &ByHandleFileInformation) -> FileStamp {
    let (mtime_sec, mtime_nsec) = info.ft_last_write_time.to_sec_nsec();
    let (ctime_sec, ctime_nsec) = info.ft_creation_time.to_sec_nsec();
    FileStamp {
        id: info_to_file_id(info),
        len: (u64::from(info.n_file_size_high) << 32) | u64::from(info.n_file_size_low),
        mtime_sec,
        mtime_nsec,
        ctime_sec,
        ctime_nsec,
    }
}

pub(crate) fn path_file_id_nofollow_windows(path: &Path) -> io::Result<FileId> {
    Ok(info_to_file_id(&open_metadata_info_windows(path, false)?))
}

pub(crate) fn path_file_id_follow_windows(path: &Path) -> io::Result<FileId> {
    Ok(info_to_file_id(&open_metadata_info_windows(path, true)?))
}

pub(crate) fn file_stamp_windows(file: &File) -> io::Result<FileStamp> {
    Ok(info_to_file_stamp(&get_file_info_handle(file.as_raw_handle())?))
}

pub(crate) fn path_file_stamp_windows(path: &Path) -> io::Result<FileStamp> {
    Ok(info_to_file_stamp(&open_metadata_info_windows(path, true)?))
}

pub(crate) fn ensure_writable_windows(path: &Path) -> io::Result<()> {
    const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
    const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
    let wide = to_wide(path)?;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path.
    let attrs = unsafe { GetFileAttributesW(wide.as_ptr()) };
    if attrs == INVALID_FILE_ATTRIBUTES {
        return Err(io::Error::last_os_error());
    }
    if (attrs & FILE_ATTRIBUTE_READONLY) != 0 {
        let cleared = attrs & !FILE_ATTRIBUTE_READONLY;
        // SAFETY: `wide` is NUL-terminated UTF-16 and `cleared` drops only `FILE_ATTRIBUTE_READONLY`.
        if unsafe { SetFileAttributesW(wide.as_ptr(), cleared) } == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub(crate) fn sync_dir_handle_windows(dir: &File) -> io::Result<()> {
    // SAFETY: `dir.as_raw_handle()` is a live Win32 directory handle.
    if unsafe { FlushFileBuffers(dir.as_raw_handle()) } != 0 {
        return Ok(());
    }
    // SAFETY: reads thread-local Win32 error immediately after `FlushFileBuffers`.
    let code = unsafe { GetLastError() };
    if code == ERROR_ACCESS_DENIED {
        // Explicit no-op on NTFS (journaled metadata) when directory flush lacks write privilege.
        return Ok(());
    }
    Err(io::Error::from_raw_os_error(code as i32))
}

pub(crate) fn sync_dir_windows(dir: &Path) -> io::Result<()> {
    let wide = to_wide(dir)?;
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is NUL-terminated UTF-16; opens directory handle with `FILE_FLAG_BACKUP_SEMANTICS`.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            share,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            core::ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh Win32 handle returned by `CreateFileW`.
    let handle = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    sync_dir_handle_windows(&handle)
}

// ---------------------------------------------------------------------------------------
// Directory-relative single-component operations (mirrors `crates/metal/src/dir_ops.rs`)

fn dir_child_wide(dir: &File, name: &CStr) -> io::Result<Vec<u16>> {
    let name_str = name
        .to_str()
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "non-UTF-8 file name"))?;
    validate_win32_component(name_str)?;

    let mut cap = 260u32;
    let mut buf = vec![0u16; cap as usize];
    loop {
        // SAFETY: `dir.as_raw_handle()` is live; `buf` holds `cap` writable `u16` units.
        let n = unsafe {
            GetFinalPathNameByHandleW(dir.as_raw_handle(), buf.as_mut_ptr(), cap, VOLUME_NAME_GUID)
        };
        if n == 0 {
            return Err(io::Error::last_os_error());
        }
        if n < cap {
            buf.truncate(n as usize);
            break;
        }
        cap = n.saturating_add(1);
        buf.resize(cap as usize, 0);
    }
    if !buf.ends_with(&[b'\\' as u16]) {
        buf.push(b'\\' as u16);
    }
    buf.extend(name_str.encode_utf16());
    buf.push(0);
    Ok(buf)
}

pub fn open_dir_at_nofollow(dir: &File, name: &CStr) -> io::Result<File> {
    let wide = dir_child_wide(dir, name)?;
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is a validated NUL-terminated volume-GUID child path.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            share,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            core::ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh valid Win32 handle.
    let file = File::from(unsafe { OwnedHandle::from_raw_handle(raw) });
    // SAFETY: `file.as_raw_handle()` is live.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(nofollow_refusal());
    }
    let info = get_file_info_handle(file.as_raw_handle())?;
    if (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(nofollow_refusal());
    }
    if (info.dw_file_attributes & FILE_ATTRIBUTE_DIRECTORY) == 0 {
        return Err(io::Error::new(ErrorKind::NotADirectory, "path is not a directory"));
    }
    Ok(file)
}

pub fn create_dir_at_private(dir: &File, name: &CStr) -> io::Result<()> {
    let wide = dir_child_wide(dir, name)?;
    // SAFETY: `wide` is a validated NUL-terminated volume-GUID child path.
    if unsafe { CreateDirectoryW(wide.as_ptr(), core::ptr::null_mut()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn rename_exclusive_at(
    from_dir: &File,
    from_name: &CStr,
    to_dir: &File,
    to_name: &CStr,
) -> io::Result<()> {
    let from_wide = dir_child_wide(from_dir, from_name)?;
    let to_wide = dir_child_wide(to_dir, to_name)?;
    // SAFETY: Both paths are NUL-terminated UTF-16 volume-GUID paths; flags == 0 refuses overwrite.
    if unsafe { MoveFileExW(from_wide.as_ptr(), to_wide.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn unlink_at(dir: &File, name: &CStr) -> io::Result<()> {
    let wide = dir_child_wide(dir, name)?;
    // SAFETY: `wide` is a validated NUL-terminated volume-GUID child path.
    if unsafe { DeleteFileW(wide.as_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn remove_empty_dir_at(dir: &File, name: &CStr) -> io::Result<()> {
    let wide = dir_child_wide(dir, name)?;
    let verified = open_dir_at_nofollow(dir, name)?;
    drop(verified);
    // SAFETY: `wide` is a validated NUL-terminated volume-GUID child path.
    if unsafe { RemoveDirectoryW(wide.as_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// FileLock via LockFileEx / UnlockFileEx

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FileLockKind {
    Shared,
    Exclusive,
}

#[derive(Debug)]
pub struct FileLock {
    file: File,
    kind: FileLockKind,
}

impl FileLock {
    pub fn try_lock_file(file: File, kind: FileLockKind) -> io::Result<Self> {
        let info = get_file_info_handle(file.as_raw_handle())?;
        if (info.dw_file_attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "lock target is not a regular file",
            ));
        }
        let flags = match kind {
            FileLockKind::Shared => LOCKFILE_FAIL_IMMEDIATELY,
            FileLockKind::Exclusive => LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK,
        };
        let mut ov = Overlapped::default();
        // SAFETY: `file.as_raw_handle()` is live; `ov` is a valid 32-byte zeroed `OVERLAPPED`.
        let ok = unsafe { LockFileEx(file.as_raw_handle(), flags, 0, u32::MAX, u32::MAX, &raw mut ov) };
        if ok == 0 {
            // SAFETY: reads thread-local Win32 error immediately after `LockFileEx`.
            let code = unsafe { GetLastError() };
            if code == ERROR_LOCK_VIOLATION {
                return Err(io::Error::new(
                    ErrorKind::WouldBlock,
                    io::Error::from_raw_os_error(code as i32),
                ));
            }
            return Err(io::Error::from_raw_os_error(code as i32));
        }
        Ok(Self { file, kind })
    }

    pub fn try_lock_exclusive(path: &Path) -> io::Result<Self> {
        let file = OpenNofollowOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)?;
        Self::try_lock_file(file, FileLockKind::Exclusive)
    }

    pub fn try_lock_shared(path: &Path) -> io::Result<Self> {
        let file = match OpenNofollowOptions::new().read(true).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => OpenNofollowOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .open(path)?,
            Err(e) => return Err(e),
        };
        Self::try_lock_file(file, FileLockKind::Shared)
    }

    pub const fn kind(&self) -> FileLockKind {
        self.kind
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let mut ov = Overlapped::default();
        // SAFETY: `self.file.as_raw_handle()` holds the byte-range lock acquired in `try_lock_file`.
        let _ = unsafe { UnlockFileEx(self.file.as_raw_handle(), 0, u32::MAX, u32::MAX, &raw mut ov) };
    }
}

pub fn nofile_limit() -> Option<(u64, u64)> {
    None
}
