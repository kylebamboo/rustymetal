//! Unix (`macOS` / `Linux`) handle-relative pinned directory operations (`openat`, `fdopendir`,
//! `readdir`, `fstatat(AT_SYMLINK_NOFOLLOW)`).

use super::{DirEntryInfo, DirEntryKind};
use crate::posix_consts::{O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK};
#[cfg(target_os = "linux")]
use core::ffi::c_long;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::offset_of;
use std::ffi::CString;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

const O_RDONLY: c_int = 0;

#[cfg(target_os = "macos")]
const AT_SYMLINK_NOFOLLOW: c_int = 0x0020;
#[cfg(target_os = "linux")]
const AT_SYMLINK_NOFOLLOW: c_int = 0x0100;

const S_IFMT: u32 = 0o170_000;
const S_IFREG: u32 = 0o100_000;
const S_IFDIR: u32 = 0o040_000;
const S_IFLNK: u32 = 0o120_000;

#[repr(C)]
struct DirStream {
    _opaque: [u8; 0],
}

/// Platform `struct dirent` prefix (`d_name` offset matches macOS `DARWIN_FEATURE_64_BIT_INODE`
/// and glibc Linux `x86_64` / `aarch64`).
#[cfg(target_os = "macos")]
#[repr(C)]
struct Dirent {
    d_ino: u64,
    d_seekoff: u64,
    d_reclen: u16,
    d_namlen: u16,
    d_type: u8,
    d_name: [c_char; 1024],
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Dirent {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [c_char; 256],
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Default)]
struct StatBuf {
    st_dev: i32,
    st_mode: u16,
    st_nlink: u16,
    st_ino: u64,
    st_uid: u32,
    st_gid: u32,
    st_rdev: i32,
    st_atimespec: [i64; 2],
    st_mtimespec: [i64; 2],
    st_ctimespec: [i64; 2],
    st_birthtimespec: [i64; 2],
    st_size: i64,
    st_blocks: i64,
    st_blksize: i32,
    st_flags: u32,
    st_gen: u32,
    st_lspare: i32,
    st_qspare: [i64; 2],
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
#[derive(Default)]
struct StatBuf {
    st_dev: u64,
    st_ino: u64,
    st_nlink: u64,
    st_mode: u32,
    st_uid: u32,
    st_gid: u32,
    __pad0: i32,
    st_rdev: u64,
    st_size: i64,
    st_blksize: i64,
    st_blocks: i64,
    st_atime: i64,
    st_atime_nsec: i64,
    st_mtime: i64,
    st_mtime_nsec: i64,
    st_ctime: i64,
    st_ctime_nsec: i64,
    __unused: [i64; 3],
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[repr(C)]
#[derive(Default)]
struct StatBuf {
    st_dev: u64,
    st_ino: u64,
    st_mode: u32,
    st_nlink: u32,
    st_uid: u32,
    st_gid: u32,
    st_rdev: u64,
    __pad1: u64,
    st_size: i64,
    st_blksize: i32,
    __pad2: i32,
    st_blocks: i64,
    st_atime: i64,
    st_atime_nsec: i64,
    st_mtime: i64,
    st_mtime_nsec: i64,
    st_ctime: i64,
    st_ctime_nsec: i64,
    __unused: [i32; 2],
}

#[cfg(target_os = "macos")]
const _: () = {
    assert!(size_of::<StatBuf>() == 144);
    assert!(offset_of!(StatBuf, st_mode) == 4);
    assert!(offset_of!(Dirent, d_name) == 21);
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const _: () = {
    assert!(size_of::<StatBuf>() == 144);
    assert!(offset_of!(StatBuf, st_mode) == 24);
};
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const _: () = {
    assert!(size_of::<StatBuf>() == 128);
    assert!(offset_of!(StatBuf, st_mode) == 16);
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_NEWFSTATAT: c_long = 262;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const SYS_NEWFSTATAT: c_long = 79;

#[cfg_attr(target_os = "macos", link(name = "System"))]
unsafe extern "C" {
    fn openat(dirfd: c_int, path: *const c_char, oflag: c_int, ...) -> c_int;
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    #[link_name = "fdopendir$INODE64"]
    fn fdopendir(fd: c_int) -> *mut DirStream;
    #[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
    fn fdopendir(fd: c_int) -> *mut DirStream;
    fn closedir(dirp: *mut DirStream) -> c_int;
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    #[link_name = "readdir$INODE64"]
    fn readdir_raw(dirp: *mut DirStream) -> *mut Dirent;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[link_name = "readdir"]
    fn readdir_raw(dirp: *mut DirStream) -> *mut Dirent;
    #[cfg(target_os = "linux")]
    #[link_name = "readdir"]
    fn readdir_raw(dirp: *mut DirStream) -> *mut Dirent;
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    #[link_name = "fstatat$INODE64"]
    fn fstatat_raw(dirfd: c_int, path: *const c_char, buf: *mut StatBuf, flag: c_int) -> c_int;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[link_name = "fstatat"]
    fn fstatat_raw(dirfd: c_int, path: *const c_char, buf: *mut StatBuf, flag: c_int) -> c_int;
    #[cfg(target_os = "linux")]
    fn syscall(num: c_long, ...) -> c_long;
    #[cfg(target_os = "macos")]
    fn __error() -> *mut c_int;
    #[cfg(target_os = "linux")]
    fn __errno_location() -> *mut c_int;
}

/// Invoke `SYS_newfstatat` directly through libc `syscall()` on Linux so wheels stay compatible
/// with `manylinux_2_28` (glibc 2.28, which does not export bare `fstatat`).
#[cfg(target_os = "linux")]
unsafe fn fstatat_raw(dirfd: c_int, path: *const c_char, buf: *mut StatBuf, flag: c_int) -> c_int {
    // SAFETY: Caller upholds valid live `dirfd`, NUL-terminated `path`, and writable `StatBuf`.
    let rc = unsafe { syscall(SYS_NEWFSTATAT, c_long::from(dirfd), path, buf, c_long::from(flag)) };
    rc as c_int
}

fn reset_errno() {
    // SAFETY: `__error` / `__errno_location` returns the calling thread's writable errno slot.
    unsafe {
        #[cfg(target_os = "macos")]
        {
            *__error() = 0;
        }
        #[cfg(target_os = "linux")]
        {
            *__errno_location() = 0;
        }
    }
}

fn read_errno() -> c_int {
    // SAFETY: `__error` / `__errno_location` returns the calling thread's errno slot.
    unsafe {
        #[cfg(target_os = "macos")]
        {
            *__error()
        }
        #[cfg(target_os = "linux")]
        {
            *__errno_location()
        }
    }
}

struct DirStreamGuard(*mut DirStream);
impl Drop for DirStreamGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `fdopendir` and is closed exactly once.
            let _ = unsafe { closedir(self.0) };
        }
    }
}

fn to_cstring(name: &str) -> io::Result<CString> {
    CString::new(name).map_err(|_| io::Error::new(ErrorKind::InvalidInput, "component contains NUL"))
}

pub(super) fn open_regular_at(dir: &File, name: &str) -> io::Result<File> {
    let cname = to_cstring(name)?;
    // SAFETY: `dir` is a live directory fd, `cname` is a NUL-terminated single component,
    // and `O_CREAT` is omitted so no variadic mode argument is read.
    let fd = unsafe {
        openat(
            dir.as_raw_fd(),
            cname.as_ptr(),
            O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh owned descriptor returned by `openat`.
    let file = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("checkpoint entry {name:?} is not a regular file"),
        ));
    }
    Ok(file)
}

pub(super) fn open_child_dir_at(dir: &File, name: &str) -> io::Result<File> {
    let cname = to_cstring(name)?;
    crate::dir_ops::open_dir_at_nofollow(dir, &cname)
}

fn classify_entry_at(dirfd: c_int, cname: *const c_char) -> io::Result<DirEntryKind> {
    let mut st = StatBuf::default();
    // SAFETY: `dirfd` is a live directory fd, `cname` is a NUL-terminated dirent name, and `st` is writable.
    let rc = unsafe { fstatat_raw(dirfd, cname, &raw mut st, AT_SYMLINK_NOFOLLOW) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let mode = u32::from(st.st_mode) & S_IFMT;
    Ok(match mode {
        S_IFREG => DirEntryKind::RegularFile,
        S_IFDIR => DirEntryKind::Directory,
        S_IFLNK => DirEntryKind::Symlink,
        _ => DirEntryKind::Other,
    })
}

pub(super) fn read_entries_at(dir: &File, max_entries: usize) -> io::Result<Vec<DirEntryInfo>> {
    // Open an independent fd referring to the SAME pinned directory inode via `openat(dirfd, ".")`.
    // SAFETY: `dir` is a live directory fd; `c"."` resolves inside that pinned directory inode.
    let dup_fd = unsafe {
        openat(
            dir.as_raw_fd(),
            c".".as_ptr(),
            O_RDONLY | O_DIRECTORY | O_CLOEXEC,
        )
    };
    if dup_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: Ownership of `dup_fd` transfers to `fdopendir`; on failure we close it via `OwnedFd`.
    let raw_stream = unsafe { fdopendir(dup_fd) };
    if raw_stream.is_null() {
        let err = io::Error::last_os_error();
        // SAFETY: `fdopendir` failed, so `dup_fd` is still owned by us.
        drop(unsafe { OwnedFd::from_raw_fd(dup_fd) });
        return Err(err);
    }
    let _guard = DirStreamGuard(raw_stream);
    let _ = core::ptr::null::<c_void>();

    let mut out = Vec::new();
    loop {
        reset_errno();
        // SAFETY: `raw_stream` is a live `DIR*` owned by `_guard`.
        let ent = unsafe { readdir_raw(raw_stream) };
        if ent.is_null() {
            let err = read_errno();
            if err != 0 {
                return Err(io::Error::from_raw_os_error(err));
            }
            break;
        }
        // SAFETY: `ent` is non-null and its `d_name` field is NUL-terminated per POSIX `readdir`.
        let cname_ptr = unsafe { (&raw const (*ent).d_name).cast::<c_char>() };
        // SAFETY: `cname_ptr` points to a NUL-terminated string valid until the next `readdir`/`closedir`.
        let bytes = unsafe { CStr::from_ptr(cname_ptr) }.to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        if out.len() >= max_entries {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("checkpoint directory exceeds {max_entries} entry limit"),
            ));
        }
        let name = core::str::from_utf8(bytes)
            .map_err(|_| io::Error::new(ErrorKind::InvalidData, "non-UTF-8 checkpoint entry name"))?
            .to_string();
        let kind = classify_entry_at(dir.as_raw_fd(), cname_ptr)?;
        out.push(DirEntryInfo { name, kind });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}
