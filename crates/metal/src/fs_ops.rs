//! Cross-platform safe filesystem helpers (`crates/metal::sys::fs`).
//!
//! Confines all OS-specific file opening (`O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT`),
//! cursor-independent positional I/O (`read_at`/`write_at` on Unix; independent `ReOpenFile`
//! `seek_read`/`seek_write` handles on Windows), file identity (`FileId` /
//! `FileStamp`), directory fsync (`sync_dir`), permissions, and mapped-file overwrite error
//! formatting inside `crates/metal` so `crates/rustymetal` stays `#![deny(unsafe_code)]` with
//! zero `std::os::{unix,fd}` imports in production code.

use crate::{Error, Result};
pub use crate::checkpoint_dir::{
    CheckpointDir, DirEntryInfo, DirEntryKind, validate_single_component,
};
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::Path;

/// Maximum bytes transferred per single positional read/write syscall (`1 GiB`).
const MAX_IO_CHUNK: usize = 1 << 30;

/// Windows `ERROR_USER_MAPPED_FILE` (`1224`): renaming over a memory-mapped file fails on Windows.
pub const ERROR_USER_MAPPED_FILE: i32 = 1224;

/// Pinned refusal message for symlink/reparse point or non-disk handle rejection.
pub const NOFOLLOW_REFUSAL_MSG: &str = "refused symlink/reparse point or non-disk handle";

/// Cross-platform stable file identity `(device / volume serial, inode / file index)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
}

/// Cross-platform file stamp `(FileId, len, mtime, ctime)` for detecting external file replacement.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub id: FileId,
    pub len: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

/// Options builder for safe symlink/reparse-refusing opens (`O_NOFOLLOW` on Unix;
/// `FILE_FLAG_OPEN_REPARSE_POINT` + handle/type verification on Windows).
#[derive(Copy, Clone, Debug)]
pub struct OpenNofollowOptions {
    pub(crate) read: bool,
    pub(crate) write: bool,
    pub(crate) append: bool,
    pub(crate) create: bool,
    pub(crate) create_new: bool,
    pub(crate) truncate: bool,
    pub(crate) directory: bool,
    pub(crate) nonblock: bool,
    pub(crate) mode: Option<u32>,
}

impl Default for OpenNofollowOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenNofollowOptions {
    pub const fn new() -> Self {
        Self {
            read: false,
            write: false,
            append: false,
            create: false,
            create_new: false,
            truncate: false,
            directory: false,
            nonblock: false,
            mode: None,
        }
    }

    pub const fn read(mut self, read: bool) -> Self {
        self.read = read;
        self
    }

    pub const fn write(mut self, write: bool) -> Self {
        self.write = write;
        self
    }

    pub const fn append(mut self, append: bool) -> Self {
        self.append = append;
        self
    }

    pub const fn create(mut self, create: bool) -> Self {
        self.create = create;
        self
    }

    pub const fn create_new(mut self, create_new: bool) -> Self {
        self.create_new = create_new;
        self
    }

    pub const fn truncate(mut self, truncate: bool) -> Self {
        self.truncate = truncate;
        self
    }

    pub const fn directory(mut self, directory: bool) -> Self {
        self.directory = directory;
        self
    }

    pub const fn nonblock(mut self, nonblock: bool) -> Self {
        self.nonblock = nonblock;
        self
    }

    pub const fn mode(mut self, mode: u32) -> Self {
        self.mode = Some(mode);
        self
    }

    /// Open `path` refusing symlinks/reparse points (and non-disk handles on Windows).
    pub fn open(&self, path: &Path) -> io::Result<File> {
        open_nofollow_impl(path, *self)
    }
}

/// Open an existing regular file read-only without following symlinks/reparse points
/// (and non-blocking on Unix to avoid hanging on FIFOs).
pub fn open_nofollow(path: &Path) -> io::Result<File> {
    OpenNofollowOptions::new().read(true).nonblock(true).open(path)
}

/// Open an existing directory without following symlinks/reparse points.
pub fn open_dir_nofollow(path: &Path) -> io::Result<File> {
    OpenNofollowOptions::new()
        .read(true)
        .directory(true)
        .nonblock(true)
        .open(path)
}

/// Open a regular file read-only with non-blocking semantics (follows symlinks if caller intends
/// normal model/media path resolution, avoiding FIFO hangs on Unix).
pub fn open_read_nonblock(path: &Path) -> io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(crate::posix_consts::O_NONBLOCK | crate::posix_consts::O_CLOEXEC)
            .open(path)
    }
    #[cfg(windows)]
    {
        crate::sys::open_read_disk_windows(path)
    }
}

#[cfg(unix)]
fn open_nofollow_impl(path: &Path, opts: OpenNofollowOptions) -> io::Result<File> {
    use crate::posix_consts::{O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK};
    use std::os::unix::fs::OpenOptionsExt;

    let mut oo = fs::OpenOptions::new();
    oo.read(opts.read)
        .write(opts.write)
        .append(opts.append)
        .create(opts.create)
        .create_new(opts.create_new)
        .truncate(opts.truncate);
    if let Some(m) = opts.mode {
        oo.mode(m);
    }
    let mut flags = O_NOFOLLOW | O_CLOEXEC;
    if opts.nonblock {
        flags |= O_NONBLOCK;
    }
    if opts.directory {
        flags |= O_DIRECTORY;
    }
    oo.custom_flags(flags).open(path)
}

#[cfg(windows)]
fn open_nofollow_impl(path: &Path, opts: OpenNofollowOptions) -> io::Result<File> {
    crate::sys::open_nofollow_windows(path, opts)
}

/// Returns `true` when `err` indicates symlink/reparse-point or non-disk refusal from `open_nofollow`.
pub fn is_nofollow_err(err: &io::Error) -> bool {
    #[cfg(unix)]
    if err.raw_os_error() == Some(crate::posix_consts::ERRNO_ELOOP) {
        return true;
    }
    err.kind() == ErrorKind::InvalidInput && err.to_string() == NOFOLLOW_REFUSAL_MSG
}

/// Returns `true` when an `io::Error` from `clone_file_exclusive` should fall back to streaming copy.
pub fn is_clone_fallback_err(err: &io::Error) -> bool {
    if err.kind() == ErrorKind::Unsupported || err.kind() == ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(unix)]
    {
        use crate::posix_consts::{ERRNO_ENOSYS, ERRNO_ENOTSUP};
        matches!(
            err.raw_os_error(),
            Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS)
        )
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Returns `true` when `err` is Windows `ERROR_USER_MAPPED_FILE` (`1224`).
pub fn is_user_mapped_file_err(err: &io::Error) -> bool {
    cfg!(windows) && err.raw_os_error() == Some(ERROR_USER_MAPPED_FILE)
}

/// Format a rename/replace I/O error, surfacing the pinned Windows `ERROR_USER_MAPPED_FILE`
/// diagnostic whenever replacing a memory-mapped file fails with error `1224`.
pub fn format_replace_io_err(dst: &Path, err: io::Error) -> Error {
    if is_user_mapped_file_err(&err) {
        return Error::Io(format!(
            "{}: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)",
            dst.display()
        ));
    }
    Error::Io(format!("{}: {err}", dst.display()))
}

/// Atomically replace `dst` with `src`, formatting Windows `ERROR_USER_MAPPED_FILE` (`1224`)
/// with the pinned diagnostic string.
pub fn rename_replacing(src: &Path, dst: &Path) -> Result<()> {
    fs::rename(src, dst).map_err(|e| {
        if is_user_mapped_file_err(&e) {
            Error::Io(format!(
                "{}: cannot replace file while memory-mapped on Windows (ERROR_USER_MAPPED_FILE)",
                dst.display()
            ))
        } else {
            Error::Io(format!("{} -> {}: {e}", src.display(), dst.display()))
        }
    })
}

/// Stable file identity `(dev, ino)` for an already-open file handle.
pub fn file_id(file: &File) -> io::Result<FileId> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = file.metadata()?;
        Ok(FileId { dev: m.dev(), ino: m.ino() })
    }
    #[cfg(windows)]
    {
        crate::sys::file_id_windows(file)
    }
}

/// Stable file identity `(dev, ino)` for `path` without following symlinks / reparse points.
pub fn path_file_id_nofollow(path: &Path) -> io::Result<FileId> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = fs::symlink_metadata(path)?;
        Ok(FileId { dev: m.dev(), ino: m.ino() })
    }
    #[cfg(windows)]
    {
        crate::sys::path_file_id_nofollow_windows(path)
    }
}

/// Stable file identity `(dev, ino)` for `path` following symlinks (like `std::fs::metadata`).
pub fn path_file_id(path: &Path) -> io::Result<FileId> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = fs::metadata(path)?;
        Ok(FileId { dev: m.dev(), ino: m.ino() })
    }
    #[cfg(windows)]
    {
        crate::sys::path_file_id_follow_windows(path)
    }
}

/// Full file identity and timestamp stamp for detecting external modification/replacement.
pub fn file_stamp(file: &File) -> io::Result<FileStamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = file.metadata()?;
        Ok(FileStamp {
            id: FileId { dev: m.dev(), ino: m.ino() },
            len: m.len(),
            mtime_sec: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime_sec: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        })
    }
    #[cfg(windows)]
    {
        crate::sys::file_stamp_windows(file)
    }
}

/// Full file identity and timestamp stamp for `path` (following symlinks like `std::fs::metadata`).
pub fn path_file_stamp(path: &Path) -> io::Result<FileStamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = fs::metadata(path)?;
        Ok(FileStamp {
            id: FileId { dev: m.dev(), ino: m.ino() },
            len: m.len(),
            mtime_sec: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime_sec: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        })
    }
    #[cfg(windows)]
    {
        crate::sys::path_file_stamp_windows(path)
    }
}

fn read_at_raw(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let take = buf.len().min(MAX_IO_CHUNK);
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(&mut buf[..take], offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(&mut buf[..take], offset)
    }
}

fn write_at_raw(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    let take = buf.len().min(MAX_IO_CHUNK);
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_at(&buf[..take], offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_write(&buf[..take], offset)
    }
}

/// Single positional read at `offset` (capped at `1 GiB`), never mutating the caller handle cursor.
///
/// On Windows, reopens `file` via `ReOpenFile` after verifying the handle's granted `FILE_READ_DATA`
/// right (`NtQueryObject`), requiring compatible Win32 sharing flags on `file` (`FILE_SHARE_READ`,
/// default for `std::fs::File` and `OpenNofollowOptions`).
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    if buf.is_empty() {
        return Ok(0);
    }
    #[cfg(windows)]
    {
        let independent = crate::sys::reopen_for_positional_io_windows(file, false)?;
        read_at_raw(&independent, buf, offset)
    }
    #[cfg(unix)]
    {
        read_at_raw(file, buf, offset)
    }
}

/// Single positional write at `offset` (capped at `1 GiB`), never mutating the caller handle cursor.
///
/// On Windows, reopens `file` via `ReOpenFile` after verifying the handle's granted `FILE_WRITE_DATA`
/// right (`NtQueryObject`), requiring compatible Win32 sharing flags on `file` (`FILE_SHARE_WRITE`,
/// default for `std::fs::File` and `OpenNofollowOptions`).
pub fn write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    if buf.is_empty() {
        return Ok(0);
    }
    #[cfg(windows)]
    {
        let independent = crate::sys::reopen_for_positional_io_windows(file, true)?;
        write_at_raw(&independent, buf, offset)
    }
    #[cfg(unix)]
    {
        write_at_raw(file, buf, offset)
    }
}

fn read_exact_at_loop(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let take = buf.len().min(MAX_IO_CHUNK);
        match read_at_raw(file, &mut buf[..take], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("unexpected EOF at offset {offset}"),
                ));
            }
            Ok(n) => {
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidInput, "read_exact_at offset overflow")
                })?;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Positional read of exactly `buf.len()` bytes starting at `offset` in `<= 1 GiB` chunks,
/// never mutating the caller handle cursor (see [`read_at`] for Windows sharing preconditions).
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        let independent = crate::sys::reopen_for_positional_io_windows(file, false)?;
        read_exact_at_loop(&independent, buf, offset)
    }
    #[cfg(unix)]
    {
        read_exact_at_loop(file, buf, offset)
    }
}

fn write_all_at_loop(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let take = buf.len().min(MAX_IO_CHUNK);
        match write_at_raw(file, &buf[..take], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    format!("write_all_at returned 0 bytes at offset {offset}"),
                ));
            }
            Ok(n) => {
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidInput, "write_all_at offset overflow")
                })?;
                buf = &buf[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Positional write of all `buf` bytes starting at `offset` in `<= 1 GiB` chunks,
/// never mutating the caller handle cursor (see [`write_at`] for Windows sharing preconditions).
pub fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        let independent = crate::sys::reopen_for_positional_io_windows(file, true)?;
        write_all_at_loop(&independent, buf, offset)
    }
    #[cfg(unix)]
    {
        write_all_at_loop(file, buf, offset)
    }
}

/// Flush directory metadata to durable storage.
///
/// On Unix, opens `dir` and calls `sync_all()`. On Windows, opens `dir` with
/// `FILE_FLAG_BACKUP_SEMANTICS` and calls `FlushFileBuffers`, treating `ERROR_ACCESS_DENIED` as
/// an explicit no-op (NTFS is journaled) and propagating all other OS errors.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()
    }
    #[cfg(windows)]
    {
        crate::sys::sync_dir_windows(dir)
    }
}

/// Flush an already-open directory handle (`sync_all` on Unix; `FlushFileBuffers` with
/// `ERROR_ACCESS_DENIED` no-op on Windows).
pub fn sync_dir_file(dir: &File) -> io::Result<()> {
    #[cfg(unix)]
    {
        dir.sync_all()
    }
    #[cfg(windows)]
    {
        crate::sys::sync_dir_handle_windows(dir)
    }
}

/// Create a private directory (`0o700` on Unix; inherits parent/user ACLs on Windows).
pub fn create_dir_private(path: &Path, recursive: bool) -> io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(recursive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(path)
}

/// Apply POSIX permission bits to `path` (`no-op` on Windows; user ACLs govern access).
pub fn set_mode(path: &Path, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
        Ok(())
    }
}

/// Apply POSIX permission bits to an open `file` (`no-op` on Windows).
pub fn set_file_mode(file: &File, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (file, mode);
        Ok(())
    }
}

/// Extract POSIX permission mode bits (`0o7777`) from metadata (`0o444` / `0o644` fallback on Windows).
pub fn permissions_mode(meta: &fs::Metadata) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode()
    }
    #[cfg(not(unix))]
    {
        if meta.permissions().readonly() { 0o444 } else { 0o644 }
    }
}

/// Ensure `path` has owner-write permission (adds `0o200` on Unix; clears read-only bit on Windows).
pub fn ensure_writable(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let md = fs::symlink_metadata(path)?;
        let mode = md.permissions().mode();
        if mode & 0o200 == 0 {
            fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o200))?;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        crate::sys::ensure_writable_windows(path)
    }
}

/// Create a symbolic link at `dst` pointing to `src` (Unix only; returns the pinned
/// `Error::Unsupported` on Windows).
pub fn create_symlink(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst)
            .map_err(|e| Error::Io(format!("{}: {e}", dst.display())))
    }
    #[cfg(not(unix))]
    {
        let _ = (src, dst);
        Err(Error::Unsupported("exporting symbolic links is unsupported on Windows".into()))
    }
}

/// Create a symbolic link at `dst` pointing to `src`, returning `io::Result<()>` for callers
/// injecting custom symlink hooks (Unix creates symlink; Windows returns `ErrorKind::Unsupported`).
pub fn create_symlink_io(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst)
    }
    #[cfg(not(unix))]
    {
        let _ = (src, dst);
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "exporting symbolic links is unsupported on Windows",
        ))
    }
}

/// Query the absolute Windows system directory (`System32`); `None` on Unix.
pub fn system_directory() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        crate::sys::system_directory_windows()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Resolve an absolute Windows per-user LocalAppData root from `LOCALAPPDATA` or `USERPROFILE`.
/// Rejects empty or relative paths so callers never fall back into the current working directory.
pub fn windows_local_app_data_root_from(
    local_app_data: Option<&Path>,
    user_profile: Option<&Path>,
) -> Option<std::path::PathBuf> {
    if let Some(local) =
        local_app_data.filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
    {
        return Some(local.to_path_buf());
    }
    user_profile
        .filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
        .map(|p| p.join("AppData").join("Local"))
}

/// Shared per-user absolute `%LOCALAPPDATA%` root on Windows (`None` on Unix).
/// Falls back to `%USERPROFILE%\AppData\Local` when `LOCALAPPDATA` is absent/invalid.
pub fn windows_local_app_data_root() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from);
        let profile = std::env::var_os("USERPROFILE").map(std::path::PathBuf::from);
        windows_local_app_data_root_from(local.as_deref(), profile.as_deref())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(test)]
#[path = "fs_ops_tests.rs"]
mod tests;
