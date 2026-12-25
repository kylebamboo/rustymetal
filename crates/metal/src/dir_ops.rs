//! Directory-relative filesystem operations for single path components.

use crate::posix_consts::{AT_REMOVEDIR, O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW};
use core::ffi::{CStr, c_char, c_int, c_uint};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

#[cfg(target_os = "macos")]
type Mode = u16;
#[cfg(target_os = "linux")]
type Mode = u32;

#[cfg_attr(target_os = "macos", link(name = "System"))]
unsafe extern "C" {
    fn openat(dirfd: c_int, path: *const c_char, oflag: c_int, ...) -> c_int;
    fn mkdirat(dirfd: c_int, path: *const c_char, mode: Mode) -> c_int;
    fn unlinkat(dirfd: c_int, path: *const c_char, flags: c_int) -> c_int;

    #[cfg(target_os = "macos")]
    fn renameatx_np(
        fromfd: c_int,
        from: *const c_char,
        tofd: c_int,
        to: *const c_char,
        flags: c_uint,
    ) -> c_int;
    #[cfg(target_os = "linux")]
    fn renameat2(
        fromfd: c_int,
        from: *const c_char,
        tofd: c_int,
        to: *const c_char,
        flags: c_uint,
    ) -> c_int;
}

fn validate_component(name: &CStr) -> io::Result<()> {
    let bytes = name.to_bytes();
    if matches!(bytes, b"" | b"." | b"..") || bytes.contains(&b'/') {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected a single file name",
        ));
    }
    Ok(())
}

fn check_status(status: c_int) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Open a child directory by name without following symbolic links. The kernel can
/// report `ELOOP` or `ENOTDIR` for a symbolic link.
pub fn open_dir_at_nofollow(dir: &File, name: &CStr) -> io::Result<File> {
    const O_RDONLY: c_int = 0;
    validate_component(name)?;
    // SAFETY: The descriptor and C string remain live. The flags require a directory
    // and omit O_CREAT, so openat needs no variadic mode argument.
    let fd = unsafe {
        openat(
            dir.as_raw_fd(),
            name.as_ptr(),
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: A successful openat returns a fresh descriptor owned by this call.
    Ok(File::from(unsafe { OwnedFd::from_raw_fd(fd) }))
}

/// Create a child directory with mode 0700, subject to the process umask.
pub fn create_dir_at_private(dir: &File, name: &CStr) -> io::Result<()> {
    validate_component(name)?;
    // SAFETY: The descriptor and validated single-component C string remain live.
    check_status(unsafe { mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o700) })
}

/// Atomically move an entry between open directories, refusing an occupied destination.
pub fn rename_exclusive_at(
    from_dir: &File,
    from_name: &CStr,
    to_dir: &File,
    to_name: &CStr,
) -> io::Result<()> {
    validate_component(from_name)?;
    validate_component(to_name)?;
    #[cfg(target_os = "macos")]
    let (rename, flag) = (renameatx_np, 0x0000_0004); // RENAME_EXCL
    #[cfg(target_os = "linux")]
    let (rename, flag) = (renameat2, 1); // RENAME_NOREPLACE
    // SAFETY: Both descriptors and validated C strings remain live. The flag makes the
    // kernel refuse an occupied destination atomically.
    check_status(unsafe {
        rename(
            from_dir.as_raw_fd(),
            from_name.as_ptr(),
            to_dir.as_raw_fd(),
            to_name.as_ptr(),
            flag,
        )
    })
}

/// Unlink a named file or symlink in an open directory.
pub fn unlink_at(dir: &File, name: &CStr) -> io::Result<()> {
    validate_component(name)?;
    // SAFETY: The descriptor and validated single-component C string remain live.
    check_status(unsafe { unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) })
}

/// Remove a named empty child directory. The kernel rejects nonempty directories.
pub fn remove_empty_dir_at(dir: &File, name: &CStr) -> io::Result<()> {
    validate_component(name)?;
    // SAFETY: The descriptor and validated single-component C string remain live.
    check_status(unsafe { unlinkat(dir.as_raw_fd(), name.as_ptr(), AT_REMOVEDIR) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{posix_consts::ERRNO_ELOOP, tmp_path::TmpPath};
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[test]
    fn directory_operations_reject_invalid_components() -> io::Result<()> {
        let tmp = TmpPath::dir("rustymetal-dir-ops", "invalid");
        let dir = File::open(&*tmp)?;
        for name in [c"", c".", c"..", c"a/b"] {
            for result in [
                open_dir_at_nofollow(&dir, name).map(drop),
                create_dir_at_private(&dir, name),
                rename_exclusive_at(&dir, name, &dir, c"child"),
                rename_exclusive_at(&dir, c"child", &dir, name),
                unlink_at(&dir, name),
                remove_empty_dir_at(&dir, name),
            ] {
                assert_eq!(
                    result.err().map(|err| err.kind()),
                    Some(ErrorKind::InvalidInput)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn private_directory_open_and_cleanup_refuse_symlinks_and_nonempty_dirs() -> io::Result<()> {
        let tmp = TmpPath::dir("rustymetal-dir-ops", "private");
        let dir = File::open(&*tmp)?;
        create_dir_at_private(&dir, c"child")?;
        assert_eq!(
            create_dir_at_private(&dir, c"child")
                .err()
                .map(|err| err.kind()),
            Some(ErrorKind::AlreadyExists)
        );
        let child = open_dir_at_nofollow(&dir, c"child")?;
        assert_eq!(child.metadata()?.permissions().mode() & 0o777, 0o700);
        fs::write(tmp.join("child/payload"), b"keep")?;
        symlink("child", tmp.join("link"))?;
        let symlink_error = open_dir_at_nofollow(&dir, c"link").err();
        assert!(
            symlink_error.as_ref().is_some_and(|err| {
                err.raw_os_error() == Some(ERRNO_ELOOP) || err.kind() == ErrorKind::NotADirectory
            }),
            "expected ELOOP or ENOTDIR for a symlink, got {symlink_error:?}"
        );
        assert!(remove_empty_dir_at(&dir, c"link").is_err());
        assert!(remove_empty_dir_at(&dir, c"child").is_err());
        assert_eq!(fs::read(tmp.join("child/payload"))?, b"keep");
        unlink_at(&dir, c"link")?;
        unlink_at(&child, c"payload")?;
        assert!(fs::read_dir(tmp.join("child"))?.next().is_none());
        remove_empty_dir_at(&dir, c"child")?;
        assert!(fs::read_dir(&*tmp)?.next().is_none());
        Ok(())
    }

    #[test]
    fn rename_exclusive_at_preserves_all_occupied_destination_types() -> io::Result<()> {
        let tmp = TmpPath::dir("rustymetal-dir-ops", "rename");
        let dir = File::open(&*tmp)?;
        create_dir_at_private(&dir, c"source")?;
        create_dir_at_private(&dir, c"destinations")?;
        let destinations = open_dir_at_nofollow(&dir, c"destinations")?;
        create_dir_at_private(&destinations, c"empty")?;
        create_dir_at_private(&destinations, c"nonempty")?;
        fs::write(tmp.join("source/payload"), b"source")?;
        fs::write(tmp.join("destinations/file"), b"file")?;
        fs::write(tmp.join("destinations/nonempty/payload"), b"nonempty")?;
        symlink("missing", tmp.join("destinations/link"))?;
        for name in [c"file", c"link", c"empty", c"nonempty"] {
            assert_eq!(
                rename_exclusive_at(&dir, c"source", &destinations, name)
                    .err()
                    .map(|err| err.kind()),
                Some(ErrorKind::AlreadyExists),
                "{name:?}"
            );
            assert_eq!(fs::read(tmp.join("source/payload"))?, b"source");
        }
        assert_eq!(fs::read(tmp.join("destinations/file"))?, b"file");
        assert_eq!(
            fs::read_link(tmp.join("destinations/link"))?.as_os_str(),
            "missing"
        );
        assert!(
            fs::read_dir(tmp.join("destinations/empty"))?
                .next()
                .is_none()
        );
        assert_eq!(
            fs::read(tmp.join("destinations/nonempty/payload"))?,
            b"nonempty"
        );
        rename_exclusive_at(&dir, c"source", &destinations, c"free")?;
        assert!(!tmp.join("source").exists());
        assert_eq!(fs::read(tmp.join("destinations/free/payload"))?, b"source");
        Ok(())
    }
}
