//! Safe Darwin wrappers for exclusive APFS CoW cloning and renaming.

use core::ffi::{CStr, c_char, c_int, c_uint};
use std::ffi::CString;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// `<sys/clonefile.h>` `CLONE_NOFOLLOW_ANY`: never follow any symbolic link in `dst` (including
/// a dangling destination symlink, which `flags = 0` would otherwise follow and materialize).
const CLONE_NOFOLLOW_ANY: u32 = 0x0008;
/// `<stdio.h>` `RENAME_EXCL`: fail if the destination already exists.
const RENAME_EXCL: c_uint = 0x0000_0004;
/// `<sys/errno.h>` `EEXIST` and `ELOOP` on Darwin.
const EEXIST: i32 = 17;
const ELOOP: i32 = 62;

#[link(name = "System")]
unsafe extern "C" {
    fn fclonefileat(srcfd: c_int, dst_dirfd: c_int, dst: *const c_char, flags: u32) -> c_int;
    fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
}

/// Atomically rename a path, returning `AlreadyExists` if the destination is occupied.
/// Paths containing an interior NUL return `InvalidInput`.
pub fn rename_exclusive(from: &Path, to: &Path) -> std::io::Result<()> {
    let from = CString::new(from.as_os_str().as_bytes())?;
    let to = CString::new(to.as_os_str().as_bytes())?;
    // SAFETY: Both paths are NUL-terminated and live through this call. RENAME_EXCL
    // asks the kernel to reject an occupied destination atomically.
    let result = unsafe { renamex_np(from.as_ptr(), to.as_ptr(), RENAME_EXCL) };
    if result == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}

/// Atomically CoW-clone open file `src` to single path component `dst_name` inside open directory
/// `dst_dir` via macOS `fclonefileat(..., CLONE_NOFOLLOW_ANY)`. Fails with `AlreadyExists`
/// (`EEXIST`) if any regular file or symlink (live or dangling) already exists at `dst_name`
/// (never follows destination symlinks), leaves zero partial file on error, and returns
/// `InvalidInput` if `dst_name` is empty or contains `/`.
pub fn clone_file_exclusive(src: &File, dst_dir: &File, dst_name: &CStr) -> std::io::Result<()> {
    if dst_name.to_bytes().is_empty() || dst_name.to_bytes().contains(&b'/') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "clone_file_exclusive destination must be a single file name",
        ));
    }
    // SAFETY: `src` and `dst_dir` are valid open fds for the duration of the call; `dst_name` is
    // a single-component NUL-terminated C string; `CLONE_NOFOLLOW_ANY` performs an exclusive APFS
    // clone into `dst_dir` without following live or dangling destination symlinks.
    let r = unsafe {
        fclonefileat(src.as_raw_fd(), dst_dir.as_raw_fd(), dst_name.as_ptr(), CLONE_NOFOLLOW_ANY)
    };
    if r == 0 {
        Ok(())
    } else {
        let err = std::io::Error::last_os_error();
        // With `src` and `dst_dir` already open as fds and `dst_name` verified single-component,
        // `CLONE_NOFOLLOW_ANY` returns `ELOOP` iff an entry already exists at `dst_name` and is a
        // symlink; normalize to `EEXIST` (`AlreadyExists`) to match `O_CREAT | O_EXCL | O_NOFOLLOW`.
        if err.raw_os_error() == Some(ELOOP) {
            Err(std::io::Error::from_raw_os_error(EEXIST))
        } else {
            Err(err)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn rename_exclusive_preserves_occupied_destinations_and_rejects_nul() {
        let dir = crate::tmp_path::TmpPath::dir("rustymetal-rename", "exclusive");
        let source = dir.join("source");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("payload"), b"source").unwrap();

        let file = dir.join("file");
        let symlink = dir.join("symlink");
        let empty = dir.join("empty");
        let nonempty = dir.join("nonempty");
        std::fs::write(&file, b"file").unwrap();
        std::os::unix::fs::symlink("missing", &symlink).unwrap();
        std::fs::create_dir(&empty).unwrap();
        std::fs::create_dir(&nonempty).unwrap();
        std::fs::write(nonempty.join("payload"), b"nonempty").unwrap();

        for dest in [&file, &symlink, &empty, &nonempty] {
            assert_eq!(
                rename_exclusive(&source, dest).unwrap_err().kind(),
                std::io::ErrorKind::AlreadyExists,
                "{}",
                dest.display()
            );
            assert_eq!(std::fs::read(source.join("payload")).unwrap(), b"source");
        }
        assert_eq!(std::fs::read(&file).unwrap(), b"file");
        assert_eq!(std::fs::read_link(&symlink).unwrap(), Path::new("missing"));
        assert!(std::fs::read_dir(&empty).unwrap().next().is_none());
        assert_eq!(std::fs::read(nonempty.join("payload")).unwrap(), b"nonempty");

        let nul = dir.join("invalid\0path");
        let free = dir.join("free");
        for (from, to) in [(&nul, &free), (&source, &nul)] {
            assert_eq!(rename_exclusive(from, to).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
        }
        rename_exclusive(&source, &free).unwrap();
        assert!(!source.exists());
        assert_eq!(std::fs::read(free.join("payload")).unwrap(), b"source");
    }

    #[test]
    fn clone_file_exclusive_clones_and_refuses_existing_symlinks_or_invalid_names() {
        let dir = crate::tmp_path::TmpPath::dir("rustymetal-clonefile", "work");
        let src_path = dir.join("src.bin");
        std::fs::write(&src_path, b"hello-apfs-cow").unwrap();
        let src = File::open(&src_path).unwrap();
        let dir_fd = File::open(&*dir).unwrap();

        assert_eq!(
            clone_file_exclusive(&src, &dir_fd, c"").unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            clone_file_exclusive(&src, &dir_fd, c"sub/bad").unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );

        let dangling_target = dir.join("must_not_be_created");
        std::os::unix::fs::symlink(&dangling_target, dir.join("dangling.bin")).unwrap();
        assert_eq!(
            clone_file_exclusive(&src, &dir_fd, c"dangling.bin").unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert!(!dangling_target.exists(), "dangling symlink target must never be materialized");

        match clone_file_exclusive(&src, &dir_fd, c"cloned.bin") {
            Ok(()) => {
                assert_eq!(std::fs::read(dir.join("cloned.bin")).unwrap(), b"hello-apfs-cow");
                assert_eq!(
                    clone_file_exclusive(&src, &dir_fd, c"cloned.bin").unwrap_err().kind(),
                    std::io::ErrorKind::AlreadyExists
                );
            }
            Err(e) if matches!(e.raw_os_error(), Some(18 | 22 | 45 | 78)) => {}
            Err(e) => panic!("unexpected clone_file_exclusive error: {e:?}"),
        }
    }
}
