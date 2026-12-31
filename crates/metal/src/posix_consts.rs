//! Shared OS/architecture POSIX open-flag and errno constants.
//!
//! Confined to `crates/metal` so `crates/rustymetal` never hardcodes Darwin-only
//! `O_NOFOLLOW` or errno numbers (`ELOOP`, `ENOTSUP`, `ENOSYS`).

/// `<fcntl.h>` `O_NOFOLLOW` flag for `OpenOptionsExt::custom_flags`.
#[cfg(target_os = "macos")]
pub const O_NOFOLLOW: i32 = 0x0100;

/// `<fcntl.h>` `O_NOFOLLOW` on Linux `x86_64` (`0o400000`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const O_NOFOLLOW: i32 = 0x20000;

/// `<fcntl.h>` `O_NOFOLLOW` on Linux `aarch64` (`0o100000`; `0x10000` is `O_DIRECT`).
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub const O_NOFOLLOW: i32 = 0x8000;

#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))
)))]
compile_error!("O_NOFOLLOW is only defined for macOS and Linux x86_64/aarch64");

/// `<fcntl.h>` `O_NONBLOCK` flag for non-blocking `open` (prevents hanging on readerless FIFOs).
#[cfg(target_os = "macos")]
pub const O_NONBLOCK: i32 = 0x0004;

/// `<fcntl.h>` `O_NONBLOCK` on Linux `x86_64` and `aarch64` (`0o4000`).
#[cfg(target_os = "linux")]
pub const O_NONBLOCK: i32 = 0x0800;

/// Require a directory when opening a path.
#[cfg(target_os = "macos")]
pub const O_DIRECTORY: i32 = 0x0010_0000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const O_DIRECTORY: i32 = 0x10000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub const O_DIRECTORY: i32 = 0x4000;

/// Set close-on-exec atomically when opening a file descriptor.
#[cfg(target_os = "macos")]
pub const O_CLOEXEC: i32 = 0x0100_0000;
#[cfg(target_os = "linux")]
pub const O_CLOEXEC: i32 = 0x80000;

/// `<fcntl.h>` `O_DIRECT` on Linux `x86_64` (`0o40000`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const O_DIRECT: i32 = 0x4000;

/// `<fcntl.h>` `O_DIRECT` on Linux `aarch64` (`0o200000`; `0x4000` is `O_DIRECTORY`).
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub const O_DIRECT: i32 = 0x10000;

#[cfg(target_os = "linux")]
const _: () = assert!(O_DIRECT != O_NOFOLLOW);
#[cfg(target_os = "linux")]
const _: () = assert!(O_DIRECT != O_DIRECTORY);

/// Remove an empty directory with `unlinkat`.
#[cfg(target_os = "macos")]
pub const AT_REMOVEDIR: i32 = 0x0080;
#[cfg(target_os = "linux")]
pub const AT_REMOVEDIR: i32 = 0x0200;

/// `ELOOP` returned when opening a symlink with `O_NOFOLLOW`.
#[cfg(target_os = "macos")]
pub const ERRNO_ELOOP: i32 = 62;
#[cfg(target_os = "linux")]
pub const ERRNO_ELOOP: i32 = 40;

/// `ENOTSUP` / `EOPNOTSUPP`.
#[cfg(target_os = "macos")]
pub const ERRNO_ENOTSUP: i32 = 45;
#[cfg(target_os = "linux")]
pub const ERRNO_ENOTSUP: i32 = 95;

/// `ENOSYS` (function not implemented).
#[cfg(target_os = "macos")]
pub const ERRNO_ENOSYS: i32 = 78;
#[cfg(target_os = "linux")]
pub const ERRNO_ENOSYS: i32 = 38;

/// `EPERM` (operation not permitted; `1` on macOS and Linux).
pub const ERRNO_EPERM: i32 = 1;
/// `EINTR` (interrupted system call; `4` on macOS and Linux).
pub const ERRNO_EINTR: i32 = 4;
/// `ENOMEM` (out of memory; `12` on macOS and Linux).
pub const ERRNO_ENOMEM: i32 = 12;
/// `EACCES` (permission denied; `13` on macOS and Linux).
pub const ERRNO_EACCES: i32 = 13;
/// `EINVAL` (invalid argument; `22` on macOS and Linux).
pub const ERRNO_EINVAL: i32 = 22;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;

    #[test]
    fn open_symlink_with_o_nofollow_returns_eloop() {
        let dir = crate::tmp_path::TmpPath::dir("rustymetal-nofollow", "work");
        let target = dir.join("target.bin");
        let link = dir.join("link.bin");
        std::fs::write(&target, b"payload").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(&link)
            .expect_err("O_NOFOLLOW must refuse opening a symlink");
        assert_eq!(
            err.raw_os_error(),
            Some(ERRNO_ELOOP),
            "expected ERRNO_ELOOP ({ERRNO_ELOOP}) from live kernel, got {err:?}"
        );
    }
}
