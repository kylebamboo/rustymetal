//! Safe POSIX advisory file lock (`flock`) and open-file-descriptor limit (`getrlimit(RLIMIT_NOFILE)`).
//!
//! Confined to `crates/metal` so `crates/rustymetal` enforces `#![forbid(unsafe_code)]` while
//! coordinating `.extent.open/.lock` (`LOCK_EX | LOCK_NB` for writers, `LOCK_SH | LOCK_NB` for
//! `--mount-staging` readers) and checking macOS `RLIMIT_NOFILE` in preflight.

use crate::posix_consts::{O_CLOEXEC, O_NOFOLLOW, O_NONBLOCK};
use core::ffi::c_int;
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const LOCK_SH: c_int = 1;
const LOCK_EX: c_int = 2;
const LOCK_NB: c_int = 4;
const LOCK_UN: c_int = 8;

#[cfg(any(target_os = "macos", test))]
pub const DARWIN_OPEN_MAX: u64 = 10_240;

#[cfg(target_os = "macos")]
const RLIMIT_NOFILE: c_int = 8;
#[cfg(target_os = "linux")]
const RLIMIT_NOFILE: c_int = 7;

#[repr(C)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}
const _: () = assert!(size_of::<RLimit>() == 16);
const _: () = assert!(align_of::<RLimit>() == 8);

#[cfg_attr(target_os = "macos", link(name = "System"))]
unsafe extern "C" {
    fn flock(fd: c_int, operation: c_int) -> c_int;
    fn getrlimit(resource: c_int, rlp: *mut RLimit) -> c_int;
    #[cfg(target_os = "macos")]
    fn setrlimit(resource: c_int, rlp: *const RLimit) -> c_int;
}

/// Lock mode for [`FileLock`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FileLockKind {
    Shared,
    Exclusive,
}

/// RAII advisory file lock backed by POSIX `flock(2)`.
///
/// Unlocks on [`Drop`] (with `EINTR` retry) and automatically on process exit / `SIGKILL` when
/// the kernel closes the underlying open file description.
#[derive(Debug)]
pub struct FileLock {
    file: File,
    kind: FileLockKind,
}

fn flock_retry(fd: c_int, op: c_int) -> io::Result<()> {
    loop {
        // SAFETY: `fd` is a valid open file descriptor borrowed from an owned `File` for the
        // duration of this call; `op` is a valid `LOCK_*` bitmask.
        let r = unsafe { flock(fd, op) };
        if r == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

fn verify_regular(file: &File) -> io::Result<()> {
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "lock target is not a regular file",
        ));
    }
    Ok(())
}

impl FileLock {
    /// Acquire a non-blocking `flock` (`LOCK_SH | LOCK_NB` or `LOCK_EX | LOCK_NB`) on an already
    /// open regular `file`. Retries on `EINTR`; returns `ErrorKind::WouldBlock` if contended.
    pub fn try_lock_file(file: File, kind: FileLockKind) -> io::Result<Self> {
        verify_regular(&file)?;
        let op = match kind {
            FileLockKind::Shared => LOCK_SH | LOCK_NB,
            FileLockKind::Exclusive => LOCK_EX | LOCK_NB,
        };
        flock_retry(file.as_raw_fd(), op)?;
        Ok(Self { file, kind })
    }

    /// Open or create `path` (`O_NOFOLLOW | O_CLOEXEC`, mode `0o600`) and acquire a non-blocking
    /// exclusive lock (`LOCK_EX | LOCK_NB`). Refuses symlinks and non-regular files.
    pub fn try_lock_exclusive(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
            .open(path)?;
        Self::try_lock_file(file, FileLockKind::Exclusive)
    }

    /// Open `path` read-only (`O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`) — creating it (`0o600`) only if missing —
    /// and acquire a non-blocking shared lock (`LOCK_SH | LOCK_NB`). Refuses symlinks and non-regular files.
    pub fn try_lock_shared(path: &Path) -> io::Result<Self> {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
            .open(path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
                .open(path)?,
            Err(e) => return Err(e),
        };
        Self::try_lock_file(file, FileLockKind::Shared)
    }

    /// The lock mode held by this guard.
    pub const fn kind(&self) -> FileLockKind {
        self.kind
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = flock_retry(self.file.as_raw_fd(), LOCK_UN);
    }
}

/// Current process `(soft, hard)` open file descriptor limits from `getrlimit(RLIMIT_NOFILE)`.
/// Returns `None` if the syscall fails.
pub fn nofile_limit() -> Option<(u64, u64)> {
    let mut rl = RLimit::default();
    // SAFETY: `rl` is a valid writable `struct rlimit` matching the platform ABI; `RLIMIT_NOFILE`
    // is the platform constant (`8` on Darwin, `7` on Linux).
    let r = unsafe { getrlimit(RLIMIT_NOFILE, &raw mut rl) };
    (r == 0).then_some((rl.rlim_cur, rl.rlim_max))
}

#[cfg(any(target_os = "macos", test))]
const fn plan_darwin_nofile_raise(rl: RLimit, target: u64) -> Option<RLimit> {
    let capped = if target < DARWIN_OPEN_MAX { target } else { DARWIN_OPEN_MAX };
    let desired = if capped < rl.rlim_max { capped } else { rl.rlim_max };
    if desired <= rl.rlim_cur {
        return None;
    }
    Some(RLimit { rlim_cur: desired, rlim_max: rl.rlim_max })
}

/// Opt-in Darwin `setrlimit(RLIMIT_NOFILE)` soft-limit raise clamped to
/// `target.min(DARWIN_OPEN_MAX).min(rlim_max)` without ever lowering an existing higher soft limit.
///
/// Serialized process-wide and intended ONLY for explicit CLI/`serve` startup — never call from
/// library `open()` paths.
#[cfg(target_os = "macos")]
pub fn raise_nofile_soft_limit(target: u64) -> io::Result<()> {
    use std::sync::{Mutex, PoisonError};
    static NOFILE_RAISE_LOCK: Mutex<()> = Mutex::new(());

    let _guard = NOFILE_RAISE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rl = RLimit::default();
    // SAFETY: `rl` is a valid writable `struct rlimit`; `RLIMIT_NOFILE` is `8` on Darwin.
    if unsafe { getrlimit(RLIMIT_NOFILE, &raw mut rl) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let Some(updated) = plan_darwin_nofile_raise(rl, target) else {
        return Ok(());
    };
    // SAFETY: `updated` is a valid `struct rlimit` with `rlim_cur <= DARWIN_OPEN_MAX` and
    // `rlim_cur <= rlim_max` (handling Darwin `RLIM_INFINITY` safely).
    if unsafe { setrlimit(RLIMIT_NOFILE, &raw const updated) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::{posix_consts::ERRNO_ELOOP, tmp_path::TmpPath};

    #[test]
    fn file_lock_shared_exclusive_contention_drop_and_symlink_refusal() {
        let dir = TmpPath::dir("rustymetal-flock", "work");
        let lock_path = dir.join(".lock");

        // Exclusive lock blocks both exclusive and shared contenders.
        let ex = FileLock::try_lock_exclusive(&lock_path).expect("initial LOCK_EX");
        assert_eq!(ex.kind(), FileLockKind::Exclusive);
        assert_eq!(
            FileLock::try_lock_exclusive(&lock_path).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        assert_eq!(
            FileLock::try_lock_shared(&lock_path).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        drop(ex);

        // Shared locks allow concurrent readers and block exclusive writers.
        let sh1 = FileLock::try_lock_shared(&lock_path).expect("first LOCK_SH");
        let sh2 = FileLock::try_lock_shared(&lock_path).expect("second concurrent LOCK_SH");
        assert_eq!(sh1.kind(), FileLockKind::Shared);
        assert_eq!(
            FileLock::try_lock_exclusive(&lock_path).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        drop(sh1);
        assert_eq!(
            FileLock::try_lock_exclusive(&lock_path).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        drop(sh2);

        // Once all shared locks drop, exclusive succeeds again.
        let _ex2 = FileLock::try_lock_exclusive(&lock_path).expect("LOCK_EX after drop");

        // Symlink refusal via O_NOFOLLOW.
        let link = dir.join("sym.lock");
        std::os::unix::fs::symlink(&lock_path, &link).unwrap();
        assert_eq!(
            FileLock::try_lock_exclusive(&link).unwrap_err().raw_os_error(),
            Some(ERRNO_ELOOP)
        );
        assert_eq!(
            FileLock::try_lock_shared(&link).unwrap_err().raw_os_error(),
            Some(ERRNO_ELOOP)
        );
    }

    #[test]
    fn nofile_limit_reports_positive_soft_le_hard() {
        let (soft, hard) = nofile_limit().expect("getrlimit(RLIMIT_NOFILE) must succeed");
        assert!(soft > 0, "soft RLIMIT_NOFILE must be positive");
        assert!(soft <= hard, "soft ({soft}) must be <= hard ({hard})");
    }

    #[test]
    fn darwin_nofile_raise_clamps_to_open_max_and_hard_limit_without_lowering() {
        // Darwin SDK `<sys/resource.h>` defines `RLIM_INFINITY` as `((1ULL << 63) - 1)`.
        const DARWIN_RLIM_INFINITY: u64 = (1_u64 << 63) - 1;
        // Finite hard limit below target clamps to hard limit, preserving rlim_max.
        assert_eq!(
            plan_darwin_nofile_raise(RLimit { rlim_cur: 256, rlim_max: 4096 }, DARWIN_OPEN_MAX),
            Some(RLimit { rlim_cur: 4096, rlim_max: 4096 })
        );
        // Darwin RLIM_INFINITY clamps strictly to DARWIN_OPEN_MAX (10_240).
        assert_eq!(
            plan_darwin_nofile_raise(
                RLimit { rlim_cur: 256, rlim_max: DARWIN_RLIM_INFINITY },
                65_536
            ),
            Some(RLimit { rlim_cur: DARWIN_OPEN_MAX, rlim_max: DARWIN_RLIM_INFINITY })
        );
        // Target below DARWIN_OPEN_MAX and below rlim_max raises to exact target.
        assert_eq!(
            plan_darwin_nofile_raise(RLimit { rlim_cur: 256, rlim_max: 16_384 }, 2048),
            Some(RLimit { rlim_cur: 2048, rlim_max: 16_384 })
        );
        // Pre-existing higher soft limit is never lowered.
        assert_eq!(
            plan_darwin_nofile_raise(
                RLimit { rlim_cur: 16_384, rlim_max: DARWIN_RLIM_INFINITY },
                DARWIN_OPEN_MAX
            ),
            None
        );
        // Target <= current soft limit is a no-op.
        assert_eq!(
            plan_darwin_nofile_raise(RLimit { rlim_cur: 4096, rlim_max: 16_384 }, 1024),
            None
        );
        assert_eq!(
            plan_darwin_nofile_raise(RLimit { rlim_cur: 4096, rlim_max: 16_384 }, 4096),
            None
        );
    }
}
