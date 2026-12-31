//! Safe Darwin `fcntl(fd, F_NOCACHE, enable)` wrapper for direct NVMe SSD streaming handles.
//!
//! `<sys/fcntl.h>` on `aarch64-apple-darwin` declares `int fcntl(int, int, ...)` as a C variadic
//! function. Declaring it as non-variadic `fn(c_int, c_int, c_int)` would pass the third argument
//! in register `w2` instead of on the variadic stack slot (ARM64 Darwin ABI UB), so the `extern "C"`
//! declaration here MUST remain variadic (`...`).
//!
//! Callers streaming offloaded shards MUST open a dedicated `std::fs::File` (never `try_clone()` a
//! descriptor shared with `mmap`, since `F_NOCACHE` is a file-description flag on the underlying
//! vnode open entry).

use crate::{Error, Result};
use core::ffi::c_int;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;

const F_NOCACHE: c_int = 48;
const F_RDAHEAD: c_int = 45;

#[link(name = "System")]
unsafe extern "C" {
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

fn fcntl_bool_io(file: &File, cmd: c_int, enable: bool) -> io::Result<()> {
    let fd = file.as_raw_fd();
    let arg: c_int = c_int::from(enable);
    loop {
        // SAFETY: `fd` is a live open file descriptor borrowed from `file` for the duration of
        // the call, and Darwin's variadic `fcntl(fd, cmd, int)` expects one `c_int` (`0` or `1`)
        // after `cmd` for `F_NOCACHE` (`48`) and `F_RDAHEAD` (`45`).
        let r = unsafe { fcntl(fd, cmd, arg) };
        if r != -1 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Crate-internal `F_NOCACHE` (`48`) toggle preserving the terminal `std::io::Error` (raw errno).
pub(crate) fn set_file_nocache_io(file: &File, enable: bool) -> io::Result<()> {
    fcntl_bool_io(file, F_NOCACHE, enable)
}

/// Crate-internal `F_RDAHEAD` (`45`) toggle preserving the terminal `std::io::Error` (raw errno).
pub(crate) fn set_file_rdahead_io(file: &File, enable: bool) -> io::Result<()> {
    fcntl_bool_io(file, F_RDAHEAD, enable)
}

/// Toggle Darwin's `F_NOCACHE` (`48`) bypass of the unified OS buffer cache on `file`.
///
/// Retries automatically on `EINTR`. Returns `Error::Io` with the raw OS error string when the
/// kernel rejects the flag (for example on a pipe or socket descriptor).
pub fn set_file_nocache(file: &File, enable: bool) -> Result<()> {
    set_file_nocache_io(file, enable).map_err(|err| Error::Io(err.to_string()))
}

/// Toggle Darwin's `F_RDAHEAD` (`45`) kernel read-ahead on `file`.
///
/// Opt-in and strictly separate from [`set_file_nocache`] so sequential streamers retain
/// read-ahead while random scatter readers can disable it (`enable = false`). Retries on `EINTR`
/// and returns `Error::Io` with the raw OS error string when the kernel rejects the flag.
pub fn set_file_rdahead(file: &File, enable: bool) -> Result<()> {
    set_file_rdahead_io(file, enable).map_err(|err| Error::Io(err.to_string()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::os::fd::OwnedFd;

    #[test]
    fn set_file_nocache_toggles_regular_file_and_errors_on_pipe() {
        let path = std::env::temp_dir().join(format!(
            "rustymetal-fnocache-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, [0x42u8; 64]).unwrap();
        let f = File::open(&path).unwrap();
        set_file_nocache(&f, true).expect("enable F_NOCACHE on regular file");
        set_file_nocache(&f, false).expect("disable F_NOCACHE on regular file");
        drop(f);
        let _ = std::fs::remove_file(&path);

        let (reader, _writer) = std::io::pipe().unwrap();
        let pipe_file = File::from(OwnedFd::from(reader));
        let raw_err = set_file_nocache_io(&pipe_file, true).unwrap_err();
        assert!(raw_err.raw_os_error().is_some(), "expected raw OS errno on pipe, got {raw_err:?}");
        let err = set_file_nocache(&pipe_file, true).unwrap_err();
        assert_eq!(err, Error::Io(raw_err.to_string()));
    }

    #[test]
    fn set_file_rdahead_toggles_regular_file_and_errors_on_pipe() {
        let path = std::env::temp_dir().join(format!(
            "rustymetal-frdahead-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, [0x55u8; 64]).unwrap();
        let f = File::open(&path).unwrap();
        set_file_rdahead(&f, false).expect("disable F_RDAHEAD on regular file");
        set_file_rdahead(&f, true).expect("enable F_RDAHEAD on regular file");
        drop(f);
        let _ = std::fs::remove_file(&path);

        let (reader, _writer) = std::io::pipe().unwrap();
        let pipe_file = File::from(OwnedFd::from(reader));
        let raw_err = set_file_rdahead_io(&pipe_file, false).unwrap_err();
        assert!(raw_err.raw_os_error().is_some(), "expected raw OS errno on pipe, got {raw_err:?}");
        let err = set_file_rdahead(&pipe_file, false).unwrap_err();
        assert_eq!(err, Error::Io(raw_err.to_string()));
    }
}
