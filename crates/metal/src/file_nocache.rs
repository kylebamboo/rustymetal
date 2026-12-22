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
use std::os::fd::AsRawFd;

const F_NOCACHE: c_int = 48;

#[link(name = "System")]
unsafe extern "C" {
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

/// Toggle Darwin's `F_NOCACHE` (`48`) bypass of the unified OS buffer cache on `file`.
///
/// Retries automatically on `EINTR`. Returns `Error::Io` with the raw OS error string when the
/// kernel rejects the flag (for example on a pipe or socket descriptor).
pub fn set_file_nocache(file: &File, enable: bool) -> Result<()> {
    let fd = file.as_raw_fd();
    let arg: c_int = c_int::from(enable);
    loop {
        // SAFETY: `fd` is a live open file descriptor borrowed from `file` for the duration of
        // the call, and Darwin's variadic `fcntl(fd, F_NOCACHE, int)` expects one `c_int` (`0` or
        // `1`) after `cmd`.
        let r = unsafe { fcntl(fd, F_NOCACHE, arg) };
        if r != -1 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(Error::Io(err.to_string()));
    }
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
        let err = set_file_nocache(&pipe_file, true).unwrap_err();
        assert!(
            matches!(err, Error::Io(ref m) if !m.is_empty()),
            "expected non-empty Error::Io on pipe fd, got {err:?}"
        );
    }
}
