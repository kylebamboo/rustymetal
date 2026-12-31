use super::{NEVER_CANCEL, wait_slice};
use crate::posix_consts::O_NONBLOCK;
use core::ffi::{c_char, c_int, c_short};
use std::ffi::CString;
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::{ffi::OsStrExt, process::CommandExt};
use std::path::PathBuf;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, Instant};

const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const POLLIN: c_short = 1;
const POLLOUT: c_short = 4;
const SIGTERM: c_int = 15;
const SIGKILL: c_int = 9;
#[cfg(target_os = "macos")]
const SIGCONT: c_int = 19;
#[cfg(target_os = "linux")]
const SIGCONT: c_int = 18;
const ESRCH: c_int = 3;

#[cfg(target_os = "macos")]
type PollCount = u32;
#[cfg(target_os = "linux")]
type PollCount = core::ffi::c_ulong;

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

unsafe extern "C" {
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
    fn poll(fds: *mut PollFd, count: PollCount, timeout_ms: c_int) -> c_int;
    fn kill(pid: c_int, sig: c_int) -> c_int;
    fn execv(path: *const c_char, argv: *const *const c_char) -> c_int;
}

pub(super) struct PlatformChild {
    child: Child,
    pgid: Option<c_int>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
}

pub(super) struct StderrPipe(pub(super) ChildStderr);

impl StderrPipe {
    pub(super) fn read(
        &mut self,
        bytes: &mut [u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> io::Result<usize> {
        pipe_read(&mut self.0, bytes, deadline, cancel)
    }
}

impl PlatformChild {
    pub(super) fn spawn(program: &str, args: &[String]) -> io::Result<Self> {
        let child = spawn_direct(program, args)?;
        let mut owned = Self {
            child,
            pgid: None,
            stdin: None,
            stdout: None,
        };
        let pid = owned.child.id();
        if pid <= 1 || pid == std::process::id() {
            return Err(io::Error::other("invalid child process group"));
        }
        owned.pgid = Some(
            c_int::try_from(pid).map_err(|_| io::Error::other("invalid child process group"))?,
        );
        owned.stdin = owned.child.stdin.take();
        owned.stdout = owned.child.stdout.take();
        set_nonblocking(required(&owned.stdin)?.as_raw_fd())?;
        set_nonblocking(required(&owned.stdout)?.as_raw_fd())?;
        Ok(owned)
    }

    pub(super) fn take_stderr(&mut self) -> io::Result<StderrPipe> {
        let stderr = self
            .child
            .stderr
            .take()
            .ok_or(ErrorKind::BrokenPipe)?;
        set_nonblocking(stderr.as_raw_fd())?;
        Ok(StderrPipe(stderr))
    }

    pub(super) fn write_all(&mut self, mut bytes: &[u8], deadline: Instant) -> io::Result<()> {
        let pipe = self.stdin.as_mut().ok_or(ErrorKind::BrokenPipe)?;
        while !bytes.is_empty() {
            wait_ready(pipe.as_raw_fd(), POLLOUT, deadline, &NEVER_CANCEL)?;
            match pipe.write(bytes) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(n) => bytes = &bytes[n..],
                Err(err) if retryable(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    pub(super) fn read(&mut self, bytes: &mut [u8], deadline: Instant) -> io::Result<usize> {
        pipe_read(
            self.stdout.as_mut().ok_or(ErrorKind::BrokenPipe)?,
            bytes,
            deadline,
            &NEVER_CANCEL,
        )
    }

    pub(super) fn has_output(&self) -> io::Result<bool> {
        let fd = required(&self.stdout)?.as_raw_fd();
        let mut entry = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: entry is one initialized pollfd and stdout owns its descriptor.
        if unsafe { poll(&raw mut entry, 1, 0) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(entry.revents & POLLIN != 0)
    }

    pub(super) fn shutdown(&mut self) -> io::Result<()> {
        self.stdin.take();
        self.child.stdin.take();
        let Some(pgid) = self.pgid.take() else {
            return Ok(());
        };
        let teardown = self.retire(pgid);
        self.stdout.take();
        self.child.stdout.take();
        self.child.stderr.take();
        teardown
    }

    fn retire(&mut self, pgid: c_int) -> io::Result<()> {
        let cooperative = self.wait_group(pgid, Duration::from_millis(100));
        if matches!(cooperative, Ok(true)) {
            return Ok(());
        }
        let resumed = signal(pgid, SIGCONT);
        let terminated = signal(pgid, SIGTERM);
        let graceful = self.wait_group(pgid, Duration::from_millis(200));
        if matches!(graceful, Ok(true)) {
            return Ok(());
        }
        let killed = signal(pgid, SIGKILL);
        let continued = signal(pgid, SIGCONT);
        let reaped = self.wait_group(pgid, Duration::from_millis(500));
        killed.and(continued).and_then(|_| {
            if reaped? {
                self.child.wait()?;
                Ok(())
            } else {
                resumed.and(terminated)?;
                Err(io::Error::new(
                    ErrorKind::TimedOut,
                    "reward process group still present",
                ))
            }
        })
    }

    fn wait_group(&mut self, pgid: c_int, budget: Duration) -> io::Result<bool> {
        let deadline = Instant::now() + budget;
        loop {
            if self.child.try_wait()?.is_some() && !signal(pgid, 0)? {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for PlatformChild {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn spawn_direct(program: &str, args: &[String]) -> io::Result<Child> {
    let paths = if program.contains('/') {
        vec![PathBuf::from(program)]
    } else {
        let search = std::env::var_os("PATH").unwrap_or_else(|| "/usr/bin:/bin".into());
        std::env::split_paths(&search)
            .map(|dir| dir.join(program))
            .collect()
    };
    let paths = paths
        .iter()
        .map(|p| CString::new(p.as_os_str().as_bytes()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let args = std::iter::once(program)
        .chain(args.iter().map(String::as_str))
        .map(CString::new)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let argv = Argv(
        args.iter()
            .map(|s| s.as_ptr())
            .chain([core::ptr::null()])
            .collect(),
    );
    let mut command = Command::new(program);
    command
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: the hook performs only async-signal-safe execv calls and reads already allocated
    // storage. It always reports an error if execv returns, so Command never falls through to execvp
    // and its potential ENOEXEC shell fallback.
    unsafe {
        command.pre_exec(move || argv.exec(&paths, &args));
    }
    command.spawn()
}

// Pointers are used only in a borrowed, synchronous execv call. Their CString storage is
// captured by the same pre_exec closure and never mutated.
struct Argv(Vec<*const c_char>);

// SAFETY: the pointers have no thread-local provenance and point at immutable CString storage.
unsafe impl Send for Argv {}
// SAFETY: argv and its pointees are only ever read during execv.
unsafe impl Sync for Argv {}

impl Argv {
    fn exec(&self, paths: &[CString], _args: &[CString]) -> io::Result<()> {
        let mut refused = None;
        let mut missing = None;
        for path in paths {
            // SAFETY: path and argv are NUL terminated; _args owns argv's backing strings.
            unsafe { execv(path.as_ptr(), self.0.as_ptr()) };
            let error = io::Error::last_os_error();
            match error.kind() {
                ErrorKind::NotFound | ErrorKind::NotADirectory => missing = Some(error),
                ErrorKind::PermissionDenied => refused = Some(error),
                _ => return Err(error),
            }
        }
        Err(refused
            .or(missing)
            .unwrap_or_else(|| ErrorKind::NotFound.into()))
    }
}

fn required<T>(pipe: &Option<T>) -> io::Result<&T> {
    pipe.as_ref().ok_or_else(|| ErrorKind::BrokenPipe.into())
}

fn signal(pgid: c_int, sig: c_int) -> io::Result<bool> {
    // SAFETY: pgid was created by process_group(0) and checked against our PID and 0/1.
    if unsafe { kill(-pgid, sig) } == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(ESRCH) {
        Ok(false)
    } else {
        Err(error)
    }
}

fn retryable(error: &io::Error) -> bool {
    matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted)
}

fn set_nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: fd is borrowed from an owned pipe. F_GETFL takes no third argument.
    let flags = unsafe { fcntl(fd, F_GETFL) };
    // SAFETY: F_SETFL takes an integer argument, preserving existing flags on this pipe.
    if flags < 0 || unsafe { fcntl(fd, F_SETFL, flags | O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn wait_ready(
    fd: RawFd,
    events: c_short,
    deadline: Instant,
    cancel: &AtomicBool,
) -> io::Result<()> {
    loop {
        let slice = wait_slice(deadline, cancel)?;
        let mut entry = PollFd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: entry is one initialized pollfd and fd is borrowed from the caller's pipe.
        let result = unsafe { poll(&raw mut entry, 1, slice.as_millis().max(1) as c_int) };
        if result > 0 {
            return Ok(());
        }
        if result < 0 {
            let error = io::Error::last_os_error();
            if error.kind() != ErrorKind::Interrupted {
                return Err(error);
            }
        }
    }
}

pub(super) fn pipe_read<T: AsRawFd + Read>(
    pipe: &mut T,
    bytes: &mut [u8],
    deadline: Instant,
    cancel: &AtomicBool,
) -> io::Result<usize> {
    loop {
        wait_ready(pipe.as_raw_fd(), POLLIN, deadline, cancel)?;
        match pipe.read(bytes) {
            Err(error) if retryable(&error) => {}
            result => return result,
        }
    }
}
