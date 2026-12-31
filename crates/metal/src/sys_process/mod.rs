//! Safe deadline-bound subprocess I/O with process-tree ownership.

use std::collections::VecDeque;
use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix::PlatformChild;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::PlatformChild;
#[cfg(all(test, unix))]
mod tests;
#[cfg(any(test, windows))]
mod windows_layout;

const POLL_SLICE: Duration = Duration::from_millis(100);
const STDERR_CAPACITY: usize = 16 * 1024;

/// Owns all pipes, the process tree and a cancellable bounded stderr drain.
pub struct ProcessGroupChild {
    child: PlatformChild,
    stderr: StderrDrain,
}

impl ProcessGroupChild {
    pub fn spawn(argv: &[String]) -> io::Result<Self> {
        let (program, args) = argv.split_first().ok_or(ErrorKind::InvalidInput)?;
        let mut child = PlatformChild::spawn(program, args)?;
        let mut pipe = child.take_stderr()?;
        let stderr =
            StderrDrain::start(move |bytes, deadline, cancel| pipe.read(bytes, deadline, cancel))?;
        Ok(Self { child, stderr })
    }

    /// Write a single frame, observing the same monotonic deadline as its response.
    pub fn write_all(&mut self, bytes: &[u8], deadline: Instant) -> io::Result<()> {
        self.child.write_all(bytes, deadline)
    }

    /// A successful zero-byte read indicates EOF.
    pub fn read(&mut self, bytes: &mut [u8], deadline: Instant) -> io::Result<usize> {
        self.child.read(bytes, deadline)
    }

    /// Detect output already pending before a request starts.
    pub fn has_output(&self) -> io::Result<bool> {
        self.child.has_output()
    }

    /// Immediately retire the instance and return its bounded stderr tail.
    pub fn shutdown(&mut self) -> io::Result<Vec<u8>> {
        let teardown = self.child.shutdown();
        let tail = self.stderr.finish();
        teardown.and(tail)
    }
}

impl Drop for ProcessGroupChild {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

struct StderrDrain {
    cancel: Arc<AtomicBool>,
    tail: Arc<Mutex<VecDeque<u8>>>,
    worker: Option<JoinHandle<()>>,
}

impl StderrDrain {
    fn start(
        mut read: impl FnMut(&mut [u8], Instant, &AtomicBool) -> io::Result<usize> + Send + 'static,
    ) -> io::Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_CAPACITY)));
        let worker_cancel = Arc::clone(&cancel);
        let worker_tail = Arc::clone(&tail);
        let worker = thread::Builder::new()
            .name("reward-stderr".into())
            .spawn(move || {
                let mut buffer = [0; 4096];
                while !worker_cancel.load(Ordering::Relaxed) {
                    let deadline = Instant::now() + POLL_SLICE;
                    match read(&mut buffer, deadline, &worker_cancel) {
                        Ok(0) => break,
                        Ok(n) => {
                            let Ok(mut tail) = worker_tail.lock() else {
                                break;
                            };
                            let excess = (tail.len() + n).saturating_sub(STDERR_CAPACITY);
                            tail.drain(..excess);
                            tail.extend(&buffer[..n]);
                        }
                        Err(err) if err.kind() == ErrorKind::TimedOut => {}
                        Err(_) => break,
                    }
                }
            })?;
        Ok(Self {
            cancel,
            tail,
            worker: Some(worker),
        })
    }

    fn finish(&mut self) -> io::Result<Vec<u8>> {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| io::Error::other("stderr worker panicked"))?;
        }
        let tail = self
            .tail
            .lock()
            .map_err(|_| io::Error::other("stderr tail lock poisoned"))?;
        Ok(tail.iter().copied().collect())
    }
}

fn wait_slice(deadline: Instant, cancel: &AtomicBool) -> io::Result<Duration> {
    if cancel.load(Ordering::Relaxed) || crate::sys::interrupt_requested() {
        return Err(io::Error::new(
            ErrorKind::Interrupted,
            "reward I/O cancelled",
        ));
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(ErrorKind::TimedOut.into());
    }
    Ok(remaining.min(POLL_SLICE))
}

static NEVER_CANCEL: AtomicBool = AtomicBool::new(false);
