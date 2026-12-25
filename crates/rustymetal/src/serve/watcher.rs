//! Single-thread Darwin `kqueue` peer-disconnect watcher (`metal::sys::Poller`).
//!
//! Monitors every in-flight HTTP connection's socket with `EVFILT_READ | EV_CLEAR` so client TCP
//! `FIN`/`RST` sets `job.cancelled = true` within `< 20 us` — aborting queued, prefilling, and
//! `stream: false` GPU jobs immediately instead of burning full `max_tokens`.

use kernels::metal::sys::{PollEvent, Poller};
use std::collections::HashMap;
use std::net::TcpStream;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Shared handle to the `kqueue` disconnect watcher.
pub(crate) struct DisconnectWatcher {
    poller: Poller,
    next_token: AtomicUsize,
    entries: Mutex<HashMap<usize, Arc<AtomicBool>>>,
}

/// RAII guard that deregisters a connection's fd from `kqueue` when the request finishes.
pub(crate) struct DisconnectGuard {
    watcher: Arc<DisconnectWatcher>,
    fd: RawFd,
    token: usize,
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.watcher.entries.lock() {
            map.remove(&self.token);
        }
        self.watcher.poller.deregister_read(self.fd);
    }
}

impl DisconnectWatcher {
    pub(crate) fn new() -> Option<Arc<Self>> {
        let poller = Poller::new().ok()?;
        Some(Arc::new(DisconnectWatcher {
            poller,
            next_token: AtomicUsize::new(1),
            entries: Mutex::new(HashMap::new()),
        }))
    }

    /// Register `stream` for immediate peer-EOF cancellation until the returned guard is dropped.
    pub(crate) fn watch(self: &Arc<Self>, stream: &TcpStream, cancelled: &Arc<AtomicBool>) -> Option<DisconnectGuard> {
        let fd = stream.as_raw_fd();
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = self.entries.lock() {
            map.insert(token, Arc::clone(cancelled));
        } else {
            return None;
        }
        if self.poller.register_read(fd, token).is_err() {
            if let Ok(mut map) = self.entries.lock() {
                map.remove(&token);
            }
            return None;
        }
        Some(DisconnectGuard { watcher: Arc::clone(self), fd, token })
    }

    /// Run the `kqueue` event loop until `is_shutdown()` returns `true`.
    pub(crate) fn run_loop(&self, is_shutdown: impl Fn() -> bool) {
        let mut events: Vec<PollEvent> = Vec::with_capacity(64);
        while !is_shutdown() {
            let Ok(n) = self.poller.poll(&mut events, Some(25)) else {
                break;
            };
            if n == 0 {
                continue;
            }
            if let Ok(map) = self.entries.lock() {
                for ev in &events {
                    if (ev.eof || ev.error)
                        && let Some(flag) = map.get(&ev.token)
                    {
                        flag.store(true, Ordering::Release);
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::net::{Shutdown, TcpListener};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[test]
    fn queued_stream_disconnect_is_seen_before_admission() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let done = AtomicBool::new(false);
        let watcher = DisconnectWatcher::new().unwrap();
        let _guard = watcher.watch(&socket, &flag).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| watcher.run_loop(|| done.load(Ordering::Acquire)));
            let (_queued_tx, queued_rx) = mpsc::channel();
            let admission = crate::serve::radix::prefix_diag::AdmissionEvents::wait(&queued_rx, true);
            let closed = client.shutdown(Shutdown::Both);
            let until = Instant::now() + Duration::from_secs(1);
            while !flag.load(Ordering::Acquire) && Instant::now() < until {
                std::thread::yield_now();
            }
            done.store(true, Ordering::Release);
            closed.unwrap();
            assert_eq!(admission.header(), "pending");
            assert!(flag.load(Ordering::Acquire));
        });
    }
}
