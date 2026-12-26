//! Wire-level keep-alives during quiet periods, including when decoding a buffered tool call.

use crate::serve::engine::JobEvent;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvError, RecvTimeoutError};
use std::time::Duration;

const INTERVAL: Duration = Duration::from_secs(15);
const KEEP_ALIVE: &[u8] = b": keep-alive\n\n";

pub(in crate::serve) fn recv(
    rx: &Receiver<JobEvent>,
    stream: &mut impl Write,
    streaming: bool,
    cancelled: &AtomicBool,
) -> Result<JobEvent, RecvError> {
    if streaming {
        recv_with_interval(rx, stream, cancelled, INTERVAL)
    } else {
        rx.recv()
    }
}

fn recv_with_interval(
    rx: &Receiver<JobEvent>,
    stream: &mut impl Write,
    cancelled: &AtomicBool,
    interval: Duration,
) -> Result<JobEvent, RecvError> {
    loop {
        match rx.recv_timeout(interval) {
            Ok(event) => return Ok(event),
            Err(RecvTimeoutError::Disconnected) => return Err(RecvError),
            Err(RecvTimeoutError::Timeout) => {
                if stream
                    .write_all(KEEP_ALIVE)
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    cancelled.store(true, Ordering::Relaxed);
                    return Err(RecvError);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn idle_sse_writes_keep_alive_and_cancels_on_write_failure() {
        struct Probe(Vec<u8>);
        impl Write for Probe {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.extend_from_slice(bytes);
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (_sender, rx) = mpsc::channel();
        let cancelled = AtomicBool::new(false);
        let mut probe = Probe(Vec::new());
        assert_eq!(INTERVAL, Duration::from_secs(15));
        assert!(recv_with_interval(&rx, &mut probe, &cancelled, Duration::ZERO).is_err());
        assert_eq!(probe.0, b": keep-alive\n\n");
        assert!(cancelled.load(Ordering::Relaxed));
    }
}
