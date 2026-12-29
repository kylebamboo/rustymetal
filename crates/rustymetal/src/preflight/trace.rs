//! Metal and host VM sampling for memory traces.

use super::gib;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const TRACE_INTERVAL_MS: u64 = 100;

/// Result of [`PeakMemTracer`]: peaks over a run (Addendum #1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeakMemTrace {
    pub peak_metal_alloc_bytes: u64,
    pub peak_wired_bytes: u64,
    pub min_avail_bytes: u64,
    pub samples: u64,
}

impl PeakMemTrace {
    /// One-line summary for `--trace-peak-mem`.
    pub fn summary_line(&self) -> String {
        format!(
            "preflight: peak-mem trace: peak metal alloc {} GiB, peak wired {} GiB, min reclaimable {} GiB, {} samples",
            gib(self.peak_metal_alloc_bytes),
            gib(self.peak_wired_bytes),
            gib(self.min_avail_bytes),
            self.samples
        )
    }
}

fn sanitized(t: &PeakMemTrace) -> PeakMemTrace {
    let mut out = t.clone();
    if out.min_avail_bytes == u64::MAX {
        out.min_avail_bytes = 0;
    }
    out
}

/// Background sampler of `vm_statistics()` + `MTLDevice currentAllocatedSize` every 100 ms.
/// Clean stop/join on [`PeakMemTracer::finish`] or `Drop`. Thread spawn failure is fail-open
/// (no samples); it never panics.
pub struct PeakMemTracer {
    shared: Arc<Mutex<PeakMemTrace>>,
    device: Option<Arc<kernels::metal::Device>>,
    stop: Option<mpsc::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Current readings from the two probes used by the peak sampler.
pub struct MemorySample {
    pub metal_alloc_bytes: Option<u64>,
    pub peak_metal_alloc_bytes: Option<u64>,
    pub vm: Option<kernels::metal::sys::VmStats>,
}

fn sample_memory(device: Option<&kernels::metal::Device>, state: &Mutex<PeakMemTrace>) -> MemorySample {
    let mut sample = MemorySample {
        metal_alloc_bytes: device.map(|d| d.current_allocated_size()),
        peak_metal_alloc_bytes: None,
        vm: kernels::metal::sys::vm_statistics(),
    };
    if let Ok(mut t) = state.lock() {
        t.samples = t.samples.saturating_add(1);
        if let Some(bytes) = sample.metal_alloc_bytes {
            t.peak_metal_alloc_bytes = t.peak_metal_alloc_bytes.max(bytes);
            sample.peak_metal_alloc_bytes = Some(t.peak_metal_alloc_bytes);
        }
        if let Some(s) = sample.vm {
            t.peak_wired_bytes = t.peak_wired_bytes.max(s.wired_bytes);
            t.min_avail_bytes = t.min_avail_bytes.min(s.available_bytes());
        }
    }
    sample
}

impl PeakMemTracer {
    /// Start sampling on a background thread.
    pub fn start() -> Self {
        Self::start_with_sample(|_| {})
    }

    pub(crate) fn start_with_sample(mut observe: impl FnMut(Option<u64>) + Send + 'static) -> Self {
        Self::start_observing(true, move |sample| observe(sample.vm.map(|s| s.file_backed_bytes)))
    }

    /// Observe the periodic readings as well as collecting peaks. CPU runs can disable the Metal probe.
    pub fn start_observing(probe_metal: bool, mut observe: impl FnMut(MemorySample) + Send + 'static) -> Self {
        let shared = Arc::new(Mutex::new(PeakMemTrace { min_avail_bytes: u64::MAX, ..PeakMemTrace::default() }));
        let (tx, rx) = mpsc::channel::<()>();
        let state = Arc::clone(&shared);
        let device = if probe_metal { kernels::metal::Device::system_default().ok().map(Arc::new) } else { None };
        let sample_device = device.clone();
        let handle = std::thread::Builder::new()
            .name("preflight-peak-mem".to_string())
            .spawn(move || {
                let mut sample = || observe(sample_memory(sample_device.as_deref(), &state));
                sample();
                loop {
                    match rx.recv_timeout(Duration::from_millis(TRACE_INTERVAL_MS)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) => sample(),
                    }
                }
                sample();
            })
            .ok();
        PeakMemTracer { shared, device, stop: Some(tx), handle }
    }

    /// Current trace without stopping the sampler.
    pub fn snapshot(&self) -> PeakMemTrace {
        self.shared.lock().map(|t| sanitized(&t)).unwrap_or_default()
    }

    /// Take an immediate synchronous sample of `MTLDevice::currentAllocatedSize` and
    /// `vm_statistics()` on the calling thread and fold it into the running peaks (capturing
    /// short load/prefill spikes between 100 ms background ticks).
    pub fn sample_now(&self) {
        self.read_now();
    }

    /// Sample synchronously, returning the current readings and updating the running peaks.
    pub fn read_now(&self) -> MemorySample {
        sample_memory(self.device.as_deref(), &self.shared)
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    /// Stop sampling, join the thread and return the final trace.
    pub fn finish(mut self) -> PeakMemTrace {
        self.shutdown();
        self.snapshot()
    }
}

impl Drop for PeakMemTracer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
