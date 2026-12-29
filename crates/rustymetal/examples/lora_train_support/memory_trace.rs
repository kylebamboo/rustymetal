use kernels::metal::host;
use rustymetal::alloc;
use rustymetal::preflight::{MemorySample, PeakMemTrace, PeakMemTracer};
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct MicroBatch {
    pub index: usize,
    pub total: usize,
    pub width: usize,
}

struct Phase {
    name: &'static str,
    step: Option<usize>,
    batch: Option<MicroBatch>,
}

struct TraceState {
    started: Instant,
    last_report: Instant,
    phase: Phase,
}

impl TraceState {
    fn report(&mut self, event: &str, sample: MemorySample) {
        let show = |value: Option<u64>| value.map_or_else(|| "-".into(), |n| n.to_string());
        let step = self.phase.step.map_or_else(|| "-".into(), |n| n.to_string());
        let batch = self.phase.batch.map_or_else(|| "-".into(), |b| format!("{}/{}", b.index, b.total));
        let width = self.phase.batch.map_or_else(|| "-".into(), |b| b.width.to_string());
        let footprint = host::self_phys_footprint();
        let swap = host::swap_usage().map(|s| s.used_bytes);
        self.last_report = Instant::now();
        let _ = writeln!(
            io::stderr().lock(),
            "lora memory: event={event} phase={} elapsed_ms={} step={step} micro_batch={batch} token_width={width} live_bytes={} live_peak_bytes={} mapped_bytes={} cached_bytes={} metal_bytes={} metal_peak_bytes={} footprint_bytes={} swap_bytes={} wired_bytes={} file_backed_bytes={} compressor_bytes={}",
            self.phase.name,
            self.last_report.duration_since(self.started).as_millis(),
            alloc::live_bytes(),
            alloc::peak_bytes(),
            alloc::mapped_bytes(),
            alloc::cached_bytes(),
            show(sample.metal_alloc_bytes),
            show(sample.peak_metal_alloc_bytes),
            show(footprint),
            show(swap),
            show(sample.vm.map(|s| s.wired_bytes)),
            show(sample.vm.map(|s| s.file_backed_bytes)),
            show(sample.vm.map(|s| s.compressor_bytes)),
        );
    }
}

struct RunningTrace {
    sampler: PeakMemTracer,
    state: Arc<Mutex<TraceState>>,
}

pub(super) struct TrainingMemoryTrace(Option<RunningTrace>);

impl TrainingMemoryTrace {
    pub fn new(enabled: bool, cpu: bool) -> Self {
        Self(enabled.then(|| {
            let started = Instant::now();
            let state = Arc::new(Mutex::new(TraceState {
                started,
                last_report: started,
                phase: Phase { name: "load", step: None, batch: None },
            }));
            let background = Arc::clone(&state);
            let sampler = PeakMemTracer::start_observing(!cpu, move |sample| {
                if let Ok(mut state) = background.lock()
                    && state.last_report.elapsed() >= Duration::from_secs(2)
                {
                    state.report("sample", sample);
                }
            });
            Self::record(&sampler, &state, Phase { name: "load", step: None, batch: None });
            RunningTrace { sampler, state }
        }))
    }

    pub fn phase(&self, name: &'static str) {
        self.mark(Phase { name, step: None, batch: None });
    }

    pub fn training(&self, name: &'static str, step: usize, batch: Option<MicroBatch>) {
        self.mark(Phase { name, step: Some(step), batch });
    }

    fn mark(&self, phase: Phase) {
        if let Some(trace) = &self.0 {
            Self::record(&trace.sampler, &trace.state, phase);
        }
    }

    fn record(sampler: &PeakMemTracer, state: &Mutex<TraceState>, phase: Phase) {
        if let Ok(mut state) = state.lock() {
            state.phase = phase;
            state.report("boundary", sampler.read_now());
        }
    }

    pub fn snapshot(&self) -> Option<PeakMemTrace> {
        self.0.as_ref().map(|trace| trace.sampler.snapshot())
    }

    pub fn finish(self) {
        if let Some(trace) = self.0 {
            trace.sampler.finish();
        }
    }
}
