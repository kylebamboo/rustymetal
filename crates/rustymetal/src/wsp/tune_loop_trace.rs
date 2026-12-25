//! Tune-loop process and host-cache telemetry alongside the shared Metal sampler.

use crate::preflight::PeakMemTracer;
use kernels::metal::{host, sys};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Peaks {
    rss: Option<u64>,
    footprint: Option<u64>,
    file_backed: Option<u64>,
}

pub(super) struct TuneTrace {
    sampler: PeakMemTracer,
    peaks: Arc<Mutex<Peaks>>,
    start_footprint: Option<u64>,
    start_file_backed: Option<u64>,
    start_live: isize,
}

fn rss() -> Option<u64> {
    let pid = i32::try_from(std::process::id()).ok()?;
    host::pid_rusage(pid).ok().map(|s| s.resident_size)
}

impl TuneTrace {
    pub(super) fn start() -> Self {
        let start_live = crate::alloc::live_bytes();
        let start_footprint = host::self_phys_footprint();
        let start_file_backed = sys::vm_statistics().map(|s| s.file_backed_bytes);
        let peaks = Arc::new(Mutex::new(Peaks::default()));
        let shared = Arc::clone(&peaks);
        let sampler = PeakMemTracer::start_with_sample(move |file_backed| {
            if let Ok(mut p) = shared.lock() {
                p.rss = p.rss.max(rss());
                p.footprint = p.footprint.max(host::self_phys_footprint());
                p.file_backed = p.file_backed.max(file_backed);
            }
        });
        Self {
            sampler,
            peaks,
            start_footprint,
            start_file_backed,
            start_live,
        }
    }

    pub(super) fn sampler(&self) -> &PeakMemTracer {
        &self.sampler
    }

    pub(super) fn finish(self) {
        let trace = self.sampler.finish();
        eprintln!("{}", trace.summary_line());
        if let Ok(p) = self.peaks.lock() {
            let show = |v: Option<u64>| v.map_or_else(|| "unavailable".into(), |n| n.to_string());
            let growth = p
                .file_backed
                .zip(self.start_file_backed)
                .map(|(peak, start)| peak.saturating_sub(start));
            let footprint_delta = host::self_phys_footprint()
                .zip(self.start_footprint)
                .map(|(end, start)| (i128::from(end) - i128::from(start)).to_string())
                .unwrap_or_else(|| "unavailable".into());
            eprintln!(
                "wsp tune-loop: peak_metal_bytes={} peak_rss_bytes={} peak_footprint_bytes={} peak_file_backed_growth_bytes={} post_drop_footprint_delta_bytes={} post_drop_live_delta_bytes={}",
                trace.peak_metal_alloc_bytes,
                show(p.rss),
                show(p.footprint),
                show(growth),
                footprint_delta,
                crate::alloc::live_bytes().saturating_sub(self.start_live),
            );
        }
    }
}
