//! Scoped RAII `KernelTraceGuard` and bounded-memory streaming `KernelTraceWriter` /
//! `KernelTraceFile` (`rmx-train-kernel-trace-v1`, `crate::json` only).

use super::paths::{has_trailing_separator, normalize_lexical_path};
use crate::alloc::{TrainAttributionReport, TrainAttributionWindow};
use crate::json::{self, Json};
use crate::{Error, Result};
use kernels::metal::sys::fs::{
    OpenNofollowOptions, file_id, is_nofollow_err, path_file_id_nofollow,
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Format identifier for `--trace-kernels` output JSON.
pub const KERNEL_TRACE_FORMAT: &str = "rmx-train-kernel-trace-v1";
/// Schema version for `--trace-kernels` output JSON.
pub const KERNEL_TRACE_SCHEMA_VERSION: u64 = 1;

/// Envelope header written once when opening a streaming kernel trace.
#[derive(Clone, Debug)]
pub struct KernelTraceHeader {
    pub trainer: String,
    pub git_sha: String,
    pub model: String,
}

/// One aggregated kernel-class entry from `alloc::kernel_profile()`.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelProfileEntry {
    pub kernel_class: String,
    pub dispatches: usize,
    pub gpu_ms: f64,
}

/// One ordered per-dispatch entry from `alloc::kernel_trace()`.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTraceEntry {
    pub detail: String,
    pub gpu_ms: f64,
}

/// Drained kernel profile + ordered dispatch trace for a single selected optimizer step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepKernelTrace {
    pub opt_step: u64,
    pub kernel_profile: Vec<KernelProfileEntry>,
    pub kernel_trace: Vec<KernelTraceEntry>,
    /// Buffer-level LoRA attribution for this selected Metal step.
    pub stage0_attribution: Option<TrainAttributionReport>,
}

impl StepKernelTrace {
    pub fn to_json_value(&self) -> Json {
        let profile = self
            .kernel_profile
            .iter()
            .map(|e| {
                Json::Object(vec![
                    ("kernel_class".into(), Json::String(e.kernel_class.clone())),
                    ("dispatches".into(), Json::from_u64(e.dispatches as u64)),
                    ("gpu_ms".into(), Json::from_f64(e.gpu_ms).unwrap_or(Json::Null)),
                ])
            })
            .collect();
        let trace = self
            .kernel_trace
            .iter()
            .map(|e| {
                Json::Object(vec![
                    ("detail".into(), Json::String(e.detail.clone())),
                    ("gpu_ms".into(), Json::from_f64(e.gpu_ms).unwrap_or(Json::Null)),
                ])
            })
            .collect();
        let mut fields = vec![
            ("opt_step".into(), Json::from_u64(self.opt_step)),
            ("kernel_profile".into(), Json::Array(profile)),
            ("kernel_trace".into(), Json::Array(trace)),
        ];
        if let Some(report) = &self.stage0_attribution {
            fields.push(("stage0_attribution".into(), report.to_json()));
        }
        Json::Object(fields)
    }
}

/// RAII guard arming `alloc::set_kernel_profile(true)` + `alloc::set_kernel_trace(true)` strictly
/// around one selected real optimizer step. Drains and restores both flags to `false` on normal
/// completion (`finish`), error return (`?`), early exit, or panic unwind (`Drop`).
pub struct KernelTraceGuard {
    opt_step: usize,
    flags: Option<(bool, bool)>,
    window: Option<std::result::Result<TrainAttributionWindow, &'static str>>,
}

impl KernelTraceGuard {
    /// Drain stale profile/trace state, then arm both global flags for `opt_step`.
    pub fn enter(opt_step: usize) -> Self {
        Self { opt_step, flags: Some(Self::arm()), window: None }
    }

    /// Arm tracing and the exclusive attribution window together. A refused window never
    /// changes evaluator flags or drains another step's trace.
    #[doc(hidden)]
    pub fn enter_attributed(opt_step: usize) -> Self {
        let mut flags = None;
        let window = TrainAttributionWindow::enter(|| flags = Some(Self::arm()));
        Self { opt_step, flags, window: Some(window) }
    }

    /// Whether this guard acquired tracing for the step.
    #[doc(hidden)]
    pub fn is_armed(&self) -> bool {
        self.flags.is_some()
    }

    fn arm() -> (bool, bool) {
        let flags = (crate::alloc::kernel_profile_active(), crate::alloc::kernel_trace_active());
        let _ = crate::alloc::kernel_profile();
        crate::alloc::set_kernel_trace(true);
        crate::alloc::set_kernel_profile(true);
        flags
    }

    fn restore(flags: (bool, bool)) {
        crate::alloc::set_kernel_profile(flags.0);
        crate::alloc::set_kernel_trace(flags.1);
    }

    /// Drain both tables before restoring flags (toggling the trace clears its table).
    pub fn finish(mut self) -> StepKernelTrace {
        let mut raw_profile = Vec::new();
        let mut raw_trace = Vec::new();
        let window = self.window.take();
        let drain = || {
            if let Some(flags) = self.flags.take() {
                raw_profile = crate::alloc::kernel_profile();
                raw_trace = crate::alloc::kernel_trace();
                Self::restore(flags);
            }
        };
        let stage0_attribution = match window {
            Some(Ok(window)) => Some(window.finish(drain)),
            Some(Err(reason)) => Some(TrainAttributionWindow::refused(reason)),
            None => {
                let mut drain = drain;
                drain();
                None
            }
        };
        let kernel_profile = raw_profile
            .into_iter()
            .map(|(kernel_class, dispatches, secs)| KernelProfileEntry {
                kernel_class,
                dispatches,
                gpu_ms: secs * 1e3,
            })
            .collect();
        let kernel_trace = raw_trace
            .into_iter()
            .map(|(detail, secs)| KernelTraceEntry { detail, gpu_ms: secs * 1e3 })
            .collect();
        StepKernelTrace { opt_step: self.opt_step as u64, kernel_profile, kernel_trace, stage0_attribution }
    }
}

impl Drop for KernelTraceGuard {
    fn drop(&mut self) {
        if let Some(flags) = self.flags.take() {
            let restore = || {
                let _ = crate::alloc::kernel_profile();
                Self::restore(flags);
            };
            if let Some(Ok(window)) = self.window.take() {
                window.cancel(restore);
            } else {
                restore();
            }
        }
    }
}

/// Streaming JSON writer keeping peak trace RAM strictly `O(1 step)`.
pub struct KernelTraceWriter<W: Write> {
    writer: BufWriter<W>,
    steps_written: usize,
    finalized: bool,
}

impl<W: Write> KernelTraceWriter<W> {
    /// Write the opening JSON envelope prefix (`{"format":...,"steps":[`) and flush.
    pub fn new(writer: W, header: &KernelTraceHeader) -> Result<Self> {
        let mut w = BufWriter::new(writer);
        let prefix = format!(
            "{{\"format\":{},\"schema\":{KERNEL_TRACE_SCHEMA_VERSION},\"trainer\":{},\"git_sha\":{},\"model\":{},\"steps\":[",
            json::json_quote(KERNEL_TRACE_FORMAT),
            json::json_quote(&header.trainer),
            json::json_quote(&header.git_sha),
            json::json_quote(&header.model),
        );
        w.write_all(prefix.as_bytes())
            .map_err(|e| Error::Io(format!("kernel trace write: {e}")))?;
        w.flush()
            .map_err(|e| Error::Io(format!("kernel trace flush: {e}")))?;
        Ok(Self { writer: w, steps_written: 0, finalized: false })
    }

    /// Stream one completed step object to the underlying writer and flush immediately.
    pub fn write_step(&mut self, step: &StepKernelTrace) -> Result<()> {
        if self.finalized {
            return Err(Error::Internal("kernel trace writer already finalized".into()));
        }
        if self.steps_written > 0 {
            self.writer
                .write_all(b",")
                .map_err(|e| Error::Io(format!("kernel trace write: {e}")))?;
        }
        let encoded = step.to_json_value().to_json();
        self.writer
            .write_all(encoded.as_bytes())
            .map_err(|e| Error::Io(format!("kernel trace write: {e}")))?;
        self.writer
            .flush()
            .map_err(|e| Error::Io(format!("kernel trace flush: {e}")))?;
        self.steps_written += 1;
        Ok(())
    }

    /// Close the JSON envelope (`]}\n`), flush, and return the inner writer.
    pub fn finish(mut self) -> Result<W> {
        self.writer
            .write_all(b"]}\n")
            .map_err(|e| Error::Io(format!("kernel trace write: {e}")))?;
        self.writer
            .flush()
            .map_err(|e| Error::Io(format!("kernel trace flush: {e}")))?;
        self.finalized = true;
        self.writer
            .into_inner()
            .map_err(|e| Error::Io(format!("kernel trace flush: {}", e.into_error())))
    }

    pub fn steps_written(&self) -> usize {
        self.steps_written
    }
}

/// RAII file-owning streaming kernel trace sink (`create_new(true)` + `O_NOFOLLOW` + `(dev, ino)`
/// ownership check). On `finish()`, closes the JSON array and calls `sync_all()`. On `Drop`
/// without `finish()` (training error, mid-write I/O error, or panic unwind), removes the partial
/// file if and only if `still_ours()` confirms matching `(dev, ino)`.
pub struct KernelTraceFile<W: Write = File> {
    path: PathBuf,
    handle: File,
    writer: Option<KernelTraceWriter<W>>,
    finalized: bool,
}

impl KernelTraceFile<File> {
    /// Atomically create a brand-new trace file (`create_new(true)`, `O_NOFOLLOW`) and write its
    /// header envelope. Maps `AlreadyExists` / `ELOOP` races to the pinned CLI diagnostic.
    pub fn create_new(cmd: &str, path: &Path, header: &KernelTraceHeader) -> Result<Self> {
        Self::create_new_with_sink(cmd, path, header, |f| f)
    }
}

impl<W: Write> KernelTraceFile<W> {
    /// Create a brand-new trace file and wrap the opened `File` in a custom `W: Write` (used by
    /// fault-injection tests to exercise mid-write errors with real `(dev, ino)` `Drop` cleanup).
    #[doc(hidden)]
    pub fn create_new_with_sink(
        cmd: &str,
        path: &Path,
        header: &KernelTraceHeader,
        wrap: impl FnOnce(File) -> W,
    ) -> Result<Self> {
        Self::create_new_with_cloner(cmd, path, header, File::try_clone, wrap)
    }

    pub(crate) fn create_new_with_cloner(
        cmd: &str,
        path: &Path,
        header: &KernelTraceHeader,
        clone_handle: impl FnOnce(&File) -> std::io::Result<File>,
        wrap: impl FnOnce(File) -> W,
    ) -> Result<Self> {
        let norm = normalize_lexical_path(path);
        if std::fs::symlink_metadata(&norm).is_ok() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels output already exists"
            )));
        }
        if has_trailing_separator(path) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels must be a regular file path"
            )));
        }
        let file = OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .open(&norm)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists || is_nofollow_err(&e) {
                    Error::InvalidArgument(format!("{cmd}: --trace-kernels output already exists"))
                } else {
                    Error::Io(format!("{}: {e}", norm.display()))
                }
            })?;
        // Arm the (dev, ino)-checked cleanup guard immediately on `create_new(true)` so a
        // subsequent `try_clone()` or header-write failure unlinks the empty/partial file.
        let mut guard = Self { path: norm, handle: file, writer: None, finalized: false };
        let sink_file = clone_handle(&guard.handle)
            .map_err(|e| Error::Io(format!("{}: {e}", guard.path.display())))?;
        let sink = wrap(sink_file);
        let writer = KernelTraceWriter::new(sink, header)?;
        guard.writer = Some(writer);
        Ok(guard)
    }

    fn still_ours(&self) -> bool {
        match (
            file_id(&self.handle),
            path_file_id_nofollow(&self.path),
            std::fs::symlink_metadata(&self.path),
        ) {
            (Ok(open_id), Ok(path_id), Ok(lmd)) => {
                !lmd.file_type().is_symlink() && lmd.is_file() && open_id == path_id
            }
            _ => false,
        }
    }

    /// Stream one selected step immediately to disk and drop its buffers.
    pub fn write_step(&mut self, step: &StepKernelTrace) -> Result<()> {
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| Error::Internal("kernel trace file writer missing".into()))?;
        w.write_step(step)
    }

    /// Finalize the JSON document (`]}\n`), flush, and `sync_all()`.
    pub fn finish(mut self) -> Result<()> {
        let w = self
            .writer
            .take()
            .ok_or_else(|| Error::Internal("kernel trace file already finalized".into()))?;
        let _inner = w.finish()?;
        self.handle
            .sync_all()
            .map_err(|e| Error::Io(format!("{}: {e}", self.path.display())))?;
        self.finalized = true;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl<W: Write> Drop for KernelTraceFile<W> {
    fn drop(&mut self) {
        if !self.finalized {
            self.writer.take();
            if self.still_ours() {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}
