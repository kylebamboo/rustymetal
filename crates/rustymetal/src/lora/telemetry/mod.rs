//! Shared training telemetry (`--telemetry-jsonl`, schema `rmx-train-telemetry-v1`) and scoped
//! per-step kernel tracing (`--trace-kernels`, `--trace-kernels-steps`) for `lora-train` and
//! `dpo-train`. Zero extra `crate::eval` sync barriers; pure `crate::json` serialization.

mod attribution;
pub mod jsonl;
pub mod paths;
pub mod trace;

#[cfg(test)]
mod tests;

pub use jsonl::{
    AutoProbeEvent, CheckpointWriteEvent, DpoMicroBatchFields, MicroBatchEvent, OptStepEvent,
    RunEndEvent, RunStartEvent, TELEMETRY_SCHEMA_VERSION, TelemetryJsonlWriter, unix_time_ms,
};
pub use paths::{
    checkpoint_written_bytes, normalize_resolved_path, paths_overlap, same_file_identity,
    validate_diagnostic_paths,
};
pub use trace::{
    KERNEL_TRACE_FORMAT, KERNEL_TRACE_SCHEMA_VERSION, KernelProfileEntry, KernelTraceEntry,
    KernelTraceFile, KernelTraceGuard, KernelTraceHeader, KernelTraceWriter, StepKernelTrace,
};

use crate::lora::checkpoint::peek_trainer_state_metadata;
use crate::{Error, Result};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Inclusive 1-based global optimizer step range parsed from `--trace-kernels-steps` (`N` or `N..=M`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StepRange {
    pub start: usize,
    pub end: usize,
}

impl StepRange {
    /// Strictly parse `N` or `N..=M` (ASCII digits only, positive `usize`, `1 <= N <= M`).
    pub fn parse(spec: &str) -> Option<Self> {
        let parse_pos = |s: &str| -> Option<usize> {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let v: usize = s.parse().ok()?;
            (v >= 1).then_some(v)
        };
        if let Some((lo, hi)) = spec.split_once("..=") {
            let start = parse_pos(lo)?;
            let end = parse_pos(hi)?;
            (start <= end).then_some(Self { start, end })
        } else {
            let n = parse_pos(spec)?;
            Some(Self { start: n, end: n })
        }
    }

    pub fn contains(self, opt_step: usize) -> bool {
        opt_step >= self.start && opt_step <= self.end
    }

    /// True iff `self` lies entirely within this invocation's 1-based optimizer step window
    /// `(start_step + 1)..=end_step` (non-empty).
    pub fn within_window(self, start_step: usize, end_step: usize) -> bool {
        end_step > start_step && self.start >= start_step.saturating_add(1) && self.end <= end_step
    }
}

/// Parsed CLI configuration for Slice T2 diagnostic flags (`--telemetry-jsonl`, `--trace-kernels`,
/// `--trace-kernels-steps`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TelemetryCliConfig {
    pub telemetry_jsonl: Option<PathBuf>,
    pub trace_kernels: Option<PathBuf>,
    pub trace_kernels_steps: Option<StepRange>,
}

impl TelemetryCliConfig {
    pub fn is_any_enabled(&self) -> bool {
        self.telemetry_jsonl.is_some()
            || self.trace_kernels.is_some()
            || self.trace_kernels_steps.is_some()
    }

    /// Read a diagnostic option's value from `--flag=VALUE` (`inline_val`) or the next
    /// space-separated argument (`next_arg`). Rejects a space-form token starting with `'-'` so
    /// a missing value never silently consumes a following CLI flag (`--cpu`, `--preflight-only`),
    /// while preserving explicit paths such as `./--cpu` and `=`-form values.
    pub fn take_cli_value(
        inline_val: Option<&str>,
        next_arg: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        if let Some(v) = inline_val {
            return Some(v.to_string());
        }
        next_arg().filter(|v| !v.starts_with('-'))
    }

    /// Validate flag syntax/value helpers for the CLI parse loop.
    pub fn parse_telemetry_path(cmd: &str, raw: Option<String>) -> Result<PathBuf> {
        match raw {
            Some(v) if !v.trim().is_empty() => Ok(PathBuf::from(v)),
            _ => Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl requires a nonempty path"
            ))),
        }
    }

    pub fn parse_trace_path(cmd: &str, raw: Option<String>) -> Result<PathBuf> {
        match raw {
            Some(v) if !v.trim().is_empty() => Ok(PathBuf::from(v)),
            _ => Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels requires a nonempty path"
            ))),
        }
    }

    pub fn parse_trace_steps(cmd: &str, raw: Option<String>) -> Result<StepRange> {
        raw.as_deref().and_then(StepRange::parse).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"
            ))
        })
    }

    /// Stage 2 validation: flag combinations (no filesystem access).
    pub fn validate_flags(&self, cmd: &str, preflight_only: bool, cpu: bool) -> Result<()> {
        if preflight_only {
            if self.telemetry_jsonl.is_some() {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --telemetry-jsonl cannot be combined with --preflight-only"
                )));
            }
            if self.trace_kernels.is_some() {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --trace-kernels cannot be combined with --preflight-only"
                )));
            }
            if self.trace_kernels_steps.is_some() {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --trace-kernels-steps cannot be combined with --preflight-only"
                )));
            }
        }
        if self.trace_kernels_steps.is_some() && self.trace_kernels.is_none() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels-steps requires --trace-kernels"
            )));
        }
        if self.trace_kernels.is_some() && (cpu || !cfg!(target_os = "macos")) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels requires the Metal GPU backend"
            )));
        }
        Ok(())
    }

    /// Stage 3 validation: path identity, reserved input/output/yield overlaps, existing trace
    /// output, and non-regular telemetry path.
    pub fn validate_paths(&self, cmd: &str, reserved_paths: &[&Path]) -> Result<()> {
        validate_diagnostic_paths(
            cmd,
            self.telemetry_jsonl.as_deref(),
            self.trace_kernels.as_deref(),
            reserved_paths,
        )
    }

    /// Stage 4 validation (post-load or direct): confirm `--trace-kernels-steps` lies within
    /// `(start_step + 1)..=end_step`.
    pub fn validate_step_window(&self, cmd: &str, start_step: usize, end_step: usize) -> Result<()> {
        if let Some(range) = self.trace_kernels_steps
            && !range.within_window(start_step, end_step)
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels-steps must be within this invocation's optimizer steps"
            )));
        }
        Ok(())
    }

    /// Pre-load bounded metadata step-range validation (reads only `trainer_state.json <= 16 MiB`
    /// when `--resume` is present; zero model weights).
    pub fn validate_step_window_preload(
        &self,
        cmd: &str,
        resume: Option<&Path>,
        steps_opt: Option<usize>,
        max_steps_this_run: Option<usize>,
    ) -> Result<()> {
        if self.trace_kernels_steps.is_none() {
            return Ok(());
        }
        let (start_step, total_steps) = if let Some(rdir) = resume {
            let state = peek_trainer_state_metadata(rdir)?;
            (state.completed_steps as usize, state.lr_schedule.total_steps)
        } else {
            (0usize, steps_opt.unwrap_or(60))
        };
        let end_step = max_steps_this_run
            .map_or(total_steps, |k| total_steps.min(start_step.saturating_add(k)));
        self.validate_step_window(cmd, start_step, end_step)
    }

    /// True if `opt_step` (1-based global optimizer step) should be profiled/traced.
    pub fn should_trace_step(&self, opt_step: usize) -> bool {
        self.trace_kernels.is_some()
            && self.trace_kernels_steps.is_none_or(|range| range.contains(opt_step))
    }
}

/// Static per-micro-batch metadata prepared before the trainer step runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MicroBatchSpec {
    pub example_idx: u64,
    pub seq_width: u64,
    pub supervised_tokens: u64,
}

/// Pure in-memory micro-batch measurement buffer used inside unit-returning observer callbacks
/// (zero disk I/O inside `KernelTraceGuard`). Flushed to `TelemetryJsonlWriter` after guard
/// teardown so I/O errors propagate cleanly via `Result`.
pub struct StepTelemetryBuffer {
    opt_step: u64,
    specs: Vec<MicroBatchSpec>,
    events: Vec<MicroBatchEvent>,
    active_start: Option<(Instant, f64, usize)>,
}

impl StepTelemetryBuffer {
    pub fn new(opt_step: usize, specs: Vec<MicroBatchSpec>) -> Self {
        let cap = specs.len();
        Self { opt_step: opt_step as u64, specs, events: Vec::with_capacity(cap), active_start: None }
    }

    pub fn on_micro_batch_start(&mut self, _idx: usize) {
        crate::alloc::reset_step_peak();
        self.active_start = Some((
            Instant::now(),
            crate::alloc::gpu_seconds(),
            crate::alloc::dispatches(),
        ));
    }

    pub fn on_micro_batch_end(&mut self, idx: usize, dpo: Option<DpoMicroBatchFields>) {
        let Some(spec) = self.specs.get(idx).copied() else {
            return;
        };
        let (elapsed_ms, gpu_ms, dispatches) = match self.active_start.take() {
            Some((t0, gpu0, disp0)) => {
                let elapsed = t0.elapsed().as_secs_f64() * 1e3;
                let gpu = (crate::alloc::gpu_seconds() - gpu0).max(0.0) * 1e3;
                let disp = crate::alloc::dispatches().saturating_sub(disp0) as u64;
                (Some(elapsed), Some(gpu), Some(disp))
            }
            None => (None, None, None),
        };
        self.events.push(MicroBatchEvent {
            opt_step: self.opt_step,
            micro_step: idx as u64,
            example_idx: spec.example_idx,
            seq_width: spec.seq_width,
            supervised_tokens: spec.supervised_tokens,
            elapsed_ms,
            gpu_ms,
            dispatches,
            metal_live_bytes: u64::try_from(crate::alloc::live_bytes()).unwrap_or(0),
            metal_step_peak_bytes: crate::alloc::step_peak_bytes(),
            metal_run_peak_bytes: u64::try_from(crate::alloc::peak_bytes()).unwrap_or(0),
            phys_footprint_bytes: kernels::metal::host::self_phys_footprint(),
            dpo,
        });
    }

    /// Record one fused `accum == 1` micro-batch after `step_batch[_indexed]` completes
    /// (`elapsed_ms`, `gpu_ms`, `dispatches` are `None` -> JSON `null`).
    pub fn push_fused_micro_batch(&mut self, dpo: Option<DpoMicroBatchFields>) {
        let Some(spec) = self.specs.first().copied() else {
            return;
        };
        self.events.push(MicroBatchEvent {
            opt_step: self.opt_step,
            micro_step: 0,
            example_idx: spec.example_idx,
            seq_width: spec.seq_width,
            supervised_tokens: spec.supervised_tokens,
            elapsed_ms: None,
            gpu_ms: None,
            dispatches: None,
            metal_live_bytes: u64::try_from(crate::alloc::live_bytes()).unwrap_or(0),
            metal_step_peak_bytes: crate::alloc::step_peak_bytes(),
            metal_run_peak_bytes: u64::try_from(crate::alloc::peak_bytes()).unwrap_or(0),
            phys_footprint_bytes: kernels::metal::host::self_phys_footprint(),
            dpo,
        });
    }

    pub fn events(&self) -> &[MicroBatchEvent] {
        &self.events
    }
}

/// Active training telemetry & streaming kernel-trace session owned by the trainer runtime.
pub struct TrainingTelemetrySession<W: Write = File, T: Write = File> {
    jsonl: Option<TelemetryJsonlWriter<W>>,
    trace: Option<KernelTraceFile<T>>,
    trace_steps: Option<StepRange>,
    model_load_ms: f64,
    total_supervised_tokens: u64,
    pure_train_ms: f64,
    total_checkpoint_write_ms: f64,
}

impl TrainingTelemetrySession<File, File> {
    /// Open configured file sinks (`O_NOFOLLOW` append JSONL and/or `create_new` streaming kernel
    /// trace) and emit `run_start` when JSONL is enabled.
    pub fn start_file(
        cmd: &str,
        cfg: &TelemetryCliConfig,
        run_start: &RunStartEvent,
    ) -> Result<Self> {
        Self::start_file_with_auto_probe(cmd, cfg, None, run_start)
    }

    /// Like [`Self::start_file`], emitting an optional `auto_probe` event immediately before
    /// `run_start` (outside `pure_train_ms`).
    pub fn start_file_with_auto_probe(
        cmd: &str,
        cfg: &TelemetryCliConfig,
        auto_probe: Option<&AutoProbeEvent>,
        run_start: &RunStartEvent,
    ) -> Result<Self> {
        let mut jsonl = cfg
            .telemetry_jsonl
            .as_deref()
            .map(|p| TelemetryJsonlWriter::open_append_file(cmd, p))
            .transpose()?;
        let trace = cfg
            .trace_kernels
            .as_deref()
            .map(|p| {
                KernelTraceFile::create_new(
                    cmd,
                    p,
                    &KernelTraceHeader {
                        trainer: run_start.trainer.to_string(),
                        git_sha: run_start.git_sha.clone(),
                        model: run_start.model.clone(),
                    },
                )
            })
            .transpose()?;
        if let Some(jw) = &mut jsonl {
            if let Some(ap) = auto_probe {
                jw.write_auto_probe(ap)?;
            }
            jw.write_run_start(run_start)?;
        }
        Ok(Self {
            jsonl,
            trace,
            trace_steps: cfg.trace_kernels_steps,
            model_load_ms: run_start.model_load_ms,
            total_supervised_tokens: 0,
            pure_train_ms: 0.0,
            total_checkpoint_write_ms: 0.0,
        })
    }
}

impl<W: Write, T: Write> TrainingTelemetrySession<W, T> {
    /// Construct a session from injectable writers (for deterministic error-propagation tests).
    pub fn from_writers(
        mut jsonl: Option<TelemetryJsonlWriter<W>>,
        trace: Option<KernelTraceFile<T>>,
        trace_steps: Option<StepRange>,
        run_start: Option<&RunStartEvent>,
    ) -> Result<Self> {
        let model_load_ms = run_start.map_or(0.0, |r| r.model_load_ms);
        if let (Some(jw), Some(rs)) = (&mut jsonl, run_start) {
            jw.write_run_start(rs)?;
        }
        Ok(Self {
            jsonl,
            trace,
            trace_steps,
            model_load_ms,
            total_supervised_tokens: 0,
            pure_train_ms: 0.0,
            total_checkpoint_write_ms: 0.0,
        })
    }

    pub fn is_jsonl_active(&self) -> bool {
        self.jsonl.is_some()
    }

    pub fn is_trace_active(&self) -> bool {
        self.trace.is_some()
    }

    pub fn should_trace_step(&self, opt_step: usize) -> bool {
        self.trace.is_some() && self.trace_steps.is_none_or(|r| r.contains(opt_step))
    }

    /// Arm a scoped [`KernelTraceGuard`] if and only if `opt_step` is selected for kernel tracing.
    pub fn begin_step_trace(&self, opt_step: usize) -> Option<KernelTraceGuard> {
        self.should_trace_step(opt_step).then(|| KernelTraceGuard::enter(opt_step))
    }

    /// Stream an optional step trace and write+flush all micro-batch + `opt_step` JSONL records
    /// **after** `KernelTraceGuard` teardown. Propagates the first I/O failure immediately.
    pub fn record_step(
        &mut self,
        step_trace: Option<StepKernelTrace>,
        micro_batches: &[MicroBatchEvent],
        opt_step: &OptStepEvent,
    ) -> Result<()> {
        if let Some(st) = step_trace
            && let Some(tw) = &mut self.trace
        {
            tw.write_step(&st)?;
        }
        self.total_supervised_tokens =
            self.total_supervised_tokens.saturating_add(opt_step.supervised_tokens);
        self.pure_train_ms += opt_step.step_elapsed_ms;
        if let Some(jw) = &mut self.jsonl {
            for mb in micro_batches {
                jw.write_micro_batch(mb)?;
            }
            jw.write_opt_step(opt_step)?;
        }
        Ok(())
    }

    /// Emit and flush a `checkpoint_write` event after a successful checkpoint save.
    pub fn record_checkpoint_write(&mut self, ev: &CheckpointWriteEvent) -> Result<()> {
        self.total_checkpoint_write_ms += ev.write_ms;
        if let Some(jw) = &mut self.jsonl {
            jw.write_checkpoint_write(ev)?;
        }
        Ok(())
    }

    /// Finalize the streaming kernel trace (`]}\n` + `sync_all()`) and emit+flush `run_end`.
    /// Must be invoked before `std::process::exit(EXIT_TEMPFAIL)` on cooperative yield.
    pub fn finish(mut self, completed_opt_steps: usize) -> Result<()> {
        if let Some(tw) = self.trace.take() {
            tw.finish()?;
        }
        if let Some(mut jw) = self.jsonl.take() {
            jw.write_run_end(&RunEndEvent {
                completed_opt_steps: completed_opt_steps as u64,
                total_supervised_tokens: self.total_supervised_tokens,
                pure_train_ms: self.pure_train_ms,
                total_checkpoint_write_ms: self.total_checkpoint_write_ms,
                model_load_ms: self.model_load_ms,
                metal_run_peak_bytes: u64::try_from(crate::alloc::peak_bytes()).unwrap_or(0),
            })?;
        }
        Ok(())
    }
}
