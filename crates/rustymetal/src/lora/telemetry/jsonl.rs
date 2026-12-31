//! Strict RFC 8259 JSONL telemetry writer (`rmx-train-telemetry-v1`, schema `1`) using
//! `crate::json` only (zero external crates).

use super::paths::{has_trailing_separator, normalize_lexical_path};
use crate::json::Json;
use crate::lora::checkpoint::SaveReason;
use crate::{Error, Result};
use kernels::metal::sys::fs::{OpenNofollowOptions, is_nofollow_err};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema version for `rmx-train-telemetry-v1` JSONL records.
pub const TELEMETRY_SCHEMA_VERSION: u64 = 1;

/// Current wall-clock timestamp in whole milliseconds since the Unix epoch.
pub fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn json_f64(v: f64) -> Json {
    Json::from_f64(v).unwrap_or(Json::Null)
}

fn json_opt_f64(v: Option<f64>) -> Json {
    v.and_then(Json::from_f64).unwrap_or(Json::Null)
}

fn json_opt_u64(v: Option<u64>) -> Json {
    v.map_or(Json::Null, Json::from_u64)
}

/// One `auto_probe` telemetry record emitted and flushed when `--autotune` / `--recalibrate`
/// resolves a training plan (excluded from `pure_train_ms`).
#[derive(Clone, Debug)]
pub struct AutoProbeEvent {
    pub ts_unix_ms: u64,
    pub trainer: &'static str,
    pub source: &'static str,
    pub cache_path: Option<String>,
    pub batch: u64,
    pub ckpt_layers: u64,
    pub num_layers: u64,
    pub budget_bytes: u64,
    pub static_bytes: u64,
    pub measured_peak_bytes: u64,
    pub probe_elapsed_ms: f64,
    pub candidates_tried: u64,
    pub stopped_climb_reason: Option<String>,
}

impl AutoProbeEvent {
    pub fn to_json_value(&self) -> Json {
        Json::Object(vec![
            ("event".into(), Json::String("auto_probe".into())),
            ("schema".into(), Json::from_u64(TELEMETRY_SCHEMA_VERSION)),
            ("ts_unix_ms".into(), Json::from_u64(self.ts_unix_ms)),
            ("trainer".into(), Json::String(self.trainer.into())),
            ("source".into(), Json::String(self.source.into())),
            (
                "cache_path".into(),
                self.cache_path
                    .as_deref()
                    .map_or(Json::Null, |p| Json::String(p.into())),
            ),
            ("batch".into(), Json::from_u64(self.batch)),
            ("ckpt_layers".into(), Json::from_u64(self.ckpt_layers)),
            ("num_layers".into(), Json::from_u64(self.num_layers)),
            ("budget_bytes".into(), Json::from_u64(self.budget_bytes)),
            ("static_bytes".into(), Json::from_u64(self.static_bytes)),
            ("measured_peak_bytes".into(), Json::from_u64(self.measured_peak_bytes)),
            ("probe_elapsed_ms".into(), json_f64(self.probe_elapsed_ms)),
            ("candidates_tried".into(), Json::from_u64(self.candidates_tried)),
            (
                "stopped_climb_reason".into(),
                self.stopped_climb_reason
                    .as_deref()
                    .map_or(Json::Null, |r| Json::String(r.into())),
            ),
        ])
    }
}

/// One `run_start` telemetry record emitted once right before the training loop begins.
#[derive(Clone, Debug)]
pub struct RunStartEvent {
    pub ts_unix_ms: u64,
    pub git_sha: String,
    pub trainer: &'static str,
    pub model: String,
    pub batch: u64,
    pub accum: u64,
    pub checkpoint_every: u64,
    pub save_every: Option<u64>,
    pub kernel_trace_active: bool,
    pub model_load_ms: f64,
    pub adapter_init_ms: f64,
    pub metal_post_load_bytes: u64,
}

impl RunStartEvent {
    pub fn to_json_value(&self) -> Json {
        Json::Object(vec![
            ("event".into(), Json::String("run_start".into())),
            ("schema".into(), Json::from_u64(TELEMETRY_SCHEMA_VERSION)),
            ("ts_unix_ms".into(), Json::from_u64(self.ts_unix_ms)),
            ("git_sha".into(), Json::String(self.git_sha.clone())),
            ("trainer".into(), Json::String(self.trainer.into())),
            ("model".into(), Json::String(self.model.clone())),
            ("batch".into(), Json::from_u64(self.batch)),
            ("accum".into(), Json::from_u64(self.accum)),
            ("checkpoint_every".into(), Json::from_u64(self.checkpoint_every)),
            ("save_every".into(), json_opt_u64(self.save_every)),
            ("kernel_trace_active".into(), Json::Bool(self.kernel_trace_active)),
            ("model_load_ms".into(), json_f64(self.model_load_ms)),
            ("adapter_init_ms".into(), json_f64(self.adapter_init_ms)),
            ("metal_post_load_bytes".into(), Json::from_u64(self.metal_post_load_bytes)),
        ])
    }
}

/// DPO-only per-micro-batch preference reward fields (`dpo-train`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpoMicroBatchFields {
    pub chosen_logp_delta: f64,
    pub rejected_logp_delta: f64,
    pub margin: f64,
}

/// One `micro_batch` telemetry record (`elapsed_ms`, `gpu_ms`, `dispatches` are `None` / `null`
/// on fused `accum == 1` steps where forward/backward/update share a single eval boundary).
#[derive(Clone, Debug)]
pub struct MicroBatchEvent {
    pub opt_step: u64,
    pub micro_step: u64,
    pub example_idx: u64,
    pub seq_width: u64,
    pub supervised_tokens: u64,
    pub elapsed_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub dispatches: Option<u64>,
    pub metal_live_bytes: u64,
    pub metal_step_peak_bytes: u64,
    pub metal_run_peak_bytes: u64,
    pub phys_footprint_bytes: Option<u64>,
    pub dpo: Option<DpoMicroBatchFields>,
}

impl MicroBatchEvent {
    pub fn to_json_value(&self) -> Json {
        let mut fields = vec![
            ("event".into(), Json::String("micro_batch".into())),
            ("opt_step".into(), Json::from_u64(self.opt_step)),
            ("micro_step".into(), Json::from_u64(self.micro_step)),
            ("example_idx".into(), Json::from_u64(self.example_idx)),
            ("seq_width".into(), Json::from_u64(self.seq_width)),
            ("supervised_tokens".into(), Json::from_u64(self.supervised_tokens)),
            ("elapsed_ms".into(), json_opt_f64(self.elapsed_ms)),
            ("gpu_ms".into(), json_opt_f64(self.gpu_ms)),
            ("dispatches".into(), json_opt_u64(self.dispatches)),
            ("metal_live_bytes".into(), Json::from_u64(self.metal_live_bytes)),
            ("metal_step_peak_bytes".into(), Json::from_u64(self.metal_step_peak_bytes)),
            ("metal_run_peak_bytes".into(), Json::from_u64(self.metal_run_peak_bytes)),
            ("phys_footprint_bytes".into(), json_opt_u64(self.phys_footprint_bytes)),
        ];
        if let Some(dpo) = self.dpo {
            fields.push(("chosen_logp_delta".into(), json_f64(dpo.chosen_logp_delta)));
            fields.push(("rejected_logp_delta".into(), json_f64(dpo.rejected_logp_delta)));
            fields.push(("margin".into(), json_f64(dpo.margin)));
        }
        Json::Object(fields)
    }
}

/// One `opt_step` telemetry record emitted and flushed after each completed optimizer step.
#[derive(Clone, Debug)]
pub struct OptStepEvent {
    pub opt_step: u64,
    pub vfdpo: Option<crate::dpo::VfdpoStepMetrics>,
    pub loss: f64,
    pub lr: f64,
    pub grad_norm: f64,
    pub step_elapsed_ms: f64,
    pub step_gpu_ms: f64,
    pub supervised_tokens: u64,
    pub metal_run_peak_bytes: u64,
    pub kernel_trace_active: bool,
}

impl OptStepEvent {
    pub fn to_json_value(&self) -> Json {
        let mut fields = vec![
            ("event".into(), Json::String("opt_step".into())),
            ("opt_step".into(), Json::from_u64(self.opt_step)),
            ("loss".into(), json_f64(self.loss)),
            ("lr".into(), json_f64(self.lr)),
            ("grad_norm".into(), json_f64(self.grad_norm)),
            ("step_elapsed_ms".into(), json_f64(self.step_elapsed_ms)),
            ("step_gpu_ms".into(), json_f64(self.step_gpu_ms)),
            ("supervised_tokens".into(), Json::from_u64(self.supervised_tokens)),
            ("metal_run_peak_bytes".into(), Json::from_u64(self.metal_run_peak_bytes)),
            ("kernel_trace_active".into(), Json::Bool(self.kernel_trace_active)),
        ];
        if let Some(v) = self.vfdpo {
            let drift_number = |value: f32| if value.to_bits() == 0 {
                crate::json::parse("0.0").unwrap_or_else(|_| Json::from_u64(0))
            } else {
                json_f64(f64::from(value))
            };
            fields.extend([
                ("kl_t1_t2_est".into(), drift_number(v.kl_t1_t2_est)),
                ("p99_abs_logp_drift".into(), drift_number(v.p99_abs_logp_drift)),
                ("N".into(), Json::from_u64(v.n as u64)),
                ("T".into(), json_f64(f64::from(v.temperature))),
                ("schedule".into(), Json::String(v.schedule.as_str().into())),
            ]);
        }
        Json::Object(fields)
    }
}

/// One `checkpoint_write` telemetry record emitted and flushed after every successful save.
#[derive(Clone, Debug)]
pub struct CheckpointWriteEvent {
    pub opt_step: u64,
    pub reason: SaveReason,
    pub write_ms: f64,
    pub bytes_written: u64,
    pub path: String,
}

impl CheckpointWriteEvent {
    pub fn to_json_value(&self) -> Json {
        Json::Object(vec![
            ("event".into(), Json::String("checkpoint_write".into())),
            ("opt_step".into(), Json::from_u64(self.opt_step)),
            ("reason".into(), Json::String(self.reason.as_str().into())),
            ("write_ms".into(), json_f64(self.write_ms)),
            ("bytes_written".into(), Json::from_u64(self.bytes_written)),
            ("path".into(), Json::String(self.path.clone())),
        ])
    }
}

/// One `run_end` telemetry record emitted and flushed on normal completion or before `exit 75`.
#[derive(Clone, Debug)]
pub struct RunEndEvent {
    pub completed_opt_steps: u64,
    pub total_supervised_tokens: u64,
    pub pure_train_ms: f64,
    pub total_checkpoint_write_ms: f64,
    pub model_load_ms: f64,
    pub metal_run_peak_bytes: u64,
}

impl RunEndEvent {
    pub fn to_json_value(&self) -> Json {
        Json::Object(vec![
            ("event".into(), Json::String("run_end".into())),
            ("completed_opt_steps".into(), Json::from_u64(self.completed_opt_steps)),
            ("total_supervised_tokens".into(), Json::from_u64(self.total_supervised_tokens)),
            ("pure_train_ms".into(), json_f64(self.pure_train_ms)),
            ("total_checkpoint_write_ms".into(), json_f64(self.total_checkpoint_write_ms)),
            ("model_load_ms".into(), json_f64(self.model_load_ms)),
            ("metal_run_peak_bytes".into(), Json::from_u64(self.metal_run_peak_bytes)),
        ])
    }
}

/// Line-buffered JSONL writer backed by any `W: Write` (file in production, injectable sink in tests).
pub struct TelemetryJsonlWriter<W: Write> {
    writer: BufWriter<W>,
}

impl TelemetryJsonlWriter<File> {
    /// Open or create `path` for append using `O_NOFOLLOW` and `fstat().is_file()` verification.
    pub fn open_append_file(cmd: &str, path: &Path) -> Result<Self> {
        if has_trailing_separator(path) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl must be a regular file path"
            )));
        }
        let norm = normalize_lexical_path(path);
        if let Ok(md) = std::fs::symlink_metadata(&norm)
            && (md.file_type().is_symlink() || !md.is_file())
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl must be a regular file path"
            )));
        }
        let file = OpenNofollowOptions::new()
            .create(true)
            .append(true)
            .open(&norm)
            .map_err(|e| {
                if is_nofollow_err(&e) || e.kind() == std::io::ErrorKind::IsADirectory {
                    Error::InvalidArgument(format!("{cmd}: --telemetry-jsonl must be a regular file path"))
                } else {
                    Error::Io(format!("{}: {e}", norm.display()))
                }
            })?;
        let fmd = file.metadata().map_err(|e| Error::Io(format!("{}: {e}", norm.display())))?;
        if !fmd.is_file() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl must be a regular file path"
            )));
        }
        Ok(Self::from_writer(file))
    }
}

impl<W: Write> TelemetryJsonlWriter<W> {
    pub fn from_writer(writer: W) -> Self {
        Self { writer: BufWriter::new(writer) }
    }

    fn write_record(&mut self, obj: Json, flush: bool) -> Result<()> {
        let line = obj.to_json();
        self.writer
            .write_all(line.as_bytes())
            .map_err(|e| Error::Io(format!("telemetry jsonl write: {e}")))?;
        self.writer
            .write_all(b"\n")
            .map_err(|e| Error::Io(format!("telemetry jsonl write: {e}")))?;
        if flush {
            self.flush()?;
        }
        Ok(())
    }

    pub fn write_auto_probe(&mut self, ev: &AutoProbeEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), true)
    }

    pub fn write_run_start(&mut self, ev: &RunStartEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), true)
    }

    pub fn write_micro_batch(&mut self, ev: &MicroBatchEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), false)
    }

    pub fn write_opt_step(&mut self, ev: &OptStepEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), true)
    }

    /// Flush one record after a complete GS-CISPO cohort commits.
    pub fn write_rl_cohort(&mut self, step: &crate::dpo::rl::RlStepStats) -> Result<()> {
        let floats = |values: &[f32]| Json::Array(values.iter().map(|&v| json_f64(f64::from(v))).collect());
        let event = Json::Object(vec![
            ("event".into(), Json::String("opt_step".into())),
            ("schema".into(), Json::from_u64(TELEMETRY_SCHEMA_VERSION)),
            ("opt_step".into(), Json::from_u64(u64::from(step.completed_steps))),
            ("next_example_idx".into(), Json::from_u64(step.next_example_idx as u64)),
            ("loss".into(), floats(&step.loss)),
            ("grad_norm".into(), floats(&step.grad_norm)),
            ("kl_t1_t2_est".into(), json_f64(f64::from(step.kl_t1_t2_est))),
            ("p99_abs_logp_drift".into(), json_f64(f64::from(step.p99_abs_logp_drift))),
            ("N".into(), Json::from_u64(step.n as u64)),
            ("T".into(), json_f64(f64::from(step.temperature))),
            ("schedule".into(), Json::String(step.schedule.as_str().into())),
            ("group_attempts".into(), Json::from_u64(u64::from(step.attempts))),
            ("group_discards".into(), Json::from_u64(u64::from(step.discards))),
        ]);
        self.write_record(event, true)
    }

    pub fn write_checkpoint_write(&mut self, ev: &CheckpointWriteEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), true)
    }

    pub fn write_run_end(&mut self, ev: &RunEndEvent) -> Result<()> {
        self.write_record(ev.to_json_value(), true)
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().map_err(|e| Error::Io(format!("telemetry jsonl flush: {e}")))
    }
}
