#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::json;
use crate::lora::checkpoint::SaveReason;
use std::io;
use std::os::unix::fs::symlink;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("rmx-telem-unit-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn step_range_grammar_and_window_bounds() {
    assert_eq!(StepRange::parse("1"), Some(StepRange { start: 1, end: 1 }));
    assert_eq!(StepRange::parse("2..=5"), Some(StepRange { start: 2, end: 5 }));
    assert_eq!(StepRange::parse("7..=7"), Some(StepRange { start: 7, end: 7 }));
    for bad in ["", "0", "0..=2", "3..=2", "1..2", "+1", "-1", " 1", "1 ", "1..= 2", "abc", "1..=0"] {
        assert_eq!(StepRange::parse(bad), None, "must reject {bad:?}");
    }
    let r = StepRange::parse("5..=6").unwrap();
    assert!(r.within_window(4, 6));
    assert!(!r.within_window(4, 5));
    assert!(!r.within_window(5, 6));
    assert!(!r.within_window(6, 6));
}

#[test]
fn path_overlap_detects_symlinks_hardlinks_nested_and_yield_sentinel() {
    let dir = TempDir::new("paths");
    let root = dir.path();
    let out = root.join("out");
    let yield_dir = root.join("yield_dir");
    let yield_file = root.join("yield.flag");
    let data = root.join("data.jsonl");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::create_dir_all(&yield_dir).unwrap();
    std::fs::write(&data, "{}\n").unwrap();

    // Distinct check across hardlink and symlink
    let a = root.join("a.jsonl");
    let b_hard = root.join("b_hard.json");
    let b_sym = root.join("b_sym.json");
    std::fs::write(&a, "").unwrap();
    std::fs::hard_link(&a, &b_hard).unwrap();
    symlink(&a, &b_sym).unwrap();
    let err_hard = validate_diagnostic_paths("lora-train", Some(&a), Some(&b_hard), &[]).unwrap_err();
    assert_eq!(err_hard.to_string(), "invalid argument: lora-train: telemetry and kernel trace paths must be distinct");
    let err_sym = validate_diagnostic_paths("lora-train", Some(&a), Some(&b_sym), &[]).unwrap_err();
    assert_eq!(err_sym.to_string(), "invalid argument: lora-train: telemetry and kernel trace paths must be distinct");

    // Nested under <out>/checkpoints and inside empty yield_dir
    let under_ckpt = out.join("checkpoints/step-000001/t.jsonl");
    let inside_yield = yield_dir.join("t.jsonl");
    let sibling = root.join("out_telemetry.jsonl");
    let reserved: [&Path; 4] = [out.as_path(), data.as_path(), yield_dir.as_path(), yield_file.as_path()];
    assert!(validate_diagnostic_paths("lora-train", Some(&under_ckpt), None, &reserved).is_err());
    assert!(validate_diagnostic_paths("lora-train", Some(&inside_yield), None, &reserved).is_err());
    assert!(validate_diagnostic_paths("lora-train", None, Some(&yield_file), &reserved).is_err());
    assert!(validate_diagnostic_paths("lora-train", Some(&sibling), None, &reserved).is_ok());
}

#[test]
fn jsonl_schema_round_trips_and_encodes_nonfinite_as_null() {
    let mut buf = Vec::<u8>::new();
    let mut w = TelemetryJsonlWriter::from_writer(&mut buf);
    w.write_run_start(&RunStartEvent {
        ts_unix_ms: 1_700_000_000_000,
        git_sha: "deadbeef".into(),
        trainer: "dpo-train",
        model: "m.gguf".into(),
        batch: 2,
        accum: 1,
        checkpoint_every: 0,
        save_every: Some(2),
        kernel_trace_active: true,
        model_load_ms: 12.5,
        adapter_init_ms: 1.25,
        metal_post_load_bytes: 4096,
    })
    .unwrap();
    w.write_micro_batch(&MicroBatchEvent {
        opt_step: 1,
        micro_step: 0,
        example_idx: 0,
        seq_width: 16,
        supervised_tokens: 8,
        elapsed_ms: None,
        gpu_ms: None,
        dispatches: None,
        metal_live_bytes: 8192,
        metal_step_peak_bytes: 12288,
        metal_run_peak_bytes: 16384,
        phys_footprint_bytes: None,
        dpo: Some(DpoMicroBatchFields {
            chosen_logp_delta: -0.25,
            rejected_logp_delta: -0.75,
            margin: 0.5,
        }),
    })
    .unwrap();
    w.write_opt_step(&OptStepEvent {
        opt_step: 1,
        loss: f64::NAN,
        lr: 1e-4,
        grad_norm: 0.5,
        step_elapsed_ms: 10.0,
        step_gpu_ms: 5.0,
        supervised_tokens: 8,
        metal_run_peak_bytes: 16384,
        kernel_trace_active: true,
    })
    .unwrap();
    w.write_checkpoint_write(&CheckpointWriteEvent {
        opt_step: 1,
        reason: SaveReason::PeriodicStep,
        write_ms: 3.5,
        bytes_written: 1024,
        path: "out/checkpoints/step-000001".into(),
    })
    .unwrap();
    w.write_run_end(&RunEndEvent {
        completed_opt_steps: 1,
        total_supervised_tokens: 8,
        pure_train_ms: 10.0,
        total_checkpoint_write_ms: 3.5,
        model_load_ms: 12.5,
        metal_run_peak_bytes: 16384,
    })
    .unwrap();
    drop(w);

    let text = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5);
    let parsed: Vec<json::Json> = lines.iter().map(|l| json::parse(l).unwrap()).collect();
    assert_eq!(parsed[0].get("event").and_then(json::Json::as_str), Some("run_start"));
    assert_eq!(parsed[0].get("schema").and_then(json::Json::as_u64), Some(1));
    assert_eq!(parsed[1].get("event").and_then(json::Json::as_str), Some("micro_batch"));
    assert!(parsed[1].get("elapsed_ms").is_some_and(json::Json::is_null));
    assert_eq!(parsed[1].get("margin").and_then(json::Json::as_f64), Some(0.5));
    assert_eq!(parsed[2].get("event").and_then(json::Json::as_str), Some("opt_step"));
    assert!(parsed[2].get("loss").is_some_and(json::Json::is_null), "NaN must encode as null");
    assert_eq!(parsed[3].get("reason").and_then(json::Json::as_str), Some("periodic_step"));
    assert_eq!(parsed[4].get("event").and_then(json::Json::as_str), Some("run_end"));
}

struct FailAfterBytes<W: Write> {
    inner: W,
    remaining: usize,
}

impl<W: Write> Write for FailAfterBytes<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected sink failure"));
        }
        let n = buf.len().min(self.remaining);
        let written = self.inner.write(&buf[..n])?;
        self.remaining = self.remaining.saturating_sub(written);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[test]
fn streaming_trace_file_cleans_up_partial_on_mid_write_failure() {
    let dir = TempDir::new("trace-fail");
    let trace_path = dir.path().join("trace.json");
    let header = KernelTraceHeader {
        trainer: "lora-train".into(),
        git_sha: "abc".into(),
        model: "m".into(),
    };
    let step = StepKernelTrace {
        opt_step: 1,
        kernel_profile: vec![KernelProfileEntry {
            kernel_class: "matmul".into(),
            dispatches: 3,
            gpu_ms: 1.5,
        }],
        kernel_trace: vec![KernelTraceEntry { detail: "matmul [4, 4] F32".into(), gpu_ms: 1.5 }],
    };
    {
        let mut f = KernelTraceFile::create_new_with_sink("lora-train", &trace_path, &header, |file| {
            FailAfterBytes { inner: file, remaining: 260 }
        })
        .unwrap();
        assert!(trace_path.exists());
        f.write_step(&step).unwrap();
        let err = f.write_step(&StepKernelTrace { opt_step: 2, ..step.clone() }).unwrap_err();
        assert!(matches!(err, Error::Io(_)), "expected Error::Io, got {err:?}");
    }
    assert!(!trace_path.exists(), "Drop must unlink unfinalized partial trace file");
}

#[test]
fn kernel_trace_guard_restores_flags_on_panic_unwind() {
    let _gpu = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _g = KernelTraceGuard::enter(1);
        assert!(crate::alloc::kernel_profile_active());
        assert!(crate::alloc::kernel_trace_active());
        panic!("simulated step unwind");
    }));
    assert!(res.is_err());
    assert!(!crate::alloc::kernel_profile_active());
    assert!(!crate::alloc::kernel_trace_active());
    assert!(crate::alloc::kernel_profile().is_empty());
    assert!(crate::alloc::kernel_trace().is_empty());
}
