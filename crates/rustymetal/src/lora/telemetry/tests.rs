#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::json;
use crate::lora::checkpoint::SaveReason;
use std::fs;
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

fn minimal_split_gguf_header(split_count: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
    bytes.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count = 1
    let key = b"split.count";
    bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&4u32.to_le_bytes()); // UINT32
    bytes.extend_from_slice(&split_count.to_le_bytes());
    bytes
}

#[test]
fn cli_value_reader_rejects_following_option_and_preserves_explicit_paths() {
    assert_eq!(TelemetryCliConfig::take_cli_value(None, || Some("--cpu".into())), None);
    assert_eq!(TelemetryCliConfig::take_cli_value(None, || Some("--preflight-only".into())), None);
    assert_eq!(TelemetryCliConfig::take_cli_value(None, || Some("-h".into())), None);
    assert_eq!(
        TelemetryCliConfig::take_cli_value(None, || Some("./--cpu".into())),
        Some("./--cpu".into())
    );
    assert_eq!(
        TelemetryCliConfig::take_cli_value(Some("--cpu"), || panic!("must not consume next")),
        Some("--cpu".into())
    );
    assert_eq!(
        TelemetryCliConfig::take_cli_value(Some(""), || panic!("must not consume next")),
        Some(String::new())
    );
}

#[test]
fn path_overlap_catches_external_input_file_aliases_and_trailing_separators() {
    let dir = TempDir::new("aliases");
    let root = dir.path();

    // 1. HF model dir with symlinked model.safetensors -> external blob + hardlink
    let snap = root.join("snapshot");
    fs::create_dir_all(&snap).unwrap();
    let ext_blob = root.join("ext_model.safetensors");
    let ext_hard = root.join("hard_model.safetensors");
    fs::write(&ext_blob, b"MODEL_WEIGHTS").unwrap();
    fs::hard_link(&ext_blob, &ext_hard).unwrap();
    symlink(&ext_blob, snap.join("model.safetensors")).unwrap();
    for p in [&ext_blob, &ext_hard] {
        let e = validate_diagnostic_paths("lora-train", Some(p), None, &[snap.as_path()]).unwrap_err();
        assert_eq!(e.to_string(), "invalid argument: lora-train: --telemetry-jsonl path overlaps a training input or output");
        let e2 = validate_diagnostic_paths("dpo-train", None, Some(p), &[snap.as_path()]).unwrap_err();
        assert_eq!(e2.to_string(), "invalid argument: dpo-train: --trace-kernels path overlaps a training input or output");
    }

    // 2. Indexed multi-shard HF dir with symlinked shard -> external blob + hardlink
    let idx_snap = root.join("indexed_snapshot");
    fs::create_dir_all(&idx_snap).unwrap();
    let ext_s1 = root.join("ext_s1.safetensors");
    let ext_s2 = root.join("ext_s2.safetensors");
    let hard_s2 = root.join("hard_s2.safetensors");
    fs::write(&ext_s1, b"S1").unwrap();
    fs::write(&ext_s2, b"S2").unwrap();
    fs::hard_link(&ext_s2, &hard_s2).unwrap();
    symlink(&ext_s1, idx_snap.join("custom-00001.safetensors")).unwrap();
    symlink(&ext_s2, idx_snap.join("custom-00002.safetensors")).unwrap();
    fs::write(
        idx_snap.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"custom-00001.safetensors","b":"custom-00002.safetensors"}}"#,
    )
    .unwrap();
    for p in [&ext_s2, &hard_s2] {
        let e = validate_diagnostic_paths("lora-train", Some(p), None, &[idx_snap.as_path()]).unwrap_err();
        assert_eq!(e.to_string(), "invalid argument: lora-train: --telemetry-jsonl path overlaps a training input or output");
    }

    // 3. Split GGUF sibling symlinked -> external blob + hardlink
    let gguf_dir = root.join("gguf");
    fs::create_dir_all(&gguf_dir).unwrap();
    let shard1 = gguf_dir.join("m-00001-of-00002.gguf");
    let shard2_link = gguf_dir.join("m-00002-of-00002.gguf");
    let ext_g2 = root.join("ext_g2.gguf");
    let hard_g2 = root.join("hard_g2.gguf");
    fs::write(&shard1, minimal_split_gguf_header(2)).unwrap();
    fs::write(&ext_g2, b"GGUF_SHARD2").unwrap();
    fs::hard_link(&ext_g2, &hard_g2).unwrap();
    symlink(&ext_g2, &shard2_link).unwrap();
    for p in [&ext_g2, &hard_g2] {
        let e = validate_diagnostic_paths("dpo-train", Some(p), None, &[shard1.as_path()]).unwrap_err();
        assert_eq!(e.to_string(), "invalid argument: dpo-train: --telemetry-jsonl path overlaps a training input or output");
    }

    // 4. Resume/init adapter dir with symlinked adapter_model & optimizer_state + hardlinks
    let ckpt = root.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    let ext_ad = root.join("ext_ad.safetensors");
    let hard_ad = root.join("hard_ad.safetensors");
    let ext_opt = root.join("ext_opt.safetensors");
    let hard_opt = root.join("hard_opt.safetensors");
    fs::write(&ext_ad, b"AD").unwrap();
    fs::hard_link(&ext_ad, &hard_ad).unwrap();
    fs::write(&ext_opt, b"OPT").unwrap();
    fs::hard_link(&ext_opt, &hard_opt).unwrap();
    symlink(&ext_ad, ckpt.join(crate::lora::WEIGHTS_FILE)).unwrap();
    symlink(&ext_opt, ckpt.join(crate::lora::OPTIMIZER_STATE_FILE)).unwrap();
    for p in [&ext_ad, &hard_ad, &ext_opt, &hard_opt] {
        let e = validate_diagnostic_paths("lora-train", Some(p), None, &[ckpt.as_path()]).unwrap_err();
        assert_eq!(e.to_string(), "invalid argument: lora-train: --telemetry-jsonl path overlaps a training input or output");
    }

    // 5. Trailing directory separator on nonexistent paths refused pre-load AND at open time
    let trailing_telem = PathBuf::from(format!("{}/nonexistent_telem/", root.display()));
    let trailing_trace = PathBuf::from(format!("{}/nonexistent_trace/", root.display()));
    let trailing_dot = PathBuf::from(format!("{}/nonexistent_dot/.", root.display()));
    assert_eq!(
        validate_diagnostic_paths("lora-train", Some(&trailing_telem), None, &[]).unwrap_err().to_string(),
        "invalid argument: lora-train: --telemetry-jsonl must be a regular file path"
    );
    assert_eq!(
        validate_diagnostic_paths("lora-train", Some(&trailing_dot), None, &[]).unwrap_err().to_string(),
        "invalid argument: lora-train: --telemetry-jsonl must be a regular file path"
    );
    assert_eq!(
        validate_diagnostic_paths("lora-train", None, Some(&trailing_trace), &[]).unwrap_err().to_string(),
        "invalid argument: lora-train: --trace-kernels must be a regular file path"
    );
    assert!(TelemetryJsonlWriter::open_append_file("lora-train", &trailing_telem).is_err());
    let hdr = KernelTraceHeader { trainer: "lora-train".into(), git_sha: "abc".into(), model: "m".into() };
    assert!(KernelTraceFile::create_new("lora-train", &trailing_trace, &hdr).is_err());
    assert!(!root.join("nonexistent_telem").exists());
    assert!(!root.join("nonexistent_trace").exists());
    assert!(!root.join("nonexistent_dot").exists());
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
