//! End-to-end `lora-train` CLI tests for Slice T2:
//! - Byte-identical saved `adapter_model.safetensors` & `optimizer_state.safetensors` ON vs OFF (`accum=1` & `accum=2`).
//! - `crate::json::parse` validation of every JSONL line (`run_start`, `micro_batch` with `null` vs
//!   numeric breakdown, `opt_step` with per-step `kernel_trace_active`, `checkpoint_write` for T1
//!   periodic + final + `--yield-on-file` `exit 75`, `run_end`).
//! - `--resume` append to existing JSONL.
//! - Multi-step GPU `--trace-kernels --trace-kernels-steps 1..=3` + cooperative yield (`exit 75`)
//!   finalizing both JSONL `run_end` and streaming trace JSON.

use crate::{TmpPath, alloc_guard, write_disk_model};
use rustymetal::lora::{OPTIMIZER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::json::{self, Json};
use std::fs;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn run_cmd(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(bin()).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn parse_jsonl(path: &std::path::Path) -> Vec<Json> {
    let text = fs::read_to_string(path).unwrap();
    assert!(!text.trim().is_empty(), "{} is empty", path.display());
    text.lines().map(|l| json::parse(l).unwrap_or_else(|e| panic!("bad JSONL line {l:?}: {e}"))).collect()
}

#[cfg(windows)]
#[test]
fn windows_telemetry_refuses_link_destinations_and_appends_to_regular_jsonl() {
    use std::path::Path;

    let _g = alloc_guard();
    let root = TmpPath::dir("lora-win-telemetry-links", "root");
    let model = root.join("model");
    write_disk_model(&model, 31);
    let data = root.join("sft.jsonl");
    let data_bytes = b"{\"prompt\":\"ab\",\"response\":\"cd\"}\r\n";
    fs::write(&data, data_bytes).unwrap();
    let out_dir = root.join("adapter");
    let run = |telemetry: &Path| {
        run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", data.to_str().unwrap(),
            "--rank", "2", "--alpha", "4", "--steps", "1", "--telemetry-jsonl", telemetry.to_str().unwrap(),
            "--out", out_dir.to_str().unwrap(), model.to_str().unwrap(),
        ])
    };

    let hardlink = root.join("data-alias.jsonl");
    fs::hard_link(&data, &hardlink).expect("create hardlink to the training input");
    let (code, _, err) = run(&hardlink);
    assert_eq!(code, Some(2), "telemetry hardlink stderr={err}");
    assert_eq!(err.trim(), "lora-train: --telemetry-jsonl path overlaps a training input or output");
    assert_eq!(fs::read(&data).unwrap(), data_bytes);
    assert_eq!(fs::read(&hardlink).unwrap(), data_bytes);
    assert!(!out_dir.exists(), "hardlink refusal created training output");

    let sentinel = root.join("unrelated.jsonl");
    let prefix = b"{ \"event\": \"sentinel\" }\r\n";
    fs::write(&sentinel, prefix).unwrap();
    let symlink = root.join("sentinel-alias.jsonl");
    match std::os::windows::fs::symlink_file(&sentinel, &symlink) {
        Ok(()) => {
            let (code, _, err) = run(&symlink);
            assert_eq!(code, Some(2), "telemetry file symlink stderr={err}");
            assert_eq!(err.trim(), "lora-train: --telemetry-jsonl must be a regular file path");
            assert!(fs::symlink_metadata(&symlink).unwrap().file_type().is_symlink());
            assert_eq!(fs::read(&symlink).unwrap(), prefix);
            assert_eq!(fs::read(&sentinel).unwrap(), prefix);
            assert!(!out_dir.exists(), "file symlink refusal created training output");
        }
        Err(err) if err.raw_os_error() == Some(1314) => {
            eprintln!("skipping telemetry file symlink case: ERROR_PRIVILEGE_NOT_HELD ({err})");
        }
        Err(err) => panic!("failed to create telemetry file symlink: {err}"),
    }

    let regular = root.join("telemetry.jsonl");
    fs::write(&regular, prefix).unwrap();
    let (code, _, err) = run(&regular);
    assert_eq!(code, Some(0), "regular telemetry append stderr={err}");
    let bytes = fs::read(&regular).unwrap();
    assert!(bytes.starts_with(prefix), "telemetry append changed the existing JSONL prefix");
    let events = parse_jsonl(&regular);
    assert_eq!(events[1].get("event").and_then(Json::as_str), Some("run_start"));
    let end = events.last().unwrap();
    assert_eq!(end.get("event").and_then(Json::as_str), Some("run_end"));
    assert_eq!(end.get("completed_opt_steps").and_then(Json::as_u64), Some(1));
    assert_eq!(fs::read(&data).unwrap(), data_bytes);
    assert_eq!(fs::read(&sentinel).unwrap(), prefix);
}

#[test]
fn lora_train_cli_telemetry_byte_parity_schema_periodic_and_resume_append() {
    let _g = alloc_guard();
    let root = TmpPath::dir("lora-s2-cli", "parity");
    let model = root.join("model");
    write_disk_model(&model, 31);
    let data = root.join("sft.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n{\"prompt\":\"de\",\"response\":\"ac\"}\n",
    )
    .unwrap();
    let ms = model.to_str().unwrap();
    let ds = data.to_str().unwrap();

    for accum in [1usize, 2usize] {
        let out_off = root.join(format!("off_a{accum}"));
        let out_on = root.join(format!("on_a{accum}"));
        let telem = root.join(format!("telem_a{accum}.jsonl"));
        let accum_s = accum.to_string();

        let (c0, _, e0) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4",
            "--steps", "4", "--save-every", "2", "--accum", &accum_s, "--seed", "7",
            "--out", out_off.to_str().unwrap(), ms,
        ]);
        assert_eq!(c0, Some(0), "off accum={accum} failed: {e0}");

        let (c1, _, e1) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4",
            "--steps", "4", "--save-every", "2", "--accum", &accum_s, "--seed", "7",
            "--telemetry-jsonl", telem.to_str().unwrap(),
            "--out", out_on.to_str().unwrap(), ms,
        ]);
        assert_eq!(c1, Some(0), "on accum={accum} failed: {e1}");

        assert_eq!(
            fs::read(out_off.join(WEIGHTS_FILE)).unwrap(),
            fs::read(out_on.join(WEIGHTS_FILE)).unwrap(),
            "accum={accum}: adapter_model.safetensors bytes differ with telemetry ON"
        );
        assert_eq!(
            fs::read(out_off.join(OPTIMIZER_STATE_FILE)).unwrap(),
            fs::read(out_on.join(OPTIMIZER_STATE_FILE)).unwrap(),
            "accum={accum}: optimizer_state.safetensors bytes differ with telemetry ON"
        );

        let evs = parse_jsonl(&telem);
        assert_eq!(evs.first().unwrap().get("event").and_then(Json::as_str), Some("run_start"));
        assert_eq!(evs.first().unwrap().get("schema").and_then(Json::as_u64), Some(1));
        assert_eq!(evs.first().unwrap().get("trainer").and_then(Json::as_str), Some("lora-train"));
        assert_eq!(evs.first().unwrap().get("save_every").and_then(Json::as_u64), Some(2));
        assert_eq!(evs.first().unwrap().get("kernel_trace_active").and_then(Json::as_bool), Some(false));
        assert_eq!(evs.last().unwrap().get("event").and_then(Json::as_str), Some("run_end"));
        assert_eq!(evs.last().unwrap().get("completed_opt_steps").and_then(Json::as_u64), Some(4));

        let mbs: Vec<&Json> = evs.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("micro_batch")).collect();
        assert_eq!(mbs.len(), 4 * accum);
        if accum == 1 {
            assert!(mbs.iter().all(|e| e.get("elapsed_ms").is_some_and(Json::is_null)));
            assert!(mbs.iter().all(|e| e.get("gpu_ms").is_some_and(Json::is_null)));
            assert!(mbs.iter().all(|e| e.get("dispatches").is_some_and(Json::is_null)));
        } else {
            assert!(mbs.iter().all(|e| e.get("elapsed_ms").and_then(Json::as_f64).is_some()));
            assert!(mbs.iter().all(|e| e.get("dispatches").and_then(Json::as_u64).is_some()));
        }
        assert!(mbs.iter().all(|e| e.get("chosen_logp_delta").is_none()), "lora-train must omit DPO fields");

        let ckpts: Vec<&Json> = evs.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("checkpoint_write")).collect();
        assert_eq!(ckpts.len(), 2, "expected periodic step 2 + final step 4 checkpoint_write");
        assert_eq!(ckpts[0].get("opt_step").and_then(Json::as_u64), Some(2));
        assert_eq!(ckpts[0].get("reason").and_then(Json::as_str), Some("periodic_step"));
        assert!(ckpts[0].get("bytes_written").and_then(Json::as_u64).unwrap() > 0);
        assert_eq!(ckpts[1].get("opt_step").and_then(Json::as_u64), Some(4));
        assert_eq!(ckpts[1].get("reason").and_then(Json::as_str), Some("completed"));
    }

    // --resume appends cleanly to an existing telemetry JSONL
    let split_out = root.join("split_out");
    let split_telem = root.join("split_telem.jsonl");
    let (c_a, _, e_a) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4",
        "--steps", "4", "--max-steps-this-run", "2", "--telemetry-jsonl", split_telem.to_str().unwrap(),
        "--out", split_out.to_str().unwrap(), ms,
    ]);
    assert_eq!(c_a, Some(0), "slice 1 failed: {e_a}");
    let n1 = parse_jsonl(&split_telem).len();
    let (c_b, _, e_b) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", ds,
        "--resume", split_out.to_str().unwrap(), "--max-steps-this-run", "2",
        "--telemetry-jsonl", split_telem.to_str().unwrap(),
        "--out", split_out.to_str().unwrap(), ms,
    ]);
    assert_eq!(c_b, Some(0), "slice 2 failed: {e_b}");
    let evs_all = parse_jsonl(&split_telem);
    assert!(evs_all.len() > n1, "resume must append to existing JSONL");
    assert_eq!(evs_all.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("run_start")).count(), 2);
    assert_eq!(evs_all.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("run_end")).count(), 2);
}

#[test]
fn lora_train_gpu_trace_kernels_and_yield_finalization() {
    let _g = alloc_guard();
    let root = TmpPath::dir("lora-s2-gpu-trace", "yield");
    let model = root.join("model");
    write_disk_model(&model, 37);
    let data = root.join("sft.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n{\"prompt\":\"de\",\"response\":\"ac\"}\n",
    )
    .unwrap();
    let ms = model.to_str().unwrap();
    let ds = data.to_str().unwrap();

    // 1. Multi-step GPU --trace-kernels --trace-kernels-steps 2..=3 on 4-step run (Metal-only;
    //    non-macOS platforms assert the pinned exit-2 Metal refusal with zero writes).
    let out1 = root.join("out_trace");
    let telem1 = root.join("telem_trace.jsonl");
    let trace1 = root.join("trace_2_3.json");
    let (c1, _, e1) = run_cmd(&[
        "lora-train", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4", "--steps", "4",
        "--telemetry-jsonl", telem1.to_str().unwrap(),
        "--trace-kernels", trace1.to_str().unwrap(),
        "--trace-kernels-steps", "2..=3",
        "--out", out1.to_str().unwrap(), ms,
    ]);
    if cfg!(target_os = "macos") {
        assert_eq!(c1, Some(0), "gpu trace failed: {e1}");
        let tjson = json::parse(&fs::read_to_string(&trace1).unwrap()).unwrap();
        assert_eq!(tjson.get("format").and_then(Json::as_str), Some("rmx-train-kernel-trace-v1"));
        let steps = tjson.get("steps").and_then(Json::as_array).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].get("opt_step").and_then(Json::as_u64), Some(2));
        assert_eq!(steps[1].get("opt_step").and_then(Json::as_u64), Some(3));
        assert!(!steps[0].get("kernel_profile").and_then(Json::as_array).unwrap().is_empty());
        assert!(!steps[0].get("kernel_trace").and_then(Json::as_array).unwrap().is_empty());

        let evs1 = parse_jsonl(&telem1);
        let opt_flags: Vec<(u64, bool)> = evs1
            .iter()
            .filter(|e| e.get("event").and_then(Json::as_str) == Some("opt_step"))
            .map(|e| (
                e.get("opt_step").and_then(Json::as_u64).unwrap(),
                e.get("kernel_trace_active").and_then(Json::as_bool).unwrap(),
            ))
            .collect();
        assert_eq!(opt_flags, vec![(1, false), (2, true), (3, true), (4, false)]);
    } else {
        assert_eq!(c1, Some(2), "non-Metal trace must fail with exit 2: {e1}");
        assert_eq!(e1, "lora-train: --trace-kernels requires the Metal GPU backend\n");
        assert!(!telem1.exists() && !trace1.exists(), "non-Metal refusal must not write files");
    }

    // 2. Cooperative yield (exit 75) finalizes JSONL run_end (and streaming trace JSON on Metal)
    let out_y = root.join("out_yield");
    let telem_y = root.join("telem_yield.jsonl");
    let trace_y = root.join("trace_yield.json");
    let yflag = root.join("yield.now");
    fs::write(&yflag, "1").unwrap();
    if cfg!(target_os = "macos") {
        let (cy, _, ey) = run_cmd(&[
            "lora-train", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4", "--steps", "4",
            "--yield-on-file", yflag.to_str().unwrap(), "--min-hold-secs", "0",
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--trace-kernels", trace_y.to_str().unwrap(),
            "--trace-kernels-steps", "1..=3",
            "--out", out_y.to_str().unwrap(), ms,
        ]);
        assert_eq!(cy, Some(75), "expected exit 75 on yield: {ey}");
        let evs_y = parse_jsonl(&telem_y);
        assert_eq!(evs_y.last().unwrap().get("event").and_then(Json::as_str), Some("run_end"));
        assert_eq!(evs_y.last().unwrap().get("completed_opt_steps").and_then(Json::as_u64), Some(1));
        assert!(evs_y.iter().any(|e| {
            e.get("event").and_then(Json::as_str) == Some("checkpoint_write")
                && e.get("reason").and_then(Json::as_str) == Some("cooperative_yield")
        }));
        let ty = json::parse(&fs::read_to_string(&trace_y).unwrap()).unwrap();
        let ysteps = ty.get("steps").and_then(Json::as_array).unwrap();
        assert_eq!(ysteps.len(), 1);
        assert_eq!(ysteps[0].get("opt_step").and_then(Json::as_u64), Some(1));
    } else {
        let (cy, _, ey) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4", "--steps", "4",
            "--yield-on-file", yflag.to_str().unwrap(), "--min-hold-secs", "0",
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--out", out_y.to_str().unwrap(), ms,
        ]);
        assert_eq!(cy, Some(75), "expected exit 75 on CPU yield: {ey}");
        let evs_y = parse_jsonl(&telem_y);
        assert_eq!(evs_y.last().unwrap().get("event").and_then(Json::as_str), Some("run_end"));
        assert_eq!(evs_y.last().unwrap().get("completed_opt_steps").and_then(Json::as_u64), Some(1));
        assert!(evs_y.iter().any(|e| {
            e.get("event").and_then(Json::as_str) == Some("checkpoint_write")
                && e.get("reason").and_then(Json::as_str) == Some("cooperative_yield")
        }));
    }
}
