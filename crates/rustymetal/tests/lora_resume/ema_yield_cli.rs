#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! T11c: End-to-end CLI cooperative yield (`exit 75`) 0-ULP EMA resume parity (with raw step-stat
//! comparison across `lora-train`, `dpo-train --loss orpo`, and `dpo-train --loss dpo` ref-cache
//! metadata parity), EMA-enabled LoRA depth-guard parity, and PEFT-only output-reuse cleanup
//! (normal and fail-closed unsafe sidecar refusal) across both trainers.

use crate::inkling2_and_quant::write_synth_inkling2_loop_gguf;
use crate::{TmpPath, alloc_guard, write_disk_model};
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE,
    WEIGHTS_FILE,
};
use rustymetal::{Device, json, safetensors};
use std::fs;
use std::path::Path;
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

fn safetensors_bits(path: &Path) -> Vec<(String, Vec<u32>)> {
    let st = safetensors::SafeTensors::open(path, Device::Cpu).unwrap();
    let mut keys: Vec<String> = st.names().map(str::to_string).collect();
    keys.sort();
    keys.into_iter()
        .map(|k| (k.clone(), st.get(&k).unwrap().to_bits().unwrap()))
        .collect()
}

/// Extract round-trippable `--telemetry-jsonl` `opt_step` records as exact `f32::to_bits()`
/// tuples `(opt_step, loss_bits, lr_bits, grad_norm_bits, supervised_tokens)`.
fn parse_telemetry_opt_steps(path: &Path) -> Vec<(u64, u32, u32, u32, u64)> {
    let text = fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let j = json::parse_bytes(line.as_bytes()).unwrap();
        if j.get("event").and_then(json::Json::as_str) == Some("opt_step") {
            let step = j.get("opt_step").and_then(json::Json::as_u64).unwrap();
            let loss = (j.get("loss").and_then(json::Json::as_f64).unwrap() as f32).to_bits();
            let lr = (j.get("lr").and_then(json::Json::as_f64).unwrap() as f32).to_bits();
            let gn = (j.get("grad_norm").and_then(json::Json::as_f64).unwrap() as f32).to_bits();
            let toks = j.get("supervised_tokens").and_then(json::Json::as_u64).unwrap();
            out.push((step, loss, lr, gn, toks));
        }
    }
    out
}

/// Extract DPO `--telemetry-jsonl` `micro_batch` reward/margin fields as exact `f32::to_bits()`.
fn parse_telemetry_dpo_micro_batches(path: &Path) -> Vec<(u64, u64, u32, u32, u32)> {
    let text = fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let j = json::parse_bytes(line.as_bytes()).unwrap();
        if j.get("event").and_then(json::Json::as_str) == Some("micro_batch")
            && let Some(chosen) = j.get("chosen_logp_delta").and_then(json::Json::as_f64)
        {
            let step = j.get("opt_step").and_then(json::Json::as_u64).unwrap();
            let micro = j.get("micro_step").and_then(json::Json::as_u64).unwrap();
            let rejected = j.get("rejected_logp_delta").and_then(json::Json::as_f64).unwrap();
            let margin = j.get("margin").and_then(json::Json::as_f64).unwrap();
            out.push((
                step,
                micro,
                (chosen as f32).to_bits(),
                (rejected as f32).to_bits(),
                (margin as f32).to_bits(),
            ));
        }
    }
    out
}

/// Extract `--telemetry-jsonl` `checkpoint_write` records `(opt_step, reason, path, bytes_written)`.
fn parse_telemetry_checkpoint_writes(path: &Path) -> Vec<(u64, String, String, u64)> {
    let text = fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let j = json::parse_bytes(line.as_bytes()).unwrap();
        if j.get("event").and_then(json::Json::as_str) == Some("checkpoint_write") {
            let step = j.get("opt_step").and_then(json::Json::as_u64).unwrap();
            let reason = j.get("reason").and_then(json::Json::as_str).unwrap().to_string();
            let ckpt_path = j.get("path").and_then(json::Json::as_str).unwrap().to_string();
            let bytes = j.get("bytes_written").and_then(json::Json::as_u64).unwrap();
            out.push((step, reason, ckpt_path, bytes));
        }
    }
    out
}

fn assert_dir_ema_parity(label: &str, a: &Path, b: &Path) {
    assert_eq!(
        safetensors_bits(&a.join(WEIGHTS_FILE)),
        safetensors_bits(&b.join(WEIGHTS_FILE)),
        "{label}: live adapter_model.safetensors mismatch"
    );
    assert_eq!(
        safetensors_bits(&a.join(OPTIMIZER_STATE_FILE)),
        safetensors_bits(&b.join(OPTIMIZER_STATE_FILE)),
        "{label}: optimizer_state.safetensors mismatch"
    );
    assert_eq!(
        safetensors_bits(&a.join(EMA_STATE_FILE)),
        safetensors_bits(&b.join(EMA_STATE_FILE)),
        "{label}: ema_state.safetensors mismatch"
    );
    assert_eq!(
        safetensors_bits(&a.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)),
        safetensors_bits(&b.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)),
        "{label}: <dir>/ema/adapter_model.safetensors mismatch"
    );
    assert_eq!(
        fs::read_to_string(a.join(TRAINER_STATE_FILE)).unwrap(),
        fs::read_to_string(b.join(TRAINER_STATE_FILE)).unwrap(),
        "{label}: trainer_state.json mismatch"
    );
}

#[test]
fn ema_cli_exit75_yield_and_output_reuse_cleanup() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("t11_ema_cli_yield", "both");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 1101);
    let model_s = model_dir.to_str().unwrap();
    let lora_data = tmp.join("lora.jsonl");
    fs::write(
        &lora_data,
        "{\"prompt\":\"abcd\",\"response\":\"efgh\"}\n{\"prompt\":\"ijkl\",\"response\":\"mnop\"}\n",
    )
    .unwrap();
    let lora_data_s = lora_data.to_str().unwrap();
    let dpo_data = tmp.join("dpo.jsonl");
    fs::write(
        &dpo_data,
        "{\"prompt\":\"abcd\",\"chosen\":\"efgh\",\"rejected\":\"wxyz\"}\n{\"prompt\":\"ijkl\",\"chosen\":\"mnop\",\"rejected\":\"qrst\"}\n",
    )
    .unwrap();
    let dpo_data_s = dpo_data.to_str().unwrap();

    // 1. Real CLI `exit 75` cooperative yield + EMA inheritance `--resume` 0-ULP parity AND
    //    exact round-trippable `--telemetry-jsonl` `opt_step` parity on `lora-train`.
    {
        let out_cont = tmp.join("lora_cont");
        let telem_cont = tmp.join("lora_cont.jsonl");
        let (code, _, cont_err) = run_cmd(&[
            "lora-train", "--cpu", "--skip-preflight", "--raw", "--data", lora_data_s,
            "--rank", "2", "--alpha", "4", "--steps", "4", "--lr", "1e-3", "--seed", "7",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--telemetry-jsonl", telem_cont.to_str().unwrap(),
            "--out", out_cont.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(0), "lora-train cont failed:\n{cont_err}");

        let out_y = tmp.join("lora_yield");
        let telem_y = tmp.join("lora_yield.jsonl");
        let yfile = tmp.join("lora.yield");
        fs::write(&yfile, b"yield").unwrap();
        let (code, _, ylog) = run_cmd(&[
            "lora-train", "--cpu", "--skip-preflight", "--raw", "--data", lora_data_s,
            "--rank", "2", "--alpha", "4", "--steps", "4", "--lr", "1e-3", "--seed", "7",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--yield-on-file", yfile.to_str().unwrap(), "--min-hold-secs", "0",
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--out", out_y.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(75), "lora-train must exit 75 on yield:\n{ylog}");
        assert!(ylog.contains("[yield] step=1/4 yielded cleanly on"), "missing yield line:\n{ylog}");
        assert!(out_y.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());
        let yield_state = fs::read_to_string(out_y.join(TRAINER_STATE_FILE)).unwrap();
        assert!(yield_state.contains("\"save_reason\": \"cooperative_yield\""));

        let (code, _, rerr) = run_cmd(&[
            "lora-train", "--cpu", "--skip-preflight", "--raw", "--data", lora_data_s,
            "--resume", out_y.to_str().unwrap(),
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--out", out_y.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(0), "lora-train yield resume failed:\n{rerr}");
        let cont_steps = parse_telemetry_opt_steps(&telem_cont);
        let split_steps = parse_telemetry_opt_steps(&telem_y);
        assert_eq!(cont_steps.len(), 4, "expected 4 lora telemetry opt_step records");
        assert_eq!(split_steps, cont_steps, "lora-train telemetry opt_step f32 bits diverged");
        assert_dir_ema_parity("lora-train exit 75 yield-resume", &out_cont, &out_y);
    }

    // 2. Real CLI `exit 75` cooperative yield + EMA inheritance `--resume` 0-ULP parity on
    //    `dpo-train --loss orpo` AND `dpo-train --loss dpo` (verifying `dpo_ref_meta.json`,
    //    zero-recompute ref cache hit, and exact `--telemetry-jsonl` `opt_step` & `micro_batch` bits).
    for loss_kind in ["orpo", "dpo"] {
        let out_cont = tmp.join(format!("dpo_{loss_kind}_cont"));
        let telem_cont = tmp.join(format!("dpo_{loss_kind}_cont.jsonl"));
        let (code, _, cont_err) = run_cmd(&[
            "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
            "--loss", loss_kind, "--rank", "2", "--alpha", "4", "--steps", "4", "--lr", "5e-4", "--seed", "11",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--telemetry-jsonl", telem_cont.to_str().unwrap(),
            "--out", out_cont.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(0), "dpo-train ({loss_kind}) cont failed:\n{cont_err}");

        let out_y = tmp.join(format!("dpo_{loss_kind}_yield"));
        let telem_y = tmp.join(format!("dpo_{loss_kind}_yield.jsonl"));
        let yfile = tmp.join(format!("dpo_{loss_kind}.yield"));
        fs::write(&yfile, b"yield").unwrap();
        let (code, _, ylog) = run_cmd(&[
            "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
            "--loss", loss_kind, "--rank", "2", "--alpha", "4", "--steps", "4", "--lr", "5e-4", "--seed", "11",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--yield-on-file", yfile.to_str().unwrap(), "--min-hold-secs", "0",
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--out", out_y.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(75), "dpo-train ({loss_kind}) must exit 75 on yield:\n{ylog}");
        assert!(ylog.contains("[yield] step=1/4 yielded cleanly on"), "missing yield line:\n{ylog}");
        assert!(out_y.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());
        let yield_state = fs::read_to_string(out_y.join(TRAINER_STATE_FILE)).unwrap();
        assert!(yield_state.contains("\"save_reason\": \"cooperative_yield\""));

        let (code, _, rerr) = run_cmd(&[
            "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
            "--loss", loss_kind, "--resume", out_y.to_str().unwrap(),
            "--telemetry-jsonl", telem_y.to_str().unwrap(),
            "--out", out_y.to_str().unwrap(), model_s,
        ]);
        assert_eq!(code, Some(0), "dpo-train ({loss_kind}) yield resume failed:\n{rerr}");
        let cont_steps = parse_telemetry_opt_steps(&telem_cont);
        let split_steps = parse_telemetry_opt_steps(&telem_y);
        assert_eq!(cont_steps.len(), 4, "expected 4 dpo ({loss_kind}) telemetry opt_step records");
        assert_eq!(split_steps, cont_steps, "dpo-train ({loss_kind}) telemetry opt_step f32 bits diverged");
        let cont_mb = parse_telemetry_dpo_micro_batches(&telem_cont);
        let split_mb = parse_telemetry_dpo_micro_batches(&telem_y);
        assert_eq!(cont_mb.len(), 4, "expected 4 dpo ({loss_kind}) micro_batch telemetry records");
        assert_eq!(split_mb, cont_mb, "dpo-train ({loss_kind}) micro_batch reward/margin f32 bits diverged");
        if loss_kind == "dpo" {
            assert!(
                rerr.contains("ref logprobs: cache hit") && !rerr.contains("ref logprobs: computed"),
                "dpo yield-resume must reuse ref cache without recomputing:\n{rerr}"
            );
            assert_eq!(
                fs::read_to_string(out_cont.join("dpo_ref_meta.json")).unwrap(),
                fs::read_to_string(out_y.join("dpo_ref_meta.json")).unwrap(),
                "dpo_ref_meta.json mismatch after EMA exit-75 yield-resume"
            );
        }
        assert_dir_ema_parity(&format!("dpo-train ({loss_kind}) exit 75 yield-resume"), &out_cont, &out_y);
    }

    // 3. EMA-enabled LoRA loop-depth-guard dispatch (`dev-plan.md:56`): depth-guard passes at
    //    step 2 and saves via `ckpt.save_to_out(..., SaveReason::PeriodicStep, ...)`, recording
    //    a step-2 `periodic_step` `checkpoint_write` event in `--telemetry-jsonl` and persisting
    //    `loop_depth_ref.json`, `ema_state.safetensors`, and `<out>/ema/` with 0-ULP resume parity.
    {
        let loop_gguf = tmp.join("ink_ema_depth.gguf");
        write_synth_inkling2_loop_gguf(&loop_gguf);
        let loop_s = loop_gguf.to_str().unwrap();
        let data_ink = tmp.join("ink_sft.jsonl");
        fs::write(
            &data_ink,
            "{\"prompt\":\"<|message_user|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n",
        )
        .unwrap();
        let data_ink_s = data_ink.to_str().unwrap();

        let out_cont = tmp.join("ink_depth_cont");
        let telem_cont = tmp.join("ink_depth_cont.jsonl");
        let (code, _, cont_err) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", data_ink_s,
            "--rank", "2", "--alpha", "4", "--steps", "4", "--lr", "1e-3", "--seed", "19",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--loop-depth-eval-jsonl", data_ink_s, "--loop-depth-eval-every", "2",
            "--loop-depth-max-drift", "10.0", "--loop-depth-min-final-gain=-10.0",
            "--telemetry-jsonl", telem_cont.to_str().unwrap(),
            "--out", out_cont.to_str().unwrap(), loop_s,
        ]);
        assert_eq!(code, Some(0), "lora depth-guard EMA cont failed:\n{cont_err}");
        assert!(out_cont.join("loop_depth_ref.json").is_file());
        assert!(out_cont.join("loop_depth_history.jsonl").is_file());
        assert!(out_cont.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());
        let cont_writes = parse_telemetry_checkpoint_writes(&telem_cont);
        assert!(
            cont_writes.iter().any(|(step, reason, path, bytes)| {
                *step == 2
                    && reason == "periodic_step"
                    && path == &out_cont.display().to_string()
                    && *bytes > 0
            }),
            "EMA depth-guard cont run MUST emit step-2 periodic_step checkpoint_write: {cont_writes:?}"
        );

        let out_split = tmp.join("ink_depth_split");
        let telem_split = tmp.join("ink_depth_split.jsonl");
        let (code1, _, err1) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", data_ink_s,
            "--rank", "2", "--alpha", "4", "--steps", "4", "--max-steps-this-run", "3",
            "--lr", "1e-3", "--seed", "19",
            "--ema-decay", "0.9", "--ema-start-step", "1",
            "--loop-depth-eval-jsonl", data_ink_s, "--loop-depth-eval-every", "2",
            "--loop-depth-max-drift", "10.0", "--loop-depth-min-final-gain=-10.0",
            "--telemetry-jsonl", telem_split.to_str().unwrap(),
            "--out", out_split.to_str().unwrap(), loop_s,
        ]);
        assert_eq!(code1, Some(0), "lora depth-guard EMA part1 failed:\n{err1}");
        assert!(out_split.join("loop_depth_ref.json").is_file());
        assert!(out_split.join("loop_depth_history.jsonl").is_file());
        assert!(out_split.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());
        let split_writes = parse_telemetry_checkpoint_writes(&telem_split);
        assert!(
            split_writes.iter().any(|(step, reason, path, bytes)| {
                *step == 2
                    && reason == "periodic_step"
                    && path == &out_split.display().to_string()
                    && *bytes > 0
            }),
            "EMA depth-guard split part1 MUST emit step-2 periodic_step checkpoint_write: {split_writes:?}"
        );

        let (code2, _, err2) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--data", data_ink_s,
            "--resume", out_split.to_str().unwrap(),
            "--loop-depth-eval-jsonl", data_ink_s, "--loop-depth-eval-every", "2",
            "--loop-depth-max-drift", "10.0", "--loop-depth-min-final-gain=-10.0",
            "--telemetry-jsonl", telem_split.to_str().unwrap(),
            "--out", out_split.to_str().unwrap(), loop_s,
        ]);
        assert_eq!(code2, Some(0), "lora depth-guard EMA resume failed:\n{err2}");
        let cont_steps = parse_telemetry_opt_steps(&telem_cont);
        let split_steps = parse_telemetry_opt_steps(&telem_split);
        assert_eq!(cont_steps.len(), 4);
        assert_eq!(split_steps, cont_steps, "depth-guard telemetry opt_step f32 bits diverged");
        assert_eq!(
            fs::read_to_string(out_cont.join("loop_depth_ref.json")).unwrap(),
            fs::read_to_string(out_split.join("loop_depth_ref.json")).unwrap(),
        );
        assert_eq!(
            fs::read_to_string(out_cont.join("loop_depth_history.jsonl")).unwrap(),
            fs::read_to_string(out_split.join("loop_depth_history.jsonl")).unwrap(),
        );
        assert_dir_ema_parity("lora depth-guard EMA resume", &out_cont, &out_split);
    }

    // 4. PEFT-only output reuse (fresh, `--init-adapter`, unowned preservation, AND fail-closed
    //    unsafe sidecar refusal BEFORE touching live PEFT files) on BOTH `lora-train` & `dpo-train`.
    let seed_lora = tmp.join("seed_lora");
    let (code, _, err) = run_cmd(&[
        "lora-train", "--cpu", "--skip-preflight", "--raw", "--data", lora_data_s,
        "--rank", "2", "--alpha", "4", "--steps", "1", "--ema-decay", "0.9",
        "--out", seed_lora.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "seed lora failed:\n{err}");
    assert!(seed_lora.join(EMA_STATE_FILE).is_file());
    assert!(seed_lora.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());

    // 4a. `lora-train` fresh PEFT-only reuse of seeded root retires sidecars + managed `<out>/ema/`.
    let (code, _, err) = run_cmd(&[
        "lora-train", "--cpu", "--skip-preflight", "--raw", "--data", lora_data_s,
        "--rank", "2", "--alpha", "4", "--steps", "1",
        "--out", seed_lora.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "lora fresh reuse failed:\n{err}");
    assert!(!seed_lora.join(TRAINER_STATE_FILE).exists());
    assert!(!seed_lora.join(OPTIMIZER_STATE_FILE).exists());
    assert!(!seed_lora.join(EMA_STATE_FILE).exists());
    assert!(!seed_lora.join(EMA_EXPORT_DIR).exists(), "lora fresh reuse must retire managed ema/");

    // 4b. `dpo-train --init-adapter` PEFT-only reuse retires sidecars + managed `<out>/ema/`.
    let seed_dpo = tmp.join("seed_dpo");
    let (code, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
        "--loss", "orpo", "--rank", "2", "--alpha", "4", "--steps", "1", "--ema-decay", "0.9",
        "--out", seed_dpo.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "seed dpo failed:\n{err}");
    let (code, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
        "--loss", "orpo", "--init-adapter", seed_dpo.to_str().unwrap(),
        "--steps", "1", "--out", seed_dpo.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "dpo init-adapter reuse failed:\n{err}");
    assert!(!seed_dpo.join(TRAINER_STATE_FILE).exists());
    assert!(!seed_dpo.join(OPTIMIZER_STATE_FILE).exists());
    assert!(!seed_dpo.join(EMA_STATE_FILE).exists());
    assert!(!seed_dpo.join(EMA_EXPORT_DIR).exists());

    // 4c. `dpo-train` fresh PEFT-only reuse preserves unowned user files inside `<out>/ema/`.
    let seed_preserve = tmp.join("seed_dpo_preserve");
    let (code, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
        "--loss", "orpo", "--rank", "2", "--alpha", "4", "--steps", "1", "--ema-decay", "0.9",
        "--out", seed_preserve.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "seed dpo preserve failed:\n{err}");
    fs::write(seed_preserve.join(EMA_EXPORT_DIR).join("user_keep.txt"), b"preserve").unwrap();
    let (code, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--skip-preflight", "--raw", "--data", dpo_data_s,
        "--loss", "orpo", "--rank", "2", "--alpha", "4", "--steps", "1",
        "--out", seed_preserve.to_str().unwrap(), model_s,
    ]);
    assert_eq!(code, Some(0), "dpo fresh reuse preserve failed:\n{err}");
    assert!(!seed_preserve.join(EMA_STATE_FILE).exists());
    assert!(seed_preserve.join(EMA_EXPORT_DIR).join("user_keep.txt").is_file());

    // 4d. Unsafe PEFT-only output reuse (directory at `<out>/ema_state.safetensors`) MUST refuse
    //     BEFORE overwriting prior live PEFT pair or removing any sidecar on BOTH trainers!
    for (cmd, data_s, extra_args) in [
        ("lora-train", lora_data_s, &[][..]),
        ("dpo-train", dpo_data_s, &["--loss", "orpo"][..]),
    ] {
        let unsafe_dir = tmp.join(format!("unsafe_peft_reuse_{cmd}"));
        let mut seed_args = vec![
            cmd, "--cpu", "--skip-preflight", "--raw", "--data", data_s,
            "--rank", "2", "--alpha", "4", "--steps", "1", "--ema-decay", "0.9",
            "--out", unsafe_dir.to_str().unwrap(),
        ];
        seed_args.extend_from_slice(extra_args);
        seed_args.push(model_s);
        let (code, _, err) = run_cmd(&seed_args);
        assert_eq!(code, Some(0), "{cmd} unsafe-reuse seed failed:\n{err}");

        fs::remove_file(unsafe_dir.join(EMA_STATE_FILE)).unwrap();
        fs::create_dir(unsafe_dir.join(EMA_STATE_FILE)).unwrap();
        let before_w = fs::read(unsafe_dir.join(WEIGHTS_FILE)).unwrap();
        let before_c = fs::read(unsafe_dir.join(CONFIG_FILE)).unwrap();
        let before_st = fs::read(unsafe_dir.join(TRAINER_STATE_FILE)).unwrap();
        let before_opt = fs::read(unsafe_dir.join(OPTIMIZER_STATE_FILE)).unwrap();
        let before_ema_w = fs::read(unsafe_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap();

        let mut reuse_args = vec![
            cmd, "--cpu", "--skip-preflight", "--raw", "--data", data_s,
            "--rank", "2", "--alpha", "4", "--steps", "1", "--seed", "99",
            "--out", unsafe_dir.to_str().unwrap(),
        ];
        reuse_args.extend_from_slice(extra_args);
        reuse_args.push(model_s);
        let (code, _, err) = run_cmd(&reuse_args);
        assert_ne!(code, Some(0), "{cmd} unsafe PEFT-only reuse must fail closed");
        assert!(err.contains("REFUSED: unsafe file"), "{cmd} unexpected err:\n{err}");
        assert_eq!(fs::read(unsafe_dir.join(WEIGHTS_FILE)).unwrap(), before_w, "{cmd} overwrote live weights");
        assert_eq!(fs::read(unsafe_dir.join(CONFIG_FILE)).unwrap(), before_c, "{cmd} overwrote live config");
        assert_eq!(fs::read(unsafe_dir.join(TRAINER_STATE_FILE)).unwrap(), before_st);
        assert_eq!(fs::read(unsafe_dir.join(OPTIMIZER_STATE_FILE)).unwrap(), before_opt);
        assert_eq!(fs::read(unsafe_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), before_ema_w);
    }
}
