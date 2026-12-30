//! Zero-weight CLI contract for Slice T2 (`--telemetry-jsonl`, `--trace-kernels`,
//! `--trace-kernels-steps`, deferred `--verify-recompute-norms`) across both `lora-train` and
//! `dpo-train` against `MISSING` model (`< 1 s`, zero weights).

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::lora::TRAINER_STATE_FILE;
use rustymetal::lora::checkpoint::{
    AdamWState, LrScheduleState, OPTIMIZER_KIND_ADAMW, ParamManifestEntry, SaveReason, TrainerState,
};
use rustymetal::optim::LrScheduleKind;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

fn assert_exit2_exact(args: &[&str], expected_line: &str) {
    let (code, _, err) = run_code(args);
    assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
    assert_eq!(
        err,
        format!("{expected_line}\n"),
        "{args:?}: stderr mismatch"
    );
}

fn write_synth_resume_state(dir: &Path, completed_steps: u32, total_steps: usize) {
    fs::create_dir_all(dir).unwrap();
    let hex64 = "a".repeat(64);
    let state = TrainerState {
        checkpoint_id: hex64.clone(),
        adapter_model_sha256: hex64.clone(),
        adapter_config_sha256: hex64.clone(),
        optimizer_state_sha256: hex64.clone(),
        base_model_sha256: hex64.clone(),
        wsp_patch_digest: None,
        tokenizer_sha256: hex64.clone(),
        model_arch_fingerprint: hex64.clone(),
        peft_type: "LORA".into(),
        peft_experts: false,
        seed: 0,
        dropout_bits: 0.0_f64.to_bits(),
        completed_steps,
        dropout_step: completed_steps,
        next_example_idx: (completed_steps as usize) * 2,
        dataset_len: 3,
        epoch: (completed_steps as usize * 2) / 3,
        dataset_sha256: hex64,
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        batch: 1,
        accum: 1,
        lr_schedule: LrScheduleState {
            kind: LrScheduleKind::Constant,
            max_lr_bits: 1e-3_f32.to_bits(),
            min_lr_bits: 0.0_f32.to_bits(),
            warmup_steps: 0,
            total_steps,
        },
        optimizer_kind: OPTIMIZER_KIND_ADAMW.into(),
        save_reason: Some(SaveReason::PeriodicStep),
        adamw: AdamWState {
            b1_bits: 0.9_f32.to_bits(),
            b2_bits: 0.999_f32.to_bits(),
            eps_bits: 1e-8_f32.to_bits(),
            weight_decay_bits: 0.0_f32.to_bits(),
            loraplus_lr_ratio_bits: 1.0_f32.to_bits(),
            lr_mults_bits: vec![1.0_f32.to_bits()],
            wd_mults_bits: vec![1.0_f32.to_bits()],
        },
        params: vec![ParamManifestEntry {
            name: "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".into(),
            shape: vec![2, 4],
            dtype: "F32".into(),
            saved_storage_dtype: None,
        }],
    };
    fs::write(dir.join(TRAINER_STATE_FILE), state.to_json()).unwrap();
}

pub(super) fn run_contract() {
    let work = TmpPath::dir("train-s2-cli-contract", "root");
    let out_dir = work.join("out");
    let data_file = work.join("data.jsonl");
    let init_dir = work.join("init_ad");
    let resume_dir = work.join("resume_ckpt");
    let merged_dir = work.join("merged");
    let ref_cache = work.join("ref_cache.safetensors");
    let yield_file = work.join("yield.flag");
    let yield_empty_dir = work.join("yield_dir");
    let existing_trace = work.join("existing_trace.json");
    let telem_dir = work.join("telem_as_dir");
    let telem_a = work.join("telem_a.jsonl");
    let telem_hard = work.join("trace_hard.json");
    let telem_sym = work.join("trace_sym.json");
    let good_telem = work.join("good_telem.jsonl");
    let good_trace = work.join("good_trace.json");

    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&init_dir).unwrap();
    fs::create_dir_all(&merged_dir).unwrap();
    fs::create_dir_all(&yield_empty_dir).unwrap();
    fs::create_dir_all(&telem_dir).unwrap();
    fs::write(&data_file, "{}\n").unwrap();
    fs::write(&ref_cache, b"stub").unwrap();
    fs::write(&existing_trace, b"{}\n").unwrap();
    fs::write(&telem_a, b"").unwrap();
    fs::hard_link(&telem_a, &telem_hard).unwrap();
    symlink(&telem_a, &telem_sym).unwrap();
    write_synth_resume_state(&resume_dir, 4, 6);

    let out_s = out_dir.to_str().unwrap();
    let data_s = data_file.to_str().unwrap();
    let init_s = init_dir.to_str().unwrap();
    let res_s = resume_dir.to_str().unwrap();
    let merged_s = merged_dir.to_str().unwrap();
    let ref_s = ref_cache.to_str().unwrap();
    let yf_s = yield_file.to_str().unwrap();
    let yd_s = yield_empty_dir.to_str().unwrap();
    let inside_yd = yield_empty_dir.join("diag.jsonl");
    let inside_yd_s = inside_yd.to_str().unwrap();
    let inside_ckpt = out_dir.join("checkpoints/step-000001/t.jsonl");
    let inside_ckpt_s = inside_ckpt.to_str().unwrap();
    let ex_tr_s = existing_trace.to_str().unwrap();
    let telem_dir_s = telem_dir.to_str().unwrap();
    let telem_a_s = telem_a.to_str().unwrap();
    let telem_hard_s = telem_hard.to_str().unwrap();
    let telem_sym_s = telem_sym.to_str().unwrap();
    let gt_s = good_telem.to_str().unwrap();
    let gtr_s = good_trace.to_str().unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        // 1. --help documents all 3 Slice T2 flags
        let (ok, help_out, help_err) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {help_err}");
        for flag in ["--telemetry-jsonl", "--trace-kernels", "--trace-kernels-steps"] {
            assert!(help_out.contains(flag), "{cmd} --help missing {flag}");
        }

        // 2. Deferred --verify-recompute-norms must fail with exact unknown-flag diagnostic
        assert_exit2_exact(
            &[cmd, "--verify-recompute-norms", "--out", out_s, MISSING],
            &format!("{cmd}: unknown flag --verify-recompute-norms"),
        );

        // 3. Space vs equals parity and empty/missing path refusals
        for args in [
            vec![cmd, "--telemetry-jsonl", "", "--out", out_s, MISSING],
            vec![cmd, "--telemetry-jsonl=", "--out", out_s, MISSING],
            vec![cmd, "--telemetry-jsonl", "   ", "--out", out_s, MISSING],
            vec![cmd, "--out", out_s, MISSING, "--telemetry-jsonl"],
        ] {
            assert_exit2_exact(&args, &format!("{cmd}: --telemetry-jsonl requires a nonempty path"));
        }
        for args in [
            vec![cmd, "--trace-kernels", "", "--out", out_s, MISSING],
            vec![cmd, "--trace-kernels=", "--out", out_s, MISSING],
            vec![cmd, "--out", out_s, MISSING, "--trace-kernels"],
        ] {
            assert_exit2_exact(&args, &format!("{cmd}: --trace-kernels requires a nonempty path"));
        }

        // Valid space vs equals reach identical downstream model-load error (not exit 2)
        let eq_telem = format!("--telemetry-jsonl={gt_s}");
        let eq_trace = format!("--trace-kernels={gtr_s}");
        let eq_steps = "--trace-kernels-steps=1..=2";
        let sp = run_code(&[
            cmd, "--telemetry-jsonl", gt_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "1..=2",
            "--steps", "4", "--out", out_s, MISSING,
        ]);
        let eq = run_code(&[cmd, &eq_telem, &eq_trace, eq_steps, "--steps=4", "--out", out_s, MISSING]);
        assert_eq!(sp, eq, "{cmd}: space vs equals mismatch");
        assert_ne!(sp.0, Some(2), "{cmd}: valid flags should pass pre-load validation: {}", sp.2);
        assert!(!good_telem.exists() && !good_trace.exists(), "{cmd}: pre-load must not create diag files");

        // 4. --preflight-only conflicts for all 3 flags
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--telemetry-jsonl", gt_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl cannot be combined with --preflight-only"),
        );
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--trace-kernels", gtr_s, MISSING],
            &format!("{cmd}: --trace-kernels cannot be combined with --preflight-only"),
        );
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--trace-kernels-steps", "1", MISSING],
            &format!("{cmd}: --trace-kernels-steps cannot be combined with --preflight-only"),
        );

        // 5. --trace-kernels-steps without --trace-kernels, malformed bounds, and --cpu refusal
        assert_exit2_exact(
            &[cmd, "--trace-kernels-steps", "1", "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels-steps requires --trace-kernels"),
        );
        for bad in ["", "0", "0..=2", "3..=2", "1..2", "+1", "-1", "abc"] {
            let eq_bad = format!("--trace-kernels-steps={bad}");
            assert_exit2_exact(
                &[cmd, "--trace-kernels", gtr_s, "--trace-kernels-steps", bad, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"),
            );
            assert_exit2_exact(
                &[cmd, "--trace-kernels", gtr_s, &eq_bad, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"),
            );
        }
        assert_exit2_exact(
            &[cmd, "--cpu", "--trace-kernels", gtr_s, "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels requires the Metal GPU backend"),
        );

        // 6. Step-range bounds against --steps, --max-steps-this-run, and --resume metadata (4/6)
        assert_exit2_exact(
            &[cmd, "--steps", "3", "--trace-kernels", gtr_s, "--trace-kernels-steps", "4", "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels-steps must be within this invocation's optimizer steps"),
        );
        assert_exit2_exact(
            &[cmd, "--steps", "6", "--max-steps-this-run", "2", "--trace-kernels", gtr_s, "--trace-kernels-steps", "2..=3", "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels-steps must be within this invocation's optimizer steps"),
        );
        for out_of_win in ["4", "1..=5", "5..=7"] {
            assert_exit2_exact(
                &[cmd, "--resume", res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", out_of_win, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels-steps must be within this invocation's optimizer steps"),
            );
        }
        let in_win = run_code(&[
            cmd, "--resume", res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "5..=6", "--out", out_s, MISSING,
        ]);
        assert_ne!(in_win.0, Some(2), "{cmd}: in-window 5..=6 should pass pre-load: {}", in_win.2);

        // 7. Distinct-path checks (identical, hardlink, symlink)
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", gt_s, "--trace-kernels", gt_s, "--out", out_s, MISSING],
            &format!("{cmd}: telemetry and kernel trace paths must be distinct"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_a_s, "--trace-kernels", telem_hard_s, "--out", out_s, MISSING],
            &format!("{cmd}: telemetry and kernel trace paths must be distinct"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_a_s, "--trace-kernels", telem_sym_s, "--out", out_s, MISSING],
            &format!("{cmd}: telemetry and kernel trace paths must be distinct"),
        );

        // 8. Input/output/yield overlap checks for BOTH diagnostic flags
        for diag_flag in ["--telemetry-jsonl", "--trace-kernels"] {
            let expected = format!("{cmd}: {diag_flag} path overlaps a training input or output");
            assert_exit2_exact(&[cmd, diag_flag, MISSING, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, data_s, "--data", data_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, res_s, "--resume", res_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, init_s, "--init-adapter", init_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, out_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, inside_ckpt_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, merged_s, "--save-merged", merged_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, yf_s, "--yield-on-file", yf_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, inside_yd_s, "--yield-on-file", yd_s, "--out", out_s, MISSING], &expected);
            if cmd == "dpo-train" {
                assert_exit2_exact(
                    &[cmd, diag_flag, ref_s, "--cache-ref-logprobs", ref_s, "--out", out_s, MISSING],
                    &expected,
                );
            }
        }
        assert!(!yield_file.exists(), "{cmd}: yield file sentinel must not be created");
        assert!(fs::read_dir(&yield_empty_dir).unwrap().next().is_none(), "{cmd}: empty yield dir must stay empty");

        // 9. Existing --trace-kernels target and non-regular --telemetry-jsonl target
        assert_exit2_exact(
            &[cmd, "--trace-kernels", ex_tr_s, "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels output already exists"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_dir_s, "--out", out_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl must be a regular file path"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_sym_s, "--out", out_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl must be a regular file path"),
        );
    }
}
