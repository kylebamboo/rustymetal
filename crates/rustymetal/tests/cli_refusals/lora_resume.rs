//! CLI pre-load refusals and end-to-end `lora-train` `--resume`, `--init-adapter`,
//! `--max-steps-this-run`, and `--save-trainer-state` tests (`docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::{MISSING, TmpPath, assert_refused, run, run_code, run_full, write_tiny_model};
use rustymetal::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};

const CF: &str = "(--rank, --alpha, --dora, --dora-skip-normed, --ia3, --feedforward-modules, --rslora, --dropout, --seed, --targets, --mlp, --linear-attn, --layers, --train-norms, --train-lm-head, --modules-to-save, --rank-pattern, --alpha-pattern)";

#[test]
fn lora_train_resume_and_init_adapter_preload_refusals() {
    // 1. Mutual exclusion
    assert_refused(
        &["lora-train", "--resume", "/nonexistent/a", "--init-adapter", "/nonexistent/b", "--out", "/nonexistent/out", MISSING],
        "--resume and --init-adapter are mutually exclusive",
    );

    // 2. --max-steps-this-run 0 refused pre-load
    assert_refused(
        &["lora-train", "--max-steps-this-run", "0", "--out", "/nonexistent/out", MISSING],
        "--max-steps-this-run must be >= 1",
    );

    // 3. --init-adapter + every adapter-creation flag refused BEFORE check_ia3_cli_flags
    let init_msg = format!("--init-adapter loads an existing adapter and cannot be combined with adapter-creation flags {CF}");
    let resume_msg = format!("--resume loads an existing adapter and trainer state and cannot be combined with adapter-creation flags {CF}");

    let creation_cases: &[&[&str]] = &[
        &["--rank", "4"],
        &["--alpha", "8"],
        &["--dora"],
        &["--dora-skip-normed"],
        &["--ia3"],
        &["--feedforward-modules", "down_proj"],
        &["--ia3", "--rank", "4"], // must win BEFORE check_ia3_cli_flags
        &["--rslora"],
        &["--dropout", "0.0"],
        &["--seed", "0"],
        &["--targets", "attn"],
        &["--mlp"],
        &["--linear-attn"],
        &["--layers", "0"],
        &["--train-norms"],
        &["--train-lm-head"],
        &["--modules-to-save", "norm"],
        &["--rank-pattern", "q_proj:4"],
        &["--alpha-pattern", "q_proj:8"],
    ];

    for extra in creation_cases {
        let mut init_args = vec!["lora-train", "--init-adapter", "/nonexistent/ad", "--out", "/nonexistent/out"];
        init_args.extend_from_slice(extra);
        init_args.push(MISSING);
        assert_refused(&init_args, &init_msg);

        let mut res_args = vec!["lora-train", "--resume", "/nonexistent/ad", "--out", "/nonexistent/out"];
        res_args.extend_from_slice(extra);
        res_args.push(MISSING);
        assert_refused(&res_args, &resume_msg);
    }

    // 4. --help advertises all 4 new flags
    let (ok, out, err) = run_full(&["lora-train", "--help"]);
    assert!(ok, "lora-train --help failed: {err}");
    for flag in ["--resume", "--init-adapter", "--max-steps-this-run", "--save-trainer-state"] {
        assert!(out.contains(flag), "lora-train --help missing {flag}: {out}");
    }
}

#[test]
fn lora_train_cli_split_resume_equals_contiguous_and_sidecar_policy() {
    let root = TmpPath::dir("lora-train-cli-resume", "root");
    let model_dir = root.join("model");
    write_tiny_model(&model_dir);

    let data_path = root.join("train.jsonl");
    std::fs::write(
        &data_path,
        "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n{\"prompt\":\"ij\",\"response\":\"kl\"}\n",
    )
    .unwrap();
    let ms = model_dir.to_str().unwrap();
    let ds = data_path.to_str().unwrap();

    // 1. Single-shot run without --save-trainer-state writes ONLY PEFT files (no sidecars).
    let single_out = root.join("single_peft_only");
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--steps", "2", "--rank", "2", "--alpha", "4",
        "--data", ds, "--out", single_out.to_str().unwrap(), ms,
    ]);
    assert!(ok, "single-shot run failed: {err}");
    assert!(single_out.join(WEIGHTS_FILE).is_file());
    assert!(single_out.join(CONFIG_FILE).is_file());
    assert!(!single_out.join(OPTIMIZER_STATE_FILE).exists());
    assert!(!single_out.join(TRAINER_STATE_FILE).exists());

    // Resuming a PEFT-only directory fails closed with pinned missing-sidecar Io error.
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", single_out.to_str().unwrap(),
        "--data", ds, "--out", single_out.to_str().unwrap(), ms,
    ]);
    assert_eq!(code, Some(1), "expected exit 1: {err}");
    assert!(
        err.contains(&format!(
            "--resume: missing {TRAINER_STATE_FILE} in {} (use --init-adapter {} for fresh AdamW)",
            single_out.display(),
            single_out.display()
        )),
        "unexpected stderr: {err}"
    );

    // 2. Contiguous 1x4 with --save-trainer-state
    let cont_out = root.join("cont_4");
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--steps", "4", "--lr", "2e-3", "--lr-schedule", "cosine",
        "--warmup-steps", "1", "--min-lr", "2e-4", "--loraplus-lr-ratio", "4",
        "--rank", "2", "--alpha", "4", "--dropout", "0.1", "--seed", "42",
        "--batch", "2", "--accum", "2", "--save-trainer-state",
        "--data", ds, "--out", cont_out.to_str().unwrap(), ms,
    ]);
    assert!(ok, "contiguous 1x4 failed: {err}");

    // 3. Split 2x2 with --resume DIR == --out DIR (slice 2 omits hparams -> restored from trainer_state.json)
    let split_out = root.join("split_2x2");
    let split_s = split_out.to_str().unwrap();
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--steps", "4", "--max-steps-this-run", "2",
        "--lr", "2e-3", "--lr-schedule", "cosine", "--warmup-steps", "1", "--min-lr", "2e-4",
        "--loraplus-lr-ratio", "4", "--rank", "2", "--alpha", "4", "--dropout", "0.1", "--seed", "42",
        "--batch", "2", "--accum", "2",
        "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "split slice 1 failed: {err}");
    assert!(split_out.join(OPTIMIZER_STATE_FILE).is_file());
    assert!(split_out.join(TRAINER_STATE_FILE).is_file());

    // Omitting --data on external-data checkpoint fails closed before stepping
    let (code, _, err) = run_code(&["lora-train", "--cpu", "--resume", split_s, "--out", split_s, ms]);
    assert_eq!(code, Some(1), "expected exit 1: {err}");
    assert!(err.contains(&format!("--resume: checkpoint in {split_s} requires --data <file>")), "got: {err}");

    // Slice 2 with --trace-peak-mem verifies s == start_step prints trace line
    let (ok, _, err) = run_full(&[
        "lora-train", "--cpu", "--resume", split_s, "--max-steps-this-run", "2",
        "--trace-peak-mem", "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "split slice 2 failed: {err}");
    assert!(err.contains("preflight: peak-mem trace:"), "missing --trace-peak-mem on resumed slice: {err}");

    // Byte-for-byte identical adapter_model.safetensors & optimizer_state.safetensors!
    assert_eq!(
        std::fs::read(cont_out.join(WEIGHTS_FILE)).unwrap(),
        std::fs::read(split_out.join(WEIGHTS_FILE)).unwrap(),
        "CLI 2x2 split adapter weights differed from 1x4 contiguous"
    );
    assert_eq!(
        std::fs::read(cont_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
        std::fs::read(split_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
        "CLI 2x2 split optimizer_state differed from 1x4 contiguous"
    );

    // 4. Already-completed 4/4 checkpoint refused on --resume
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", split_s, "--data", ds, "--out", split_s, ms,
    ]);
    assert_eq!(code, Some(1));
    assert!(
        err.contains(&format!("--resume: {split_s} already completed 4/4 steps (use --init-adapter {split_s})")),
        "got: {err}"
    );

    // 5. --init-adapter DIR --out DIR (without --save-trainer-state) succeeds and unlinks stale sidecars
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--init-adapter", split_s, "--steps", "1",
        "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "--init-adapter DIR==--out failed: {err}");
    assert!(split_out.join(WEIGHTS_FILE).is_file());
    assert!(split_out.join(CONFIG_FILE).is_file());
    assert!(!split_out.join(OPTIMIZER_STATE_FILE).exists(), "stale optimizer_state.safetensors was not unlinked");
    assert!(!split_out.join(TRAINER_STATE_FILE).exists(), "stale trainer_state.json was not unlinked");
}
