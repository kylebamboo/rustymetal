//! CLI pre-load refusals and end-to-end `lora-train` `--resume`, `--init-adapter`,
//! `--max-steps-this-run`, and `--save-trainer-state` tests (`docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::{MISSING, TmpPath, assert_refused, run, run_code, run_full, write_tiny_model};
use rustymetal::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};

const CF: &str = "(--rank, --alpha, --dora, --dora-skip-normed, --ia3, --feedforward-modules, --rslora, --dropout, --seed, --targets, --experts, --expert-mask, --mlp, --linear-attn, --layers, --train-norms, --train-lm-head, --modules-to-save, --rank-pattern, --alpha-pattern)";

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
        &["--experts", "0"],
        &["--expert-mask", "/nonexistent/mask.json"],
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

    // The resumed slice emits live phase records as well as the legacy peak summary.
    let (ok, _, err) = run_full(&[
        "lora-train", "--cpu", "--resume", split_s, "--max-steps-this-run", "2",
        "--trace-peak-mem", "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "split slice 2 failed: {err}");
    assert!(err.contains("preflight: peak-mem trace:"), "missing --trace-peak-mem on resumed slice: {err}");
    let boundaries: Vec<&str> = err.lines().filter(|line| line.starts_with("lora memory: event=boundary")).collect();
    let phase = |needle: &str| boundaries.iter().position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("missing {needle}: {err}"));
    let first = phase("phase=micro_batch ");
    assert!(boundaries[first].contains("step=2 micro_batch=1/2 token_width=3"), "{err}");
    assert!(boundaries[first].contains("metal_bytes=- "), "CPU trace unexpectedly sampled Metal: {err}");
    assert!(phase("phase=load ") < phase("phase=dataset_encoding "));
    assert!(phase("phase=dataset_encoding ") < phase("phase=model_hash "));
    assert!(phase("phase=model_hash ") < phase("phase=restore_checkpoint "));
    assert!(phase("phase=restore_checkpoint ") < first);
    assert!(first < phase("phase=micro_batch_done "));
    assert!(phase("phase=micro_batch_done ") < phase("phase=optimizer_step "));
    assert!(phase("phase=optimizer_step ") < phase("phase=optimizer_done "));
    assert!(phase("phase=optimizer_done ") < phase("phase=checkpoint_save "));
    assert!(phase("phase=checkpoint_save ") < phase("phase=checkpoint_saved "));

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

#[test]
fn lora_train_trace_reports_setup_failure_before_first_update() {
    let root = TmpPath::dir("lora-train-trace-failure", "root");
    let model_dir = root.join("model");
    write_tiny_model(&model_dir);
    let data = root.join("missing.jsonl");
    let out = root.join("adapter");
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--raw", "--targets", "attn", "--trace-peak-mem",
        "--data", data.to_str().unwrap(), "--out", out.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "expected dataset error: {err}");
    let last = err.lines().rfind(|line| line.starts_with("lora memory:"));
    assert!(last.is_some_and(|line| line.contains("phase=dataset_encoding ")), "{err}");
    assert!(err.contains(data.to_str().unwrap()), "{err}");
    assert!(!err.contains("preflight: peak-mem trace:"), "{err}");
    assert!(!out.exists(), "dataset failure wrote a checkpoint");
}

#[test]
fn lora_train_cli_wsp_patch_resume_parity_refusals_and_init_adapter() {
    use rustymetal::nn::LlamaModel;
    use rustymetal::sha256::format_hex;
    use rustymetal::wsp::ops::{ColumnTarget, EditOp};
    use rustymetal::wsp::WeightEditSession;
    use rustymetal::{Device, json};

    let root = TmpPath::dir("lora-train-cli-wsp-resume", "root");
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

    // Generate patch A (edits.json + reformatted copy at alternate path) and patch B (different scale).
    let make_patch = |scale: f32, out_path: &std::path::Path| -> String {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let mut sess = WeightEditSession::new(&m).unwrap();
        sess.apply(
            &mut m,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1, 2, 3], scale },
        )
        .unwrap();
        std::fs::write(out_path, sess.edits_json()).unwrap();
        format_hex(&m.wsp_patch_digest().unwrap())
    };
    let patch_a = root.join("patch_a.json");
    let patch_b = root.join("patch_b.json");
    let d_a = make_patch(0.5, &patch_a);
    let d_b = make_patch(0.25, &patch_b);
    let patch_a_alt = root.join("alt_patch_a.json");
    let compact_a = json::parse(&std::fs::read_to_string(&patch_a).unwrap()).unwrap().to_json();
    std::fs::write(&patch_a_alt, format!("\n{compact_a}\n")).unwrap();

    let pa = patch_a.to_str().unwrap();
    let pa_alt = patch_a_alt.to_str().unwrap();
    let pb = patch_b.to_str().unwrap();

    // 1. Contiguous 1x4 with --wsp-patch A
    let cont_out = root.join("cont_wsp_4");
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--wsp-patch", pa, "--steps", "4", "--lr", "2e-3",
        "--lr-schedule", "cosine", "--warmup-steps", "1", "--min-lr", "2e-4", "--rank", "2",
        "--alpha", "4", "--dropout", "0.1", "--seed", "42", "--batch", "2", "--accum", "1",
        "--save-trainer-state", "--data", ds, "--out", cont_out.to_str().unwrap(), ms,
    ]);
    assert!(ok, "contiguous --wsp-patch 1x4 failed: {err}");

    // 2. Split 2x2 slice 1 with --wsp-patch A
    let split_out = root.join("split_wsp_2x2");
    let split_s = split_out.to_str().unwrap();
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--wsp-patch", pa, "--steps", "4", "--max-steps-this-run", "2",
        "--lr", "2e-3", "--lr-schedule", "cosine", "--warmup-steps", "1", "--min-lr", "2e-4",
        "--rank", "2", "--alpha", "4", "--dropout", "0.1", "--seed", "42", "--batch", "2",
        "--accum", "1", "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "split --wsp-patch slice 1 failed: {err}");

    let snapshot_dir = |dir: &std::path::Path| -> Vec<(&'static str, Vec<u8>)> {
        [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE]
            .into_iter()
            .map(|f| (f, std::fs::read(dir.join(f)).unwrap()))
            .collect()
    };
    let snap_before = snapshot_dir(&split_out);

    // 3. Refusal: resume patched checkpoint WITHOUT --wsp-patch (--resume == --out stays untouched)
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", split_s, "--max-steps-this-run", "2",
        "--data", ds, "--out", split_s, ms,
    ]);
    assert_eq!(code, Some(1), "expected exit 1 when omitting --wsp-patch: {err}");
    assert!(
        err.contains(&format!(
            "lora resume: wsp_patch_digest mismatch (ckpt {}, cur none); pass the matching --wsp-patch or use --init-adapter",
            &d_a[..16]
        )),
        "unexpected stderr: {err}"
    );
    assert_eq!(snapshot_dir(&split_out), snap_before, "checkpoint dir mutated on missing --wsp-patch refusal");

    // 4. Refusal: resume patched checkpoint WITH wrong --wsp-patch B (--resume == --out stays untouched)
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", split_s, "--wsp-patch", pb, "--max-steps-this-run", "2",
        "--data", ds, "--out", split_s, ms,
    ]);
    assert_eq!(code, Some(1), "expected exit 1 on wrong --wsp-patch: {err}");
    assert!(
        err.contains(&format!(
            "lora resume: wsp_patch_digest mismatch (ckpt {} != cur {}); pass the matching --wsp-patch or use --init-adapter",
            &d_a[..16], &d_b[..16]
        )),
        "unexpected stderr: {err}"
    );
    assert_eq!(snapshot_dir(&split_out), snap_before, "checkpoint dir mutated on wrong --wsp-patch refusal");

    // 5. Split 2x2 slice 2 with matching (reformatted, alternate-path) --wsp-patch A matches 1x4 byte-for-byte
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--resume", split_s, "--wsp-patch", pa_alt,
        "--max-steps-this-run", "2", "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "split --wsp-patch slice 2 failed: {err}");
    for f in [WEIGHTS_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE] {
        assert_eq!(
            std::fs::read(cont_out.join(f)).unwrap(),
            std::fs::read(split_out.join(f)).unwrap(),
            "CLI --wsp-patch 2x2 {f} differed from 1x4 contiguous"
        );
    }

    // 6. Modern unpatched (`null`) refuses `--wsp-patch`, then legacy v1 (missing key) warns on pristine & refuses patched
    let legacy_out = root.join("legacy_unpatched");
    let legacy_s = legacy_out.to_str().unwrap();
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--steps", "4", "--max-steps-this-run", "2",
        "--rank", "2", "--alpha", "4", "--data", ds, "--out", legacy_s, ms,
    ]);
    assert!(ok, "unpatched slice 1 failed: {err}");
    let unpatched_snap = snapshot_dir(&legacy_out);
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", legacy_s, "--wsp-patch", pa,
        "--max-steps-this-run", "2", "--data", ds, "--out", legacy_s, ms,
    ]);
    assert_eq!(code, Some(1), "expected exit 1 on unpatched + --wsp-patch: {err}");
    assert!(
        err.contains(&format!(
            "lora resume: wsp_patch_digest mismatch (ckpt none, cur {}); omit --wsp-patch or use --init-adapter",
            &d_a[..16]
        )),
        "unexpected stderr: {err}"
    );
    assert_eq!(snapshot_dir(&legacy_out), unpatched_snap, "unpatched dir mutated on --wsp-patch refusal");

    let orig_ts = std::fs::read_to_string(legacy_out.join(TRAINER_STATE_FILE)).unwrap();
    let legacy_ts = orig_ts
        .replace("  \"version\": 1,\n  \"wsp_patch_digest\": null\n", "  \"version\": 1\n");
    assert!(!legacy_ts.contains("wsp_patch_digest"));
    std::fs::write(legacy_out.join(TRAINER_STATE_FILE), legacy_ts).unwrap();

    // Legacy + patched model refused
    let (code, _, err) = run_code(&[
        "lora-train", "--cpu", "--resume", legacy_s, "--wsp-patch", pa,
        "--max-steps-this-run", "2", "--data", ds, "--out", legacy_s, ms,
    ]);
    assert_eq!(code, Some(1), "expected exit 1 on legacy + --wsp-patch: {err}");
    assert!(
        err.contains("lora resume: legacy checkpoint has no wsp_patch_digest; use --init-adapter with --wsp-patch"),
        "unexpected stderr: {err}"
    );

    // Legacy + pristine model succeeds and emits one-time stderr warning
    let (ok, _, err) = run_full(&[
        "lora-train", "--cpu", "--resume", legacy_s, "--max-steps-this-run", "2",
        "--data", ds, "--out", legacy_s, ms,
    ]);
    assert!(ok, "legacy pristine resume failed: {err}");
    assert_eq!(
        err.matches("warning: lora resume: legacy checkpoint has no wsp_patch_digest; prior WSP overlay cannot be verified").count(),
        1,
        "expected exactly one legacy warning in stderr: {err}"
    );

    // 7. --init-adapter succeeds across patches (patch A checkpoint -> patch B warm-start) and unlinks stale sidecars
    let (ok, err) = run(&[
        "lora-train", "--cpu", "--raw", "--init-adapter", split_s, "--wsp-patch", pb,
        "--steps", "1", "--data", ds, "--out", split_s, ms,
    ]);
    assert!(ok, "--init-adapter across patches failed: {err}");
    assert!(split_out.join(WEIGHTS_FILE).is_file());
    assert!(split_out.join(CONFIG_FILE).is_file());
    assert!(!split_out.join(OPTIMIZER_STATE_FILE).exists());
    assert!(!split_out.join(TRAINER_STATE_FILE).exists());
}

#[test]
fn cli_matrix_periodic_checkpoint_preload_refusals() {
    let work = TmpPath::dir("cli_periodic_preload", "root");
    let victim = work.join("victim");
    std::fs::create_dir_all(&victim).unwrap();
    let victim_file = victim.join("target.txt");
    std::fs::write(&victim_file, b"keep").unwrap();

    // 1. Flag validation matrix (`exit 2`, zero weights loaded) across space and `=` forms.
    let fresh_out = work.join("nonexistent_out");
    let fresh_s = fresh_out.to_str().unwrap();
    let fresh_eq = format!("--out={fresh_s}");
    for cmd in ["lora-train", "dpo-train"] {
        for (flags, needle) in [
            (vec!["--save-every", "0", "--out", fresh_s], "invalid argument: --save-every must be >= 1"),
            (vec!["--save-every=0", &fresh_eq], "invalid argument: --save-every must be >= 1"),
            (vec!["--keep-last-checkpoints", "0", "--out", fresh_s], "invalid argument: --keep-last-checkpoints must be >= 1"),
            (vec!["--keep-last-checkpoints=0", &fresh_eq], "invalid argument: --keep-last-checkpoints must be >= 1"),
            (vec!["--save-every=2", "--keep-last-checkpoints=0", &fresh_eq], "invalid argument: --keep-last-checkpoints must be >= 1"),
            (vec!["--keep-last-checkpoints", "2", "--out", fresh_s], "invalid argument: --keep-last-checkpoints requires --save-every"),
            (vec!["--keep-last-checkpoints=2", &fresh_eq], "invalid argument: --keep-last-checkpoints requires --save-every"),
        ] {
            let mut args = vec![cmd];
            args.extend(flags);
            args.push(MISSING);
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
            assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
        }
    }

    // 2. Destination safety pre-load refusals (`exit 2` before loading `MISSING`):
    //    symlink/non-dir at `<out>`, symlink/non-dir at `<out>/checkpoints`,
    //    and symlink/dir at `<out>/checkpoints/latest.json`.
    let out_sym = work.join("out_sym");
    std::os::unix::fs::symlink(&victim, &out_sym).unwrap();
    let out_file = work.join("out_file");
    std::fs::write(&out_file, b"not-a-dir").unwrap();

    let ckpt_sym_out = work.join("ckpt_sym_out");
    std::fs::create_dir_all(&ckpt_sym_out).unwrap();
    std::os::unix::fs::symlink(&victim, ckpt_sym_out.join("checkpoints")).unwrap();

    let ckpt_file_out = work.join("ckpt_file_out");
    std::fs::create_dir_all(&ckpt_file_out).unwrap();
    std::fs::write(ckpt_file_out.join("checkpoints"), b"not-a-dir").unwrap();

    let latest_sym_out = work.join("latest_sym_out");
    std::fs::create_dir_all(latest_sym_out.join("checkpoints")).unwrap();
    std::os::unix::fs::symlink(&victim_file, latest_sym_out.join("checkpoints").join("latest.json")).unwrap();

    let latest_dir_out = work.join("latest_dir_out");
    std::fs::create_dir_all(latest_dir_out.join("checkpoints").join("latest.json")).unwrap();

    let out_sym_slash = format!("{}/", out_sym.display());
    let out_sym_dot = format!("{}/.", out_sym.display());
    let out_sym_multi = format!("{}///", out_sym.display());
    let out_sym_dotdot = format!("{}/./.", out_sym.display());

    let dest_cases: &[(&str, &str)] = &[
        (out_sym.to_str().unwrap(), "unsafe directory or symlink"),
        (&out_sym_slash, "unsafe directory or symlink"),
        (&out_sym_dot, "unsafe directory or symlink"),
        (&out_sym_multi, "unsafe directory or symlink"),
        (&out_sym_dotdot, "unsafe directory or symlink"),
        (out_file.to_str().unwrap(), "unsafe directory or symlink"),
        (ckpt_sym_out.to_str().unwrap(), "unsafe directory or symlink"),
        (ckpt_file_out.to_str().unwrap(), "unsafe directory or symlink"),
        (latest_sym_out.to_str().unwrap(), "unsafe file or symlink"),
        (latest_dir_out.to_str().unwrap(), "unsafe file or symlink"),
    ];
    for cmd in ["lora-train", "dpo-train"] {
        for &(bs, needle) in dest_cases {
            let bs_eq = format!("--out={bs}");
            for args in [
                vec![cmd, "--save-every", "2", "--out", bs, MISSING],
                vec![cmd, "--save-every=2", &bs_eq, MISSING],
            ] {
                let (code, _, err) = run_code(&args);
                assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
                assert!(err.contains(needle), "{args:?}: expected {needle:?} in {err:?}");
            }
        }
        // Read-only guarantee: nonexistent `--out` with valid `--save-every` must NOT be created pre-load.
        let untouched = work.join(format!("untouched_{cmd}"));
        let (code, _, _) = run_code(&[cmd, "--save-every=2", "--out", untouched.to_str().unwrap(), MISSING]);
        assert_ne!(code, Some(0));
        assert!(!untouched.exists(), "{cmd} pre-load check must not create nonexistent --out");
    }

    // 3. Save-time symlink refusal on `<symlink>/` and `<symlink>/.` (victim untouched),
    //    AND acceptance of a real directory with trailing `/` and `/.` (pre-load + save-time).
    for sym_spelling in [&out_sym_slash, &out_sym_dot] {
        let err = rustymetal::lora::checkpoint::write_atomic_file_checked(
            std::path::Path::new(sym_spelling),
            "probe.json",
            b"{}\n",
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("unsafe directory or symlink"),
            "save-time write_atomic_file_checked({sym_spelling}): {err}"
        );
        assert!(!victim.join("probe.json").exists(), "save-time check followed symlink {sym_spelling}");
    }

    let real_dir = work.join("real_out_dir");
    std::fs::create_dir_all(&real_dir).unwrap();
    for suffix in ["/", "/."] {
        let real_str = format!("{}{suffix}", real_dir.display());
        let real_eq = format!("--out={real_str}");
        for cmd in ["lora-train", "dpo-train"] {
            for args in [
                vec![cmd, "--save-every", "2", "--out", &real_str, MISSING],
                vec![cmd, "--save-every=2", &real_eq, MISSING],
            ] {
                let (code, _, err) = run_code(&args);
                assert_ne!(code, Some(2), "{args:?}: real dir should pass preload check, got exit 2: {err}");
                assert!(
                    !err.contains("unsafe directory or symlink"),
                    "{args:?}: real dir triggered unsafe-dir refusal: {err}"
                );
            }
        }
        rustymetal::lora::checkpoint::write_atomic_file_checked(
            std::path::Path::new(&real_str),
            "real_ok.json",
            b"{}\n",
        )
        .unwrap();
        assert!(real_dir.join("real_ok.json").is_file());
    }
}
