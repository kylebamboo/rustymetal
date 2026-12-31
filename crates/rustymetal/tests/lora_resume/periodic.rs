//! T8: In-process periodic checkpointing (`--save-every N`, `--keep-last-checkpoints K`) tests:
//! - 0-ULP (`to_bits()`) fork-equivalence (`0 -> 6`, `--save-every 2`: `step-000002`, `step-000004`,
//!   final `<out>`) for both `lora-train` and `dpo-train` (including 5-file `dpo_ref_meta.json`).
//! - Crash-safety: pre-existing `step-000002` stays intact when sibling `.tmp-*` fails or swaps,
//!   and same-step re-runs atomically replace via `.old-step-*` without leaving residue.
//! - `--keep-last-checkpoints` retention pruning + symlink refusal + no-double-save with
//!   `yield_ctl` and `LoopDepthGuard`.
//! - `trainer_state.json` `optimizer_kind` / `save_reason` backwards-compat + fail-closed schema
//!   validation + CLI `exit 2` validation matrix.

use crate::inkling2_and_quant::write_synth_inkling2_loop_gguf;
use crate::{
    ModelKind, TmpPath, alloc_guard, base_lora_cfg, build_model, capture_result, make_examples,
    run_steps, write_disk_model,
};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, LatestCheckpoint, OPTIMIZER_KIND_ADAMW,
    PeriodicCheckpointConfig, ResumeExpectations, SaveReason, TrainerCheckpointMeta,
    dataset_sha256, in_memory_model_sha256, parse_canonical_step_dir, peek_trainer_state,
    prune_old_checkpoints, read_latest_checkpoint, save_periodic_checkpoint,
    save_periodic_checkpoint_with_hook, step_dir_name, write_latest_checkpoint,
};
use rustymetal::lora::{
    CONFIG_FILE, LoraAdapter, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Device, Error, json};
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

fn make_meta(
    shas: (&str, &str, &str),
    next: usize,
    dataset_len: usize,
    batch: usize,
    accum: usize,
    schedule: LrSchedule,
) -> TrainerCheckpointMeta {
    let (bm_sha, tok_sha, ds_sha) = shas;
    TrainerCheckpointMeta {
        base_model_sha256: bm_sha.to_string(),
        tokenizer_sha256: tok_sha.to_string(),
        dataset_sha256: ds_sha.to_string(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch,
        accum,
        next_example_idx: next,
        dataset_len,
        schedule,
        train_plan: None,
    }
}

#[test]
fn t8_periodic_fork_equivalence_zero_ulp_lora_and_dpo() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-periodic", "fork-eq");

    // 1. In-process 0-ULP (`to_bits()`) fork-equivalence: 0 -> 6 with periodic saves at steps 2 & 4,
    //    then resume independently from step-000002 -> 6 and step-000004 -> 6.
    let dev = Device::Cpu;
    let examples = make_examples(5);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 6).unwrap();
    let (batch, accum, pad) = (2usize, 2usize, 0u32);
    let out_dir = tmp.join("inproc_out");

    let mut m_full = build_model(ModelKind::DenseBf16, dev, 101);
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m_full).unwrap();
    LoraAdapter::new(&m_full, base_lora_cfg(42, 0.15)).unwrap().install_into(&mut m_full).unwrap();
    let mut tr_full = LoraTrainer::new(&m_full, sched.max_lr, 0.02)
        .unwrap()
        .with_loraplus(&m_full, 8.0)
        .unwrap();
    let mut next_full = 0usize;
    let mut full_stats = Vec::new();
    let pcfg = PeriodicCheckpointConfig { save_every: Some(2), keep_last_checkpoints: None };
    for s in 0..6 {
        let st = run_steps(&mut m_full, &mut tr_full, sched, &examples, batch, accum, pad, s, s + 1, &mut next_full);
        full_stats.extend(st);
        let done = s + 1;
        if pcfg.should_save(done, 6) {
            let meta = make_meta((&bm_sha, &tok_sha, &ds_sha), next_full, examples.len(), batch, accum, sched);
            let res = save_periodic_checkpoint(&out_dir, done as u64, 6, None, &[], |staged| {
                tr_full.save_checkpoint_with_reason(staged, &m_full, &meta, Some(SaveReason::PeriodicStep))
            })
            .unwrap();
            assert_eq!(res.step_dir, out_dir.join(CHECKPOINTS_DIR).join(step_dir_name(done as u64)));
        }
    }
    let meta_final = make_meta((&bm_sha, &tok_sha, &ds_sha), next_full, examples.len(), batch, accum, sched);
    tr_full
        .save_checkpoint_with_reason(&out_dir, &m_full, &meta_final, Some(SaveReason::Completed))
        .unwrap();
    write_latest_checkpoint(
        &out_dir,
        &LatestCheckpoint {
            completed_steps: 6,
            total_steps: 6,
            path: ".".into(),
            save_reason: SaveReason::Completed,
        },
    )
    .unwrap();
    let full_res = capture_result(&m_full, &tr_full, full_stats.clone());
    let full_final_lr = tr_full.adamw().unwrap().lr.to_bits();
    let full_weights_bytes = std::fs::read(out_dir.join(WEIGHTS_FILE)).unwrap();
    let full_optim_bytes = std::fs::read(out_dir.join(OPTIMIZER_STATE_FILE)).unwrap();

    // Verify directory layout: step-000002, step-000004, no step-000006, latest.json points to ".".
    let step2_dir = out_dir.join(CHECKPOINTS_DIR).join("step-000002");
    let step4_dir = out_dir.join(CHECKPOINTS_DIR).join("step-000004");
    assert!(step2_dir.is_dir());
    assert!(step4_dir.is_dir());
    assert!(!out_dir.join(CHECKPOINTS_DIR).join("step-000006").exists());
    let st2 = peek_trainer_state(&step2_dir, false).unwrap();
    assert_eq!(st2.optimizer_kind, OPTIMIZER_KIND_ADAMW);
    assert_eq!(st2.save_reason, Some(SaveReason::PeriodicStep));
    assert_eq!(st2.completed_steps, 2);
    let st_final = peek_trainer_state(&out_dir, true).unwrap();
    assert_eq!(st_final.save_reason, Some(SaveReason::Completed));
    let latest = read_latest_checkpoint(&out_dir).unwrap();
    assert_eq!(
        latest,
        LatestCheckpoint {
            completed_steps: 6,
            total_steps: 6,
            path: ".".into(),
            save_reason: SaveReason::Completed,
        }
    );

    // Fork-resume independently from step-000002 -> 6 and step-000004 -> 6 and assert 0-ULP!
    for (fork_step, fork_dir) in [(2usize, &step2_dir), (4usize, &step4_dir)] {
        let mut m = build_model(ModelKind::DenseBf16, dev, 101);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let mut loaded = LoraTrainer::from_checkpoint(fork_dir, &mut m, &expect).unwrap();
        assert_eq!(loaded.completed_steps, fork_step);
        let mut next = loaded.next_example_idx;
        let tail_stats =
            run_steps(&mut m, &mut loaded.trainer, loaded.schedule, &examples, batch, accum, pad, fork_step, 6, &mut next);
        assert_eq!(next, next_full, "fork {fork_step}: next_example_idx mismatch");
        assert_eq!(loaded.trainer.adamw().unwrap().lr.to_bits(), full_final_lr, "fork {fork_step}: final lr mismatch");
        assert_eq!(
            tail_stats.last().unwrap().loss.to_bits(),
            full_stats.last().unwrap().loss.to_bits(),
            "fork {fork_step}: final loss not 0-ULP"
        );
        let fork_res = capture_result(&m, &loaded.trainer, tail_stats);
        assert_eq!(fork_res.t, full_res.t);
        assert_eq!(fork_res.param_bits, full_res.param_bits, "fork {fork_step}: adapter params not 0-ULP");
        assert_eq!(fork_res.m_bits, full_res.m_bits, "fork {fork_step}: AdamW m not 0-ULP");
        assert_eq!(fork_res.v_bits, full_res.v_bits, "fork {fork_step}: AdamW v not 0-ULP");

        let fork_out = tmp.join(format!("fork_out_{fork_step}"));
        let meta = make_meta((&bm_sha, &tok_sha, &ds_sha), next, examples.len(), batch, accum, loaded.schedule);
        loaded
            .trainer
            .save_checkpoint_with_reason(&fork_out, &m, &meta, Some(SaveReason::Completed))
            .unwrap();
        assert_eq!(
            std::fs::read(fork_out.join(WEIGHTS_FILE)).unwrap(),
            full_weights_bytes,
            "fork {fork_step}: adapter_model.safetensors bytes differ"
        );
        assert_eq!(
            std::fs::read(fork_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
            full_optim_bytes,
            "fork {fork_step}: optimizer_state.safetensors bytes differ"
        );
    }

    // 2. End-to-end CLI `lora-train` and `dpo-train` (`--save-every 2`, auto-implies `--save-trainer-state`,
    //    DPO 5-file `dpo_ref_meta.json` periodic snapshots + fork-resume 0-ULP parity).
    let model_dir = tmp.join("dense_model");
    write_disk_model(&model_dir, 42);
    let data_sft = tmp.join("sft.jsonl");
    std::fs::write(
        &data_sft,
        "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n{\"prompt\":\"de\",\"response\":\"ac\"}\n",
    )
    .unwrap();
    let data_dpo = tmp.join("dpo.jsonl");
    std::fs::write(
        &data_dpo,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"ef\"}\n{\"prompt\":\"de\",\"chosen\":\"ac\",\"rejected\":\"bf\"}\n",
    )
    .unwrap();

    // CLI lora-train 0 -> 6 with --save-every 2 (without --save-trainer-state -> auto-implied!)
    let lora_out = tmp.join("cli_lora_out");
    let (code, _, log) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "6", "--save-every", "2",
        "--rank", "2", "--alpha", "4", "--lr", "2e-3", "--lr-schedule", "cosine", "--warmup-steps", "2",
        "--min-lr", "2e-4", "--dropout", "0.1", "--seed", "17", "--batch", "1", "--accum", "2",
        "--data", data_sft.to_str().unwrap(), "--out", lora_out.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(0), "CLI lora-train --save-every 2 failed: {log}");
    assert!(lora_out.join(OPTIMIZER_STATE_FILE).is_file(), "--save-every must auto-imply --save-trainer-state");
    assert!(lora_out.join(CHECKPOINTS_DIR).join("step-000002").join(TRAINER_STATE_FILE).is_file());
    assert!(lora_out.join(CHECKPOINTS_DIR).join("step-000004").join(TRAINER_STATE_FILE).is_file());
    assert!(!lora_out.join(CHECKPOINTS_DIR).join("step-000006").exists());

    let lora_full_state = peek_trainer_state(&lora_out, true).unwrap();
    for step in ["step-000002", "step-000004"] {
        let fork_out = tmp.join(format!("cli_lora_fork_{step}"));
        let (fc, _, flog) = run_cmd(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight",
            "--resume", lora_out.join(CHECKPOINTS_DIR).join(step).to_str().unwrap(),
            "--data", data_sft.to_str().unwrap(), "--out", fork_out.to_str().unwrap(), model_dir.to_str().unwrap(),
        ]);
        assert_eq!(fc, Some(0), "CLI lora-train fork {step} failed: {flog}");
        let fork_state = peek_trainer_state(&fork_out, true).unwrap();
        assert_eq!(
            fork_state.next_example_idx, lora_full_state.next_example_idx,
            "CLI lora-train fork {step}: next_example_idx mismatch"
        );
        assert_eq!(
            std::fs::read(lora_out.join(WEIGHTS_FILE)).unwrap(),
            std::fs::read(fork_out.join(WEIGHTS_FILE)).unwrap(),
            "CLI lora-train fork {step}: adapter_model.safetensors mismatch"
        );
        assert_eq!(
            std::fs::read(lora_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
            std::fs::read(fork_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
            "CLI lora-train fork {step}: optimizer_state.safetensors mismatch"
        );
    }

    // CLI dpo-train with --init-adapter + --ref-from-init-adapter + --save-every 2 (5 files incl. dpo_ref_meta.json!)
    let sft_init = tmp.join("sft_init");
    let (sc, _, slog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=2", "--rank=2", "--alpha=4",
        "--lr=5e-3", "--seed=11", "--data", data_sft.to_str().unwrap(),
        "--out", sft_init.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(sc, Some(0), "SFT init adapter failed: {slog}");

    let dpo_out = tmp.join("cli_dpo_out");
    let (dc, _, dlog) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--loss=dpo", "--steps=6", "--save-every=2",
        "--lr=1e-3", "--lr-schedule=cosine", "--warmup-steps=2", "--min-lr=1e-4",
        "--init-adapter", sft_init.to_str().unwrap(), "--ref-from-init-adapter",
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_out.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(dc, Some(0), "CLI dpo-train --save-every 2 failed: {dlog}");
    let dpo_full_state = peek_trainer_state(&dpo_out, true).unwrap();
    for step in ["step-000002", "step-000004"] {
        let sdir = dpo_out.join(CHECKPOINTS_DIR).join(step);
        for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, "dpo_ref_meta.json"] {
            assert!(sdir.join(f).is_file(), "DPO periodic {step} missing {f}");
        }
        let dpo_fork = tmp.join(format!("cli_dpo_fork_{step}"));
        let mut fork_args = vec![
            "dpo-train", "--cpu", "--raw", "--skip-preflight",
            "--resume", sdir.to_str().unwrap(),
            "--data", data_dpo.to_str().unwrap(), "--out", dpo_fork.to_str().unwrap(), model_dir.to_str().unwrap(),
        ];
        if step == "step-000002" {
            fork_args.extend(["--save-every", "2"]);
        }
        let (fc, _, flog) = run_cmd(&fork_args);
        assert_eq!(fc, Some(0), "CLI dpo-train fork {step} failed: {flog}");
        assert!(
            flog.contains("ref logprobs: cache hit") && !flog.contains("ref logprobs: computed"),
            "CLI dpo-train fork {step} must hit parent auto ref cache: {flog}"
        );
        let fork_state = peek_trainer_state(&dpo_fork, true).unwrap();
        assert_eq!(
            fork_state.next_example_idx, dpo_full_state.next_example_idx,
            "CLI dpo-train fork {step}: next_example_idx mismatch"
        );
        assert_eq!(
            std::fs::read(dpo_out.join(WEIGHTS_FILE)).unwrap(),
            std::fs::read(dpo_fork.join(WEIGHTS_FILE)).unwrap(),
            "CLI dpo-train fork {step}: adapter_model.safetensors mismatch"
        );
        assert_eq!(
            std::fs::read(dpo_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
            std::fs::read(dpo_fork.join(OPTIMIZER_STATE_FILE)).unwrap(),
            "CLI dpo-train fork {step}: optimizer_state.safetensors mismatch"
        );
    }

    // 2nd-hop anchored DPO periodic fork (`A -> B (step-000002..6, --save-every 2) -> C (B/checkpoints/step-000004..6)`):
    // B persisted the validated auto ref cache into B/ before publishing snapshots, so C hits B's cache with 0 recompute!
    let dpo_hop_b = tmp.join("cli_dpo_fork_step-000002");
    let dpo_hop_c = tmp.join("cli_dpo_fork_hop2_c");
    let b_step4 = dpo_hop_b.join(CHECKPOINTS_DIR).join("step-000004");
    assert!(b_step4.join("dpo_ref_meta.json").is_file(), "hop B missing step-000004 dpo_ref_meta.json");
    let (hc, _, hlog) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight",
        "--resume", b_step4.to_str().unwrap(),
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_hop_c.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(hc, Some(0), "CLI dpo-train 2nd-hop fork C failed: {hlog}");
    assert!(
        hlog.contains("ref logprobs: cache hit") && !hlog.contains("ref logprobs: computed"),
        "CLI dpo-train 2nd-hop fork C must hit B's persisted auto ref cache with zero recompute: {hlog}"
    );
    assert_eq!(
        peek_trainer_state(&dpo_hop_c, true).unwrap().next_example_idx,
        dpo_full_state.next_example_idx,
        "CLI dpo-train 2nd-hop fork C: next_example_idx mismatch"
    );
    assert_eq!(
        std::fs::read(dpo_out.join(WEIGHTS_FILE)).unwrap(),
        std::fs::read(dpo_hop_c.join(WEIGHTS_FILE)).unwrap(),
        "CLI dpo-train 2nd-hop fork C: adapter_model.safetensors mismatch"
    );
    assert_eq!(
        std::fs::read(dpo_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
        std::fs::read(dpo_hop_c.join(OPTIMIZER_STATE_FILE)).unwrap(),
        "CLI dpo-train 2nd-hop fork C: optimizer_state.safetensors mismatch"
    );
}

#[test]
fn t8_periodic_crash_safety_preserves_existing_snapshot_and_cleans_tmp() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-periodic", "crash-safety");
    let out_dir = tmp.join("out");
    let examples = make_examples(3);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 6).unwrap();

    let mut m = build_model(ModelKind::DenseBf16, Device::Cpu, 101);
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
    LoraAdapter::new(&m, base_lora_cfg(7, 0.0)).unwrap().install_into(&mut m).unwrap();
    let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.0).unwrap();
    let mut next = 0usize;
    run_steps(&mut m, &mut tr, sched, &examples, 1, 1, 0, 0, 2, &mut next);
    let meta2 = make_meta((&bm_sha, &tok_sha, &ds_sha), next, examples.len(), 1, 1, sched);
    save_periodic_checkpoint(&out_dir, 2, 6, None, &[], |staged| {
        tr.save_checkpoint_with_reason(staged, &m, &meta2, Some(SaveReason::PeriodicStep))
    })
    .unwrap();

    let step2_dir = out_dir.join(CHECKPOINTS_DIR).join("step-000002");
    let orig_weights = std::fs::read(step2_dir.join(WEIGHTS_FILE)).unwrap();
    let orig_optim = std::fs::read(step2_dir.join(OPTIMIZER_STATE_FILE)).unwrap();
    let orig_state = std::fs::read(step2_dir.join(TRAINER_STATE_FILE)).unwrap();
    let orig_latest = std::fs::read(out_dir.join(CHECKPOINTS_DIR).join(LATEST_CHECKPOINT_FILE)).unwrap();

    // 1. Sibling `.tmp-step-000004-*` fails mid-write -> step-000002 & latest.json intact, zero .tmp-* left!
    let err = save_periodic_checkpoint(&out_dir, 4, 6, Some(1), &[], |staged| {
        std::fs::write(staged.join(WEIGHTS_FILE), b"partial-corrupt").unwrap();
        Err(Error::Io("simulated disk full during periodic write".into()))
    })
    .unwrap_err();
    assert!(err.to_string().contains("simulated disk full"), "{err}");
    assert_eq!(std::fs::read(step2_dir.join(WEIGHTS_FILE)).unwrap(), orig_weights);
    assert_eq!(std::fs::read(step2_dir.join(OPTIMIZER_STATE_FILE)).unwrap(), orig_optim);
    assert_eq!(std::fs::read(step2_dir.join(TRAINER_STATE_FILE)).unwrap(), orig_state);
    assert_eq!(std::fs::read(out_dir.join(CHECKPOINTS_DIR).join(LATEST_CHECKPOINT_FILE)).unwrap(), orig_latest);
    assert!(!out_dir.join(CHECKPOINTS_DIR).join("step-000004").exists());
    for entry in std::fs::read_dir(out_dir.join(CHECKPOINTS_DIR)).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".tmp-") && !name.starts_with(".old-"), "leaked staging entry: {name}");
    }

    // 2. Re-run targeting existing step-000002 fails in precommit hook (staged swap) -> step-000002 intact!
    let swapped = tmp.join("attacker_dir");
    let err = save_periodic_checkpoint_with_hook(
        &out_dir,
        2,
        6,
        None,
        &[],
        |staged| tr.save_checkpoint_with_reason(staged, &m, &meta2, Some(SaveReason::PeriodicStep)),
        |staged| {
            std::fs::rename(staged, &swapped).unwrap();
            std::fs::create_dir(staged).unwrap();
            Ok(())
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("replaced pre-commit"), "{err}");
    assert_eq!(std::fs::read(step2_dir.join(WEIGHTS_FILE)).unwrap(), orig_weights);
    assert_eq!(std::fs::read(step2_dir.join(TRAINER_STATE_FILE)).unwrap(), orig_state);
    // Clean up attacker replacement left intentionally untouched by guard.
    for entry in std::fs::read_dir(out_dir.join(CHECKPOINTS_DIR)).unwrap() {
        let p = entry.unwrap().path();
        if p.file_name().unwrap().to_string_lossy().starts_with(".tmp-") {
            std::fs::remove_dir_all(&p).unwrap();
        }
    }

    // 3. Successful re-run overwrite of existing step-000002 replaces cleanly via .old-step-* with zero residue.
    save_periodic_checkpoint(&out_dir, 2, 6, None, &[], |staged| {
        tr.save_checkpoint_with_reason(staged, &m, &meta2, Some(SaveReason::PeriodicStep))
    })
    .unwrap();
    assert!(step2_dir.join(TRAINER_STATE_FILE).is_file());
    for entry in std::fs::read_dir(out_dir.join(CHECKPOINTS_DIR)).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".tmp-") && !name.starts_with(".old-"), "leaked backup/tmp entry: {name}");
    }
}

#[test]
fn t8_keep_last_pruning_symlink_refusal_no_double_save_schema_and_cli_matrix() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-periodic", "prune-cli-schema");
    let model_dir = tmp.join("dense_model");
    write_disk_model(&model_dir, 42);
    let data_sft = tmp.join("sft.jsonl");
    std::fs::write(&data_sft, "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n").unwrap();

    // 1. CLI fail-closed `exit 2` validation matrix for both `lora-train` and `dpo-train`.
    let dummy_out = tmp.join("unused_out");
    for cmd in ["lora-train", "dpo-train"] {
        for (flags, want) in [
            (vec!["--save-every", "0"], "invalid argument: --save-every must be >= 1"),
            (vec!["--save-every=0"], "invalid argument: --save-every must be >= 1"),
            (vec!["--keep-last-checkpoints", "0"], "invalid argument: --keep-last-checkpoints must be >= 1"),
            (vec!["--save-every", "2", "--keep-last-checkpoints", "0"], "invalid argument: --keep-last-checkpoints must be >= 1"),
            (vec!["--keep-last-checkpoints", "2"], "invalid argument: --keep-last-checkpoints requires --save-every"),
            (vec!["--keep-last-checkpoints=2"], "invalid argument: --keep-last-checkpoints requires --save-every"),
        ] {
            let mut full = vec![cmd];
            full.extend(flags);
            full.extend(["--out", dummy_out.to_str().unwrap(), model_dir.to_str().unwrap()]);
            let (code, _, err) = run_cmd(&full);
            assert_eq!(code, Some(2), "{cmd} expected exit 2 for {full:?}: {err}");
            assert!(err.contains(want), "{cmd}: expected {want:?}, got {err:?}");
        }
    }

    // 2. `--keep-last-checkpoints 2` pruning over steps 0 -> 8 (`--save-every 2`):
    //    periodic saves at 2, 4, 6 -> step-000002 pruned; step-000004 & step-000006 retained;
    //    non-canonical sibling names untouched; latest.json points to "." at step 8.
    let prune_out = tmp.join("prune_out");
    let ckpts_dir = prune_out.join(CHECKPOINTS_DIR);
    std::fs::create_dir_all(&ckpts_dir).unwrap();
    std::fs::create_dir_all(ckpts_dir.join("step-2")).unwrap();
    std::fs::write(ckpts_dir.join("notes.txt"), b"keep-me").unwrap();
    let (code, _, log) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "8",
        "--save-every", "2", "--keep-last-checkpoints", "2",
        "--rank", "2", "--alpha", "4", "--lr", "1e-3",
        "--data", data_sft.to_str().unwrap(), "--out", prune_out.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(0), "prune lora-train failed: {log}");
    assert!(!ckpts_dir.join("step-000002").exists(), "step-000002 should be pruned");
    assert!(ckpts_dir.join("step-000004").is_dir(), "step-000004 should remain");
    assert!(ckpts_dir.join("step-000006").is_dir(), "step-000006 should remain");
    assert!(!ckpts_dir.join("step-000008").exists(), "final step 8 must not duplicate under checkpoints/");
    assert!(ckpts_dir.join("step-2").is_dir(), "non-canonical dir must not be pruned");
    assert!(ckpts_dir.join("notes.txt").is_file(), "unrelated file must not be pruned");
    let latest = read_latest_checkpoint(&prune_out).unwrap();
    assert_eq!(latest.completed_steps, 8);
    assert_eq!(latest.path, ".");
    assert_eq!(latest.save_reason, SaveReason::Completed);

    // 3. Symlink refusal (checkpoints/, step-DDDDDD, latest.json) and canonical step parser checks.
    assert_eq!(parse_canonical_step_dir("step-000002"), Some(2));
    assert_eq!(parse_canonical_step_dir("step-1000000"), Some(1_000_000));
    assert_eq!(parse_canonical_step_dir("step-2"), None);
    assert_eq!(parse_canonical_step_dir("step-0000002"), None);
    assert_eq!(parse_canonical_step_dir(".tmp-step-000002-1-0"), None);
    let victim = tmp.join("victim_dir");
    std::fs::create_dir_all(&victim).unwrap();
    std::fs::write(victim.join("keep"), b"safe").unwrap();
    std::os::unix::fs::symlink(&victim, ckpts_dir.join("step-000001")).unwrap();
    let perr = prune_old_checkpoints(&ckpts_dir, 1, 6).unwrap_err();
    assert!(perr.to_string().contains("unsafe directory or symlink"), "{perr}");
    assert!(victim.join("keep").is_file(), "symlink target must never be deleted");

    let sym_out = tmp.join("sym_ckpts_out");
    std::fs::create_dir_all(&sym_out).unwrap();
    std::os::unix::fs::symlink(&victim, sym_out.join(CHECKPOINTS_DIR)).unwrap();
    let serr = save_periodic_checkpoint(&sym_out, 2, 6, None, &[], |_| Ok(())).unwrap_err();
    assert!(serr.to_string().contains("unsafe directory or symlink"), "{serr}");

    let sym_latest_out = tmp.join("sym_latest_out");
    std::fs::create_dir_all(sym_latest_out.join(CHECKPOINTS_DIR)).unwrap();
    std::os::unix::fs::symlink(victim.join("keep"), sym_latest_out.join(CHECKPOINTS_DIR).join(LATEST_CHECKPOINT_FILE))
        .unwrap();
    let lerr = write_latest_checkpoint(
        &sym_latest_out,
        &LatestCheckpoint {
            completed_steps: 2,
            total_steps: 6,
            path: ".".into(),
            save_reason: SaveReason::Completed,
        },
    )
    .unwrap_err();
    assert!(lerr.to_string().contains("unsafe file or symlink"), "{lerr}");

    // 3b. Non-monotonic rerun retention (`{4, 6}` + commit `2` with `K=2`): protects `2` so `latest.json`
    //     remains valid, prunes lowest unprotected step (`4`), and retains `{2, 6}`.
    let nm_out = tmp.join("non_monotonic_out");
    let nm_ckpts = nm_out.join(CHECKPOINTS_DIR);
    for existing in [4u64, 6u64] {
        std::fs::create_dir_all(nm_ckpts.join(step_dir_name(existing))).unwrap();
    }
    let nm_res = save_periodic_checkpoint(&nm_out, 2, 8, Some(2), &[], |staged| {
        for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE] {
            std::fs::copy(prune_out.join(f), staged.join(f)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(nm_res.pruned_steps, vec![4], "expected step 4 pruned on non-monotonic commit");
    assert!(nm_ckpts.join("step-000002").is_dir(), "protected step 2 must remain");
    assert!(!nm_ckpts.join("step-000004").exists(), "step 4 must be pruned");
    assert!(nm_ckpts.join("step-000006").is_dir(), "step 6 must remain");
    let nm_latest = read_latest_checkpoint(&nm_out).unwrap();
    assert_eq!(nm_latest.completed_steps, 2);
    assert_eq!(nm_latest.path, "checkpoints/step-000002");
    assert!(nm_out.join(&nm_latest.path).is_dir(), "latest.json target must exist");

    // 3c. Hardening checks: staging-specific missing-file error, single-component filename checks,
    //     and strict `LatestCheckpoint::from_json` validation.
    let miss_err = save_periodic_checkpoint(&tmp.join("miss_staged"), 2, 6, None, &[], |_| Ok(())).unwrap_err();
    assert!(
        miss_err.to_string().contains("staged periodic dir") && !miss_err.to_string().contains("--resume: missing"),
        "expected staging-specific missing-file error, got: {miss_err}"
    );
    let bad_extra = save_periodic_checkpoint(&tmp.join("bad_extra"), 2, 6, None, &["../escape"], |_| Ok(())).unwrap_err();
    assert!(bad_extra.to_string().contains("single path component"), "{bad_extra}");
    let bad_atomic = rustymetal::lora::checkpoint::write_atomic_file_checked(
        &tmp.join("bad_atomic"),
        "sub/file.json",
        b"{}",
    )
    .unwrap_err();
    assert!(bad_atomic.to_string().contains("single path component"), "{bad_atomic}");
    let latest_json = LatestCheckpoint {
        completed_steps: 2,
        total_steps: 6,
        path: "checkpoints/step-000002".into(),
        save_reason: SaveReason::PeriodicStep,
    }
    .to_json();
    let bad_steps = latest_json.replace("\"completed_steps\": 2", "\"completed_steps\": 9");
    assert!(LatestCheckpoint::from_json(&json::parse(&bad_steps).unwrap()).unwrap_err().to_string().contains("exceeds total_steps"));
    let bad_path = latest_json.replace("\"checkpoints/step-000002\"", "\"\"");
    assert!(LatestCheckpoint::from_json(&json::parse(&bad_path).unwrap()).unwrap_err().to_string().contains("must not be empty"));
    let bad_latest_reason = latest_json.replace("\"periodic_step\"", "\"bogus\"");
    let blr_err = LatestCheckpoint::from_json(&json::parse(&bad_latest_reason).unwrap()).unwrap_err().to_string();
    assert!(blr_err.contains("latest.json: invalid save_reason"), "{blr_err}");

    // 4. Deterministic no-double-save with `yield_ctl`: pre-created yield file + `--save-every 1`
    //    guarantees step 1 is BOTH a periodic boundary AND yield boundary -> yield wins, zero
    //    `step-000001` created, `<out>/` + `latest.json` record step 1 (`cooperative_yield`).
    let yield_out = tmp.join("yield_no_double");
    let want = tmp.join("yield_step1.want");
    std::fs::write(&want, b"yield").unwrap();
    let (yc, _, ylog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "6", "--save-every", "1",
        "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
        "--rank", "2", "--alpha", "4", "--lr", "1e-3",
        "--data", data_sft.to_str().unwrap(), "--out", yield_out.to_str().unwrap(), model_dir.to_str().unwrap(),
    ]);
    assert_eq!(yc, Some(75), "expected exit 75 on yield+save-every: {ylog}");
    let ystate = peek_trainer_state(&yield_out, false).unwrap();
    assert_eq!(ystate.completed_steps, 1);
    assert_eq!(ystate.save_reason, Some(SaveReason::CooperativeYield));
    assert!(
        !yield_out.join(CHECKPOINTS_DIR).join("step-000001").exists(),
        "yielded step 1 must not be double-saved under checkpoints/"
    );
    let ylatest = read_latest_checkpoint(&yield_out).unwrap();
    assert_eq!(ylatest.completed_steps, 1);
    assert_eq!(ylatest.path, ".");
    assert_eq!(ylatest.save_reason, SaveReason::CooperativeYield);

    // 5. No-double-save with `LoopDepthGuard`: `--loop-depth-eval-every 2 --save-every 2` on Inkling-2.
    let loop_gguf = tmp.join("ink_nodouble.gguf");
    write_synth_inkling2_loop_gguf(&loop_gguf);
    let data_ink = tmp.join("ink_sft.jsonl");
    std::fs::write(
        &data_ink,
        "{\"prompt\":\"<|message_user|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n",
    )
    .unwrap();
    let dg_out = tmp.join("depth_guard_nodouble");
    let (dc, _, dlog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "4",
        "--save-every", "2", "--rank", "2", "--alpha", "4", "--lr", "1e-5",
        "--loop-depth-eval-jsonl", data_ink.to_str().unwrap(),
        "--loop-depth-eval-every", "2",
        "--loop-depth-max-drift", "10.0",
        "--loop-depth-min-final-gain", "-100.0",
        "--data", data_ink.to_str().unwrap(), "--out", dg_out.to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(dc, Some(0), "depth_guard + save_every failed: {dlog}");
    assert!(
        !dg_out.join(CHECKPOINTS_DIR).join("step-000002").exists(),
        "step 2 saved by LoopDepthGuard must not be double-saved under checkpoints/"
    );
    assert_eq!(read_latest_checkpoint(&dg_out).unwrap().completed_steps, 4);

    // 6. `trainer_state.json` schema compatibility (`optimizer_kind`, `save_reason`, checkpoint_id invariance).
    let state_text = std::fs::read_to_string(prune_out.join(TRAINER_STATE_FILE)).unwrap();
    let parsed_orig = rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&state_text).unwrap()).unwrap();
    assert_eq!(parsed_orig.optimizer_kind, OPTIMIZER_KIND_ADAMW);
    assert_eq!(parsed_orig.save_reason, Some(SaveReason::Completed));

    // Legacy checkpoint missing `optimizer_kind` and `save_reason` defaults to `"adamw"` / `None`.
    let legacy_text: String = state_text
        .lines()
        .filter(|l| !l.contains("\"optimizer_kind\":") && !l.contains("\"save_reason\":"))
        .collect::<Vec<_>>()
        .join("\n");
    let parsed_legacy = rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&legacy_text).unwrap()).unwrap();
    assert_eq!(parsed_legacy.optimizer_kind, OPTIMIZER_KIND_ADAMW);
    assert_eq!(parsed_legacy.save_reason, None);
    assert_eq!(parsed_legacy.checkpoint_id, parsed_orig.checkpoint_id);

    // All 4 valid `save_reason` values parse cleanly and keep identical `checkpoint_id`.
    for (label, expected) in [
        ("periodic_step", SaveReason::PeriodicStep),
        ("cooperative_yield", SaveReason::CooperativeYield),
        ("completed", SaveReason::Completed),
        ("signal_exit", SaveReason::SignalExit),
    ] {
        let swapped = state_text.replace("\"completed\"", &format!("\"{label}\""));
        let st = rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&swapped).unwrap()).unwrap();
        assert_eq!(st.save_reason, Some(expected));
        assert_eq!(st.checkpoint_id, parsed_orig.checkpoint_id);
    }

    // Live `checkpoint_id` recomputation across two `SaveReason`s + full resume-validator load
    // (`LoraTrainer::from_checkpoint`) of a legacy snapshot missing `optimizer_kind` & `save_reason`.
    let examples = make_examples(3);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 6).unwrap();
    let mut m_live = build_model(ModelKind::DenseBf16, Device::Cpu, 101);
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m_live).unwrap();
    LoraAdapter::new(&m_live, base_lora_cfg(19, 0.0)).unwrap().install_into(&mut m_live).unwrap();
    let mut tr_live = LoraTrainer::new(&m_live, sched.max_lr, 0.0).unwrap();
    let mut next_live = 0usize;
    run_steps(&mut m_live, &mut tr_live, sched, &examples, 1, 1, 0, 0, 2, &mut next_live);
    let meta_live = make_meta((&bm_sha, &tok_sha, &ds_sha), next_live, examples.len(), 1, 1, sched);
    let live_dir_a = tmp.join("live_reason_periodic");
    let live_dir_b = tmp.join("live_reason_completed");
    tr_live
        .save_checkpoint_with_reason(&live_dir_a, &m_live, &meta_live, Some(SaveReason::PeriodicStep))
        .unwrap();
    tr_live
        .save_checkpoint_with_reason(&live_dir_b, &m_live, &meta_live, Some(SaveReason::Completed))
        .unwrap();
    let st_a = peek_trainer_state(&live_dir_a, false).unwrap();
    let st_b = peek_trainer_state(&live_dir_b, false).unwrap();
    assert_eq!(st_a.save_reason, Some(SaveReason::PeriodicStep));
    assert_eq!(st_b.save_reason, Some(SaveReason::Completed));
    assert_eq!(st_a.checkpoint_id, st_b.checkpoint_id, "save_reason must not change live checkpoint_id");

    // Strip `optimizer_kind` and `save_reason` from `live_dir_a` and verify full `from_checkpoint`!
    let raw_a = std::fs::read_to_string(live_dir_a.join(TRAINER_STATE_FILE)).unwrap();
    let stripped_a: String = raw_a
        .lines()
        .filter(|l| !l.contains("\"optimizer_kind\":") && !l.contains("\"save_reason\":"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(live_dir_a.join(TRAINER_STATE_FILE), format!("{stripped_a}\n")).unwrap();
    let mut m_legacy = build_model(ModelKind::DenseBf16, Device::Cpu, 101);
    let expect_live = ResumeExpectations::new(bm_sha, tok_sha, ds_sha, examples.len());
    let loaded_legacy = LoraTrainer::from_checkpoint(&live_dir_a, &mut m_legacy, &expect_live).unwrap();
    assert_eq!(loaded_legacy.completed_steps, 2);
    assert_eq!(loaded_legacy.state.optimizer_kind, OPTIMIZER_KIND_ADAMW);
    assert_eq!(loaded_legacy.state.save_reason, None);
    assert_eq!(loaded_legacy.state.checkpoint_id, st_a.checkpoint_id);

    // Unknown `optimizer_kind` and invalid `save_reason` fail closed with Error::Format.
    let bad_opt = state_text.replace("\"optimizer_kind\": \"adamw\"", "\"optimizer_kind\": \"sgd\"");
    assert!(
        rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&bad_opt).unwrap())
            .unwrap_err()
            .to_string()
            .contains("unsupported optimizer_kind")
    );
    let bad_opt_ty = state_text.replace("\"optimizer_kind\": \"adamw\"", "\"optimizer_kind\": 42");
    assert!(
        rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&bad_opt_ty).unwrap())
            .unwrap_err()
            .to_string()
            .contains("must be a string")
    );
    let bad_reason = state_text.replace("\"save_reason\": \"completed\"", "\"save_reason\": \"bogus\"");
    assert!(
        rustymetal::lora::checkpoint::TrainerState::from_json(&json::parse(&bad_reason).unwrap())
            .unwrap_err()
            .to_string()
            .contains("invalid save_reason")
    );
}
