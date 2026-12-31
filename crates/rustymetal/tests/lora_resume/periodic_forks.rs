//! T8 extended fork tests:
//! - In-process `DpoTrainer` periodic fork-equivalence (`0 -> 6`, `--save-every 2`) with direct
//!   `to_bits()` assertions on final DPO loss, effective LR, adapter/optimizer tensors, and cursor.
//! - Non-coincident `LoopDepthGuard` + `--save-every` multi-hop fork preservation of exact
//!   `f32::to_bits()` reference baselines (`loop_depth_ref.json` + `ref_nlls_bits`), abort parity,
//!   zero-eval intermediate hop self-containment, and missing-baseline fail-closed `exit 2`.

use crate::inkling2_and_quant::write_synth_inkling2_loop_gguf;
use crate::{TmpPath, alloc_guard, write_disk_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::{NONE_SHA256, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefCacheKey, RefPolicyMode,
    compute_ref_nlls_with_mode,
};
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, PeriodicCheckpointConfig, ResumeExpectations, SaveReason,
    TrainerCheckpointMeta, save_periodic_checkpoint, step_dir_name,
};
use rustymetal::lora::{
    LoraAdapter, LoraConfig, OPTIMIZER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Device, json};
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

fn read_ref_bits(path: &Path) -> Vec<u32> {
    let text = std::fs::read_to_string(path).unwrap();
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap();
    let j = json::parse(line).unwrap();
    j.get("ref_nlls_bits")
        .and_then(json::Json::as_array)
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

fn find_history_entry(path: &Path, step: u64) -> json::Json {
    let text = std::fs::read_to_string(path).unwrap();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let j = json::parse(line).unwrap();
        if j.get("step").and_then(json::Json::as_u64) == Some(step) {
            return j;
        }
    }
    panic!("step {step} not found in {}: {text}", path.display());
}

#[test]
fn t8_inprocess_dpo_periodic_fork_zero_ulp() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("dpo-periodic", "inproc-fork");
    let model_dir = tmp.join("dense_model");
    write_disk_model(&model_dir, 42);

    let pairs = vec![
        PreferencePair::new(2, vec![1, 2, 3, 4, 5], vec![1, 2, 6, 7, 8]).unwrap(),
        PreferencePair::new(2, vec![3, 4, 5, 6, 7], vec![3, 4, 8, 9, 10]).unwrap(),
        PreferencePair::new(2, vec![2, 5, 1, 3, 9], vec![2, 5, 7, 4, 6]).unwrap(),
    ];
    let delim = ChatDelimiters::raw();
    let (dpo_bm, dpo_tok) = model_and_tokenizer_sha256(&model_dir).unwrap();
    let dpo_key = RefCacheKey::from_parts(
        &pairs, &delim, true, dpo_tok.clone(), dpo_bm.clone(), NONE_SHA256.into(), 0,
    )
    .unwrap()
    .with_ref_mode(RefPolicyMode::BaseDetached)
    .unwrap();
    let dpo_cfg = DpoConfig::dpo(0.1);
    let dpo_lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 31, ..LoraConfig::all_linear() };
    let dpo_sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 2, 6).unwrap();

    let make_dpo_meta = |next_idx: usize| TrainerCheckpointMeta {
        base_model_sha256: dpo_bm.clone(),
        tokenizer_sha256: dpo_tok.clone(),
        dataset_sha256: dpo_key.dataset_sha256.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: next_idx,
        dataset_len: pairs.len(),
        schedule: dpo_sched,
        train_plan: None,
    };

    // Uninterrupted 0 -> 6 DPO with periodic saves at steps 2 and 4.
    let out_dir = tmp.join("dpo_full");
    let mut m_full = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    LoraAdapter::new(&m_full, dpo_lcfg).unwrap().install_into(&mut m_full).unwrap();
    let (rw, rl) = compute_ref_nlls_with_mode(&mut m_full, &pairs, 0, RefPolicyMode::BaseDetached).unwrap();
    let mut tr_full = DpoTrainer::new(&m_full, dpo_cfg, dpo_sched.max_lr, 0.0)
        .unwrap()
        .with_loraplus(&m_full, 4.0)
        .unwrap()
        .with_ref_cache(rw.clone(), rl.clone())
        .unwrap();
    let pcfg = PeriodicCheckpointConfig { save_every: Some(2), keep_last_checkpoints: None };
    let mut next_full = 0usize;
    let mut full_last = None;
    for s in 0..6 {
        let idx = next_full % pairs.len();
        next_full += 1;
        let pb = PreferenceBatch::new(vec![pairs[idx].clone()], 0).unwrap();
        tr_full.set_lr(dpo_sched.lr_at(s));
        full_last = Some(tr_full.step_batch_indexed(&mut m_full, &pb, &[idx]).unwrap());
        let done = s + 1;
        if pcfg.should_save(done, 6) {
            let meta = make_dpo_meta(next_full);
            let res = save_periodic_checkpoint(&out_dir, done as u64, 6, None, &[], |staged| {
                tr_full.save_checkpoint_with_reason(staged, &m_full, &meta, Some(SaveReason::PeriodicStep))
            })
            .unwrap();
            assert_eq!(res.step_dir, out_dir.join(CHECKPOINTS_DIR).join(step_dir_name(done as u64)));
        }
    }
    tr_full
        .save_checkpoint_with_reason(&out_dir, &m_full, &make_dpo_meta(next_full), Some(SaveReason::Completed))
        .unwrap();
    let full_loss_bits = full_last.unwrap().loss.to_bits();
    let full_lr_bits = tr_full.optimizer().lr().to_bits();
    let full_weights = std::fs::read(out_dir.join(WEIGHTS_FILE)).unwrap();
    let full_optim = std::fs::read(out_dir.join(OPTIMIZER_STATE_FILE)).unwrap();

    // Independently fork from step-000002 -> 6 and step-000004 -> 6, asserting exact 0-ULP bits!
    for fork_step in [2usize, 4usize] {
        let fork_src = out_dir.join(CHECKPOINTS_DIR).join(step_dir_name(fork_step as u64));
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let expect = ResumeExpectations::new(
            dpo_bm.clone(),
            dpo_tok.clone(),
            dpo_key.dataset_sha256.clone(),
            pairs.len(),
        );
        let loaded = DpoTrainer::from_checkpoint(&fork_src, &mut m, dpo_cfg, &expect).unwrap();
        assert_eq!(loaded.completed_steps, fork_step);
        let mut tr = loaded.trainer.with_ref_cache(rw.clone(), rl.clone()).unwrap();
        let mut next = loaded.next_example_idx;
        let mut last = None;
        for s in fork_step..6 {
            let idx = next % pairs.len();
            next += 1;
            let pb = PreferenceBatch::new(vec![pairs[idx].clone()], 0).unwrap();
            tr.set_lr(loaded.schedule.lr_at(s));
            last = Some(tr.step_batch_indexed(&mut m, &pb, &[idx]).unwrap());
        }
        assert_eq!(next, next_full, "DPO fork {fork_step}: next_example_idx mismatch");
        assert_eq!(
            last.unwrap().loss.to_bits(),
            full_loss_bits,
            "DPO fork {fork_step}: final loss not 0-ULP"
        );
        assert_eq!(
            tr.optimizer().lr().to_bits(),
            full_lr_bits,
            "DPO fork {fork_step}: effective lr not 0-ULP"
        );
        let fork_out = tmp.join(format!("dpo_fork_{fork_step}"));
        tr.save_checkpoint_with_reason(&fork_out, &m, &make_dpo_meta(next), Some(SaveReason::Completed))
            .unwrap();
        assert_eq!(
            std::fs::read(fork_out.join(WEIGHTS_FILE)).unwrap(),
            full_weights,
            "DPO fork {fork_step}: adapter_model.safetensors bytes differ"
        );
        assert_eq!(
            std::fs::read(fork_out.join(OPTIMIZER_STATE_FILE)).unwrap(),
            full_optim,
            "DPO fork {fork_step}: optimizer_state.safetensors bytes differ"
        );
    }
}

#[test]
fn t8_loop_depth_guard_periodic_multihop_exact_bits_and_fail_closed() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("loop-guard-periodic", "multihop");
    let loop_gguf = tmp.join("ink_loop.gguf");
    write_synth_inkling2_loop_gguf(&loop_gguf);
    let data_ink = tmp.join("ink_sft.jsonl");
    std::fs::write(
        &data_ink,
        "{\"prompt\":\"<|message_user|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n",
    )
    .unwrap();
    let gs = loop_gguf.to_str().unwrap();
    let ds = data_ink.to_str().unwrap();

    // 1. Non-coincident cadence (`--save-every 2 --loop-depth-eval-every 3`):
    //    A (0 -> 6) -> fork B from A/checkpoints/step-000002 (2 -> 6, --save-every 2)
    //               -> fork C from B/checkpoints/step-000004 (4 -> 6).
    let dir_a = tmp.join("run_a");
    let (ca, _, la) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=6", "--save-every=2",
        "--rank=2", "--alpha=4", "--lr=1e-4", "--seed=9",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_a.to_str().unwrap(), gs,
    ]);
    assert_eq!(ca, Some(0), "run A failed: {la}");
    let ref_bits_a = read_ref_bits(&dir_a.join("loop_depth_ref.json"));
    assert_eq!(ref_bits_a, read_ref_bits(&dir_a.join("loop_depth_history.jsonl")));
    let a_step3 = find_history_entry(&dir_a.join("loop_depth_history.jsonl"), 3);
    let a_step6 = find_history_entry(&dir_a.join("loop_depth_history.jsonl"), 6);

    let dir_b = tmp.join("run_b");
    let step2_a = dir_a.join(CHECKPOINTS_DIR).join("step-000002");
    assert!(step2_a.join("loop_depth_ref.json").is_file(), "periodic snapshot must stage loop_depth_ref.json");
    assert_eq!(read_ref_bits(&step2_a.join("loop_depth_ref.json")), ref_bits_a);
    let (cb, _, lb) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", step2_a.to_str().unwrap(),
        "--save-every=2", "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_b.to_str().unwrap(), gs,
    ]);
    assert_eq!(cb, Some(0), "fork B failed: {lb}");
    assert_eq!(read_ref_bits(&dir_b.join("loop_depth_ref.json")), ref_bits_a);
    assert_eq!(find_history_entry(&dir_b.join("loop_depth_history.jsonl"), 3), a_step3);
    assert_eq!(find_history_entry(&dir_b.join("loop_depth_history.jsonl"), 6), a_step6);
    assert_eq!(
        std::fs::read(dir_a.join(WEIGHTS_FILE)).unwrap(),
        std::fs::read(dir_b.join(WEIGHTS_FILE)).unwrap(),
    );

    // Second hop: C resumes from B/checkpoints/step-000004 (runs 4 -> 6, evaluates at step 6).
    let dir_c = tmp.join("run_c");
    let step4_b = dir_b.join(CHECKPOINTS_DIR).join("step-000004");
    let (cc, _, lc) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", step4_b.to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_c.to_str().unwrap(), gs,
    ]);
    assert_eq!(cc, Some(0), "fork C (2nd hop) failed: {lc}");
    assert_eq!(read_ref_bits(&dir_c.join("loop_depth_ref.json")), ref_bits_a);
    assert_eq!(find_history_entry(&dir_c.join("loop_depth_history.jsonl"), 6), a_step6);
    assert_eq!(
        std::fs::read(dir_a.join(WEIGHTS_FILE)).unwrap(),
        std::fs::read(dir_c.join(WEIGHTS_FILE)).unwrap(),
    );

    // 2. Intermediate hop that hits ZERO guard eval steps stays self-contained via `loop_depth_ref.json`
    //    without creating synthetic lines in `loop_depth_history.jsonl`!
    let dir_a0 = tmp.join("zero_eval_a");
    let (ca0, _, la0) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=6", "--save-every=2",
        "--rank=2", "--alpha=4", "--lr=1e-4", "--seed=9",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=5",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_a0.to_str().unwrap(), gs,
    ]);
    assert_eq!(ca0, Some(0), "zero-eval A0 failed: {la0}");
    let a0_step5 = find_history_entry(&dir_a0.join("loop_depth_history.jsonl"), 5);

    let dir_b0 = tmp.join("zero_eval_b");
    let (cb0, _, lb0) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight",
        "--resume", dir_a0.join(CHECKPOINTS_DIR).join("step-000002").to_str().unwrap(),
        "--max-steps-this-run=2", "--save-every=1",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=5",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_b0.to_str().unwrap(), gs,
    ]);
    assert_eq!(cb0, Some(0), "zero-eval intermediate hop B0 failed: {lb0}");
    assert!(!dir_b0.join("loop_depth_history.jsonl").exists(), "B0 had 0 evals; must not synthesize history lines");
    assert_eq!(read_ref_bits(&dir_b0.join("loop_depth_ref.json")), ref_bits_a);

    let dir_c0 = tmp.join("zero_eval_c");
    let (cc0, _, lc0) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight",
        "--resume", dir_b0.join(CHECKPOINTS_DIR).join("step-000003").to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=5",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_c0.to_str().unwrap(), gs,
    ]);
    assert_eq!(cc0, Some(0), "zero-eval 2nd hop C0 failed: {lc0}");
    assert_eq!(read_ref_bits(&dir_c0.join("loop_depth_ref.json")), ref_bits_a);
    assert_eq!(find_history_entry(&dir_c0.join("loop_depth_history.jsonl"), 5), a0_step5);

    // 3. Abort decision parity: non-coincident `--save-every 2 --loop-depth-eval-every 3` with tight
    //    `--loop-depth-max-drift 0.0001` aborts at step 3 in A; forking from step-000002 into fresh
    //    B MUST also abort at step 3 with identical `ref_nlls_bits` (never silently rebasing!).
    let dir_ab_a = tmp.join("abort_a");
    let (caa, _, laa) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=6", "--save-every=2",
        "--rank=2", "--alpha=4", "--lr=0.5", "--seed=5",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=0.0001", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_ab_a.to_str().unwrap(), gs,
    ]);
    assert_ne!(caa, Some(0), "expected abort A at step 3: {laa}");
    assert!(laa.contains("loop-depth guard aborted at step 3"), "{laa}");
    let ab_step2 = dir_ab_a.join(CHECKPOINTS_DIR).join("step-000002");
    assert!(ab_step2.is_dir(), "step-000002 periodic checkpoint should exist before step-3 abort");
    let ab_ref_bits = read_ref_bits(&dir_ab_a.join("loop_depth_ref.json"));
    let ab_a_step3 = find_history_entry(&dir_ab_a.join("loop_depth_history.jsonl"), 3);
    assert_eq!(ab_a_step3.get("passed").and_then(json::Json::as_bool), Some(false));

    let dir_ab_b = tmp.join("abort_b");
    let (cab, _, lab) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", ab_step2.to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=0.0001", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_ab_b.to_str().unwrap(), gs,
    ]);
    assert_ne!(cab, Some(0), "fork B must ALSO abort at step 3 (not silently rebase): {lab}");
    assert!(lab.contains("loop-depth guard aborted at step 3"), "{lab}");
    assert_eq!(read_ref_bits(&dir_ab_b.join("loop_depth_ref.json")), ab_ref_bits);
    assert_eq!(find_history_entry(&dir_ab_b.join("loop_depth_history.jsonl"), 3), ab_a_step3);

    // 4. Reused `--out` rejected step-0 rerun AND passing shortened rerun must NOT corrupt a
    //    retained periodic snapshot's baseline:
    //    (a) A rerun into `dir_a` with a different explicit `--loop-depth-ref` that aborts at
    //        step 0 must NOT overwrite `dir_a/loop_depth_ref.json`; forking `step2_a` into fresh
    //        `B` without `--loop-depth-ref` recovers `A`'s original `ref_nlls_bits` and guard decision.
    //    (b) Even after a passing shortened rerun into `dir_a` updates `dir_a/loop_depth_ref.json`,
    //        forking retained `step2_a` still prefers snapshot-local `step2_a/loop_depth_ref.json`.
    let alt_ref_vals: Vec<f32> = (0..ref_bits_a.len()).map(|i| ((i + 1) as f32) * 100.0).collect();
    let alt_ref_str = alt_ref_vals.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(",");
    let alt_ref_bits: Vec<u32> = alt_ref_vals.iter().map(|v| v.to_bits()).collect();
    assert_ne!(alt_ref_bits, ref_bits_a);
    let (crej, _, lrej) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=6",
        "--rank=2", "--alpha=4", "--lr=1e-4", "--seed=9",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-ref", &alt_ref_str,
        "--loop-depth-max-drift=0.0001", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_a.to_str().unwrap(), gs,
    ]);
    assert_ne!(crej, Some(0), "expected step-0 abort on mismatched --loop-depth-ref: {lrej}");
    assert!(lrej.contains("loop-depth guard aborted at step 0"), "{lrej}");
    assert_eq!(
        read_ref_bits(&dir_a.join("loop_depth_ref.json")),
        ref_bits_a,
        "rejected step-0 rerun must not overwrite <out>/loop_depth_ref.json"
    );
    let dir_b_after_rej = tmp.join("run_b_after_rejected_rerun");
    let (cbr, _, lbr) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", step2_a.to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_b_after_rej.to_str().unwrap(), gs,
    ]);
    assert_eq!(cbr, Some(0), "fork after rejected rerun failed: {lbr}");
    assert_eq!(read_ref_bits(&dir_b_after_rej.join("loop_depth_ref.json")), ref_bits_a);
    assert_eq!(find_history_entry(&dir_b_after_rej.join("loop_depth_history.jsonl"), 3), a_step3);
    assert_eq!(find_history_entry(&dir_b_after_rej.join("loop_depth_history.jsonl"), 6), a_step6);

    let (cshort, _, lshort) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=1",
        "--rank=2", "--alpha=4", "--lr=1e-4", "--seed=9",
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-ref", &alt_ref_str,
        "--loop-depth-max-drift=1000.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_a.to_str().unwrap(), gs,
    ]);
    assert_eq!(cshort, Some(0), "shortened passing rerun in dir_a failed: {lshort}");
    assert_eq!(read_ref_bits(&dir_a.join("loop_depth_ref.json")), alt_ref_bits);
    let dir_b_snap = tmp.join("run_b_snapshot_local");
    let (cbs, _, lbs) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", step2_a.to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0", "--loop-depth-min-final-gain=-100.0",
        "--data", ds, "--out", dir_b_snap.to_str().unwrap(), gs,
    ]);
    assert_eq!(cbs, Some(0), "fork preferring snapshot-local loop_depth_ref.json failed: {lbs}");
    assert_eq!(read_ref_bits(&dir_b_snap.join("loop_depth_ref.json")), ref_bits_a);
    assert_eq!(find_history_entry(&dir_b_snap.join("loop_depth_history.jsonl"), 3), a_step3);
    assert_eq!(find_history_entry(&dir_b_snap.join("loop_depth_history.jsonl"), 6), a_step6);

    // 5. Fail-closed `exit 2` when resuming step > 0 with no `loop_depth_ref.json` or
    //    `loop_depth_history.jsonl` anywhere in search path and no `--loop-depth-ref`.
    let isolated = tmp.join("isolated_step2");
    std::fs::create_dir_all(&isolated).unwrap();
    for entry in std::fs::read_dir(&step2_a).unwrap() {
        let p = entry.unwrap().path();
        if p.file_name().and_then(|n| n.to_str()) == Some("loop_depth_ref.json") {
            continue;
        }
        std::fs::copy(&p, isolated.join(p.file_name().unwrap())).unwrap();
    }
    let dir_missing = tmp.join("missing_baseline_out");
    let (cm, _, lm) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", isolated.to_str().unwrap(),
        "--loop-depth-eval-jsonl", ds, "--loop-depth-eval-every=3",
        "--data", ds, "--out", dir_missing.to_str().unwrap(), gs,
    ]);
    assert_eq!(cm, Some(2), "missing baseline on --resume must exit 2: {lm}");
    assert!(
        lm.contains("loop_depth_ref.json")
            && lm.contains("loop_depth_history.jsonl")
            && lm.contains("--loop-depth-ref"),
        "expected missing baseline message naming files and --loop-depth-ref, got: {lm}"
    );
}
