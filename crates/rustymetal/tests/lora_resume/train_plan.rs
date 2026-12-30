#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! T9: `SavedTrainPlan` v1 identity, tamper rejection before optimizer load, legacy byte-exact
//! round-trip, and T1 periodic / cooperative-yield fork-resume 0-ULP parity across LoRA & DPO.

use crate::{ModelKind, TmpPath, alloc_guard, build_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::NONE_SHA256;
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefCacheKey, compute_ref_nlls,
};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SaveReason, SavedTrainPlan, TrainerCheckpointMeta, TrainerState,
    dataset_sha256, in_memory_model_sha256, peek_trainer_state, save_periodic_checkpoint,
    step_dir_name,
};
use rustymetal::lora::{
    Batch, LoraAdapter, LoraConfig, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE,
};
use rustymetal::nn::TrainingCheckpointSchedule;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Device, Error, json};
use std::fs;

fn sample_lora_examples() -> Vec<(Vec<u32>, Vec<bool>)> {
    vec![
        (vec![1, 2, 3, 4, 5, 6], vec![false, false, true, true, true, true]),
        (vec![7, 8, 9, 10, 11], vec![false, true, true, true, true]),
        (vec![12, 13, 14, 15, 16, 17], vec![false, false, true, true, true, true]),
        (vec![18, 19, 20, 21, 22], vec![false, true, true, true, true]),
    ]
}

fn sample_dpo_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair { chosen_tokens: vec![1, 2, 3, 4, 5, 6], rejected_tokens: vec![1, 2, 7, 8], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![3, 4, 5, 6, 7], rejected_tokens: vec![3, 4, 9, 10, 11, 12], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![5, 6, 7, 8, 9], rejected_tokens: vec![5, 6, 11, 12], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![7, 8, 9, 10, 11], rejected_tokens: vec![7, 8, 13, 14, 15], prompt_len: 2 },
    ]
}

#[test]
fn train_plan_v1_identity_and_legacy_roundtrip() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("t9_train_plan", "identity");
    let examples = sample_lora_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 6).unwrap();

    // 1. Legacy `train_plan: None` `save -> load -> save` is byte-identical (omits `train_plan`,
    //    appends 0 bytes to `checkpoint_id`, preserves `wsp_patch_digest` key order).
    let legacy1 = tmp.join("legacy1");
    let legacy2 = tmp.join("legacy2");
    let (bm_sha, tok_sha) = {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 11, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        let b = Batch::new(examples[0..1].to_vec(), 0).unwrap();
        tr.step_batch(&mut m, &b).unwrap();
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm.clone(),
            tokenizer_sha256: tk.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 1,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(&legacy1, &m, &meta).unwrap();
        (bm, tk)
    };
    let legacy1_json = fs::read_to_string(legacy1.join(TRAINER_STATE_FILE)).unwrap();
    assert!(!legacy1_json.contains("\"train_plan\""), "legacy save must omit train_plan");
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let loaded = LoraTrainer::from_checkpoint(&legacy1, &mut m, &expect).unwrap();
        assert_eq!(loaded.state.train_plan, None);
        let meta2 = TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 1,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        loaded.trainer.save_checkpoint(&legacy2, &m, &meta2).unwrap();
    }
    assert_eq!(
        fs::read(legacy1.join(TRAINER_STATE_FILE)).unwrap(),
        fs::read(legacy2.join(TRAINER_STATE_FILE)).unwrap(),
        "legacy save -> load -> save must be byte-identical"
    );
    assert_eq!(
        fs::read(legacy1.join(OPTIMIZER_STATE_FILE)).unwrap(),
        fs::read(legacy2.join(OPTIMIZER_STATE_FILE)).unwrap(),
        "legacy optimizer_state must be byte-identical"
    );

    // 2. Modern `SavedTrainPlan::Mask` serializes before `uses_external_data`, validates model match
    //    before touching `--out`, and binds into `checkpoint_id` BEFORE opening `optimizer_state`.
    let modern_dir = tmp.join("modern");
    let mask = vec![true, false];
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 11, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();

        // Model/meta mismatch refuses BEFORE creating output dir!
        let bad_out = tmp.join("should_not_exist");
        let bad_meta = TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 0,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: Some(SavedTrainPlan::Mask { ckpt_mask: mask.clone() }),
        };
        assert!(tr.save_checkpoint(&bad_out, &m, &bad_meta).is_err());
        assert!(!bad_out.exists(), "mismatched meta.train_plan must fail before creating --out");

        // Matching schedule saves cleanly.
        m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(mask.clone())).unwrap();
        tr.save_checkpoint(&modern_dir, &m, &bad_meta).unwrap();
    }
    let modern_json = fs::read_to_string(modern_dir.join(TRAINER_STATE_FILE)).unwrap();
    let idx_tp = modern_json.find("\"train_plan\"").expect("train_plan key missing");
    let idx_ext = modern_json.find("\"uses_external_data\"").expect("uses_external_data missing");
    assert!(idx_tp < idx_ext, "train_plan must sort before uses_external_data");

    // 3. Tamper tests (bit-flip, strip, inject) with unreadable/corrupt optimizer_state.safetensors:
    //    `checkpoint_id mismatch` MUST fire BEFORE optimizer_state.safetensors is opened!
    let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
    let copy_and_corrupt_opt = |src: &std::path::Path, dst: &std::path::Path| {
        fs::create_dir_all(dst).unwrap();
        for f in [
            "adapter_model.safetensors",
            "adapter_config.json",
            OPTIMIZER_STATE_FILE,
            TRAINER_STATE_FILE,
        ] {
            fs::copy(src.join(f), dst.join(f)).unwrap();
        }
        // Corrupt optimizer payload completely so any attempt to open/parse it would NOT say checkpoint_id mismatch.
        fs::write(dst.join(OPTIMIZER_STATE_FILE), b"CORRUPT_OPTIMIZER").unwrap();
    };

    // 3a. Flip one bit in ckpt_mask `[true,false]` -> `[false,true]`
    let flip_dir = tmp.join("tamper_flip");
    copy_and_corrupt_opt(&modern_dir, &flip_dir);
    let flipped = modern_json.replace("[true,false]", "[false,true]");
    assert_ne!(flipped, modern_json);
    fs::write(flip_dir.join(TRAINER_STATE_FILE), &flipped).unwrap();
    let mut m_flip = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
    let err = LoraTrainer::from_checkpoint(&flip_dir, &mut m_flip, &expect).err().unwrap();
    assert!(matches!(err, Error::Format(ref s) if s.contains("checkpoint_id mismatch")), "got: {err}");
    assert!(m_flip.adapter.is_none() && m_flip.checkpoint_mask().is_none());

    // 3b. Strip train_plan from modern checkpoint
    let strip_dir = tmp.join("tamper_strip");
    copy_and_corrupt_opt(&modern_dir, &strip_dir);
    let stripped: String = modern_json
        .lines()
        .filter(|l| !l.contains("\"train_plan\""))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(strip_dir.join(TRAINER_STATE_FILE), &stripped).unwrap();
    let mut m_strip = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
    let err = LoraTrainer::from_checkpoint(&strip_dir, &mut m_strip, &expect).err().unwrap();
    assert!(matches!(err, Error::Format(ref s) if s.contains("checkpoint_id mismatch")), "got: {err}");
    assert!(m_strip.adapter.is_none());

    // 3c. Inject valid train_plan into legacy checkpoint
    let inject_dir = tmp.join("tamper_inject");
    copy_and_corrupt_opt(&legacy1, &inject_dir);
    let injected = legacy1_json.replace(
        "  \"uses_external_data\":",
        "  \"train_plan\": {\"checkpoint_every\":0,\"ckpt_mask\":null,\"ckpt_mode\":\"interval\"},\n  \"uses_external_data\":",
    );
    fs::write(inject_dir.join(TRAINER_STATE_FILE), &injected).unwrap();
    let mut m_inj = build_model(ModelKind::UntiedBf16, Device::Cpu, 101);
    let err = LoraTrainer::from_checkpoint(&inject_dir, &mut m_inj, &expect).err().unwrap();
    assert!(matches!(err, Error::Format(ref s) if s.contains("checkpoint_id mismatch")), "got: {err}");
    assert!(m_inj.adapter.is_none());

    // 4. Malformed train_plan JSON shapes rejected as Error::Format.
    for bad_plan in [
        r#"{"checkpoint_every":0,"ckpt_mask":null,"ckpt_mode":"interval","extra":1}"#,
        r#"{"checkpoint_every":0,"ckpt_mode":"interval"}"#,
        r#"{"checkpoint_every":0,"ckpt_mask":[true],"ckpt_mode":"interval"}"#,
        r#"{"checkpoint_every":0,"ckpt_mask":[true],"ckpt_mode":"mask"}"#,
        r#"{"checkpoint_every":null,"ckpt_mask":[],"ckpt_mode":"mask"}"#,
        r#"{"checkpoint_every":null,"ckpt_mask":[1],"ckpt_mode":"mask"}"#,
        r#"{"checkpoint_every":null,"ckpt_mask":null,"ckpt_mode":"bogus"}"#,
    ] {
        let mut parsed_str = legacy1_json.replace(
            "  \"uses_external_data\":",
            &format!("  \"train_plan\": {bad_plan},\n  \"uses_external_data\":"),
        );
        let j = json::parse(&parsed_str).unwrap();
        assert!(matches!(TrainerState::from_json(&j), Err(Error::Format(_))), "bad_plan={bad_plan}");
        parsed_str.clear();
    }
}

#[test]
fn train_plan_t1_fork_matches_autotune_and_static() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("t9_t1_fork", "parity");
    let examples = sample_lora_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 1, 4).unwrap();
    let mask = vec![true, false];
    let plan = SavedTrainPlan::Mask { ckpt_mask: mask.clone() };

    // --- Part A: LoRA uninterrupted static mask vs T1 periodic checkpoint fork-resume ---
    let mut m_full = build_model(ModelKind::UntiedBf16, Device::Cpu, 202);
    let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 29, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m_full, lcfg.clone()).unwrap().install_into(&mut m_full).unwrap();
    m_full.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(mask.clone())).unwrap();
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m_full).unwrap();
    let mut tr_full = LoraTrainer::new(&m_full, 1e-3, 0.0).unwrap();

    let periodic_root = tmp.join("lora_periodic");
    for step in 0..4usize {
        tr_full.set_lr(sched.lr_at(step));
        let b = Batch::new(vec![examples[step % examples.len()].clone()], 0).unwrap();
        tr_full.step_batch(&mut m_full, &b).unwrap();
        if step == 1 {
            // Save T1 periodic snapshot at step 2 with persisted SavedTrainPlan::Mask.
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha.clone(),
                tokenizer_sha256: tok_sha.clone(),
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: true,
                no_append_eos: false,
                peft_experts: false,
                batch: 1,
                accum: 1,
                next_example_idx: 2,
                dataset_len: examples.len(),
                schedule: sched,
                train_plan: Some(plan.clone()),
            };
            save_periodic_checkpoint(&periodic_root, 2, 4, None, &[], |staged| {
                tr_full.save_checkpoint_with_reason(staged, &m_full, &meta, Some(SaveReason::PeriodicStep))
            })
            .unwrap();
        }
    }

    let step2_dir = periodic_root.join("checkpoints").join(step_dir_name(2));
    assert_eq!(peek_trainer_state(&step2_dir, false).unwrap().train_plan, Some(plan.clone()));

    // Resume from T1 periodic snapshot with explicit matching --checkpoint-layers 1, finish steps 2..4.
    let mut m_fork = build_model(ModelKind::UntiedBf16, Device::Cpu, 202);
    let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
    expect.cli_cmd = Some("lora-train");
    expect.expected_checkpoint_layers = Some(1);
    let mut loaded = LoraTrainer::from_checkpoint(&step2_dir, &mut m_fork, &expect).unwrap();
    assert_eq!(m_fork.checkpoint_mask(), Some(mask.as_slice()));
    assert_eq!(m_fork.checkpoint_every, 0);
    for step in loaded.completed_steps..4usize {
        loaded.trainer.set_lr(loaded.schedule.lr_at(step));
        let b = Batch::new(vec![examples[step % examples.len()].clone()], 0).unwrap();
        loaded.trainer.step_batch(&mut m_fork, &b).unwrap();
    }
    for (a, b) in m_full.adapter.as_ref().unwrap().params().iter().zip(m_fork.adapter.as_ref().unwrap().params()) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "LoRA T1 periodic fork 0-ULP adapter parity");
    }
    for (a, b) in tr_full.opt().state().iter().zip(loaded.trainer.opt().state()) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "LoRA T1 periodic fork 0-ULP AdamW parity");
    }

    // --- Part B: DPO cooperative yield save + fork-resume 0-ULP parity with persisted mask ---
    let pairs = sample_dpo_pairs();
    let dcfg = DpoConfig::dpo(0.1);
    let dpo_sched = LrSchedule::new(LrScheduleKind::Constant, 5e-4, 0.0, 0, 4).unwrap();
    let mut md_full = build_model(ModelKind::UntiedBf16, Device::Cpu, 303);
    LoraAdapter::new(&md_full, lcfg).unwrap().install_into(&mut md_full).unwrap();
    let (dbm, dtk) = in_memory_model_sha256(&md_full).unwrap();
    let dpo_ds = RefCacheKey::from_parts(
        &pairs,
        &ChatDelimiters::raw(),
        true,
        dtk.clone(),
        dbm.clone(),
        NONE_SHA256.into(),
        0,
    )
    .unwrap()
    .dataset_sha256;
    let (rw, rl) = compute_ref_nlls(&mut md_full, &pairs, 0).unwrap();
    md_full.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(mask.clone())).unwrap();
    let mut dtr_full = DpoTrainer::new(&md_full, dcfg, 5e-4, 0.0)
        .unwrap()
        .with_ref_cache(rw.clone(), rl.clone())
        .unwrap();
    let yield_dir = tmp.join("dpo_yield");
    for step in 0..4usize {
        let idx = step % pairs.len();
        let pb = PreferenceBatch::single(pairs[idx].clone()).unwrap();
        dtr_full.step_batch_indexed(&mut md_full, &pb, &[idx]).unwrap();
        if step == 1 {
            let meta = TrainerCheckpointMeta {
                base_model_sha256: dbm.clone(),
                tokenizer_sha256: dtk.clone(),
                dataset_sha256: dpo_ds.clone(),
                uses_external_data: false,
                raw_mode: true,
                no_append_eos: false,
                peft_experts: false,
                batch: 1,
                accum: 1,
                next_example_idx: 2,
                dataset_len: pairs.len(),
                schedule: dpo_sched,
                train_plan: Some(plan.clone()),
            };
            dtr_full
                .save_checkpoint_with_reason(&yield_dir, &md_full, &meta, Some(SaveReason::CooperativeYield))
                .unwrap();
        }
    }

    let mut md_fork = build_model(ModelKind::UntiedBf16, Device::Cpu, 303);
    let mut dexpect = ResumeExpectations::new(dbm, dtk, dpo_ds, pairs.len());
    dexpect.cli_cmd = Some("dpo-train");
    let mut dloaded = DpoTrainer::from_checkpoint(&yield_dir, &mut md_fork, dcfg, &dexpect).unwrap();
    assert_eq!(md_fork.checkpoint_mask(), Some(mask.as_slice()));
    dloaded.trainer = dloaded.trainer.with_ref_cache(rw, rl).unwrap();
    for step in dloaded.completed_steps..4usize {
        let idx = step % pairs.len();
        let pb = PreferenceBatch::single(pairs[idx].clone()).unwrap();
        dloaded.trainer.step_batch_indexed(&mut md_fork, &pb, &[idx]).unwrap();
    }
    for (a, b) in md_full.adapter.as_ref().unwrap().params().iter().zip(md_fork.adapter.as_ref().unwrap().params()) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "DPO yield fork 0-ULP adapter parity");
    }
    for (a, b) in dtr_full.opt.state().iter().zip(dloaded.trainer.opt.state()) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "DPO yield fork 0-ULP AdamW parity");
    }
}
