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
    for (a, b) in tr_full.adamw().unwrap().state().iter().zip(loaded.trainer.adamw().unwrap().state()) {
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
    for (a, b) in dtr_full.optimizer().state().iter().zip(dloaded.trainer.optimizer().state()) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "DPO yield fork 0-ULP AdamW parity");
    }
}

fn write_tiny_hf_qwen3_2l(dir: &std::path::Path) {
    use reference::rng::Rng;
    use rustymetal::{Array, Dtype, safetensors};

    fs::create_dir_all(dir).unwrap();
    let (v, d, hd, layers) = (64usize, 16usize, 8usize, 2usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":32,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    fs::write(dir.join("config.json"), cfg_json).unwrap();

    let mut vocab_entries = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".chars().enumerate() {
        vocab_entries.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    let mut r = Rng::new(404);
    let mut make = |shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap()
    };
    let mut owned: Vec<(String, Array)> = vec![("model.embed_tokens.weight".into(), make(&[v, d], 0.3, 0.0))];
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            owned.push((format!("{p}.self_attn.{n}.weight"), make(&[d, d], 0.2, 0.0)));
        }
        owned.push((format!("{p}.self_attn.q_norm.weight"), make(&[hd], 0.1, 1.0)));
        owned.push((format!("{p}.self_attn.k_norm.weight"), make(&[hd], 0.1, 1.0)));
        owned.push((format!("{p}.input_layernorm.weight"), make(&[d], 0.1, 1.0)));
        owned.push((format!("{p}.post_attention_layernorm.weight"), make(&[d], 0.1, 1.0)));
        owned.push((format!("{p}.mlp.gate_proj.weight"), make(&[32, d], 0.2, 0.0)));
        owned.push((format!("{p}.mlp.up_proj.weight"), make(&[32, d], 0.2, 0.0)));
        owned.push((format!("{p}.mlp.down_proj.weight"), make(&[d, 32], 0.2, 0.0)));
    }
    owned.push(("model.norm.weight".into(), make(&[d], 0.1, 1.0)));
    owned.push(("lm_head.weight".into(), make(&[v, d], 0.2, 0.0)));
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn load_safetensor_bits(path: &std::path::Path) -> Vec<(String, Vec<u32>)> {
    let st = rustymetal::safetensors::SafeTensors::open(path, Device::Cpu).unwrap();
    let mut keys: Vec<String> = st.names().map(str::to_string).collect();
    keys.sort();
    keys.into_iter()
        .map(|k| {
            let bits = st.get(&k).unwrap().to_bits().unwrap();
            (k, bits)
        })
        .collect()
}

fn parse_step_loss_and_gn_bits(jsonl_path: &std::path::Path) -> (Option<String>, Vec<(u64, u64)>) {
    let text = fs::read_to_string(jsonl_path).unwrap();
    let mut auto_src = None;
    let mut seen_run_start = false;
    let mut steps = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let j = json::parse(line).unwrap();
        match j.get("event").and_then(json::Json::as_str) {
            Some("auto_probe") => {
                assert!(!seen_run_start, "auto_probe must appear before run_start");
                auto_src = j.get("source").and_then(json::Json::as_str).map(str::to_string);
            }
            Some("run_start") => seen_run_start = true,
            Some("opt_step") => {
                let l = j.get("loss").and_then(json::Json::as_f64).unwrap().to_bits();
                let g = j.get("grad_norm").and_then(json::Json::as_f64).unwrap().to_bits();
                steps.push((l, g));
            }
            _ => {}
        }
    }
    (auto_src, steps)
}

#[test]
fn train_plan_real_autotune_matches_static_metal_zero_ulp() {
    let _g = alloc_guard();
    if kernels::metal::Device::system_default().is_ok() {
        run_real_autotune_matches_static_metal_zero_ulp();
    }
}

fn run_real_autotune_matches_static_metal_zero_ulp() {
    use std::process::Command;

    let tmp = TmpPath::dir("t10_autotune_parity", "metal");
    let model_dir = tmp.join("model");
    write_tiny_hf_qwen3_2l(&model_dir);
    let model_s = model_dir.to_str().unwrap();
    let cache_home = tmp.join("xdg_cache");
    fs::create_dir_all(&cache_home).unwrap();

    let run_bin = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .env("XDG_CACHE_HOME", &cache_home)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "cmd {args:?} failed ({:?}):\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    };

    // --- 1. Real Metal `lora-train --autotune` -> static rerun with consumed `(batch, mask, accum)` -> 0-ULP ---
    let lora_data = tmp.join("lora.jsonl");
    fs::write(
        &lora_data,
        "{\"prompt\":\"alpha\",\"response\":\"beta\"}\n{\"prompt\":\"gamma\",\"response\":\"delta\"}\n{\"prompt\":\"eps\",\"response\":\"zeta\"}\n{\"prompt\":\"eta\",\"response\":\"theta\"}\n",
    )
    .unwrap();
    let lora_auto_out = tmp.join("lora_auto");
    let lora_auto_tel = tmp.join("lora_auto.jsonl");
    run_bin(&[
        "lora-train",
        "--autotune",
        "--mem-budget", "2G",
        "--steps", "2",
        "--accum", "1",
        "--lr", "1e-3",
        "--rank", "2",
        "--alpha", "4",
        "--dropout", "0.1",
        "--seed", "42",
        "--raw",
        "--data", lora_data.to_str().unwrap(),
        "--save-trainer-state",
        "--telemetry-jsonl", lora_auto_tel.to_str().unwrap(),
        "--out", lora_auto_out.to_str().unwrap(),
        model_s,
    ]);
    let lora_state = peek_trainer_state(&lora_auto_out, true).unwrap();
    let (lora_auto_src, lora_auto_steps) = parse_step_loss_and_gn_bits(&lora_auto_tel);
    assert_eq!(lora_auto_src.as_deref(), Some("calibrated"));
    assert_eq!(lora_auto_steps.len(), 2);
    let lora_win_mask = match &lora_state.train_plan {
        Some(SavedTrainPlan::Mask { ckpt_mask }) => ckpt_mask.clone(),
        other => panic!("expected SavedTrainPlan::Mask from --autotune, got {other:?}"),
    };
    let lora_ckpt_k = lora_win_mask.iter().filter(|&&b| b).count();

    let lora_static_out = tmp.join("lora_static");
    let lora_static_tel = tmp.join("lora_static.jsonl");
    let lora_b_s = lora_state.batch.to_string();
    let lora_k_s = lora_ckpt_k.to_string();
    run_bin(&[
        "lora-train",
        "--no-autotune",
        "--batch", &lora_b_s,
        "--checkpoint-layers", &lora_k_s,
        "--steps", "2",
        "--accum", "1",
        "--lr", "1e-3",
        "--rank", "2",
        "--alpha", "4",
        "--dropout", "0.1",
        "--seed", "42",
        "--raw",
        "--data", lora_data.to_str().unwrap(),
        "--save-trainer-state",
        "--telemetry-jsonl", lora_static_tel.to_str().unwrap(),
        "--out", lora_static_out.to_str().unwrap(),
        model_s,
    ]);
    let lora_static_state = peek_trainer_state(&lora_static_out, true).unwrap();
    let (lora_static_src, lora_static_steps) = parse_step_loss_and_gn_bits(&lora_static_tel);
    assert_eq!(lora_static_src, None);
    assert_eq!(lora_state.train_plan, lora_static_state.train_plan);
    assert_eq!(lora_auto_steps, lora_static_steps, "LoRA --autotune vs static step loss/grad_norm 0-ULP");
    assert_eq!(
        load_safetensor_bits(&lora_auto_out.join("adapter_model.safetensors")),
        load_safetensor_bits(&lora_static_out.join("adapter_model.safetensors")),
        "LoRA --autotune vs static adapter 0-ULP"
    );
    assert_eq!(
        load_safetensor_bits(&lora_auto_out.join(OPTIMIZER_STATE_FILE)),
        load_safetensor_bits(&lora_static_out.join(OPTIMIZER_STATE_FILE)),
        "LoRA --autotune vs static AdamW 0-ULP"
    );

    // Second LoRA --autotune run hits cache and stays 0-ULP identical.
    let lora_hit_out = tmp.join("lora_hit");
    let lora_hit_tel = tmp.join("lora_hit.jsonl");
    run_bin(&[
        "lora-train",
        "--autotune",
        "--mem-budget", "2G",
        "--steps", "2",
        "--accum", "1",
        "--lr", "1e-3",
        "--rank", "2",
        "--alpha", "4",
        "--dropout", "0.1",
        "--seed", "42",
        "--raw",
        "--data", lora_data.to_str().unwrap(),
        "--save-trainer-state",
        "--telemetry-jsonl", lora_hit_tel.to_str().unwrap(),
        "--out", lora_hit_out.to_str().unwrap(),
        model_s,
    ]);
    let (lora_hit_src, lora_hit_steps) = parse_step_loss_and_gn_bits(&lora_hit_tel);
    assert_eq!(lora_hit_src.as_deref(), Some("cache_hit"));
    assert_eq!(lora_hit_steps, lora_static_steps);

    // --- 2. Real Metal `dpo-train --autotune` -> static rerun with consumed `(batch, mask, accum)` -> 0-ULP ---
    let dpo_data = tmp.join("dpo.jsonl");
    fs::write(
        &dpo_data,
        "{\"prompt\":\"ab\",\"chosen\":\"cdef\",\"rejected\":\"gh\"}\n{\"prompt\":\"ij\",\"chosen\":\"klmn\",\"rejected\":\"opq\"}\n{\"prompt\":\"rs\",\"chosen\":\"tuvw\",\"rejected\":\"xy\"}\n{\"prompt\":\"za\",\"chosen\":\"bcde\",\"rejected\":\"fg\"}\n",
    )
    .unwrap();
    let dpo_auto_out = tmp.join("dpo_auto");
    let dpo_auto_tel = tmp.join("dpo_auto.jsonl");
    run_bin(&[
        "dpo-train",
        "--autotune",
        "--mem-budget", "2G",
        "--steps", "2",
        "--accum", "1",
        "--lr", "5e-4",
        "--rank", "2",
        "--alpha", "4",
        "--dropout", "0.1",
        "--seed", "42",
        "--raw",
        "--data", dpo_data.to_str().unwrap(),
        "--save-trainer-state",
        "--telemetry-jsonl", dpo_auto_tel.to_str().unwrap(),
        "--out", dpo_auto_out.to_str().unwrap(),
        model_s,
    ]);
    let dpo_state = peek_trainer_state(&dpo_auto_out, true).unwrap();
    let (dpo_auto_src, dpo_auto_steps) = parse_step_loss_and_gn_bits(&dpo_auto_tel);
    assert_eq!(dpo_auto_src.as_deref(), Some("calibrated"));
    assert_eq!(dpo_auto_steps.len(), 2);
    let dpo_win_mask = match &dpo_state.train_plan {
        Some(SavedTrainPlan::Mask { ckpt_mask }) => ckpt_mask.clone(),
        other => panic!("expected SavedTrainPlan::Mask from dpo --autotune, got {other:?}"),
    };
    let dpo_ckpt_k = dpo_win_mask.iter().filter(|&&b| b).count();

    let dpo_static_out = tmp.join("dpo_static");
    let dpo_static_tel = tmp.join("dpo_static.jsonl");
    let dpo_b_s = dpo_state.batch.to_string();
    let dpo_k_s = dpo_ckpt_k.to_string();
    run_bin(&[
        "dpo-train",
        "--no-autotune",
        "--batch", &dpo_b_s,
        "--checkpoint-layers", &dpo_k_s,
        "--steps", "2",
        "--accum", "1",
        "--lr", "5e-4",
        "--rank", "2",
        "--alpha", "4",
        "--dropout", "0.1",
        "--seed", "42",
        "--raw",
        "--data", dpo_data.to_str().unwrap(),
        "--save-trainer-state",
        "--telemetry-jsonl", dpo_static_tel.to_str().unwrap(),
        "--out", dpo_static_out.to_str().unwrap(),
        model_s,
    ]);
    let dpo_static_state = peek_trainer_state(&dpo_static_out, true).unwrap();
    let (dpo_static_src, dpo_static_steps) = parse_step_loss_and_gn_bits(&dpo_static_tel);
    assert_eq!(dpo_static_src, None);
    assert_eq!(dpo_state.train_plan, dpo_static_state.train_plan);
    assert_eq!(dpo_auto_steps, dpo_static_steps, "DPO --autotune vs static step loss/grad_norm 0-ULP");
    assert_eq!(
        load_safetensor_bits(&dpo_auto_out.join("adapter_model.safetensors")),
        load_safetensor_bits(&dpo_static_out.join("adapter_model.safetensors")),
        "DPO --autotune vs static adapter 0-ULP"
    );
    assert_eq!(
        load_safetensor_bits(&dpo_auto_out.join(OPTIMIZER_STATE_FILE)),
        load_safetensor_bits(&dpo_static_out.join(OPTIMIZER_STATE_FILE)),
        "DPO --autotune vs static AdamW 0-ULP"
    );
}
