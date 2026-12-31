use super::{
    ModelKind, TmpPath, alloc_guard, build_model, make_examples, run_steps, write_disk_model,
};
use reference::ops;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SaveReason, TrainerCheckpointMeta, in_memory_model_sha256,
    peek_trainer_state, peek_trainer_state_metadata,
};
use rustymetal::lora::{
    DpoMemoryMode, EmaConfig, EmaMemoryFootprint, LoraAdapter, LoraConfig, LoraTrainer,
    OPTIMIZER_STATE_FILE, RiemannionMemory, ScheduleTrainShape, TRAINER_STATE_FILE, WEIGHTS_FILE,
    estimate_memory_for_schedule_with_optimizer,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind, RiemannionConfig};
use rustymetal::{Array, Device};
use std::fs;

fn install_nonzero(model: &mut rustymetal::nn::LlamaModel, wide: bool) {
    let mut cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        dropout: 0.125,
        seed: 31,
        ..LoraConfig::all_linear()
    };
    if wide {
        cfg.rank_pattern = vec![("o_proj".into(), 1), ("up_proj".into(), 3)];
    } else {
        cfg.target_modules = LoraConfig::parse_targets("q_proj").unwrap();
    }
    let mut adapter = LoraAdapter::new(model, cfg).unwrap();
    let mut params = adapter.params();
    for [a, b] in params.as_chunks_mut::<2>().0 {
        // A dyadic diagonal gives every configured rank a required pivot.
        for p in [a, b] {
            let cols = p.shape()[1];
            let mut data = vec![0.0; p.size()];
            for i in 0..p.shape()[0].min(cols) {
                data[i * (cols + 1)] = [0.125, -0.25, 0.5][i];
            }
            *p = Array::from_slice(&data, p.shape(), p.device()).unwrap();
        }
    }
    adapter.set_params(params).unwrap();
    adapter.install_into(model).unwrap();
}

fn metadata(
    model: &rustymetal::nn::LlamaModel,
    count: usize,
    accum: usize,
) -> (TrainerCheckpointMeta, ResumeExpectations) {
    let (base, tok) = in_memory_model_sha256(model).unwrap();
    let data = "4a".repeat(32);
    let mut expect = ResumeExpectations::new(base.clone(), tok.clone(), data.clone(), count);
    expect.allow_completed = true;
    (
        TrainerCheckpointMeta {
            base_model_sha256: base,
            tokenizer_sha256: tok,
            dataset_sha256: data,
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum,
            next_example_idx: 0,
            dataset_len: count,
            schedule: LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 2, 6).unwrap(),
            train_plan: None,
        },
        expect,
    )
}

fn sidecar_bytes(dir: &std::path::Path, model: &rustymetal::nn::LlamaModel) -> Vec<u8> {
    let bytes = fs::read(dir.join(OPTIMIZER_STATE_FILE)).unwrap();
    let h = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = rustymetal::json::parse_bytes(&bytes[8..8 + h]).unwrap();
    let meta = header.get("__metadata__").unwrap().as_object().unwrap();
    assert_eq!(meta.len(), 6);
    assert_eq!(
        header
            .get("__metadata__")
            .unwrap()
            .get("optimizer_kind")
            .unwrap()
            .as_str(),
        Some("riemannion")
    );
    assert!(
        header
            .as_object()
            .unwrap()
            .iter()
            .all(|(k, _)| k == "__metadata__" || k.starts_with("m."))
    );
    assert_eq!(
        bytes.len(),
        8 + h
            + 4 * model
                .adapter
                .as_ref()
                .unwrap()
                .params()
                .iter()
                .map(Array::size)
                .sum::<usize>()
    );
    bytes
}

#[test]
fn riemannion_sft_and_dpo_fork_resume() {
    let _guard = alloc_guard();
    for dev in [Device::Cpu, Device::Gpu] {
        let temp = TmpPath::dir("riemannion", "fork");
        let cfg = RiemannionConfig {
            weight_decay: 0.125,
            grad_clip: Some(0.25),
        };
        let ema = EmaConfig::new(0.5, 2).unwrap();
        let mut m = build_model(ModelKind::UntiedBf16, dev, 52);
        install_nonzero(&mut m, false);
        let (mut meta, expect) = metadata(&m, 3, 2);
        let mut trainer = LoraTrainer::new_riemannion(&m, meta.schedule.max_lr, cfg)
            .unwrap()
            .with_ema(&m, ema)
            .unwrap();
        let examples = make_examples(3);
        let mut next = 0;
        let mut losses = Vec::new();
        for start in [0, 2, 4] {
            losses.extend(run_steps(
                &mut m,
                &mut trainer,
                meta.schedule,
                &examples,
                1,
                2,
                0,
                start,
                start + 2,
                &mut next,
            ));
            meta.next_example_idx = next;
            trainer
                .save_checkpoint_with_reason(
                    temp.join(format!("lora-{}", start + 2)),
                    &m,
                    &meta,
                    Some(SaveReason::PeriodicStep),
                )
                .unwrap();
        }
        let lora_full = sidecar_bytes(&temp.join("lora-6"), &m);
        let mut m = build_model(ModelKind::UntiedBf16, dev, 52);
        let mut loaded =
            LoraTrainer::from_checkpoint(temp.join("lora-2"), &mut m, &expect).unwrap();
        for start in [2, 4] {
            let actual = run_steps(
                &mut m,
                &mut loaded.trainer,
                loaded.schedule,
                &examples,
                1,
                2,
                0,
                start,
                start + 2,
                &mut loaded.next_example_idx,
            );
            assert_eq!(actual, &losses[start..start + 2]);
            meta.next_example_idx = loaded.next_example_idx;
            let fork = temp.join(format!("lora-fork-{start}"));
            loaded.trainer.save_checkpoint(fork, &m, &meta).unwrap();
            loaded = LoraTrainer::from_checkpoint(
                temp.join(format!("lora-fork-{start}")),
                &mut m,
                &expect,
            )
            .unwrap();
        }
        assert_eq!(lora_full, sidecar_bytes(&temp.join("lora-fork-4"), &m));
        assert_eq!(
            fs::read(temp.join("lora-6").join(WEIGHTS_FILE)).unwrap(),
            fs::read(temp.join("lora-fork-4").join(WEIGHTS_FILE)).unwrap()
        );

        let dpo = DpoConfig::dpo(0.125);
        let mut m = build_model(ModelKind::UntiedBf16, dev, 52);
        install_nonzero(&mut m, false);
        let mut trainer = DpoTrainer::new_riemannion(&m, dpo, meta.schedule.max_lr, cfg)
            .unwrap()
            .with_ema(&m, ema)
            .unwrap();
        let pair = |a| PreferencePair::new(2, vec![a, 2, 3, 4], vec![a, 2, 5, 6]).unwrap();
        let batches = [1, 7, 8].map(|a| PreferenceBatch::new(vec![pair(a)], 0).unwrap());
        let dpo_step =
            |s: usize, trainer: &mut DpoTrainer, model: &mut rustymetal::nn::LlamaModel| {
                trainer.set_lr(meta.schedule.lr_at(s));
                trainer
                    .step_accum(
                        model,
                        &[
                            batches[(2 * s) % 3].clone(),
                            batches[(2 * s + 1) % 3].clone(),
                        ],
                    )
                    .unwrap()
                    .loss
                    .to_bits()
            };
        let mut full = Vec::new();
        for s in 0..6 {
            full.push(dpo_step(s, &mut trainer, &mut m));
            if (s + 1) % 2 == 0 {
                meta.next_example_idx = 2 * (s + 1);
                trainer
                    .save_checkpoint_with_reason(
                        temp.join(format!("dpo-{}", s + 1)),
                        &m,
                        &meta,
                        Some(SaveReason::CooperativeYield),
                    )
                    .unwrap();
            }
        }
        let dpo_full = sidecar_bytes(&temp.join("dpo-6"), &m);
        let mut m = build_model(ModelKind::UntiedBf16, dev, 52);
        let mut loaded =
            DpoTrainer::from_checkpoint(temp.join("dpo-2"), &mut m, dpo, &expect).unwrap();
        for start in [2, 4] {
            for (s, &loss) in full.iter().enumerate().skip(start).take(2) {
                assert_eq!(dpo_step(s, &mut loaded.trainer, &mut m), loss);
            }
            meta.next_example_idx = 2 * (start + 2);
            let fork = temp.join(format!("dpo-fork-{start}"));
            loaded.trainer.save_checkpoint(&fork, &m, &meta).unwrap();
            loaded = DpoTrainer::from_checkpoint(fork, &mut m, dpo, &expect).unwrap();
        }
        assert_eq!(dpo_full, sidecar_bytes(&temp.join("dpo-fork-4"), &m));
        assert_eq!(
            fs::read(temp.join("dpo-6").join(WEIGHTS_FILE)).unwrap(),
            fs::read(temp.join("dpo-fork-4").join(WEIGHTS_FILE)).unwrap()
        );
    }
}

#[test]
fn riemannion_manifest_binding_precedes_sidecars_and_install() {
    let _guard = alloc_guard();
    let root = TmpPath::dir("riemannion", "binding");
    for ema in [false, true] {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 52);
        install_nonzero(&mut m, false);
        let (meta, expect) = metadata(&m, 3, 1);
        let mut a = LoraTrainer::new(&m, 0.001, 0.0).unwrap();
        let mut r = LoraTrainer::new_riemannion(&m, 0.001, RiemannionConfig::default()).unwrap();
        if ema {
            a.enable_ema(&m, EmaConfig::new(0.5, 1).unwrap()).unwrap();
            r.enable_ema(&m, EmaConfig::new(0.5, 1).unwrap()).unwrap();
        }
        let adir = root.join("adamw");
        let rdir = root.join("riemannion");
        a.save_checkpoint(&adir, &m, &meta).unwrap();
        r.save_checkpoint(&rdir, &m, &meta).unwrap();
        let manifest = |dir: &std::path::Path| {
            rustymetal::json::parse_bytes(&fs::read(dir.join(TRAINER_STATE_FILE)).unwrap()).unwrap()
        };
        let adamw = manifest(&adir);
        let riemannion = manifest(&rdir);
        let a_block = adamw.get("adamw").unwrap().clone();
        let r_block = riemannion.get("riemannion").unwrap().clone();
        for (dir, kind, other) in [
            (&adir, "adamw", "riemannion"),
            (&rdir, "riemannion", "adamw"),
        ] {
            let file = dir.join(TRAINER_STATE_FILE);
            let text = fs::read_to_string(&file).unwrap();
            let old = format!("\"optimizer_kind\": \"{kind}\"");
            let swapped = text.replace(&old, &format!("\"optimizer_kind\": \"{other}\""));
            fs::write(dir.join(OPTIMIZER_STATE_FILE), b"unreadable sidecar").unwrap();
            fs::write(&file, &swapped).unwrap();
            let mut fresh = build_model(ModelKind::UntiedBf16, Device::Cpu, 52);
            for e in [
                peek_trainer_state(dir, false).unwrap_err(),
                peek_trainer_state_metadata(dir).unwrap_err(),
                LoraTrainer::from_checkpoint(dir, &mut fresh, &expect)
                    .err()
                    .unwrap(),
            ] {
                assert!(
                    e.to_string()
                        .contains("trainer_state.json: checkpoint_id mismatch"),
                    "{e}"
                );
            }
            assert!(fresh.adapter.is_none());
            let state = rustymetal::json::parse(&swapped).unwrap();
            assert!(
                rustymetal::lora::checkpoint::TrainerState::from_json(&state)
                    .unwrap_err()
                    .to_string()
                    .contains("does not match present optimizer block")
            );
            let rustymetal::json::Json::Object(raw) = state else {
                unreachable!()
            };
            use rustymetal::json::Json;
            let payload = |new_adam: Json, new_riemannion: Option<Json>| {
                let mut fields: Vec<_> = raw
                    .iter()
                    .filter(|(k, _)| k != "adamw" && k != "riemannion")
                    .cloned()
                    .collect();
                fields.push(("adamw".into(), new_adam));
                if let Some(r) = new_riemannion {
                    fields.push(("riemannion".into(), r));
                }
                Json::Object(fields).to_json()
            };
            let full_flip = if other == "adamw" {
                payload(a_block.clone(), None)
            } else {
                payload(Json::Null, Some(r_block.clone()))
            };
            for (mutant, error) in [
                (full_flip, "checkpoint_id mismatch"),
                (
                    payload(a_block.clone(), Some(r_block.clone())),
                    "expected exactly one optimizer block",
                ),
                (
                    payload(Json::Null, None),
                    "expected exactly one optimizer block",
                ),
                (
                    payload(a_block.clone(), Some(Json::Null)),
                    "riemannion must be an object",
                ),
                (
                    swapped.replace(
                        raw.iter()
                            .find(|(k, _)| k == "checkpoint_id")
                            .unwrap()
                            .1
                            .as_str()
                            .unwrap(),
                        &"0".repeat(64),
                    ),
                    "does not match present optimizer block",
                ),
            ] {
                fs::write(&file, mutant).unwrap();
                let e = peek_trainer_state_metadata(dir).unwrap_err();
                assert!(e.to_string().contains(error), "{e}");
            }
            if kind == "riemannion" {
                let malformed = text.replace("\"ns_steps\":5", "\"ns_steps\":5,\"eps_bits\":0");
                assert_ne!(malformed, text);
                fs::write(&file, malformed).unwrap();
                assert!(
                    peek_trainer_state_metadata(dir)
                        .unwrap_err()
                        .to_string()
                        .contains("riemannion.eps_bits")
                );
            }
        }
    }
}

#[test]
fn riemannion_loaded_and_detached_memory_match_measured_optimizer_peak() {
    let _guard = alloc_guard();
    let tmp = TmpPath::dir("riemannion", "memory");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 52);
    for clip in [None, Some(0.25)] {
        for use_ema in [false, true] {
            let mut m = rustymetal::nn::LlamaModel::load(&model_dir, Device::Gpu).unwrap();
            install_nonzero(&mut m, true);
            let (meta, _) = metadata(&m, 3, 1);
            let ad = m.adapter.as_ref().unwrap();
            let p = ad.params();
            let baseline = rustymetal::alloc::live_bytes();
            let mut trainer = LoraTrainer::new_riemannion(
                &m,
                meta.schedule.max_lr,
                RiemannionConfig {
                    weight_decay: 0.0,
                    grad_clip: clip,
                },
            )
            .unwrap();
            if use_ema {
                trainer
                    .enable_ema(&m, EmaConfig::new(0.5, 1).unwrap())
                    .unwrap();
            }
            let r = RiemannionMemory::for_optimizer(trainer.optimizer())
                .unwrap()
                .unwrap();
            let page = 16384;
            let buffer_bytes: usize = p.iter().map(|p| (p.size() * 4).div_ceil(page) * page).sum();
            assert_eq!(
                rustymetal::alloc::live_bytes() - baseline,
                (buffer_bytes * if use_ema { 2 } else { 1 }) as isize
            );
            let ema = use_ema.then(|| EmaMemoryFootprint::from_adapter(ad, false));
            let schedule = rustymetal::nn::TrainingCheckpointSchedule::Interval(0);
            let est = estimate_memory_for_schedule_with_optimizer(
                &m,
                &ad.config,
                &schedule,
                ScheduleTrainShape {
                    seq_len: 8,
                    batch: 1,
                    dpo: DpoMemoryMode::None,
                },
                ema,
                Some(r),
            )
            .unwrap();
            let dst = tmp.join("memory");
            trainer.save_checkpoint(&dst, &m, &meta).unwrap();
            let state = peek_trainer_state_metadata(&dst).unwrap();
            let detached = rustymetal::lora::train_probe::detached_resume_need(
                &model_dir,
                false,
                &state,
                0,
                false,
                false,
                (8, 8),
            )
            .unwrap();
            assert_eq!(
                detached.trainable_state_bytes,
                est.to_preflight_need().trainable_state_bytes
            );
            assert_eq!(
                est.master_and_optim_bytes,
                r.elements * if use_ema { 12 } else { 8 }
            );
            let total = est.total_peak_bytes();
            let facts = |limit| rustymetal::preflight::Facts {
                wired_limit_bytes: Some(limit),
                ..Default::default()
            };
            assert_ne!(
                rustymetal::preflight::assess(&est.to_preflight_need(), &facts(total)).level,
                rustymetal::preflight::Level::Refuse
            );
            assert_eq!(
                rustymetal::preflight::assess(&est.to_preflight_need(), &facts(total - 1)).level,
                rustymetal::preflight::Level::Refuse
            );
            let budget = (total * 100).div_ceil(94);
            let init_budget = |bytes| {
                rustymetal::lora::train_probe::budget::ProbeBudget::initialize(
                    "lora-train",
                    &facts(u64::MAX),
                    Default::default(),
                    Some(bytes),
                )
                .unwrap()
            };
            assert!(init_budget(budget).projection_admissible(total));
            assert!(!init_budget(budget - 1).projection_admissible(total));
            let mut opt = trainer.riemannion().unwrap().clone();
            let gs: Vec<_> = p
                .iter()
                .map(|p| {
                    Array::from_slice(&vec![ops::div(1.0, 128.0); p.size()], p.shape(), p.device())
                        .unwrap()
                })
                .collect();
            let live = rustymetal::alloc::live_bytes();
            rustymetal::alloc::reset_peak();
            let next = opt.step_pairs(&p, &gs).unwrap();
            let peak = (rustymetal::alloc::peak_bytes() - live) as u64;
            let workspace_capacity = r.staging_and_workspace_bytes + r.workspace_padding_bytes();
            assert!(
                peak <= workspace_capacity,
                "peak {peak} > {workspace_capacity}"
            );
            drop(next);
        }
    }
}

#[test]
fn riemannion_cli_warm_start_and_inherited_split_resume() {
    let _guard = alloc_guard();
    let root = TmpPath::dir("riemannion", "workflow");
    let model_dir = root.join("model");
    write_disk_model(&model_dir, 52);
    let mut model = rustymetal::nn::LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    install_nonzero(&mut model, false);
    let init = root.join("init");
    model.adapter.as_ref().unwrap().save(&init).unwrap();
    let singular = root.join("singular");
    LoraAdapter::new(&model, model.adapter.as_ref().unwrap().config.clone())
        .unwrap()
        .save(&singular)
        .unwrap();
    #[cfg(unix)]
    for file in [model_dir.join("config.json"), init.join("adapter_config.json"), init.join(WEIGHTS_FILE)] {
        let blob = file.with_extension("blob");
        fs::rename(&file, &blob).unwrap();
        std::os::unix::fs::symlink(blob.file_name().unwrap(), file).unwrap();
    }
    let plain_dpo = r#"{"prompt":"abc","chosen":"def","rejected":"xyz"}
{"prompt":"ghi","chosen":"jkl","rejected":"tuv"}
"#;
    let weighted = r#"{"prompt":"abc","chosen":"def","rejected":"xyz","chosen_weights":[1,0,1],"rejected_weights":[1,0,1]}
{"prompt":"ghi","chosen":"jkl","rejected":"tuv","chosen_weights":[0,1,1],"rejected_weights":[1,1,0]}
"#;
    for (cmd, route, rows, fresh_flags) in [
        (
            "lora-train", "sft",
            "{\"prompt\":\"abc\",\"response\":\"def\"}\n{\"prompt\":\"ghi\",\"response\":\"jkl\"}\n",
            &[][..],
        ),
        ("dpo-train", "orpo", plain_dpo, &[][..]),
        ("dpo-train", "apo-down", plain_dpo, &["--loss=apo-down", "--allow-base-ref", "--no-ref-cache"][..]),
        ("dpo-train", "token-weighted", weighted, &["--loss=token-weighted"][..]),
    ] {
        let data = root.join(format!("{route}.jsonl"));
        fs::write(&data, rows).unwrap();
        let full = root.join(format!("{route}-full"));
        let fork = root.join(format!("{route}-fork"));
        let run = |args: &[&str], out: &std::path::Path, code| {
            let mut process = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"));
            process.args([
                cmd,
                model_dir.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                "--raw",
                "--cpu",
                "--skip-preflight",
                "--data",
                data.to_str().unwrap(),
                "--save-trainer-state",
            ]);
            if route == "orpo" {
                process.arg("--loss=orpo");
            }
            let result = process.args(args).output().unwrap();
            let stderr = String::from_utf8(result.stderr).unwrap();
            assert_eq!(result.status.code(), Some(code), "{cmd} {args:?}: {stderr}");
            stderr
        };
        let args = [
            "--optimizer",
            "riemannion",
            "--init-adapter",
            init.to_str().unwrap(),
            "--steps",
            "6",
            "--accum",
            "2",
            "--lr-schedule",
            "cosine",
            "--ema-decay",
            "0.5",
        ];
        let args = [&args[..], fresh_flags].concat();
        run(&args, &full, 0);
        run(
            &[&args[..], &["--max-steps-this-run", "2"]].concat(),
            &fork,
            0,
        );
        if matches!(route, "apo-down" | "token-weighted") {
            let refused = root.join("refused");
            let rejected = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
                .args(["lora-train", "--resume", fork.to_str().unwrap(), "--out",
                    refused.to_str().unwrap(), root.join("missing-model").to_str().unwrap()])
                .output().unwrap();
            assert_eq!(rejected.status.code(), Some(2));
            assert_eq!(
                rejected.stderr,
                b"lora-train: --resume does not support checkpoints with a preference_objective\n",
            );
            assert!(!refused.exists());

            let mut state = peek_trainer_state_metadata(&fork).unwrap();
            assert!(state.preference_objective.take().is_some());
            assert!(state.riemannion.is_some() && state.ema.is_some());
            let manifest = fork.join(TRAINER_STATE_FILE);
            let valid = fs::read(&manifest).unwrap();
            fs::write(&manifest, state.to_json()).unwrap();
            let err = run(&["--resume", fork.to_str().unwrap()], &root.join("refused"), 2);
            assert_eq!(err, "dpo-train: preference objective does not match the saved training state\n");
            fs::write(manifest, valid).unwrap();
        }
        for _ in 0..2 {
            run(
                &[
                    "--resume",
                    fork.to_str().unwrap(),
                    "--max-steps-this-run",
                    "2",
                ],
                &fork,
                0,
            );
        }
        for filename in [
            WEIGHTS_FILE,
            OPTIMIZER_STATE_FILE,
            TRAINER_STATE_FILE,
            "ema_state.safetensors",
        ] {
            assert_eq!(
                fs::read(full.join(filename)).unwrap(),
                fs::read(fork.join(filename)).unwrap(),
                "{cmd}: {filename}"
            );
        }
        let singular_args = [
            "--optimizer=riemannion",
            "--init-adapter",
            singular.to_str().unwrap(),
        ];
        let err = run(
            &[&singular_args[..], fresh_flags].concat(),
            &root.join("refused"),
            2,
        );
        assert_eq!(
            err,
            format!("{cmd}: riemannion requires full-rank LoRA factors\n")
        );
    }
}

#[test]
fn riemannion_failed_updates_leave_momentum_factors_counters_and_pending_intact() {
    let _guard = alloc_guard();
    let mut model = build_model(ModelKind::UntiedBf16, Device::Cpu, 52);
    install_nonzero(&mut model, false);
    let mut lora = LoraTrainer::new_riemannion(&model, 0.001, RiemannionConfig::default()).unwrap();
    let batch = super::Batch::new(make_examples(1), 0).unwrap();
    let snapshot = |model: &rustymetal::nn::LlamaModel,
                    opt: &rustymetal::optim::TrainerOptimizer| {
        let params = model.adapter.as_ref().unwrap().params();
        params
            .iter()
            .chain(opt.momentum())
            .map(|a| a.to_bits().unwrap())
            .collect::<Vec<_>>()
    };
    let old = snapshot(&model, lora.optimizer());
    lora.set_lr(f32::NAN);
    assert!(
        matches!(lora.step_batch(&mut model, &batch), Err(rustymetal::Error::Internal(s)) if s == "riemannion step refused: non-finite input or intermediate")
    );
    lora.accumulate(&model, &batch).unwrap();
    let pending = lora.pending();
    assert!(lora.apply(&mut model).is_err());
    assert_eq!(pending, lora.pending());
    assert_eq!(old, snapshot(&model, lora.optimizer()));
    assert_eq!((lora.optimizer().steps(), lora.dropout_step()), (0, 0));
    lora.set_lr(0.001);
    lora.apply(&mut model).unwrap();

    let mut dpo = DpoTrainer::new_riemannion(
        &model,
        DpoConfig::dpo(0.125),
        0.001,
        RiemannionConfig::default(),
    )
    .unwrap();
    let pair = PreferencePair::new(2, vec![1, 2, 3, 4], vec![1, 2, 5, 6]).unwrap();
    let batch = PreferenceBatch::new(vec![pair], 0).unwrap();
    let old = snapshot(&model, dpo.optimizer());
    dpo.set_lr(f32::INFINITY);
    assert!(dpo.step_batch(&mut model, &batch).is_err());
    dpo.accumulate(&mut model, &batch).unwrap();
    assert!(dpo.apply(&mut model).is_err());
    assert_eq!(old, snapshot(&model, dpo.optimizer()));
    assert_eq!((dpo.optimizer().steps(), dpo.dropout_step()), (0, 0));
    dpo.set_lr(0.001);
    dpo.apply(&mut model).unwrap();
}

#[test]
fn riemannion_accepts_plain_pairs_on_moe_and_frozen_quantized_bases() {
    let _guard = alloc_guard();
    for kind in [ModelKind::MoeBf16, ModelKind::Mlx4, ModelKind::GgufQ8] {
        let mut model = build_model(kind, Device::Cpu, 52);
        install_nonzero(&mut model, false);
        let mut tr =
            LoraTrainer::new_riemannion(&model, 1e-3, RiemannionConfig::default()).unwrap();
        let batch = super::Batch::new(make_examples(1), 0).unwrap();
        assert!(
            tr.step_batch(&mut model, &batch).unwrap().loss.is_finite(),
            "{kind:?}"
        );
    }
}

#[test]
fn riemannion_tall_projection_workspace_peak() {
    let _guard = alloc_guard();
    let (r, input, out) = (2, 512, 4096);
    assert_eq!(out, 8 * input);
    assert!(r * out * 4 > kernels::metal::PAGE_SIZE);
    for device in [Device::Cpu, Device::Gpu] {
        let make = |rows, cols, fill| {
            let mut values = vec![fill; rows * cols];
            if fill == 0.0 {
                for i in 0..r {
                    values[i * (cols + 1)] = 1.0;
                }
            }
            Array::from_slice(&values, &[rows, cols], device).unwrap()
        };
        let params = [make(r, input, 0.0), make(out, r, 0.0)];
        let grads = [make(r, input, 0.03125), make(out, r, -0.015625)];
        let mut opt = rustymetal::optim::Riemannion::new(&params, 0.03125, Default::default()).unwrap();
        let state = RiemannionMemory::from_shapes(params.iter().map(Array::shape), false).unwrap();
        let limit = state.staging_and_workspace_bytes + state.workspace_padding_bytes();
        let live = rustymetal::alloc::live_bytes();
        rustymetal::alloc::reset_peak();
        let _next = opt.step_pairs(&params, &grads).unwrap();
        let peak = (rustymetal::alloc::peak_bytes() - live) as u64;
        assert!(peak <= limit, "{device:?}: peak {peak} > {limit}");
    }
}

#[path = "riemannion_probe.rs"]
mod probe;
