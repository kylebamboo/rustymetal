use crate::finetune::{DenseKind, TOKENS, build_dense, logits, tmp_dir};
use rustymetal::finetune::{FullTrainConfig, FullTrainer, estimate_memory};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TRAINER_STATE_FORMAT, TrainerCheckpointMeta, in_memory_model_sha256, peek_trainer_state,
    save_trainer_checkpoint_with_precommit_hook,
};
use rustymetal::lora::{
    CONFIG_FILE, LoraAdapter, LoraConfig, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{AdamW, LrSchedule, LrScheduleKind, grad_norm, sgd};
use rustymetal::{Array, Device, Dtype, Error, safetensors};
use std::{fs, path::Path};

fn save_fixture(dir: &Path) -> (LlamaModel, LoraTrainer, TrainerCheckpointMeta, ResumeExpectations) {
    let mut model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let (base, tokenizer) = in_memory_model_sha256(&model).unwrap();
    let dataset = "a".repeat(64);
    let expect = ResumeExpectations::new(base.clone(), tokenizer.clone(), dataset.clone(), 1);
    let meta = TrainerCheckpointMeta {
        base_model_sha256: base,
        tokenizer_sha256: tokenizer,
        dataset_sha256: dataset,
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: 0,
        dataset_len: 1,
        schedule: LrSchedule::new(LrScheduleKind::Constant, 0.001, 0.0, 0, 2).unwrap(),
        train_plan: None,
    };
    LoraAdapter::new(
        &model,
        LoraConfig {
            r: 2,
            alpha: 4.0,
            ..LoraConfig::all_linear()
        },
    )
    .unwrap()
    .install_into(&mut model)
    .unwrap();
    let trainer = LoraTrainer::new(&model, meta.schedule.max_lr, 0.0).unwrap();
    trainer.save_checkpoint(dir, &model, &meta).unwrap();
    (model, trainer, meta, expect)
}

fn assert_format_error<T>(result: rustymetal::Result<T>, reason: &str) {
    match result {
        Err(Error::Format(message)) => assert!(message.contains(reason), "expected {reason:?}, got {message:?}"),
        Err(error) => panic!("expected format error for {reason:?}, got {error}"),
        Ok(_) => panic!("unexpected success for {reason:?}"),
    }
}

#[test]
fn resume_rejects_bad_checkpoint_identity_and_keeps_model_unchanged() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("resume-identity");
    let dir = root.join("checkpoint");
    let (_, _, meta, expect) = save_fixture(&dir);
    let path = dir.join(TRAINER_STATE_FILE);
    let good = fs::read_to_string(&path).unwrap();
    let cases = [
        (
            "wrong format",
            good.replace(TRAINER_STATE_FORMAT, "wrong-state"),
            "unsupported format",
        ),
        (
            "wrong version",
            good.replace("\"version\": 1", "\"version\": 2"),
            "unsupported version",
        ),
        ("missing key", good.replace("  \"version\": 1,\n", ""), "missing"),
        ("extra key", good.replacen('{', "{\"unexpected\":0,", 1), "unknown"),
    ];
    let mut model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let baseline = logits(&model, &TOKENS);
    for (label, corrupt, reason) in cases {
        assert_ne!(corrupt, good, "{label}: fixture mutation had no effect");
        fs::write(&path, &corrupt).unwrap();
        assert_format_error(LoraTrainer::from_checkpoint(&dir, &mut model, &expect), reason);
        assert_eq!(fs::read_to_string(&path).unwrap(), corrupt, "{label}");
        assert!(model.adapter.is_none(), "{label}");
    }

    fs::write(&path, &good.as_bytes()[..good.len() / 2]).unwrap();
    assert_format_error(
        LoraTrainer::from_checkpoint(&dir, &mut model, &expect),
        "JSON error at byte",
    );
    assert!(model.adapter.is_none());

    fs::write(&path, &good).unwrap();
    let mut drifted = expect.clone();
    drifted.max_lr = Some(0.0);
    assert!(matches!(
        LoraTrainer::from_checkpoint(&dir, &mut model, &drifted),
        Err(Error::InvalidArgument(message)) if message.contains("lr_schedule.max_lr mismatch")
    ));
    assert!(model.adapter.is_none());
    assert_eq!(logits(&model, &TOKENS), baseline);

    let resumed = LoraTrainer::from_checkpoint(&dir, &mut model, &expect).unwrap();
    assert_eq!(resumed.trainer.adamw().unwrap().steps(), 0);
    assert_eq!(resumed.schedule, meta.schedule);
}

#[test]
fn checkpoint_refuses_symlink_and_failed_staging_preserves_every_published_file() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("resume-publish");
    let dir = root.join("checkpoint");
    let (model, trainer, meta, _) = save_fixture(&dir);
    let files = [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE];
    let snapshot = || files.map(|file| fs::read(dir.join(file)).unwrap());
    let good = snapshot();

    let mut changed_meta = meta.clone();
    changed_meta.schedule.total_steps += 1;
    let refused = save_trainer_checkpoint_with_precommit_hook(&dir, &model, &trainer, &changed_meta, |_| {
        Err(Error::Io("injected pre-publication failure".into()))
    });
    assert!(matches!(refused, Err(Error::Io(message)) if message == "injected pre-publication failure"));
    assert_eq!(snapshot(), good);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), files.len());

    #[cfg(unix)]
    {
        let state = dir.join(TRAINER_STATE_FILE);
        let outside = root.join("outside.json");
        fs::rename(&state, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &state).unwrap();
        assert!(matches!(
            peek_trainer_state(&dir, false),
            Err(Error::InvalidArgument(message)) if message.contains("symlink")
        ));
        assert!(trainer.save_checkpoint(&dir, &model, &meta).is_err());
        assert!(fs::symlink_metadata(&state).unwrap().is_symlink());
        assert_eq!(snapshot(), good);
    }
    assert_eq!(trainer.adamw().unwrap().steps(), 0);
}

#[test]
fn checkpoint_refuses_to_replace_resumable_state_with_an_invalid_beta() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("checkpoint-invalid-beta");
    let dir = root.join("checkpoint");
    let absent = root.join("absent");
    let (mut model, mut trainer, meta, expect) = save_fixture(&dir);
    let files = [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE];
    let snapshot = || files.map(|file| fs::read(dir.join(file)).unwrap());
    let before = snapshot();
    let assert_resumable = || {
        let mut fresh = build_dense(DenseKind::TiedF32, Device::Cpu);
        let resumed = LoraTrainer::from_checkpoint(&dir, &mut fresh, &expect).unwrap();
        assert_eq!(resumed.trainer.adamw().unwrap().steps(), 0);
        assert_eq!(resumed.schedule, meta.schedule);
    };
    let assert_refused = |model: &LlamaModel, trainer: &LoraTrainer, meta: &TrainerCheckpointMeta, reason: &str| {
        for path in [&dir, &absent] {
            let result = trainer.save_checkpoint(path, model, meta);
            assert!(matches!(&result, Err(Error::InvalidArgument(message)) if message == reason), "{result:?}");
        }
        assert!(!absent.exists());
        assert_eq!(snapshot(), before);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), files.len());
    };
    assert_resumable();

    let valid = trainer.adamw().unwrap().clone();
    let mut invalid = [valid.clone(), valid.clone(), valid.clone(), valid.clone(), valid.clone()];
    invalid[0].b1 = 1.0;
    invalid[1].b2 = 1.0;
    invalid[2].eps = 0.0;
    invalid[3].weight_decay = -1.0;
    invalid[4].lr = f32::NAN;
    for (opt, reason) in invalid.into_iter().zip([
        "lora checkpoint: b1 1 must be finite and in [0, 1)",
        "lora checkpoint: b2 1 must be finite and in [0, 1)",
        "lora checkpoint: eps 0 must be finite and > 0",
        "lora checkpoint: weight_decay -1 must be finite and >= 0",
        "lora checkpoint: lr NaN must be finite and >= 0",
    ]) {
        *trainer.adamw_mut().unwrap() = opt;
        assert_refused(&model, &trainer, &meta, reason);
    }
    *trainer.adamw_mut().unwrap() = valid.clone();
    let mut bad_meta = meta.clone();
    bad_meta.schedule.max_lr = -1.0;
    assert_refused(&model, &trainer, &bad_meta, "max_lr -1 must be finite and >= 0");
    bad_meta.schedule.max_lr = 1.0;
    bad_meta.schedule.min_lr = 2.0;
    assert_refused(&model, &trainer, &bad_meta, "min_lr 2 must be finite and in [0, max_lr (1)]");

    let params = model.adapter.as_ref().unwrap().params();
    let mut bad_params = params.clone();
    bad_params[0] = Array::scalar(0.0, Device::Cpu).unwrap();
    *trainer.adamw_mut().unwrap() = AdamW::new(&bad_params, valid.lr, valid.weight_decay).unwrap();
    assert_refused(&model, &trainer, &meta, "lora checkpoint: optimizer moment shape does not match parameter 0");
    bad_params[0] = params[0].on(Device::Gpu);
    *trainer.adamw_mut().unwrap() = AdamW::new(&bad_params, valid.lr, valid.weight_decay).unwrap();
    assert_refused(&model, &trainer, &meta, "lora checkpoint: optimizer moment device does not match parameter 0");
    *trainer.adamw_mut().unwrap() = AdamW::new(&params[1..], valid.lr, valid.weight_decay).unwrap();
    assert_refused(&model, &trainer, &meta, "lora checkpoint: adapter params and optimizer moments mismatch");

    *trainer.adamw_mut().unwrap() = valid;
    model.adapter.as_mut().unwrap().config.alpha = f64::NAN;
    assert_refused(&model, &trainer, &meta, "lora_alpha NaN is not finite");
    assert_resumable();
}

#[test]
fn checkpoint_refuses_completed_steps_past_total_steps_and_allows_terminal_equality() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("checkpoint-step-bound");
    let dir = root.join("checkpoint");
    let absent = root.join("absent");
    let terminal_one = root.join("terminal-1");
    let terminal_two = root.join("terminal-2");
    let (mut model, mut trainer, mut meta, expect) = save_fixture(&dir);
    let initial_schedule = meta.schedule;
    let files = [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE];
    let snapshot = || files.map(|file| fs::read(dir.join(file)).unwrap());
    let before = snapshot();
    let assert_resumable = || {
        let mut fresh = build_dense(DenseKind::TiedF32, Device::Cpu);
        let resumed = LoraTrainer::from_checkpoint(&dir, &mut fresh, &expect).unwrap();
        assert_eq!(resumed.trainer.adamw().unwrap().steps(), 0);
        assert_eq!(resumed.schedule, initial_schedule);
    };
    let mut mask = [true; TOKENS.len()];
    mask[0] = false;

    trainer.step(&mut model, &TOKENS, &mask).unwrap();
    assert_eq!(trainer.adamw().unwrap().steps(), 1);
    assert_eq!(trainer.dropout_step(), 1);
    meta.next_example_idx = meta.batch * meta.accum;

    let mut past_zero = meta.clone();
    past_zero.schedule.total_steps = 0;
    let expected_1_gt_0 = "lora checkpoint: completed_steps (1) > lr_schedule.total_steps (0)";
    for path in [&absent, &dir] {
        let result = trainer.save_checkpoint(path, &model, &past_zero);
        assert!(matches!(&result, Err(Error::InvalidArgument(msg)) if msg == expected_1_gt_0), "{result:?}");
    }
    #[cfg(unix)]
    {
        let sym_out = root.join("symlink-out");
        std::os::unix::fs::symlink(&dir, &sym_out).unwrap();
        let result = trainer.save_checkpoint(&sym_out, &model, &past_zero);
        assert!(matches!(&result, Err(Error::InvalidArgument(msg)) if msg == expected_1_gt_0), "{result:?}");
    }
    assert!(!absent.exists());
    assert_eq!(snapshot(), before);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), files.len());
    assert_resumable();

    let mut equal_one = meta.clone();
    equal_one.schedule.total_steps = 1;
    trainer.save_checkpoint(&terminal_one, &model, &equal_one).unwrap();
    let peek_one = peek_trainer_state(&terminal_one, true).unwrap();
    assert_eq!(peek_one.completed_steps, 1);
    assert_eq!(peek_one.lr_schedule.total_steps, 1);

    trainer.step(&mut model, &TOKENS, &mask).unwrap();
    assert_eq!(trainer.adamw().unwrap().steps(), 2);
    assert_eq!(trainer.dropout_step(), 2);
    meta.next_example_idx = 2 * meta.batch * meta.accum;

    let mut past_one = meta.clone();
    past_one.schedule.total_steps = 1;
    let expected_2_gt_1 = "lora checkpoint: completed_steps (2) > lr_schedule.total_steps (1)";
    for path in [&absent, &dir] {
        let result = trainer.save_checkpoint(path, &model, &past_one);
        assert!(matches!(&result, Err(Error::InvalidArgument(msg)) if msg == expected_2_gt_1), "{result:?}");
    }
    assert!(!absent.exists());
    assert_eq!(snapshot(), before);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), files.len());
    assert_resumable();

    trainer.save_checkpoint(&terminal_two, &model, &meta).unwrap();
    let peek_two = peek_trainer_state(&terminal_two, true).unwrap();
    assert_eq!(peek_two.completed_steps, 2);
    assert_eq!(peek_two.lr_schedule.total_steps, 2);
    assert!(matches!(
        peek_trainer_state(&terminal_two, false),
        Err(Error::InvalidArgument(msg)) if msg.contains("already completed 2/2 steps")
    ));
}

#[test]
fn resume_validates_optimizer_tensor_shape_dtype_and_values_before_install() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("resume-moments");
    let dir = root.join("checkpoint");
    let (_, _, _, expect) = save_fixture(&dir);
    let opt_path = dir.join(OPTIMIZER_STATE_FILE);
    let state_path = dir.join(TRAINER_STATE_FILE);
    let good_state = fs::read_to_string(&state_path).unwrap();
    let state = peek_trainer_state(&dir, false).unwrap();
    let opt = safetensors::SafeTensors::open(&opt_path, Device::Cpu).unwrap();
    let metadata = opt.metadata().to_vec();
    let tensors = opt.tensors().to_vec();
    let data: Vec<_> = tensors.iter().map(|t| opt.raw_bytes(&t.name).unwrap()).collect();
    drop(opt);

    let mut model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let baseline = logits(&model, &TOKENS);
    let first_m = format!("m.{}", state.params[0].name);
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let write_mutation = |bytes: &[u8]| {
        fs::write(&opt_path, bytes).unwrap();
        let digest = rustymetal::sha256::sha256_hex(bytes);
        let changed = good_state.replace(&state.optimizer_state_sha256, &digest);
        assert_ne!(changed, good_state);
        fs::write(&state_path, changed).unwrap();
    };

    write_mutation(&[0; 7]);
    assert_format_error(
        LoraTrainer::from_checkpoint(&dir, &mut model, &expect),
        "shorter than 8-byte",
    );
    assert!(model.adapter.is_none());

    for reason in ["expected F32", "has shape", "invalid NaN", "invalid inf"] {
        let target = tensors.iter().position(|t| t.name == first_m).unwrap();
        let mut altered_data = data[target].clone();
        let flat_shape = [altered_data.len() / 4];
        let mut altered: Vec<_> = tensors
            .iter()
            .zip(&data)
            .map(|(t, b)| (t.name.as_str(), t.dtype.as_str(), t.shape.as_slice(), b.as_slice()))
            .collect();
        match reason {
            "expected F32" => altered[target].1 = "I32",
            "has shape" => altered[target].2 = &flat_shape,
            _ => {
                let value = if reason == "invalid NaN" {
                    f32::NAN
                } else {
                    f32::INFINITY
                };
                altered_data[..4].copy_from_slice(&value.to_le_bytes());
                altered[target].3 = &altered_data;
            }
        }
        let bytes = safetensors::encode_raw_safetensors(&altered, &metadata).unwrap();
        write_mutation(&bytes);
        assert_format_error(LoraTrainer::from_checkpoint(&dir, &mut model, &expect), reason);
        assert!(model.adapter.is_none(), "{reason}");
        assert_eq!(fs::read(&opt_path).unwrap(), bytes, "{reason}");
    }
    assert_eq!(logits(&model, &TOKENS), baseline);
}

#[test]
fn adamw_restore_rejects_invalid_hyperparameters_and_moment_layouts() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let zeros = Array::from_slice(&[0.0, 0.0], &[2], Device::Cpu).unwrap();
    let restore =
        |m, v, [lr, b1, b2, eps, decay]: [f32; 5]| AdamW::from_state(0, m, v, lr, b1, b2, eps, decay, None, None);
    let valid = [0.0, 0.0, 0.0, 1e-8, 0.0];
    for (i, field, values) in [
        (0, "lr", [-1.0, f32::NAN, f32::INFINITY]),
        (1, "b1", [-1.0, 1.0, f32::NAN]),
        (2, "b2", [-1.0, 1.0, f32::INFINITY]),
        (3, "eps", [-1.0, 0.0, f32::NAN]),
        (4, "weight_decay", [-1.0, f32::NAN, f32::INFINITY]),
    ] {
        for value in values {
            let mut config = valid;
            config[i] = value;
            assert!(
                matches!(
                    restore(vec![zeros.clone()], vec![zeros.clone()], config),
                    Err(Error::InvalidArgument(message)) if message.starts_with(&format!("AdamW::from_state: {field} "))
                ),
                "{field} accepted {value}"
            );
        }
    }
    for (bad, reason) in [
        (vec![], "m length"),
        (vec![zeros.try_reshape(&[1, 2]).unwrap()], "shape mismatch"),
        (vec![zeros.try_astype(Dtype::BF16).unwrap()], "expected F32"),
    ] {
        assert!(
            matches!(restore(vec![zeros.clone()], bad, valid), Err(Error::InvalidArgument(message)) if message.contains(reason))
        );
    }
    assert_eq!(
        restore(vec![zeros.clone()], vec![zeros], valid).unwrap().lr.to_bits(),
        0
    );
}

#[test]
fn optimizer_rejects_bad_grad_shapes_and_overflowing_effective_rates_without_advancing() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let params = [Array::from_slice(&[1.0, -2.0], &[2], Device::Cpu).unwrap()];
    let grads = [Array::from_slice(&[3.0, 4.0], &[2], Device::Cpu).unwrap()];
    let mut opt = AdamW::new(&params, 0.0, 0.0).unwrap();
    let before: Vec<_> = opt.state().iter().map(|a| a.to_bits().unwrap()).collect();
    let bad_grads = [grads[0].try_reshape(&[1, 2]).unwrap()];
    for bad in [&[][..], bad_grads.as_slice()] {
        assert!(matches!(sgd(&params, bad, 0.0), Err(Error::InvalidArgument(_))));
        assert!(matches!(opt.step(&params, bad), Err(Error::InvalidArgument(_))));
    }
    opt.set_lr_mults(vec![2.0]).unwrap();
    opt.set_wd_mults(vec![2.0]).unwrap();
    for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
        opt.lr = invalid;
        assert!(matches!(opt.step(&params, &grads), Err(Error::InvalidArgument(message)) if message.contains("lr")));
        opt.lr = 0.0;
        opt.weight_decay = invalid;
        assert!(
            matches!(opt.step(&params, &grads), Err(Error::InvalidArgument(message)) if message.contains("weight_decay"))
        );
        opt.weight_decay = 0.0;
    }
    assert_eq!(opt.steps(), 0);
    assert_eq!(
        opt.state().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        before
    );
    assert_eq!(
        sgd(&params, &grads, 0.0).unwrap()[0].to_bits().unwrap(),
        params[0].to_bits().unwrap()
    );
    assert_eq!(
        opt.step(&params, &grads).unwrap()[0].to_bits().unwrap(),
        params[0].to_bits().unwrap()
    );
    assert_eq!(opt.steps(), 1);
}

#[test]
fn adamw_refuses_parameter_shape_changes_without_advancing_state() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let p = Array::from_slice(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
    let g = Array::from_slice(&[3.0, 4.0], &[2], Device::Cpu).unwrap();
    for count in [1, 2] {
        let mut params = vec![p.clone(); count];
        let mut grads = vec![g.clone(); count];
        let mut opt = AdamW::new(&params, 0.01, 0.0).unwrap();
        let steps = if count == 2 {
            rustymetal::eval(&opt.step(&params, &grads).unwrap().iter().collect::<Vec<_>>()).unwrap();
            1
        } else {
            0
        };
        let before: Vec<_> = opt.state().iter().map(|a| a.to_bits().unwrap()).collect();
        let k = count - 1;
        params[k] = p.try_reshape(&[2, 1]).unwrap();
        grads[k] = g.try_reshape(&[2, 1]).unwrap();
        let reason = format!("AdamW: parameter {k} shape [2, 1] does not match moment shape [2]");
        assert!(matches!(opt.step(&params, &grads), Err(Error::InvalidArgument(message)) if message == reason));
        assert_eq!(opt.steps(), steps);
        assert!(opt.state().iter().all(|a| a.shape() == [2]));
        assert_eq!(opt.state().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(), before);
    }
}

#[test]
fn adamw_keeps_moments_on_device_mismatch_or_late_graph_error() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let p = Array::from_slice(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
    let g = Array::from_slice(&[3.0, 4.0], &[2], Device::Cpu).unwrap();
    let params = [p.clone(), p.clone()];
    let mut opt = AdamW::new(&params, 0.01, 0.0).unwrap();
    assert!(matches!(
        opt.step(&params, &[g.clone(), g.on(Device::Gpu)]),
        Err(Error::InvalidArgument(message)) if message == "AdamW: parameter 1 device Cpu does not match gradient/moment device"
    ));
    assert!(matches!(
        opt.step(&[p.clone(), p.on(Device::Gpu)], &[g.clone(), g.on(Device::Gpu)]),
        Err(Error::InvalidArgument(message)) if message == "AdamW: parameter 1 device Gpu does not match gradient/moment device"
    ));

    let indices = Array::from_indices(&[3, 4], &[2], Device::Cpu).unwrap();
    assert!(matches!(
        opt.step(&params, &[g, indices]),
        Err(Error::Unsupported(message)) if message == "astype on a U32 array"
    ));
    assert_eq!(opt.steps(), 0);
    for a in opt.state() {
        assert_eq!(a.to_bits().unwrap(), [0, 0]);
    }
}

#[test]
fn adamw_refuses_step_counter_overflow_without_advancing_state() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let p = Array::from_slice(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
    let m = Array::from_slice(&[-0.0, 2.0], &[2], Device::Cpu).unwrap();
    let v = Array::from_slice(&[3.0, 4.0], &[2], Device::Cpu).unwrap();
    let mut opt = AdamW::from_state(u32::MAX, vec![m.clone()], vec![v.clone()], 0.01, 0.9, 0.999, 1e-8, 0.0, None, None).unwrap();
    assert!(matches!(
        opt.step(std::slice::from_ref(&p), std::slice::from_ref(&p)),
        Err(Error::InvalidArgument(message)) if message == "AdamW: step counter overflowed u32"
    ));
    assert_eq!(opt.steps(), u32::MAX);
    assert_eq!(opt.moments().0[0].to_bits().unwrap(), m.to_bits().unwrap());
    assert_eq!(opt.moments().1[0].to_bits().unwrap(), v.to_bits().unwrap());
}

#[test]
fn grad_norm_distinguishes_zero_finite_overflow_and_nan() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let norm = |values: &[f32]| {
        let array = Array::from_slice(values, &[values.len()], Device::Cpu).unwrap();
        f32::from_bits(grad_norm(&[array]).unwrap().to_bits().unwrap()[0])
    };
    assert!(matches!(grad_norm(&[]), Err(Error::InvalidArgument(_))));
    assert_eq!(norm(&[0.0, -0.0]).to_bits(), 0);
    assert_eq!(norm(&[3.0, 4.0]).to_bits(), 5.0_f32.to_bits());
    assert_eq!(norm(&[f32::MAX, 1.0]).to_bits(), f32::INFINITY.to_bits());
    assert_eq!(norm(&[f32::NEG_INFINITY, 1.0]).to_bits(), f32::INFINITY.to_bits());
    assert!(norm(&[f32::NAN, 1.0]).is_nan());
}

#[test]
fn learning_rate_schedule_handles_zero_length_and_maximum_steps() {
    for kind in [LrScheduleKind::Linear, LrScheduleKind::Cosine] {
        let zero = LrSchedule::new(kind, 2.0, 1.0, 0, 0).unwrap();
        assert_eq!(zero.lr_at(0).to_bits(), 2.0_f32.to_bits());
        assert_eq!(zero.lr_at(usize::MAX).to_bits(), 1.0_f32.to_bits());

        let long = LrSchedule::new(kind, 2.0, 1.0, usize::MAX, usize::MAX).unwrap();
        assert_eq!(long.lr_at(0).to_bits(), (2.0 / usize::MAX as f32).to_bits());
        assert_eq!(long.lr_at(usize::MAX - 1).to_bits(), 2.0_f32.to_bits());
        assert_eq!(long.lr_at(usize::MAX).to_bits(), 1.0_f32.to_bits());

        let cosine_or_linear = LrSchedule::new(kind, 2.0, 1.0, 2, 6).unwrap();
        for (step, expected) in [(0, 1.0_f32), (1, 2.0), (3, 1.5), (5, 1.0)] {
            assert_eq!(
                cosine_or_linear.lr_at(step).to_bits(),
                expected.to_bits(),
                "{kind:?} step {step}"
            );
        }
        for invalid in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                LrSchedule::new(kind, invalid, 0.0, 0, 1),
                Err(Error::InvalidArgument(_))
            ));
            assert!(matches!(
                LrSchedule::new(kind, 1.0, invalid, 0, 1),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}

#[test]
fn full_trainer_checks_hyperparameters_and_exact_budget_before_training() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let baseline = logits(&model, &TOKENS);
    let bytes = estimate_memory(&model, false).unwrap().peak_bytes;
    for invalid in [-1.0, f32::NAN, f32::INFINITY] {
        for config in [
            FullTrainConfig {
                lr: invalid,
                ..FullTrainConfig::default()
            },
            FullTrainConfig {
                weight_decay: invalid,
                ..FullTrainConfig::default()
            },
        ] {
            assert!(
                matches!(FullTrainer::new(&model, config), Err(Error::InvalidArgument(message)) if message.contains("must be finite and >= 0"))
            );
        }
    }
    for cap in [0, bytes - 1] {
        let config = FullTrainConfig {
            memory_budget_bytes: Some(cap),
            ..FullTrainConfig::default()
        };
        assert!(
            matches!(FullTrainer::new(&model, config), Err(Error::Unsupported(message)) if message.contains("exceeding budget"))
        );
    }
    let config = FullTrainConfig {
        lr: 0.0,
        memory_budget_bytes: Some(bytes),
        ..FullTrainConfig::default()
    };
    assert_eq!(FullTrainer::new(&model, config).unwrap().lr().to_bits(), 0);
    assert_eq!(logits(&model, &TOKENS), baseline);
}

#[test]
fn preflight_activation_estimate_handles_zero_and_overflowing_training_shapes() {
    use rustymetal::lora::{TrainShape, estimate_memory_for};

    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let config = LoraConfig {
        r: 2,
        alpha: 4.0,
        ..LoraConfig::all_linear()
    };
    for (batch, seq_len, expected_bytes) in [
        (0, usize::MAX, 0),
        (usize::MAX, 0, 0),
        (usize::MAX, 2, u64::MAX),
        (2, usize::MAX, u64::MAX),
    ] {
        let shape = TrainShape {
            batch,
            seq_len,
            is_dpo: false,
        };
        let estimate = estimate_memory_for(&model, &config, 1, shape).unwrap();
        assert_eq!(estimate.activation_bytes, expected_bytes, "{shape:?}");
        if expected_bytes == u64::MAX {
            assert_eq!(estimate.total_peak_bytes(), u64::MAX, "{shape:?}");
        }
    }
}

#[path = "checkpoint_and_optim_boundaries/preference_objective.rs"]
mod preference_objective;

#[test]
fn preference_objective_v1_binding() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    preference_objective::run();
}
