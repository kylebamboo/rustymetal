use super::*;
use rustymetal::dpo::{DpoConfig, DpoTrainer};
use rustymetal::lora::checkpoint::{
    DPO_NB_RESUME, NB_RESUME_BANK_REQUIRED, PreferenceObjective, SaveReason,
    peek_trainer_state_metadata, save_peft_atomic_and_unlink_stale, save_periodic_checkpoint,
    verify_nb_checkpoint,
};
use rustymetal::lora::{NB_LORA_STATE_FILE, TRAINER_STATE_FILE};
use rustymetal::{Array, sha256};
use std::fs;

#[test]
fn merge_checks_actual_staging_paths() {
    use kernels::metal::sys::fs::path_file_id;
    use rustymetal::lora::save_merged_checkpoint_with_path_check;
    use std::cell::Cell;

    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Complement);
    let schedule = TrainingCheckpointSchedule::Interval(0);
    let (model, _) = case.setup(Device::Cpu, schedule.clone());
    let ad = model.adapter.as_ref().unwrap();
    let bank_id = path_file_id(&case.bank).unwrap();
    let bank_bytes = fs::read(&case.bank).unwrap();
    for (label, dtype) in [("patched", None), ("rewritten", Some(Dtype::F16))] {
        let mut target = case.model(Device::Cpu, schedule.clone());
        let out = case.root.join(label);
        let refused_path = Cell::new(None);
        let check = |path: &Path| -> rustymetal::Result<()> {
            let name = path.file_name().unwrap().to_string_lossy();
            let stage = if dtype.is_none() {
                name.starts_with(".rxst-")
            } else {
                name.starts_with(".model.safetensors.tmp-")
            };
            if stage {
                fs::hard_link(&case.bank, path).unwrap();
                assert_eq!(path_file_id(path).unwrap(), bank_id);
                refused_path.set(Some(path.to_owned()));
                return Err(rustymetal::Error::InvalidArgument(
                    "bank hardlink at planned staging path".into(),
                ));
            }
            Ok(())
        };
        let err = save_merged_checkpoint_with_path_check(
            &mut target,
            ad,
            &case.model,
            &out,
            dtype,
            &check,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("bank hardlink at planned staging path"),
            "{err}"
        );
        let alias = refused_path.into_inner().unwrap();
        assert_eq!(path_file_id(&alias).unwrap(), bank_id);
        assert_eq!(fs::read(&case.bank).unwrap(), bank_bytes);
        assert!(!out.join("model.safetensors").exists());
        assert!(!out.join("config.json").exists());
    }
}

#[test]
fn tail_ema_refused_at_enable_save_and_restore() {
    use rustymetal::lora::EmaConfig;
    use rustymetal::lora::checkpoint::EmaCheckpointState;

    let case = Case::new(NullBasisMode::Direct);
    let schedule = TrainingCheckpointSchedule::Interval(0);
    let (model, mut trainer) = case.setup(Device::Cpu, schedule.clone());
    let ema = EmaConfig::new(0.9, 1).unwrap();
    assert!(
        trainer
            .enable_ema(&model, ema)
            .unwrap_err()
            .to_string()
            .contains("NB-LoRA cannot be combined with Tail-EMA")
    );
    assert!(trainer.ema().is_none());

    let mut ordinary = case.model(Device::Cpu, schedule.clone());
    LoraAdapter::new(&ordinary, config())
        .unwrap()
        .install_into(&mut ordinary)
        .unwrap();
    let mut ema_trainer = LoraTrainer::new(&ordinary, 1e-3, 0.0).unwrap();
    ema_trainer.enable_ema(&ordinary, ema).unwrap();
    let m = meta(
        &model,
        0,
        SavedTrainPlan::Interval {
            checkpoint_every: 0,
        },
    );
    let dir = case.root.join("ema_refused");
    let err = ema_trainer.save_checkpoint(&dir, &model, &m).unwrap_err();
    assert!(
        err.to_string()
            .contains("NB-LoRA cannot be combined with Tail-EMA")
    );
    assert!(!dir.exists());

    trainer.save_checkpoint(&dir, &model, &m).unwrap();
    let mut state = peek_trainer_state_metadata(&dir).unwrap();
    state.ema = Some(EmaCheckpointState {
        decay_bits: ema.decay_bits(),
        start_step: ema.start_step(),
        updates: 0,
        ema_payload_sha256: "0".repeat(64),
    });
    fs::write(dir.join(TRAINER_STATE_FILE), state.to_json()).unwrap();
    let mut loaded = case.model(Device::Cpu, schedule);
    let basis = case.basis(&loaded, &config());
    let err = LoraTrainer::from_null_basis_checkpoint(&dir, &mut loaded, &expect(&m), &basis)
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains("NB-LoRA cannot be combined with Tail-EMA"),
        "{err}"
    );
    assert!(loaded.adapter.is_none());
    let err = verify_nb_checkpoint(&dir, &state, None).unwrap_err();
    assert!(
        err.to_string()
            .contains("NB-LoRA cannot be combined with Tail-EMA")
    );
}

#[test]
fn riemannion_refuses_nb_training_and_manifest() {
    use rustymetal::lora::checkpoint::RiemannionState;
    use rustymetal::optim::{RIEMANNION_BETA, RIEMANNION_MATH_VERSION, RIEMANNION_NS_STEPS, RiemannionConfig};

    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Direct);
    let (model, trainer) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
    let err = LoraTrainer::new_riemannion(&model, 1e-3, RiemannionConfig::default())
        .err()
        .unwrap();
    assert!(err.to_string().contains("--null-basis"), "{err}");

    let dir = case.root.join("nb_riemannion");
    let m = meta(&model, 0, SavedTrainPlan::Interval { checkpoint_every: 0 });
    trainer.save_checkpoint(&dir, &model, &m).unwrap();
    let mut state = peek_trainer_state_metadata(&dir).unwrap();
    state.optimizer_kind = "riemannion".into();
    state.adamw = None;
    state.riemannion = Some(RiemannionState {
        math_version: RIEMANNION_MATH_VERSION,
        beta_bits: RIEMANNION_BETA.to_bits(),
        weight_decay_bits: 0,
        ns_steps: RIEMANNION_NS_STEPS,
        grad_clip_bits: None,
        lr_mults_bits: vec![1.0f32.to_bits(); state.params.len()],
        wd_mults_bits: vec![1.0f32.to_bits(); state.params.len()],
    });
    fs::write(dir.join(TRAINER_STATE_FILE), state.to_json()).unwrap();
    let err = peek_trainer_state_metadata(&dir).unwrap_err();
    assert!(
        matches!(&err, rustymetal::Error::Format(msg)
            if msg == "invalid NB-LoRA checkpoint: NB-LoRA cannot be combined with riemannion"),
        "{err}"
    );
}

#[test]
fn preference_objective_refuses_nb_save_and_resume() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Direct);
    let schedule = TrainingCheckpointSchedule::Interval(0);
    let (model, trainer) = case.setup(Device::Cpu, schedule.clone());
    let dir = case.root.join("nb");
    let meta = meta(
        &model,
        0,
        SavedTrainPlan::Interval {
            checkpoint_every: 0,
        },
    );
    trainer.save_checkpoint(&dir, &model, &meta).unwrap();
    let cfg = DpoConfig::token_weighted(2.0, 0.5);
    let objective = PreferenceObjective::TokenWeighted {
        beta_bits: cfg.beta.to_bits(),
        gamma_bits: cfg.gamma.to_bits(),
        weights_sha256: "0".repeat(64),
    };

    let mut target = case.model(Device::Cpu, schedule);
    let err = DpoTrainer::from_checkpoint_with_objective(
        &dir,
        &mut target,
        cfg,
        &expect(&meta),
        Some(&objective),
    )
    .err()
    .unwrap();
    assert!(matches!(err, rustymetal::Error::Unsupported(s) if s == DPO_NB_RESUME));
    assert!(target.adapter.is_none());

    LoraAdapter::new(&target, config())
        .unwrap()
        .install_into(&mut target)
        .unwrap();
    let dpo = DpoTrainer::new(&target, cfg, 1e-3, 0.0).unwrap();
    let out = case.root.join("mixed");
    let err = dpo
        .save_checkpoint_with_objective(&out, &model, &meta, None, Some(&objective))
        .unwrap_err();
    let conflict = "NB-LoRA cannot be combined with preference_objective";
    assert!(matches!(err, rustymetal::Error::InvalidArgument(s) if s == conflict));
    assert!(!out.exists());

    let mut mixed = peek_trainer_state_metadata(&dir).unwrap();
    mixed.preference_objective = Some(objective);
    fs::write(dir.join(TRAINER_STATE_FILE), mixed.to_json()).unwrap();
    let err = peek_trainer_state_metadata(&dir).unwrap_err();
    assert!(matches!(err, rustymetal::Error::Format(s) if s.ends_with(conflict)));
    let basis = case.basis(&model, &config());
    let err = verify_nb_checkpoint(&dir, &mixed, Some(&basis)).unwrap_err();
    assert!(matches!(err, rustymetal::Error::Format(s) if s.ends_with(conflict)));
}

#[test]
fn sidecar_exact_roundtrip_and_torn_state() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Direct);
    let (mut model, trainer) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
    let mut params = model.adapter.as_ref().unwrap().params();
    let mut a = params[0].to_vec().unwrap();
    a[0] = -0.0;
    a[1] = 0.75;
    params[0] = Array::from_slice(&a, params[0].shape(), Device::Cpu).unwrap();
    model.adapter.as_mut().unwrap().set_params(params).unwrap();
    let m = meta(
        &model,
        0,
        SavedTrainPlan::Interval {
            checkpoint_every: 0,
        },
    );
    let dir = case.root.join("first");
    trainer.save_checkpoint(&dir, &model, &m).unwrap();
    let st = peek_trainer_state_metadata(&dir).unwrap();
    let basis = case.basis(&model, &config());
    verify_nb_checkpoint(&dir, &st, Some(&basis)).unwrap();

    let mut loaded = case.model(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
    assert!(
        LoraTrainer::from_checkpoint(&dir, &mut loaded, &expect(&m))
            .err()
            .unwrap()
            .to_string()
            .contains(NB_RESUME_BANK_REQUIRED)
    );
    assert!(
        DpoTrainer::from_checkpoint(&dir, &mut loaded, DpoConfig::default(), &expect(&m))
            .err()
            .unwrap()
            .to_string()
            .contains(DPO_NB_RESUME)
    );
    assert!(DpoTrainer::new(&model, DpoConfig::default(), 1e-3, 0.0).is_err());
    let restored =
        LoraTrainer::from_null_basis_checkpoint(&dir, &mut loaded, &expect(&m), &basis).unwrap();
    let next = case.root.join("next");
    restored
        .trainer
        .save_checkpoint(&next, &loaded, &m)
        .unwrap();
    for name in [TRAINER_STATE_FILE, NB_LORA_STATE_FILE] {
        assert_eq!(
            fs::read(dir.join(name)).unwrap(),
            fs::read(next.join(name)).unwrap()
        );
    }
    assert_eq!(
        loaded.adapter.as_ref().unwrap().params()[0]
            .to_bits()
            .unwrap()[0],
        (-0.0f32).to_bits()
    );

    let sidecar = dir.join(NB_LORA_STATE_FILE);
    let original = fs::read(&sidecar).unwrap();
    fs::remove_file(&sidecar).unwrap();
    assert!(verify_nb_checkpoint(&dir, &st, None).is_err());
    fs::write(&sidecar, &original[..original.len() - 1]).unwrap();
    assert!(verify_nb_checkpoint(&dir, &st, None).is_err());

    let mut altered = original;
    let header = 8 + u64::from_le_bytes(altered[..8].try_into().unwrap()) as usize;
    // The first A is a valid F32 after this one-bit sign flip. Renew the unbound sidecar
    // SHA so loading must reach the independent fold-vs-PEFT bit check.
    altered[header + 7] ^= 0x80;
    fs::write(&sidecar, &altered).unwrap();
    let mut tampered = st;
    tampered.nb_lora.as_mut().unwrap().state_sha256 = sha256::sha256_hex(&altered);
    fs::write(dir.join(TRAINER_STATE_FILE), tampered.to_json()).unwrap();
    verify_nb_checkpoint(&dir, &tampered, Some(&basis)).unwrap();
    let before = bits(&loaded);
    let err = LoraTrainer::from_null_basis_checkpoint(&dir, &mut loaded, &expect(&m), &basis)
        .err()
        .unwrap();
    assert!(err.to_string().contains("folded A bit mismatch"), "{err}");
    assert_eq!(bits(&loaded), before);

    save_peft_atomic_and_unlink_stale(&next, model.adapter.as_ref().unwrap(), false).unwrap();
    assert!(!next.join(NB_LORA_STATE_FILE).exists());
    let folded = LoraAdapter::load(&next, &model).unwrap();
    assert!(folded.nb_basis_sha256().is_none());
}

#[test]
fn periodic_yield_final_resume() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Complement);
    let (mut model, mut trainer) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(1));
    let examples = crate::make_examples(4);
    let mut cursor = 0;
    let plan = SavedTrainPlan::Interval {
        checkpoint_every: 1,
    };
    let sched = meta(&model, 0, plan.clone()).schedule;
    let mut stats = crate::run_steps(
        &mut model,
        &mut trainer,
        sched,
        &examples,
        1,
        2,
        0,
        0,
        2,
        &mut cursor,
    );
    let split = meta(&model, cursor, plan.clone());
    let periodic = save_periodic_checkpoint(
        &case.root.join("out"),
        2,
        4,
        None,
        &[NB_LORA_STATE_FILE],
        |dir| {
            trainer.save_checkpoint_with_reason(dir, &model, &split, Some(SaveReason::PeriodicStep))
        },
    )
    .unwrap();
    let y = case.root.join("yield");
    trainer
        .save_checkpoint_with_reason(&y, &model, &split, Some(SaveReason::CooperativeYield))
        .unwrap();
    stats.extend(crate::run_steps(
        &mut model,
        &mut trainer,
        sched,
        &examples,
        1,
        2,
        0,
        2,
        4,
        &mut cursor,
    ));
    let expected = crate::capture_result(&model, &trainer, stats[2..].to_vec());
    let final_dir = case.root.join("final");
    trainer
        .save_checkpoint_with_reason(
            &final_dir,
            &model,
            &meta(&model, cursor, plan),
            Some(SaveReason::Completed),
        )
        .unwrap();
    assert!(final_dir.join(NB_LORA_STATE_FILE).is_file());
    for dir in [periodic.step_dir, y] {
        let mut model = case.model(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
        let basis = case.basis(&model, &config());
        let loaded =
            LoraTrainer::from_null_basis_checkpoint(dir, &mut model, &expect(&split), &basis)
                .unwrap();
        let mut trainer = loaded.trainer;
        let mut cursor = loaded.next_example_idx;
        let stats = crate::run_steps(
            &mut model,
            &mut trainer,
            sched,
            &examples,
            1,
            2,
            0,
            2,
            4,
            &mut cursor,
        );
        assert_eq!(cursor, 8);
        crate::assert_zero_ulp(
            "periodic/yield to final",
            &expected,
            &crate::capture_result(&model, &trainer, stats),
        );
    }
}
