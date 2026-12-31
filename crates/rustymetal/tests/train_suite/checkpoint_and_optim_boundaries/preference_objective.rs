use super::{assert_format_error, save_fixture};
use crate::finetune::{DenseKind, build_dense, tmp_dir};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefPolicyMode, WeightedPreferencePair,
    compute_ref_nlls_with_mode, weights_sha256,
};
use rustymetal::lora::checkpoint::{
    ERR_LORA_PREFERENCE_RESUME, ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective,
    PreferenceReferenceKind, SaveReason,
    TrainerState, peek_trainer_state_metadata,
};
use rustymetal::lora::{EmaConfig, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE};
use rustymetal::{Device, Error, json};
use std::fs;

pub(super) fn run() {
    let root = tmp_dir("preference-objective");
    let legacy = root.join("legacy");
    let (mut model, _, mut meta, expect) = save_fixture(&legacy);
    let record_file = |p: &std::path::Path| p.join(TRAINER_STATE_FILE);
    let legacy_text = fs::read_to_string(record_file(&legacy)).unwrap();
    let parsed = json::parse(&legacy_text).unwrap();
    let state = TrainerState::from_json(&parsed).unwrap();
    assert_eq!(state.to_json(), legacy_text);
    assert!(state.preference_objective.is_none());
    assert!(legacy_text.ends_with("  \"wsp_patch_digest\": null\n}\n"));

    let token = WeightedPreferencePair::new(
        PreferencePair::new(1, vec![1, 2, 3], vec![1, 4]).unwrap(),
        vec![0.25, 0.0],
        vec![1.0],
        1,
    )
    .unwrap();
    let weights_sha256 = weights_sha256(std::slice::from_ref(&token));
    let config = DpoConfig::token_weighted(2.0, 0.5);
    let record = PreferenceObjective::TokenWeighted {
        beta_bits: config.beta.to_bits(),
        gamma_bits: config.gamma.to_bits(),
        weights_sha256,
    };
    let mut injected = state.clone();
    injected.preference_objective = Some(record.clone());
    fs::write(record_file(&legacy), injected.to_json()).unwrap();
    assert_format_error(
        peek_trainer_state_metadata(&legacy),
        "checkpoint_id mismatch",
    );
    fs::write(record_file(&legacy), legacy_text).unwrap();

    let batch = PreferenceBatch::new_weighted(vec![token], 0).unwrap();

    let ema = EmaConfig::new(0.75, 1).unwrap();
    let mut trainer = DpoTrainer::new(&model, config, meta.schedule.max_lr, 0.0)
        .unwrap().with_ema(&model, ema).unwrap();
    trainer.step_batch(&mut model, &batch).unwrap();
    meta.next_example_idx = 1;
    let bound = root.join("bound");
    trainer
        .save_checkpoint_with_objective(
            &bound,
            &model,
            &meta,
            Some(SaveReason::PeriodicStep),
            Some(&record),
        )
        .unwrap();
    let good = fs::read_to_string(record_file(&bound)).unwrap();
    let saved = peek_trainer_state_metadata(&bound).unwrap();
    assert_eq!(saved.preference_objective.as_ref(), Some(&record));
    assert_eq!(saved.ema.as_ref().unwrap().updates, 1);
    let mut stripped_ema = saved.clone();
    stripped_ema.ema = None;
    assert_format_error(stripped_ema.verify_checkpoint_id(), "checkpoint_id mismatch");
    assert!(
        good.find("\"preference_objective\"").unwrap()
            < good.find("\"uses_external_data\"").unwrap()
    );

    let yield_dir = root.join("yield");
    trainer
        .save_checkpoint_with_objective(
            &yield_dir,
            &model,
            &meta,
            Some(SaveReason::CooperativeYield),
            Some(&record),
        )
        .unwrap();
    let done = root.join("done");
    trainer
        .save_checkpoint_with_objective(
            &done,
            &model,
            &meta,
            Some(SaveReason::Completed),
            Some(&record),
        )
        .unwrap();
    for p in [&yield_dir, &done] {
        let other = peek_trainer_state_metadata(p).unwrap();
        assert_eq!(other.preference_objective, saved.preference_objective);
        assert_eq!(other.ema, saved.ema);
        assert_eq!(other.checkpoint_id, saved.checkpoint_id);
        assert_eq!(other.optimizer_state_sha256, saved.optimizer_state_sha256);
    }

    let mut fresh = build_dense(DenseKind::TiedF32, Device::Cpu);
    let legacy_refusal = LoraTrainer::from_checkpoint(&bound, &mut fresh, &expect);
    assert!(
        matches!(legacy_refusal, Err(Error::InvalidArgument(s)) if s == ERR_LORA_PREFERENCE_RESUME)
    );
    assert!(fresh.adapter.is_none());

    let objective_line = good
        .lines()
        .find(|l| l.contains("\"preference_objective\""))
        .unwrap();
    for bad in [
        "null".to_string(),
        r#"{"beta_bits":4294967296,"gamma_bits":0,"kind":"token-weighted","weights_sha256":"none"}"#.into(),
        objective_line.split_once(": ").unwrap().1.trim_end_matches(',').replace("\"gamma_bits\":1056964608", "\"gamma_bits\":2147483648"),
        objective_line.split_once(": ").unwrap().1.trim_end_matches(',').replace("\"gamma_bits\":1056964608", "\"gamma_bits\":1"),
        objective_line.split_once(": ").unwrap().1.trim_end_matches(',').replace("\"gamma_bits\":1056964608", "\"gamma_bits\":0,\"extra\":1"),
        objective_line.split_once(": ").unwrap().1.trim_end_matches(',').replace("\"gamma_bits\":1056964608", "\"gamma_bits\":0,\"gamma_bits\":0"),
    ] {
        let text = good.replace(objective_line, &format!("  \"preference_objective\": {bad},"));
        assert_ne!(text, good);
        assert!(json::parse(&text).map_or(true, |j| TrainerState::from_json(&j).is_err()), "{bad}");
    }

    // Replace payload with a sentinel. Manifest errors must win before any optimizer read.
    let optimizer = bound.join(OPTIMIZER_STATE_FILE);
    let opt_bytes = fs::read(&optimizer).unwrap();
    fs::write(&optimizer, b"optimizer must stay unopened").unwrap();
    fs::write(
        record_file(&bound),
        good.replace("\"gamma_bits\":1056964608", "\"gamma_bits\":0"),
    )
    .unwrap();
    assert_format_error(
        peek_trainer_state_metadata(&bound),
        "checkpoint_id mismatch",
    );
    assert_format_error(
        DpoTrainer::from_checkpoint_with_objective(
            &bound,
            &mut fresh,
            config,
            &expect,
            Some(&record),
        ),
        "checkpoint_id mismatch",
    );
    fs::write(
        record_file(&bound),
        good.replace(&format!("{objective_line}\n"), ""),
    )
    .unwrap();
    let stripped = DpoTrainer::from_checkpoint_with_objective(
        &bound,
        &mut fresh,
        config,
        &expect,
        Some(&record),
    );
    assert!(
        matches!(stripped, Err(Error::InvalidArgument(s)) if s == ERR_PREFERENCE_OBJECTIVE_MISMATCH)
    );
    assert_format_error(
        DpoTrainer::from_checkpoint(&bound, &mut fresh, DpoConfig::default(), &expect),
        "checkpoint_id mismatch",
    );
    assert!(fresh.adapter.is_none());

    // A replacement with a valid, different ID is still rejected against the prechecked record.
    let swap = root.join("swap");
    let alternate = DpoConfig::token_weighted(2.0, 0.0);
    let alternate_record = match record.clone() {
        PreferenceObjective::TokenWeighted {
            beta_bits,
            weights_sha256,
            ..
        } => PreferenceObjective::TokenWeighted {
            beta_bits,
            gamma_bits: 0,
            weights_sha256,
        },
        _ => panic!("expected weighted record"),
    };
    trainer.config = alternate;
    trainer
        .save_checkpoint_with_objective(&swap, &model, &meta, None, Some(&alternate_record))
        .unwrap();
    assert_ne!(
        peek_trainer_state_metadata(&swap).unwrap().checkpoint_id,
        saved.checkpoint_id
    );
    fs::copy(record_file(&swap), record_file(&bound)).unwrap();
    let swapped = DpoTrainer::from_checkpoint_with_objective(
        &bound,
        &mut fresh,
        config,
        &expect,
        Some(&record),
    );
    assert!(
        matches!(swapped, Err(Error::InvalidArgument(s)) if s == ERR_PREFERENCE_OBJECTIVE_MISMATCH)
    );
    assert!(fresh.adapter.is_none());

    fs::write(record_file(&bound), good).unwrap();
    fs::write(optimizer, opt_bytes).unwrap();
    let mut fork = DpoTrainer::from_checkpoint_with_objective(
        &bound,
        &mut fresh,
        config,
        &expect,
        Some(&record),
    )
    .unwrap();
    assert_eq!(fork.next_example_idx, 1);
    trainer.config = config;
    let continued = trainer.step_batch(&mut model, &batch).unwrap();
    let resumed = fork.trainer.step_batch(&mut fresh, &batch).unwrap();
    assert_eq!(continued.loss.to_bits(), resumed.loss.to_bits());
    assert_eq!(trainer.dropout_step(), fork.trainer.dropout_step());
    assert_eq!(snapshot(&model, &trainer), snapshot(&fresh, &fork.trainer));
    restored_apo_reference_routes(&root);
    fs::remove_dir_all(root).unwrap();
}

fn snapshot(m: &rustymetal::nn::LlamaModel, t: &DpoTrainer) -> (u32, u32, Vec<Vec<u32>>) {
    let bits = t.optimizer().state().into_iter()
        .chain(m.adapter.as_ref().unwrap().params().iter())
        .chain(t.ema().into_iter().flat_map(|ema| ema.shadows()))
        .map(|a| a.to_bits().unwrap())
        .collect();
    (t.optimizer().steps(), t.dropout_step(), bits)
}

fn restored_apo_reference_routes(root: &std::path::Path) {
    let cfg = DpoConfig::apo_down(1.0);
    let pair = PreferencePair::new(1, vec![1, 2, 3], vec![1, 4]).unwrap();
    let batch = PreferenceBatch::single(pair.clone()).unwrap();
    for (route, mode) in [
        (PreferenceReferenceKind::BaseLive, RefPolicyMode::BaseDetached),
        (PreferenceReferenceKind::BaseCache, RefPolicyMode::BaseDetached),
        (PreferenceReferenceKind::InitCache, RefPolicyMode::AttachedInitAdapter),
    ] {
        let (mut model, _, mut meta, expect) = save_fixture(&root.join("apo-fixture"));
        let refs = compute_ref_nlls_with_mode(&mut model, std::slice::from_ref(&pair), 0, mode).unwrap();
        let record = PreferenceObjective::ApoDown {
            beta_bits: cfg.beta.to_bits(),
            reference: route,
            init_adapter_sha256: if route == PreferenceReferenceKind::InitCache {
                "a".repeat(64)
            } else {
                "none".into()
            },
        };
        let ema = EmaConfig::new(0.75, 1).unwrap();
        let mut original = DpoTrainer::new(&model, cfg, meta.schedule.max_lr, 0.0)
            .unwrap().with_ema(&model, ema).unwrap();
        if route != PreferenceReferenceKind::BaseLive {
            original = original.with_ref_cache(refs.0.clone(), refs.1.clone()).unwrap();
            original.step_batch_indexed(&mut model, &batch, &[0]).unwrap();
        } else {
            original.step_batch(&mut model, &batch).unwrap();
        }
        meta.next_example_idx = 1;
        let path = root.join(route.as_str());
        original.save_checkpoint_with_objective(&path, &model, &meta, None, Some(&record)).unwrap();
        let mut fresh = build_dense(DenseKind::TiedF32, Device::Cpu);
        let mut restored = DpoTrainer::from_checkpoint_with_objective(&path, &mut fresh, cfg, &expect, Some(&record)).unwrap().trainer;
        let before = snapshot(&fresh, &restored);
        assert_eq!(before, snapshot(&model, &original));
        if route == PreferenceReferenceKind::BaseLive {
            let (a, b) = (
                original.step_batch(&mut model, &batch).unwrap(),
                restored.step_batch_indexed(&mut fresh, &batch, &[0]).unwrap(),
            );
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            assert_eq!(snapshot(&fresh, &restored), snapshot(&model, &original));
            assert!(matches!(restored.with_ref_cache(refs.0, refs.1),
                Err(Error::InvalidArgument(e)) if e == ERR_PREFERENCE_OBJECTIVE_MISMATCH));
            continue;
        }
        for outcome in [
            restored.step_batch(&mut fresh, &batch),
            restored.step_batch_indexed(&mut fresh, &batch, &[0]),
        ] {
            assert!(matches!(outcome, Err(Error::InvalidArgument(e)) if e ==
                "restored APO-Down reference route requires an installed ref_cache"));
        }
        assert!(restored.accumulated().is_err());
        assert_eq!(snapshot(&fresh, &restored), before);
        let mut restored = restored.with_ref_cache(refs.0, refs.1).unwrap();
        let continued = original.step_batch_indexed(&mut model, &batch, &[0]).unwrap();
        let resumed = restored.step_batch_indexed(&mut fresh, &batch, &[0]).unwrap();
        assert_eq!(continued.loss.to_bits(), resumed.loss.to_bits());
        assert_eq!(snapshot(&fresh, &restored), snapshot(&model, &original));
    }
}
