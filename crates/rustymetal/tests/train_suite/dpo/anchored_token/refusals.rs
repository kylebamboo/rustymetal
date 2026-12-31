//! Admission and pre-publication regressions for both trainer schedules.

use super::{
    Array, D, Device, DpoConfig, DpoTrainer, Dtype, Error, Linear, LlamaModel, PreferenceBatch,
    PreferencePair, TrainingCheckpointSchedule, WeightedPreferencePair, bits, build_pref_model,
    make_adapter, pairs, preference_batch_loss, snapshot,
};
use rustymetal::dpo::requires_sequential_backward;

fn assert_argument<T>(outcome: rustymetal::Result<T>, expected: &str) {
    match outcome {
        Err(Error::InvalidArgument(s)) => assert_eq!(s, expected),
        Err(other) => panic!("expected {expected:?}, got {other}"),
        Ok(_) => panic!("expected {expected:?}, got success"),
    }
}

fn with_schedule(dev: Device, sequential: bool, dropout: f64) -> LlamaModel {
    let mut model = build_pref_model(false, dev);
    make_adapter(&mut model, dropout);
    if sequential {
        model
            .apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false]))
            .unwrap();
    }
    assert_eq!(requires_sequential_backward(&model), sequential);
    model
}

pub(super) fn apo_reference_geometry(dev: Device) {
    let model = build_pref_model(false, dev);
    let batch = PreferenceBatch::new(pairs(false), 0).unwrap();
    let good = Array::from_slice(&[1.0, 2.0], &[2], dev).unwrap();
    let singleton = Array::from_slice(&[1.0], &[1], dev).unwrap();
    let rank_two = good.try_reshape(&[2, 1]).unwrap();
    let narrow = good.try_astype(Dtype::BF16).unwrap();
    let other_device = if dev == Device::Cpu {
        Device::Gpu
    } else {
        Device::Cpu
    };
    let other = Array::from_slice(&[1.0, 2.0], &[2], other_device).unwrap();
    let cfg = DpoConfig::apo_down(1.0);
    for bad in [&singleton, &rank_two, &narrow, &other] {
        for refs in [(bad, &good), (&good, bad)] {
            assert_argument(
                preference_batch_loss(&model, &batch, &cfg, Some(refs)),
                "APO-Down reference NLL sums must be F32 [2] on the model device",
            );
        }
    }
    let legacy = preference_batch_loss(
        &model,
        &batch,
        &DpoConfig::dpo(1.0),
        Some((&singleton, &singleton)),
    )
    .unwrap();
    assert!(legacy.to_vec().unwrap()[0].is_finite());
}

pub(super) fn apo_overflow_rollback(dev: Device, sequential: bool) {
    let mut model = with_schedule(dev, sequential, 0.125);
    model.lm_head = Some(Linear::Dense {
        w: Array::from_slice(&[0.0; 2 * D], &[2, D], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap(),
        bias: None,
    });
    let pair = PreferencePair::new(1, vec![1, 0], vec![1, 1]).unwrap();
    let one = PreferenceBatch::single(pair.clone()).unwrap();
    let two = PreferenceBatch::new(vec![pair.clone(), pair], 0).unwrap();
    let nll = reference::math::log_f32(2.0);
    let rw = Array::from_slice(&[nll, 2.0, nll, 1.25], &[4], dev).unwrap();
    let rl = Array::from_slice(&[nll, nll, -1.0, 0.0], &[4], dev).unwrap();
    let cfg = DpoConfig::apo_down(f32::MAX);
    // Both sigmoids saturate to one at index 1. The scalar loss alone cannot catch this.
    let w = rw.try_slice(0, 1, 2).unwrap();
    let l = rl.try_slice(0, 1, 2).unwrap();
    assert_eq!(
        bits(&preference_batch_loss(&model, &one, &cfg, Some((&w, &l))).unwrap()),
        [0]
    );
    let mut trainer = DpoTrainer::new(&model, cfg, 1e-3, 0.0)
        .unwrap()
        .with_ref_cache(rw, rl)
        .unwrap();
    let before = snapshot(&model, &trainer);
    assert_argument(
        trainer.step_batch_indexed(&mut model, &one, &[1]),
        "dpo-train: non-finite preference operands for pair 2, chosen",
    );
    assert!(trainer.accumulated().is_err());
    trainer.accumulate_indexed(&mut model, &one, &[0]).unwrap();
    let accumulated = |trainer: &DpoTrainer| {
        let (g, loss, count) = trainer.accumulated().unwrap();
        (g.iter().map(bits).collect::<Vec<_>>(), bits(&loss), count)
    };
    let pending = accumulated(&trainer);
    // Earlier rejected or margin failures win over a later chosen failure in either schedule.
    for (index, message) in [
        (
            2,
            "dpo-train: non-finite preference operands for pair 3, rejected",
        ),
        (
            3,
            "dpo-train: non-finite preference operands for pair 4, pair",
        ),
    ] {
        assert_argument(
            trainer.accumulate_indexed(&mut model, &two, &[index, 1]),
            message,
        );
        assert_eq!(accumulated(&trainer), pending);
    }
    assert_eq!(trainer.optimizer().steps(), 0);
    assert_eq!(trainer.dropout_step(), 0);
    assert_eq!(snapshot(&model, &trainer), before);
}

pub(super) fn weighted_v1_references(dev: Device, sequential: bool) {
    let mut model = with_schedule(dev, sequential, 0.125);
    let pair = pairs(false).remove(0);
    let weighted =
        WeightedPreferencePair::new(pair, vec![0.5, 0.0, 0.0], vec![1.0, 0.0], 1).unwrap();
    let batch = PreferenceBatch::new_weighted(vec![weighted], 0).unwrap();
    let r = Array::from_slice(&[1.0], &[1], dev).unwrap();
    let want = "dpo-train: token reference scores require a token reference cache";
    for cfg in [DpoConfig::dpo(1.0), DpoConfig::apo_down(1.0)] {
        assert_argument(
            preference_batch_loss(&model, &batch, &cfg, Some((&r, &r))),
            want,
        );
        let mut trainer = DpoTrainer::new(&model, cfg, 1e-3, 0.0).unwrap();
        assert_argument(trainer.step_batch(&mut model, &batch), want);
        let mut trainer = trainer.with_ref_cache(r.clone(), r.clone()).unwrap();
        let before = snapshot(&model, &trainer);
        assert_argument(trainer.step_batch_indexed(&mut model, &batch, &[0]), want);
        assert_argument(trainer.accumulate_indexed(&mut model, &batch, &[0]), want);
        assert!(trainer.accumulated().is_err());
        assert_eq!(trainer.optimizer().steps(), 0);
        assert_eq!(trainer.dropout_step(), 0);
        assert_eq!(snapshot(&model, &trainer), before);
    }
}
