use super::{D, V, build_pref_model};
use reference::{ops, reduce};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefPolicyMode, WeightedPreferencePair,
    check_apo_down_step0, compute_ref_nlls_with_mode, log_sigmoid_f32, preference_batch_loss,
    score_preference_side, weights_sha256,
};
use rustymetal::grad::{value_and_grad, vjp};
use rustymetal::lora::{LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, target_log_probs};
use rustymetal::muse::{MuseConfig, MuseExtra};
use rustymetal::nn::{Linear, LlamaModel, TrainingCheckpointSchedule};
use rustymetal::{Array, BinaryOp, CompareOp, Device, Dtype, Error, GgufWeight, Result, quantize};
use std::sync::atomic::Ordering;

#[path = "anchored_token/replay.rs"]
mod replay;
#[path = "anchored_token/refusals.rs"]
mod refusals;

struct Chunk(usize);

impl Chunk {
    fn force(rows: usize) -> Self {
        let old = LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
        LOSS_CHUNK_ROWS_FORCE.store(rows, Ordering::Relaxed);
        Self(old)
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        LOSS_CHUNK_ROWS_FORCE.store(self.0, Ordering::Relaxed);
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn make_adapter(model: &mut LlamaModel, dropout: f64) {
    let cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        dropout,
        seed: 23,
        ..LoraConfig::all_linear()
    };
    LoraAdapter::new(model, cfg)
        .unwrap()
        .install_into(model)
        .unwrap();
}

fn pairs(poison: bool) -> Vec<PreferencePair> {
    let final_label = if poison { u32::MAX } else { 13 };
    vec![
        PreferencePair::new(1, vec![4, 0, 6, final_label], vec![4, 9, 3]).unwrap(),
        PreferencePair::new(2, vec![2, 3, 21, 8, 5, 14], vec![2, 3, 10, 11, final_label]).unwrap(),
    ]
}

fn weighted_pairs(poison: bool) -> Vec<WeightedPreferencePair> {
    let p = pairs(poison);
    vec![
        WeightedPreferencePair::new(p[0].clone(), vec![1.0, 0.25, -1e-40], vec![0.0, 2.0], 1)
            .unwrap(),
        WeightedPreferencePair::with_ignored(
            p[1].clone(),
            [vec![0.0, 0.5, 1.5, 0.125], vec![1.0, 0.25, 8.0]],
            [&[], &[false, false, true]],
            2,
        )
        .unwrap(),
    ]
}

fn literal_scores(z: &Array, ids: &Array, primary: bool, lse: bool) -> Result<Vec<Array>> {
    let m = z.try_max_axes(&[-1], true)?;
    let zero = Array::scalar(0.0, z.device())?;
    let inf = Array::scalar(f32::INFINITY, z.device())?;
    let m = Array::try_where(&m.try_abs()?.try_compare(&inf, CompareOp::Eq)?, &zero, &m)?;
    let y = z.try_binary(&m, BinaryOp::Sub)?;
    let l = y.try_exp()?.try_sum_axes(&[-1], true)?.try_log()?;
    let mut outputs = Vec::new();
    if primary {
        outputs.push(y.try_binary(&l, BinaryOp::Sub)?.try_take_along_last(ids)?);
    }
    if lse {
        outputs.push(m.try_binary(&l, BinaryOp::Add)?.try_reshape(ids.shape())?);
    }
    Ok(outputs)
}

fn literal_packed(model: &LlamaModel) -> (Array, Array) {
    // Original causal inputs include ignored completion tokens and a real id==pad target.
    let side = |inputs: &[u32], pad: Option<&[u32]>, rows: &[u32], ids: &[u32]| {
        let dev = model.device;
        let width = inputs.len() / 2;
        let pad = pad.map(|p| Array::from_indices(p, &[2, width], dev).unwrap());
        let hidden = model
            .hidden_states_batch_padded(inputs, 2, pad.as_ref())
            .unwrap()
            .try_reshape(&[inputs.len(), D])
            .unwrap();
        let x = hidden
            .try_take_rows(&Array::from_indices(rows, &[rows.len()], dev).unwrap())
            .unwrap();
        let z = model
            .logits_from_hidden(&x)
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap();
        literal_scores(
            &z,
            &Array::from_indices(ids, &[ids.len()], dev).unwrap(),
            true,
            false,
        )
        .unwrap()
        .remove(0)
    };
    let w = side(
        &[4, 0, 6, 0, 0, 2, 3, 21, 8, 5],
        Some(&[0, 0, 0, 1, 1, 0, 0, 0, 0, 0]),
        &[0, 1, 7, 8, 9],
        &[0, 6, 8, 5, 14],
    );
    let l = side(
        &[4, 9, 0, 0, 2, 3, 10, 11],
        Some(&[0, 0, 1, 1, 0, 0, 0, 0]),
        &[1, 5, 6],
        &[3, 10, 11],
    );
    (w, l)
}

fn weighted_oracle(w: &[f32], l: &[f32], cfg: DpoConfig, dev: Device) -> u32 {
    let mean = |p: &[f32], a: &[f32]| {
        let products: Vec<_> = a
            .iter()
            .zip(p)
            .map(|(&weight, &v)| ops::mul(weight, v))
            .collect();
        ops::div(reduce::sum_row_f32(&products), reduce::sum_row_f32(a))
    };
    let wm = [mean(&w[..2], &[1.0, 0.25]), mean(&w[2..], &[0.5, 1.5, 0.125])];
    let lm = [mean(&l[..1], &[2.0]), mean(&l[1..], &[1.0, 0.25])];
    let u = std::array::from_fn::<_, 2, _>(|i| {
        ops::sub(ops::mul(cfg.beta, ops::sub(wm[i], lm[i])), cfg.gamma)
    });
    let ell = log_sigmoid_f32(&Array::from_slice(&u, &[2], dev).unwrap())
        .unwrap()
        .try_neg()
        .unwrap()
        .to_vec()
        .unwrap();
    ops::mul(reduce::sum_row_f32(&ell), 0.5).to_bits()
}

fn snapshot(model: &LlamaModel, trainer: &DpoTrainer) -> Vec<Vec<u32>> {
    trainer
        .optimizer()
        .state()
        .into_iter()
        .chain(model.adapter.as_ref().unwrap().params().iter())
        .map(bits)
        .collect()
}

type StepBits = (u32, Vec<Vec<u32>>, Vec<Vec<u32>>);

fn weighted_training(dev: Device, sequential: bool) -> StepBits {
    let mut model = build_pref_model(false, dev);
    make_adapter(&mut model, 0.125);
    if sequential {
        model
            .apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false]))
            .unwrap();
    }
    let weighted = weighted_pairs(true);
    let cfg = DpoConfig::token_weighted(2.0, 0.5);
    let batch = PreferenceBatch::new_weighted(weighted.clone(), 0).unwrap();
    assert_eq!(batch.supervised_tokens(), 8);
    assert_eq!(batch.forward_rows(), 18);
    let (w, l) = literal_packed(&model);
    let packed_w = score_preference_side(&model, &batch, true, true).unwrap();
    let packed_l = score_preference_side(&model, &batch, false, false).unwrap();
    assert_eq!(packed_w.pair_offsets, [0, 2, 5]);
    assert_eq!(packed_w.target_positions, [1, 2, 3, 4, 5]);
    assert_eq!(packed_l.pair_offsets, [0, 1, 3]);
    assert_eq!(packed_l.target_positions, [2, 2, 3]);
    assert_eq!(bits(&packed_w.logp), bits(&w));
    assert_eq!(bits(&packed_l.logp), bits(&l));
    assert_eq!(packed_w.lse.unwrap().shape(), [5]);
    assert!(packed_l.lse.is_none());
    let loss = preference_batch_loss(&model, &batch, &cfg, None).unwrap();
    assert_eq!(
        bits(&loss),
        [weighted_oracle(
            &w.to_vec().unwrap(),
            &l.to_vec().unwrap(),
            cfg,
            dev
        )]
    );

    let r = Array::from_slice(&[1.0, 2.0], &[2], dev).unwrap();
    let err = preference_batch_loss(&model, &batch, &cfg, Some((&r, &r))).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(s) if s == "dpo-train: token reference scores require a token reference cache")
    );
    let mut tr = DpoTrainer::new(&model, cfg, 1e-3, 0.0).unwrap();
    let one = PreferenceBatch::new_weighted(vec![weighted[0].clone()], 0).unwrap();
    tr.accumulate(&mut model, &batch).unwrap();
    tr.accumulate(&mut model, &one).unwrap();
    let (grads, accum_loss, count) = tr.accumulated().unwrap();
    assert_eq!(count, 3);
    let grads: Vec<_> = grads.iter().map(bits).collect();
    let stats = tr.apply(&mut model).unwrap();
    assert_eq!(bits(&accum_loss), [stats.loss.to_bits()]);
    (stats.loss.to_bits(), grads, snapshot(&model, &tr))
}

fn head_replays(dev: Device) -> Vec<Vec<u32>> {
    let mut model = build_pref_model(false, dev);
    let h = Array::from_slice(
        &(0..D * 5)
            .map(|i| (i % 11) as f32 * 0.0625 - 0.25)
            .collect::<Vec<_>>(),
        &[5, D],
        dev,
    )
    .unwrap()
    .try_astype(Dtype::BF16)
    .unwrap();
    let bias = Array::scalar(0.125, dev)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap()
        .try_broadcast_to(&[V])
        .unwrap();
    let ids = [1, 2, 1, 12, 3];
    let idx = Array::from_indices(&ids, &[5], dev).unwrap();
    let w = match model.lm_head.take().unwrap() {
        Linear::Dense { w, .. } => w,
        _ => panic!("expected dense head fixture"),
    };
    let (wq, scales, biases) = quantize(&w, D, 4).unwrap();
    let mut blocks = Vec::new();
    for row in 0..V {
        blocks.extend_from_slice(&0x2400u16.to_le_bytes());
        blocks.extend((0..D).map(|i| ((i + row) % 17) as u8));
    }
    let gguf =
        GgufWeight::from_blocks(&blocks, reference::gguf::GgufFormat::Q8_0, &[V, D], dev).unwrap();
    model.muse = Some(Box::new(MuseExtra {
        config: MuseConfig {
            sliding_window: 0,
            is_swa: Vec::new(),
            rope_freq_base_swa: 10_000.0,
            post_norm_eps: 1e-8,
            logit_scale: Some(0.5),
            final_logit_softcapping: 2.0,
        },
        layers: Vec::new(),
    }));
    let mut result = Vec::new();
    for head in [
        Linear::Dense {
            w,
            bias: Some(bias.clone()),
        },
        Linear::Quantized {
            wq,
            scales,
            biases,
            group: D,
            bits: 4,
            bias: Some(bias.clone()),
        },
        Linear::Gguf {
            w: gguf,
            bias: Some(bias.clone()),
        },
    ] {
        model.lm_head = Some(head);
        let seed = Array::from_slice(&[0.25, -0.5, 0.125, 1.0, -0.75], &[5], dev).unwrap();
        for (primary, lse) in [(true, false), (false, true), (true, true)] {
            let seeds = if primary && lse {
                vec![seed.clone(), seed.try_neg().unwrap()]
            } else {
                vec![seed.clone()]
            };
            let (actual_o, actual_g) = vjp(
                |p| {
                    let (logp, row_lse) = target_log_probs(&model, &p[0], &ids, lse)?;
                    Ok(primary.then_some(logp).into_iter().chain(row_lse).collect())
                },
                std::slice::from_ref(&h),
                &seeds,
            )
            .unwrap();
            let (expected_o, expected_g) = vjp(
                |p| {
                    let logits = model.logits_from_hidden(&p[0])?.try_astype(Dtype::F32)?;
                    literal_scores(&logits, &idx, primary, lse)
                },
                std::slice::from_ref(&h),
                &seeds,
            )
            .unwrap();
            for (actual, expected) in actual_o
                .iter()
                .chain(&actual_g)
                .zip(expected_o.iter().chain(&expected_g))
            {
                assert_eq!(bits(actual), bits(expected));
                result.push(bits(actual));
            }
        }
    }
    result
}

fn apo_slopes(dev: Device) -> Vec<Vec<u32>> {
    let model = |bias| {
        let mut model = build_pref_model(false, dev);
        let w = Array::from_slice(&[0.0; D * 2], &[2, D], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        model.lm_head = Some(Linear::Dense {
            w,
            bias: Some(bias),
        });
        model
    };
    let batch =
        PreferenceBatch::single(PreferencePair::new(1, vec![4, 0], vec![4, 1]).unwrap()).unwrap();
    let cfg = DpoConfig::apo_down(1.0);
    let ref_w = Array::from_slice(&[0.75], &[1], dev).unwrap();
    let ref_l = Array::from_slice(&[0.375], &[1], dev).unwrap();
    let bias = |delta| {
        Array::from_slice(&[delta, 0.0], &[2], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap()
    };
    let variable = bias(0.0);
    let off = model(variable.clone());
    let (off_loss, off_grad) = value_and_grad(
        |_| preference_batch_loss(&off, &batch, &cfg, Some((&ref_w, &ref_l))),
        &[variable],
    )
    .unwrap();
    let slope = off_grad[0].to_vec().unwrap()[0];
    let loss_at = |delta| {
        preference_batch_loss(&model(bias(delta)), &batch, &cfg, Some((&ref_w, &ref_l)))
            .unwrap()
            .to_vec()
            .unwrap()[0]
    };
    let step = 1.0 / 256.0;
    let numerical = (loss_at(step) - loss_at(-step)) / (2.0 * step);
    assert_eq!(slope.is_sign_negative(), numerical.is_sign_negative());
    assert!((slope - numerical).abs() <= 5e-4, "{slope} != {numerical}");
    vec![bits(&off_loss), bits(&off_grad[0])]
}

fn apo_anchor_and_routes(dev: Device, sequential: bool) -> StepBits {
    let dataset = pairs(false);
    let b0 = PreferenceBatch::new(vec![dataset[0].clone()], 0).unwrap();
    let b1 = PreferenceBatch::new(vec![dataset[1].clone()], 0).unwrap();
    let cfg = DpoConfig::apo_down(1.0);

    let make = || {
        let mut model = build_pref_model(false, dev);
        make_adapter(&mut model, 0.125);
        if sequential {
            model
                .apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false]))
                .unwrap();
        }
        model
    };
    let mut attached = make();
    let attached_refs = compute_ref_nlls_with_mode(
        &mut attached,
        &dataset,
        0,
        RefPolicyMode::AttachedInitAdapter,
    )
    .unwrap();
    check_apo_down_step0(
        &mut attached,
        &dataset,
        [0, 1, 0],
        0,
        cfg.beta,
        &attached_refs,
    )
    .unwrap();
    let mut w = attached_refs.0.to_vec().unwrap();
    w[1] = ops::add(w[1], 0.125);
    let poisoned = (
        Array::from_slice(&w, &[2], dev).unwrap(),
        attached_refs.1.clone(),
    );
    let ref_single = |a: &Array| a.try_slice(0, 1, 2).unwrap();
    let hidden_mismatch_loss = preference_batch_loss(
        &attached,
        &b1,
        &cfg,
        Some((&ref_single(&poisoned.0), &ref_single(&poisoned.1))),
    )
    .unwrap();
    assert_eq!(bits(&hidden_mismatch_loss), [0]);
    let tr = DpoTrainer::new(&attached, cfg, 1e-3, 0.0).unwrap();
    let before = snapshot(&attached, &tr);
    let outcome = check_apo_down_step0(&mut attached, &dataset, [0, 0, 1], 0, cfg.beta, &poisoned);
    assert!(matches!(outcome, Err(Error::InvalidArgument(s)) if s ==
        "dpo-train: APO-Down step-0 chosen reward differs from zero for pair 2 (tolerance 5e-3)"));
    assert_eq!(snapshot(&attached, &tr), before);
    assert_eq!(tr.dropout_step(), 0);
    for (offset, valid) in [(0.004, true), (0.006, false), (f32::INFINITY, false)] {
        let mut values = attached_refs.1.to_vec().unwrap();
        values[0] = ops::add(values[0], offset);
        let refs = (
            attached_refs.0.clone(),
            Array::from_slice(&values, &[2], dev).unwrap(),
        );
        let result = check_apo_down_step0(&mut attached, &dataset, [0], 0, cfg.beta, &refs);
        if valid {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(Error::InvalidArgument(s)) if s ==
                "dpo-train: APO-Down step-0 rejected reward differs from zero for pair 1 (tolerance 5e-3)"));
        }
    }

    let mut indexed = make();
    let refs =
        compute_ref_nlls_with_mode(&mut indexed, &dataset, 0, RefPolicyMode::BaseDetached).unwrap();
    let mut live = make();
    let mut tl = DpoTrainer::new(&live, cfg, 1e-3, 0.0).unwrap();
    let mut ti = DpoTrainer::new(&indexed, cfg, 1e-3, 0.0)
        .unwrap()
        .with_ref_cache(refs.0, refs.1)
        .unwrap();
    for (batch, index) in [(&b1, 1), (&b0, 0), (&b1, 1)] {
        ti.accumulate_indexed(&mut indexed, batch, &[index])
            .unwrap();
        tl.accumulate(&mut live, batch).unwrap();
    }
    let (ig, il, n) = ti.accumulated().unwrap();
    let (lg, ll, _) = tl.accumulated().unwrap();
    assert_eq!(n, 3);
    assert_eq!(bits(&il), bits(&ll));
    let grads: Vec<_> = ig.iter().map(bits).collect();
    assert_eq!(grads, lg.iter().map(bits).collect::<Vec<_>>());
    let si = ti.apply(&mut indexed).unwrap();
    let sl = tl.apply(&mut live).unwrap();
    assert_eq!(si.loss.to_bits(), sl.loss.to_bits());
    let leaves = snapshot(&indexed, &ti);
    assert_eq!(leaves, snapshot(&live, &tl));
    (si.loss.to_bits(), grads, leaves)
}

fn nonfinite_rollback(dev: Device) {
    let mut model = build_pref_model(false, dev);
    make_adapter(&mut model, 0.0);
    let weighted = PreferenceBatch::new_weighted(weighted_pairs(true), 0).unwrap();
    let mut tr = DpoTrainer::new(&model, DpoConfig::token_weighted(2.0, 0.5), 1e-3, 0.0).unwrap();
    let before = snapshot(&model, &tr);
    let original = model.lm_head.take().unwrap();
    let Linear::Dense { w, .. } = &original else {
        panic!("dense fixture")
    };
    model.lm_head = Some(Linear::Dense {
        w: w.clone(),
        bias: Some(
            Array::scalar(f32::INFINITY, dev)
                .unwrap()
                .try_astype(w.dtype())
                .unwrap(),
        ),
    });
    assert!(
        matches!(tr.step_batch(&mut model, &weighted), Err(Error::InvalidArgument(s)) if s ==
        "dpo-train: non-finite preference operands for pair 1, chosen")
    );
    assert_eq!(snapshot(&model, &tr), before);
    assert_eq!(tr.dropout_step(), 0);
    assert!(tr.accumulated().is_err());
    let w = Array::from_slice(&[0.0; D * 2], &[2, D], dev)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    let bias = Array::from_slice(&[0.0, 2.0], &[2], dev)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    model.lm_head = Some(Linear::Dense {
        w,
        bias: Some(bias),
    });
    let p = WeightedPreferencePair::new(
        PreferencePair::new(1, vec![1, 0], vec![1, 1]).unwrap(),
        vec![1.0],
        vec![1.0],
        8,
    )
    .unwrap();
    let weighted = PreferenceBatch::new_weighted(vec![p], 0).unwrap();
    tr.config = DpoConfig::token_weighted(f32::from_bits(252 << 23), f32::MAX);
    assert!(
        matches!(tr.step_batch(&mut model, &weighted), Err(Error::InvalidArgument(s)) if s ==
        "dpo-train: non-finite preference operands for pair 8, pair")
    );
    assert_eq!(snapshot(&model, &tr), before);
    assert_eq!(tr.dropout_step(), 0);
    assert!(tr.accumulated().is_err());
}

fn exact_tolerance_edges(dev: Device) {
    let mut model = build_pref_model(false, dev);
    let w = Array::from_slice(&[0.0; D], &[1, D], dev)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    model.lm_head = Some(Linear::Dense { w, bias: None });
    make_adapter(&mut model, 0.125);
    let pairs = [PreferencePair::new(1, vec![1, 0], vec![1, 0]).unwrap()];
    let boundary = 5e-3f32.to_bits();
    for (reward, passes) in [
        (boundary - 1, true),
        (boundary, true),
        (boundary + 1, false),
    ] {
        let r = Array::from_slice(&[f32::from_bits(reward)], &[1], dev).unwrap();
        let zero = Array::from_slice(&[0.0], &[1], dev).unwrap();
        for (refs, side) in [
            ((r.clone(), zero.clone()), "chosen"),
            ((zero, r), "rejected"),
        ] {
            let result = check_apo_down_step0(&mut model, &pairs, [0], 0, 1.0, &refs);
            if passes {
                result.unwrap();
            } else {
                let want = format!(
                    "dpo-train: APO-Down step-0 {side} reward differs from zero for pair 1 (tolerance 5e-3)"
                );
                assert!(matches!(result, Err(Error::InvalidArgument(s)) if s == want));
            }
        }
    }
}

pub(super) fn run() {
    let _chunk = Chunk::force(3);
    let clean = weighted_pairs(false);
    assert_eq!(
        weights_sha256(&clean),
        weights_sha256(&weighted_pairs(true))
    );
    let shifted = WeightedPreferencePair::new(
        clean[0].pair().clone(),
        vec![0.0, 1.0, 0.25],
        vec![0.0, 2.0],
        1,
    )
    .unwrap();
    assert_ne!(
        weights_sha256(&clean),
        weights_sha256(&[shifted, clean[1].clone()])
    );

    assert_eq!(
        replay::large_tie_and_edges(Device::Cpu),
        replay::large_tie_and_edges(Device::Gpu)
    );
    assert_eq!(head_replays(Device::Cpu), head_replays(Device::Gpu));
    for (w, b) in [(Dtype::F32, Dtype::F32), (Dtype::BF16, Dtype::F32), (Dtype::F32, Dtype::BF16)] {
        assert_eq!(replay::dense_active_head(Device::Cpu, w, b), replay::dense_active_head(Device::Gpu, w, b));
    }
    assert_eq!(replay::mixed_projection(Device::Cpu), replay::mixed_projection(Device::Gpu));
    assert_eq!(replay::apo_anchor_slopes(Device::Cpu), replay::apo_anchor_slopes(Device::Gpu));
    assert_eq!(apo_slopes(Device::Cpu), apo_slopes(Device::Gpu));
    let joint_weighted = weighted_training(Device::Cpu, false);
    let joint_apo = apo_anchor_and_routes(Device::Cpu, false);
    assert_eq!(joint_weighted, weighted_training(Device::Cpu, true));
    assert_eq!(joint_apo, apo_anchor_and_routes(Device::Cpu, true));
    for sequential in [false, true] {
        assert_eq!(
            weighted_training(Device::Cpu, sequential),
            weighted_training(Device::Gpu, sequential)
        );
        assert_eq!(
            apo_anchor_and_routes(Device::Cpu, sequential),
            apo_anchor_and_routes(Device::Gpu, sequential)
        );
    }
    for dev in [Device::Cpu, Device::Gpu] {
        nonfinite_rollback(dev);
        refusals::apo_reference_geometry(dev);
        for sequential in [false, true] {
            refusals::apo_overflow_rollback(dev, sequential);
            refusals::weighted_v1_references(dev, sequential);
        }
        exact_tolerance_edges(dev);
    }
}
