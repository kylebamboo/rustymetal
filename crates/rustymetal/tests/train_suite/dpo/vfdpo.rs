use super::{D, build_pref_model};
use reference::{ops, reduce};
use rustymetal::dpo::{
    DpoConfig, DpoStepStats, DpoTrainer, PreferenceBatch, PreferencePair, RolloutSchedule,
    VfdpoRolloutSpec, VfdpoStepMetrics, compute_ref_nlls, vfdpo_test_support,
};
use rustymetal::lora::checkpoint::{
    ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective, ResumeExpectations, TrainerCheckpointMeta,
};
use rustymetal::lora::{LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig};
use rustymetal::nn::{LlamaModel, SacDecoderFamily, TrainingCheckpointSchedule};
use rustymetal::optim::{LrSchedule, LrScheduleKind, grad_norm};
use rustymetal::random::{Key, categorical};
use rustymetal::{Array, AttnImpl, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl};
use std::sync::atomic::Ordering;

const BETA: f32 = 0.5;
const TEMP: f32 = 0.75;
const ALPHA: f32 = 0.04;
const LR: f32 = 0.001;

struct ForceChunk(usize);

impl Drop for ForceChunk {
    fn drop(&mut self) {
        LOSS_CHUNK_ROWS_FORCE.store(self.0, Ordering::Relaxed);
    }
}

fn rows() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(2, vec![1, 4, 5, 2], vec![1, 4, 7, 11, 9, 3, 19]).unwrap(),
        PreferencePair::new(1, vec![6, 10, 14, 21, 15], vec![6, 27, 31]).unwrap(),
    ]
}

fn new_model(device: Device, install: bool) -> LlamaModel {
    let mut model = build_pref_model(false, device);
    model.max_position_embeddings = Some(64);
    model
        .apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false]))
        .unwrap();
    if install {
        let cfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            seed: 13,
            dropout: 0.125,
            ..LoraConfig::all_linear()
        };
        LoraAdapter::new(&model, cfg)
            .unwrap()
            .install_into(&mut model)
            .unwrap();
        DpoTrainer::new(&model, DpoConfig::simpo(2.0, 0.5), LR, 0.0)
            .unwrap()
            .step_pair(&mut model, rows().remove(0))
            .unwrap();
    }
    model
}

fn settings(schedule: RolloutSchedule) -> VfdpoRolloutSpec {
    VfdpoRolloutSpec {
        alpha_bits: ALPHA.to_bits(),
        per_step: 2,
        max_tokens: 4,
        temp_bits: TEMP.to_bits(),
        schedule,
        stop_ids: Vec::new(),
        seed: 19,
        fast_schedule_id: (schedule == RolloutSchedule::Fast)
            .then(|| VfdpoRolloutSpec::current_fast_schedule_id(Device::Gpu).unwrap()),
    }
}

fn scalar(a: &Array) -> f32 {
    a.to_vec().unwrap()[0]
}

fn logits(model: &LlamaModel, prefix: &[u32]) -> Array {
    let rows = model
        .hidden_states(prefix)
        .unwrap()
        .try_reshape(&[prefix.len(), D])
        .unwrap();
    model
        .logits_from_hidden(&rows.try_slice(0, prefix.len() - 1, prefix.len()).unwrap())
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
}

fn partition(logits: &Array, temperature: f32) -> (Array, Array, Array) {
    let t = Array::scalar(temperature, logits.device()).unwrap();
    let scaled = logits.try_binary(&t, BinaryOp::Div).unwrap();
    let peak = scaled.try_max_axes(&[-1], true).unwrap();
    let shifted = scaled.try_binary(&peak, BinaryOp::Sub).unwrap();
    let log_mass = shifted
        .try_exp()
        .unwrap()
        .try_sum_axes(&[-1], true)
        .unwrap()
        .try_log()
        .unwrap();
    let logp = shifted.try_binary(&log_mass, BinaryOp::Sub).unwrap();
    (
        shifted,
        logp,
        peak.try_binary(&log_mass, BinaryOp::Add).unwrap(),
    )
}

#[derive(Clone, Debug)]
struct Sample {
    prefix: Vec<u32>,
    token: u32,
    logp: f32,
}

fn sample_slots(model: &mut LlamaModel, spec: &VfdpoRolloutSpec, step: u32) -> Vec<Vec<Sample>> {
    let modes = (model.exec_mode, model.attn_impl, model.matmul_impl);
    let schedule = model.training_checkpoint_schedule();
    model
        .apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(0))
        .unwrap();
    if spec.schedule == RolloutSchedule::Fast {
        (model.exec_mode, model.attn_impl, model.matmul_impl) =
            (ExecMode::Fast, AttnImpl::Flash, MatmulImpl::Fast);
    }
    let pairs = rows();
    let slots = pairs
        .iter()
        .enumerate()
        .map(|(slot, pair)| {
            let mut prefix = pair.chosen_tokens[..pair.prompt_len].to_vec();
            let mut samples = Vec::new();
            let mut cache = model.new_cache();
            for h in 0..spec.max_tokens {
                let raw = if spec.schedule == RolloutSchedule::Fast {
                    let start = if h == 0 { 0 } else { prefix.len() - 1 };
                    model
                        .forward(&prefix[start..], &mut cache, true)
                        .unwrap()
                        .try_astype(Dtype::F32)
                        .unwrap()
                } else {
                    logits(model, &prefix)
                };
                let (shifted, logps, _) = partition(&raw, TEMP);
                let key = Key::new(spec.seed)
                    .fold_in(0x56464450)
                    .fold_in(step)
                    .fold_in(slot as u32)
                    .fold_in(h);
                let token = categorical(&shifted, key).unwrap().to_bits().unwrap()[0];
                let logp = logps.to_vec().unwrap()[token as usize];
                samples.push(Sample {
                    prefix: prefix.clone(),
                    token,
                    logp,
                });
                prefix.push(token);
                if spec.stop_ids.contains(&token) {
                    break;
                }
            }
            samples
        })
        .collect();
    (model.exec_mode, model.attn_impl, model.matmul_impl) = modes;
    model.apply_checkpoint_schedule(schedule).unwrap();
    slots
}

fn choose_exact_settings(model: &mut LlamaModel) -> VfdpoRolloutSpec {
    let mut spec = settings(RolloutSchedule::Exact);
    for seed in 0..128 {
        spec.seed = seed;
        let slots = sample_slots(model, &spec, 0);
        let stop = slots[0][0].token;
        if slots[1].iter().all(|s| s.token != stop) {
            spec.stop_ids.push(stop);
            return spec;
        }
    }
    panic!("fixture could not produce unequal EOS and horizon trajectories")
}

fn make_trainer(model: &LlamaModel, refs: &(Array, Array), spec: &VfdpoRolloutSpec) -> DpoTrainer {
    DpoTrainer::new(model, DpoConfig::vfdpo(BETA, 0.125), LR, 0.0)
        .unwrap()
        .with_ref_cache(refs.0.clone(), refs.1.clone())
        .unwrap()
        .with_vfdpo_spec(model, spec.clone())
        .unwrap()
}

fn snapshot(model: &LlamaModel, trainer: &DpoTrainer) -> (u32, u32, Vec<Vec<u32>>) {
    let bits = model
        .adapter
        .as_ref()
        .unwrap()
        .params()
        .iter()
        .chain(trainer.optimizer().state())
        .map(|a| a.to_bits().unwrap())
        .collect();
    (trainer.optimizer().steps(), trainer.dropout_step(), bits)
}

fn offline_and_online_oracle(
    model: &mut LlamaModel,
    refs: &(Array, Array),
    batches: &[(PreferenceBatch, Vec<usize>)],
    spec: &VfdpoRolloutSpec,
    slots: &[Vec<Sample>],
) -> (u32, u32, Vec<Vec<u32>>, VfdpoStepMetrics) {
    let mut offline = make_trainer(model, refs, spec);
    for (batch, indices) in batches {
        offline.accumulate_indexed(model, batch, indices).unwrap();
    }
    let (off, loss_off, _) = offline.accumulated().unwrap();

    let base = new_model(model.device, false);
    let params = model.adapter.as_ref().unwrap().params();
    let n = slots.iter().map(Vec::len).sum::<usize>();
    let inv_n = ops::div(1.0, n as f32);
    let mut total = None::<Vec<Array>>;
    let mut penalties = Vec::new();
    let mut drift = Vec::new();
    let mut same_row_penalties = Vec::new();
    let mut distinct_reference = false;
    for slot in slots {
        let lse = slot
            .iter()
            .map(|x| scalar(&partition(&logits(model, &x.prefix), 1.0).2))
            .collect::<Vec<_>>();
        for (h, x) in slot.iter().enumerate() {
            let policy = logits(model, &x.prefix);
            let temp_logp = partition(&policy, TEMP).1.to_vec().unwrap()[x.token as usize];
            if spec.schedule == RolloutSchedule::Exact {
                assert_eq!(temp_logp.to_bits(), x.logp.to_bits());
            }
            drift.push(ops::sub(x.logp, temp_logp));
            let z = policy.to_vec().unwrap()[x.token as usize];
            let r = partition(&logits(&base, &x.prefix), 1.0)
                .1
                .to_vec()
                .unwrap()[x.token as usize];
            let unit_policy_logp = partition(&policy, 1.0).1.to_vec().unwrap()[x.token as usize];
            distinct_reference |= r.to_bits() != unit_policy_logp.to_bits();
            let q_minus_r = ops::sub(ops::mul(BETA, z), ops::mul(BETA, r));
            let v = lse.get(h + 1).map_or(0.0, |&l| ops::mul(BETA, l));
            let e = ops::sub(q_minus_r, v);
            penalties.push(ops::mul(e, e));
            let same = ops::sub(q_minus_r, ops::mul(BETA, lse[h]));
            same_row_penalties.push(ops::mul(same, same));
            let scaled_e = ops::mul(ops::mul(ALPHA, inv_n), e);
            let seed =
                Array::scalar(ops::mul(ops::add(scaled_e, scaled_e), BETA), model.device).unwrap();
            let (_, grads) = rustymetal::grad::vjp(
                |_| {
                    let idx = Array::from_indices(&[x.token], &[1], model.device)?;
                    Ok(vec![
                        logits(model, &x.prefix)
                            .try_take_along_last(&idx)?
                            .try_reshape(&[])?,
                    ])
                },
                &params,
                &[seed],
            )
            .unwrap();
            let combined = match total {
                Some(total) => total
                    .iter()
                    .zip(grads)
                    .map(|(a, b)| a.try_binary(&b, BinaryOp::Add).unwrap())
                    .collect(),
                None => grads,
            };
            rustymetal::eval(&combined.iter().rev().collect::<Vec<_>>()).unwrap();
            total = Some(combined);
        }
    }
    assert!(
        distinct_reference,
        "the attached policy must differ from the frozen base"
    );
    assert_ne!(
        penalties, same_row_penalties,
        "same-row bootstrap changes the residual"
    );
    let penalty = reduce::sum_row_f32(&penalties);
    let online = ops::mul(ALPHA, ops::mul(penalty, inv_n));
    assert_ne!(
        online.to_bits(),
        ops::mul(ALPHA, ops::mul(penalty, 0.5)).to_bits()
    );
    let loss = ops::add(scalar(&loss_off), online);
    let grads = off
        .iter()
        .zip(total.unwrap())
        .map(|(a, b)| a.try_binary(&b, BinaryOp::Add).unwrap())
        .collect::<Vec<_>>();
    let norm = scalar(&grad_norm(&grads).unwrap());
    let mut opt = offline.adamw().unwrap().clone();
    let masters = opt.step(&params, &grads).unwrap();
    let bits = masters
        .iter()
        .chain(opt.state())
        .map(|a| a.to_bits().unwrap())
        .collect();
    let mean = ops::mul(reduce::sum_row_f32(&drift), inv_n);
    let mut abs = drift.into_iter().map(f32::abs).collect::<Vec<_>>();
    abs.sort_unstable_by(f32::total_cmp);
    let metrics = VfdpoStepMetrics {
        n,
        schedule: spec.schedule,
        temperature: TEMP,
        kl_t1_t2_est: mean,
        p99_abs_logp_drift: abs[n - n / 100 - 1],
    };
    (loss.to_bits(), norm.to_bits(), bits, metrics)
}

fn compare_metrics(actual: VfdpoStepMetrics, expected: VfdpoStepMetrics) {
    assert_eq!(actual, expected);
    assert_eq!(actual.temperature.to_bits(), expected.temperature.to_bits());
    assert_eq!(
        actual.kl_t1_t2_est.to_bits(),
        expected.kl_t1_t2_est.to_bits()
    );
    assert_eq!(
        actual.p99_abs_logp_drift.to_bits(),
        expected.p99_abs_logp_drift.to_bits()
    );
}

fn changed_fast_thresholds() -> rustymetal::T1ThresholdsGuard {
    let mut thresholds = rustymetal::active_t1_thresholds();
    thresholds.t1_gemm_min_m = if thresholds.t1_gemm_min_m == 5 { 6 } else { 5 };
    rustymetal::T1ThresholdsGuard::new(thresholds).unwrap()
}

fn assert_runtime_mismatch<T>(result: rustymetal::Result<T>) {
    assert!(matches!(
        result,
        Err(Error::InvalidArgument(s)) if s == ERR_PREFERENCE_OBJECTIVE_MISMATCH
    ));
}

fn cancel_fast_rollout(model: &mut LlamaModel, trainer: &mut DpoTrainer, batch: &PreferenceBatch) {
    let schedule = model.training_checkpoint_schedule();
    let before = snapshot(model, trainer);
    let live_before = rustymetal::alloc::live_bytes();
    let mut visited = Vec::new();
    let err = trainer
        .step_batch_indexed_with_rollout_cancel(model, batch, &[0, 1], |slot, h| {
            visited.push((slot, h));
            (slot, h) == (1, 1)
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(s) if s == "dpo-train: non-finite or empty vfDPO rollout")
    );
    assert_eq!(visited, [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]);
    assert_eq!(rustymetal::alloc::live_bytes(), live_before);
    assert_eq!(model.exec_mode, ExecMode::Exact);
    assert_eq!(model.attn_impl, AttnImpl::Exact);
    assert_eq!(model.matmul_impl, MatmulImpl::Exact);
    assert_eq!(
        model.training_checkpoint_schedule(),
        schedule,
        "after cancellation"
    );
    assert_eq!(
        snapshot(model, trainer),
        before,
        "cancelled step changed trainer state"
    );
}

fn check_schedule(dev: Device, spec: &VfdpoRolloutSpec, root: &std::path::Path) -> Vec<Vec<u32>> {
    let mut model = new_model(dev, true);
    let refs = compute_ref_nlls(&mut model, &rows(), 0).unwrap();
    let batch = PreferenceBatch::new(rows(), 0).unwrap();
    let mut trainer = make_trainer(&model, &refs, spec);
    let before = snapshot(&model, &trainer);
    let original_schedule = model.training_checkpoint_schedule();

    if spec.schedule == RolloutSchedule::Fast {
        {
            let _changed = changed_fast_thresholds();
            assert_runtime_mismatch(trainer.step_batch_indexed(&mut model, &batch, &[0, 1]));
            assert_runtime_mismatch(
                DpoTrainer::new(&model, trainer.config, LR, 0.0).unwrap()
                    .with_vfdpo_spec(&model, spec.clone())
            );
        }
        assert_eq!(before, snapshot(&model, &trainer));
        assert_eq!(model.training_checkpoint_schedule(), original_schedule);
        cancel_fast_rollout(&mut model, &mut trainer, &batch);
    }

    let slots = sample_slots(&mut model, spec, 0);
    if spec.schedule == RolloutSchedule::Exact {
        assert_eq!(
            [slots[0].len(), slots[1].len()],
            [1, spec.max_tokens as usize]
        );
    }
    let expected = offline_and_online_oracle(
        &mut model,
        &refs,
        &[(batch.clone(), vec![0, 1])],
        spec,
        &slots,
    );
    let stats = trainer
        .step_batch_indexed(&mut model, &batch, &[0, 1])
        .unwrap();
    assert_eq!(stats.loss.to_bits(), expected.0);
    assert_eq!(stats.grad_norm.to_bits(), expected.1);
    assert_eq!(snapshot(&model, &trainer).2, expected.2);
    compare_metrics(stats.vfdpo.unwrap(), expected.3);
    assert_eq!(model.training_checkpoint_schedule(), original_schedule);
    if spec.schedule == RolloutSchedule::Exact {
        assert_eq!(expected.3.kl_t1_t2_est.to_bits(), 0);
        assert_eq!(expected.3.p99_abs_logp_drift.to_bits(), 0);
    }

    let cfg = trainer.config;
    let objective = PreferenceObjective::Vfdpo {
        beta_bits: cfg.beta.to_bits(),
        label_smoothing_bits: cfg.label_smoothing.to_bits(),
        init_adapter_sha256: "none".into(),
        rollout: spec.clone(),
    };
    let digest = "0".repeat(64);
    let schedule = LrSchedule::new(LrScheduleKind::Constant, LR, 0.0, 0, 2).unwrap();
    let meta = TrainerCheckpointMeta {
        base_model_sha256: digest.clone(),
        tokenizer_sha256: digest.clone(),
        dataset_sha256: digest.clone(),
        uses_external_data: true,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 2,
        accum: 1,
        next_example_idx: 2,
        dataset_len: 2,
        schedule,
        train_plan: Some(rustymetal::lora::checkpoint::SavedTrainPlan::from_schedule(
            original_schedule.clone(),
        )),
    };
    trainer
        .save_checkpoint_with_objective(root, &model, &meta, None, Some(&objective))
        .unwrap();
    let resumed_device = match (spec.schedule, dev) {
        (RolloutSchedule::Fast, _) => dev,
        (RolloutSchedule::Exact, Device::Cpu) => Device::Gpu,
        (RolloutSchedule::Exact, _) => Device::Cpu,
    };
    let mut resumed_model = new_model(resumed_device, false);
    let expect = ResumeExpectations::new(digest.clone(), digest.clone(), digest, 2);
    if spec.schedule == RolloutSchedule::Fast {
        let mut cpu_model = new_model(Device::Cpu, false);
        assert_runtime_mismatch(DpoTrainer::from_checkpoint_with_objective(
            root, &mut cpu_model, cfg, &expect, Some(&objective),
        ));
        assert!(cpu_model.adapter.is_none());
        let _changed = changed_fast_thresholds();
        assert_runtime_mismatch(DpoTrainer::from_checkpoint_with_objective(
            root, &mut resumed_model, cfg, &expect, Some(&objective),
        ));
        assert!(resumed_model.adapter.is_none());
        assert_eq!(resumed_model.exec_mode, ExecMode::Exact);
        assert_eq!(resumed_model.training_checkpoint_schedule(), original_schedule);
    }
    let state = DpoTrainer::from_checkpoint_with_objective(
        root,
        &mut resumed_model,
        cfg,
        &expect,
        Some(&objective),
    )
    .unwrap();
    assert_eq!(state.completed_steps, 1);
    let resumed_refs = compute_ref_nlls(&mut resumed_model, &rows(), 0).unwrap();
    let mut resumed = state
        .trainer
        .with_ref_cache(resumed_refs.0, resumed_refs.1)
        .unwrap();
    assert_eq!(
        snapshot(&model, &trainer),
        snapshot(&resumed_model, &resumed)
    );
    let expected_draws = sample_slots(&mut model, spec, 1);
    let resumed_draws = sample_slots(&mut resumed_model, spec, 1);
    let tokens = |slots: &[Vec<Sample>]| {
        slots
            .iter()
            .flatten()
            .map(|s| (s.token, s.logp.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(tokens(&expected_draws), tokens(&resumed_draws));
    if spec.schedule == RolloutSchedule::Exact {
        assert!(!trainer.optimizer().state().is_empty());
        let committed = snapshot(&model, &trainer);
        let err = vfdpo_test_support::with_mismatched_sample_temperature(1.0, || {
            trainer.step_batch_indexed(&mut model, &batch, &[0, 1])
        }).unwrap_err();
        assert!(matches!(
            err,
            Error::InvalidArgument(s) if s == "dpo-train: Exact rollout log-probability parity failed"
        ));
        assert_eq!(snapshot(&model, &trainer), committed);
        assert_eq!(model.training_checkpoint_schedule(), original_schedule);
    } else {
        // The synthetic Qwen3 models come from in-memory weights, so tag their decoder family.
        model = model.with_sac_family(SacDecoderFamily::Qwen3);
        resumed_model = resumed_model.with_sac_family(SacDecoderFamily::Qwen3);
        for model in [&mut model, &mut resumed_model] {
            assert!(model.supports_sac());
            model.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
            assert_eq!(model.training_checkpoint_schedule(), TrainingCheckpointSchedule::Sac);
        }
        assert_eq!((resumed.optimizer().steps(), resumed.dropout_step()), (1, 1));
        assert!(!resumed.optimizer().state().is_empty());
        cancel_fast_rollout(&mut resumed_model, &mut resumed, &batch);
    }
    let uninterrupted = trainer
        .step_batch_indexed(&mut model, &batch, &[0, 1])
        .unwrap();
    let continued = resumed
        .step_batch_indexed(&mut resumed_model, &batch, &[0, 1])
        .unwrap();
    assert_eq!(uninterrupted.loss.to_bits(), continued.loss.to_bits());
    assert_eq!(
        snapshot(&model, &trainer),
        snapshot(&resumed_model, &resumed)
    );
    if spec.schedule == RolloutSchedule::Fast {
        let stats_bits = |stats: &DpoStepStats| {
            [
                stats.grad_norm, stats.chosen_reward, stats.rejected_reward, stats.margin,
                stats.reward_acc, stats.max_lora_frob, stats.max_lora_rms_frob,
            ].map(f32::to_bits)
        };
        assert_eq!(stats_bits(&continued), stats_bits(&uninterrupted));
        assert_eq!(continued.pairs, uninterrupted.pairs);
        assert_eq!(continued.clamped_lora_modules, uninterrupted.clamped_lora_modules);
        compare_metrics(continued.vfdpo.unwrap(), uninterrupted.vfdpo.unwrap());
        assert_eq!((resumed.optimizer().steps(), resumed.dropout_step()), (2, 2));
        assert_eq!(resumed_model.training_checkpoint_schedule(), TrainingCheckpointSchedule::Sac);
        return expected.2;
    }
    let mut accumulated_model = new_model(dev, true);
    let refs = compute_ref_nlls(&mut accumulated_model, &rows(), 0).unwrap();
    let mut accumulated = make_trainer(&accumulated_model, &refs, spec);
    let batches = rows()
        .into_iter()
        .enumerate()
        .map(|(i, p)| (PreferenceBatch::single(p).unwrap(), vec![i]))
        .collect::<Vec<_>>();
    let expected = offline_and_online_oracle(&mut accumulated_model, &refs, &batches, spec, &slots);
    let actual = accumulated
        .step_accum_indexed(&mut accumulated_model, &batches)
        .unwrap();
    assert_eq!(
        (actual.loss.to_bits(), actual.grad_norm.to_bits()),
        (expected.0, expected.1)
    );
    compare_metrics(actual.vfdpo.unwrap(), expected.3);
    assert_eq!(snapshot(&accumulated_model, &accumulated).2, expected.2);

    let mut result = snapshot(&model, &trainer).2;
    result.push(vec![stats.loss.to_bits(), uninterrupted.loss.to_bits()]);
    result.push(
        tokens(&slots)
            .into_iter()
            .flat_map(|(id, logp)| [id, logp])
            .collect(),
    );
    result
}

#[test]
#[cfg(target_os = "macos")]
fn fast_rollout_disables_m5_tensor_ops() {
    use rustymetal::{
        M5TensorOverrideGuard, T1Thresholds, T1ThresholdsGuard, m5_tensor_dispatch_count,
    };

    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _thresholds = T1ThresholdsGuard::new(T1Thresholds::DEFAULT).unwrap();
    let mut model = new_model(Device::Gpu, true);
    let spec = settings(RolloutSchedule::Fast);
    let prompts = [[1; 32], [6; 32]];

    let mut emit = |override_guard: fn() -> M5TensorOverrideGuard| {
        let _override = override_guard();
        assert_eq!(
            VfdpoRolloutSpec::current_fast_schedule_id(Device::Gpu),
            spec.fast_schedule_id,
        );
        let before = m5_tensor_dispatch_count();
        let slots = vfdpo_test_support::emitted_token_logp_bits(
            &mut model,
            &spec,
            &[&prompts[0], &prompts[1]],
        )
        .unwrap();
        assert_eq!(m5_tensor_dispatch_count() - before, 0);
        assert_eq!(slots.len(), spec.per_step as usize);
        assert!(
            slots.iter().all(|slot| slot.len() == spec.max_tokens as usize)
        );
        slots
    };
    assert_eq!(
        emit(M5TensorOverrideGuard::force),
        emit(M5TensorOverrideGuard::disable)
    );
    assert!(spec.fast_schedule_id.unwrap().ends_with(
        "|Fast/Flash/Fast/native-default/no-m5-tensor-v1"
    ));

    // Confirm that this fixture can dispatch tensor ops without the rollout guard.
    if rustymetal::context().unwrap().caps.metal4 {
        let _force = M5TensorOverrideGuard::force();
        (model.exec_mode, model.attn_impl, model.matmul_impl) =
            (ExecMode::Fast, AttnImpl::Flash, MatmulImpl::Fast);
        model
            .apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(0))
            .unwrap();
        let before = m5_tensor_dispatch_count();
        let mut cache = model.new_cache();
        model.forward(&prompts[0], &mut cache, true).unwrap().eval().unwrap();
        assert!(m5_tensor_dispatch_count() > before);
    }
}

fn check_large_row_sampling_mutant(device: Device) {
    let scaled = Array::from_slice(&[ops::div(16_777_216.0, TEMP); 2], &[1, 2], device).unwrap();
    let zeros = Array::from_slice(&[0.0; 2], &[1, 2], device).unwrap();
    let key = Key::new(16).fold_in(0x56464450).fold_in(2).fold_in(1).fold_in(0);
    // The scripted row selects ID 1. Adding Gumbels to the unshifted logits
    // rounds to a tie and selects ID 0 with the same draw key.
    assert_eq!(categorical(&zeros, key).unwrap().to_bits().unwrap(), [1]);
    assert_eq!(categorical(&scaled, key).unwrap().to_bits().unwrap(), [0]);
}

pub(super) fn run() {
    let _chunk = ForceChunk(LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed));
    LOSS_CHUNK_ROWS_FORCE.store(1, Ordering::Relaxed);
    for device in [Device::Cpu, Device::Gpu] {
        check_large_row_sampling_mutant(device);
        vfdpo_test_support::check_scripted_rows(device).unwrap();
    }
    let mut model = new_model(Device::Cpu, true);
    let opts = choose_exact_settings(&mut model);
    let work = crate::tmp_path::TmpPath::dir("vfdpo_exact_killer", "checkpoint");
    let cpu = check_schedule(Device::Cpu, &opts, &work.join("cpu"));
    let gpu = check_schedule(Device::Gpu, &opts, &work.join("gpu"));
    assert_eq!(cpu, gpu);
    #[cfg(target_os = "macos")]
    check_schedule(
        Device::Gpu,
        &settings(RolloutSchedule::Fast),
        &work.join("fast"),
    );
}
