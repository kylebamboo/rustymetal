use super::{dpo::build_pref_model, tmp_path};
use reference::{ops, reduce::sum_row_f32};
use rustymetal::dpo::rl::{
    FinishReason, RewardProvider, RewardRequest, RewardResponse, RewardResult, RlConfig, RlPrompt,
    RlStepStats, RlTrainer, RolloutObserver, RolloutObservers, TokenSpan, test_support,
};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, RlObjective, SaveReason, TrainerCheckpointMeta,
};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Result};
use std::cell::Cell;
use std::collections::BTreeMap;

struct ScriptedJudge {
    calls: Vec<RewardRequest>,
}

impl RewardProvider for ScriptedJudge {
    fn score(&mut self, request: &RewardRequest, _: &RlConfig) -> Result<RewardResponse> {
        let discard = self.calls.is_empty();
        self.calls.push(request.clone());
        Ok(rewards(request, discard))
    }
}

const LARGE_WEIGHT: f32 = 16_777_216.0;
const LARGE_SPAN: f32 = 33_554_432.0;

fn rewards(request: &RewardRequest, discard: bool) -> RewardResponse {
    let results = request
        .group
        .iter()
        .enumerate()
        .rev()
        .map(|(idx, rollout)| {
            let len = rollout.token_ids.len();
            let (a, z, multibyte) = if discard {
                (f32::from_bits(0x3fc00002), 1.0, 2.0)
            } else {
                (idx as f32, (2 - idx) as f32, [1.0, 0.0, 2.0][idx])
            };
            let token_spans = if len == 4 {
                vec![
                    TokenSpan {
                        start: 3,
                        end: 4,
                        delta: LARGE_SPAN,
                    },
                    TokenSpan {
                        start: 3,
                        end: 4,
                        delta: -LARGE_SPAN,
                    },
                    TokenSpan {
                        start: 2,
                        end: 4,
                        delta: 0.125,
                    },
                ]
            } else {
                Vec::new()
            };
            RewardResult {
                idx,
                scalar: None,
                components: Some(BTreeMap::from([
                    ("a".into(), a),
                    ("z".into(), z),
                    ("é".into(), multibyte),
                    ("zero".into(), idx as f32),
                ])),
                token_spans,
            }
        })
        .collect();
    RewardResponse { results }
}

fn standardized(xs: [f32; 3]) -> [f32; 3] {
    let mean = ops::div(sum_row_f32(&xs), 3.0);
    let centered = xs.map(|x| ops::sub(x, mean));
    let squared = centered.map(|c| ops::mul(c, c));
    let sigma = ops::sqrt(ops::div(sum_row_f32(&squared), 3.0));
    centered.map(|c| ops::div(c, sigma))
}

fn pack_oracle(base: [f32; 3], ramp: [f32; 3], reverse_spans: bool) -> [f32; 7] {
    let one = ops::add(base[0], ramp[0]);
    let two = ops::add(base[1], ramp[1]);
    let four = ops::add(base[2], ramp[2]);
    let last = if reverse_spans {
        ops::add(ops::sub(ops::add(four, 0.125), LARGE_SPAN), LARGE_SPAN)
    } else {
        ops::add(ops::sub(ops::add(four, LARGE_SPAN), LARGE_SPAN), 0.125)
    };
    [one, two, two, four, four, ops::add(four, 0.125), last]
}

fn check_packed_rewards(config: &RlConfig, request: &RewardRequest) -> Result<[f32; 7]> {
    assert_eq!(
        test_support::packed_advantages(config, request, rewards(request, true))?,
        None,
        "varying zero-weight column must not admit a group even after shaping",
    );
    let a = standardized([0.0, 1.0, 2.0]).map(|x| ops::mul(x, LARGE_WEIGHT));
    let z = standardized([2.0, 1.0, 0.0]).map(|x| ops::mul(x, LARGE_WEIGHT));
    let accented = standardized([1.0, 0.0, 2.0]);
    let forward = standardized(std::array::from_fn(|i| {
        ops::add(ops::add(a[i], z[i]), accented[i])
    }));
    let reverse = standardized(std::array::from_fn(|i| {
        ops::add(ops::add(accented[i], z[i]), a[i])
    }));
    assert_ne!(forward.map(f32::to_bits), reverse.map(f32::to_bits));

    let full_ramp = [-0.25, -0.5, -1.0];
    let full_expected = pack_oracle(forward, full_ramp, false);
    assert_ne!(
        full_expected.map(f32::to_bits),
        pack_oracle(forward, full_ramp, true).map(f32::to_bits),
    );
    // The two-token thought-cycle stop is at ramp onset for B=2 and on the ramp for B=3/4.
    for (buffer, ramp) in [
        (0, [0.0; 3]),
        (2, [0.0, 0.0, -1.0]),
        (3, [0.0, -ops::div(1.0, 3.0), -1.0]),
        (4, full_ramp),
    ] {
        let config = RlConfig {
            overlong_buffer: buffer,
            ..config.clone()
        };
        let actual = test_support::packed_advantages(&config, request, rewards(request, false))?
            .expect("varying positive-weight column must admit the group");
        assert_eq!(
            actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            pack_oracle(forward, ramp, false).map(f32::to_bits),
            "packed advantage mismatch for B={buffer}",
        );
    }
    Ok(full_expected)
}

fn check_frozen_behavior(
    models: [&LlamaModel; 3],
    config: &RlConfig,
    prompt: &RlPrompt,
    request: &RewardRequest,
    advantages: &[f32],
    second_loss: f32,
) -> Result<()> {
    let [initial, after_one, base] = models;
    let score =
        |model| test_support::score_sampled_actions(model, prompt, request, config.rollout_temp);
    let behavior = score(initial)?;
    let policy = score(after_one)?;
    let reference = score(base)?;
    let lengths = [1, 2, 4];
    let (frozen, clipped) =
        test_support::followup_loss(config, &lengths, &behavior, &policy, advantages, &reference);
    let (refreshed, _) =
        test_support::followup_loss(config, &lengths, &policy, &policy, advantages, &reference);
    assert!(clipped, "update two must visit a clip boundary");
    assert_ne!(
        frozen.to_bits(),
        refreshed.to_bits(),
        "fixture must distinguish refreshed behavior"
    );
    assert_eq!(
        second_loss.to_bits(),
        frozen.to_bits(),
        "update two must use frozen behavior"
    );
    Ok(())
}

struct UnequalLengths(Cell<usize>);

struct HaltAt {
    limit: usize,
    count: usize,
}

impl RolloutObservers for UnequalLengths {
    fn start(&self, _: usize) -> Box<dyn RolloutObserver + '_> {
        let slot = self.0.get();
        self.0.set(slot + 1);
        Box::new(HaltAt {
            limit: [1, 2, 4][slot % 3],
            count: 0,
        })
    }
}

impl RolloutObserver for HaltAt {
    fn on_token(&mut self, _: u32) -> Result<bool> {
        self.count += 1;
        Ok(self.count == self.limit && self.limit < 4)
    }

    fn thought_tokens(&self) -> usize {
        self.count
    }
}

fn model(device: Device, install: bool) -> Result<LlamaModel> {
    let mut model = build_pref_model(false, device);
    model.max_position_embeddings = Some(64);
    if install {
        LoraAdapter::new(
            &model,
            LoraConfig {
                r: 2,
                alpha: 4.0,
                seed: 13,
                ..LoraConfig::default()
            },
        )?
        .install_into(&mut model)?;
    }
    Ok(model)
}

#[derive(Debug, PartialEq, Eq)]
struct Captured {
    stats: Vec<u32>,
    requests: Vec<RewardRequest>,
    manifest: Vec<u8>,
    moments: Vec<u8>,
}

fn run(device: Device, split: bool) -> Result<Captured> {
    let tokenizer = Tokenizer::from_json(&rustymetal::json::parse(&format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        (0..64)
            .map(|i| format!("\"token{i}\":{i}"))
            .collect::<Vec<_>>()
            .join(","),
    ))?)?;
    let mut live = model(device, true)?;
    let config = RlConfig {
        group_size: 3,
        rollout_max_tokens: 4,
        rollout_temp: 0.75,
        rollout_seed: 13,
        overlong_buffer: 4,
        overlong_penalty: 1.0,
        beta_kl: 0.125,
        component_weights: BTreeMap::from([
            ("a".into(), LARGE_WEIGHT),
            ("z".into(), LARGE_WEIGHT),
            ("é".into(), 1.0),
            ("zero".into(), 0.0),
        ]),
        ..RlConfig::default()
    };
    let objective = RlObjective::new(config.clone(), "a".repeat(64))?;
    let mut trainer = RlTrainer::new(&live, config.clone(), 0.002, 1.0)?;
    let schedule = LrSchedule::new(LrScheduleKind::Constant, 0.002, 0.0, 0, 4)?;
    let prompts = [
        RlPrompt {
            id: "row_1".into(),
            tokens: vec![1, 2],
        },
        RlPrompt {
            id: "row_2".into(),
            tokens: vec![2],
        },
    ];
    let mut judge = ScriptedJudge { calls: Vec::new() };
    let observers = UnequalLengths(Cell::new(0));
    if device == Device::Cpu && !split {
        let params = live.adapter.as_ref().unwrap().params();
        let before = params
            .iter()
            .map(|param| param.to_bits())
            .collect::<Result<Vec<_>>>()?;
        let abandoned = LrSchedule {
            kind: LrScheduleKind::Linear,
            min_lr: f32::NAN,
            warmup_steps: 1,
            total_steps: 2,
            ..schedule
        };
        let mut aborted_judge = ScriptedJudge { calls: Vec::new() };
        let aborted_observers = UnequalLengths(Cell::new(0));
        let aborted = trainer.step_cohort(
            &mut live,
            &tokenizer,
            &prompts,
            &mut aborted_judge,
            Some(&aborted_observers),
            &abandoned,
        );
        assert!(aborted.is_err());
        assert_eq!(trainer.completed_steps(), 0);
        assert_eq!(trainer.next_example_idx(), 0);
        let after = live
            .adapter
            .as_ref()
            .unwrap()
            .params()
            .iter()
            .map(|param| param.to_bits())
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(before, after);
    }
    if !split {
        test_support::check_exact_mismatch(
            &mut trainer,
            &mut live,
            &tokenizer,
            &prompts[0],
            &schedule,
        )?;
    }
    let first = trainer.step_cohort(
        &mut live,
        &tokenizer,
        &prompts,
        &mut judge,
        Some(&observers),
        &schedule,
    )?;
    assert_eq!(first.attempts, 2);
    assert_eq!(first.discards, 1);
    assert_eq!(first.next_example_idx, 2);
    assert_eq!(first.n, 7);
    assert_eq!(first.kl_t1_t2_est.to_bits(), 0);
    assert_eq!(first.p99_abs_logp_drift.to_bits(), 0);
    let admitted = &judge.calls[1].group;
    assert_eq!(
        admitted
            .iter()
            .map(|item| item.token_ids.len())
            .collect::<Vec<_>>(),
        [1, 2, 4]
    );
    assert_eq!(admitted[1].finish, FinishReason::LoopGuard);
    assert_eq!(admitted[2].finish, FinishReason::Length);

    let packed = check_packed_rewards(&config, &judge.calls[1])?;
    if !split {
        let initial = model(device, true)?;
        let base = model(device, false)?;
        let mut after_one = model(device, true)?;
        let single = RlConfig {
            updates_per_cohort: 1,
            ..config.clone()
        };
        let mut single_trainer = RlTrainer::new(&after_one, single, 0.002, 1.0)?;
        let mut single_judge = ScriptedJudge { calls: Vec::new() };
        let one = single_trainer.step_cohort(
            &mut after_one,
            &tokenizer,
            &prompts,
            &mut single_judge,
            Some(&UnequalLengths(Cell::new(0))),
            &schedule,
        )?;
        assert_eq!(one.loss[0].to_bits(), first.loss[0].to_bits());
        assert_eq!(single_judge.calls, judge.calls);
        check_frozen_behavior(
            [&initial, &after_one, &base],
            &config,
            &prompts[1],
            &judge.calls[1],
            &packed,
            first.loss[1],
        )?;
    }

    let mut meta = TrainerCheckpointMeta {
        base_model_sha256: "b".repeat(64),
        tokenizer_sha256: "c".repeat(64),
        dataset_sha256: "d".repeat(64),
        dataset_len: prompts.len(),
        uses_external_data: true,
        raw_mode: true,
        no_append_eos: true,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: first.next_example_idx,
        schedule,
        train_plan: None,
    };

    if split {
        let dir = tmp_path::TmpPath::dir("gspo-split", "checkpoint");
        trainer.save_checkpoint(&dir, &live, &meta, SaveReason::PeriodicStep, &objective)?;
        let expect = ResumeExpectations::new(
            meta.base_model_sha256.clone(),
            meta.tokenizer_sha256.clone(),
            meta.dataset_sha256.clone(),
            prompts.len(),
        );
        live = model(device, false)?;
        trainer = RlTrainer::from_checkpoint(&dir, &mut live, &expect, &objective)?.trainer;
    }
    let second = trainer.step_cohort(
        &mut live,
        &tokenizer,
        &prompts,
        &mut judge,
        Some(&observers),
        &schedule,
    )?;
    assert_eq!(second.next_example_idx, 3);
    assert_eq!(second.completed_steps, 4);
    assert_eq!(second.kl_t1_t2_est.to_bits(), 0);
    assert_eq!(second.p99_abs_logp_drift.to_bits(), 0);
    let final_dir = tmp_path::TmpPath::dir("gspo-final", "checkpoint");
    meta.next_example_idx = second.next_example_idx;
    trainer.save_checkpoint(&final_dir, &live, &meta, SaveReason::Completed, &objective)?;
    let floats = |stats: RlStepStats| {
        let mut bits = vec![
            stats.temperature.to_bits(),
            stats.kl_t1_t2_est.to_bits(),
            stats.p99_abs_logp_drift.to_bits(),
        ];
        bits.extend(
            stats
                .loss
                .into_iter()
                .chain(stats.grad_norm)
                .map(f32::to_bits),
        );
        bits
    };
    Ok(Captured {
        stats: [first, second].into_iter().flat_map(floats).collect(),
        requests: judge.calls,
        manifest: std::fs::read(final_dir.join(rustymetal::lora::TRAINER_STATE_FILE)).unwrap(),
        moments: std::fs::read(final_dir.join(rustymetal::lora::OPTIMIZER_STATE_FILE)).unwrap(),
    })
}

#[test]
fn exact_killer() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let oracle = test_support::check(Device::Cpu)?;
    let head = test_support::check_tempered_head(&model(Device::Cpu, false)?)?;
    let cpu = run(Device::Cpu, false)?;
    assert_eq!(cpu, run(Device::Cpu, true)?);
    #[cfg(target_os = "macos")]
    {
        assert_eq!(oracle, test_support::check(Device::Gpu)?);
        assert_eq!(
            head,
            test_support::check_tempered_head(&model(Device::Gpu, false)?)?
        );
        assert_eq!(cpu, run(Device::Gpu, false)?);
    }
    let _ = (oracle, head);
    Ok(())
}
