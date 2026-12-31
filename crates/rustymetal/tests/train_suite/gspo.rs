use super::{dpo::build_pref_model, tmp_path};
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
        let results = request
            .group
            .iter()
            .enumerate()
            .rev()
            .map(|(idx, rollout)| {
                let len = rollout.token_ids.len();
                let a = if discard {
                    f32::from_bits(0x3fc00002)
                } else {
                    idx as f32
                };
                let z = if discard { 1.0 } else { (idx * idx) as f32 };
                RewardResult {
                    idx,
                    scalar: None,
                    components: Some(BTreeMap::from([("a".into(), a), ("z".into(), z)])),
                    token_spans: vec![
                        TokenSpan {
                            start: 0,
                            end: len,
                            delta: 0.125,
                        },
                        TokenSpan {
                            start: len - 1,
                            end: len,
                            delta: -0.25,
                        },
                    ],
                }
            })
            .collect();
        Ok(RewardResponse { results })
    }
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
        component_weights: BTreeMap::from([("z".into(), 0.5), ("a".into(), 1.0)]),
        ..RlConfig::default()
    };
    let objective = RlObjective::new(config.clone(), "a".repeat(64))?;
    let mut trainer = RlTrainer::new(&live, config, 0.002, 1.0)?;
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
    let oracle = test_support::check(Device::Cpu)?;
    let cpu = run(Device::Cpu, false)?;
    assert_eq!(cpu, run(Device::Cpu, true)?);
    #[cfg(target_os = "macos")]
    {
        assert_eq!(oracle, test_support::check(Device::Gpu)?);
        assert_eq!(cpu, run(Device::Gpu, false)?);
    }
    let _ = oracle;
    Ok(())
}
