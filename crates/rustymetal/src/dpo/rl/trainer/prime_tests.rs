//! End-to-end trajectory and transaction checks for frozen PRIME rewards.
mod fixture {
    use crate as rustymetal;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/bench_prime_prefill/fixture.rs"
    ));
}

use super::*;
use crate::dpo::rl::prime::{FrozenPrm, PrimeError};
use crate::dpo::rl::{RewardRequest, RewardResponse, RewardResult, RolloutObserver, TokenSpan};
use crate::lora::checkpoint::PrmIdentity;
use crate::lora::{LoraAdapter, target_log_probs};
use crate::optim::LrScheduleKind;
use crate::{Device, Error, ExecMode};
use reference::math::exp_f32;
use std::cell::{Cell, RefCell};

struct UpdateTrace {
    policy: Vec<f32>,
    advantage: Vec<f32>,
    seeds: Vec<f32>,
}

thread_local! {
    static TRACE: RefCell<Option<Vec<UpdateTrace>>> = const { RefCell::new(None) };
}

pub(super) fn record_update(policy: &[f32], advantage: &[f32], seeds: &[f32]) {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace {
            trace.push(UpdateTrace {
                policy: policy.to_vec(),
                advantage: advantage.to_vec(),
                seeds: seeds.to_vec(),
            });
        }
    });
}

#[derive(Default)]
struct Lengths(Cell<usize>);

struct Limit {
    count: usize,
    stop: usize,
}

impl RolloutObservers for Lengths {
    fn start(&self, _: usize) -> Box<dyn RolloutObserver + '_> {
        let index = self.0.get();
        self.0.set(index + 1);
        Box::new(Limit {
            count: 0,
            stop: [2, 4][index % 2],
        })
    }
}

impl RolloutObserver for Limit {
    fn on_token(&mut self, _: u32) -> Result<bool> {
        self.count += 1;
        Ok(self.count == self.stop)
    }

    fn thought_tokens(&self) -> usize {
        0
    }
}

#[derive(Default)]
struct Judge(Vec<RewardRequest>);

impl RewardProvider for Judge {
    fn score(&mut self, request: &RewardRequest, _: &RlConfig) -> Result<RewardResponse> {
        self.0.push(request.clone());
        let discard = self.0.len() == 1;
        let results = request
            .group
            .iter()
            .enumerate()
            .map(|(idx, completion)| {
                let end = completion.token_ids.len();
                RewardResult {
                    idx,
                    scalar: Some(if discard { 0.0 } else { [-1.0, 1.0][idx] }),
                    components: None,
                    token_spans: vec![
                        TokenSpan {
                            start: 0,
                            end,
                            delta: 0.125,
                        },
                        TokenSpan {
                            start: 1,
                            end,
                            delta: -0.375,
                        },
                    ],
                }
            })
            .collect();
        Ok(RewardResponse { results })
    }
}

fn stock_delta(model: &LlamaModel, group: &EmittedGroup, prm: &LoraAdapter) -> Result<Vec<f32>> {
    let stock = |adapter| -> Result<Vec<f32>> {
        let _active = lora::override_adapter(adapter);
        let mut out = Vec::new();
        for slot in &group.slots {
            let (tokens, start, labels) = slot.score_input();
            let hidden = model
                .hidden_states(tokens)?
                .try_slice(0, start, start + labels.len())?;
            out.extend(
                target_log_probs(model, &hidden, labels, false)?
                    .0
                    .to_vec()?,
            );
        }
        Ok(out)
    };
    let base = stock(None)?;
    let prm = stock(Some(Arc::new(prm.clone())))?;
    Ok(prm
        .into_iter()
        .zip(base)
        .map(|(prm, base)| ops::sub(prm, base))
        .collect())
}

fn as_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|n| n.to_bits()).collect()
}

#[test]
fn prime_cohort_freezes_post_span_rewards_and_weighted_seeds() -> Result<()> {
    let device = Device::Cpu;
    let stock = fixture::model(device)?;
    let opening_policy = fixture::adapter(&stock, 2, "q_proj,v_proj,gate_proj", 112)?;
    let prm = fixture::adapter(&stock, 3, "k_proj,o_proj,down_proj", 87)?;
    let vocab = crate::json::Json::Object(
        (0..80)
            .map(|id| {
                (
                    char::from(b'!' + id).to_string(),
                    crate::json::Json::from_u64(u64::from(id)),
                )
            })
            .collect(),
    );
    use crate::json::Json;
    let tokenizer = Tokenizer::from_json(&Json::Object(vec![
        (
            "pre_tokenizer".into(),
            crate::json::parse(r#"{"type":"ByteLevel","add_prefix_space":false}"#)?,
        ),
        (
            "decoder".into(),
            crate::json::parse(r#"{"type":"ByteLevel"}"#)?,
        ),
        (
            "model".into(),
            Json::Object(vec![
                ("type".into(), Json::String("BPE".into())),
                ("vocab".into(), vocab),
                ("merges".into(), Json::Array(Vec::new())),
            ]),
        ),
    ]))?;
    let prompts = [
        RlPrompt {
            id: "discard".into(),
            tokens: vec![1, 2, 3],
        },
        RlPrompt {
            id: "accept".into(),
            tokens: vec![5, 7],
        },
    ];
    let config = RlConfig {
        group_size: 2,
        rollout_max_tokens: 4,
        rollout_temp: 0.75,
        rollout_seed: 91,
        gspo_eps_low: 0.9,
        gspo_eps_high: 2.0,
        overlong_buffer: 2,
        overlong_penalty: 0.5,
        ..RlConfig::default()
    };
    let lr = 0.03;
    let schedule = LrSchedule::new(LrScheduleKind::Constant, lr, 0.0, 0, 2)?;
    let mut opening = fixture::model(device)?;
    opening_policy.clone().install_into(&mut opening)?;
    opening.max_position_embeddings = Some(2048);
    let admitted = rollout::emit(
        &mut opening,
        &config,
        RolloutInput {
            prompt: &prompts[1],
            tokenizer: &tokenizer,
            observers: Some(&Lengths::default()),
            step: 0,
            attempt: 1,
        },
    )?;
    let delta = stock_delta(&stock, &admitted, &prm)?;
    assert!(delta.iter().any(|&n| n != 0.0));
    let behavior: Vec<_> = admitted
        .slots
        .iter()
        .flat_map(Slot::rows)
        .map(|(_, _, logp)| logp)
        .collect();
    // Equal-variance scalar normalization gives [-1, +1]. The long slot takes the
    // full 0.5 ramp and both spans overlap after token 0 in each slot.
    let after_spans = [-0.875, -1.25, 0.625, 0.25, 0.25, 0.25];
    let identity = |beta| PrmIdentity::new("a".repeat(64), "b".repeat(64), beta);
    let mut admission = None;
    let mut previous_seeds = None;
    for beta in [0.25, 0.5] {
        let mut model = fixture::model(device)?;
        opening_policy.clone().install_into(&mut model)?;
        model.max_position_embeddings = Some(2048);
        let mut trainer = RlTrainer::new(&model, config.clone(), lr, 1.0)?;
        trainer.set_prm(FrozenPrm::new(prm.clone(), identity(beta)?, true))?;
        let mut judge = Judge::default();
        TRACE.set(Some(Vec::new()));
        let result = trainer.step_cohort(
            &mut model,
            &tokenizer,
            &prompts,
            &mut judge,
            Some(&Lengths::default()),
            &schedule,
        );
        let traces = TRACE
            .take()
            .ok_or_else(|| Error::Internal("missing PRIME trace".into()))?;
        let stats = result?;
        assert_eq!(
            (
                stats.discards,
                stats.completed_steps,
                stats.next_example_idx
            ),
            (1, 2, 2)
        );
        assert_eq!(judge.0[1], admitted.request);
        assert_eq!(judge.0[0].prompt_id, "discard");
        if let Some(expected) = &admission {
            assert_eq!(
                &judge.0, expected,
                "both beta values admit the same sampled group"
            );
        }
        admission = Some(judge.0);
        let expected: Vec<_> = after_spans
            .into_iter()
            .zip(&delta)
            .map(|(adv, &delta)| ops::add(adv, ops::mul(beta, delta)))
            .collect();
        assert_eq!(traces.len(), 2);
        let mut seeds_by_update = Vec::new();
        for (update, trace) in traces.iter().enumerate() {
            assert_eq!(as_bits(&trace.advantage), as_bits(&expected));
            if update == 0 {
                assert_eq!(as_bits(&trace.policy), as_bits(&behavior));
            } else {
                assert_ne!(as_bits(&trace.policy), as_bits(&behavior));
            }
            let inv_n = ops::div(1.0, 6.0);
            let mut non_unit = false;
            let mut oracle = Vec::new();
            for range in [0..2, 2..6] {
                let differences: Vec<_> = range
                    .clone()
                    .map(|i| ops::sub(trace.policy[i], behavior[i]))
                    .collect();
                let log_ratio = ops::div(sum_row_f32(&differences), range.len() as f32);
                let weight = exp_f32(log_ratio).clamp(
                    ops::sub(1.0, config.gspo_eps_low),
                    ops::add(1.0, config.gspo_eps_high),
                );
                non_unit |= weight.to_bits() != 1.0f32.to_bits();
                oracle.extend(
                    expected[range]
                        .iter()
                        .map(|&adv| ops::mul(ops::mul(weight, adv), inv_n)),
                );
            }
            assert_eq!(non_unit, update == 1);
            assert_eq!(as_bits(&trace.seeds), as_bits(&oracle));
            seeds_by_update.push(as_bits(&trace.seeds));
        }
        if let Some(expected) = &previous_seeds {
            assert_ne!(
                &seeds_by_update, expected,
                "beta changes the learner's seeds"
            );
        }
        previous_seeds = Some(seeds_by_update);
    }

    let policy = Arc::new(opening_policy);
    let _outer = lora::override_adapter(Some(Arc::clone(&policy)));
    policy.with_active_dropout(3, 1, || {
        opening.checkpoint_every = 1;
        opening.checkpoint_mask = Some(vec![true, false]);
        let _thresholds = crate::T1ThresholdsGuard::new(crate::T1Thresholds {
            t1_gemm_min_m: 12,
            ..crate::T1Thresholds::DEFAULT
        })?;
        let scope = opening.hidden_states(&prompts[1].tokens)?.to_bits()?;
        let t1 = crate::active_t1_thresholds();
        let leaves = opening.adapter.as_ref().ok_or_else(rollout::unsupported)?.params();
        let mut trainer = RlTrainer::new(&opening, config.clone(), lr, 1.0)?;
        let moments = |optimizer: &AdamW| -> Result<Vec<Vec<u32>>> {
            let (m, v) = optimizer.moments();
            m.iter().chain(v).map(Array::to_bits).collect()
        };
        let before = moments(&trainer.optimizer)?;
        let mut broken = prm.clone();
        let mut params = broken.params();
        params[1] = Array::from_slice(&vec![f32::NAN; params[1].size()], params[1].shape(), device)?;
        broken.set_params(params)?;
        trainer.set_prm(FrozenPrm::new(broken, identity(0.25)?, true))?;
        let mut judge = Judge::default();
        let failure = trainer.step_cohort(
            &mut opening, &tokenizer, &prompts, &mut judge, Some(&Lengths::default()), &schedule,
        );
        assert!(matches!(failure, Err(Error::InvalidArgument(msg)) if msg == PrimeError::NonFinite.suffix()));
        assert_eq!(judge.0[1], admitted.request);
        assert_eq!(trainer.completed_steps(), 0);
        assert_eq!(trainer.next_example_idx(), 0);
        assert_eq!(moments(&trainer.optimizer)?, before);
        let after = opening.adapter.as_ref().ok_or_else(rollout::unsupported)?.params();
        assert!(leaves.iter().zip(after).all(|(before, after)| before.ptr_id() == after.ptr_id()));
        assert_eq!(opening.checkpoint_every, 1);
        assert_eq!(opening.checkpoint_mask.as_deref(), Some(&[true, false][..]));
        assert_eq!(opening.exec_mode, ExecMode::Exact);
        assert_eq!(opening.matmul_impl, crate::MatmulImpl::Exact);
        assert_eq!(opening.attn_impl, crate::AttnImpl::Exact);
        assert_eq!(crate::active_t1_thresholds(), t1);
        assert!(opening.active_adapter().adapter().is_some_and(|a| std::ptr::eq(a, policy.as_ref())));
        assert_eq!(opening.hidden_states(&prompts[1].tokens)?.to_bits()?, scope);
        Ok(())
    })
}
