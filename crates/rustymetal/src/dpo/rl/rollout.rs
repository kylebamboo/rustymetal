//! Unpadded, per-slot rollouts and same-prefix learner replay.

use super::reward::check_interrupt;
use super::{FinishReason, RewardRequest, RlConfig, RlPrompt, Rollout, finite, invalid};
use crate::dpo::vfdpo::{self, RolloutSchedule, VfdpoRolloutSpec};
use crate::lora::{
    sample_shifted_row_with_key, scalar_value, score_online_row, tempered_target_nlls,
};
use crate::nn::{LlamaModel, SacDecoderFamily, training_checkpoint::FastRolloutGuard};
use crate::random::Key;
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Device, Error, Result, T1ThresholdsGuard};

/// An observer can stop after a sampled action and report the sampled thought count.
pub trait RolloutObserver {
    fn on_token(&mut self, token: u32) -> Result<bool>;

    fn thought_tokens(&self) -> usize;
}

pub trait RolloutObservers {
    fn start(&self, horizon: usize) -> Box<dyn RolloutObserver + '_>;
}

pub(super) fn unsupported() -> Error {
    invalid("unsupported GS-CISPO training configuration")
}

fn spec(config: &RlConfig) -> VfdpoRolloutSpec {
    VfdpoRolloutSpec {
        alpha_bits: 1.0_f32.to_bits(),
        per_step: 1,
        max_tokens: config.rollout_max_tokens,
        temp_bits: config.rollout_temp.to_bits(),
        schedule: config.schedule,
        stop_ids: config.stop_ids.clone(),
        seed: config.rollout_seed,
        fast_schedule_id: config.fast_schedule_id.clone(),
    }
}

pub(super) fn check_model(model: &LlamaModel, config: &RlConfig) -> Result<usize> {
    if !model.adapter.as_ref().is_some_and(plain_adapter) {
        return Err(unsupported());
    }
    check_base_model(model, config)
}

pub(crate) fn plain_adapter(adapter: &crate::lora::LoraAdapter) -> bool {
    vfdpo::plain_adapter(adapter)
        && adapter.config.routed_experts.is_none()
        && adapter.nb_basis_sha256().is_none()
}

pub(crate) fn check_base_model(model: &LlamaModel, config: &RlConfig) -> Result<usize> {
    if model.install_in_progress || model.sac_family() == Some(SacDecoderFamily::Other) {
        return Err(unsupported());
    }
    let context = vfdpo::check_base_model(model, &spec(config)).map_err(|_| unsupported())?;
    spec(config)
        .checked_fast_thresholds(model.device)
        .map_err(|_| unsupported())?;
    Ok(context)
}

pub(super) struct EmittedGroup {
    pub(super) request: RewardRequest,
    pub(super) slots: Vec<Slot>,
}

pub(super) struct Slot {
    tokens: Vec<u32>,
    prompt_len: usize,
    pub(super) logps: Vec<f32>,
    finish: FinishReason,
    thought_tokens: usize,
}

impl Slot {
    pub(super) fn rows(&self) -> impl Iterator<Item = (&[u32], u32, f32)> {
        self.logps.iter().enumerate().map(|(pos, &logp)| {
            let i = self.prompt_len + pos;
            (&self.tokens[..i], self.tokens[i], logp)
        })
    }

    pub(super) fn score_input(&self) -> (&[u32], usize, &[u32]) {
        (&self.tokens[..self.tokens.len() - 1], self.prompt_len - 1, &self.tokens[self.prompt_len..])
    }

    pub(super) fn len(&self) -> usize {
        self.logps.len()
    }
}

pub(super) struct RolloutInput<'a> {
    pub(super) prompt: &'a RlPrompt,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) observers: Option<&'a dyn RolloutObservers>,
    pub(super) step: u32,
    pub(super) attempt: u32,
}

const GS_CISPO_PHILOX_DOMAIN: u32 = 0x47534349;

pub(super) fn emit(
    model: &mut LlamaModel,
    config: &RlConfig,
    input: RolloutInput<'_>,
) -> Result<EmittedGroup> {
    let _dropout = crate::lora::dropout_eval_guard();
    let _adapter = crate::lora::clear_adapter_override();
    let key = Key::new(config.rollout_seed)
        .fold_in(GS_CISPO_PHILOX_DOMAIN)
        .fold_in(input.step)
        .fold_in(input.attempt);
    let thresholds = spec(config)
        .checked_fast_thresholds(model.device)
        .map_err(|_| unsupported())?;
    let run = |slot, project: &mut dyn FnMut(&[u32], u32) -> Result<Array>| {
        let observer = input
            .observers
            .map(|factory| factory.start(config.rollout_max_tokens as usize));
        emit_slot(
            config,
            &input.prompt.tokens,
            key.fold_in(slot),
            observer,
            project,
        )
    };
    let slots: Vec<Slot> = crate::grad::without_tracing(|| match thresholds {
        None => (0..config.group_size)
            .map(|slot| run(slot, &mut |prefix, _| vfdpo::exact_logits(model, prefix)))
            .collect::<Result<_>>(),
        Some(thresholds) => {
            let _thresholds = T1ThresholdsGuard::new(thresholds)?;
            let _m5 = crate::M5TensorOverrideGuard::disable();
            let fast = FastRolloutGuard::enter(model);
            (0..config.group_size)
                .map(|slot| {
                    let mut cache = fast.model.new_cache();
                    run(slot, &mut |prefix, position| {
                        let start = if position == 0 { 0 } else { prefix.len() - 1 };
                        fast.model.forward(&prefix[start..], &mut cache, true)
                    })
                })
                .collect()
        }
    })?;
    let group = slots
        .iter()
        .map(|slot| {
            let token_ids = slot.tokens[slot.prompt_len..].to_vec();
            Ok(Rollout {
                text: input.tokenizer.decode(&token_ids, false)?,
                token_ids,
                finish: slot.finish,
                thought_tokens: slot.thought_tokens,
            })
        })
        .collect::<Result<_>>()?;
    Ok(EmittedGroup {
        request: RewardRequest {
            prompt_id: input.prompt.id.clone(),
            group,
        },
        slots,
    })
}

fn emit_slot(
    config: &RlConfig,
    prompt: &[u32],
    key: Key,
    mut observer: Option<Box<dyn RolloutObserver + '_>>,
    project: &mut dyn FnMut(&[u32], u32) -> Result<Array>,
) -> Result<Slot> {
    let mut slot = Slot {
        tokens: prompt.to_vec(),
        prompt_len: prompt.len(),
        logps: Vec::new(),
        finish: FinishReason::Length,
        thought_tokens: 0,
    };
    for position in 0..config.rollout_max_tokens {
        check_interrupt()?;
        let logits = project(&slot.tokens, position)?;
        let (token, logp) =
            sample_shifted_row_with_key(&logits, config.rollout_temp, key.fold_in(position))?;
        slot.tokens.push(token);
        slot.logps.push(finite(logp)?);
        let mut halt = false;
        if let Some(observer) = &mut observer {
            halt = observer.on_token(token)?;
            slot.thought_tokens = observer.thought_tokens();
        }
        if halt {
            slot.finish = FinishReason::LoopGuard;
            break;
        }
        if config.stop_ids.binary_search(&token).is_ok() {
            slot.finish = FinishReason::Stop;
            break;
        }
    }
    if slot.thought_tokens > slot.len() {
        return Err(unsupported());
    }
    Ok(slot)
}

pub(super) fn score(model: &LlamaModel, slots: &[Slot], temperature: f32) -> Result<Vec<f32>> {
    crate::grad::without_tracing(|| {
        slots
            .iter()
            .flat_map(Slot::rows)
            .map(|(prefix, token, _)| {
                check_interrupt()?;
                let row =
                    score_online_row(&vfdpo::exact_logits(model, prefix)?, token, temperature)?;
                crate::eval(&[&row.logp, &row.max_abs])?;
                finite(scalar_value(&row.max_abs)?)?;
                finite(scalar_value(&row.logp)?)
            })
            .collect()
    })
}

pub(super) fn gradients(
    model: &LlamaModel,
    params: &[Array],
    slots: &[Slot],
    seeds: &[f32],
    temperature: f32,
) -> Result<Vec<Array>> {
    let mut total: Option<Vec<Array>> = None;
    for ((prefix, token, _), &seed) in slots.iter().flat_map(Slot::rows).zip(seeds) {
        check_interrupt()?;
        let seed = Array::from_slice(&[seed], &[1], model.device)?;
        let (_, grads) = crate::grad::vjp(
            |_| {
                let row = vfdpo::prefix_hidden_row(model, prefix)?;
                Ok(vec![tempered_target_nlls(
                    model,
                    &row,
                    &[token],
                    temperature,
                )?])
            },
            params,
            &[seed],
        )?;
        let next = if let Some(previous) = total {
            previous
                .iter()
                .zip(&grads)
                .map(|(a, b)| a.try_binary(b, BinaryOp::Add))
                .collect::<Result<_>>()?
        } else {
            grads
        };
        crate::eval(&next.iter().rev().collect::<Vec<_>>())?;
        total = Some(next);
    }
    total.ok_or_else(unsupported)
}

/// Resolve the live qualified schedule without starting a rollout.
pub fn rollout_schedule(device: Device, exact: bool) -> (RolloutSchedule, Option<String>) {
    if !exact && let Some(id) = VfdpoRolloutSpec::current_fast_schedule_id(device) {
        return (RolloutSchedule::Fast, Some(id));
    }
    (RolloutSchedule::Exact, None)
}
