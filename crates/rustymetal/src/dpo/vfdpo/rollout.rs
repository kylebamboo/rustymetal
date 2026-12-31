//! Slot-local rollout histories and Fast mode lifetime.

use super::{VfdpoRolloutSpec, check_model, exact_logits, invalid_rollout};
use crate::nn::LlamaModel;
use crate::{Array, AttnImpl, Error, ExecMode, MatmulImpl, Result, T1ThresholdsGuard};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Termination {
    StopToken,
    Horizon,
}

pub(super) struct Trajectory {
    tokens: Vec<u32>,
    prompt_len: usize,
    logp_q: Vec<f32>,
    termination: Termination,
}

impl Trajectory {
    pub(super) fn rows(&self) -> impl Iterator<Item = (&[u32], u32, f32)> {
        self.logp_q.iter().enumerate().map(|(h, &logp)| {
            let end = self.prompt_len + h;
            (&self.tokens[..end], self.tokens[end], logp)
        })
    }

    pub(super) fn len(&self) -> usize {
        self.logp_q.len()
    }

    pub(super) fn is_complete(&self, spec: &VfdpoRolloutSpec) -> bool {
        self.tokens.last().is_some_and(|last| {
            self.len() > 0
                && self.len() <= spec.max_tokens as usize
                && match self.termination {
                    Termination::StopToken => spec.stop_ids.binary_search(last).is_ok(),
                    Termination::Horizon => self.len() == spec.max_tokens as usize,
                }
        })
    }
}

struct FastRolloutGuard<'a> {
    model: &'a mut LlamaModel,
    mode: ExecMode,
    attention: AttnImpl,
    matmul: MatmulImpl,
    checkpoint_every: usize,
    checkpoint_mask: Option<Vec<bool>>,
}

impl<'a> FastRolloutGuard<'a> {
    fn enter(model: &'a mut LlamaModel) -> Self {
        Self {
            mode: std::mem::replace(&mut model.exec_mode, ExecMode::Fast),
            attention: std::mem::replace(&mut model.attn_impl, AttnImpl::Flash),
            matmul: std::mem::replace(&mut model.matmul_impl, MatmulImpl::Fast),
            checkpoint_every: std::mem::take(&mut model.checkpoint_every),
            checkpoint_mask: model.checkpoint_mask.take(),
            model,
        }
    }
}

impl Drop for FastRolloutGuard<'_> {
    fn drop(&mut self) {
        self.model.exec_mode = self.mode;
        self.model.attn_impl = self.attention;
        self.model.matmul_impl = self.matmul;
        self.model.checkpoint_every = self.checkpoint_every;
        self.model.checkpoint_mask = self.checkpoint_mask.take();
    }
}

pub(super) fn emit(
    model: &mut LlamaModel,
    spec: &VfdpoRolloutSpec,
    prompts: &[&[u32]],
    step: u32,
    mut should_cancel: impl FnMut(u32, u32) -> bool,
) -> Result<Vec<Trajectory>> {
    let context = check_model(model, spec)?;
    if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
        return Err(invalid_rollout());
    }
    for (i, prompt) in prompts.iter().enumerate() {
        if prompt.len().saturating_add(spec.max_tokens as usize) > context {
            return Err(Error::InvalidArgument(format!(
                "dpo-train: --rollout-max-tokens exceeds model context with prompt at pair {}",
                i + 1
            )));
        }
    }
    let sample_temperature = if spec.schedule == super::RolloutSchedule::Exact {
        super::test_support::sample_temperature(spec.temperature())
    } else {
        spec.temperature()
    };
    let mut run_slot = |slot, mut project: &mut dyn FnMut(&[u32], u32) -> Result<Array>| {
        let prompt = prompts[slot as usize % prompts.len()];
        emit_slot(spec, sample_temperature, prompt, step, slot, &mut should_cancel, &mut project)
    };
    let fast_thresholds = spec.checked_fast_thresholds(model.device)?;
    crate::grad::without_tracing(|| match fast_thresholds {
        None => (0..spec.per_step)
            .map(|slot| run_slot(slot, &mut |prefix, _| exact_logits(model, prefix)))
            .collect(),
        Some(thresholds) => {
            let _thresholds = T1ThresholdsGuard::new(thresholds)?;
            let _m5_disabled = crate::M5TensorOverrideGuard::disable();
            let fast = FastRolloutGuard::enter(model);
            (0..spec.per_step)
                .map(|slot| {
                    let mut cache = fast.model.new_cache();
                    run_slot(slot, &mut |prefix, h| {
                        let start = if h == 0 { 0 } else { prefix.len() - 1 };
                        fast.model.forward(&prefix[start..], &mut cache, true)
                    })
                })
                .collect()
        }
    })
}

pub(super) fn emit_slot(
    spec: &VfdpoRolloutSpec,
    sample_temperature: f32,
    prompt: &[u32],
    step: u32,
    slot: u32,
    should_cancel: &mut impl FnMut(u32, u32) -> bool,
    project: &mut impl FnMut(&[u32], u32) -> Result<Array>,
) -> Result<Trajectory> {
    let mut trajectory = Trajectory {
        tokens: prompt.to_vec(),
        prompt_len: prompt.len(),
        logp_q: Vec::new(),
        termination: Termination::Horizon,
    };
    for h in 0..spec.max_tokens {
        if should_cancel(slot, h) {
            return Err(invalid_rollout());
        }
        let logits = project(&trajectory.tokens, h)?;
        let (id, logp) =
            crate::lora::sample_shifted_row(&logits, sample_temperature, spec.seed, step, slot, h)?;
        if !logp.is_finite() {
            return Err(invalid_rollout());
        }
        trajectory.tokens.push(id);
        trajectory.logp_q.push(logp);
        if spec.stop_ids.binary_search(&id).is_ok() {
            trajectory.termination = Termination::StopToken;
            break;
        }
    }
    if !trajectory.is_complete(spec) {
        return Err(invalid_rollout());
    }
    Ok(trajectory)
}
