//! Detached unit-temperature scores and the post-span F32 advantage add.

use super::{PrimeError, budget};
use crate::dpo::loss::DetachedRefGuard;
use crate::lora::checkpoint::PrmIdentity;
use crate::lora::{self, LOSS_CHUNK_ROWS, LoraAdapter};
use crate::nn::LlamaModel;
use crate::{Array, Result};
use reference::ops;
use std::sync::Arc;

/// A validated PRM whose weights are never installed into the model or optimized.
pub struct FrozenPrm {
    adapter: Arc<LoraAdapter>,
    identity: PrmIdentity,
    skip_memory: bool,
}

impl FrozenPrm {
    pub(super) fn new(adapter: LoraAdapter, identity: PrmIdentity, skip_memory: bool) -> Self {
        Self {
            adapter: Arc::new(adapter),
            identity,
            skip_memory,
        }
    }

    pub(crate) fn identity(&self) -> &PrmIdentity {
        &self.identity
    }

    pub(in crate::dpo::rl) fn add_rewards(
        &self,
        model: &mut LlamaModel,
        slots: &[crate::dpo::rl::rollout::Slot],
        advantage: &mut [f32],
    ) -> Result<()> {
        // AdamW replaces parameter leaves. These Arc-backed snapshots retain the opening
        // policy and frozen PRM storage through the final score eval.
        let policy = Arc::new(
            model
                .adapter
                .as_ref()
                .ok_or(PrimeError::SequenceBank)?
                .clone(),
        );
        crate::grad::without_tracing(|| {
            let _dropout = lora::dropout_eval_guard();
            let _cleared = lora::clear_adapter_override();
            let graph = DetachedRefGuard::enter_prime(model)?;
            let rank = max_rank(&policy, &self.adapter);
            let mut offset = 0;
            for slot in slots {
                crate::dpo::rl::reward::check_interrupt()?;
                let (tokens, first, labels) = slot.score_input();
                budget::check_live(
                    graph.model,
                    tokens.len(),
                    labels.len(),
                    1,
                    rank,
                    self.skip_memory,
                )?;
                let [_, prm, base] =
                    score_sequential(graph.model, tokens, first, labels, &policy, &self.adapter)?;
                for (prm, base) in prm.into_iter().zip(base) {
                    let value = advantage.get_mut(offset).ok_or(PrimeError::SequenceBank)?;
                    *value = compose(*value, prm, base, self.identity.beta())?;
                    offset += 1;
                }
            }
            if offset != advantage.len() {
                return Err(PrimeError::SequenceBank.into());
            }
            Ok(())
        })
    }
}

fn max_rank(policy: &LoraAdapter, prm: &LoraAdapter) -> usize {
    [policy, prm]
        .into_iter()
        .map(|adapter| {
            let config = &adapter.config;
            config
                .rank_pattern
                .iter()
                .map(|(_, rank)| *rank)
                .fold(config.r, usize::max)
        })
        .max()
        .unwrap_or(0)
}

fn score_sequential(
    model: &LlamaModel,
    tokens: &[u32],
    first: usize,
    labels: &[u32],
    policy: &Arc<LoraAdapter>,
    prm: &Arc<LoraAdapter>,
) -> Result<[Vec<f32>; 3]> {
    let role = |adapter: Option<&Arc<LoraAdapter>>| {
        let _active = lora::override_adapter(adapter.cloned());
        let hidden = crate::checkpoint::hidden_exact_for_scoring(model, tokens)?;
        score_hidden(model, &hidden, first, labels)
    };
    Ok([role(Some(policy))?, role(Some(prm))?, role(None)?])
}

fn score_hidden(
    model: &LlamaModel,
    hidden: &Array,
    first: usize,
    labels: &[u32],
) -> Result<Vec<f32>> {
    let predecessors = hidden.try_slice(0, first, first + labels.len())?;
    crate::eval(&[&predecessors])?;
    let mut scores = Vec::with_capacity(labels.len());
    for (chunk, ids) in labels.chunks(LOSS_CHUNK_ROWS).enumerate() {
        let lo = chunk * LOSS_CHUNK_ROWS;
        let selected = predecessors.try_slice(0, lo, lo + ids.len())?;
        scores.extend(lora::detached_logps(model, &selected, ids)?);
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(PrimeError::NonFinite.into());
    }
    Ok(scores)
}

fn compose(advantage: f32, prm: f32, base: f32, beta: f32) -> Result<f32> {
    let delta = ops::sub(prm, base);
    let reward = ops::mul(beta, delta);
    let composed = ops::add(advantage, reward);
    if [advantage, prm, base, delta, reward, composed]
        .iter()
        .any(|n| !n.is_finite())
    {
        return Err(PrimeError::NonFinite.into());
    }
    Ok(composed)
}

/// Qualification entry for the detached scorer. The CLI uses the sequential route.
#[doc(hidden)]
pub fn score_triplet_for_verification(
    model: &mut LlamaModel,
    prm: &LoraAdapter,
    tokens: &[u32],
    start: usize,
    generation: u32,
    order: Option<[usize; 3]>,
) -> Result<[Vec<f32>; 3]> {
    let policy = Arc::new(
        model
            .adapter
            .as_ref()
            .ok_or(PrimeError::SequenceBank)?
            .clone(),
    );
    let prm = Arc::new(prm.clone());
    let (first, labels) = start
        .checked_sub(1)
        .zip(tokens.get(start..))
        .filter(|(_, labels)| !labels.is_empty())
        .ok_or(PrimeError::SequenceBank)?;
    let input = &tokens[..tokens.len() - 1];
    crate::grad::without_tracing(|| {
        let _dropout = lora::dropout_eval_guard();
        let _cleared = lora::clear_adapter_override();
        let graph = DetachedRefGuard::enter_prime(model)?;
        budget::check_live(
            graph.model,
            input.len(),
            labels.len(),
            if order.is_some() { 3 } else { 1 },
            max_rank(&policy, &prm),
            true,
        )?;
        let Some(order) = order else {
            return score_sequential(graph.model, input, first, labels, &policy, &prm);
        };
        let bank = lora::SequenceBank::new(
            generation,
            input.len(),
            order,
            [&policy, &prm],
            graph.model.layers.len(),
            graph.model.device,
        )?;
        let hidden =
            crate::checkpoint::hidden_exact_triplet(graph.model, input, &bank, generation)?;
        crate::eval(&[&hidden])?;
        let [p, r, b] = bank.offsets_by_role();
        Ok([
            score_hidden(graph.model, &hidden, p + first, labels)?,
            score_hidden(graph.model, &hidden, r + first, labels)?,
            score_hidden(graph.model, &hidden, b + first, labels)?,
        ])
    })
}

#[test]
fn prime_composition_rounds_separately_and_rejects_nonfinite() -> Result<()> {
    // The separate multiply rounds the low bit away before adding the span-shaped operand.
    let beta = f32::from_bits(0x3f80_0001);
    let prm = f32::from_bits(0x3f80_0001);
    let base = 0.0;
    let after_spans = -f32::from_bits(0x3f80_0002);
    assert_eq!(compose(after_spans, prm, base, beta)?.to_bits(), 0);
    for (prm, base, beta) in [
        (f32::NAN, 0.0, 0.1),
        (f32::MAX, -f32::MAX, 0.1),
        (f32::MAX, 0.0, 2.0),
    ] {
        assert!(
            matches!(compose(1.0, prm, base, beta), Err(crate::Error::InvalidArgument(message))
            if message == PrimeError::NonFinite.suffix())
        );
    }
    assert!(compose(f32::MAX, f32::MAX, 0.0, 1.0).is_err());
    Ok(())
}
