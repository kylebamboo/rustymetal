//! Opt-in forward-only Exact DPO probe. The ordinary step has no probe or cache.

use super::{DpoTrainer, PreferenceBatch, PreferenceLossKind};
use crate::dpo::DpoStepStats;
use crate::dpo::loss::{batch_targets, gather_target_rows, pair_nll_sums, sum_segments};
use crate::lora::{scalar_value, target_nlls};
use crate::nn::LlamaModel;
use crate::nn::prefixflow::CapturedPrefix;
use crate::{Array, Error, Result};

#[cfg(test)]
mod tests;

const PARITY_ERROR: &str = "prefixflow: Exact DPO parity check failed";

/// Policy-forward mode for the one-step diagnostic. The candidate's expected bits come from
/// the same batch and state in an independent stock step.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum DpoPrefixFlowMode<'a> {
    Stock,
    Candidate {
        model_type: Option<&'a str>,
        expected_bits: [u32; 2],
    },
}

/// Evaluated boundaries of the one-step diagnostic. The observer receives only scalar data.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpoPrefixFlowEvent {
    PolicyForwardStart,
    PolicyForwardDone {
        nll_bits: [u32; 2],
        prefix_captures: usize,
        prefix_layers: usize,
        suffix_layers: [usize; 2],
    },
    PrefixReleased {
        all_released: bool,
    },
    BackwardStart,
    ChosenBackwardDone,
    BackwardDone,
    UpdateDone,
}

pub(super) struct PrefixFlowProbe<'a> {
    mode: DpoPrefixFlowMode<'a>,
    pub(super) observe: &'a mut dyn FnMut(DpoPrefixFlowEvent),
    #[cfg(test)]
    pub(super) grads: Vec<Vec<u32>>,
}

impl<'a> PrefixFlowProbe<'a> {
    pub(super) fn new(
        mode: DpoPrefixFlowMode<'a>,
        observe: &'a mut dyn FnMut(DpoPrefixFlowEvent),
    ) -> Self {
        Self {
            mode,
            observe,
            #[cfg(test)]
            grads: Vec::new(),
        }
    }
}

impl DpoTrainer {
    /// Run one real optimizer step with optional PrefixFlow. `model_type` is the exact family
    /// from the fixture's loader input (HF `model_type` or GGUF `general.architecture`).
    /// A missed admission uses the ordinary step. Ready NLLs are reported on the sequential
    /// schedule in both arms. This diagnostic does not enable PrefixFlow for any other call.
    #[doc(hidden)]
    pub fn step_batch_prefixflow_probe(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
        mode: DpoPrefixFlowMode<'_>,
        observe: &mut dyn FnMut(DpoPrefixFlowEvent),
    ) -> Result<DpoStepStats> {
        if pair_indices.is_none() {
            self.require_unindexed()?;
        }
        self.step_batch_inner(
            model,
            batch,
            pair_indices,
            Some(&mut PrefixFlowProbe::new(mode, observe)),
        )
    }
}

fn admitted_tokens(batch: &PreferenceBatch) -> Option<(usize, [&[u32]; 2])> {
    let p = batch.singleton_prompt_len.filter(|&p| p > 0)?;
    let (chosen, chosen_mask) = batch.chosen.singleton_sequence()?;
    let (rejected, rejected_mask) = batch.rejected.singleton_sequence()?;
    let valid = |ids: &[u32], mask: &[bool], counts: &[usize]| {
        p < ids.len()
            && counts == [ids.len() - p]
            && mask[..p].iter().all(|&on| !on)
            && mask[p..].iter().all(|&on| on)
    };
    if !valid(chosen, chosen_mask, &batch.chosen_counts)
        || !valid(rejected, rejected_mask, &batch.rejected_counts)
        || chosen[..p] != rejected[..p]
    {
        return None;
    }
    // Only the predictor tokens enter the model. The last raw token is a label.
    Some((
        p,
        [&chosen[..chosen.len() - 1], &rejected[..rejected.len() - 1]],
    ))
}

fn score_side(
    model: &LlamaModel,
    prefix: &CapturedPrefix,
    suffix: &[u32],
    targets: (Vec<u32>, Vec<u32>),
    counts: &[usize],
) -> Result<Array> {
    let (rows, ids) = targets;
    let hidden = model.forward_prefixflow_suffix(prefix, suffix)?;
    let gathered = gather_target_rows(&hidden, &rows)?;
    let nlls = target_nlls(model, &gathered, &ids)?;
    let sum = sum_segments(&nlls, 0, counts)?;
    crate::eval(&[&sum])?;
    Ok(sum)
}

fn report_policy(
    probe: &mut PrefixFlowProbe<'_>,
    (chosen, rejected): &(Array, Array),
    prefix_layers: usize,
    suffix_layers: [usize; 2],
) -> Result<[u32; 2]> {
    let nll_bits = [
        scalar_value(chosen)?.to_bits(),
        scalar_value(rejected)?.to_bits(),
    ];
    (probe.observe)(DpoPrefixFlowEvent::PolicyForwardDone {
        nll_bits,
        prefix_captures: usize::from(prefix_layers > 0),
        prefix_layers,
        suffix_layers,
    });
    Ok(nll_bits)
}

pub(super) fn policy_nlls(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    kind: PreferenceLossKind,
    dropout: (u32, u32),
    probe: Option<&mut PrefixFlowProbe<'_>>,
) -> Result<(Array, Array)> {
    let mut probe = probe;
    if let Some(probe) = probe.as_deref_mut()
        && let DpoPrefixFlowMode::Candidate {
            model_type,
            expected_bits,
        } = probe.mode
        && kind == PreferenceLossKind::Dpo
        && let Some((p, [chosen, rejected])) = admitted_tokens(batch)
        && model.prefixflow_eligible(model_type, [chosen.len(), rejected.len()])
    {
        return crate::grad::without_tracing(|| {
            // Stock DPO validates the chosen targets before embedding any prompt tokens.
            let chosen_targets = batch_targets(model, &batch.chosen, p - 1)?;
            let prefix = model.capture_prefix(&chosen[..p], chosen.len())?;
            let lifetime = prefix.lifetime()?;
            let sums = (|| {
                let w = score_side(
                    model,
                    &prefix,
                    &chosen[p..],
                    chosen_targets,
                    &batch.chosen_counts,
                )?;
                let rejected_targets = batch_targets(model, &batch.rejected, p - 1)?;
                let l = score_side(
                    model,
                    &prefix,
                    &rejected[p..],
                    rejected_targets,
                    &batch.rejected_counts,
                )?;
                let sums = (w, l);
                let layers = prefix.layer_count();
                let suffix =
                    [chosen, rejected].map(|side| if side.len() == p { 0 } else { layers });
                let actual = report_policy(probe, &sums, layers, suffix)?;
                if actual != expected_bits {
                    return Err(Error::Internal(PARITY_ERROR.into()));
                }
                Ok(sums)
            })();
            drop(prefix);
            (probe.observe)(DpoPrefixFlowEvent::PrefixReleased {
                all_released: lifetime.released(),
            });
            sums
        });
    }
    let sums = pair_nll_sums(model, batch, Some(dropout))?;
    crate::eval(&[&sums.0, &sums.1])?;
    if let Some(probe) = probe
        && batch.len() == 1
    {
        report_policy(probe, &sums, 0, [0; 2])?;
    }
    Ok(sums)
}
