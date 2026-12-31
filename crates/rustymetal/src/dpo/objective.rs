//! Exact anchored and per-token preference objectives.

use super::loss::{RefPolicyMode, log_sigmoid_f32, policy_pair_nll_sums};
use super::weights::WeightedSegment;
use super::{DpoConfig, PreferenceBatch, PreferencePair};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, CompareOp, Device, Error, Result};
use std::collections::HashSet;

pub(super) const TOKEN_REF_ERROR: &str =
    "dpo-train: token reference scores require a token reference cache";

pub(super) struct ObjectiveTerms {
    pub(super) loss: Array,
    pub(super) chosen: Array,
    pub(super) rejected: Array,
    operands: Option<CheckedOperands>,
}

struct CheckedOperands {
    chosen: Array,
    rejected: Array,
    margin: Array,
    refs: Option<(Array, Array)>,
}

impl ObjectiveTerms {
    pub(super) fn from_pair_losses(ell: Array, chosen: Array, rejected: Array) -> Result<Self> {
        Ok(Self {
            loss: ell.try_sum(-1)?,
            chosen,
            rejected,
            operands: None,
        })
    }

    // Call after tracing the VJP. Evaluating beforehand would clear pending primal edges.
    pub(super) fn check_operands(
        &self,
        batch: &PreferenceBatch,
        indices: Option<&[usize]>,
    ) -> Result<()> {
        let Some(operands) = &self.operands else {
            return Ok(());
        };
        let mut roots = vec![
            &operands.chosen,
            &operands.rejected,
            &self.chosen,
            &self.rejected,
            &operands.margin,
        ];
        if let Some((w, l)) = &operands.refs {
            roots.extend([w, l]);
        }
        crate::eval(&roots)?;
        let scores = [operands.chosen.to_vec()?, operands.rejected.to_vec()?];
        let mut scores = scores.each_ref().map(Vec::as_slice);
        let rewards = [self.chosen.to_vec()?, self.rejected.to_vec()?];
        let refs = operands
            .refs
            .as_ref()
            .map(|(w, l)| -> Result<_> { Ok([w.to_vec()?, l.to_vec()?]) })
            .transpose()?;
        let margins = operands.margin.to_vec()?;
        for (i, &margin) in margins.iter().enumerate() {
            let weighted = batch
                .weighted
                .as_ref()
                .map(|rows| [&rows.chosen[i], &rows.rejected[i]]);
            let ordinal = indices.map_or_else(
                || weighted.map_or(i + 1, |rows| rows[0].ordinal),
                |indices| indices[i].saturating_add(1),
            );
            for (s, side) in ["chosen", "rejected"].into_iter().enumerate() {
                let n = weighted.map_or(1, |rows| rows[s].weights.len());
                let (pair_scores, remaining) = scores[s].split_at(n);
                scores[s] = remaining;
                if pair_scores.iter().any(|v| !v.is_finite())
                    || refs.as_ref().is_some_and(|r| !r[s][i].is_finite())
                    || !rewards[s][i].is_finite()
                {
                    return Err(nonfinite(ordinal, side));
                }
            }
            if !margin.is_finite() {
                return Err(nonfinite(ordinal, "pair"));
            }
        }
        Ok(())
    }
}

fn nonfinite(i: usize, side: &str) -> Error {
    Error::InvalidArgument(format!(
        "dpo-train: non-finite preference operands for pair {i}, {side}"
    ))
}

fn apo_reward(reference: &Array, policy: &Array, beta: &Array) -> Result<Array> {
    reference
        .try_binary(policy, BinaryOp::Sub)?
        .try_binary(beta, BinaryOp::Mul)
}

fn sigmoid(x: &Array) -> Result<Array> {
    let zero = Array::scalar(0.0, x.device())?;
    let one = Array::scalar(1.0, x.device())?;
    let neg = x.try_compare(&zero, CompareOp::Lt)?;
    let e = Array::try_where(&neg, x, &x.try_neg()?)?.try_exp()?;
    Array::try_where(&neg, &e, &one)?.try_binary(&one.try_binary(&e, BinaryOp::Add)?, BinaryOp::Div)
}

pub(super) fn apo_pair_terms(
    chosen: &Array,
    rejected: &Array,
    refs: Option<(&Array, &Array)>,
    beta: &Array,
) -> Result<ObjectiveTerms> {
    let (ref_w, ref_l) = refs.ok_or_else(|| {
        Error::InvalidArgument("APO-Down loss requires reference NLL sums".into())
    })?;
    let rw = apo_reward(ref_w, chosen, beta)?;
    let rl = apo_reward(ref_l, rejected, beta)?;
    let u = rw.try_binary(&rl, BinaryOp::Sub)?;
    let ell = sigmoid(&rw)?.try_binary(&sigmoid(&u)?, BinaryOp::Sub)?;
    let mut terms = ObjectiveTerms::from_pair_losses(ell, rw, rl)?;
    terms.operands = Some(CheckedOperands {
        chosen: chosen.clone(),
        rejected: rejected.clone(),
        margin: u,
        refs: Some((ref_w.clone(), ref_l.clone())),
    });
    Ok(terms)
}

fn weighted_means(logp: &Array, segments: &[WeightedSegment]) -> Result<Array> {
    let mut parts = Vec::with_capacity(segments.len());
    let mut start = 0;
    for seg in segments {
        let n = seg.weights.len();
        let a = Array::from_slice(&seg.weights, &[n], logp.device())?;
        let mass = Array::scalar(seg.mass, logp.device())?;
        let mean = logp
            .try_slice(0, start, start + n)?
            .try_binary(&a, BinaryOp::Mul)?
            .try_sum(-1)?
            .try_binary(&mass, BinaryOp::Div)?;
        parts.push(mean.try_reshape(&[1])?);
        start += n;
    }
    if parts.len() == 1 {
        return Ok(parts.swap_remove(0));
    }
    Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 0)
}

pub(super) fn weighted_pair_terms(
    batch: &PreferenceBatch,
    chosen: &Array,
    rejected: &Array,
    refs: Option<(&Array, &Array)>,
    cfg: &DpoConfig,
    device: Device,
) -> Result<ObjectiveTerms> {
    if refs.is_some() {
        return Err(Error::InvalidArgument(TOKEN_REF_ERROR.into()));
    }
    let rows = batch.weighted.as_ref().ok_or_else(|| {
        Error::InvalidArgument("token-weighted loss requires a weighted preference batch".into())
    })?;
    let mw = weighted_means(chosen, &rows.chosen)?;
    let ml = weighted_means(rejected, &rows.rejected)?;
    let beta = Array::scalar(cfg.beta, device)?;
    let rw = beta.try_binary(&mw, BinaryOp::Mul)?;
    let rl = beta.try_binary(&ml, BinaryOp::Mul)?;
    let u = beta
        .try_binary(&mw.try_binary(&ml, BinaryOp::Sub)?, BinaryOp::Mul)?
        .try_binary(&Array::scalar(cfg.gamma, device)?, BinaryOp::Sub)?;
    let mut terms = ObjectiveTerms::from_pair_losses(log_sigmoid_f32(&u)?.try_neg()?, rw, rl)?;
    terms.operands = Some(CheckedOperands {
        chosen: chosen.clone(),
        rejected: rejected.clone(),
        margin: u,
        refs: None,
    });
    Ok(terms)
}

/// Verify all distinct dataset pairs in the first APO-Down update against the attached-init
/// v1 cache. Uses the same singleton geometry and no-dropout reference guard as cache production.
pub fn check_apo_down_step0(
    model: &mut LlamaModel,
    pairs: &[PreferencePair],
    indices: impl IntoIterator<Item = usize>,
    pad: u32,
    beta: f32,
    refs: &(Array, Array),
) -> Result<()> {
    check_attached_step0(model, pairs, indices, pad, DpoConfig::apo_down(beta), refs)
}

/// Check the per-side singleton canary independently of the pair loss's smoothing.
pub fn check_attached_step0(
    model: &mut LlamaModel,
    pairs: &[PreferencePair],
    indices: impl IntoIterator<Item = usize>,
    pad: u32,
    cfg: DpoConfig,
    refs: &(Array, Array),
) -> Result<()> {
    cfg.validate()?;
    if !cfg.kind.supports_attached_init_ref() {
        return Err(Error::InvalidArgument(format!(
            "dpo-train: {} does not support an attached init reference",
            cfg.kind.as_str()
        )));
    }
    let label = if cfg.kind == super::PreferenceLossKind::Cdpo { "cDPO" } else { "APO-Down" };
    let mut seen = HashSet::new();
    let beta = Array::scalar(cfg.beta, model.device)?;
    for i in indices {
        if !seen.insert(i) {
            continue;
        }
        let pair = pairs
            .get(i)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid {label} pair index {i}")))?;
        let batch = PreferenceBatch::new(vec![pair.clone()], pad)?;
        let cached =
            super::DpoTrainer::gather_cached_refs(&refs.0, &refs.1, &[i], 1, model.device)?;
        let (w, l) = policy_pair_nll_sums(model, &batch, RefPolicyMode::AttachedInitAdapter)?;
        for (side, reference, policy) in [("chosen", &cached.0, &w), ("rejected", &cached.1, &l)] {
            let r = crate::lora::scalar_value(&apo_reward(reference, policy, &beta)?)?;
            if !r.is_finite() || r.abs() > 5e-3 {
                return Err(Error::InvalidArgument(format!(
                    "dpo-train: {label} step-0 {side} reward differs from zero for pair {} (tolerance 5e-3)",
                    i + 1
                )));
            }
        }
    }
    Ok(())
}
