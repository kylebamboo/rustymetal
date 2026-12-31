//! Packed shifted-partition scores and their chunk-local replay.

use super::{head_route, target_scores};
use crate::array::train_trace::{Head, HeadOp};
use crate::grad::vjp;
use crate::muse::HeadPost;
use crate::nn::LlamaModel;
use crate::random::{Key, categorical};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScoreTail {
    Nll,
    Shifted { include_lse: bool },
    TemperedNll { temperature_bits: u32 },
}

impl ScoreTail {
    pub(super) fn has_lse(self) -> bool {
        matches!(self, Self::Shifted { include_lse: true })
    }

    pub(super) fn score(
        self,
        logits: &Array,
        ids: &Array,
        primary: bool,
        lse: bool,
    ) -> Result<Vec<Array>> {
        if self == Self::Nll {
            return Ok(vec![
                logits
                    .try_log_softmax(-1)?
                    .try_take_along_last(ids)?
                    .try_neg()?,
            ]);
        }
        let tempered_logits;
        let logits = if let Self::TemperedNll { temperature_bits } = self {
            tempered_logits = tempered(logits, f32::from_bits(temperature_bits))?;
            &tempered_logits
        } else {
            logits
        };
        let (m, y, l) = shifted_partition(logits)?;
        let mut out = Vec::with_capacity(usize::from(primary) + usize::from(lse));
        if primary {
            let logp = y.try_binary(&l, BinaryOp::Sub)?.try_take_along_last(ids)?;
            out.push(if matches!(self, Self::TemperedNll { .. }) { logp.try_neg()? } else { logp });
        }
        if lse {
            out.push(
                m.try_binary(&l, BinaryOp::Add)?
                    .try_reshape(&[ids.size()])?,
            );
        }
        Ok(out)
    }
}

/// Score caller-selected, gathered hidden rows in packed order. The optional row LSE shares
/// the shifted partition with logp. Each supplied target must be in the effective head vocab.
pub fn target_log_probs(
    model: &LlamaModel,
    hidden: &Array,
    ids: &[u32],
    include_lse: bool,
) -> Result<(Array, Option<Array>)> {
    let vocab = model
        .head_post()
        .vocab_slice
        .unwrap_or(model.config.vocab_size);
    if ids.is_empty() || hidden.shape() != [ids.len(), model.config.hidden_size] {
        return Err(Error::InvalidArgument(
            "packed head scores require one hidden row per target".into(),
        ));
    }
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(Error::InvalidArgument(format!(
            "target token id {bad} >= vocabulary size {vocab}"
        )));
    }
    if ids.len() >= 1 << 24 {
        return Err(Error::Unsupported("more than 2^24 target tokens".into()));
    }
    let mut scores = target_scores(model, hidden, ids, ScoreTail::Shifted { include_lse })?;
    let lse = if include_lse { scores.pop() } else { None };
    Ok((scores.remove(0), lse))
}

/// Evaluate one Exact packed head chunk without a replay tape.
pub(crate) fn detached_logps(model: &LlamaModel, hidden: &Array, ids: &[u32]) -> Result<Vec<f32>> {
    let vocab = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if ids.is_empty() || ids.len() > super::LOSS_CHUNK_ROWS
        || hidden.shape() != [ids.len(), model.config.hidden_size]
        || ids.iter().any(|&id| id as usize >= vocab)
    {
        return Err(Error::InvalidArgument("invalid packed Exact score rows".into()));
    }
    let logits = exact_head_row(model, hidden)?;
    let targets = Array::from_indices(ids, &[ids.len()], model.device)?;
    let (_, shifted, log_mass) = shifted_partition(&logits)?;
    shifted.try_binary(&log_mass, BinaryOp::Sub)?.try_take_along_last(&targets)?.to_vec()
}

pub(super) fn replay_head_tail(
    tail: ScoreTail,
    route: Head,
    raw: &Array,
    bias: Option<&Array>,
    ids: &Array,
    post: HeadPost,
    cotangents: &[Option<Array>],
) -> Result<Array> {
    let (lo, hi) = route.rows;
    let primary = cotangents.first().is_some_and(Option::is_some);
    let lse = cotangents.get(1).is_some_and(Option::is_some);
    let seeds = cotangents
        .iter()
        .flatten()
        .map(|g| g.try_slice(0, lo, hi))
        .collect::<Result<Vec<_>>>()?;
    let (_, mut grads) = vjp(
        |p| {
            let logits = head_route::replay_logits(route, &p[0], bias, post, tail != ScoreTail::Nll)?;
            let _tail = head_route::replay(route, HeadOp::Tail);
            tail.score(&logits, ids, primary, lse)
        },
        std::slice::from_ref(raw),
        &seeds,
    )?;
    grads
        .pop()
        .ok_or_else(|| Error::Internal("missing head replay gradient".into()))
}

fn shifted_partition(logits: &Array) -> Result<(Array, Array, Array)> {
    let peak = logits.lse_shift(-1)?;
    let shifted = logits.try_binary(&peak, BinaryOp::Sub)?;
    let log_mass = shifted.try_exp()?.try_sum_axes(&[-1], true)?.try_log()?;
    Ok((peak, shifted, log_mass))
}

fn tempered(logits: &Array, temperature: f32) -> Result<Array> {
    if temperature == 1.0 {
        return Ok(logits.clone());
    }
    logits.try_binary(&Array::scalar(temperature, logits.device())?, BinaryOp::Div)
}

/// Same norm, projection and postprocessing as the shifted packed scorer for one row.
pub(crate) fn exact_head_row(model: &LlamaModel, hidden: &Array) -> Result<Array> {
    let normalized = model.norm_hidden_for_logits(hidden)?;
    let raw = model.try_head_linear()?.forward_with(&normalized, MatmulImpl::Exact)?;
    model.head_post().apply(&raw)?.try_astype(Dtype::F32)
}

pub(crate) fn selected_logit(logits: &Array, token: u32) -> Result<Array> {
    let ids = Array::from_indices(&[token], &[1], logits.device())?;
    logits.try_take_along_last(&ids)?.try_reshape(&[])
}

pub(crate) struct OnlineRowScores {
    pub(crate) selected: Array,
    pub(crate) lse: Array,
    pub(crate) logp: Array,
    pub(crate) max_abs: Array,
}

pub(crate) fn score_online_row(
    logits: &Array,
    token: u32,
    temperature: f32,
) -> Result<OnlineRowScores> {
    let (peak, shifted, log_mass) = shifted_partition(logits)?;
    let scaled = tempered(logits, temperature)?;
    let (scaled_shift, scaled_mass) = if temperature == 1.0 {
        (shifted, log_mass.clone())
    } else {
        let (_, shifted, mass) = shifted_partition(&scaled)?;
        (shifted, mass)
    };
    Ok(OnlineRowScores {
        selected: selected_logit(logits, token)?,
        max_abs: max_abs_logit(logits, &scaled, temperature)?,
        lse: peak.try_binary(&log_mass, BinaryOp::Add)?.try_reshape(&[])?,
        logp: selected_logit(&scaled_shift.try_binary(&scaled_mass, BinaryOp::Sub)?, token)?,
    })
}

const VFDPO_PHILOX_DOMAIN: u32 = 0x56464450;

pub(crate) fn sample_shifted_row(
    logits: &Array,
    temperature: f32,
    seed: u64,
    completed_steps: u32,
    slot: u32,
    emission: u32,
) -> Result<(u32, f32)> {
    let key = Key::new(seed).fold_in(VFDPO_PHILOX_DOMAIN).fold_in(completed_steps).fold_in(slot).fold_in(emission);
    sample_shifted_row_with_key(logits, temperature, key)
}

pub(crate) fn sample_shifted_row_with_key(
    logits: &Array,
    temperature: f32,
    key: Key,
) -> Result<(u32, f32)> {
    let logits = logits.try_astype(Dtype::F32)?;
    let scaled = tempered(&logits, temperature)?;
    let (_, shifted, log_mass) = shifted_partition(&scaled)?;
    let ids = categorical(&shifted, key)?;
    let logp = shifted.try_binary(&log_mass, BinaryOp::Sub)?.try_take_along_last(&ids)?;
    let magnitude = max_abs_logit(&logits, &scaled, temperature)?;
    crate::eval(&[&ids, &logp, &magnitude])?;
    let logp = super::super::scalar_value(&logp)?;
    let magnitude = super::super::scalar_value(&magnitude)?;
    Ok((ids.to_bits()?[0], if magnitude.is_finite() { logp } else { f32::NAN }))
}

fn max_abs_logit(raw: &Array, scaled: &Array, temperature: f32) -> Result<Array> {
    let max = raw.try_abs()?.try_max(-1)?;
    if temperature == 1.0 {
        return Ok(max);
    }
    max.try_maximum(&scaled.try_abs()?.try_max(-1)?)
}
