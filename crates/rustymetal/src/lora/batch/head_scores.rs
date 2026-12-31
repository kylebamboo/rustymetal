//! Packed shifted-partition scores and their chunk-local replay.

use super::{head_route, target_scores};
use crate::array::train_trace::{Head, HeadOp};
use crate::grad::vjp;
use crate::muse::HeadPost;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScoreTail {
    Nll,
    Shifted { include_lse: bool },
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
        let m = logits.lse_shift(-1)?;
        let y = logits.try_binary(&m, BinaryOp::Sub)?;
        let l = y.try_exp()?.try_sum_axes(&[-1], true)?.try_log()?;
        let mut out = Vec::with_capacity(usize::from(primary) + usize::from(lse));
        if primary {
            out.push(y.try_binary(&l, BinaryOp::Sub)?.try_take_along_last(ids)?);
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
