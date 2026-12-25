//! Exact-mode canary evaluation with a T0 per-layer and cumulative KL budget.

use crate::gguf_write::check_interrupt;
use crate::nn::LlamaModel;
use crate::{AttnImpl, Dtype, Error, ExecMode, MatmulImpl, Result};
use reference::kl::kl_divergence_logits_t0_shifted;

/// The limit on each candidate's increase and the limit relative to the original model.
#[derive(Clone, Copy, Debug)]
pub struct KlLimits {
    pub per_layer: f64,
    pub cumulative: f64,
}

impl Default for KlLimits {
    fn default() -> Self {
        Self {
            per_layer: 0.005,
            cumulative: 0.02,
        }
    }
}

impl KlLimits {
    pub fn validate(self) -> Result<()> {
        for (flag, limit) in [
            ("--max-kl", self.cumulative),
            ("--max-layer-kl", self.per_layer),
        ] {
            if !limit.is_finite() || limit <= 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "{flag} must be finite and > 0"
                )));
            }
        }
        Ok(())
    }
}

/// Cumulative KL against the original checkpoint and its increase from the last accepted edit.
#[derive(Clone, Copy, Debug)]
pub struct KlTrial {
    pub cumulative: f64,
    pub delta: f64,
    pub accepted: bool,
}

/// A fixed calibration corpus, original per-token logits, and last accepted KL.
pub struct Ratchet<'a> {
    sequences: &'a [Vec<u32>],
    baseline: Vec<Vec<f32>>,
    limits: KlLimits,
    vocab: usize,
    accepted_kl: f64,
}

pub(super) fn require_exact(model: &LlamaModel) -> Result<()> {
    if model.exec_mode != ExecMode::Exact
        || model.attn_impl != AttnImpl::Exact
        || model.matmul_impl != MatmulImpl::Exact
    {
        return Err(Error::InvalidArgument(
            "prune ratchet requires Exact execution, attention and matmul".into(),
        ));
    }
    Ok(())
}

fn logits(model: &LlamaModel, tokens: &[u32]) -> Result<Vec<f32>> {
    check_interrupt()?;
    let hidden = model.hidden_states(tokens)?;
    model
        .exact_logits_from_hidden(&hidden)?
        .try_astype(Dtype::F32)?
        .to_vec()
}

impl<'a> Ratchet<'a> {
    pub fn new(model: &LlamaModel, sequences: &'a [Vec<u32>], limits: KlLimits) -> Result<Self> {
        require_exact(model)?;
        limits.validate()?;
        if sequences.is_empty() || sequences.iter().any(Vec::is_empty) {
            return Err(Error::InvalidArgument(
                "prune ratchet requires nonempty calibration sequences".into(),
            ));
        }
        let mut baseline = Vec::with_capacity(sequences.len());
        let mut vocab = None;
        for tokens in sequences {
            let values = logits(model, tokens)?;
            let width = values.len() / tokens.len();
            if width == 0
                || width * tokens.len() != values.len()
                || vocab.is_some_and(|previous| previous != width)
                || values.iter().any(|x| !x.is_finite())
            {
                return Err(Error::InvalidArgument(
                    "prune ratchet requires finite logits with a fixed vocabulary width".into(),
                ));
            }
            vocab = Some(width);
            baseline.push(values);
        }
        Ok(Self {
            sequences,
            baseline,
            limits,
            vocab: vocab.unwrap_or_default(),
            accepted_kl: 0.0,
        })
    }

    /// Try one edit with its previous state. Restore that state on rejection or evaluation error.
    /// The edit must leave the model unmodified if it returns an error.
    pub fn try_layer<S>(
        &mut self,
        model: &mut LlamaModel,
        edit: impl FnOnce(&mut LlamaModel) -> Result<S>,
        restore: impl FnOnce(&mut LlamaModel, S),
    ) -> Result<KlTrial> {
        let previous = edit(model)?;
        let trial = self.evaluate(model);
        if trial.as_ref().is_ok_and(|t| t.accepted) {
            self.accepted_kl = trial.as_ref().map_or(self.accepted_kl, |t| t.cumulative);
        } else {
            restore(model, previous);
        }
        trial
    }

    fn evaluate(&self, model: &LlamaModel) -> Result<KlTrial> {
        require_exact(model)?;
        let mut sum = 0.0;
        let mut count = 0_u64;
        for (tokens, baseline) in self.sequences.iter().zip(&self.baseline) {
            let candidate = logits(model, tokens)?;
            if baseline.len() != candidate.len() {
                return Err(Error::InvalidArgument(
                    "prune ratchet candidate logit shape changed".into(),
                ));
            }
            for (base_row, edited_row) in baseline
                .chunks_exact(self.vocab)
                .zip(candidate.chunks_exact(self.vocab))
            {
                let kl = kl_divergence_logits_t0_shifted(base_row, edited_row)
                    .map_err(Error::InvalidArgument)?;
                sum += kl;
                count += 1;
            }
        }
        let cumulative = sum / count as f64;
        let delta = cumulative - self.accepted_kl;
        Ok(KlTrial {
            cumulative,
            delta,
            accepted: cumulative.is_finite()
                && cumulative <= self.limits.cumulative
                && delta <= self.limits.per_layer,
        })
    }
}
