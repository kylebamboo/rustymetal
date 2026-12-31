//! Read-only synthetic forward+backward probe step for Mode-A training autotune (`DpoTrainer`).
//!
//! Preserves configured `DpoConfig` and reference policy:
//! - DPO and APO-Down with `use_ref_cache == true`: synthetic finite `F32[B]` refs (never touches real
//!   `self.ref_cache` or `dpo_ref_meta.json` / ref-cache files).
//! - DPO and APO-Down with `use_ref_cache == false`: actual detached base ref pass via `ref_pair_nll_sums`
//!   (`DetachedRefGuard` suspends & restores both `checkpoint_every` and `checkpoint_mask`).
//! - SimPO, ORPO, and token-weighted use no refs. Token-weighted scores unit weights.
//!
//! Never calls `update()` / `AdamW::step()`, never mutates `dropout_step` or adapter/optimizer state.

use super::{DpoTrainer, trainable};
use crate::dpo::loss::ref_pair_nll_sums;
use crate::dpo::{PreferenceBatch, PreferenceLossKind, PreferencePair};
use crate::lora::scalar_value;
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

/// Metrics returned by one read-only synthetic DPO probe step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpoProbeStepMetrics {
    pub loss_sum: f32,
    pub forward_rows: usize,
}

/// Build a deterministic synthetic [`PreferenceBatch`] with 1 shared prompt token and distinct
/// all-supervised chosen/rejected completions (`chosen_width` / `rejected_width` forward input rows).
pub fn build_synthetic_dpo_batch(
    batch_size: usize,
    chosen_width: usize,
    rejected_width: usize,
    vocab_size: usize,
) -> Result<PreferenceBatch> {
    if batch_size == 0 || chosen_width == 0 || rejected_width == 0 {
        return Err(Error::InvalidArgument(format!(
            "synthetic DPO probe requires positive batch/widths, got ({batch_size}, {chosen_width}, {rejected_width})"
        )));
    }
    if vocab_size < 2 {
        return Err(Error::InvalidArgument("synthetic DPO probe requires vocab_size >= 2".into()));
    }
    let mut pairs = Vec::with_capacity(batch_size);
    for row in 0..batch_size {
        let prompt_tok = (row % vocab_size) as u32;
        let mut chosen_tokens = Vec::with_capacity(chosen_width.saturating_add(1));
        chosen_tokens.push(prompt_tok);
        for pos in 0..chosen_width {
            let id = ((row.wrapping_mul(37).wrapping_add(pos).wrapping_add(1)) % vocab_size) as u32;
            chosen_tokens.push(id);
        }
        let mut rejected_tokens = Vec::with_capacity(rejected_width.saturating_add(1));
        rejected_tokens.push(prompt_tok);
        for pos in 0..rejected_width {
            let id = ((row.wrapping_mul(53).wrapping_add(pos).wrapping_add(2)) % vocab_size) as u32;
            rejected_tokens.push(id);
        }
        pairs.push(PreferencePair {
            chosen_tokens,
            rejected_tokens,
            prompt_len: 1,
        });
    }
    PreferenceBatch::new(pairs, 0)
}

impl DpoTrainer {
    /// Run one read-only synthetic forward+backward step matching real preference training without
    /// mutating adapter weights, `AdamW` state, `dropout_step`, pending accumulation, or ref cache.
    pub fn probe_fwd_bwd_step(
        &self,
        model: &mut LlamaModel,
        batch_size: usize,
        chosen_width: usize,
        rejected_width: usize,
        use_ref_cache: bool,
    ) -> Result<DpoProbeStepMetrics> {
        self.probe_fwd_bwd_step_with_check(
            model,
            batch_size,
            chosen_width,
            rejected_width,
            use_ref_cache,
            &mut || Ok(()),
        )
    }

    /// Like [`Self::probe_fwd_bwd_step`], invoking `on_eval_boundary` after each internal eval
    /// boundary so Mode-A live memory/swap limits can abort mid-step cleanly.
    pub fn probe_fwd_bwd_step_with_check(
        &self,
        model: &mut LlamaModel,
        batch_size: usize,
        chosen_width: usize,
        rejected_width: usize,
        use_ref_cache: bool,
        on_eval_boundary: &mut impl FnMut() -> Result<()>,
    ) -> Result<DpoProbeStepMetrics> {
        self.ensure_no_pending()?;
        self.config.validate()?;
        let t = trainable(model)?;
        let eff_vocab = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
        let batch = build_synthetic_dpo_batch(batch_size, chosen_width, rejected_width, eff_vocab)?;
        let batch = if self.config.kind == PreferenceLossKind::TokenWeighted {
            batch.with_unit_probe_weights()
        } else {
            batch
        };
        let kind = self.config.kind;
        if kind.requires_ref_cache() {
            return Err(Error::InvalidArgument(
                "dpo-train: --autotune is not supported with --loss vfdpo".into(),
            ));
        }
        let refs = match (kind.uses_reference_nlls(), use_ref_cache) {
            (true, true) => {
                // Synthetic finite F32[B] refs — never touches real ref_cache or ref files.
                let rw = Array::from_slice(&vec![1.0_f32; batch_size], &[batch_size], model.device)?;
                let rl = Array::from_slice(&vec![1.25_f32; batch_size], &[batch_size], model.device)?;
                Some((rw, rl))
            }
            (true, false) => {
                let r = ref_pair_nll_sums(model, &batch)?;
                on_eval_boundary()?;
                Some(r)
            }
            (false, _) => None,
        };
        let (loss_sum, grads, rw, rl) =
            self.eval_batch_grad_with_refs(model, &batch, &t, 0, refs, super::EvalHooks {
                boundary: on_eval_boundary, prefixflow: None,
                pair_indices: None,
            })?;
        let mut roots: Vec<&Array> = grads.iter().rev().collect();
        roots.extend([&loss_sum, &rw, &rl]);
        crate::eval(&roots)?;
        on_eval_boundary()?;
        let loss_val = scalar_value(&loss_sum)?;
        if !loss_val.is_finite() {
            return Err(Error::Internal(format!("dpo probe: non-finite loss {loss_val}")));
        }
        Ok(DpoProbeStepMetrics {
            loss_sum: loss_val,
            forward_rows: batch_size.saturating_mul(chosen_width.saturating_add(rejected_width)),
        })
    }
}
