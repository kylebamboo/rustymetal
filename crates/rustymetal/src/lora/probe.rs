//! Read-only synthetic forward+backward probe step for Mode-A training autotune (`LoraTrainer`).
//!
//! Executes the exact same differentiable forward/backward graph and reverse-layer eval roots as
//! real training without calling `update()` / `AdamW::step()`, mutating `dropout_step`, mutating
//! pending accumulation, or touching adapter/optimizer weights.

use super::batch::{
    Batch, batch_loss, batch_loss_with_aux, batch_nll_sum, batch_nll_sum_with_aux,
    sample_aux_exit_pass,
};
use super::train::{LoraTrainer, scalar_value, trainable, widen_saved_grads};
use crate::grad::value_and_grad;
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};
use std::cell::RefCell;

/// Metrics returned by one read-only synthetic probe step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LoraProbeStepMetrics {
    pub loss: f32,
    pub forward_rows: usize,
}

/// Build a deterministic all-supervised synthetic LoRA [`Batch`] of `batch_size` rows and
/// forward input width `seq_width` (`seq_width + 1` tokens per row, all token IDs `< eff_vocab`).
pub fn build_synthetic_lora_batch(
    batch_size: usize,
    seq_width: usize,
    vocab_size: usize,
) -> Result<Batch> {
    if batch_size == 0 || seq_width == 0 {
        return Err(Error::InvalidArgument(format!(
            "synthetic LoRA probe requires batch_size >= 1 and seq_width >= 1, got ({batch_size}, {seq_width})"
        )));
    }
    if vocab_size == 0 {
        return Err(Error::InvalidArgument("synthetic LoRA probe requires vocab_size >= 1".into()));
    }
    let row_len = seq_width
        .checked_add(1)
        .ok_or_else(|| Error::InvalidArgument("synthetic LoRA probe seq_width overflow".into()))?;
    let mut seqs = Vec::with_capacity(batch_size);
    for row in 0..batch_size {
        let mut toks = Vec::with_capacity(row_len);
        for pos in 0..row_len {
            let id = ((row.wrapping_mul(31).wrapping_add(pos).wrapping_add(1)) % vocab_size) as u32;
            toks.push(id);
        }
        let mut mask = vec![true; row_len];
        mask[0] = false;
        seqs.push((toks, mask));
    }
    Batch::new(seqs, 0)
}

impl LoraTrainer {
    /// Run one read-only synthetic forward+backward step matching real training (`accum == 1` mean
    /// loss vs `accum > 1` summed NLL, exact leaves, saved-grad widening, and reverse-layer eval
    /// roots). Leaves adapter weights, `AdamW` state, `dropout_step`, and pending accumulation
    /// completely untouched.
    pub fn probe_fwd_bwd_step(
        &self,
        model: &LlamaModel,
        batch_size: usize,
        seq_width: usize,
        use_accum_nll_sum: bool,
    ) -> Result<LoraProbeStepMetrics> {
        self.ensure_no_pending()?;
        let t = trainable(model)?;
        let eff_vocab = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
        let batch = build_synthetic_lora_batch(batch_size, seq_width, eff_vocab)?;
        let step = self.dropout_step();
        let aux_w = self.loop_aux_exit_weight();
        let aux_pass = if aux_w > 0.0 {
            let p = crate::lora::validate_loop_aux_exit_weight(model, aux_w)?
                .ok_or_else(|| Error::Internal("nonzero aux weight missing num_passes".into()))?;
            let seed = model.adapter.as_ref().map_or(0, |a| a.config.seed);
            Some(sample_aux_exit_pass(seed, step, 0, p)?)
        } else {
            None
        };
        let aux_slot: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let (loss, grads) = {
            let _guard = model
                .adapter
                .as_ref()
                .map(|ad| ad.dropout_guard(step, 0))
                .transpose()?;
            value_and_grad(
                |_| {
                    if let Some(k) = aux_pass {
                        let (tot, main, aux) = if use_accum_nll_sum {
                            batch_nll_sum_with_aux(model, &batch, k, aux_w)?
                        } else {
                            batch_loss_with_aux(model, &batch, k, aux_w)?
                        };
                        *aux_slot.borrow_mut() = Some((main, aux));
                        Ok(tot)
                    } else if use_accum_nll_sum {
                        batch_nll_sum(model, &batch)
                    } else {
                        batch_loss(model, &batch)
                    }
                },
                &t.leaves,
            )?
        };
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let aux_pair = aux_slot.into_inner();
        let mut roots: Vec<&Array> = grads.iter().rev().collect();
        roots.push(&loss);
        if let Some((ref lm, ref la)) = aux_pair {
            roots.push(lm);
            roots.push(la);
        }
        crate::eval(&roots)?;
        let loss_val = scalar_value(&loss)?;
        if !loss_val.is_finite() {
            return Err(Error::Internal(format!("lora probe: non-finite loss {loss_val}")));
        }
        Ok(LoraProbeStepMetrics {
            loss: loss_val,
            forward_rows: batch_size.saturating_mul(seq_width),
        })
    }
}
