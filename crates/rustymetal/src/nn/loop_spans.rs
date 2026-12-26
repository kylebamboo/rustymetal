//! Unified cross-architecture looped-trunk metadata, `--loop-passes` clamping, and
//! early-pass auxiliary exit dispatch across `Inkling-2`, `Nanbeige`, and `GLM 5.4`.

use super::LlamaModel;
use crate::{Array, Error, Result};

/// One contiguous range `[start, end_excl)` of physical decoder layers executed `num_passes` times.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LoopedSpan {
    pub start: usize,
    pub end_excl: usize,
    pub num_passes: usize,
}

impl LlamaModel {
    /// Return every active looped physical-layer span (`num_passes > 1`) across `Inkling-2`,
    /// `Nanbeige`, and `GLM 5.4` decoders (empty for non-looped or single-pass models).
    pub fn looped_layer_spans(&self) -> Vec<LoopedSpan> {
        let mut spans = Vec::new();
        if let Some(lp) = self.inkling2.as_deref().and_then(|i| i.config.loop_cfg.as_ref())
            && lp.num_passes > 1 && lp.core_start < lp.core_end
        {
            spans.push(LoopedSpan { start: lp.core_start, end_excl: lp.core_end, num_passes: lp.num_passes });
        }
        if let Some(nb) = self.nanbeige && nb.loops > 1 && nb.phys_layers > 0 {
            spans.push(LoopedSpan { start: 0, end_excl: nb.phys_layers, num_passes: nb.loops });
        }
        if let Some(lc) = self.glm5.as_deref().and_then(|g| g.config.loop_cfg.as_ref())
            && lc.loop_cycles > 1 && lc.loop_start < lc.loop_end
        {
            spans.push(LoopedSpan { start: lc.loop_start, end_excl: lc.loop_end, num_passes: lc.loop_cycles });
        }
        spans
    }

    /// Clamp a single-span looped decoder's pass count to `passes` (`1..=P`) for reduced-pass
    /// inference (`--loop-passes`). Fails closed on non-looped, multi-span, or out-of-range values.
    pub fn set_loop_passes(&mut self, passes: usize) -> Result<()> {
        let spans = self.looped_layer_spans();
        if spans.len() != 1 {
            return Err(Error::InvalidArgument("--loop-passes requires a single-span looped model (Inkling-2, Nanbeige, or GLM 5.4)".into()));
        }
        let max_passes = spans[0].num_passes;
        if passes == 0 || passes > max_passes {
            return Err(Error::InvalidArgument(format!("--loop-passes {passes} out of range 1..={max_passes}")));
        }
        if let Some(lp) = self.inkling2.as_deref_mut().and_then(|i| i.config.loop_cfg.as_mut()) {
            lp.num_passes = passes;
            return Ok(());
        }
        if let Some(nb) = self.nanbeige.as_mut() {
            nb.loops = passes;
            return Ok(());
        }
        if let Some(g5) = self.glm5.as_deref_mut() && let Some(lc) = g5.config.loop_cfg.as_mut() {
            lc.loop_cycles = passes;
            g5.loop_gates.truncate(passes);
            return Ok(());
        }
        Err(Error::Internal("looped_layer_spans reported a span without backing config".into()))
    }

    /// Batched cacheless training forward with an optional early-pass auxiliary exit (`1..=P - 1`).
    /// When `aux_pass` is `None`, delegates directly to [`LlamaModel::hidden_states_batch_padded`].
    pub(crate) fn hidden_states_batch_with_aux_exit(
        &self, tokens: &[u32], batch: usize, pad_mask: Option<&Array>, aux_pass: Option<usize>,
    ) -> Result<(Array, Option<Array>)> {
        let Some(k) = aux_pass else {
            return Ok((self.hidden_states_batch_padded(tokens, batch, pad_mask)?, None));
        };
        if batch == 0 || !tokens.len().is_multiple_of(batch) || tokens.is_empty() {
            return Err(Error::InvalidArgument(format!("{} tokens do not form {batch} non-empty rows", tokens.len())));
        }
        self.check_active_adapter()?;
        let t = tokens.len() / batch;
        let d = self.config.hidden_size;
        let (main_flat, aux_flat) = if let Some(ink) = self.inkling2.as_deref() {
            crate::inkling2::forward_hidden_with_aux(self, ink, tokens, batch, k)?
        } else if self.nanbeige.is_some() {
            crate::checkpoint::hidden_nanbeige_with_aux(self, tokens, batch, k)?
        } else {
            return Err(Error::InvalidArgument("auxiliary loop exit requires a trainable looped model".into()));
        };
        Ok((main_flat.try_reshape(&[batch, t, d])?, Some(aux_flat.try_reshape(&[batch, t, d])?)))
    }
}
