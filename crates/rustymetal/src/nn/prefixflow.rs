//! Forward-only native K/V reuse in the ordinary Exact decoder.

use super::{ArchId, FeedForward, LlamaModel};
use crate::alloc::Storage;
use crate::array::{Node, row_of, validate_shape};
use crate::checkpoint::{GenericEnv, GenericKv, generic_layer_with_kv};
use crate::{Array, AttnImpl, AttnMask, Error, ExecMode, MatmulImpl, Result};
use std::sync::{Arc, Weak};

pub(crate) struct CapturedPrefix {
    layers: Vec<(Array, Array)>,
    tail: Array,
    rows: usize,
}

pub(crate) struct PrefixLifetime(Vec<(Weak<Node>, Weak<Storage>)>);

impl PrefixLifetime {
    pub(crate) fn released(&self) -> bool {
        self.0
            .iter()
            .all(|(node, storage)| node.strong_count() == 0 && storage.strong_count() == 0)
    }
}

impl CapturedPrefix {
    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn lifetime(&self) -> Result<PrefixLifetime> {
        let roots = self
            .layers
            .iter()
            .flat_map(|(k, v)| [k, v])
            .chain([&self.tail]);
        let handles = roots
            .map(|a| {
                let storage = a.storage().ok_or_else(|| {
                    Error::Internal("prefixflow: capture was not evaluated".into())
                })?;
                Ok((Arc::downgrade(&a.0), Arc::downgrade(&storage)))
            })
            .collect::<Result<_>>()?;
        Ok(PrefixLifetime(handles))
    }
}

impl LlamaModel {
    /// The caller supplies the exact model type or architecture from the loader input. The
    /// generic runtime architecture also covers other families, so it cannot serve as that witness.
    pub(crate) fn prefixflow_eligible(&self, model_type: Option<&str>, widths: [usize; 2]) -> bool {
        let c = &self.config;
        matches!(model_type, Some("llama" | "qwen2" | "qwen3"))
            && self.arch_id() == ArchId::Standard
            && self.exec_mode == ExecMode::Exact
            && self.effective_matmul() == MatmulImpl::Exact
            && matches!(self.attn_impl, AttnImpl::Exact)
            && matches!(c.rope_scaling, crate::rope::Scaling::None)
            && c.layer_attn.is_none()
            && c.attn_temp_scale.is_none()
            && !c.language_model_prefix
            && c.moe.is_none()
            && !self.f32_residual
            && self.steer.is_none()
            && self.media.is_none()
            && !self.embed.is_host_offloaded()
            && !self.layers.is_empty()
            && self.layers.len() == c.num_layers
            && self
                .layers
                .iter()
                .all(|b| b.attn().is_some() && matches!(b.mlp, FeedForward::Dense(_)))
            && matches!(self.active_adapter(), crate::lora::ActiveAdapter::Model(ad)
                if ad.config.dropout == 0.0 && !ad.has_trainable_lm_head())
            && self.validate_checkpoint_schedule().is_ok()
            && self.swa_window().is_ok()
            && widths.into_iter().all(|t| {
                // The absolute causal offset, attention row length and flattened
                // projection shapes must be representable before capture.
                row_of(&[t]).is_ok()
                    && validate_shape(&[t, c.hidden_size]).is_ok()
                    && validate_shape(&[t, c.num_heads, c.head_dim]).is_ok()
                    && validate_shape(&[t, c.intermediate_size]).is_ok()
            })
    }

    pub(crate) fn generic_attention_geometry(
        &self,
        offset: u32,
        t: usize,
        horizon: u64,
    ) -> Result<(Array, Array, f32, AttnMask)> {
        let c = &self.config;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let (cos, sin) = crate::rope::scaled_tables(
            offset,
            t,
            rotary,
            c.rope_theta,
            &c.rope_scaling,
            horizon,
            self.device,
        )?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal {
            offset,
            window: self.swa_window()?,
        };
        Ok((cos, sin, scale, mask))
    }

    fn prefixflow_input(
        &self,
        tokens: &[u32],
        offset: usize,
        horizon: usize,
    ) -> Result<(Array, GenericEnv)> {
        let t = tokens.len();
        let x = self.embed.forward(tokens, self.device)?.try_reshape(&[
            1,
            t,
            self.config.hidden_size,
        ])?;
        let off32 = u32::try_from(offset)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let (cos, sin, scale, mask) = self.generic_attention_geometry(off32, t, horizon as u64)?;
        Ok((
            x,
            GenericEnv {
                b: 1,
                t,
                offset,
                end: horizon,
                cos,
                sin,
                scale,
                mask,
                q_temp: None,
                fast_add_norm_ok: false,
            },
        ))
    }

    pub(crate) fn capture_prefix(&self, tokens: &[u32], horizon: usize) -> Result<CapturedPrefix> {
        self.check_active_adapter()?;
        let (mut x, env) = self.prefixflow_input(tokens, 0, horizon)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let next =
                generic_layer_with_kv(self, &env, &x, i, true, GenericKv::Capture(&mut layers))?;
            let (k, v) = &layers[i];
            crate::eval(&[&next, k, v])?;
            x = next;
        }
        let rows = tokens.len();
        let tail = x
            .try_reshape(&[rows, self.config.hidden_size])?
            .try_slice(0, rows - 1, rows)?
            .try_copy()?;
        crate::eval(&[&tail])?;
        Ok(CapturedPrefix { layers, tail, rows })
    }

    pub(crate) fn forward_prefixflow_suffix(
        &self,
        prefix: &CapturedPrefix,
        tokens: &[u32],
    ) -> Result<Array> {
        if tokens.is_empty() {
            return Ok(prefix.tail.clone());
        }
        let horizon = prefix.rows + tokens.len();
        let (mut x, env) = self.prefixflow_input(tokens, prefix.rows, horizon)?;
        for (i, kv) in prefix.layers.iter().enumerate() {
            x = generic_layer_with_kv(self, &env, &x, i, true, GenericKv::Append(kv))?;
        }
        let x = x.try_reshape(&[tokens.len(), self.config.hidden_size])?;
        Array::try_concatenate(&[&prefix.tail, &x], 0)
    }
}
