//! Sealed K/V dispatch for Gemma 4 donor and reader layers.

use super::{Gemma4Env, Gemma4Extra};
use crate::kvcache::{KvCache, KvPlane, tq4::{KvLayer, sealed::keqv}};
use crate::nn::{LlamaModel, Mixer};
use crate::{Array, Result};

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_donor(
    model: &LlamaModel, cache: &KvCache, donor: usize, q: &Array,
    (k, v): (&KvPlane, &KvPlane), (t, window): (usize, u32), fast: bool,
) -> Result<Array> {
    if let Mixer::Attention(a) = &model.layers[donor].mixer
        && let Some(norm) = &a.k_norm
        && let Some(out) = keqv::attend_donor(q, k, v, donor as u32, cache.len(), fast, &norm.weight)?
    {
        return Ok(out);
    }
    cache.attend_readonly(donor as u32, q, k, v, t, 1.0, window, model.attn_impl, fast)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_donor(
    model: &LlamaModel, g4: &Gemma4Extra, env: &Gemma4Env, cache: &KvCache, slot: usize,
    (q, k, v): (&Array, &Array, &Array), pre: Option<Array>, key_weight: &Array, window: u32, fast: bool,
) -> Result<(Array, KvLayer)> {
    if let Some(pre) = pre {
        return cache.attend_dyadic_append(slot, &pre, q, k, v, 1.0, model.attn_impl, fast);
    }
    if !g4.layers[slot].has_v_proj && !g4.config.is_swa[slot] && env.img_spans.is_empty()
        && model.config.rope_scaling.attention_factor() == 1.0
        && let Some(result) = keqv::try_append(
            cache, slot, q, k, v, key_weight, g4.rope_freqs_global.as_deref(), model.attn_impl, fast,
        )?
    {
        return Ok(result);
    }
    cache.attend_window_mode(slot, q, k, v, 1.0, window, model.attn_impl, fast)
}
