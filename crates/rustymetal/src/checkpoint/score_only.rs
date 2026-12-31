//! Cacheless Exact trunk entry for detached full-sequence scoring.

use super::{GenericEnv, GenericKv, generic_layer_with_kv, hidden_uncached_with_fast};
use crate::lora::{Module, ROLES, SequenceBank, invalid_sequence_bank as invalid};
use crate::nn::{Block, FeedForward, LlamaModel, Mixer};
use crate::{Array, MatmulImpl, Result};

pub(crate) fn hidden_exact_for_scoring(model: &LlamaModel, tokens: &[u32]) -> Result<Array> {
    let (x, env) = inputs(model, tokens, 1)?;
    hidden_uncached_with_fast(model, x, &env, model.layers.len(), false)
}

pub(crate) fn hidden_exact_triplet(
    model: &LlamaModel,
    tokens: &[u32],
    bank: &SequenceBank<'_>,
    generation: u32,
    mut observe_layer: impl FnMut(&Array) -> Result<()>,
) -> Result<Array> {
    bank.validate(tokens.len(), generation)?;
    bank.check_model(model)?;
    let (mut hidden, env) = inputs(model, tokens, ROLES)?;
    for (index, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mixer, Mixer::Attention(_)) {
            return Err(invalid());
        }
        hidden = generic_layer_with_kv(
            model,
            &env,
            &hidden,
            index,
            false,
            GenericKv::Sequence(bank),
        )?;
        observe_layer(&hidden)?;
    }
    hidden.try_reshape(&[ROLES * tokens.len(), model.config.hidden_size])
}

fn inputs(model: &LlamaModel, tokens: &[u32], batch: usize) -> Result<(Array, GenericEnv)> {
    let t = tokens.len();
    if model.arch_id() != crate::nn::ArchId::Standard
        || model.layers.is_empty()
        || model.nanbeige.is_some()
        || model.config.sliding_window.is_some()
        || model.config.layer_attn.is_some()
        || model.f32_residual
        || model.media.is_some()
        || model.steer.is_some()
        || t == 0
        || u32::try_from(t).is_err()
        || model.effective_matmul() != MatmulImpl::Exact
        || model.checkpoint_schedule_active()
        || super::is_tracing()
        || model.config.attn_temp_scale.is_some()
    {
        return Err(invalid());
    }
    model.check_active_adapter()?;
    let x = model.embed.forward(tokens, model.device)?.try_reshape(&[
        1,
        t,
        model.config.hidden_size,
    ])?;
    let x = if batch == 1 {
        x
    } else {
        x.try_broadcast_to(&[batch, t, model.config.hidden_size])?
    };
    let (cos, sin, scale, mask) = model.generic_attention_geometry(0, t, t as u64)?;
    Ok((
        x,
        GenericEnv {
            b: batch,
            t,
            offset: 0,
            end: t,
            cos,
            sin,
            scale,
            mask,
            q_temp: None,
            fast_add_norm_ok: false,
        },
    ))
}

pub(super) fn adapt_projections<const N: usize>(
    bank: &SequenceBank<'_>,
    layer: usize,
    input: &Array,
    modules: [Module; N],
    outputs: Vec<Array>,
) -> Result<Vec<Array>> {
    if outputs.len() != N {
        return Err(invalid());
    }
    modules
        .into_iter()
        .zip(outputs)
        .map(|(module, base)| bank.adapt(layer, module, input, base))
        .collect()
}

pub(super) fn feed_forward(
    bank: &SequenceBank<'_>,
    layer: usize,
    block: &Block,
    input: &Array,
) -> Result<Array> {
    let FeedForward::Dense(mlp) = &block.mlp else {
        return Err(invalid());
    };
    let exact = MatmulImpl::Exact;
    let outputs = mlp.gate_up.forward_with(input, exact)?;
    let adapted = adapt_projections(bank, layer, input, [Module::Gate, Module::Up], outputs)?;
    let [gate, up] = adapted.as_slice() else {
        return Err(invalid());
    };
    let h = Array::try_swiglu(gate, up)?;
    bank.adapt(layer, Module::Down, &h, mlp.down.forward_with(&h, exact)?)
}
