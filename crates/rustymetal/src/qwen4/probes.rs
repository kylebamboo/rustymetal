//! Exact, cacheless Qwen4 WSP probes. Residual steering uses its separate architecture gate.

use super::{Qwen4Env, Qwen4Extra, hc_combine};
use crate::nn::LlamaModel;
use crate::nn::probe_types::{MlpActivationKind, MlpActivationTap, gather_leading_rows, push_mlp_tap_arrays};
use crate::{Array, BinaryOp, Error, Result};

fn validate<'a>(
    model: &'a LlamaModel,
    tokens: &[u32],
    layers: &[usize],
    positions: Option<&[usize]>,
) -> Result<&'a Qwen4Extra> {
    let q4 = model.qwen4.as_deref().ok_or_else(|| Error::Unsupported("Qwen4 probes require a Qwen4 model".into()))?;
    if tokens.iter().copied().any(crate::vision::media::is_media) {
        return Err(Error::Unsupported("wsp probes are not supported on Qwen4 inputs with image tokens".into()));
    }
    if tokens.is_empty() {
        return Err(Error::InvalidArgument("Qwen4 probes require at least one token".into()));
    }
    if layers.iter().any(|&l| l >= model.layers.len()) {
        return Err(Error::InvalidArgument("Qwen4 probe layer out of range".into()));
    }
    if let Some(ps) = positions {
        crate::nn::probe_types::validate_positions(ps, tokens.len(), "Qwen4 probe positions")?;
    }
    model.check_active_adapter()?;
    Ok(q4)
}

fn gather_streams(x: &Array, positions: Option<&[usize]>) -> Result<Array> {
    let &[1, t, h, d] = x.shape() else {
        return Err(Error::Internal("expected single-sequence Qwen4 streams".into()));
    };
    let x = gather_leading_rows(&x.try_reshape(&[t, h, d])?, positions)?;
    x.try_reshape(&[1, x.shape()[0], h, d])
}

fn advance_probe(env: &Qwen4Env, model: &LlamaModel, layer: usize, res: &Array) -> Result<Array> {
    env.probe_layer(model, layer, res, false, false, None)?.0
        .ok_or_else(|| Error::Internal("missing Qwen4 probe residual".into()))
}

/// Cacheless Exact post-block residuals read through Qwen4's head hyper-connection.
pub fn probe_hidden_states(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], positions: Option<&[usize]>,
) -> Result<Vec<Array>> {
    let q4 = validate(model, tokens, layers, positions)?;
    let Some(&stop) = layers.iter().max() else { return Ok(Vec::new()); };
    let (env, mut res) = Qwen4Env::new(model, q4, tokens, 1, None, stop)?;
    let mut captures = vec![None; stop + 1];
    for (i, capture) in captures.iter_mut().enumerate() {
        res = advance_probe(&env, model, i, &res)?;
        if layers.contains(&i) {
            let x = env.readout(q4, &gather_streams(&res, positions)?)?;
            crate::eval(&[&res, &x])?;
            *capture = Some(x);
        } else {
            crate::eval(&[&res])?;
        }
    }
    layers.iter().map(|&i| captures[i].clone().ok_or_else(|| Error::Internal("missing Qwen4 hidden capture".into()))).collect()
}

/// Cacheless Exact routed pre-down activations and gated shared-expert activations.
pub fn probe_mlp_activations(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], positions: Option<&[usize]>, max_layers_per_pass: usize,
) -> Result<Vec<MlpActivationTap>> {
    let q4 = validate(model, tokens, layers, positions)?;
    if max_layers_per_pass == 0 {
        return Err(Error::InvalidArgument("max_layers_per_pass must be >= 1".into()));
    }
    let Some(&stop) = layers.iter().max() else { return Ok(Vec::new()); };
    let (env, mut res) = Qwen4Env::new(model, q4, tokens, 1, None, stop)?;
    let mut captures = vec![None; stop + 1];
    for i in 0..=stop {
        let (next, tap) = env.probe_layer(model, i, &res, layers.contains(&i), i == stop, positions)?;
        if let Some(mut tap) = tap {
            if let MlpActivationKind::Moe { shared_act: Some(act), shared_gate, .. } = &mut tap.kind
                && let Some(gate) = shared_gate.take()
            {
                *act = act.try_binary(&gate, BinaryOp::Mul)?;
            }
            captures[i] = Some(tap);
        }
        if let Some(next) = next {
            res = next;
        }
        if (i + 1).is_multiple_of(max_layers_per_pass) || i == stop {
            let mut roots: Vec<_> = (i < stop).then_some(&res).into_iter().collect();
            for tap in captures[i.saturating_sub(max_layers_per_pass - 1)..=i].iter().flatten() {
                push_mlp_tap_arrays(tap, &mut roots);
            }
            crate::eval(&roots)?;
        }
    }
    layers.iter().map(|&i| captures[i].clone().ok_or_else(|| Error::Internal("missing Qwen4 MLP capture".into()))).collect()
}

fn attention_state(
    model: &LlamaModel, tokens: &[u32], layer: usize, positions: Option<&[usize]>,
) -> Result<(Qwen4Env, super::cacheless::AttentionProbeState)> {
    let q4 = validate(model, tokens, &[layer], positions)?;
    let (env, mut res) = Qwen4Env::new(model, q4, tokens, 1, None, layer)?;
    for i in 0..layer {
        res = advance_probe(&env, model, i, &res)?;
        crate::eval(&[&res])?;
    }
    let f = env.ffn_input(model, q4, layer, &res, true)?;
    Ok((env, f.attention.ok_or_else(|| Error::Unsupported("Qwen4 attention probe requires a QSA layer".into()))?))
}

fn attention_tap(
    model: &LlamaModel, tokens: &[u32], layer: usize, positions: Option<&[usize]>, o: &Array,
) -> Result<crate::nn::probe_types::AttentionOInputTap> {
    let num_heads = model.config.num_heads;
    let head_dim = model.config.head_dim;
    let o_input = gather_leading_rows(&o.try_reshape(&[tokens.len(), num_heads * head_dim])?, positions)?;
    crate::eval(&[&o_input])?;
    Ok(crate::nn::probe_types::AttentionOInputTap { layer, num_heads, head_dim, o_input })
}

/// Cacheless Exact post-gate input to the QSA output projection at a physical layer.
pub fn probe_attention_o_input(
    model: &LlamaModel, tokens: &[u32], layer: usize, positions: Option<&[usize]>,
) -> Result<crate::nn::probe_types::AttentionOInputTap> {
    let (_, state) = attention_state(model, tokens, layer, positions)?;
    attention_tap(model, tokens, layer, positions, &state.gated_input)
}

/// Capture the gated QSA projection input and pull the post-block readout direction
/// back through the attention write, FFN HC and residual branch, and head HC.
pub fn probe_attention_pullback(
    model: &LlamaModel, tokens: &[u32], layer: usize, positions: &[usize], direction: &[f64],
) -> Result<(crate::nn::probe_types::AttentionOInputTap, Array)> {
    let (env, state) = attention_state(model, tokens, layer, Some(positions))?;
    let q4 = model.qwen4.as_deref().ok_or_else(|| Error::Internal("missing Qwen4 probe model".into()))?;
    let tap = attention_tap(model, tokens, layer, Some(positions), &state.gated_input)?;
    let d = model.config.hidden_size;
    let rows = positions.len();
    let gather = |x: &Array, width| gather_leading_rows(&x.try_reshape(&[tokens.len(), width])?, Some(positions));
    let y = gather(&state.output, d)?.try_reshape(&[1, rows, d])?;
    let res = gather_streams(&state.res, Some(positions))?;
    let hc = q4.config.hc_count;
    let inject = gather(&state.inject, hc)?.try_reshape(&[1, rows, hc])?;
    let seed = readout_seed(model, &y, rows, direction)?;
    crate::eval(&[&y, &res, &inject, &seed])?;
    let pulled = crate::lora::pullback_block_output(&y, &seed, |out| {
        let res = hc_combine(&res, out, &inject)?;
        let (ffn, inject) = q4.layers[layer].hc_ffn.forward_with_opts(
            &res, crate::MatmulImpl::Exact, Some(&q4.unit_d), false,
        )?;
        let inject = inject.ok_or_else(|| Error::Internal("Qwen4 layer missing FFN injection".into()))?;
        let (y, _) = crate::lora::feed_forward_probed(model, layer, &model.layers[layer], &ffn, false, false, None)?;
        let y = y.ok_or_else(|| Error::Internal("missing Qwen4 FFN output".into()))?;
        env.readout(q4, &hc_combine(&res, &y, &inject)?)
    })?;
    Ok((tap, pulled.try_reshape(&[rows, d])?))
}

fn readout_seed(model: &LlamaModel, output: &Array, rows: usize, direction: &[f64]) -> Result<Array> {
    let d = model.config.hidden_size;
    let values: Vec<f32> = direction.iter().map(|&v| v as f32).collect();
    if values.len() != d || values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument("invalid Qwen4 probe readout direction".into()));
    }
    Array::from_slice(&values, &[1, d], model.device)?.try_astype(output.dtype())?.try_broadcast_to(&[rows, d])
}

/// Pull one readout direction back to the FFN output at each requested position.
/// The unfused VJP includes per-stream head normalization and gates and the write coefficient
/// `2 * sigmoid(inject)` before summing the stream contributions.
pub fn probe_ffn_pullback(
    model: &LlamaModel, tokens: &[u32], layer: usize, positions: &[usize], direction: &[f64],
) -> Result<Array> {
    let q4 = validate(model, tokens, &[layer], Some(positions))?;
    let d = model.config.hidden_size;
    let (env, mut res) = Qwen4Env::new(model, q4, tokens, 1, None, layer)?;
    for i in 0..layer {
        res = advance_probe(&env, model, i, &res)?;
        crate::eval(&[&res])?;
    }
    let f = env.ffn_input(model, q4, layer, &res, false)?;
    let y = crate::lora::feed_forward_probed(model, layer, &model.layers[layer], &f.hidden, false, false, None)?
        .0.ok_or_else(|| Error::Internal("missing Qwen4 FFN output".into()))?;
    let rows = positions.len();
    let hc = q4.config.hc_count;
    let gather = |x: &Array, width| gather_leading_rows(&x.try_reshape(&[tokens.len(), width])?, Some(positions));
    let y = gather(&y, d)?.try_reshape(&[1, rows, d])?;
    let res = gather_streams(&f.res, Some(positions))?;
    let inject = gather(&f.inject, hc)?.try_reshape(&[1, rows, hc])?;
    let seed = readout_seed(model, &y, rows, direction)?;
    crate::eval(&[&y, &res, &inject, &seed])?;
    crate::lora::pullback_block_output(&y, &seed, |out| {
        env.readout(q4, &hc_combine(&res, out, &inject)?)
    })?.try_reshape(&[rows, d])
}
