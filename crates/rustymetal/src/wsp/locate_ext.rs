//! T0 `f64` differential attention-head displacement locator (`AttentionOInputTap`) and
//! gate-weighted `SharedExpert` activation mean accumulation (`docs/FP_CONTRACT_WSP.md` §8.3).

use super::locate::HeadScore;
use super::mutate::{check_wsp_supported, read_matrix_f32_slice};
use super::ops::{ColumnTarget, effective_dir_f64, norm_f64, resolve_column_target};
use crate::nn::{LlamaModel, Mixer};
use crate::steer::{AttentionOInputTap, MlpActivationKind, MlpActivationTap};
use crate::{Dtype, Error, Result};

/// Compute T0 `f64` per-channel mean of a pre-`o_proj` [`AttentionOInputTap`] (`[Q, H * hd]`).
pub fn mean_attention_o_input_t0(tap: &AttentionOInputTap) -> Result<Vec<f64>> {
    let expected_w = tap.num_heads.saturating_mul(tap.head_dim);
    let &[q, w] = tap.o_input.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mean_attention_o_input_t0: expected 2-D [Q, H*hd] o_input, got {:?}",
            tap.o_input.shape()
        )));
    };
    if q == 0 || w != expected_w {
        return Err(Error::InvalidArgument(format!(
            "mean_attention_o_input_t0: shape [{q}, {w}] incompatible with num_heads={} * head_dim={}",
            tap.num_heads, tap.head_dim
        )));
    }
    let vals = tap.o_input.try_astype(Dtype::F32)?.to_vec()?;
    let inv_q = 1.0_f64 / (q as f64);
    let mut acc = vec![0.0_f64; w];
    for qi in 0..q {
        let row = &vals[qi * w..(qi + 1) * w];
        for (dst, &v) in acc.iter_mut().zip(row) {
            let vf = f64::from(v);
            if !vf.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "mean_attention_o_input_t0: non-finite activation at token {qi}"
                )));
            }
            *dst += vf;
        }
    }
    for v in &mut acc {
        *v *= inv_q;
    }
    Ok(acc)
}

/// Pure T0 `f64` exact per-head signed differential displacement scorer:
/// `score[h] = sum_{col in h*hd..(h+1)*hd} (d_eff^T W_o[:, col] / ||d_eff||_2) * (mean_o_neg[col] - mean_o_pos[col])`.
///
/// Retains strictly positive finite scores (`score > 0.0 && score.is_finite()`), sorted descending
/// by `total_cmp` with ascending `head` tie-break, truncated to `top_k`.
#[allow(clippy::too_many_arguments)]
pub fn locate_attention_heads_differential_t0(
    w_o: &[f32],
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    d_eff: &[f64],
    mean_o_neg: &[f64],
    mean_o_pos: &[f64],
    top_k: usize,
) -> Result<Vec<(usize, f64)>> {
    let in_features = num_heads.saturating_mul(head_dim);
    if w_o.len() != d_model.saturating_mul(in_features) {
        return Err(Error::InvalidArgument(format!(
            "locate_attention_heads_differential_t0: w_o len {} != {d_model} * {in_features}",
            w_o.len()
        )));
    }
    if d_eff.len() != d_model {
        return Err(Error::InvalidArgument(format!(
            "locate_attention_heads_differential_t0: d_eff len {} != {d_model}",
            d_eff.len()
        )));
    }
    if mean_o_neg.len() != in_features || mean_o_pos.len() != in_features {
        return Err(Error::InvalidArgument(format!(
            "locate_attention_heads_differential_t0: mean_o lens ({}, {}) != {in_features}",
            mean_o_neg.len(),
            mean_o_pos.len()
        )));
    }
    let d_norm = norm_f64(d_eff);
    if !d_norm.is_finite() || d_norm == 0.0 || top_k == 0 {
        return Ok(Vec::new());
    }

    let mut scores = Vec::new();
    for h in 0..num_heads {
        let c0 = h * head_dim;
        let mut head_score = 0.0_f64;
        for col in c0..c0 + head_dim {
            let mut dot = 0.0_f64;
            for row in 0..d_model {
                dot += d_eff[row] * f64::from(w_o[row * in_features + col]);
            }
            let proj = dot / d_norm;
            let delta_o = mean_o_neg[col] - mean_o_pos[col];
            head_score += proj * delta_o;
        }
        if head_score > 0.0 && head_score.is_finite() {
            scores.push((h, head_score));
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.truncate(top_k);
    Ok(scores)
}

/// Locate top-`k` attention heads at `layer` using Exact pre-`o_proj` [`AttentionOInputTap`]s
/// (`o_gated = o ⊙ σ(gate)`), exact T0 `f64` signed per-head displacement, and full chain-rule
/// pullback [`effective_dir_f64`]. Refuses `Mixer::Linear` layers with `Error::Unsupported`.
pub fn locate_attention_heads_differential(
    model: &LlamaModel,
    layer: usize,
    d_res: &[f64],
    neg_tap: &AttentionOInputTap,
    pos_tap: &AttentionOInputTap,
    top_k: usize,
) -> Result<Vec<HeadScore>> {
    check_wsp_supported(model)?;
    if neg_tap.layer != layer || pos_tap.layer != layer {
        return Err(Error::InvalidArgument(format!(
            "locate_attention_heads_differential: tap layers ({}, {}) != requested layer {layer}",
            neg_tap.layer, pos_tap.layer
        )));
    }
    if let Some(ink) = &model.inkling2 {
        if layer >= ink.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            )));
        }
    } else {
        let blk = model.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                model.layers.len()
            ))
        })?;
        if !matches!(blk.mixer, Mixer::Attention(_)) {
            return Err(Error::Unsupported(format!(
                "locate_attention_heads_differential: layer {layer} is Mixer::Linear (no attention heads)"
            )));
        }
    }
    let num_heads = model.config.num_heads;
    let hd = match &model.gemma4 {
        Some(g4) => g4
            .layers
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("Gemma 4 layer {layer} out of range")))?
            .head_dim,
        None => model.config.head_dim,
    };
    let (w, d_model, in_features, _, pb) = resolve_column_target(model, layer, ColumnTarget::AttnOut)?;
    if in_features != num_heads * hd {
        return Err(Error::Internal(format!(
            "o_proj in_features {in_features} != num_heads ({num_heads}) * head_dim ({hd})"
        )));
    }
    let d_eff = effective_dir_f64(model, layer, pb, d_res)?;
    let mean_o_neg = mean_attention_o_input_t0(neg_tap)?;
    let mean_o_pos = mean_attention_o_input_t0(pos_tap)?;
    let w_f32 = read_matrix_f32_slice(w, 0, d_model, in_features)?;
    let scored = locate_attention_heads_differential_t0(
        &w_f32,
        d_model,
        num_heads,
        hd,
        &d_eff,
        &mean_o_neg,
        &mean_o_pos,
        top_k,
    )?;
    Ok(scored
        .into_iter()
        .map(|(head, score)| HeadScore { layer, head, score })
        .collect())
}

/// Compute T0 `f64` mean `SharedExpert` pre-`down` activation from an [`MlpActivationTap`],
/// weighting each token `t` by exact `f64::from(g_t)` when `shared_gate` (`σ(w_gate^T h_t)`) is
/// present (`Qwen2-MoE` / `Qwen3.5-MoE`), or `1.0` when ungated.
pub fn mean_shared_expert_act_t0(tap: &MlpActivationTap) -> Result<Vec<f64>> {
    let MlpActivationKind::Moe { shared_act, shared_gate, .. } = &tap.kind else {
        return Err(Error::InvalidArgument(format!(
            "mean_shared_expert_act_t0: layer {} tap is not MlpActivationKind::Moe",
            tap.layer
        )));
    };
    let Some(act_arr) = shared_act else {
        return Err(Error::InvalidArgument(format!(
            "mean_shared_expert_act_t0: layer {} MoE tap has no shared_expert activation",
            tap.layer
        )));
    };
    let &[q, i_s] = act_arr.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mean_shared_expert_act_t0: expected 2-D [Q, I_s] shared_act, got {:?}",
            act_arr.shape()
        )));
    };
    if q == 0 {
        return Err(Error::InvalidArgument(
            "mean_shared_expert_act_t0: shared_act has 0 tokens".into(),
        ));
    }
    let act_vals = act_arr.try_astype(Dtype::F32)?.to_vec()?;
    let gate_vals: Option<Vec<f32>> = match shared_gate {
        Some(g_arr) => {
            if g_arr.size() != q {
                return Err(Error::InvalidArgument(format!(
                    "mean_shared_expert_act_t0: shared_gate size {} != Q {q}",
                    g_arr.size()
                )));
            }
            Some(g_arr.try_astype(Dtype::F32)?.to_vec()?)
        }
        None => None,
    };
    let inv_q = 1.0_f64 / (q as f64);
    let mut acc = vec![0.0_f64; i_s];
    for qi in 0..q {
        let g_t = match &gate_vals {
            Some(gs) => {
                let g = f64::from(gs[qi]);
                if !g.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "mean_shared_expert_act_t0: non-finite shared_gate at token {qi}"
                    )));
                }
                g
            }
            None => 1.0_f64,
        };
        let row = &act_vals[qi * i_s..(qi + 1) * i_s];
        for (dst, &a) in acc.iter_mut().zip(row) {
            let af = f64::from(a);
            if !af.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "mean_shared_expert_act_t0: non-finite shared_act at token {qi}"
                )));
            }
            *dst += g_t * af;
        }
    }
    for v in &mut acc {
        *v *= inv_q;
    }
    Ok(acc)
}
