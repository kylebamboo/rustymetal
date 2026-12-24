//! Shared spine-architecture helpers (`DeepSeek2` MLA & `GLM-5` / `KimiLinear` KDA + DSA) for
//! WSP layer counting, FFN/head geometry lookup, mapped-weight detachment, and logical parameter
//! accounting.

use super::{account_experts_quant, account_linear_quant, account_proj_quant};
use crate::deepseek2::MlaQueryProj;
use crate::glm5::model::{Glm5DsaBlock, Glm5Mixer};
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Error, Result};
use std::collections::HashSet;

/// Effective trunk layer count for WSP indexing across standard, Inkling 2, DeepSeek2, and GLM-5 models.
pub(crate) fn wsp_num_layers(model: &LlamaModel) -> usize {
    if let Some(ink) = &model.inkling2 {
        ink.layers.len()
    } else if let Some(ds) = &model.deepseek2 {
        ds.layers.len()
    } else if let Some(g5) = &model.glm5 {
        g5.layers.len()
    } else if let Some(n) = crate::nn::probes_nh::nh_num_layers(model) {
        n
    } else {
        model.layers.len()
    }
}

/// Borrow the [`FeedForward`] sublayer of `layer` for standard, DeepSeek2, GLM-5, and LFM2 models.
pub(crate) fn wsp_layer_ffn(model: &LlamaModel, layer: usize) -> Option<&FeedForward> {
    if let Some(ds) = &model.deepseek2 {
        ds.layers.get(layer).map(|b| &b.mlp)
    } else if let Some(g5) = &model.glm5 {
        g5.layers.get(layer).map(|b| &b.mlp)
    } else if model.nemotron_h.is_some() {
        crate::nn::probes_nh::nh_layer_ffn(model, layer)
    } else {
        model.layers.get(layer).map(|b| &b.mlp)
    }
}

pub(crate) fn wsp_num_experts_at_layer(model: &LlamaModel, layer: usize) -> Option<usize> {
    if let Some(ink) = &model.inkling2 {
        return ink.layers.get(layer).map(|l| l.moe.router.out_features());
    }
    if let Some(g4) = &model.gemma4 {
        return g4.layers.get(layer).and_then(|gl| gl.moe.as_ref()).map(|_| g4.config.num_experts);
    }
    if let Some(n) = crate::nn::probes_nh::nh_num_experts_at_layer(model, layer) {
        return n;
    }
    match wsp_layer_ffn(model, layer) {
        Some(FeedForward::Moe(_)) => model.config.moe.as_ref().map(|mc| mc.num_experts),
        _ => None,
    }
}

/// Resolve `(num_heads, head_dim)` of `o_proj` for `ScaleAttentionHead` and head locators.
/// Refuses non-attention mixers (`Mixer::Linear`, `Glm5Mixer::Kda`) with `Error::Unsupported`.
pub(crate) fn wsp_attn_head_geometry(model: &LlamaModel, layer: usize) -> Result<(usize, usize)> {
    if let Some(ink) = &model.inkling2 {
        if layer >= ink.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            )));
        }
        return Ok((model.config.num_heads, model.config.head_dim));
    }
    if let Some(ds) = &model.deepseek2 {
        if layer >= ds.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ds.layers.len()
            )));
        }
        return Ok((ds.config.num_heads, ds.config.v_head_dim));
    }
    if let Some(g5) = &model.glm5 {
        let blk = g5.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                g5.layers.len()
            ))
        })?;
        if !matches!(blk.mixer, Glm5Mixer::Dsa(_)) {
            return Err(Error::Unsupported(format!(
                "layer {layer} is Glm5Mixer::Kda (no AttnOut o_proj)"
            )));
        }
        return Ok((g5.config.mla.num_heads, g5.config.mla.v_head_dim));
    }
    if let Some(res) = crate::nn::probes_nh::nh_attn_head_geometry(model, layer) {
        return res;
    }
    let blk = model.layers.get(layer).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "layer {layer} out of range for model with {} layers",
            model.layers.len()
        ))
    })?;
    if !matches!(blk.mixer, Mixer::Attention(_)) {
        return Err(Error::Unsupported(format!(
            "layer {layer} is Mixer::Linear (no AttnOut o_proj)"
        )));
    }
    let hd = match &model.gemma4 {
        Some(g4) => g4
            .layers
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("Gemma 4 layer {layer} out of range")))?
            .head_dim,
        None => model.config.head_dim,
    };
    Ok((model.config.num_heads, hd))
}

pub(crate) fn has_sigmoid_pre_input_moe(model: &LlamaModel) -> bool {
    let sig = |f: &FeedForward| matches!(f, FeedForward::Moe(m) if m.sigmoid_pre_input);
    model.layers.iter().any(|b| sig(&b.mlp))
        || model.deepseek2.as_ref().is_some_and(|ds| ds.layers.iter().any(|b| sig(&b.mlp)))
        || model.glm5.as_ref().is_some_and(|g5| g5.layers.iter().any(|b| sig(&b.mlp)))
        || crate::nn::probes_nh::nh_has_sigmoid_pre_input_moe(model)
}

pub(super) fn account_ffn_quant(
    mlp: &FeedForward,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    match mlp {
        FeedForward::Dense(m) => {
            account_proj_quant(&m.gate_up, skip_ids, seen_logical, logical_quant);
            account_linear_quant(&m.down, skip_ids, seen_logical, logical_quant);
        }
        FeedForward::Moe(moe) => {
            account_linear_quant(&moe.router, skip_ids, seen_logical, logical_quant);
            account_experts_quant(&moe.gate, skip_ids, seen_logical, logical_quant);
            account_experts_quant(&moe.up, skip_ids, seen_logical, logical_quant);
            account_experts_quant(&moe.down, skip_ids, seen_logical, logical_quant);
            if let Some(sh) = &moe.shared {
                account_proj_quant(&sh.mlp.gate_up, skip_ids, seen_logical, logical_quant);
                account_linear_quant(&sh.mlp.down, skip_ids, seen_logical, logical_quant);
                if let Some(g) = &sh.gate {
                    account_linear_quant(g, skip_ids, seen_logical, logical_quant);
                }
            }
        }
    }
}

fn account_mla_q_quant(
    q: &MlaQueryProj,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    match q {
        MlaQueryProj::Direct(l) => account_linear_quant(l, skip_ids, seen_logical, logical_quant),
        MlaQueryProj::LowRank { q_a, q_b, .. } => {
            account_linear_quant(q_a, skip_ids, seen_logical, logical_quant);
            account_linear_quant(q_b, skip_ids, seen_logical, logical_quant);
        }
    }
}

fn account_glm5_dsa_quant(
    d: &Glm5DsaBlock,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    account_mla_q_quant(&d.q_proj, skip_ids, seen_logical, logical_quant);
    account_linear_quant(&d.kv_a, skip_ids, seen_logical, logical_quant);
    account_linear_quant(&d.o_proj, skip_ids, seen_logical, logical_quant);
    if let Some(ix) = &d.indexer {
        for l in [&ix.q_proj, &ix.k_proj, &ix.head_weights] {
            account_linear_quant(l, skip_ids, seen_logical, logical_quant);
        }
    }
}

pub(super) fn account_mla_kda_quant(
    model: &LlamaModel,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    if let Some(ds) = &model.deepseek2 {
        for blk in &ds.layers {
            account_mla_q_quant(&blk.q_proj, skip_ids, seen_logical, logical_quant);
            account_linear_quant(&blk.kv_a, skip_ids, seen_logical, logical_quant);
            account_linear_quant(&blk.o_proj, skip_ids, seen_logical, logical_quant);
            account_ffn_quant(&blk.mlp, skip_ids, seen_logical, logical_quant);
        }
        if let Some(mtp) = &ds.mtp {
            for b in &mtp.blocks {
                account_linear_quant(&b.eh_proj, skip_ids, seen_logical, logical_quant);
                account_mla_q_quant(&b.block.q_proj, skip_ids, seen_logical, logical_quant);
                account_linear_quant(&b.block.kv_a, skip_ids, seen_logical, logical_quant);
                account_linear_quant(&b.block.o_proj, skip_ids, seen_logical, logical_quant);
                account_ffn_quant(&b.block.mlp, skip_ids, seen_logical, logical_quant);
                if let Some(p) = &b.head_proj {
                    account_linear_quant(p, skip_ids, seen_logical, logical_quant);
                }
            }
        }
    }
    if let Some(g5) = &model.glm5 {
        for blk in &g5.layers {
            match &blk.mixer {
                Glm5Mixer::Kda(k) => {
                    for l in k
                        .qkv
                        .linears()
                        .into_iter()
                        .chain([&k.f_a, &k.f_b, &k.beta_proj, &k.g_a, &k.o_proj])
                        .chain(&k.g_b)
                    {
                        account_linear_quant(l, skip_ids, seen_logical, logical_quant);
                    }
                }
                Glm5Mixer::Dsa(d) => account_glm5_dsa_quant(d, skip_ids, seen_logical, logical_quant),
            }
            for m in [&blk.attn_mhc, &blk.ffn_mhc].into_iter().flatten() {
                if let Some(p) = &m.proj {
                    account_linear_quant(p, skip_ids, seen_logical, logical_quant);
                }
            }
            account_ffn_quant(&blk.mlp, skip_ids, seen_logical, logical_quant);
        }
        if let Some(mtp) = &g5.mtp {
            for b in &mtp.blocks {
                account_linear_quant(&b.eh_proj, skip_ids, seen_logical, logical_quant);
                account_glm5_dsa_quant(&b.dsa, skip_ids, seen_logical, logical_quant);
                account_ffn_quant(&b.mlp, skip_ids, seen_logical, logical_quant);
                if let Some(p) = &b.head_proj {
                    account_linear_quant(p, skip_ids, seen_logical, logical_quant);
                }
            }
        }
    }
    let (lins, projs, exps) = crate::nn::probes_nh::collect_nh_quant_weights(model);
    for l in lins {
        account_linear_quant(l, skip_ids, seen_logical, logical_quant);
    }
    for p in projs {
        account_proj_quant(p, skip_ids, seen_logical, logical_quant);
    }
    for e in exps {
        account_experts_quant(e, skip_ids, seen_logical, logical_quant);
    }
}
