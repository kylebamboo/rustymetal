//! Spine target resolution helpers for `DeepSeek2` (MLA) and `GLM-5` / `KimiLinear` (KDA + DSA).
//!
//! Strictly exposes ONLY safe spine readout projections (`o_proj`, `kda.o_proj`, `mlp.down_proj`,
//! `shared_expert(s).down_proj`); MLA/DSA bottlenecks (`q_a`, `kv_a`, `w_uk`, `w_uv`, `indexer.*`),
//! KDA decay/conv gates (`a_log`, `dt_bias`, `conv_weight`, `beta_proj`), and `mHC` Sinkhorn
//! weights (`proj`, `b_pre`, `b_post`, `b_res`) are unreachable by construction.

use super::{ColumnTarget, PullbackKind, TargetKey};
use crate::glm5::model::Glm5Mixer;
use crate::nn::{FeedForward, Linear, LlamaModel};
use crate::{Error, Result};

/// Verbatim refusal for residual-direction operations on GLM-5 mHC multi-stream models
/// (whose token-dependent `H_post` write gains violate identity residual-direction pullback).
pub(crate) const GLM5_MHC_DIRECTIONAL_ERR: &str =
    "wsp: residual-direction edits, locators, AddRank1, and MGS are not supported on GLM-5 mHC multi-stream layers (token-dependent H_post pullback)";

/// Returns `true` iff `model` is a GLM-5 model using multi-stream mHC residual mixing
/// (`hc_mult > 1` or any layer carrying `attn_mhc` / `ffn_mhc`).
pub(crate) fn has_glm5_mhc(model: &LlamaModel) -> bool {
    model.glm5.as_ref().is_some_and(|g5| {
        g5.config.hc_mult > 1
            || g5.layers.iter().any(|l| l.attn_mhc.is_some() || l.ffn_mhc.is_some())
    })
}

fn resolve_ffn_column(
    ffn: &FeedForward,
    layer: usize,
    target: ColumnTarget,
) -> Result<(&Linear, TargetKey, PullbackKind)> {
    match target {
        ColumnTarget::DenseMlp => {
            let FeedForward::Dense(mlp) = ffn else {
                return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Dense")));
            };
            Ok((&mlp.down, TargetKey::DenseMlp(layer), PullbackKind::DenseMlp))
        }
        ColumnTarget::SharedExpert => {
            let FeedForward::Moe(moe) = ffn else {
                return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
            };
            let sh = moe.shared.as_ref().ok_or_else(|| {
                Error::InvalidArgument(format!("layer {layer} MoE has no shared_expert"))
            })?;
            Ok((&sh.mlp.down, TargetKey::SharedExpert(layer), PullbackKind::SharedExpert))
        }
        _ => Err(Error::Internal("resolve_ffn_column called on non-FFN target".into())),
    }
}

pub(super) fn resolve_specialized_column_target(
    model: &LlamaModel,
    layer: usize,
    target: ColumnTarget,
) -> Option<Result<(&Linear, TargetKey, PullbackKind)>> {
    if let Some(ds) = &model.deepseek2 {
        let res = (|| {
            let blk = ds.layers.get(layer).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "layer {layer} out of range for model with {} layers",
                    ds.layers.len()
                ))
            })?;
            match target {
                ColumnTarget::AttnOut => {
                    Ok((&blk.o_proj, TargetKey::AttnOut(layer), PullbackKind::AttnOut))
                }
                ColumnTarget::LinearAttnOut => Err(Error::Unsupported(format!(
                    "layer {layer} is DeepSeek2 MLA (no linear_attn.out_proj)"
                ))),
                ColumnTarget::DenseMlp | ColumnTarget::SharedExpert => {
                    resolve_ffn_column(&blk.mlp, layer, target)
                }
            }
        })();
        return Some(res);
    }
    if let Some(g5) = &model.glm5 {
        let res = (|| {
            let blk = g5.layers.get(layer).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "layer {layer} out of range for model with {} layers",
                    g5.layers.len()
                ))
            })?;
            match target {
                ColumnTarget::AttnOut => {
                    let Glm5Mixer::Dsa(dsa) = &blk.mixer else {
                        return Err(Error::Unsupported(format!(
                            "layer {layer} is Glm5Mixer::Kda (no AttnOut o_proj)"
                        )));
                    };
                    Ok((&dsa.o_proj, TargetKey::AttnOut(layer), PullbackKind::AttnOut))
                }
                ColumnTarget::LinearAttnOut => {
                    let Glm5Mixer::Kda(kda) = &blk.mixer else {
                        return Err(Error::Unsupported(format!(
                            "layer {layer} is Glm5Mixer::Dsa (no linear_attn.out_proj)"
                        )));
                    };
                    Ok((&kda.o_proj, TargetKey::LinearAttnOut(layer), PullbackKind::AttnOut))
                }
                ColumnTarget::DenseMlp | ColumnTarget::SharedExpert => {
                    resolve_ffn_column(&blk.mlp, layer, target)
                }
            }
        })();
        return Some(res);
    }
    if let Some(res) = crate::nn::probes_nh::resolve_nh_column_target(model, layer, target) {
        return Some(res);
    }
    None
}

pub(super) fn resolve_moe_down_target(
    model: &LlamaModel,
    layer: usize,
    expert: usize,
) -> Result<(&crate::moe::Experts, TargetKey, PullbackKind)> {
    if let Some(ink) = &model.inkling2 {
        let il = ink.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            ))
        })?;
        if !matches!(&il.moe.down, crate::moe::Experts::Dense { .. }) {
            return Err(Error::Unsupported(format!(
                "inkling2 wsp probe: --target moe requires dense float ffn_down_exps (layer {layer} is quantized or offloaded)"
            )));
        }
        return Ok((&il.moe.down, TargetKey::MoeDown(layer, expert), PullbackKind::StandardMoeDown));
    }
    if let Some(res) = crate::nn::probes_nh::resolve_nh_expert_target(model, layer, expert) {
        return res;
    }
    let ffn = super::super::detach::wsp_layer_ffn(model, layer).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "layer {layer} out of range for model with {} layers",
            super::super::detach::wsp_num_layers(model)
        ))
    })?;
    let FeedForward::Moe(moe) = ffn else {
        return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
    };
    Ok((&moe.down, TargetKey::MoeDown(layer, expert), PullbackKind::StandardMoeDown))
}
