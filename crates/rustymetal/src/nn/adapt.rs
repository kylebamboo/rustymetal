//! `M3 nn` bridge allowing `M4 glm5` (trunk, batched decode, and MTP) to invoke `M5 lora`
//! projections without adding any upward edge from `M4` to `M5`, and allowing `M5 lora` to query
//! live GLM-5 projection shapes without adding a cross-layer `lora -> glm5` edge
//! (`nn -> lora` and `nn -> glm5` are already permitted in `crates/policy/arch_ratchet.txt`).

use super::{FeedForward, Linear, LlamaModel};
use crate::glm5::model::Glm5Mixer;
use crate::lora::{Module, MtpModule, feed_forward_direct, linear_adapted};
use crate::{Array, MatmulImpl, Result};

/// Live GLM-5 projection selector queried from `M5 lora`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Glm5LoraProj {
    O,
    OutProj,
    GateOrUp,
    Down,
    SharedGateOrUp,
    SharedDown,
}

/// `(trunk_layers, mtp_blocks)` when `model` is GLM-5, else `None`.
pub(crate) fn glm5_layer_counts(model: &LlamaModel) -> Option<(usize, usize)> {
    let g5 = model.glm5.as_deref()?;
    let mtp_blocks = g5.mtp.as_ref().map_or(0, |m| m.blocks.len());
    Some((g5.layers.len(), mtp_blocks))
}

fn experts_dims(model: &LlamaModel, exp: &crate::moe::Experts) -> Option<(usize, usize)> {
    match exp {
        crate::moe::Experts::Dense { w } => Some((*w.shape().get(2)?, *w.shape().get(1)?)),
        crate::moe::Experts::Quantized { wq, scales, group, .. } => {
            Some((scales.shape().get(2)?.checked_mul(*group)?, *wq.shape().get(1)?))
        }
        crate::moe::Experts::Gguf { w } => Some((*w.shape().get(2)?, *w.shape().get(1)?)),
        crate::moe::Experts::Offloaded(_) => model
            .config
            .moe
            .as_ref()
            .map(|mc| (mc.moe_intermediate_size, model.config.hidden_size)),
        crate::moe::Experts::Split(s) => {
            let (out_f, in_f) = s.dims();
            Some((in_f, out_f))
        }
    }
}

/// Live `(in_features, out_features)` of projection `which` at GLM-5 trunk block `layer`, or
/// `None` if `model` is not GLM-5 or block `layer` does not carry that projection.
pub(crate) fn glm5_trunk_dims(
    model: &LlamaModel,
    layer: usize,
    which: Glm5LoraProj,
) -> Option<(usize, usize)> {
    let blk = model.glm5.as_deref()?.layers.get(layer)?;
    match (which, &blk.mixer, &blk.mlp) {
        (Glm5LoraProj::O, Glm5Mixer::Dsa(d), _) => {
            Some((d.o_proj.in_features(), d.o_proj.out_features()))
        }
        (Glm5LoraProj::OutProj, Glm5Mixer::Kda(k), _) => {
            Some((k.o_proj.in_features(), k.o_proj.out_features()))
        }
        (Glm5LoraProj::Down, _, FeedForward::Dense(mlp)) => {
            Some((mlp.down.in_features(), mlp.down.out_features()))
        }
        (Glm5LoraProj::Down, _, FeedForward::Moe(moe)) => experts_dims(model, &moe.down),
        (Glm5LoraProj::GateOrUp, _, FeedForward::Dense(mlp)) => {
            Some((mlp.down.out_features(), mlp.down.in_features()))
        }
        (Glm5LoraProj::GateOrUp, _, FeedForward::Moe(moe)) => {
            let (in_f, out_f) = experts_dims(model, &moe.down)?;
            Some((out_f, in_f))
        }
        (Glm5LoraProj::SharedDown, _, FeedForward::Moe(moe)) => {
            let sh = moe.shared.as_ref()?;
            Some((sh.mlp.down.in_features(), sh.mlp.down.out_features()))
        }
        (Glm5LoraProj::SharedGateOrUp, _, FeedForward::Moe(moe)) => {
            let sh = moe.shared.as_ref()?;
            Some((sh.mlp.down.out_features(), sh.mlp.down.in_features()))
        }
        _ => None,
    }
}

/// Live `(in_features, out_features)` of projection `which` at GLM-5 MTP block `mtp_idx`, or
/// `None` if `model` is not GLM-5 or the MTP block does not carry that projection.
pub(crate) fn glm5_mtp_dims(
    model: &LlamaModel,
    mtp_idx: usize,
    which: MtpModule,
) -> Option<(usize, usize)> {
    let blk = model.glm5.as_deref()?.mtp.as_ref()?.blocks.get(mtp_idx)?;
    match (which, &blk.mlp) {
        (MtpModule::O, _) => Some((blk.dsa.o_proj.in_features(), blk.dsa.o_proj.out_features())),
        (MtpModule::SharedDown, FeedForward::Moe(moe)) => {
            let sh = moe.shared.as_ref()?;
            Some((sh.mlp.down.in_features(), sh.mlp.down.out_features()))
        }
        (MtpModule::SharedDown, FeedForward::Dense(_)) => None,
    }
}

/// Apply trunk block `layer`'s active DSA `o_proj` (`Module::O`) adapter around `lin.forward_with`.
pub(crate) fn adapt_o_proj(
    model: &LlamaModel,
    layer: usize,
    lin: &Linear,
    x: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let ad = model.active_adapter();
    linear_adapted(lin, x, ad.get(layer, Module::O), mm)
}

/// Apply trunk block `layer`'s active KDA `o_proj` (`Module::OutProj`) adapter around `lin.forward_with`.
pub(crate) fn adapt_kda_o_proj(
    model: &LlamaModel,
    layer: usize,
    lin: &Linear,
    x: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let ad = model.active_adapter();
    linear_adapted(lin, x, ad.get(layer, Module::OutProj), mm)
}

/// Apply trunk block `layer`'s active FFN / shared-expert adapters around `ffn.forward_with`.
pub(crate) fn adapt_ffn_direct(
    model: &LlamaModel,
    layer: usize,
    ffn: &FeedForward,
    h: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let ad = model.active_adapter();
    if ad.is_none() {
        return ffn.forward_with(h, mm);
    }
    feed_forward_direct(
        ffn,
        h,
        [ad.get(layer, Module::Gate), ad.get(layer, Module::Up), ad.get(layer, Module::Down)],
        [
            ad.get(layer, Module::SharedGate),
            ad.get(layer, Module::SharedUp),
            ad.get(layer, Module::SharedDown),
        ],
        mm,
    )
}

/// Apply GLM-5 MTP block `mtp_idx`'s active `o_proj` (`MtpModule::O`) overlay around `lin.forward_with`.
pub(crate) fn adapt_mtp_o_proj(
    model: &LlamaModel,
    mtp_idx: usize,
    lin: &Linear,
    x: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let ad = model.active_adapter();
    linear_adapted(lin, x, ad.get_mtp(mtp_idx, MtpModule::O), mm)
}

/// Apply GLM-5 MTP block `mtp_idx`'s active `shared_experts.down_proj` (`MtpModule::SharedDown`)
/// overlay around `ffn.forward_with`.
pub(crate) fn adapt_mtp_ffn_direct(
    model: &LlamaModel,
    mtp_idx: usize,
    ffn: &FeedForward,
    h: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let ad = model.active_adapter();
    let sh_down = ad.get_mtp(mtp_idx, MtpModule::SharedDown);
    if sh_down.is_none() {
        return ffn.forward_with(h, mm);
    }
    feed_forward_direct(ffn, h, [None, None, None], [None, None, sh_down], mm)
}
