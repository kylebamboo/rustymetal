//! Zero-copy resident router attachment from built [`LlamaModel`] onto [`MoeOffloadStore`]
//! across all 7+ MoE architectures (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7).

#![deny(unsafe_code)]

use super::eval_node::MoeOffloadStore;
use super::lookahead::{
    LookaheadConfig, LookaheadRouterWeights, LookaheadRoutingActivation, RouterWeightSource,
    build_logical_schedule, fold_gemma4_router_scale,
};
use crate::moe::SparseMoe;
use crate::nn::{FeedForward, Linear, LlamaModel};
use crate::Array;
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
fn router_from_linear(
    lin: &Linear, norm_w: Option<&Array>, eps: f32, post_b: Option<&Array>,
    act: LookaheadRoutingActivation, n_group: usize, topk_group: usize, gemma4_scale: Option<&Array>,
) -> Option<LookaheadRouterWeights> {
    let Linear::Dense { w, bias } = lin else { return None };
    let &[e, d] = w.shape() else { return None };
    if e > usize::from(u16::MAX) || !w.is_row_major() || !w.dtype().is_float() { return None; }
    if w.storage().is_none() {
        crate::eval(&[w]).ok()?;
    }
    let storage = w.storage()?;
    let rms_norm_weight = if let Some(gs) = gemma4_scale {
        Some(fold_gemma4_router_scale(&gs.to_vec().ok()?))
    } else if let Some(nw) = norm_w {
        Some(nw.to_vec().ok()?)
    } else { None };
    let pre_gate_bias = match bias { Some(b) => Some(b.to_vec().ok()?), None => None };
    let post_gate_bias = match post_b { Some(b) => Some(b.to_vec().ok()?), None => None };
    let rw = LookaheadRouterWeights {
        num_experts: e, hidden_dim: d,
        weights: RouterWeightSource::resident_dense(storage, w.dtype(), w.offset(), e * d),
        rms_norm_weight, rms_norm_eps: f64::from(eps), pre_gate_bias, post_gate_bias,
        activation: act, n_group: n_group.max(1), topk_group: topk_group.max(1), group_top2: post_b.is_some(),
    };
    rw.validate().ok()?;
    Some(rw)
}

fn add_sparse_router(
    store: &MoeOffloadStore, eps: f32, ip: usize, m: &SparseMoe, norm: &Array,
    moe_set: &mut BTreeSet<u16>, routers: &mut BTreeMap<u16, LookaheadRouterWeights>,
) {
    let Ok(pl) = u16::try_from(ip) else { return };
    moe_set.insert(pl);
    if !store.is_layer_offloaded(pl) { return; }
    let act = if m.v3_routing.sigmoid_routing { LookaheadRoutingActivation::Sigmoid }
        else if m.exp_probs_b.is_some() || m.v3_routing.n_group > 1 { LookaheadRoutingActivation::Softmax }
        else { LookaheadRoutingActivation::Logits };
    if let Some(r) = router_from_linear(
        &m.router, Some(norm), eps, m.exp_probs_b.as_ref(),
        act, m.v3_routing.n_group, m.v3_routing.topk_group, None,
    ) {
        routers.insert(pl, r);
    }
}

/// Attach zero-copy resident router lookahead to `store` from a built `LlamaModel` (unless
/// `RX_MOE_LOOKAHEAD=0` or non-`HybridMoePool`).
pub fn attach_model_lookahead(store: &MoeOffloadStore, model: &LlamaModel) {
    if store.rung() != crate::offload::OffloadRung::HybridMoePool
        || store.offloaded_layer_count() == 0
        || std::env::var("RX_MOE_LOOKAHEAD").ok().as_deref() == Some("0")
    {
        return;
    }
    let eps = model.config.rms_norm_eps;
    let mut routers = BTreeMap::new();
    let mut moe_set = BTreeSet::new();
    let n_phys;
    let mut loop_cfg = None;
    if let Some(g4) = &model.gemma4 {
        n_phys = g4.layers.len();
        for (i, gl) in g4.layers.iter().enumerate() {
            if let Some(m) = &gl.moe && let Ok(pl) = u16::try_from(i) {
                moe_set.insert(pl);
                if store.is_layer_offloaded(pl)
                    && let Some(r) = router_from_linear(&m.router, None, eps, None, LookaheadRoutingActivation::Logits, 1, 1, Some(&m.router_scale))
                { routers.insert(pl, r); }
            }
        }
    } else if let Some(ink) = &model.inkling2 {
        n_phys = ink.layers.len();
        loop_cfg = ink.config.loop_cfg.as_ref().map(|lp| (lp.core_start, lp.core_end, lp.num_passes));
        for (i, l) in ink.layers.iter().enumerate() {
            if let Ok(pl) = u16::try_from(i) {
                moe_set.insert(pl);
                if store.is_layer_offloaded(pl)
                    && let Some(r) = router_from_linear(&l.moe.router, Some(&l.ffn_norm.weight), eps, l.moe.exp_probs_b.as_ref(), LookaheadRoutingActivation::Sigmoid, 1, 1, None)
                { routers.insert(pl, r); }
            }
        }
    } else if let Some(ds) = &model.deepseek2 {
        n_phys = ds.layers.len();
        for (i, l) in ds.layers.iter().enumerate() {
            if let FeedForward::Moe(m) = &l.mlp { add_sparse_router(store, eps, i, m, &l.post_attn_norm.weight, &mut moe_set, &mut routers); }
        }
    } else if let Some(gl) = &model.glm5 {
        n_phys = gl.layers.len();
        for (i, l) in gl.layers.iter().enumerate() {
            if let FeedForward::Moe(m) = &l.mlp { add_sparse_router(store, eps, i, m, &l.post_attn_norm.weight, &mut moe_set, &mut routers); }
        }
    } else if let Some(nh) = &model.nemotron_h {
        if nh.config.lfm2.is_some() {
            n_phys = nh.layers.len() / 2;
            for k in 0..n_phys {
                let blk = &nh.layers[2 * k + 1];
                if let crate::nemotron_h::NhMixer::Ffn(FeedForward::Moe(m)) = &blk.mixer {
                    add_sparse_router(store, eps, k, m, &blk.norm.weight, &mut moe_set, &mut routers);
                }
            }
        } else {
            n_phys = nh.layers.len();
            for (i, blk) in nh.layers.iter().enumerate() {
                match &blk.mixer {
                    crate::nemotron_h::NhMixer::Moe(m) if let Ok(pl) = u16::try_from(i) => {
                        moe_set.insert(pl);
                        if store.is_layer_offloaded(pl) && m.latent.is_none()
                            && let Some(r) = router_from_linear(&m.router, Some(&blk.norm.weight), eps, Some(&m.exp_probs_b), LookaheadRoutingActivation::Sigmoid, 1, 1, None)
                        { routers.insert(pl, r); }
                    }
                    crate::nemotron_h::NhMixer::Ffn(FeedForward::Moe(m)) => {
                        add_sparse_router(store, eps, i, m, &blk.norm.weight, &mut moe_set, &mut routers);
                    }
                    _ => {}
                }
            }
        }
    } else {
        n_phys = model.layers.len();
        for (i, blk) in model.layers.iter().enumerate() {
            if let FeedForward::Moe(m) = &blk.mlp { add_sparse_router(store, eps, i, m, &blk.post_attn_norm.weight, &mut moe_set, &mut routers); }
        }
    }
    if routers.is_empty() { return; }
    let schedule = build_logical_schedule(n_phys, &moe_set, loop_cfg);
    let _ = store.enable_lookahead(LookaheadConfig::new(schedule, routers));
}
