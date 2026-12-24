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

fn build_model_lookahead_schedule(
    model: &LlamaModel,
    n_phys: usize,
    moe_set: &BTreeSet<u16>,
) -> Vec<super::lookahead::LookaheadScheduleStep> {
    let loop_cfg = if let Some(ink) = &model.inkling2 {
        ink.config.loop_cfg.as_ref().map(|lp| (lp.core_start, lp.core_end, lp.num_passes))
    } else if let Some(gl) = &model.glm5 {
        gl.config.loop_cfg.as_ref().map(|lp| (lp.loop_start, lp.loop_end, lp.loop_cycles))
    } else {
        None
    };
    build_logical_schedule(n_phys, moe_set, loop_cfg)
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
    let schedule = build_model_lookahead_schedule(model, n_phys, &moe_set);
    let _ = store.enable_lookahead(LookaheadConfig::new(schedule, routers));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm5::{Glm5Config, Glm5Extra, Glm5LayerKind, Glm5LoopConfig};
    use crate::nn::{Config, Weights};
    use std::collections::HashMap;

    #[test]
    fn glm5_lookahead_extracts_loop_cfg_and_builds_two_pass_schedule() -> crate::Result<()> {
        let cfg = Glm5Config {
            mla: crate::deepseek2::DeepSeek2Config {
                q_lora_rank: None, kv_lora_rank: 32, qk_nope_head_dim: 16, qk_rope_head_dim: 16,
                v_head_dim: 16, num_heads: 4, attn_scale: 0.25, rope_traditional: true,
                mistral4: false, exact_moe_down: false,
            },
            layer_types: vec![Glm5LayerKind::Dsa; 6],
            hc_mult: 1, mhc_sinkhorn_iters: 20, index_num_heads: 2, index_head_dim: 32,
            index_rope_dim: 16, index_rope_traditional: true, index_rope_at_tail: false,
            index_k_norm_eps: 1e-6, index_weights_scale: 1.0, index_score_scale: 1.0,
            index_hadamard: true, index_topk: 16, index_kpool: 1,
            index_kpool_always_select_tail: true, index_share_for_mtp_iteration: false,
            index_share_groups: vec![None; 6], kda_num_k_heads: 4, kda_num_v_heads: 4,
            kda_head_k_dim: 16, kda_head_v_dim: 16, kda_conv_kernel: 4, mla_nope: false,
            loop_cfg: Some(Glm5LoopConfig {
                loop_start: 1, loop_end: 4, loop_cycles: 2,
                loop_swa_window: 128, loop_gate_norm_cast_bf16: true,
            }),
        };
        let mut arrs = HashMap::new();
        arrs.insert("model.embed_tokens.weight".into(), Array::from_slice(&[0.0f32; 16], &[4, 4], crate::Device::Cpu)?);
        arrs.insert("model.norm.weight".into(), Array::from_slice(&[1.0f32; 4], &[4], crate::Device::Cpu)?);
        let base_cfg = Config {
            hidden_size: 4, num_layers: 0, num_heads: 1, num_kv_heads: 1, head_dim: 4,
            intermediate_size: 4, vocab_size: 4, rms_norm_eps: 1e-5, rope_theta: 10000.0,
            rope_scaling: Default::default(), tie_word_embeddings: Some(true), quantization: None,
            moe: None, hybrid: None, language_model_prefix: false, layer_attn: None,
            attn_temp_scale: None, sliding_window: None,
        };
        let mut model = LlamaModel::from_weights(base_cfg, &Weights::from_arrays(arrs), crate::Device::Cpu)?;
        model.glm5 = Some(Box::new(Glm5Extra { config: cfg, layers: Vec::new(), loop_gates: Vec::new(), mtp: None }));
        let moe_set: BTreeSet<u16> = (0..6u16).collect();
        let phys: Vec<u16> = build_model_lookahead_schedule(&model, 6, &moe_set)
            .iter()
            .map(|s| s.phys_layer)
            .collect();
        assert_eq!(phys, vec![0, 1, 2, 3, 1, 2, 3, 4, 5]);
        Ok(())
    }
}
