//! Uniform mutable accessor over sparse MoE decoder layers across architectures
//! (`SparseMoe`, `Gemma4`, `LFM2`, `Nemotron-H`, `DeepSeek2`, `GLM-5`, `Qwen4`).

use super::{FeedForward, Linear, LlamaModel};
use crate::moe::Experts;
use crate::nemotron_h::NhMixer;
use crate::Array;

/// Uniform mutable view of one sparse MoE layer's router, experts, and routing sidecars.
pub(crate) struct SparseMoeLayerView<'a> {
    pub router: &'a mut Linear,
    pub gate: Option<&'a mut Experts>,
    pub up: &'a mut Experts,
    pub down: &'a mut Experts,
    pub down_exps_scale: Option<&'a mut Option<Array>>,
    pub exp_probs_b_opt: Option<&'a mut Option<Array>>,
    pub exp_probs_b_req: Option<&'a mut Array>,
    pub n_group: usize,
}

impl SparseMoeLayerView<'_> {
    pub fn num_experts(&self) -> usize {
        self.router.out_features()
    }

    pub fn hidden_size(&self) -> usize {
        self.router.in_features()
    }

    pub fn is_offloaded(&self) -> bool {
        matches!(self.down, Experts::Offloaded(_))
    }
}

fn view_from_sparse(m: &mut crate::moe::SparseMoe) -> SparseMoeLayerView<'_> {
    SparseMoeLayerView {
        router: &mut m.router,
        gate: Some(&mut m.gate),
        up: &mut m.up,
        down: &mut m.down,
        down_exps_scale: None,
        exp_probs_b_opt: Some(&mut m.exp_probs_b),
        exp_probs_b_req: None,
        n_group: m.v3_routing.n_group,
    }
}

impl LlamaModel {
    /// True if this model contains at least one sparse MoE layer.
    pub(crate) fn has_sparse_moe_layers(&self) -> bool {
        if self.layers.iter().any(|b| matches!(b.mlp, FeedForward::Moe(_))) {
            return true;
        }
        if self.gemma4.as_ref().is_some_and(|g| g.layers.iter().any(|l| l.moe.is_some())) {
            return true;
        }
        if self.nemotron_h.as_ref().is_some_and(|nh| {
            nh.layers.iter().any(|b| {
                matches!(b.mixer, NhMixer::Moe(_) | NhMixer::Ffn(FeedForward::Moe(_)))
            })
        }) {
            return true;
        }
        if self.deepseek2.as_ref().is_some_and(|ds| ds.layers.iter().any(|l| matches!(l.mlp, FeedForward::Moe(_)))) {
            return true;
        }
        if self.glm5.as_ref().is_some_and(|g5| g5.layers.iter().any(|l| matches!(l.mlp, FeedForward::Moe(_)))) {
            return true;
        }
        false
    }

    /// Borrow physical MoE layer `layer` mutably across all supported sparse MoE architectures.
    pub(crate) fn sparse_moe_layer_mut(&mut self, layer: usize) -> Option<SparseMoeLayerView<'_>> {
        if let Some(g4) = self.gemma4.as_deref_mut() {
            let m = g4.layers.get_mut(layer)?.moe.as_mut()?;
            return Some(SparseMoeLayerView {
                router: &mut m.router,
                gate: Some(&mut m.gate_exps),
                up: &mut m.up_exps,
                down: &mut m.down_exps,
                down_exps_scale: Some(&mut m.down_exps_scale),
                exp_probs_b_opt: None,
                exp_probs_b_req: None,
                n_group: 1,
            });
        }
        if let Some(nh) = self.nemotron_h.as_deref_mut() {
            if nh.config.lfm2.is_some() {
                let blk = nh.layers.get_mut(layer.checked_mul(2)?.checked_add(1)?)?;
                return match &mut blk.mixer {
                    NhMixer::Ffn(FeedForward::Moe(m)) => Some(view_from_sparse(m)),
                    _ => None,
                };
            }
            return match &mut nh.layers.get_mut(layer)?.mixer {
                NhMixer::Moe(m) => Some(SparseMoeLayerView {
                    router: &mut m.router,
                    gate: None,
                    up: &mut m.up,
                    down: &mut m.down,
                    down_exps_scale: None,
                    exp_probs_b_opt: None,
                    exp_probs_b_req: Some(&mut m.exp_probs_b),
                    n_group: 1,
                }),
                NhMixer::Ffn(FeedForward::Moe(m)) => Some(view_from_sparse(m)),
                _ => None,
            };
        }
        if let Some(ds) = self.deepseek2.as_deref_mut() {
            return match &mut ds.layers.get_mut(layer)?.mlp {
                FeedForward::Moe(m) => Some(view_from_sparse(m)),
                _ => None,
            };
        }
        if let Some(g5) = self.glm5.as_deref_mut() {
            return match &mut g5.layers.get_mut(layer)?.mlp {
                FeedForward::Moe(m) => Some(view_from_sparse(m)),
                _ => None,
            };
        }
        match &mut self.layers.get_mut(layer)?.mlp {
            FeedForward::Moe(m) => Some(view_from_sparse(m)),
            _ => None,
        }
    }
}
