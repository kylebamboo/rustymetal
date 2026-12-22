//! Deterministic `T0` `f64` host MoE router lookahead predictor (`reference::ops::sqrt_f64` &
//! `reference::rope::exp_f64`, zero `libm`, zero duplicate RAM on resident model routers)
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7).

#![deny(unsafe_code)]

use super::lookahead_score::{apply_activation_and_bias, rms_norm_t0, select_candidates_t0};
use crate::alloc::Storage;
use crate::{Dtype, Error, Result};
use std::sync::Arc;

/// Nonlinearity applied to raw router logits prior to optional `post_gate_bias` (`exp_probs_b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookaheadRoutingActivation {
    Logits,
    Softmax,
    Sigmoid,
}

#[derive(Clone)]
enum RouterWeightInner {
    F32(Vec<f32>),
    ResidentDense { storage: Arc<Storage>, dtype: Dtype, offset: usize, len: usize },
}

/// Backing weights for `[num_experts, hidden_dim]` row-major router projections.
#[derive(Clone)]
pub struct RouterWeightSource(RouterWeightInner);

impl RouterWeightSource {
    /// Owned host `f32` matrix `[num_experts, hidden_dim]`.
    pub fn from_f32(weights: Vec<f32>) -> Self {
        Self(RouterWeightInner::F32(weights))
    }

    /// Zero-copy view of an already-resident dense float `Storage` (`F32`/`F16`/`BF16`, 0 extra RAM).
    pub(super) fn resident_dense(storage: Arc<Storage>, dtype: Dtype, offset: usize, len: usize) -> Self {
        Self(RouterWeightInner::ResidentDense { storage, dtype, offset, len })
    }

    fn elem_len(&self) -> usize {
        match &self.0 {
            RouterWeightInner::F32(v) => v.len(),
            RouterWeightInner::ResidentDense { len, .. } => *len,
        }
    }
}

/// Pre-fold Gemma 4 `router.scale / sqrt(d_model)` in deterministic `T0` `f64`.
pub fn fold_gemma4_router_scale(router_scale: &[f32]) -> Vec<f32> {
    if router_scale.is_empty() {
        return Vec::new();
    }
    let inv_sqrt_d = 1.0_f64 / reference::ops::sqrt_f64(router_scale.len() as f64);
    router_scale.iter().map(|&s| (f64::from(s) * inv_sqrt_d) as f32).collect()
}

/// Host router descriptor for deterministic `T0` next-layer expert candidate prediction.
#[derive(Clone)]
pub struct LookaheadRouterWeights {
    pub num_experts: usize,
    pub hidden_dim: usize,
    pub weights: RouterWeightSource,
    /// Optional RMSNorm weight `[hidden_dim]` (or pre-folded Gemma 4 `router.scale / sqrt(d_model)`).
    pub rms_norm_weight: Option<Vec<f32>>,
    pub rms_norm_eps: f64,
    /// Optional additive logit bias `[num_experts]` (e.g. `gpt-oss` `ffn_gate_inp.bias`).
    pub pre_gate_bias: Option<Vec<f32>>,
    /// Optional post-activation selection bias `[num_experts]` (`exp_probs_b`).
    pub post_gate_bias: Option<Vec<f32>>,
    pub activation: LookaheadRoutingActivation,
    pub n_group: usize,
    pub topk_group: usize,
    /// When `n_group > 1 && topk_group < n_group` and `group_size >= 2`, sum top-2 finite scores per group.
    pub group_top2: bool,
}

impl LookaheadRouterWeights {
    pub fn from_f32(num_experts: usize, hidden_dim: usize, weights: Vec<f32>) -> Self {
        Self {
            num_experts,
            hidden_dim,
            weights: RouterWeightSource::from_f32(weights),
            rms_norm_weight: None,
            rms_norm_eps: 1e-6,
            pre_gate_bias: None,
            post_gate_bias: None,
            activation: LookaheadRoutingActivation::Logits,
            n_group: 1,
            topk_group: 1,
            group_top2: true,
        }
    }

    /// Fail-closed validation of router dimensions, optional bias/norm lengths, and group geometry.
    pub fn validate(&self) -> Result<()> {
        if self.num_experts > usize::from(u16::MAX) {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: num_experts ({}) exceeds u16::MAX",
                self.num_experts
            )));
        }
        if self.num_experts == 0 || self.hidden_dim == 0 {
            return Err(Error::InvalidArgument(
                "moe_lookahead: num_experts and hidden_dim must be non-zero".into(),
            ));
        }
        let expected = self
            .num_experts
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| Error::InvalidArgument("moe_lookahead: weight size overflow".into()))?;
        if self.weights.elem_len() != expected {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: weight len {} != num_experts*hidden_dim ({expected})",
                self.weights.elem_len()
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps < 0.0 {
            return Err(Error::InvalidArgument("moe_lookahead: invalid rms_norm_eps".into()));
        }
        if let Some(w) = &self.rms_norm_weight && w.len() != self.hidden_dim {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: rms_norm_weight len {} != hidden_dim {}",
                w.len(), self.hidden_dim
            )));
        }
        if let Some(b) = &self.pre_gate_bias && b.len() != self.num_experts {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: pre_gate_bias len {} != num_experts {}",
                b.len(), self.num_experts
            )));
        }
        if let Some(b) = &self.post_gate_bias && b.len() != self.num_experts {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: post_gate_bias len {} != num_experts {}",
                b.len(), self.num_experts
            )));
        }
        if self.n_group == 0 || self.topk_group == 0 || self.topk_group > self.n_group {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: invalid group config n_group={}, topk_group={}",
                self.n_group, self.topk_group
            )));
        }
        if !self.num_experts.is_multiple_of(self.n_group) {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: num_experts ({}) not divisible by n_group ({})",
                self.num_experts, self.n_group
            )));
        }
        Ok(())
    }

    /// Predict up to `k_candidates` next-layer expert IDs in deterministic `T0` `f64` (zero `libm`),
    /// filtering non-finite scores strictly BEFORE group `top2` sums and candidate ranking.
    pub fn predict_candidates_t0(&self, hidden: &[f32], k_candidates: usize) -> Result<Vec<u16>> {
        self.validate()?;
        if hidden.len() != self.hidden_dim {
            return Err(Error::InvalidArgument(format!(
                "moe_lookahead: hidden len {} != hidden_dim {}",
                hidden.len(), self.hidden_dim
            )));
        }
        if k_candidates == 0 {
            return Ok(Vec::new());
        }
        let x_norm = rms_norm_t0(hidden, self.rms_norm_weight.as_deref(), self.rms_norm_eps);
        let mut scores = self.project_logits_t0(&x_norm)?;
        apply_activation_and_bias(&mut scores, self.activation, self.post_gate_bias.as_deref());
        Ok(select_candidates_t0(
            &scores, self.n_group, self.topk_group, self.group_top2, k_candidates,
        ))
    }

    fn project_logits_t0(&self, x_norm: &[f64]) -> Result<Vec<f64>> {
        let (e_cnt, d) = (self.num_experts, self.hidden_dim);
        let mut logits = Vec::with_capacity(e_cnt);
        match &self.weights.0 {
            RouterWeightInner::F32(w) => {
                for e in 0..e_cnt {
                    let row = &w[e * d..(e + 1) * d];
                    let mut acc = 0.0_f64;
                    for (&wv, &xv) in row.iter().zip(x_norm.iter()) { acc += f64::from(wv) * xv; }
                    if let Some(b) = &self.pre_gate_bias { acc += f64::from(b[e]); }
                    logits.push(acc);
                }
            }
            RouterWeightInner::ResidentDense { storage, dtype, offset, .. } => {
                for e in 0..e_cnt {
                    let lo = *offset + e * d;
                    let bits = storage.read_bits_range(*dtype, lo, lo + d)?;
                    let mut acc = 0.0_f64;
                    for (&raw, &xv) in bits.iter().zip(x_norm.iter()) {
                        acc += f64::from(dtype.load(raw)) * xv;
                    }
                    if let Some(b) = &self.pre_gate_bias { acc += f64::from(b[e]); }
                    logits.push(acc);
                }
            }
        }
        Ok(logits)
    }
}
