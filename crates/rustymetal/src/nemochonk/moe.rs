//! `ClampedReLU2(16.0)`, dense MLP, and Shortcut Latent 2-matrix MoE with `fc2_norm`
//! (`ffn_routed_norm`) and post-sigmoid `"score"` router bias (`docs/FP_CONTRACT_NEMOCHONK.md` §4).

use super::lin_forward;
use crate::moe::{Experts, V3RoutingConfig, combine, route_v3};
use crate::nn::{Linear, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Tier-2 `0-ULP` `ClampedReLU2(c)` (`c = 16.0`):
/// `t = softcap_f32(x_f32, c)`, `r = relu(t)`, `out = mul(r, r)`, rounded to `x.dtype()`.
///
/// Boundary values: `+inf -> c^2 (256.0)`, `-inf -> +0.0`, `-0.0 -> +0.0`, `NaN -> canonical NaN`.
pub fn clamped_relu2(x: &Array, clamp: f32) -> Result<Array> {
    if !clamp.is_finite() || clamp <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "nemochonk: ClampedReLU2 clamp {clamp} must be finite and > 0"
        )));
    }
    let dt = x.dtype();
    let x32 = x.try_astype(Dtype::F32)?;
    let t = crate::inkling2::softcap_f32(&x32, clamp)?;
    let r = t.try_relu()?;
    r.try_binary(&r, BinaryOp::Mul)?.try_astype(dt)
}

impl Array {
    /// Tier T1 fast fused `ClampedReLU2(16.0)(gather_gguf_matmul(w))` across all MoE row regimes
    /// (`t1_moe_gguf_qmv`, `t1_moe_gguf_bucket_qmv`, `t1_moe_gguf_mm16`, `t1_moe_gguf_mm32`,
    /// `t1_moe_gguf_mm64` via `P.aux == 2u`, 0 new PSOs). Strictly T1 (never called under
    /// `ExecMode::Exact`) and strictly gated to the contract-verified `clamp == 16.0_f32`.
    /// Falls back cleanly to `try_fast_gather_gguf_matmul` + `clamped_relu2` on other finite
    /// positive clamps, CPU, or unsupported GGUF formats/shapes.
    pub fn try_fast_gather_gguf_clamped_relu2(
        &self,
        idx: &Array,
        w: &crate::GgufWeight,
        clamp: f32,
    ) -> Result<Array> {
        if !clamp.is_finite() || clamp <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "nemochonk: ClampedReLU2 clamp {clamp} must be finite and > 0"
            )));
        }
        if clamp == super::DEFAULT_RELU_CLAMP
            && let Some(y) = crate::moe::try_fast_gather_gguf_clamped_relu2_op(self, idx, w, clamp)?
        {
            return Ok(y);
        }
        let y = self.try_fast_gather_gguf_matmul(idx, w)?;
        clamped_relu2(&y, clamp)
    }
}

/// Dense `ClampedReLU2(16.0)` feed-forward block (`down(clamped_relu2(up(x)))`).
pub struct NemoChonkDenseMlp {
    pub up: Linear,
    pub down: Linear,
    pub relu_clamp: f32,
}

impl NemoChonkDenseMlp {
    pub fn forward(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        let dt = x.dtype();
        let u = lin_forward(&self.up, x, mm)?.try_astype(dt)?;
        let a = clamped_relu2(&u, self.relu_clamp)?;
        lin_forward(&self.down, &a, mm)?.try_astype(dt)
    }

    pub fn arrays(&self, out: &mut Vec<Array>) {
        crate::mtp::lin_arrays(&self.up, out);
        crate::mtp::lin_arrays(&self.down, out);
    }
}

/// Shortcut Latent 2-matrix MoE (`up`/`down` experts, `fc2_norm`, shared expert, `"score"` router).
pub struct NemoChonkMoe {
    pub router: Linear,
    pub exp_probs_b: Array,
    pub latent_down: Linear,
    pub latent_up: Linear,
    /// `ffn_routed_norm` (`fc2_norm`): applied after routed combine rounds ONCE to activation dtype.
    pub routed_norm: RmsNorm,
    pub up: Experts,
    pub down: Experts,
    pub shared_up: Linear,
    pub shared_down: Linear,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub scale: f32,
    pub relu_clamp: f32,
}

/// Run `ex` emitting `F32` partials so `combine` runs `dot_chain` in `F32` and rounds ONCE to `dt`.
fn experts_forward_f32(
    ex: &Experts,
    x: &Array,
    idx: &Array,
    mm: crate::MatmulImpl,
) -> Result<Array> {
    match ex {
        Experts::Dense { w } => {
            if x.dtype() == w.dtype() {
                mm.gather_matmul_f32(x, idx, w)
            } else {
                mm.gather_matmul_f32(&x.try_astype(w.dtype())?, idx, w)
            }
        }
        Experts::Gguf { w } => {
            let x32 = if x.dtype() == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
            mm.gather_gguf_matmul(&x32, idx, w)
        }
        Experts::Quantized { wq, scales, biases, group, bits } => {
            if scales.dtype() == Dtype::F32 {
                let x32 = if x.dtype() == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
                x32.try_gather_qmatmul(idx, wq, scales, biases, *group, *bits)
            } else {
                x.try_gather_qmatmul(idx, wq, scales, biases, *group, *bits)?.try_astype(Dtype::F32)
            }
        }
        Experts::Offloaded(_) => Err(Error::Internal("offloaded Experts require moe_store dispatch".into())),
    }
}

impl NemoChonkMoe {
    /// Forward pass: `cur` (`[rows, D]`, post-mixer read) feeds the shared expert, while
    /// `shortcut` (`[rows, D]`, pre-mixer read) feeds the router and routed latent experts.
    pub fn forward(&self, cur: &Array, shortcut: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        let &[rows, d] = cur.shape() else {
            return Err(Error::InvalidArgument(format!(
                "nemochonk moe expects 2-D [rows, D], got {:?}",
                cur.shape()
            )));
        };
        let dt = cur.dtype();
        let logits = lin_forward(&self.router, shortcut, mm)?;
        let cfg = V3RoutingConfig {
            sigmoid_routing: true,
            routed_scaling_factor: self.scale,
            n_group: 1,
            topk_group: 1,
        };
        let (idx, w) = route_v3(&logits, self.top_k, self.norm_topk_prob, &cfg, Some(&self.exp_probs_b), dt)?;

        let latent_in = lin_forward(&self.latent_down, shortcut, mm)?.try_astype(dt)?;
        let l_dim = latent_in.shape()[1];
        let hb = latent_in
            .try_reshape(&[rows, 1, l_dim])?
            .try_broadcast_to(&[rows, self.top_k, l_dim])?;
        let up_out = match (&self.up, mm) {
            (Experts::Gguf { w }, crate::MatmulImpl::Fast) if self.relu_clamp == super::DEFAULT_RELU_CLAMP => {
                hb.try_fast_gather_gguf_clamped_relu2(&idx, w, self.relu_clamp)?
            }
            _ => clamped_relu2(&self.up.forward_with(&hb, &idx, mm)?, self.relu_clamp)?,
        };
        let down_f32 = experts_forward_f32(&self.down, &up_out, &idx, mm)?;
        let reap_weights = if crate::moe::reap_bridge::is_active() {
            Some(if self.norm_topk_prob {
                w.clone()
            } else {
                route_v3(&logits, self.top_k, true, &cfg, Some(&self.exp_probs_b), dt)?.1
            })
        } else {
            None
        };

        // Combine FP32 routed latent partials (dot_chain FMA), rounding ONCE to `dt`, then RMSNorm.
        let w_f32 = if w.dtype() == Dtype::F32 { w } else { w.try_astype(Dtype::F32)? };
        let combined = combine(&w_f32, &down_f32)?.try_astype(dt)?;
        let normed = self.routed_norm.forward(&combined)?;
        let routed = lin_forward(&self.latent_up, &normed, mm)?.try_astype(dt)?;

        let sh_u = lin_forward(&self.shared_up, cur, mm)?.try_astype(dt)?;
        let sh_a = clamped_relu2(&sh_u, self.relu_clamp)?;
        let shared = lin_forward(&self.shared_down, &sh_a, mm)?.try_astype(dt)?;

        let out = shared.try_binary(&routed, BinaryOp::Add)?;
        if let Some(weights) = reap_weights {
            crate::moe::reap_bridge::record(&idx, &weights, &down_f32, &out)?;
        }
        debug_assert_eq!(out.shape(), [rows, d]);
        Ok(out)
    }

    pub fn arrays(&self, out: &mut Vec<Array>) {
        out.push(self.exp_probs_b.clone());
        out.push(self.routed_norm.weight.clone());
        for l in [&self.router, &self.latent_down, &self.latent_up, &self.shared_up, &self.shared_down] {
            crate::mtp::lin_arrays(l, out);
        }
        out.extend(self.up.arrays());
        out.extend(self.down.arrays());
    }
}
