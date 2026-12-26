use crate::moe::{Experts, MoeConfig, combine, router_v4};
use crate::nn::{Linear, RmsNorm};
use crate::{Array, BinaryOp, Dtype, MatmulImpl, Result};

use super::config::Schedule;

#[derive(Clone)]
pub(crate) struct Ffn {
    pub norm: RmsNorm,
    pub router: Linear,
    pub bias: Array,
    pub gate: Experts,
    pub up: Experts,
    pub down: Experts,
    pub shared_gate: Linear,
    pub shared_up: Linear,
    pub shared_down: Linear,
}

impl Ffn {
    pub(super) fn forward(&self, x: &Array, cfg: &MoeConfig, layer: Schedule, mm: MatmulImpl) -> Result<Array> {
        let shape = x.shape();
        let d = shape[2];
        let x = self.norm.forward(x)?.try_reshape(&[shape[0] * shape[1], d])?;
        let logits = self.router.forward(&x.try_astype(Dtype::F32)?)?;
        let k = cfg.num_experts_per_tok;
        let (ids, weights) = router_v4::route(&logits, k, cfg.norm_topk_prob, &cfg.v3_routing, &self.bias, x.dtype())?;
        let input = x
            .try_reshape(&[x.shape()[0], 1, d])?
            .try_broadcast_to(&[x.shape()[0], k, d])?;
        let routed = router_v4::swiglu(
            &self.gate.forward_with(&input, &ids, mm)?,
            &self.up.forward_with(&input, &ids, mm)?,
            layer.routed_clamp,
        )?;
        let routed = combine(&weights, &self.down.forward_with(&routed, &ids, mm)?)?;
        let shared = router_v4::swiglu(
            &self.shared_gate.forward_with(&x, mm)?,
            &self.shared_up.forward_with(&x, mm)?,
            layer.shared_clamp,
        )?;
        let shared = self.shared_down.forward_with(&shared, mm)?;
        routed.try_binary(&shared, BinaryOp::Add)?.try_reshape(shape)
    }
}
