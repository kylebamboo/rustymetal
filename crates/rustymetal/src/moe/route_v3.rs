//! DeepSeek-V3 / GLM-5 / Kimi K2 exact `route_v3` routing (`0-ULP` GPU == CPU).

use super::{V3RoutingConfig, sigmoid};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// DeepSeek-V3 / GLM-5 / Kimi K2 MoE routing (`0-ULP` GPU == CPU over contracted `Array` ops):
/// post-expert sigmoid (or softmax), optional `exp_probs_b` selection bias, optional grouped
/// top-k (`n_group`, `topk_group`), optional renormalization (`+ 1e-20`), and `routed_scaling_factor`.
pub fn route_v3(
    logits: &Array,
    top_k: usize,
    norm_topk_prob: bool,
    cfg: &V3RoutingConfig,
    exp_probs_b: Option<&Array>,
    dt: Dtype,
) -> Result<(Array, Array)> {
    let &[_, _] = logits.shape() else {
        return Err(Error::InvalidArgument(format!("route_v3: expected [T, E], got {:?}", logits.shape())));
    };
    let l32 = logits.try_astype(Dtype::F32)?;
    let probs = if cfg.sigmoid_routing { sigmoid(&l32, Dtype::F32)? } else { l32.try_softmax(-1)? };
    route_scored(&probs, top_k, norm_topk_prob, cfg, exp_probs_b, dt)
}

pub(super) fn route_scored(
    probs: &Array,
    top_k: usize,
    norm_topk_prob: bool,
    cfg: &V3RoutingConfig,
    exp_probs_b: Option<&Array>,
    dt: Dtype,
) -> Result<(Array, Array)> {
    let &[t, e] = probs.shape() else {
        return Err(Error::InvalidArgument(format!("route_v3: expected [T, E], got {:?}", probs.shape())));
    };
    let dev = probs.device();
    let mut sel = if let Some(bias) = exp_probs_b {
        if bias.shape() != [e] && bias.shape() != [1, e] {
            return Err(Error::InvalidArgument(format!(
                "route_v3: exp_probs_b shape {:?} incompatible with num_experts {e}",
                bias.shape()
            )));
        }
        let b32 = bias.try_astype(Dtype::F32)?.try_reshape(&[1, e])?;
        probs.try_binary(&b32, BinaryOp::Add)?
    } else {
        probs.clone()
    };
    if cfg.n_group > 1 {
        if cfg.topk_group == 0 || cfg.topk_group > cfg.n_group {
            return Err(Error::InvalidArgument(format!(
                "route_v3: invalid topk_group ({}) for n_group ({})",
                cfg.topk_group, cfg.n_group
            )));
        }
        if !e.is_multiple_of(cfg.n_group) {
            return Err(Error::InvalidArgument(format!(
                "route_v3: num_experts ({e}) not divisible by n_group ({})",
                cfg.n_group
            )));
        }
        let g_sz = e / cfg.n_group;
        if top_k > cfg.topk_group * g_sz {
            return Err(Error::InvalidArgument(format!(
                "route_v3: top_k ({top_k}) exceeds selected group capacity ({} * {g_sz})",
                cfg.topk_group
            )));
        }
        if cfg.topk_group < cfg.n_group {
            let sel_g = sel.try_reshape(&[t, cfg.n_group, g_sz])?;
            let g_scores = if exp_probs_b.is_some() && g_sz >= 2 {
                let top2 = sel_g.try_top_k(2)?;
                sel_g.try_gather_last(&top2)?.try_sum_axes(&[-1], false)?
            } else {
                let top1 = sel_g.try_top_k(1)?;
                sel_g.try_gather_last(&top1)?.try_reshape(&[t, cfg.n_group])?
            };
            let g_idx = g_scores.try_top_k(cfg.topk_group)?;
            let ones = Array::from_slice(&[1.0f32], &[1], dev)?
                .try_broadcast_to(&[t, cfg.topk_group])?
                .try_contiguous()?;
            let g_mask = Array::try_scatter_along_last(&ones, &g_idx, cfg.n_group)?.try_sum_axes(&[-2], false)?;
            let zero = Array::from_slice(&[0.0f32], &[1], dev)?;
            let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?
                .try_broadcast_to(&[t, cfg.n_group, g_sz])?;
            let keep = g_mask
                .try_reshape(&[t, cfg.n_group, 1])?
                .try_broadcast_to(&[t, cfg.n_group, g_sz])?
                .try_compare(&zero, crate::CompareOp::Gt)?;
            sel = Array::try_where(&keep, &sel_g, &neg_inf)?.try_reshape(&[t, e])?;
        }
    }
    let idx = sel.try_top_k(top_k)?;
    let mut w = probs.try_gather_last(&idx)?;
    if norm_topk_prob {
        let eps = Array::from_slice(&[1e-20f32], &[1], dev)?;
        let denom = w.try_sum_axes(&[-1], true)?.try_binary(&eps, BinaryOp::Add)?;
        w = w.try_binary(&denom, BinaryOp::Div)?;
    }
    if cfg.routed_scaling_factor != 1.0 {
        let sc = Array::from_slice(&[cfg.routed_scaling_factor], &[1], dev)?;
        w = w.try_binary(&sc, BinaryOp::Mul)?;
    }
    Ok((idx, w.try_astype(dt)?))
}
