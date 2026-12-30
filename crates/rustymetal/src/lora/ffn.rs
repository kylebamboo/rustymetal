//! Adapted feed-forward (`FeedForward::Dense` and `FeedForward::Moe`) and standalone linear
//! projection helpers supporting LoRA, QLoRA, DoRA, QDoRA, and IA³ (both output-scaled and
//! pre-projection input-scaled `feedforward_modules`).

use super::ia3::{scale_input, scale_input_gathered};
use super::{LoraLayer, Module, adapt_all, adapt_gathered_all};
use crate::nn::{Block, FeedForward, Linear, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Run standalone `Linear` `lin` on `x` with optional LoRA / DoRA / IA³ (including input-scaled
/// `feedforward_modules` IA³ on `down_proj`, `o_proj`, or `shared_expert.down_proj`).
pub(crate) fn linear_adapted(
    lin: &Linear,
    x: &Array,
    lora: Option<&LoraLayer>,
    mm: MatmulImpl,
) -> Result<Array> {
    let Some(l) = lora else {
        return lin.forward_with(x, mm);
    };
    let x_in = scale_input(x, Some(l))?;
    let y = lin.forward_with(&x_in, mm)?;
    l.apply(&x_in.try_astype(Dtype::F32)?, &y)
}

/// Projection adapters shared by the contiguous and paged native batch bridges.
pub(crate) fn adapt_batch_projections<const N: usize>(
    model: &LlamaModel, layer: usize, base: Vec<Array>, x: &Array, modules: &[Module; N],
) -> Result<Vec<Array>> {
    if let Some(bank) = super::active::active_lora_bank(model) {
        if base.len() != modules.len() {
            return Err(Error::Internal("LoRA bank: mismatched projection outputs".into()));
        }
        if !modules.iter().any(|&m| bank.has(layer, m)) {
            return Ok(base);
        }
        let x32 = x.try_astype(Dtype::F32)?.try_contiguous()?;
        return base.into_iter().zip(modules).map(|(y, &m)| bank.adapt(layer, m, &x32, y)).collect();
    }
    let active = model.active_adapter();
    let layers = modules.map(|m| active.get(layer, m));
    adapt_all(base, x, &layers)
}

pub(crate) fn linear_adapted_batch(
    model: &LlamaModel, layer: usize, module: Module, lin: &Linear, x: &Array, mm: MatmulImpl,
) -> Result<Array> {
    if let Some(bank) = super::active::active_lora_bank(model) {
        return bank.adapt(layer, module, x, lin.forward_with(x, mm)?);
    }
    linear_adapted(lin, x, model.active_adapter().get(layer, module), mm)
}

pub(crate) fn has_batch_adapter(model: &LlamaModel, layer: usize, module: Module) -> bool {
    model.active_adapter().get(layer, module).is_some()
        || super::active::active_lora_bank(model).is_some_and(|bank| bank.has(layer, module))
}

/// `residual + linear_adapted(lin, x, lora, mm)`: fuses `M == 1` T1 GGUF QMV + residual when
/// `lora.is_none()` and eligible, or falls back silently to unfused add.
pub(crate) fn linear_adapted_add(
    lin: &Linear,
    x: &Array,
    residual: &Array,
    lora: Option<&LoraLayer>,
    mm: MatmulImpl,
) -> Result<Array> {
    if lora.is_none() {
        return lin.forward_add_with(x, residual, mm);
    }
    residual.try_binary(&linear_adapted(lin, x, lora, mm)?, BinaryOp::Add)
}

/// Direct [`FeedForward`] forward with explicit dense/expert and shared-expert LoRA layers,
/// used by architectures whose blocks live outside `model.layers` (GLM-5 trunk and MTP).
pub(crate) fn feed_forward_direct(
    ffn: &FeedForward,
    h: &Array,
    dense: [Option<&LoraLayer>; 3],
    shared: [Option<&LoraLayer>; 3],
    mm: MatmulImpl,
) -> Result<Array> {
    if dense.iter().all(Option::is_none) && shared.iter().all(Option::is_none) {
        return ffn.forward_with(h, mm);
    }
    match ffn {
        FeedForward::Dense(mlp) => {
            let [gate_l, up_l, down_l] = dense;
            if gate_l.is_none()
                && up_l.is_none()
                && let Some(s) = mlp.gate_up.try_fast_gguf_act(h, false, mm)?
            {
                return linear_adapted(&mlp.down, &s, down_l, mm);
            }
            let gu = adapt_all(mlp.gate_up.forward_with(h, mm)?, h, &[gate_l, up_l])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let s = Array::try_swiglu(g, u)?;
            linear_adapted(&mlp.down, &s, down_l, mm)
        }
        FeedForward::Moe(moe) => moe_forward_adapted(moe, h, dense, shared, mm),
    }
}

/// Dense FFN in the native decode bank, or the normal adapter path for all other forwards.
pub(crate) fn feed_forward_batch(model: &LlamaModel, i: usize, layer: &Block, h: &Array) -> Result<Array> {
    use Module as M;
    let (Some(bank), FeedForward::Dense(mlp)) = (super::active::active_lora_bank(model), &layer.mlp) else {
        return feed_forward(model, i, layer, h);
    };
    let _reap_blk = crate::prune::reap_collect::enter_block(i);
    let mm = model.effective_matmul();
    let adapt_gate_up = bank.has(i, M::Gate) || bank.has(i, M::Up);
    let activation = if !adapt_gate_up
        && let Some(fused) = mlp.gate_up.try_fast_gguf_act(h, false, mm)?
    {
        fused
    } else {
        let gu = mlp.gate_up.forward_with(h, mm)?;
        let [gate, up]: [Array; 2] = gu.try_into()
            .map_err(|_| Error::Internal("gate_up yields two outputs".into()))?;
        if adapt_gate_up {
            let x32 = h.try_astype(Dtype::F32)?.try_contiguous()?;
            Array::try_swiglu(&bank.adapt(i, M::Gate, &x32, gate)?, &bank.adapt(i, M::Up, &x32, up)?)?
        } else {
            Array::try_swiglu(&gate, &up)?
        }
    };
    bank.adapt(i, M::Down, &activation, mlp.down.forward_with(&activation, mm)?)
}

/// Block `i`'s feed-forward layer on its normed input `h`, with its LoRA / DoRA / IA³ adapters.
pub(crate) fn feed_forward(model: &LlamaModel, i: usize, layer: &Block, h: &Array) -> Result<Array> {
    feed_forward_with(model, i, layer, h, model.effective_matmul())
}

/// Block `i`'s feed-forward layer on its normed input `h` under explicit matmul tier `mm`
/// (allowing call-local Exact taps and checkpoint replay to override `model.effective_matmul()`).
pub(crate) fn feed_forward_with(
    model: &LlamaModel,
    i: usize,
    layer: &Block,
    h: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    use Module as M;
    let _reap_blk = crate::prune::reap_collect::enter_block(i);
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(i, m);
    match &layer.mlp {
        FeedForward::Dense(mlp) => {
            if lora(M::Gate).is_none()
                && lora(M::Up).is_none()
                && let Some(s) = mlp.gate_up.try_fast_gguf_act(h, false, mm)?
            {
                return linear_adapted(&mlp.down, &s, lora(M::Down), mm);
            }
            let gu = adapt_all(mlp.gate_up.forward_with(h, mm)?, h, &[lora(M::Gate), lora(M::Up)])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let s = Array::try_swiglu(g, u)?;
            linear_adapted(&mlp.down, &s, lora(M::Down), mm)
        }
        FeedForward::Moe(moe) => moe_forward_adapted(
            moe,
            h,
            [lora(M::Gate), lora(M::Up), lora(M::Down)],
            [lora(M::SharedGate), lora(M::SharedUp), lora(M::SharedDown)],
            mm,
        ),
    }
}

/// `residual + feed_forward(model, i, layer, h)`: fuses `down_proj + residual` (dense) or
/// `combine + shared + residual` (V3 sigmoid MoE) when no LoRA adapter blocks the epilogue.
pub(crate) fn feed_forward_add(
    model: &LlamaModel,
    i: usize,
    layer: &Block,
    h: &Array,
    residual: &Array,
) -> Result<Array> {
    use Module as M;
    let _reap_blk = crate::prune::reap_collect::enter_block(i);
    let mm = model.effective_matmul();
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(i, m);
    match &layer.mlp {
        FeedForward::Dense(mlp) => {
            if lora(M::Gate).is_none()
                && lora(M::Up).is_none()
                && let Some(s) = mlp.gate_up.try_fast_gguf_act(h, false, mm)?
            {
                return linear_adapted_add(&mlp.down, &s, residual, lora(M::Down), mm);
            }
            let gu = adapt_all(mlp.gate_up.forward_with(h, mm)?, h, &[lora(M::Gate), lora(M::Up)])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let s = Array::try_swiglu(g, u)?;
            linear_adapted_add(&mlp.down, &s, residual, lora(M::Down), mm)
        }
        FeedForward::Moe(moe) => {
            let no_lora = lora(M::Gate).is_none()
                && lora(M::Up).is_none()
                && lora(M::Down).is_none()
                && lora(M::SharedGate).is_none()
                && lora(M::SharedUp).is_none()
                && lora(M::SharedDown).is_none();
            if no_lora {
                return moe.forward_down_add_with(h, residual, mm, mm);
            }
            let yd = moe_forward_adapted(
                moe,
                h,
                [lora(M::Gate), lora(M::Up), lora(M::Down)],
                [lora(M::SharedGate), lora(M::SharedUp), lora(M::SharedDown)],
                mm,
            )?;
            residual.try_binary(&yd, BinaryOp::Add)
        }
    }
}

/// Sparse MoE forward with optional packed-expert and shared-expert LoRA / DoRA / IA³ adapters.
fn moe_forward_adapted(
    moe: &crate::moe::SparseMoe,
    x: &Array,
    [gate_l, up_l, down_l]: [Option<&LoraLayer>; 3],
    [sh_gate_l, sh_up_l, sh_down_l]: [Option<&LoraLayer>; 3],
    mm: MatmulImpl,
) -> Result<Array> {
    if gate_l.is_none()
        && up_l.is_none()
        && down_l.is_none()
        && sh_gate_l.is_none()
        && sh_up_l.is_none()
        && sh_down_l.is_none()
    {
        return moe.forward_with(x, mm);
    }
    let d = x.shape().last().copied().unwrap_or(0);
    let t = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[t, d])?;
    let dt = h.dtype();
    let logits = moe.router.forward_with(&h, mm)?;
    let (idx, w, hb) = if moe.sigmoid_pre_input {
        let l32 = logits.try_astype(Dtype::F32)?;
        let idx = l32.try_top_k(moe.top_k)?;
        let w = crate::moe::sigmoid(&l32.try_gather_last(&idx)?, dt)?;
        let hb = h
            .try_reshape(&[t, 1, d])?
            .try_broadcast_to(&[t, moe.top_k, d])?
            .try_binary(&w.try_reshape(&[t, moe.top_k, 1])?, BinaryOp::Mul)?;
        (idx, w, hb)
    } else if moe.v3_routing.is_active() || moe.exp_probs_b.is_some() {
        let (idx, w) = crate::moe::route_v3(
            &logits,
            moe.top_k,
            moe.norm_topk_prob,
            &moe.v3_routing,
            moe.exp_probs_b.as_ref(),
            dt,
        )?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    } else {
        let (idx, w) = crate::moe::route(&logits, moe.top_k, moe.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    };
    let y = if let crate::moe::Experts::Offloaded(h) = &moe.down {
        crate::moe_store::dispatch_arch::run_sparse_moe(h, &hb, &idx, mm, mm, [gate_l, up_l, down_l])?
    } else {
        let a = if gate_l.is_none() && up_l.is_none() {
            match (&moe.gate, &moe.up) {
                (crate::moe::Experts::Gguf { w: g }, crate::moe::Experts::Gguf { w: u }) => {
                    hb.try_gather_gguf_swiglu(&idx, g, u)?
                }
                (
                    crate::moe::Experts::Quantized { wq: gq, scales: gs, biases: gb, group: gg, bits: gbits },
                    crate::moe::Experts::Quantized { wq: uq, scales: us, biases: ub, group: ug, bits: ubits },
                ) => hb.try_gather_q_swiglu(&idx, (gq, gs, gb, *gg, *gbits), (uq, us, ub, *ug, *ubits))?,
                _ => Array::try_swiglu(&moe.gate.forward_with(&hb, &idx, mm)?, &moe.up.forward_with(&hb, &idx, mm)?)?,
            }
        } else {
            let g_base = moe.gate.forward_with(&hb, &idx, mm)?;
            let u_base = moe.up.forward_with(&hb, &idx, mm)?;
            let gu = adapt_gathered_all(vec![g_base, u_base], &hb, &idx, &[gate_l, up_l])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("expert gate_up yields two outputs".into()));
            };
            Array::try_swiglu(g, u)?
        };
        let a_in = scale_input_gathered(&a, &idx, down_l)?;
        let y_base = moe.down.forward_with(&a_in, &idx, mm)?;
        let [y] = adapt_gathered_all(vec![y_base], &a_in, &idx, &[down_l])?
            .try_into()
            .map_err(|_| Error::Internal("expert down yields one output".into()))?;
        y
    };
    let mut out = if moe.sigmoid_pre_input {
        let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
        for s in 1..moe.top_k {
            acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
        }
        acc
    } else {
        crate::moe::combine(&w, &y)?
    };
    if let Some(s) = &moe.shared {
        let mut sh = if sh_gate_l.is_none() && sh_up_l.is_none() && sh_down_l.is_none() {
            s.mlp.forward_with(&h, mm)?
        } else {
            let gu = adapt_all(s.mlp.gate_up.forward_with(&h, mm)?, &h, &[sh_gate_l, sh_up_l])?;
            let [sg, su] = gu.as_slice() else {
                return Err(Error::Internal("shared gate_up yields two outputs".into()));
            };
            let sa = Array::try_swiglu(sg, su)?;
            linear_adapted(&s.mlp.down, &sa, sh_down_l, mm)?
        };
        if let Some(g) = &s.gate {
            sh = crate::moe::sigmoid(&g.forward_with(&h, mm)?, dt)?.try_binary(&sh, BinaryOp::Mul)?;
        }
        out = out.try_binary(&sh, BinaryOp::Add)?;
    }
    out.try_reshape(x.shape())
}

/// Exact-tier feed-forward for WSP probes on architectures whose blocks live outside
/// `model.layers` (DeepSeek2, GLM-5 / Kimi-Linear, with no LoRA adapters).
pub(crate) fn feed_forward_probed_direct(
    ffn: &FeedForward,
    i: usize,
    h: &Array,
    capture: bool,
    stop_here: bool,
    token_positions: Option<&[usize]>,
) -> Result<(Option<Array>, Option<crate::steer::MlpActivationTap>)> {
    use crate::steer::{MlpActivationKind, MlpActivationTap};
    let mm = MatmulImpl::Exact;
    match ffn {
        FeedForward::Dense(mlp) => {
            let gu = mlp.gate_up.forward_with(h, mm)?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let act = Array::try_swiglu(g, u)?;
            let tap = if capture {
                let i_dim = act.shape().last().copied().unwrap_or(0);
                let rows = act.size().checked_div(i_dim).unwrap_or(0);
                let act2 = act.try_reshape(&[rows, i_dim])?;
                let gathered = crate::steer::gather_leading_rows(&act2, token_positions)?;
                Some(MlpActivationTap { layer: i, kind: MlpActivationKind::Dense { act: gathered } })
            } else {
                None
            };
            if stop_here {
                return Ok((None, tap));
            }
            Ok((Some(mlp.down.forward_with(&act, mm)?), tap))
        }
        FeedForward::Moe(moe) => {
            moe_forward_probed(moe, i, h, [None; 3], [None; 3], capture, stop_here, token_positions)
        }
    }
}

/// Exact-tier feed-forward for WSP probes (`docs/FP_CONTRACT_WSP.md` §3): forces `MatmulImpl::Exact`,
/// skips `try_fast_gguf_act`, optionally captures the exact pre-`down` activation (post-SwiGLU,
/// post gate/up adapters, post IA³ `scale_input` / `scale_input_gathered`), and skips `down` /
/// `combine` / shared-down when `stop_here` is true.
pub(crate) fn feed_forward_probed(
    model: &LlamaModel,
    i: usize,
    layer: &Block,
    h: &Array,
    capture: bool,
    stop_here: bool,
    token_positions: Option<&[usize]>,
) -> Result<(Option<Array>, Option<crate::steer::MlpActivationTap>)> {
    use crate::steer::{MlpActivationKind, MlpActivationTap};
    use Module as M;
    let mm = MatmulImpl::Exact;
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(i, m);
    match &layer.mlp {
        FeedForward::Dense(mlp) => {
            let gu = adapt_all(mlp.gate_up.forward_with(h, mm)?, h, &[lora(M::Gate), lora(M::Up)])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let s = Array::try_swiglu(g, u)?;
            let down_l = lora(M::Down);
            let act = scale_input(&s, down_l)?;
            let tap = if capture {
                let i_dim = act.shape().last().copied().unwrap_or(0);
                let rows = act.size().checked_div(i_dim).unwrap_or(0);
                let act2 = act.try_reshape(&[rows, i_dim])?;
                let gathered = crate::steer::gather_leading_rows(&act2, token_positions)?;
                Some(MlpActivationTap { layer: i, kind: MlpActivationKind::Dense { act: gathered } })
            } else {
                None
            };
            if stop_here {
                return Ok((None, tap));
            }
            let yd = match down_l {
                Some(l) => {
                    let y = mlp.down.forward_with(&act, mm)?;
                    l.apply(&act.try_astype(Dtype::F32)?, &y)?
                }
                None => mlp.down.forward_with(&act, mm)?,
            };
            Ok((Some(yd), tap))
        }
        FeedForward::Moe(moe) => moe_forward_probed(
            moe,
            i,
            h,
            [lora(M::Gate), lora(M::Up), lora(M::Down)],
            [lora(M::SharedGate), lora(M::SharedUp), lora(M::SharedDown)],
            capture,
            stop_here,
            token_positions,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_forward_probed(
    moe: &crate::moe::SparseMoe,
    layer_idx: usize,
    x: &Array,
    [gate_l, up_l, down_l]: [Option<&LoraLayer>; 3],
    [sh_gate_l, sh_up_l, sh_down_l]: [Option<&LoraLayer>; 3],
    capture: bool,
    stop_here: bool,
    token_positions: Option<&[usize]>,
) -> Result<(Option<Array>, Option<crate::steer::MlpActivationTap>)> {
    use crate::steer::{MlpActivationKind, MlpActivationTap};
    let mm = MatmulImpl::Exact;
    let d = x.shape().last().copied().unwrap_or(0);
    let t = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[t, d])?;
    let dt = h.dtype();
    let logits = moe.router.forward_with(&h, mm)?;
    let (idx, w, hb) = if moe.sigmoid_pre_input {
        let l32 = logits.try_astype(Dtype::F32)?;
        let idx = l32.try_top_k(moe.top_k)?;
        let w = crate::moe::sigmoid(&l32.try_gather_last(&idx)?, dt)?;
        let hb = h
            .try_reshape(&[t, 1, d])?
            .try_broadcast_to(&[t, moe.top_k, d])?
            .try_binary(&w.try_reshape(&[t, moe.top_k, 1])?, BinaryOp::Mul)?;
        (idx, w, hb)
    } else if moe.v3_routing.is_active() || moe.exp_probs_b.is_some() {
        let (idx, w) = crate::moe::route_v3(
            &logits,
            moe.top_k,
            moe.norm_topk_prob,
            &moe.v3_routing,
            moe.exp_probs_b.as_ref(),
            dt,
        )?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    } else {
        let (idx, w) = crate::moe::route(&logits, moe.top_k, moe.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    };
    let (a_in, offloaded_y) = if let crate::moe::Experts::Offloaded(h) = &moe.down {
        let mut cap_a: Option<Array> = None;
        let y_opt = h.store.eval_layer(h.phys_layer, &idx, &[&hb], |views, slots, o_idx, span| {
            let hb_c = if span.start == 0 && span.end == hb.shape()[0] { hb.clone() } else { hb.try_slice(0, span.start, span.end)? };
            let (g_ex, u_ex, d_ex, g_i, u_i, d_i) = if views.len() == 2 {
                let (g, u) = crate::moe_store::dispatch_arch::split_fused_gate_up_checked(&views[0], h.cols)?;
                (g, u, views[1].clone(), &slots[0], &slots[0], &slots[1])
            } else {
                (views[0].clone(), views[1].clone(), views[2].clone(), &slots[0], &slots[1], &slots[2])
            };
            let g_b = g_ex.forward_with(&hb_c, g_i, mm)?;
            let u_b = u_ex.forward_with(&hb_c, u_i, mm)?;
            let a_c = if gate_l.is_none() && up_l.is_none() {
                Array::try_swiglu(&g_b, &u_b)?
            } else {
                let gu = adapt_gathered_all(vec![g_b, u_b], &hb_c, o_idx, &[gate_l, up_l])?;
                Array::try_swiglu(&gu[0], &gu[1])?
            };
            let a_in_c = scale_input_gathered(&a_c, o_idx, down_l)?;
            if capture {
                cap_a = Some(match cap_a.take() {
                    Some(prev) => Array::try_concatenate(&[&prev, &a_in_c], 0)?,
                    None => a_in_c.clone(),
                });
            }
            if stop_here {
                return Ok(a_in_c);
            }
            let yb = d_ex.forward_with(&a_in_c, d_i, mm)?;
            if down_l.is_some() {
                let mut v = adapt_gathered_all(vec![yb], &a_in_c, o_idx, &[down_l])?;
                Ok(v.swap_remove(0))
            } else {
                Ok(yb)
            }
        })?;
        let a_cap = cap_a.unwrap_or_else(|| y_opt.clone());
        (a_cap, Some(y_opt))
    } else {
        let a = if gate_l.is_none() && up_l.is_none() {
            match (&moe.gate, &moe.up) {
                (crate::moe::Experts::Gguf { w: g }, crate::moe::Experts::Gguf { w: u }) => {
                    mm.gather_gguf_swiglu(&hb, &idx, g, u)?
                }
                (
                    crate::moe::Experts::Quantized { wq: gq, scales: gs, biases: gb, group: gg, bits: gbits },
                    crate::moe::Experts::Quantized { wq: uq, scales: us, biases: ub, group: ug, bits: ubits },
                ) => hb.try_gather_q_swiglu(&idx, (gq, gs, gb, *gg, *gbits), (uq, us, ub, *ug, *ubits))?,
                _ => Array::try_swiglu(&moe.gate.forward_with(&hb, &idx, mm)?, &moe.up.forward_with(&hb, &idx, mm)?)?,
            }
        } else {
            let g_base = moe.gate.forward_with(&hb, &idx, mm)?;
            let u_base = moe.up.forward_with(&hb, &idx, mm)?;
            let gu = adapt_gathered_all(vec![g_base, u_base], &hb, &idx, &[gate_l, up_l])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("expert gate_up yields two outputs".into()));
            };
            Array::try_swiglu(g, u)?
        };
        (scale_input_gathered(&a, &idx, down_l)?, None)
    };
    let (sh_act, sh_gate) = match &moe.shared {
        Some(s) => {
            let gu = adapt_all(s.mlp.gate_up.forward_with(&h, mm)?, &h, &[sh_gate_l, sh_up_l])?;
            let [sg, su] = gu.as_slice() else {
                return Err(Error::Internal("shared gate_up yields two outputs".into()));
            };
            let sa = Array::try_swiglu(sg, su)?;
            let sa_in = scale_input(&sa, sh_down_l)?;
            let g_t = match &s.gate {
                Some(g) => Some(crate::moe::sigmoid(&g.forward_with(&h, mm)?, dt)?),
                None => None,
            };
            (Some(sa_in), g_t)
        }
        None => (None, None),
    };
    let tap = if capture {
        let idx_t = crate::steer::gather_leading_rows(&idx, token_positions)?;
        let w_t = crate::steer::gather_leading_rows(&w, token_positions)?;
        let a_t = crate::steer::gather_leading_rows(&a_in, token_positions)?;
        let sh_t = match &sh_act {
            Some(sa) => Some(crate::steer::gather_leading_rows(sa, token_positions)?),
            None => None,
        };
        let sh_g = match &sh_gate {
            Some(g) => Some(crate::steer::gather_leading_rows(g, token_positions)?),
            None => None,
        };
        Some(MlpActivationTap {
            layer: layer_idx,
            kind: MlpActivationKind::Moe {
                idx: idx_t,
                weights: w_t,
                expert_act: a_t,
                shared_act: sh_t,
                shared_gate: sh_g,
            },
        })
    } else {
        None
    };
    if stop_here {
        return Ok((None, tap));
    }
    let y = match offloaded_y {
        Some(y) => y,
        None => {
            let y_base = moe.down.forward_with(&a_in, &idx, mm)?;
            if down_l.is_some() {
                let [y] = adapt_gathered_all(vec![y_base], &a_in, &idx, &[down_l])?
                    .try_into()
                    .map_err(|_| Error::Internal("expert down yields one output".into()))?;
                y
            } else {
                y_base
            }
        }
    };
    let mut out = if moe.sigmoid_pre_input {
        let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
        for s in 1..moe.top_k {
            acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
        }
        acc
    } else {
        crate::moe::combine(&w, &y)?
    };
    if let (Some(s), Some(sa_in)) = (&moe.shared, sh_act) {
        let mut sh = match sh_down_l {
            Some(l) => {
                let y = s.mlp.down.forward_with(&sa_in, mm)?;
                l.apply(&sa_in.try_astype(Dtype::F32)?, &y)?
            }
            None => s.mlp.down.forward_with(&sa_in, mm)?,
        };
        if let Some(g_t) = sh_gate {
            sh = g_t.try_binary(&sh, BinaryOp::Mul)?;
        }
        out = out.try_binary(&sh, BinaryOp::Add)?;
    }
    Ok((Some(out.try_reshape(x.shape())?), tap))
}

/// Pull back a residual readout cotangent to the materialized attention or FFN output. Base and adapter
/// weights upstream of the output are leaves of the surrounding graph, not of this VJP.
pub(crate) fn pullback_block_output(
    output: &Array, cotangent: &Array, readout: impl FnOnce(&Array) -> Result<Array>,
) -> Result<Array> {
    let (_, mut grads) = crate::grad::vjp(
        |p| Ok(vec![readout(&p[0])?]),
        std::slice::from_ref(output),
        std::slice::from_ref(cotangent),
    )?;
    grads.pop().ok_or_else(|| Error::Internal("missing block readout pullback".into()))
}
