//! Qwen4 (`qwen4exp`, `hc = 4`, `[B, S, 4, D]`) uncached extent overlay forward, activation
//! checkpoint replay, and `0..L_start` prefix-cache split (skipping Layer-2 `ple_store` reads
//! whenever `L_start > ple.layer`, `approved-spec.md` §2; `docs/FP_CONTRACT_EXTENT.md` §6).

use super::extent_forward::{
    LayerImatrixTap, LayerRouteCapture, OpenLayerParams, PrefixResumeState, split_router_logits_f32,
};
use super::{FeedForward, LlamaModel};
use crate::checkpoint;
use crate::moe::{Experts, SplitExperts, combine, route, route_v3};
use crate::qwen4::{Qwen4Env, Qwen4Extra, hc_combine};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};
use std::collections::BTreeMap;

/// Run `0..l_start` of a Qwen4 decoder (`no_grad`, `ExecMode::Exact`) returning multi-stream
/// `res_hc` of shape `[1, T, hc, D]`.
pub(super) fn forward_qwen4_prefix_until(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    tokens: &[u32],
    l_start: usize,
) -> Result<Array> {
    let end = l_start.min(model.layers.len());
    let stop_at = end.saturating_sub(1);
    let (env, x0) = Qwen4Env::new(model, q4, tokens, 1, None, stop_at)?;
    if end == 0 {
        return Ok(x0);
    }
    env.chunk(model, 0, end, &x0)
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_layer_with_overlay(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    env: &Qwen4Env,
    x: &Array,
    i: usize,
    open: Option<&OpenLayerParams>,
    mut captures: Option<&mut Vec<LayerRouteCapture>>,
    imatrix_taps: Option<&mut Vec<LayerImatrixTap>>,
) -> Result<Array> {
    let f = env.ffn_input(model, q4, i, x, false)?;
    let layer = &model.layers[i];
    let FeedForward::Moe(m) = &layer.mlp else {
        let y_ffn = crate::lora::feed_forward_with(model, i, layer, &f.hidden, MatmulImpl::Exact)?;
        return hc_combine(&f.res, &y_ffn, &f.inject);
    };
    if m.sigmoid_pre_input {
        return Err(Error::Unsupported(
            "extent: REFUSED: sigmoid_pre_input MoE is unsupported on Qwen4 extent overlay".into(),
        ));
    }
    let (t, d, dev) = (f.hidden.shape()[1], model.config.hidden_size, model.device);
    let h2 = f.hidden.try_reshape(&[t, d])?;
    let dt = h2.dtype();
    let e_core = m.router.out_features();
    let logits_f32 = split_router_logits_f32(&m.router, &h2, open)?;
    let epb_concat = match (&m.exp_probs_b, open.and_then(|o| o.exp_probs_b.as_ref())) {
        (Some(cb), Some(eb)) => Some(Array::try_concatenate(&[cb, eb], 0)?),
        (Some(cb), None) => Some(cb.clone()),
        (None, Some(eb)) => {
            let zc = Array::scalar(0.0, dev)?.try_broadcast_to(&[e_core])?;
            Some(Array::try_concatenate(&[&zc, eb], 0)?)
        }
        (None, None) => None,
    };
    let (idx, w_f32) = if m.v3_routing.is_active() || epb_concat.is_some() {
        route_v3(&logits_f32, m.top_k, m.norm_topk_prob, &m.v3_routing, epb_concat.as_ref(), Dtype::F32)?
    } else {
        route(&logits_f32, m.top_k, m.norm_topk_prob, Dtype::F32)?
    };
    let w_dt = if dt == Dtype::F32 { w_f32.clone() } else { w_f32.try_astype(dt)? };
    if let Some(ref mut caps) = captures {
        caps.push(LayerRouteCapture {
            layer: i,
            e_core,
            top_k: m.top_k,
            raw_logits_f32: logits_f32,
            idx: idx.clone(),
            weights_f32: w_f32,
        });
    }
    let hb = h2.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, m.top_k, d])?;
    let (gate_ex, up_ex, down_ex) = if let Some(op) = open {
        (
            Experts::Split(SplitExperts::new(m.gate.clone(), Experts::Dense { w: op.gate.clone() }, dev)?),
            Experts::Split(SplitExperts::new(m.up.clone(), Experts::Dense { w: op.up.clone() }, dev)?),
            Experts::Split(SplitExperts::new(m.down.clone(), Experts::Dense { w: op.down.clone() }, dev)?),
        )
    } else {
        (m.gate.clone(), m.up.clone(), m.down.clone())
    };
    let act = Array::try_swiglu(
        &gate_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?,
        &up_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?,
    )?;
    if let (Some(taps), Some(op)) = (imatrix_taps, open) {
        taps.push(LayerImatrixTap {
            layer: i,
            e_core,
            delta_e: op.delta_e,
            idx: idx.clone(),
            h_in: hb.clone(),
            act_in: act.clone(),
        });
    }
    let y = down_ex.forward_with(&act, &idx, MatmulImpl::Exact)?;
    let mut routed = combine(&w_dt, &y)?;
    if let Some(sh) = &m.shared {
        let mut sh_out = sh.mlp.forward_with(&h2, MatmulImpl::Exact)?;
        if let Some(g) = &sh.gate {
            let gv = g.forward_with(&h2, MatmulImpl::Exact)?;
            let sig = crate::moe::sigmoid(&gv.try_astype(Dtype::F32)?, dt)?;
            sh_out = sig.try_binary(&sh_out, BinaryOp::Mul)?;
        }
        routed = routed.try_binary(&sh_out, BinaryOp::Add)?;
    }
    let y_ffn = routed.try_reshape(&[1, t, d])?;
    hc_combine(&f.res, &y_ffn, &f.inject)
}

/// Run Qwen4 layers `start_l..N` from `resume` (`res_hc: [1, T, hc, D]` or `[T, hc, D]`) or full
/// `0..N` from `tokens`, with optional open-extent overlay, checkpoint replay, and captures.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_qwen4_with_overlay(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    tokens: &[u32],
    resume: Option<&PrefixResumeState<'_>>,
    overlay: &BTreeMap<usize, OpenLayerParams>,
    capture_layers: &[usize],
    collect_imatrix: bool,
) -> Result<(Array, Vec<LayerRouteCapture>, Vec<LayerImatrixTap>)> {
    let n = model.layers.len();
    let t = tokens.len();
    let hc = q4.config.hc_count;
    let d = model.config.hidden_size;
    let mut captures = Vec::new();
    let mut taps = Vec::new();
    let want_cap = |l: usize| capture_layers.contains(&l);

    let (mut start_l, mut x, env) = match resume {
        Some(r) => {
            let (e, _) = Qwen4Env::new_from_start(model, q4, tokens, 1, None, r.l_start, n.saturating_sub(1))?;
            let h4 = match r.h.shape() {
                s if s == [1, t, hc, d] => r.h.clone(),
                s if s == [t, hc, d] => r.h.try_reshape(&[1, t, hc, d])?,
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "Qwen4 prefix resume expects [1, {t}, {hc}, {d}] or [{t}, {hc}, {d}], got {other:?}"
                    )));
                }
            };
            (r.l_start, h4, e)
        }
        None => {
            let (e, x0) = Qwen4Env::new(model, q4, tokens, 1, None, n.saturating_sub(1))?;
            (0usize, x0, e)
        }
    };

    if resume.is_none()
        && checkpoint::is_tracing()
        && let Some(&first_open_l) = overlay.keys().next()
        && !capture_layers.iter().any(|&l| l < first_open_l)
        && start_l < first_open_l
    {
        let stop = first_open_l.min(n);
        x = checkpoint::without_tracing(|| env.chunk(model, start_l, stop, &x))?;
        x = checkpoint::stop_grad(&x)?;
        start_l = stop;
    }

    let ck = model.checkpoint_every > 0 && checkpoint::is_tracing() && !collect_imatrix;
    if ck {
        let mut lo = start_l;
        while lo < n {
            let hi = (lo + model.checkpoint_every).min(n);
            let x_in = x;
            let mut xc = x_in.clone();
            let mut chunk_leaves = Vec::new();
            let mut chunk_ov = BTreeMap::new();
            let mut chunk_caps = Vec::new();
            let mut chunk_cap_layers = Vec::new();
            for i in lo..hi {
                let op = overlay.get(&i);
                if let Some(o) = op {
                    o.push_trainable_leaves(&mut chunk_leaves);
                    chunk_ov.insert(i, o.clone());
                }
                let cap_this = want_cap(i);
                if cap_this {
                    chunk_cap_layers.push(i);
                }
                let cap_opt = cap_this.then_some(&mut chunk_caps);
                xc = run_qwen4_layer_with_overlay(model, q4, &env, &xc, i, op, cap_opt, None)?;
            }
            let mut chunk_outs = Vec::with_capacity(1 + chunk_caps.len() * 2);
            chunk_outs.push(xc.clone());
            for c in &chunk_caps {
                chunk_outs.push(c.raw_logits_f32.clone());
                chunk_outs.push(c.weights_f32.clone());
            }
            captures.extend(chunk_caps);
            let env_c = env.clone();
            checkpoint::register_chunk_multi_with_leaves(
                model,
                lo,
                hi,
                chunk_leaves,
                &x_in,
                &chunk_outs,
                move |snap, xin| {
                    let q4c = snap.qwen4.as_deref().ok_or_else(|| Error::Internal("lost qwen4".into()))?;
                    let mut y = xin.clone();
                    let mut rcaps = Vec::new();
                    for i in lo..hi {
                        let cap_opt = chunk_cap_layers.contains(&i).then_some(&mut rcaps);
                        y = run_qwen4_layer_with_overlay(snap, q4c, &env_c, &y, i, chunk_ov.get(&i), cap_opt, None)?;
                    }
                    let mut outs = Vec::with_capacity(1 + rcaps.len() * 2);
                    outs.push(y);
                    for c in rcaps {
                        outs.push(c.raw_logits_f32);
                        outs.push(c.weights_f32);
                    }
                    Ok(outs)
                },
            )?;
            x = xc;
            lo = hi;
        }
    } else {
        for i in start_l..n {
            let op = overlay.get(&i);
            let cap_opt = want_cap(i).then_some(&mut captures);
            let tap_opt = (collect_imatrix && op.is_some()).then_some(&mut taps);
            x = run_qwen4_layer_with_overlay(model, q4, &env, &x, i, op, cap_opt, tap_opt)?;
        }
    }
    let out = env.readout(q4, &x)?;
    Ok((out, captures, taps))
}

/// First MoE block metadata of `Nemotron-H`/`LFM2` via `nn`'s existing architecture boundary:
/// `(expert_inter, topology, routing_kind, n_group, num_experts, top_k)`.
pub(crate) fn nh_first_moe_compat(
    model: &LlamaModel,
) -> Option<(usize, &'static str, &'static str, usize, usize, usize)> {
    use crate::nemotron_h::NhMixer;
    model.nemotron_h.as_deref()?.layers.iter().find_map(|b| match &b.mixer {
        NhMixer::Ffn(FeedForward::Moe(m)) => {
            let rk = if m.v3_routing.is_active() || m.exp_probs_b.is_some() {
                "sigmoid_v3"
            } else if m.norm_topk_prob { "softmax_norm" } else { "softmax" };
            Some((m.up.dims().0, "split", rk, m.v3_routing.n_group.max(1), m.down.num_experts().max(1), m.top_k.max(1)))
        }
        NhMixer::Moe(m) => Some((m.up.dims().0, "up_down", "sigmoid_v3", 1, m.down.num_experts().max(1), m.top_k.max(1))),
        _ => None,
    })
}

/// Visit every GGUF `Linear` participating in `l_start..N` backward via `nn`'s boundary.
pub(crate) fn for_each_backward_linear_gguf(
    model: &LlamaModel,
    l_start: usize,
    mut f: impl FnMut(reference::gguf::GgufFormat),
) {
    use crate::nemotron_h::NhMixer;
    fn rec_lin(lin: &super::Linear, f: &mut impl FnMut(reference::gguf::GgufFormat)) {
        if let super::Linear::Gguf { w, .. } = lin { f(w.format()); }
    }
    fn rec_proj(p: &super::Projections, f: &mut impl FnMut(reference::gguf::GgufFormat)) {
        match p {
            super::Projections::Fused { layer, .. } => rec_lin(layer, f),
            super::Projections::Grouped { groups, .. } => { for (l, _) in groups { rec_lin(l, f); } }
            super::Projections::Separate(parts) => { for l in parts { rec_lin(l, f); } }
        }
    }
    fn rec_ff(ff: &FeedForward, f: &mut impl FnMut(reference::gguf::GgufFormat)) {
        match ff {
            FeedForward::Dense(mlp) => { rec_proj(&mlp.gate_up, f); rec_lin(&mlp.down, f); }
            FeedForward::Moe(m) => if let Some(sh) = &m.shared {
                rec_proj(&sh.mlp.gate_up, f); rec_lin(&sh.mlp.down, f);
                if let Some(g) = &sh.gate { rec_lin(g, f); }
            },
        }
    }
    if let Some(nh) = model.nemotron_h.as_deref() {
        let start = if nh.config.lfm2.is_some() { l_start.saturating_mul(2) } else { l_start };
        for blk in nh.layers.iter().skip(start) {
            match &blk.mixer {
                NhMixer::Attention(a) => { rec_proj(&a.qkv, &mut f); rec_lin(&a.o, &mut f); }
                NhMixer::Conv(c) => { rec_lin(&c.in_proj, &mut f); rec_lin(&c.out_proj, &mut f); }
                NhMixer::Ffn(ff) => rec_ff(ff, &mut f),
                _ => {}
            }
        }
    } else {
        for blk in model.layers.iter().skip(l_start) {
            if let super::Mixer::Attention(a) = &blk.mixer { rec_proj(&a.qkv, &mut f); rec_lin(&a.o, &mut f); }
            rec_ff(&blk.mlp, &mut f);
        }
    }
}
