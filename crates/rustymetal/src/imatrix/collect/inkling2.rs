//! Inkling 2 (`inkling2` and `inkling2_loop`) activation statistics: mirrors
//! `crate::inkling2::forward_hidden` and `Inkling2Moe::forward_adapted_with` uncached (`B = 1`,
//! `offset = 0`, `MatmulImpl::Exact`, `try_rel_sink_attention`, `shortconv_mode(..., false)`,
//! zero probe/REAP TLS) across all virtual loop slots onto the physical `blk.{ip}.*` GGUF keys
//! (`docs/FP_CONTRACT_IMATRIX.md` §4, Inkling 2).

use super::{Stat, col_sum2, expert_sum2};
use crate::inkling2::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopLayer, Inkling2Moe, MIX_RMS_EPS, ROUTER_NORM_EPS, depth_mix_normed, l2_clip_f32,
    norm_depth_block, shortconv_mode, situ_f32, tanh_f32, tau_table, try_rel_sink_attention,
};
use crate::linear::sigmoid_f32;
use crate::moe::{Experts, combine};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

const OFF_ERR: &str = "imatrix: offloaded Inkling 2 MoE experts are not supported";

/// Fail closed if any Inkling 2 physical layer carries offloaded MoE experts.
pub(super) fn check_supported(ink: &Inkling2Extra) -> Result<()> {
    for layer in &ink.layers {
        if matches!(layer.moe.gate_up, Experts::Offloaded(_)) || matches!(layer.moe.down, Experts::Offloaded(_)) {
            return Err(Error::Unsupported(OFF_ERR.into()));
        }
    }
    Ok(())
}

/// Per-chunk statistics of an Inkling 2 / Inkling 2 Loop model; returns the pre-`output_norm`
/// coda residual `[T, D]` for `--process-output`.
pub(super) fn chunk_stats(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    tokens: &[u32],
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    check_supported(ink)?;
    let c = &model.config;
    let cfg = &ink.config;
    if ink.layers.len() != c.num_layers || cfg.is_swa.len() != c.num_layers {
        return Err(Error::Internal("Inkling 2 extra layer count mismatch".into()));
    }
    if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= cfg.vocab_size_unpadded) {
        return Err(Error::InvalidArgument(format!(
            "token id {bad} >= unpadded vocabulary size {}",
            cfg.vocab_size_unpadded
        )));
    }
    let t = tokens.len();
    let dev = model.device;
    let mm = MatmulImpl::Exact;
    let tau = tau_table(0, t, cfg.log_scale_floor, cfg.log_scale_alpha, dev)?;

    let c_kv = c.num_kv_heads * c.head_dim;
    let k_hist = cfg.shortconv_l_cache - 1;
    let z0 = Array::scalar(0.0, dev)?;
    let z_kv = z0.try_broadcast_to(&[1, k_hist, c_kv])?;
    let z_d = z0.try_broadcast_to(&[1, k_hist, c.hidden_size])?;

    let mut cur = ink
        .tok_norm
        .forward(&model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?)?;
    let mut blocks: Vec<Array> = Vec::new();
    let n_phys = ink.layers.len();

    match &cfg.loop_cfg {
        None => {
            for (ip, layer) in ink.layers.iter().enumerate() {
                cur = run_layer_tapped(
                    model, ink, cfg, layer, ip, &cur, &mut blocks, None, None, &tau, &z_kv, &z_d, stats,
                )?;
            }
        }
        Some(lp) => {
            for ip in 0..lp.core_start {
                cur = run_layer_tapped(
                    model,
                    ink,
                    cfg,
                    &ink.layers[ip],
                    ip,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    &z_kv,
                    &z_d,
                    stats,
                )?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();

            for pass in 0..lp.num_passes {
                let pass32 = u32::try_from(pass).map_err(|_| Error::Unsupported("loop pass exceeds u32".into()))?;
                let _pass_guard = crate::lora::dropout_pass_guard(pass32);
                let prev_bank = if pass > 0 {
                    let bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    let bank_out_normed = norm_depth_block(&cur, &ink.unit_d)?;
                    let bank_dt = cur.dtype();
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                    Some((bank, bank_out_normed, bank_dt))
                } else {
                    None
                };

                for ip in lp.core_start..lp.core_end {
                    if let Some((bank, bank_out_normed, bank_dt)) = &prev_bank {
                        let ll = &ink.loop_layers[ip - lp.core_start];
                        let msgs = depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, mm)?;
                        cur = run_layer_tapped(
                            model,
                            ink,
                            cfg,
                            &ink.layers[ip],
                            ip,
                            &cur,
                            &mut blocks,
                            Some(&msgs),
                            Some(ll),
                            &tau,
                            &z_kv,
                            &z_d,
                            stats,
                        )?;
                    } else {
                        cur = run_layer_tapped(
                            model,
                            ink,
                            cfg,
                            &ink.layers[ip],
                            ip,
                            &cur,
                            &mut blocks,
                            None,
                            None,
                            &tau,
                            &z_kv,
                            &z_d,
                            stats,
                        )?;
                    }
                }
            }

            for ip in lp.core_end..n_phys {
                cur = run_layer_tapped(
                    model,
                    ink,
                    cfg,
                    &ink.layers[ip],
                    ip,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    &z_kv,
                    &z_d,
                    stats,
                )?;
            }
        }
    }

    let out_normed = norm_depth_block(&cur, &ink.unit_d)?;
    depth_mix_normed(&blocks, &out_normed, cur.dtype(), &ink.output_res_query, mm)?
        .try_reshape(&[t, c.hidden_size])
}

#[allow(clippy::too_many_arguments)]
fn run_layer_tapped(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    cfg: &Inkling2Config,
    layer: &Inkling2Layer,
    ip: usize,
    cur: &Array,
    blocks: &mut Vec<Array>,
    messages: Option<&Array>,
    loop_layer: Option<&Inkling2LoopLayer>,
    tau: &Array,
    z_kv: &Array,
    z_d: &Array,
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    let c = &model.config;
    let &[b, t, d] = cur.shape() else {
        return Err(Error::Internal("run_layer_tapped expects [B, T, D]".into()));
    };
    let rows = t as i64;
    let mm = MatmulImpl::Exact;
    let dt = cur.dtype();
    let is_swa = cfg.is_swa[ip];
    let flat = |a: &Array| -> Result<Array> {
        let k = a.shape().last().copied().unwrap_or(0);
        a.try_reshape(&[t, k])
    };

    let inp_sa = cur.clone();
    let mut cur_normed: Option<Array> = None;
    let mut inputs = match &layer.attn_res_query {
        None => [cur.clone(), cur.clone(), cur.clone()],
        Some(q_res) => {
            let cn = norm_depth_block(cur, &ink.unit_d)?;
            let mixed = depth_mix_normed(blocks, &cn, dt, q_res, mm)?; // [1, T, 1 or 3, D]
            cur_normed = Some(cn);
            if is_swa {
                let m0 = mixed.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?;
                [m0.clone(), m0.clone(), m0]
            } else {
                [
                    mixed.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?,
                    mixed.try_slice(2, 1, 2)?.try_reshape(&[b, t, d])?,
                    mixed.try_slice(2, 2, 3)?.try_reshape(&[b, t, d])?,
                ]
            }
        }
    };

    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        const CTRL_NAMES: [&str; 3] = ["q", "k", "v"];
        for (j, inp) in inputs.iter_mut().enumerate() {
            let msg_j = msgs.try_slice(2, j, j + 1)?.try_reshape(&[b, t, d])?;
            *inp = loop_control_tapped(inp, &msg_j, &ll.ctrls[j], &ink.unit_d, ip, CTRL_NAMES[j], t, rows, mm, stats)?;
        }
    }

    let (dyn_k, dyn_v) = match &layer.kind {
        Inkling2AttnKind::Swa { norm } => {
            if messages.is_some() {
                for inp in &mut inputs {
                    *inp = norm.forward(inp)?;
                }
                stats.push(Stat::Dense {
                    names: vec![
                        format!("blk.{ip}.attn_q.weight"),
                        format!("blk.{ip}.attn_gate.weight"),
                        format!("blk.{ip}.attn_rel.weight"),
                        format!("blk.{ip}.attn_sink_proj.weight"),
                    ],
                    s2: col_sum2(&flat(&inputs[0])?)?,
                    rows,
                });
                stats.push(Stat::Dense {
                    names: vec![format!("blk.{ip}.attn_k.weight")],
                    s2: col_sum2(&flat(&inputs[1])?)?,
                    rows,
                });
                stats.push(Stat::Dense {
                    names: vec![format!("blk.{ip}.attn_v.weight")],
                    s2: col_sum2(&flat(&inputs[2])?)?,
                    rows,
                });
            } else {
                let n0 = norm.forward(&inputs[0])?;
                inputs = [n0.clone(), n0.clone(), n0];
                stats.push(Stat::Dense {
                    names: vec![
                        format!("blk.{ip}.attn_q.weight"),
                        format!("blk.{ip}.attn_k.weight"),
                        format!("blk.{ip}.attn_v.weight"),
                        format!("blk.{ip}.attn_gate.weight"),
                        format!("blk.{ip}.attn_rel.weight"),
                        format!("blk.{ip}.attn_sink_proj.weight"),
                    ],
                    s2: col_sum2(&flat(&inputs[0])?)?,
                    rows,
                });
            }
            (None, None)
        }
        Inkling2AttnKind::Global { q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj } => {
            inputs[0] = q_norm.forward(&inputs[0])?;
            inputs[1] = k_norm.forward(&inputs[1])?;
            inputs[2] = v_norm.forward(&inputs[2])?;
            stats.push(Stat::Dense {
                names: vec![
                    format!("blk.{ip}.attn_q.weight"),
                    format!("blk.{ip}.attn_gate.weight"),
                    format!("blk.{ip}.attn_rel.weight"),
                    format!("blk.{ip}.attn_sink_proj.weight"),
                ],
                s2: col_sum2(&flat(&inputs[0])?)?,
                rows,
            });
            stats.push(Stat::Dense {
                names: vec![format!("blk.{ip}.attn_k.weight"), format!("blk.{ip}.attn_k_conv_proj.weight")],
                s2: col_sum2(&flat(&inputs[1])?)?,
                rows,
            });
            stats.push(Stat::Dense {
                names: vec![format!("blk.{ip}.attn_v.weight"), format!("blk.{ip}.attn_v_conv_proj.weight")],
                s2: col_sum2(&flat(&inputs[2])?)?,
                rows,
            });
            let dk = k_conv_proj
                .forward_with(&inputs[1], mm)?
                .try_astype(Dtype::F32)?
                .try_reshape(&[b, t, c.num_kv_heads, cfg.shortconv_l_cache])?;
            let dv = v_conv_proj
                .forward_with(&inputs[2], mm)?
                .try_astype(Dtype::F32)?
                .try_reshape(&[b, t, c.num_kv_heads, cfg.shortconv_l_cache])?;
            (Some(dk), Some(dv))
        }
    };

    // Self-attention: [Q, R, sink, gate] share `inputs[0]`; physical layer `ip` owns any adapter.
    use crate::lora::Module as M;
    let lora = |m: M| model.adapter.as_ref().and_then(|ad| ad.get(ip, m));
    let qrsg = layer.q_rel_sink_gate.forward_with(&inputs[0], mm)?;
    let [q0, r_raw, sink_raw, g0] = qrsg.as_slice() else {
        return Err(Error::Internal("q_rel_sink_gate yields four outputs".into()));
    };
    let qg = crate::lora::adapt_all(vec![q0.clone(), g0.clone()], &inputs[0], &[lora(M::Q), lora(M::AttnGate)])?;
    let [q_raw, gate_raw] = qg.as_slice() else {
        return Err(Error::Internal("inkling2 q/gate adapt yields two outputs".into()));
    };
    let k_lin = crate::lora::linear_adapted(&layer.k_proj, &inputs[1], lora(M::K), mm)?;
    let v_lin = crate::lora::linear_adapted(&layer.v_proj, &inputs[2], lora(M::V), mm)?;
    let (k_conv, _next_k) = shortconv_mode(z_kv, &k_lin, &layer.k_conv, dyn_k.as_ref(), false)?;
    let (v_conv, _next_v) = shortconv_mode(z_kv, &v_lin, &layer.v_conv, dyn_v.as_ref(), false)?;

    let mut q32 = l2_clip_f32(
        &q_raw.try_reshape(&[b, t, c.num_heads, c.head_dim])?.try_astype(Dtype::F32)?,
        Some(&layer.q_clip),
        cfg.qk_clip,
    )?;
    let k32 = l2_clip_f32(
        &k_conv.try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?.try_astype(Dtype::F32)?,
        None,
        cfg.qk_clip,
    )?;
    let v32 = v_conv
        .try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?
        .try_astype(Dtype::F32)?
        .try_rms_norm(&ink.unit_hd, c.rms_norm_eps)?;
    let mut r32 = l2_clip_f32(
        &r_raw.try_reshape(&[b, t, c.num_heads, cfg.relative_length])?.try_astype(Dtype::F32)?,
        Some(&layer.rel_clip),
        cfg.relative_clip,
    )?;

    if !is_swa {
        q32 = q32.try_binary(tau, BinaryOp::Mul)?;
        r32 = r32.try_binary(tau, BinaryOp::Mul)?;
    }

    let q_heads = q32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let k_heads = k32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let v_heads = v32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;

    let r_heads = r32.try_transpose(&[0, 2, 1, 3])?; // [1, H, T, D_rel]
    let sinks = sink_raw
        .try_astype(Dtype::F32)?
        .try_reshape(&[b, t, c.num_heads])?
        .try_transpose(&[0, 2, 1])?
        .try_reshape(&[b, c.num_heads, t, 1])?;
    let rel_table = mm
        .matmul(&r_heads, &layer.rel_bias_padded.try_transpose(&[1, 0])?)?
        .try_binary(&sinks, BinaryOp::Sub)?;

    let (window, extent) = if is_swa {
        let w32 = u32::try_from(cfg.sliding_window).map_err(|_| Error::Unsupported("sliding_window exceeds u32".into()))?;
        (w32, cfg.sliding_window)
    } else {
        (0, cfg.relative_extent)
    };
    let attn_ctx = try_rel_sink_attention(&q_heads, &k_heads, &v_heads, &rel_table, t, 0, window, extent)?;

    let attn_flat = attn_ctx.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    let gate_sig = sigmoid_f32(&gate_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let gated_attn = attn_flat.try_binary(&gate_sig, BinaryOp::Mul)?;
    let o_in = crate::lora::scale_input(&gated_attn, lora(M::O))?;
    stats.push(Stat::Dense {
        names: vec![format!("blk.{ip}.attn_output.weight")],
        s2: col_sum2(&flat(&o_in)?)?,
        rows,
    });
    let o_lin = crate::lora::linear_adapted(&layer.o_proj, &gated_attn, lora(M::O), mm)?;
    let (attn_out, _next_ap) = shortconv_mode(z_d, &o_lin, &layer.attn_post_conv, None, false)?;

    // Block attention residual boundary vs intra-block residual.
    let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
        let nb = match cur_normed {
            Some(cn) => cn,
            None => norm_depth_block(&inp_sa, &ink.unit_d)?,
        };
        blocks.push(nb);
        attn_out
    } else {
        inp_sa.try_binary(&attn_out, BinaryOp::Add)?
    };

    // MoE FFN with depth mix, optional cross-pass controller `LOOP_CTRL_FFN = 3`, and post-conv.
    let ffn_normed = norm_depth_block(&ffn_inp, &ink.unit_d)?;
    let mut h_ffn = depth_mix_normed(blocks, &ffn_normed, dt, &layer.ffn_res_query, mm)?.try_reshape(&[b, t, d])?;
    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        let msg_ffn = msgs.try_slice(2, 3, 4)?.try_reshape(&[b, t, d])?;
        h_ffn = loop_control_tapped(&h_ffn, &msg_ffn, &ll.ctrls[3], &ink.unit_d, ip, "ffn", t, rows, mm, stats)?;
    }
    let h_ffn = layer.ffn_norm.forward(&h_ffn)?;
    let moe_out = moe_tapped(&layer.moe, &h_ffn, ip, [lora(M::Gate), lora(M::Up), lora(M::Down)], mm, stats)?;
    let (ffn_out, _next_fp) = shortconv_mode(z_d, &moe_out, &layer.ffn_post_conv, None, false)?;

    ffn_inp.try_binary(&ffn_out, BinaryOp::Add)
}

#[allow(clippy::too_many_arguments)]
fn loop_control_tapped(
    cur: &Array,
    message: &Array,
    ctrl: &Inkling2Controller,
    unit_d: &Array,
    ip: usize,
    nm: &str,
    t: usize,
    rows: i64,
    mm: MatmulImpl,
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    let dt = cur.dtype();
    let cn = cur.try_astype(Dtype::F32)?.try_rms_norm(unit_d, MIX_RMS_EPS)?;
    let mn = message.try_astype(Dtype::F32)?.try_rms_norm(unit_d, MIX_RMS_EPS)?;
    let gate_in = Array::try_concatenate(&[&cn, &mn], -1)?.try_astype(dt)?;
    let gate_in_k = gate_in.shape().last().copied().unwrap_or(0);
    stats.push(Stat::Dense {
        names: vec![format!("blk.{ip}.loop_{nm}_ctrl_down.weight")],
        s2: col_sum2(&gate_in.try_reshape(&[t, gate_in_k])?)?,
        rows,
    });
    let h_r = ctrl.down.forward_with(&gate_in, mm)?;
    let h_r_k = h_r.shape().last().copied().unwrap_or(0);
    stats.push(Stat::Dense {
        names: vec![
            format!("blk.{ip}.loop_{nm}_ctrl_gain.weight"),
            format!("blk.{ip}.loop_{nm}_ctrl_forget.weight"),
        ],
        s2: col_sum2(&h_r.try_reshape(&[t, h_r_k])?)?,
        rows,
    });
    let gf = ctrl.gain_forget.forward_with(&h_r, mm)?;
    let [gain_pre, forget_pre] = gf.as_slice() else {
        return Err(Error::Internal("gain_forget yields two outputs".into()));
    };
    let gain = tanh_f32(&gain_pre.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let forget = tanh_f32(&forget_pre.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let kept = cur.try_binary(&forget.try_binary(cur, BinaryOp::Mul)?, BinaryOp::Sub)?;
    kept.try_binary(&gain.try_binary(message, BinaryOp::Mul)?, BinaryOp::Add)
}

fn moe_tapped(
    moe: &Inkling2Moe,
    x: &Array,
    ip: usize,
    [gate_l, up_l, down_l]: [Option<&crate::lora::LoraLayer>; 3],
    mm: MatmulImpl,
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    if matches!(moe.gate_up, Experts::Offloaded(_)) || matches!(moe.down, Experts::Offloaded(_)) {
        return Err(Error::Unsupported(OFF_ERR.into()));
    }
    let d = x.shape().last().copied().unwrap_or(0);
    let n_tok = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[n_tok, d])?;
    let (dt, dev) = (h.dtype(), h.device());
    let num_experts = moe.gate_up.num_experts();

    let logits = moe.router.forward_with(&h.try_astype(Dtype::F32)?, mm)?;
    let probs = sigmoid_f32(&logits)?;
    let sel = match &moe.exp_probs_b {
        Some(b) => probs.try_binary(b, BinaryOp::Add)?,
        None => probs.clone(),
    };
    let idx = sel.try_top_k(moe.top_k)?;
    let w_raw = probs.try_gather_last(&idx)?;
    let w_sum = w_raw
        .try_sum(-1)?
        .try_reshape(&[n_tok, 1])?
        .try_binary(&Array::scalar(ROUTER_NORM_EPS, dev)?, BinaryOp::Add)?;
    let w = w_raw
        .try_binary(&w_sum, BinaryOp::Div)?
        .try_binary(&Array::scalar(moe.route_scale, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;

    let hb = h.try_reshape(&[n_tok, 1, d])?.try_broadcast_to(&[n_tok, moe.top_k, d])?;
    let idx_flat = idx.try_reshape(&[n_tok * moe.top_k])?;
    stats.push(Stat::Moe {
        names: vec![format!("blk.{ip}.ffn_gate_up_exps.weight")],
        s2: expert_sum2(&hb, &idx_flat, num_experts)?,
        idx: idx_flat.clone(),
        num_experts,
    });

    let gu = moe.gate_up.forward_with(&hb, &idx, mm)?;
    let im = moe.intermediate_size;
    let (gate, up) = if gate_l.is_none() && up_l.is_none() {
        (
            gu.try_slice(-1, 0, im)?.try_astype(Dtype::F32)?,
            gu.try_slice(-1, im, 2 * im)?.try_astype(Dtype::F32)?,
        )
    } else {
        let g0 = gu.try_slice(-1, 0, im)?;
        let u0 = gu.try_slice(-1, im, 2 * im)?;
        let adapted = crate::lora::adapt_gathered_all(vec![g0, u0], &hb, &idx, &[gate_l, up_l])?;
        let [ga, ua] = adapted.as_slice() else {
            return Err(Error::Internal("inkling2 expert gate_up yields two outputs".into()));
        };
        (ga.try_astype(Dtype::F32)?, ua.try_astype(Dtype::F32)?)
    };
    let act = situ_f32(&gate, &up, moe.situ_beta, moe.situ_linear_beta)?.try_astype(dt)?;
    let act_in = crate::lora::scale_input_gathered(&act, &idx, down_l)?;
    stats.push(Stat::Moe {
        names: vec![format!("blk.{ip}.ffn_down_exps.weight")],
        s2: expert_sum2(&act_in, &idx_flat, num_experts)?,
        idx: idx_flat,
        num_experts,
    });

    let y = if down_l.is_none() {
        moe.down.forward_with(&act_in, &idx, mm)?
    } else {
        let y0 = moe.down.forward_with(&act_in, &idx, mm)?;
        let [ya] = crate::lora::adapt_gathered_all(vec![y0], &act_in, &idx, &[down_l])?
            .try_into()
            .map_err(|_| Error::Internal("inkling2 expert down yields one output".into()))?;
        ya
    };
    let out = combine(&w, &y)?;
    out.try_reshape(x.shape())
}
