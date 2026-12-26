//! Inkling 2 / Inkling 2 Loop forward execution (`docs/FP_CONTRACT_INKLING2.md` §§2–6):
//! relative-position + dynamic-sink GQA attention, 48-slot KV + shortconv state updates,
//! prelude-reset looped core passes with cross-pass message controllers, and coda output mixing.

use super::{
    Inkling2AttnKind, Inkling2Config, Inkling2Extra, Inkling2Layer, Inkling2LoopLayer,
    depth_mix_normed, l2_clip_f32, loop_control, norm_depth_block, tau_table,
    try_fast_rel_sink_attention, try_rel_sink_attention,
};
use crate::kvcache::KvCache;
use crate::linear::sigmoid_f32;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Dtype, Error, Result};

struct SlotState<'a> {
    cache: Option<&'a KvCache>,
    new_kv: crate::kvcache::NewKv,
    new_conv: Vec<Option<Array>>,
    offset: usize,
    off32: u32,
}

struct AttnOut {
    ffn_inp: Array,
    cur_normed: Option<Array>,
    next_conv: Option<(Array, Array, Array)>,
}

#[allow(clippy::too_many_arguments)]
fn run_layer_attn(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    cfg: &Inkling2Config,
    layer: &Inkling2Layer,
    il: usize,
    ip: usize,
    b: usize,
    t: usize,
    d: usize,
    dt: Dtype,
    cur: Option<&Array>,
    pre_cur_normed: Option<&Array>,
    pre_mixed: Option<&Array>,
    blocks: &[Array],
    messages: Option<&Array>,
    loop_layer: Option<&Inkling2LoopLayer>,
    tau: &Array,
    state: Option<&mut SlotState<'_>>,
) -> Result<AttnOut> {
    let c = &model.config;
    let probe_exact = super::wsp_probe::is_active();
    let mm = if probe_exact { crate::MatmulImpl::Exact } else { model.effective_matmul() };
    let dev = model.device;
    let is_swa = cfg.is_swa[ip];
    let c_kv = c.num_kv_heads * c.head_dim;
    let k_hist = cfg.shortconv_l_cache - 1;
    let (offset, off32) = state.as_deref().map_or((0usize, 0u32), |s| (s.offset, s.off32));

    // Unpack or zero-init the 3 attention shortconv histories for logical slot `il`.
    let (past_k, past_v, past_ap) = match state
        .as_deref()
        .and_then(|s| s.cache.and_then(|ca| ca.inkling2_conv.get(il).and_then(Option::as_ref)))
    {
        Some(prev) => (
            prev.try_slice(2, 0, c_kv)?,
            prev.try_slice(2, c_kv, 2 * c_kv)?,
            prev.try_slice(2, 2 * c_kv, 2 * c_kv + d)?,
        ),
        None => {
            let z0 = Array::scalar(0.0, dev)?;
            let z_kv = z0.try_broadcast_to(&[b, k_hist, c_kv])?;
            let z_d = z0.try_broadcast_to(&[b, k_hist, d])?;
            (z_kv.clone(), z_kv, z_d)
        }
    };

    let mut cur_normed: Option<Array> = None;
    let mut inputs = match (&layer.attn_res_query, pre_mixed) {
        (None, _) => {
            let c_in = cur.ok_or_else(|| Error::Internal("run_layer_attn missing cur".into()))?;
            [c_in.clone(), c_in.clone(), c_in.clone()]
        }
        (Some(q_res), mixed_opt) => {
            let mixed = match mixed_opt {
                Some(m) => m.clone(),
                None => {
                    let cn = match pre_cur_normed {
                        Some(pre) => pre.clone(),
                        None => {
                            let c_in = cur.ok_or_else(|| Error::Internal("run_layer_attn missing cur".into()))?;
                            norm_depth_block(c_in, &ink.unit_d)?
                        }
                    };
                    let m = depth_mix_normed(blocks, &cn, dt, q_res, mm)?; // [B, T, 1 or 3, D]
                    cur_normed = Some(cn);
                    m
                }
            };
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
        for (j, inp) in inputs.iter_mut().enumerate() {
            let msg_j = msgs.try_slice(2, j, j + 1)?.try_reshape(&[b, t, d])?;
            *inp = loop_control(inp, &msg_j, &ll.ctrls[j], &ink.unit_d, mm)?;
        }
    }

    let (dyn_k, dyn_v) = match &layer.kind {
        Inkling2AttnKind::Swa { norm } => {
            if messages.is_some() {
                for inp in &mut inputs {
                    *inp = norm.forward(inp)?;
                }
            } else {
                let n0 = norm.forward(&inputs[0])?;
                inputs = [n0.clone(), n0.clone(), n0];
            }
            (None, None)
        }
        Inkling2AttnKind::Global { q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj } => {
            inputs[0] = q_norm.forward(&inputs[0])?;
            inputs[1] = k_norm.forward(&inputs[1])?;
            inputs[2] = v_norm.forward(&inputs[2])?;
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
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(ip, m);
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
    let fast_sc = !probe_exact && model.exec_mode == crate::ExecMode::Fast;
    let capture = state.as_deref().is_some_and(|s| s.cache.is_some_and(|ca| ca.capture_spec_steps));
    let (k_conv, next_k) = super::shortconv_capture(&past_k, &k_lin, &layer.k_conv, dyn_k.as_ref(), fast_sc, capture)?;
    let (v_conv, next_v) = super::shortconv_capture(&past_v, &v_lin, &layer.v_conv, dyn_v.as_ref(), fast_sc, capture)?;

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

    let r_heads = r32.try_transpose(&[0, 2, 1, 3])?; // [B, H, T, D_rel]
    let sinks = sink_raw.try_astype(Dtype::F32)?.try_reshape(&[b, t, c.num_heads])?.try_transpose(&[0, 2, 1])?.try_reshape(&[b, c.num_heads, t, 1])?;
    let rel_table = mm
        .matmul(&r_heads, &layer.rel_bias_padded.try_transpose(&[1, 0])?)?
        .try_binary(&sinks, BinaryOp::Sub)?; // [B, H, T, E_layer + 1]

    let (window, extent) = if is_swa {
        let w32 = u32::try_from(cfg.sliding_window).map_err(|_| Error::Unsupported("sliding_window exceeds u32".into()))?;
        (w32, cfg.sliding_window)
    } else {
        (0, cfg.relative_extent)
    };
    // Decode (t <= 4) takes the split-K rel-sink kernel; prefill (t >= 16) takes Flash prefill;
    // 5..15 keeps the differentiable exact prim (matching gpt_oss.rs).
    let use_fast_rel = !probe_exact && model.exec_mode == crate::ExecMode::Fast && (t <= 4 || t >= 16);
    let has_cache = state.as_deref().is_some_and(|s| s.cache.is_some());
    let attn_ctx = match state.and_then(|s| s.cache.map(|ca| (ca, &mut s.new_kv))) {
        None => {
            if use_fast_rel {
                try_fast_rel_sink_attention(&q_heads, &k_heads, &v_heads, &rel_table, t, off32, window, extent)?
            } else {
                try_rel_sink_attention(&q_heads, &k_heads, &v_heads, &rel_table, t, off32, window, extent)?
            }
        }
        Some((ca, new_kv)) => {
            let need = offset + t;
            use crate::kvcache::KvPlane;
            let planes = ca.append_kv_layer(il, &k_heads, &v_heads)?;
            let o = match &planes {
                (KvPlane::Sealed(k), KvPlane::Sealed(v)) => crate::kvcache::tq4::sealed::attend(
                    &q_heads, k, v, u32::try_from(il).map_err(|_| Error::Unsupported("KV source layer exceeds u32".into()))?, offset,
                    reference::ops::rsqrt(c.head_dim as f32), !probe_exact && model.exec_mode == crate::ExecMode::Fast, Some(&rel_table),
                )?,
                (KvPlane::Single(k), KvPlane::Single(v)) => {
                    let ring = ca.slot_layout(il).ring;
                    super::rel_attn::build_rel_sink_attention(
                        &q_heads, k, v, &rel_table, need, off32, window, extent,
                        use_fast_rel, if need > ring as usize { ring } else { 0 },
                    )?
                }
                _ => return Err(Error::Internal("Inkling 2 received an incompatible KV plane".into())),
            };
            new_kv[il] = Some(planes);
            o
        }
    };

    let attn_flat = attn_ctx.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    let gate_sig = sigmoid_f32(&gate_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let gated_attn = attn_flat.try_binary(&gate_sig, BinaryOp::Mul)?;
    if probe_exact {
        super::wsp_probe::tap_pre_o_proj(&gated_attn)?;
    }
    let o_lin = crate::lora::linear_adapted(&layer.o_proj, &gated_attn, lora(M::O), mm)?;
    let (attn_out, next_ap) = super::shortconv_capture(&past_ap, &o_lin, &layer.attn_post_conv, None, fast_sc, capture)?;

    // Block attention residual boundary vs intra-block residual (`inkling2.cpp:405-410`).
    let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
        attn_out
    } else {
        let c_in = cur.ok_or_else(|| Error::Internal("run_layer_attn missing cur for residual".into()))?;
        c_in.try_binary(&attn_out, BinaryOp::Add)?
    };
    if probe_exact {
        super::wsp_probe::tap_attn_contrast(&ffn_inp)?;
    }
    let next_conv = has_cache.then_some((next_k, next_v, next_ap));
    Ok(AttnOut { ffn_inp, cur_normed, next_conv })
}

#[allow(clippy::too_many_arguments)]
fn run_layer_ffn(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    cfg: &Inkling2Config,
    layer: &Inkling2Layer,
    il: usize,
    ip: usize,
    b: usize,
    t: usize,
    d: usize,
    dt: Dtype,
    ffn_inp: &Array,
    blocks: &[Array],
    messages: Option<&Array>,
    loop_layer: Option<&Inkling2LoopLayer>,
    state: Option<&SlotState<'_>>,
) -> Result<(Array, Option<Array>)> {
    let c = &model.config;
    let probe_exact = super::wsp_probe::is_active();
    let mm = if probe_exact { crate::MatmulImpl::Exact } else { model.effective_matmul() };
    let dev = model.device;
    let c_kv = c.num_kv_heads * c.head_dim;
    let k_hist = cfg.shortconv_l_cache - 1;
    let fast_sc = !probe_exact && model.exec_mode == crate::ExecMode::Fast;
    let has_cache = state.is_some_and(|s| s.cache.is_some());

    let past_fp = match state.and_then(|s| s.cache.and_then(|ca| ca.inkling2_conv.get(il).and_then(Option::as_ref))) {
        Some(prev) => prev.try_slice(2, 2 * c_kv + d, 2 * c_kv + 2 * d)?,
        None => Array::scalar(0.0, dev)?.try_broadcast_to(&[b, k_hist, d])?,
    };

    // MoE FFN with depth mix, optional cross-pass controller `LOOP_CTRL_FFN = 3`, and post-conv.
    use crate::lora::Module as M;
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(ip, m);
    let ffn_normed = norm_depth_block(ffn_inp, &ink.unit_d)?;
    let mut h_ffn = depth_mix_normed(blocks, &ffn_normed, dt, &layer.ffn_res_query, mm)?.try_reshape(&[b, t, d])?;
    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        let msg_ffn = msgs.try_slice(2, 3, 4)?.try_reshape(&[b, t, d])?;
        h_ffn = loop_control(&h_ffn, &msg_ffn, &ll.ctrls[3], &ink.unit_d, mm)?;
    }
    let _reap_ink = crate::prune::reap_collect::enter_inkling2_ffn(ip, cfg.loop_cfg.is_some(), &h_ffn);
    let h_ffn = layer.ffn_norm.forward(&h_ffn)?;
    let moe_out = layer.moe.forward_adapted_with(&h_ffn, [lora(M::Gate), lora(M::Up), lora(M::Down)], mm)?;
    let capture = state.is_some_and(|s| s.cache.is_some_and(|ca| ca.capture_spec_steps));
    let (ffn_out, next_fp) = super::shortconv_capture(&past_fp, &moe_out, &layer.ffn_post_conv, None, fast_sc, capture)?;
    if probe_exact {
        super::wsp_probe::tap_moe_contrast(&ffn_out)?;
    }
    let out = ffn_inp.try_binary(&ffn_out, BinaryOp::Add)?;
    Ok((out, has_cache.then_some(next_fp)))
}

#[allow(clippy::too_many_arguments)]
fn run_layer(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    cfg: &Inkling2Config,
    il: usize,
    ip: usize,
    cur: &Array,
    blocks: &mut Vec<Array>,
    messages: Option<&Array>,
    loop_layer_idx: Option<usize>,
    tau: &Array,
    state: &mut SlotState<'_>,
    ck: bool,
) -> Result<Array> {
    let &[b, t, d] = cur.shape() else {
        return Err(Error::Internal("run_layer expects [B, T, D]".into()));
    };
    let n_phys = ink.layers.len();
    let layer = ink.layers.get(ip).ok_or_else(|| {
        Error::Internal(format!("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {n_phys} physical layers"))
    })?;
    let loop_layer = loop_layer_idx.and_then(|idx| ink.loop_layers.get(idx));
    let dt = cur.dtype();

    if ck {
        let is_block_boundary = ip.is_multiple_of(cfg.attn_res_block_size);
        let nb = if is_block_boundary {
            Some(norm_depth_block(cur, &ink.unit_d)?)
        } else {
            None
        };
        let has_attn_res = layer.attn_res_query.is_some();
        // When `messages.is_some()` at a block boundary (e.g. pass > 0 `ip == core_start` where
        // `cur` and `blocks` were reset to `prelude`/`prelude_blocks`), `depth_mix_normed` does
        // not depend on `messages`, so in unchunked DFS it finishes BEFORE `messages` (previous
        // passes). Isolating `pre_mixed` in its own 0-leaf `"attn_res"` chunk before the Attn
        // chunk preserves the exact 0-ULP reverse-DFS consumer order on multi-block `prelude_blocks`.
        let pre_mixed = if let (Some(q_res), Some(nb_arr)) = (&layer.attn_res_query, &nb)
            && messages.is_some()
        {
            let pm = depth_mix_normed(blocks, nb_arr, dt, q_res, model.effective_matmul())?;
            let mut ar_inputs = Vec::with_capacity(blocks.len() + 1);
            ar_inputs.extend(blocks.iter().cloned());
            let n_blks = ar_inputs.len();
            ar_inputs.push(nb_arr.clone());
            crate::checkpoint::register_inkling2_chunk(model, "attn_res", ip, ar_inputs, &pm, move |snap, p| {
                let ink_c = snap
                    .inkling2
                    .as_deref()
                    .ok_or_else(|| Error::Internal("checkpoint replay lost Inkling 2 extra".into()))?;
                let n = ink_c.layers.len();
                let layer_c = ink_c.layers.get(ip).ok_or_else(|| {
                    Error::Internal(format!("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {n} physical layers"))
                })?;
                let q_c = layer_c
                    .attn_res_query
                    .as_ref()
                    .ok_or_else(|| Error::Internal("checkpoint replay lost attn_res_query".into()))?;
                depth_mix_normed(&p[..n_blks], &p[n_blks], dt, q_c, snap.effective_matmul())
            })?;
            Some(pm)
        } else {
            None
        };
        let use_cur_in_attn = !is_block_boundary || !has_attn_res;
        let use_pre_normed_in_attn = is_block_boundary && has_attn_res && pre_mixed.is_none();
        let use_blocks_in_attn = has_attn_res && pre_mixed.is_none();

        let ffn_inp = run_layer_attn(
            model, ink, cfg, layer, il, ip, b, t, d, dt,
            use_cur_in_attn.then_some(cur),
            if use_pre_normed_in_attn { nb.as_ref() } else { None },
            pre_mixed.as_ref(),
            if use_blocks_in_attn { blocks } else { &[] },
            messages, loop_layer, tau, None,
        )?.ffn_inp;

        let mut attn_inputs = Vec::new();
        let cur_idx = if use_cur_in_attn {
            let idx = attn_inputs.len();
            attn_inputs.push(cur.clone());
            Some(idx)
        } else {
            None
        };
        let pre_idx = if use_pre_normed_in_attn {
            nb.as_ref().map(|nb_arr| {
                let idx = attn_inputs.len();
                attn_inputs.push(nb_arr.clone());
                idx
            })
        } else {
            None
        };
        let pm_idx = pre_mixed.as_ref().map(|pm| {
            let idx = attn_inputs.len();
            attn_inputs.push(pm.clone());
            idx
        });
        let blocks_lo = attn_inputs.len();
        let blocks_hi = if use_blocks_in_attn {
            attn_inputs.extend(blocks.iter().cloned());
            attn_inputs.len()
        } else {
            blocks_lo
        };
        let msg_idx = messages.map(|m| {
            let idx = attn_inputs.len();
            attn_inputs.push(m.clone());
            idx
        });
        if let Some(ad) = model.adapter.as_ref() {
            attn_inputs.extend(ad.inkling2_sublayer_leaves(ip, false));
        }

        let tau_c = tau.clone();
        crate::checkpoint::register_inkling2_chunk(model, "attn", ip, attn_inputs, &ffn_inp, move |snap, p| {
            let ink_c = snap
                .inkling2
                .as_deref()
                .ok_or_else(|| Error::Internal("checkpoint replay lost Inkling 2 extra".into()))?;
            let n = ink_c.layers.len();
            let layer_c = ink_c.layers.get(ip).ok_or_else(|| {
                Error::Internal(format!("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {n} physical layers"))
            })?;
            let ll_c = loop_layer_idx.and_then(|idx| ink_c.loop_layers.get(idx));
            let cur_p = cur_idx.map(|i| &p[i]);
            let pre_p = pre_idx.map(|i| &p[i]);
            let pm_p = pm_idx.map(|i| &p[i]);
            let blks_p = &p[blocks_lo..blocks_hi];
            let msg_p = msg_idx.map(|i| &p[i]);
            let out = run_layer_attn(
                snap, ink_c, &ink_c.config, layer_c, il, ip, b, t, d, dt, cur_p, pre_p, pm_p, blks_p, msg_p, ll_c,
                &tau_c, None,
            )?
            .ffn_inp;
            Ok(out)
        })?;

        if let Some(nb_arr) = nb {
            blocks.push(nb_arr);
        }

        let (cur_next, _) = run_layer_ffn(
            model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, blocks, messages, loop_layer, None,
        )?;

        let mut ffn_inputs = Vec::new();
        ffn_inputs.push(ffn_inp.clone());
        let ffn_blocks_lo = ffn_inputs.len();
        ffn_inputs.extend(blocks.iter().cloned());
        let ffn_blocks_hi = ffn_inputs.len();
        let ffn_msg_idx = messages.map(|m| {
            let idx = ffn_inputs.len();
            ffn_inputs.push(m.clone());
            idx
        });
        if let Some(ad) = model.adapter.as_ref() {
            ffn_inputs.extend(ad.inkling2_sublayer_leaves(ip, true));
        }

        crate::checkpoint::register_inkling2_chunk(model, "ffn", ip, ffn_inputs, &cur_next, move |snap, p| {
            let ink_c = snap
                .inkling2
                .as_deref()
                .ok_or_else(|| Error::Internal("checkpoint replay lost Inkling 2 extra".into()))?;
            let n = ink_c.layers.len();
            let layer_c = ink_c.layers.get(ip).ok_or_else(|| {
                Error::Internal(format!("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {n} physical layers"))
            })?;
            let ll_c = loop_layer_idx.and_then(|idx| ink_c.loop_layers.get(idx));
            let blks_p = &p[ffn_blocks_lo..ffn_blocks_hi];
            let msg_p = ffn_msg_idx.map(|i| &p[i]);
            let (out, _) = run_layer_ffn(
                snap, ink_c, &ink_c.config, layer_c, il, ip, b, t, d, dt, &p[0], blks_p, msg_p, ll_c, None,
            )?;
            Ok(out)
        })?;

        return Ok(cur_next);
    }

    let _wsp_slot = super::wsp_probe::enter_slot(il, ip);
    let AttnOut { ffn_inp, cur_normed, next_conv: next_conv_attn } = run_layer_attn(
        model, ink, cfg, layer, il, ip, b, t, d, dt,
        Some(cur), None, None, blocks, messages, loop_layer, tau, Some(state),
    )?;
    if ip.is_multiple_of(cfg.attn_res_block_size) {
        let nb = match cur_normed {
            Some(cn) => cn,
            None => norm_depth_block(cur, &ink.unit_d)?,
        };
        blocks.push(nb);
    }
    let (out, next_fp) = run_layer_ffn(
        model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, blocks, messages, loop_layer, Some(state),
    )?;
    if let (Some((next_k, next_v, next_ap)), Some(next_fp)) = (next_conv_attn, next_fp) {
        state.new_conv[il] = Some(Array::try_concatenate(&[&next_k, &next_v, &next_ap, &next_fp], 2)?);
    }
    Ok(out)
}

/// Run the Inkling 2 / Inkling 2 Loop decoder up to the pre-`output_norm` hidden state (`[b*T, D]`).
pub fn forward_hidden(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
) -> Result<Array> {
    forward_hidden_inner(model, ink, tokens, b, cache, None).map(|(out, _)| out)
}

/// Cacheless training forward returning `(main_hidden, aux_hidden)` (`[b*T, D]` each), where
/// `aux_hidden` routes pass `aux_pass` (`1..=num_passes - 1`) through the coda using the exact
/// truncated depth-slot rule of [`super::depth_probe`] (zero future-pass leakage; compatible with
/// `--grad-checkpoint` / `--low-mem` fork-add backward).
pub(crate) fn forward_hidden_with_aux(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    tokens: &[u32],
    b: usize,
    aux_pass: usize,
) -> Result<(Array, Array)> {
    let Some(lp) = &ink.config.loop_cfg else {
        return Err(Error::InvalidArgument("auxiliary loop exit requires a looped Inkling 2 model".into()));
    };
    if aux_pass == 0 || aux_pass >= lp.num_passes {
        return Err(Error::InvalidArgument(format!(
            "auxiliary loop exit pass {aux_pass} out of range 1..={}",
            lp.num_passes.saturating_sub(1)
        )));
    }
    let (main_out, aux_opt) = forward_hidden_inner(model, ink, tokens, b, None, Some(aux_pass))?;
    let aux_out = aux_opt.ok_or_else(|| Error::Internal("missing auxiliary loop exit output".into()))?;
    Ok((main_out, aux_out))
}

fn forward_hidden_inner(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    aux_pass: Option<usize>,
) -> Result<(Array, Option<Array>)> {
    let c = &model.config;
    let cfg = &ink.config;
    let probe_exact = super::wsp_probe::is_active();
    if probe_exact && cache.is_some() {
        return Err(Error::InvalidArgument("inkling2 WSP probe is cacheless".into()));
    }
    let top_mm = if probe_exact { crate::MatmulImpl::Exact } else { model.effective_matmul() };
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual-stream steering is not yet supported on Inkling 2 looped models".into()));
    }
    if cache.as_deref().is_some_and(|ca| ca.poisoned) {
        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
    }
    if cache.as_deref().is_some_and(|ca| ca.config().window.is_some() || ca.config().quant.is_some_and(|q| !q.is_sealed())) {
        return Err(Error::Unsupported("Inkling 2 relative-sink attention does not support --kv-window or --kv-quant cache overrides".into()));
    }
    if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= cfg.vocab_size_unpadded) {
        return Err(Error::InvalidArgument(format!(
            "token id {bad} >= unpadded vocabulary size {}",
            cfg.vocab_size_unpadded
        )));
    }
    let t = tokens.len() / b;
    let n_slots = cfg.cache_slots();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let dev = model.device;
    let tau = tau_table(off32, t, cfg.log_scale_floor, cfg.log_scale_alpha, dev)?;

    let mut cur = ink.tok_norm.forward(&model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?)?;
    let mut blocks: Vec<Array> = Vec::new();
    let mut state = SlotState {
        cache: cache.as_deref(),
        new_kv: (0..n_slots).map(|_| None).collect(),
        new_conv: (0..n_slots).map(|_| None).collect(),
        offset,
        off32,
    };

    let ck = cache.is_none()
        && !probe_exact
        && !crate::prune::reap_collect::is_active()
        && crate::checkpoint::enabled(model);
    let n_phys = ink.layers.len();
    let mut aux_capture: Option<(Array, Vec<Array>)> = None;
    let coda_start = match &cfg.loop_cfg {
        None => {
            for ip in 0..n_phys {
                cur = run_layer(model, ink, cfg, ip, ip, &cur, &mut blocks, None, None, &tau, &mut state, ck)?;
            }
            n_phys
        }
        Some(lp) => {
            for ip in 0..lp.core_start {
                cur = run_layer(model, ink, cfg, ip, ip, &cur, &mut blocks, None, None, &tau, &mut state, ck)?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            let core_len = lp.core_end - lp.core_start;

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
                    let il = if pass == 0 { ip } else { n_phys + (pass - 1) * core_len + (ip - lp.core_start) };
                    if let Some((bank, bank_out_normed, bank_dt)) = &prev_bank {
                        let ll_idx = ip - lp.core_start;
                        let ll = &ink.loop_layers[ll_idx];
                        let msgs = depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, top_mm)?;
                        if ck {
                            let mut msg_inputs = Vec::with_capacity(bank.len() + 1);
                            msg_inputs.extend(bank.iter().cloned());
                            let n_bank = msg_inputs.len();
                            msg_inputs.push(bank_out_normed.clone());
                            let b_dt = *bank_dt;
                            crate::checkpoint::register_inkling2_chunk(model, "msgs", ip, msg_inputs, &msgs, move |snap, p| {
                                let ink_c = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("checkpoint replay lost Inkling 2 extra".into()))?;
                                let ll_c = ink_c.loop_layers.get(ll_idx).ok_or_else(|| {
                                    Error::Internal(format!("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {} physical layers", ink_c.layers.len()))
                                })?;
                                depth_mix_normed(&p[..n_bank], &p[n_bank], b_dt, &ll_c.msg_query, snap.effective_matmul())
                            })?;
                        }
                        cur = run_layer(model, ink, cfg, il, ip, &cur, &mut blocks, Some(&msgs), Some(ll_idx), &tau, &mut state, ck)?;
                    } else {
                        cur = run_layer(model, ink, cfg, il, ip, &cur, &mut blocks, None, None, &tau, &mut state, ck)?;
                    }
                }
                if aux_pass == Some(pass + 1) {
                    aux_capture = Some((cur.clone(), blocks.clone()));
                }
            }
            lp.core_end
        }
    };
    let out = run_coda_and_output_mix_in(model, ink, coda_start, cur, blocks, &tau, &mut state, ck, top_mm, b, t)?;
    let aux_out = if let (Some(k), Some((aux_cur, aux_blocks))) = (aux_pass, aux_capture) {
        let k32 = u32::try_from(k).map_err(|_| Error::Unsupported("loop pass exceeds u32".into()))?;
        let _aux_guard = crate::lora::dropout_pass_guard(k32);
        let mut aux_state = SlotState { cache: None, new_kv: Vec::new(), new_conv: Vec::new(), offset: 0, off32: 0 };
        Some(run_coda_and_output_mix_in(model, ink, coda_start, aux_cur, aux_blocks, &tau, &mut aux_state, ck, top_mm, b, t)?)
    } else {
        None
    };
    let SlotState { new_kv, new_conv, .. } = state;
    if let Some(ca) = cache {
        if ca.capture_spec_steps {
            ca.commit_inkling2_speculative(new_kv, new_conv, t, cfg.shortconv_l_cache - 1)?;
        } else {
            ca.commit_inkling2(new_kv, new_conv, t);
        }
    }
    Ok((out, aux_out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_layer_cacheless(model: &LlamaModel, ink: &Inkling2Extra, il: usize, ip: usize, cur: &Array, blocks: &mut Vec<Array>, messages: Option<&Array>, loop_layer_idx: Option<usize>, tau: &Array) -> Result<Array> {
    let mut s = SlotState { cache: None, new_kv: Vec::new(), new_conv: Vec::new(), offset: 0, off32: 0 };
    run_layer(model, ink, &ink.config, il, ip, cur, blocks, messages, loop_layer_idx, tau, &mut s, false)
}
#[allow(clippy::too_many_arguments)]
fn run_coda_and_output_mix_in(model: &LlamaModel, ink: &Inkling2Extra, coda_start: usize, mut cur: Array, mut blocks: Vec<Array>, tau: &Array, state: &mut SlotState<'_>, ck: bool, top_mm: crate::MatmulImpl, b: usize, t: usize) -> Result<Array> {
    for ip in coda_start..ink.layers.len() { cur = run_layer(model, ink, &ink.config, ip, ip, &cur, &mut blocks, None, None, tau, state, ck)?; }
    let out_normed = norm_depth_block(&cur, &ink.unit_d)?;
    depth_mix_normed(&blocks, &out_normed, cur.dtype(), &ink.output_res_query, top_mm)?.try_reshape(&[b * t, model.config.hidden_size])
}
/// Shared cacheless coda (`coda_start..N_phys`) + `output_res_query` depth mix + `[b*T, D]` reshape.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_coda_and_output_mix(model: &LlamaModel, ink: &Inkling2Extra, coda_start: usize, cur: Array, blocks: Vec<Array>, tau: &Array, top_mm: crate::MatmulImpl, b: usize, t: usize) -> Result<Array> {
    let mut s = SlotState { cache: None, new_kv: Vec::new(), new_conv: Vec::new(), offset: 0, off32: 0 };
    run_coda_and_output_mix_in(model, ink, coda_start, cur, blocks, tau, &mut s, false, top_mm, b, t)
}

#[cfg(test)]
#[path = "forward_tests.rs"]
mod tests;
