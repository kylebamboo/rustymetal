//! Exact-tier (`ExecMode::Exact`) per-architecture forward and MLP weight-slicing helpers for
//! `prune width-ridge`.

use super::reap::TokenWeight;
use super::width_ridge::non_finite_err;
use crate::gemma4::{Gemma4Extra, geglu, post_attn_norms};
use crate::linear::sigmoid_f32;
use crate::llama4::scaled_tables_with_freqs;
use crate::nemotron_h::{NemotronHExtra, NhMixer, relu_sq};
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Mlp, Projections, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ActKind {
    Swiglu,
    Geglu,
    ReluSq,
}

pub(super) fn check_f32_slice_finite(
    vals: &[f32],
    stage: &str,
    layer: usize,
    tensor: &str,
) -> Result<()> {
    if let Some(&bad) = vals.iter().find(|v| !v.is_finite()) {
        return Err(non_finite_err(f64::from(bad), stage, layer, tensor));
    }
    Ok(())
}

pub(super) fn store_bf16_checked(
    arr: &Array,
    dst: &mut [u16],
    scratch_f32: &mut Vec<f32>,
    scratch_u16: &mut Vec<u16>,
    stage: &str,
    layer: usize,
    tensor: &str,
) -> Result<()> {
    arr.read_f32_with_scratch(scratch_f32, scratch_u16)?;
    if scratch_f32.len() != dst.len() {
        return Err(Error::Internal(format!(
            "width-ridge: H_l chunk length mismatch ({} vs {})",
            scratch_f32.len(),
            dst.len()
        )));
    }
    check_f32_slice_finite(scratch_f32, stage, layer, tensor)?;
    for (slot, &v) in dst.iter_mut().zip(scratch_f32.iter()) {
        *slot = Dtype::BF16.store(v) as u16;
    }
    Ok(())
}

pub(super) fn load_h_chunk(
    h_bf16: &[u16],
    b_len: usize,
    d_model: usize,
    act_dt: Dtype,
    dev: Device,
) -> Result<Array> {
    Array::from_bits16(h_bf16, &[1, b_len, d_model], Dtype::BF16, dev)?.try_astype(act_dt)
}

pub(super) fn embed_initial_chunk(model: &LlamaModel, tokens: &[u32]) -> Result<Array> {
    let dev = model.device;
    let d = model.config.hidden_size;
    let t = tokens.len();
    if model.gemma4.is_some() {
        let emb = model.embed.forward(tokens, dev)?.try_reshape(&[t, d])?;
        let dt = emb.dtype();
        let sqrt_d = reference::ops::sqrt(d as f32);
        return emb
            .try_astype(Dtype::F32)?
            .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
            .try_astype(dt);
    }
    if model.muse.is_some() {
        let emb = model.embed.forward(tokens, dev)?.try_reshape(&[t, d])?;
        let dt = emb.dtype();
        let unit = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[d])?;
        return emb.try_rms_norm(&unit, model.config.rms_norm_eps);
    }
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[t, d])?;
    if model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some()) {
        x = x.try_astype(Dtype::F32)?;
    }
    Ok(x)
}

pub(super) fn dense_linear_array(
    lin: &Linear,
    layer: usize,
    label: &str,
) -> Result<(Array, Option<Array>)> {
    match lin {
        Linear::Dense { w, bias } => Ok((w.clone(), bias.clone())),
        _ => Err(Error::Unsupported(format!(
            "width-ridge: dense MLP {label} at layer {layer} is quantised; prune BF16/F16/F32 before quantizing"
        ))),
    }
}

pub(super) fn verify_mlp_weights_finite(
    mlp_kind: ActKind,
    mlp: Option<&Mlp>,
    nh_up_down: Option<(&Linear, &Linear)>,
    layer: usize,
    down_name: &str,
    scratch_f32: &mut Vec<f32>,
    scratch_u16: &mut Vec<u16>,
) -> Result<(Vec<f32>, Dtype)> {
    let check_arr = |a: &Array, lbl: &str, sf: &mut Vec<f32>, su: &mut Vec<u16>| -> Result<()> {
        a.read_f32_with_scratch(sf, su)?;
        check_f32_slice_finite(sf, "weight_load", layer, lbl)
    };
    let down_lin = if mlp_kind == ActKind::ReluSq {
        let (up, down) =
            nh_up_down.ok_or_else(|| Error::Internal("missing NhMixer::Mlp".into()))?;
        let (uw, ub) = dense_linear_array(up, layer, "up")?;
        check_arr(&uw, "ffn_up.weight", scratch_f32, scratch_u16)?;
        if let Some(b) = &ub {
            check_arr(b, "ffn_up.bias", scratch_f32, scratch_u16)?;
        }
        down
    } else {
        let m = mlp.ok_or_else(|| Error::Internal("missing Mlp".into()))?;
        match &m.gate_up {
            Projections::Fused { layer: l, .. } => {
                let (w, b) = dense_linear_array(l, layer, "gate_up")?;
                check_arr(&w, "gate_up_proj.weight", scratch_f32, scratch_u16)?;
                if let Some(bi) = &b {
                    check_arr(bi, "gate_up_proj.bias", scratch_f32, scratch_u16)?;
                }
            }
            Projections::Separate(parts) => {
                for (pi, p) in parts.iter().enumerate() {
                    let (w, b) = dense_linear_array(p, layer, "gate/up")?;
                    let nm = if pi == 0 { "gate_proj.weight" } else { "up_proj.weight" };
                    check_arr(&w, nm, scratch_f32, scratch_u16)?;
                    if let Some(bi) = &b {
                        check_arr(bi, "gate_up.bias", scratch_f32, scratch_u16)?;
                    }
                }
            }
            Projections::Grouped { .. } => {
                return Err(Error::Unsupported(
                    "width-ridge: grouped quantised gate_up projections".into(),
                ));
            }
        }
        &m.down
    };
    let (dw, db) = dense_linear_array(down_lin, layer, "down")?;
    if let Some(bi) = &db {
        check_arr(bi, "down_proj.bias", scratch_f32, scratch_u16)?;
    }
    let mut down_f32 = Vec::new();
    dw.read_f32_with_scratch(&mut down_f32, scratch_u16)?;
    check_f32_slice_finite(&down_f32, "down_weight", layer, down_name)?;
    Ok((down_f32, dw.dtype()))
}

pub(super) fn slice_linear_rows(lin: &Linear, idx: &Array) -> Result<Linear> {
    let Linear::Dense { w, bias } = lin else {
        return Err(Error::Unsupported("width-ridge: expected dense Linear".into()));
    };
    let ws = w.try_take_rows(idx)?;
    let bs = match bias {
        Some(b) => {
            let b2 =
                b.try_reshape(&[b.size(), 1])?.try_take_rows(idx)?.try_reshape(&[idx.size()])?;
            Some(b2)
        }
        None => None,
    };
    crate::eval(&[&ws].into_iter().chain(bs.iter()).collect::<Vec<_>>())?;
    Ok(Linear::Dense { w: ws, bias: bs })
}

pub(super) fn build_pruned_mlp(
    mlp: &Mlp,
    keep_s_u32: &[u32],
    down_new_arr: Array,
    down_bias_override: Option<Array>,
    dev: Device,
) -> Result<Mlp> {
    let idx = Array::from_indices(keep_s_u32, &[keep_s_u32.len()], dev)?;
    let gate_up = match &mlp.gate_up {
        Projections::Separate(parts) => {
            let [g, u] = parts.as_slice() else {
                return Err(Error::Internal("expected 2 separate gate/up parts".into()));
            };
            Projections::Separate(vec![slice_linear_rows(g, &idx)?, slice_linear_rows(u, &idx)?])
        }
        Projections::Fused { layer, sizes } => {
            let [d_ff, d_ff2] = sizes.as_slice() else {
                return Err(Error::Internal("expected 2 fused gate/up sizes".into()));
            };
            if d_ff != d_ff2 {
                return Err(Error::Internal("unequal fused gate/up sizes".into()));
            }
            let mut fused_idx = Vec::with_capacity(2 * keep_s_u32.len());
            fused_idx.extend_from_slice(keep_s_u32);
            let off = u32::try_from(*d_ff)
                .map_err(|_| Error::InvalidArgument("d_ff u32 overflow".into()))?;
            fused_idx.extend(keep_s_u32.iter().map(|&k| k + off));
            let f_idx = Array::from_indices(&fused_idx, &[fused_idx.len()], dev)?;
            let sliced = slice_linear_rows(layer, &f_idx)?;
            let k = keep_s_u32.len();
            Projections::Fused { layer: sliced, sizes: vec![k, k] }
        }
        Projections::Grouped { .. } => {
            return Err(Error::Unsupported("width-ridge: grouped quantised gate_up".into()));
        }
    };
    let (_, orig_down_bias) = dense_linear_array(&mlp.down, 0, "down")?;
    let down_bias = down_bias_override.or(orig_down_bias);
    Ok(Mlp { gate_up, down: Linear::Dense { w: down_new_arr, bias: down_bias } })
}

pub(super) fn eval_dense_z_and_weighted(
    act_kind: ActKind,
    mlp: Option<&Mlp>,
    nh_up_down: Option<(&Linear, &Linear)>,
    h_mlp_2d: &Array,
    token_weight: TokenWeight,
) -> Result<(Array, Option<Array>, Option<Array>)> {
    let mm = MatmulImpl::Exact;
    let (z_act, down_lin) = match act_kind {
        ActKind::Swiglu => {
            let m = mlp.ok_or_else(|| Error::Internal("missing SwiGLU Mlp".into()))?;
            let gu = m.gate_up.forward_with(h_mlp_2d, mm)?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields 2 outputs".into()));
            };
            (Array::try_swiglu(g, u)?, &m.down)
        }
        ActKind::Geglu => {
            let m = mlp.ok_or_else(|| Error::Internal("missing GeGLU Mlp".into()))?;
            let gu = m.gate_up.forward_with(h_mlp_2d, mm)?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields 2 outputs".into()));
            };
            (geglu(g, u)?, &m.down)
        }
        ActKind::ReluSq => {
            let (up, down) =
                nh_up_down.ok_or_else(|| Error::Internal("missing ReluSq Mlp".into()))?;
            (relu_sq(&up.forward_with(h_mlp_2d, mm)?)?, down)
        }
    };
    let z_f32 = z_act.try_astype(Dtype::F32)?;
    if token_weight == TokenWeight::None {
        return Ok((z_f32, None, None));
    }
    let dev = z_f32.device();
    let y_t = down_lin.forward_with(&z_act, mm)?.try_astype(Dtype::F32)?;
    let rms = y_t.try_binary(&y_t, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?.try_sqrt()?;
    let denom = rms.try_binary(&Array::scalar(1e-6_f32, dev)?, BinaryOp::Add)?;
    let scale = Array::scalar(1.0_f32, dev)?.try_binary(&denom, BinaryOp::Div)?;
    let z_w = z_f32.try_binary(&scale, BinaryOp::Mul)?;
    Ok((z_w, Some(y_t), Some(scale)))
}

pub(super) fn generic_mixer_u(model: &LlamaModel, layer_idx: usize, x: &Array) -> Result<Array> {
    let c = &model.config;
    let layer = &model.layers[layer_idx];
    let dev = model.device;
    let (b, t) = (x.shape()[0], x.shape()[1]);
    let mm = MatmulImpl::Exact;
    let h = layer.input_norm.forward(x)?;

    if let Some(mu) = &model.muse {
        let ml = &mu.layers[layer_idx];
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Muse layer has non-attention mixer".into()));
        };
        let qkv_raw = a.qkv.forward_with(&h, mm)?;
        let (yq, yk, yv, g_raw) = if qkv_raw.len() == 4 {
            (qkv_raw[0].clone(), qkv_raw[1].clone(), qkv_raw[2].clone(), qkv_raw[3].clone())
        } else {
            let ag = ml
                .attn_gate
                .as_ref()
                .ok_or_else(|| Error::Internal("Muse attn_gate missing".into()))?;
            (qkv_raw[0].clone(), qkv_raw[1].clone(), qkv_raw[2].clone(), ag.forward_with(&h, mm)?)
        };
        let heads = |y: &Array, nh: usize, nm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[b, t, nh, c.head_dim])?;
            let y = match nm {
                Some(n) => n.forward(&y)?,
                None => y,
            };
            y.try_transpose(&[0, 2, 1, 3])
        };
        let mut q = heads(&yq, c.num_heads, &a.q_norm)?;
        let mut k = heads(&yk, c.num_kv_heads, &a.k_norm)?;
        let v = heads(&yv, c.num_kv_heads, &None)?;
        let is_swa = mu.config.is_swa[layer_idx];
        let window = if is_swa {
            u32::try_from(mu.config.sliding_window)
                .map_err(|_| Error::Unsupported("sliding_window > u32".into()))?
        } else {
            0
        };
        if is_swa {
            let (cos, sin) = crate::rope::scaled_tables(
                0,
                t,
                c.head_dim,
                mu.config.rope_freq_base_swa,
                &c.rope_scaling,
                t as u64,
                dev,
            )?;
            q = q.try_rope(&cos, &sin, true)?;
            k = k.try_rope(&cos, &sin, true)?;
        }
        let scale = 1.0_f32 / reference::ops::sqrt(c.head_dim as f32);
        let o =
            AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window })?;
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
        let gate = sigmoid_f32(&g_raw.try_astype(Dtype::F32)?)?.try_astype(x.dtype())?;
        let yo = a.o.forward_with(&o.try_binary(&gate, BinaryOp::Mul)?, mm)?;
        return x.try_binary(&ml.post_attn_norm.forward(&yo)?, BinaryOp::Add);
    }

    match &layer.mixer {
        Mixer::Linear(la) => {
            let (y, _) = la.forward_adapted_with(&h, None, &[None; 5], mm)?;
            x.try_binary(&y, BinaryOp::Add)
        }
        Mixer::Attention(a) => {
            let rotary = c.hybrid.as_ref().map_or(c.head_dim, |hy| hy.rotary_dim);
            let (cos, sin) = crate::rope::scaled_tables(
                0,
                t,
                rotary,
                c.rope_theta,
                &c.rope_scaling,
                t as u64,
                dev,
            )?;
            let scale = 1.0_f32 / reference::ops::sqrt(c.head_dim as f32);
            let mask = AttnMask::Causal { offset: 0, window: model.swa_window()? };
            let q_temp =
                crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
            let qkv = a.qkv.forward_with(&h, mm)?;
            let [yq_raw, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("qkv yields 3 outputs".into()));
            };
            let (yq, gate) = if a.output_gate {
                let qg = yq_raw.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                let g = qg
                    .try_slice(-1, c.head_dim, 2 * c.head_dim)?
                    .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                (qg.try_slice(-1, 0, c.head_dim)?, Some(g))
            } else {
                (yq_raw.clone(), None)
            };
            let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                let y = y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
                match norm {
                    Some(nm) => nm.forward(&y),
                    None => Ok(y),
                }
            };
            let mut q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
            if let Some(ts) = &q_temp {
                q = q.try_binary(ts, BinaryOp::Mul)?;
            }
            let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
            let v = heads(yv, c.num_kv_heads, &None)?;
            let mut o = AttnImpl::Exact
                .attend(&q, &k, &v, scale, mask)?
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            if let Some(g) = &gate {
                let sg = sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?;
                o = o.try_binary(&sg, BinaryOp::Mul)?;
            }
            let yo = a.o.forward_with(&o, mm)?;
            x.try_binary(&yo, BinaryOp::Add)
        }
    }
}

pub(super) type Gemma4MixerOut = (Array, Array, Option<(Array, Array)>);

pub(super) fn gemma4_mixer_u_and_hmlp(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    layer_idx: usize,
    x: &Array,
) -> Result<Gemma4MixerOut> {
    let c = &model.config;
    let layer = &model.layers[layer_idx];
    let gl = &g4.layers[layer_idx];
    let dev = model.device;
    let (b, t, dt) = (x.shape()[0], x.shape()[1], x.dtype());
    let mm = MatmulImpl::Exact;
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
    };
    let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
    let h_in = layer.input_norm.forward(x)?;
    let (yq, yk, yv) = if gl.has_v_proj {
        let qkv = a.qkv.forward_with(&h_in, mm)?;
        (qkv[0].clone(), qkv[1].clone(), qkv[2].clone())
    } else {
        let qk = a.qkv.forward_with(&h_in, mm)?;
        (qk[0].clone(), qk[1].clone(), qk[1].clone())
    };
    let q_norm =
        a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
    let k_norm =
        a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
    let mut q =
        q_norm.forward(&yq.try_reshape(&[b, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
    let mut k =
        k_norm.forward(&yk.try_reshape(&[b, t, hkv, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
    let unit_v = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[hd])?;
    let v = yv
        .try_reshape(&[b, t, hkv, hd])?
        .try_rms_norm(&unit_v, c.rms_norm_eps)?
        .try_transpose(&[0, 2, 1, 3])?;
    let is_swa = g4.config.is_swa[layer_idx];
    let (cos, sin) = if is_swa {
        crate::rope::scaled_tables(
            0,
            t,
            g4.config.head_dim_swa,
            g4.config.rope_freq_base_swa,
            &c.rope_scaling,
            t as u64,
            dev,
        )?
    } else {
        scaled_tables_with_freqs(
            0,
            t,
            g4.config.head_dim_global,
            g4.config.rope_freq_base_global,
            &c.rope_scaling,
            g4.rope_freqs_global.as_deref(),
            t as u64,
            dev,
        )?
    };
    q = q.try_rope(&cos, &sin, false)?;
    k = k.try_rope(&cos, &sin, false)?;
    let window = if is_swa {
        u32::try_from(g4.config.sliding_window)
            .map_err(|_| Error::Unsupported("sliding_window > u32".into()))?
    } else {
        0
    };
    let o = AttnImpl::Exact
        .attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?
        .try_transpose(&[0, 2, 1, 3])?
        .try_reshape(&[b, t, c.num_heads * hd])?;
    let yo = a.o.forward_with(&o, mm)?;
    post_attn_norms(
        model,
        gl,
        &layer.post_attn_norm,
        &yo,
        x,
        c.rms_norm_eps,
        g4.config.num_experts_per_tok,
        true,
    )
}

pub(super) fn deepseek2_mixer_u(
    model: &LlamaModel,
    ds: &crate::deepseek2::DeepSeek2Extra,
    layer_idx: usize,
    x: &Array,
) -> Result<Array> {
    let c = &model.config;
    let dc = &ds.config;
    let layer = &ds.layers[layer_idx];
    let dev = model.device;
    let (b, t) = (x.shape()[0], x.shape()[1]);
    let mm = MatmulImpl::Exact;
    let (cos, sin) = crate::rope::scaled_tables(
        0,
        t,
        dc.qk_rope_head_dim,
        c.rope_theta,
        &c.rope_scaling,
        t as u64,
        dev,
    )?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    let (h, d_nope, d_r, d_c, d_v) =
        (dc.num_heads, dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
    let h_in = layer.input_norm.forward(x)?;
    let q_raw = layer
        .q_proj
        .forward_with(&h_in, mm)?
        .try_reshape(&[b, t, h, d_nope + d_r])?
        .try_transpose(&[0, 2, 1, 3])?;
    let q_nope = q_raw.try_slice(3, 0, d_nope)?;
    let q_pe =
        q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(&cos, &sin, dc.rope_traditional)?;
    let kv_raw = layer.kv_a.forward_with(&h_in, mm)?;
    let c_kv =
        layer.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[b, 1, t, d_c])?;
    let k_pe = kv_raw
        .try_slice(2, d_c, d_c + d_r)?
        .try_reshape(&[b, 1, t, d_r])?
        .try_rope(&cos, &sin, dc.rope_traditional)?;
    let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;
    let w_uk = layer.w_uk.try_reshape(&[1, h, d_nope, d_c])?;
    let q_abs = mm.matmul(&q_nope, &w_uk)?;
    let mut q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;
    if let Some(tm) = &q_temp {
        q_lat = q_lat.try_binary(tm, BinaryOp::Mul)?;
    }
    let o_lat = q_lat.try_mla_attention(&z_new, d_c, dc.attn_scale, 0, true)?;
    let w_uv = layer.w_uv.try_reshape(&[1, h, d_c, d_v])?;
    let o_h = mm.matmul(&o_lat, &w_uv)?;
    let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
    let yo = layer.o_proj.forward_with(&o_flat, mm)?;
    x.try_binary(&yo, BinaryOp::Add)
}

pub(super) fn nemotron_non_dense_step(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    nh_idx: usize,
    x: &Array,
) -> Result<Array> {
    let c = &model.config;
    let blk = &nh.layers[nh_idx];
    let (b, t, dt, dev) = (x.shape()[0], x.shape()[1], x.dtype(), model.device);
    let mm = MatmulImpl::Exact;
    let h = blk.norm.forward(x)?;
    let out = match &blk.mixer {
        NhMixer::Mamba(m) => m.forward(&h, None, mm)?.0,
        NhMixer::Conv(m) => m.forward(&h, None, mm)?.0,
        NhMixer::Attention(a) => {
            let rope = match &nh.config.lfm2 {
                Some(_) => Some(crate::rope::scaled_tables(
                    0,
                    t,
                    c.head_dim,
                    c.rope_theta,
                    &crate::rope::Scaling::None,
                    t as u64,
                    dev,
                )?),
                None => None,
            };
            let qkv = a.qkv.forward_with(&h, mm)?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("Nemotron-H/LFM2 qkv yields 3 outputs".into()));
            };
            let heads = |y: &Array, n: usize, nm: &Option<RmsNorm>, rot: bool| -> Result<Array> {
                let y = y.try_reshape(&[b, t, n, c.head_dim])?;
                let y = match nm {
                    Some(norm) => norm.forward(&y)?,
                    None => y,
                };
                let y = y.try_transpose(&[0, 2, 1, 3])?;
                match (&rope, rot) {
                    (Some((cos, sin)), true) => y.try_rope(cos, sin, false),
                    _ => Ok(y),
                }
            };
            let q = heads(yq, c.num_heads, &a.q_norm, true)?;
            let k = heads(yk, c.num_kv_heads, &a.k_norm, true)?;
            let v = heads(yv, c.num_kv_heads, &None, false)?;
            let scale = 1.0_f32 / reference::ops::sqrt(c.head_dim as f32);
            let o = AttnImpl::Exact
                .attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window: 0 })?
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            a.o.forward_with(&o, mm)?
        }
        NhMixer::Moe(m) => m
            .forward(&h.try_reshape(&[b * t, c.hidden_size])?, mm)?
            .try_reshape(&[b, t, c.hidden_size])?,
        NhMixer::Ffn(FeedForward::Moe(m)) => m
            .forward_with(&h.try_reshape(&[b * t, c.hidden_size])?, mm)?
            .try_reshape(&[b, t, c.hidden_size])?,
        NhMixer::Mlp { .. } | NhMixer::Ffn(FeedForward::Dense(_)) => {
            return Err(Error::Internal("dense NhMixer routed to non-dense step".into()));
        }
    };
    x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)
}
