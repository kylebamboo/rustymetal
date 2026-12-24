//! Exact-tier WSP probes (`attention_weights_at`, `attention_o_inputs_at`, `mlp_activations_at`)
//! for `DeepSeek2` (MLA) and `GLM-5` / `KimiLinear` (KDA + DSA + mHC).
//!
//! Forces `MatmulImpl::Exact` and `fast = false` independent of `model.exec_mode`, preserving
//! `0-ULP` GPU == CPU parity (`docs/FP_CONTRACT_WSP.md` §2–§3).

use crate::deepseek2::{DeepSeek2Extra, MlaBlock};
use crate::glm5::model::{Glm5DsaBlock, Glm5Extra, Glm5Mixer};
use crate::glm5::{
    DsaIndexShareCache, dsa_sparse_mla, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode,
};
use crate::nn::LlamaModel;
use crate::steer::{
    AttentionOInputTap, AttentionWeightsTap, MlpActivationTap, check_attn_o_probe_cap,
    check_attn_probe_cap, compute_key_window, gather_leading_rows, push_mlp_tap_arrays,
};
use crate::{Array, BinaryOp, Error, MatmulImpl, Result};

pub(crate) fn probe_layer_count(model: &LlamaModel) -> usize {
    if let Some(ds) = &model.deepseek2 {
        ds.layers.len()
    } else if let Some(g5) = &model.glm5 {
        g5.layers.len()
    } else {
        model.layers.len()
    }
}

pub(crate) fn try_probe_attention_weights(
    model: &LlamaModel,
    tokens: &[u32],
    layers: &[usize],
    query_positions: &[usize],
    max_layers_per_pass: usize,
) -> Option<Result<Vec<Option<AttentionWeightsTap>>>> {
    if let Some(ds) = &model.deepseek2 {
        return Some(probe_deepseek2_attention_weights(model, ds, tokens, layers, query_positions, max_layers_per_pass));
    }
    if let Some(g5) = &model.glm5 {
        return Some(probe_glm5_attention_weights(model, g5, tokens, layers, query_positions, max_layers_per_pass));
    }
    None
}

pub(crate) fn try_probe_attention_o_inputs(
    model: &LlamaModel,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Option<Result<Vec<Option<AttentionOInputTap>>>> {
    if let Some(ds) = &model.deepseek2 {
        return Some(probe_deepseek2_attention_o_inputs(model, ds, tokens, layers, token_positions, max_layers_per_pass));
    }
    if let Some(g5) = &model.glm5 {
        return Some(probe_glm5_attention_o_inputs(model, g5, tokens, layers, token_positions, max_layers_per_pass));
    }
    None
}

pub(crate) fn try_probe_mlp_activations(
    model: &LlamaModel,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Option<Result<Vec<MlpActivationTap>>> {
    if let Some(ds) = &model.deepseek2 {
        return Some(probe_deepseek2_mlp_activations(model, ds, tokens, layers, token_positions, max_layers_per_pass));
    }
    if let Some(g5) = &model.glm5 {
        return Some(probe_glm5_mlp_activations(model, g5, tokens, layers, token_positions, max_layers_per_pass));
    }
    None
}

/// Exact T2 MLA post-softmax attention weights `[H, Q, T_k]` using `Array::try_where` to select
/// `-Inf` for future causal cells (`j > p`) instead of additive masking (`scores + (-Inf)`), so
/// non-finite future scores (`+Inf`/`NaN`) never contaminate earlier visible rows (matching
/// `reference::mla::mla_attention` / `mla_attention.metal` visible-prefix semantics).
fn exact_mla_attention_weights(
    q: &Array,
    k: &Array,
    head_dim: usize,
    scale: f32,
    query_positions: &[usize],
    layer: usize,
) -> Result<AttentionWeightsTap> {
    let (h, t, d) = (q.shape()[1], q.shape()[2], q.shape()[3]);
    let (dt, dev) = (q.dtype(), q.device());
    let (key_offset, k_end) = compute_key_window(query_positions, 0);
    let (t_k, q_len) = (k_end - key_offset, query_positions.len());
    let (p_min, p_max) = (query_positions[0], query_positions[q_len - 1]);
    let q_sub = if p_max - p_min + 1 == q_len {
        q.try_slice(2, p_min, p_max + 1)?
    } else {
        let idx_u32: Vec<u32> = query_positions
            .iter()
            .map(|&p| u32::try_from(p).map_err(|_| Error::InvalidArgument(format!("query position {p} beyond u32::MAX"))))
            .collect::<Result<_>>()?;
        let idx_arr = Array::from_indices(&idx_u32, &[q_len], dev)?;
        q.try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[t, h * d])?
            .try_take_rows(&idx_arr)?
            .try_reshape(&[1, q_len, h, d])?
            .try_transpose(&[0, 2, 1, 3])?
    };
    let k_sub = k.try_slice(2, key_offset, k_end)?;
    let q5 = q_sub.try_reshape(&[1, 1, h, q_len, d])?;
    let k5 = k_sub.try_reshape(&[1, 1, 1, t_k, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let s = q5.try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?.try_binary(&sc, BinaryOp::Mul)?;
    let mut vis = vec![0u32; q_len * t_k];
    for (qi, &p) in query_positions.iter().enumerate() {
        let row = &mut vis[qi * t_k..(qi + 1) * t_k];
        let end_j = (p + 1).min(k_end);
        for j_abs in key_offset..end_j {
            row[j_abs - key_offset] = 1;
        }
    }
    let vis_mask = Array::from_indices(&vis, &[q_len, t_k], dev)?;
    let neg_inf = Array::scalar(f32::NEG_INFINITY, dev)?.try_astype(dt)?;
    let s_masked = Array::try_where(&vis_mask, &s, &neg_inf)?;
    let weights = s_masked.try_softmax(-1)?.try_reshape(&[h, q_len, t_k])?;
    Ok(AttentionWeightsTap { layer, head_dim, num_kv_heads: 1, key_offset, weights })
}

fn ds2_mla_q_kv(
    layer: &MlaBlock,
    ds: &DeepSeek2Extra,
    h_in: &Array,
    t: usize,
    cos: &Array,
    sin: &Array,
    q_temp: Option<&Array>,
) -> Result<(Array, Array)> {
    let mm = MatmulImpl::Exact;
    let dc = &ds.config;
    let (h, d_nope, d_r, d_c) = (dc.num_heads, dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank);
    let q_raw = layer
        .q_proj
        .forward_with(h_in, mm)?
        .try_reshape(&[1, t, h, d_nope + d_r])?
        .try_transpose(&[0, 2, 1, 3])?;
    let q_nope = q_raw.try_slice(3, 0, d_nope)?;
    let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(cos, sin, dc.rope_traditional)?;
    let kv_raw = layer.kv_a.forward_with(h_in, mm)?;
    let c_kv = layer.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[1, 1, t, d_c])?;
    let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[1, 1, t, d_r])?.try_rope(cos, sin, dc.rope_traditional)?;
    let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;
    let w_uk = layer.w_uk.try_reshape(&[1, h, d_nope, d_c])?;
    let q_abs = mm.matmul(&q_nope, &w_uk)?;
    let mut q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;
    if let Some(tm) = q_temp {
        q_lat = q_lat.try_binary(tm, BinaryOp::Mul)?;
    }
    Ok((q_lat, z_new))
}

fn ds2_mla_o_flat(layer: &MlaBlock, ds: &DeepSeek2Extra, q_lat: &Array, z_new: &Array, t: usize) -> Result<Array> {
    let dc = &ds.config;
    let o_lat = q_lat.try_mla_attention(z_new, dc.kv_lora_rank, dc.attn_scale, 0, true)?;
    let w_uv = layer.w_uv.try_reshape(&[1, dc.num_heads, dc.kv_lora_rank, dc.v_head_dim])?;
    let o_h = MatmulImpl::Exact.matmul(&o_lat, &w_uv)?;
    o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, dc.num_heads * dc.v_head_dim])
}

#[allow(clippy::too_many_arguments)]
fn glm5_dsa_q_kv(
    dsa: &Glm5DsaBlock,
    g5: &Glm5Extra,
    h_in: &Array,
    t: usize,
    cos: &Array,
    sin: &Array,
) -> Result<(Array, Array, Option<Array>)> {
    let mm = MatmulImpl::Exact;
    let cfg = &g5.config;
    let dc = &cfg.mla;
    let (h, d_nope, d_r, d_c) = (dc.num_heads, dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank);
    let (q_proj_out, q_resid) = dsa.q_proj.forward_with_resid(h_in, mm)?;
    let q_raw = q_proj_out.try_reshape(&[1, t, h, d_nope + d_r])?.try_transpose(&[0, 2, 1, 3])?;
    let q_nope = q_raw.try_slice(3, 0, d_nope)?;
    let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?;
    let q_pe = if cfg.mla_nope { q_pe } else { q_pe.try_rope(cos, sin, dc.rope_traditional)? };
    let q_abs = mm.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
    let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;
    let kv_raw = dsa.kv_a.forward_with(h_in, mm)?;
    let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[1, 1, t, d_c])?;
    let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[1, 1, t, d_r])?;
    let k_pe = if cfg.mla_nope { k_pe } else { k_pe.try_rope(cos, sin, dc.rope_traditional)? };
    let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;
    Ok((q_lat, z_new, q_resid))
}

#[allow(clippy::too_many_arguments)]
fn glm5_dsa_o_flat(
    model: &LlamaModel,
    dsa: &Glm5DsaBlock,
    g5: &Glm5Extra,
    h_in: &Array,
    q_lat: &Array,
    z_new: &Array,
    q_resid: Option<&Array>,
    t: usize,
    share_cache: &mut DsaIndexShareCache,
) -> Result<Array> {
    let mm = MatmulImpl::Exact;
    let c = &model.config;
    let dc = &g5.config.mla;
    let (h, d_c, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.v_head_dim);
    let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
    let o_lat = match (cached_idx, &dsa.indexer) {
        (Some(topk_idx), _) => dsa_sparse_mla(q_lat, z_new, &topk_idx, d_c, dc.attn_scale, 0, true)?,
        (None, Some(idx)) => {
            let (ti, _, _) = idx.select_with_resid(h_in, q_resid, None, 0, c.rope_theta, &c.rope_scaling, t as u64, mm)?;
            if let Some(gid) = dsa.share_group {
                share_cache.insert(gid, ti.clone());
            }
            dsa_sparse_mla(q_lat, z_new, &ti, d_c, dc.attn_scale, 0, true)?
        }
        (None, None) if dsa.share_group.is_some() => {
            return Err(Error::InvalidArgument(
                "DSA shared layer executed before its share_group producer populated indices".into(),
            ));
        }
        (None, None) => q_lat.try_mla_attention(z_new, d_c, dc.attn_scale, 0, true)?,
    };
    let o_h = mm.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
    o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, h * d_v])
}

fn check_ds2_no_media(model: &LlamaModel) -> Result<()> {
    if model.media.is_some() {
        return Err(Error::Unsupported(
            "attention/MLP probes are not supported on DeepSeek2 inputs with media attached".into(),
        ));
    }
    Ok(())
}

pub(super) fn probe_deepseek2_attention_weights(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    tokens: &[u32],
    layers: &[usize],
    query_positions: &[usize],
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionWeightsTap>>> {
    check_ds2_no_media(model)?;
    let (c, dc, n, t, dev) = (&model.config, &ds.config, ds.layers.len(), tokens.len(), model.device);
    let dt = model.activation_dtype();
    let (key_offset, k_end) = compute_key_window(query_positions, 0);
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        check_attn_probe_cap(l, dc.num_heads, query_positions.len(), k_end - key_offset, dt)?;
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (cos, sin) = crate::rope::scaled_tables(0, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    crate::steer::check(&model.steer, n, 1)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<AttentionWeightsTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in ds.layers.iter().enumerate().take(stop_at + 1) {
        let h_in = layer.input_norm.forward(&x)?;
        let (q_lat, z_new) = ds2_mla_q_kv(layer, ds, &h_in, t, &cos, &sin, q_temp.as_ref())?;
        if tap_mask[i] {
            captured[i] = Some(exact_mla_attention_weights(&q_lat, &z_new, dc.v_head_dim, dc.attn_scale, query_positions, i)?);
            pending.push(i);
        }
        if i == stop_at {
            break;
        }
        let o_flat = ds2_mla_o_flat(layer, ds, &q_lat, &z_new, t)?;
        let x_next = add(&x, &layer.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?)?;
        let hn = layer.post_attn_norm.forward(&x_next)?;
        let (yd, _) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hn, false, false, None)?;
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x = crate::steer::hook(&model.steer, i, add(&x_next, &yd)?, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let roots: Vec<&Array> = std::iter::once(&x)
                .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)))
                .collect();
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)).collect();
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(super) fn probe_deepseek2_attention_o_inputs(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionOInputTap>>> {
    check_ds2_no_media(model)?;
    let (c, dc, n, t, dev) = (&model.config, &ds.config, ds.layers.len(), tokens.len(), model.device);
    let q_len = token_positions.map_or(t, <[usize]>::len);
    let dt = model.activation_dtype();
    let width = dc.num_heads * dc.v_head_dim;
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        check_attn_o_probe_cap(l, q_len, width, dt)?;
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (cos, sin) = crate::rope::scaled_tables(0, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    crate::steer::check(&model.steer, n, 1)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<AttentionOInputTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in ds.layers.iter().enumerate().take(stop_at + 1) {
        let h_in = layer.input_norm.forward(&x)?;
        let (q_lat, z_new) = ds2_mla_q_kv(layer, ds, &h_in, t, &cos, &sin, q_temp.as_ref())?;
        let o_flat = ds2_mla_o_flat(layer, ds, &q_lat, &z_new, t)?;
        if tap_mask[i] {
            let o_input = gather_leading_rows(&o_flat.try_reshape(&[t, width])?, token_positions)?;
            captured[i] = Some(AttentionOInputTap { layer: i, num_heads: dc.num_heads, head_dim: dc.v_head_dim, o_input });
            pending.push(i);
        }
        if i == stop_at {
            break;
        }
        let x_next = add(&x, &layer.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?)?;
        let hn = layer.post_attn_norm.forward(&x_next)?;
        let (yd, _) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hn, false, false, None)?;
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x = crate::steer::hook(&model.steer, i, add(&x_next, &yd)?, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let roots: Vec<&Array> = std::iter::once(&x)
                .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)))
                .collect();
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)).collect();
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(super) fn probe_deepseek2_mlp_activations(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<MlpActivationTap>> {
    check_ds2_no_media(model)?;
    let (c, dc, n, t, dev) = (&model.config, &ds.config, ds.layers.len(), tokens.len(), model.device);
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (cos, sin) = crate::rope::scaled_tables(0, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    crate::steer::check(&model.steer, n, 1)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<MlpActivationTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in ds.layers.iter().enumerate().take(stop_at + 1) {
        let h_in = layer.input_norm.forward(&x)?;
        let (q_lat, z_new) = ds2_mla_q_kv(layer, ds, &h_in, t, &cos, &sin, q_temp.as_ref())?;
        let o_flat = ds2_mla_o_flat(layer, ds, &q_lat, &z_new, t)?;
        let x_next = add(&x, &layer.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?)?;
        let hn = layer.post_attn_norm.forward(&x_next)?;
        let stop_here = i == stop_at;
        let (yd, tap) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hn, tap_mask[i], stop_here, token_positions)?;
        if let Some(t_cap) = tap {
            captured[i] = Some(t_cap);
            pending.push(i);
        }
        if stop_here {
            break;
        }
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x = crate::steer::hook(&model.steer, i, add(&x_next, &yd)?, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() * 4);
            roots.push(&x);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    push_mlp_tap_arrays(tap, &mut roots);
                }
            }
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let mut roots: Vec<&Array> = Vec::with_capacity(pending.len() * 4);
        for &idx in &pending {
            if let Some(tap) = &captured[idx] {
                push_mlp_tap_arrays(tap, &mut roots);
            }
        }
        crate::eval(&roots)?;
    }
    layers
        .iter()
        .map(|&l| captured[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped MLP layer {l}"))))
        .collect()
}

fn init_glm5_streams(model: &LlamaModel, g5: &Glm5Extra, tokens: &[u32]) -> Result<(Array, Array, Array)> {
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!(
            "residual steering is not supported on {} models",
            model.hybrid_arch_label()
        )));
    }
    let (c, dc, t, dev) = (&model.config, &g5.config.mla, tokens.len(), model.device);
    let (cos, sin) = crate::rope::scaled_tables(0, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let hc = g5.config.hc_mult.max(1);
    let x_streams = emb.try_reshape(&[1, t, 1, c.hidden_size])?.try_broadcast_to(&[1, t, hc, c.hidden_size])?.try_contiguous()?;
    Ok((x_streams, cos, sin))
}

fn glm5_pre_sublayer(
    x_streams: &Array,
    mhc: Option<&crate::glm5::model::Glm5MhcWeights>,
    t: usize,
    hidden: usize,
) -> Result<(Array, Option<(Array, Array)>)> {
    match mhc {
        Some(m) => {
            let (h_pre, h_post, h_res) = m.coeffs(x_streams, MatmulImpl::Exact)?;
            Ok((mhc_pre_mix_mode(x_streams, &h_pre, false)?, Some((h_post, h_res))))
        }
        None => Ok((x_streams.try_slice(2, 0, 1)?.try_reshape(&[1, t, hidden])?, None)),
    }
}

fn glm5_post_sublayer(
    x_streams: &Array,
    sub_out: &Array,
    post_c: Option<(Array, Array)>,
    iters: usize,
    t: usize,
    hidden: usize,
) -> Result<Array> {
    match post_c {
        Some((h_post, h_res)) => mhc_sinkhorn_post_mix_mode(x_streams, sub_out, &h_res, &h_post, iters, false),
        None => x_streams.try_binary(&sub_out.try_reshape(&[1, t, 1, hidden])?, BinaryOp::Add),
    }
}

pub(super) fn probe_glm5_attention_weights(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    layers: &[usize],
    query_positions: &[usize],
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionWeightsTap>>> {
    let (c, cfg, dc, n, t) = (&model.config, &g5.config, &g5.config.mla, g5.layers.len(), tokens.len());
    let dt = model.activation_dtype();
    let (key_offset, k_end) = compute_key_window(query_positions, 0);
    let mut tap_mask = vec![false; n];
    let mut stop_at: Option<usize> = None;
    for &l in layers {
        if let Glm5Mixer::Dsa(dsa) = &g5.layers[l].mixer {
            if dsa.indexer.is_some() || dsa.share_group.is_some() {
                return Err(Error::Unsupported(
                    "attention_weights_at is not supported on sparse DSA indexer layers (use attention_o_inputs_at)".into(),
                ));
            }
            check_attn_probe_cap(l, dc.num_heads, query_positions.len(), k_end - key_offset, dt)?;
            tap_mask[l] = true;
            stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
        }
    }
    let Some(stop_at) = stop_at else {
        return Ok(vec![None; layers.len()]);
    };
    let (mut x_streams, cos, sin) = init_glm5_streams(model, g5, tokens)?;
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);
    let mut captured: Vec<Option<AttentionWeightsTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in g5.layers.iter().enumerate().take(stop_at + 1) {
        let (attn_in, attn_post_c) = glm5_pre_sublayer(&x_streams, layer.attn_mhc.as_ref(), t, c.hidden_size)?;
        let h_in = layer.input_norm.forward(&attn_in)?;
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let feats = crate::glm5::mix::kda_features(kda, &h_in, MatmulImpl::Exact)?;
                let (gated, _, _) = crate::glm5::mix::kda_recur(kda, &feats, None, false, false)?;
                kda.o_proj.forward_with(&gated, MatmulImpl::Exact)?
            }
            Glm5Mixer::Dsa(dsa) => {
                let (q_lat, z_new, q_resid) = glm5_dsa_q_kv(dsa, g5, &h_in, t, &cos, &sin)?;
                if tap_mask[i] {
                    captured[i] = Some(exact_mla_attention_weights(&q_lat, &z_new, dc.v_head_dim, dc.attn_scale, query_positions, i)?);
                    pending.push(i);
                }
                if i == stop_at {
                    break;
                }
                let o_flat = glm5_dsa_o_flat(model, dsa, g5, &h_in, &q_lat, &z_new, q_resid.as_ref(), t, &mut share_cache)?;
                dsa.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?
            }
        };
        x_streams = glm5_post_sublayer(&x_streams, &attn_out, attn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        let (ffn_in, ffn_post_c) = glm5_pre_sublayer(&x_streams, layer.ffn_mhc.as_ref(), t, c.hidden_size)?;
        let hm = layer.post_attn_norm.forward(&ffn_in)?;
        let (yd, _) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hm, false, false, None)?;
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x_streams = glm5_post_sublayer(&x_streams, &yd, ffn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let roots: Vec<&Array> = std::iter::once(&x_streams)
                .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)))
                .collect();
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)).collect();
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(super) fn probe_glm5_attention_o_inputs(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionOInputTap>>> {
    let (c, cfg, dc, n, t) = (&model.config, &g5.config, &g5.config.mla, g5.layers.len(), tokens.len());
    let q_len = token_positions.map_or(t, <[usize]>::len);
    let dt = model.activation_dtype();
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        let width = match &g5.layers[l].mixer {
            Glm5Mixer::Dsa(_) => dc.num_heads * dc.v_head_dim,
            Glm5Mixer::Kda(k) => k.hv * k.dv,
        };
        check_attn_o_probe_cap(l, q_len, width, dt)?;
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (mut x_streams, cos, sin) = init_glm5_streams(model, g5, tokens)?;
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);
    let mut captured: Vec<Option<AttentionOInputTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in g5.layers.iter().enumerate().take(stop_at + 1) {
        let (attn_in, attn_post_c) = glm5_pre_sublayer(&x_streams, layer.attn_mhc.as_ref(), t, c.hidden_size)?;
        let h_in = layer.input_norm.forward(&attn_in)?;
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let feats = crate::glm5::mix::kda_features(kda, &h_in, MatmulImpl::Exact)?;
                let (gated, _, _) = crate::glm5::mix::kda_recur(kda, &feats, None, false, false)?;
                if tap_mask[i] {
                    let o_input = gather_leading_rows(&gated.try_reshape(&[t, kda.hv * kda.dv])?, token_positions)?;
                    captured[i] = Some(AttentionOInputTap { layer: i, num_heads: kda.hv, head_dim: kda.dv, o_input });
                    pending.push(i);
                }
                if i == stop_at {
                    break;
                }
                kda.o_proj.forward_with(&gated, MatmulImpl::Exact)?
            }
            Glm5Mixer::Dsa(dsa) => {
                let (q_lat, z_new, q_resid) = glm5_dsa_q_kv(dsa, g5, &h_in, t, &cos, &sin)?;
                let o_flat = glm5_dsa_o_flat(model, dsa, g5, &h_in, &q_lat, &z_new, q_resid.as_ref(), t, &mut share_cache)?;
                if tap_mask[i] {
                    let width = dc.num_heads * dc.v_head_dim;
                    let o_input = gather_leading_rows(&o_flat.try_reshape(&[t, width])?, token_positions)?;
                    captured[i] = Some(AttentionOInputTap { layer: i, num_heads: dc.num_heads, head_dim: dc.v_head_dim, o_input });
                    pending.push(i);
                }
                if i == stop_at {
                    break;
                }
                dsa.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?
            }
        };
        x_streams = glm5_post_sublayer(&x_streams, &attn_out, attn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        let (ffn_in, ffn_post_c) = glm5_pre_sublayer(&x_streams, layer.ffn_mhc.as_ref(), t, c.hidden_size)?;
        let hm = layer.post_attn_norm.forward(&ffn_in)?;
        let (yd, _) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hm, false, false, None)?;
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x_streams = glm5_post_sublayer(&x_streams, &yd, ffn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let roots: Vec<&Array> = std::iter::once(&x_streams)
                .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)))
                .collect();
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)).collect();
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(super) fn probe_glm5_mlp_activations(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<MlpActivationTap>> {
    let (c, cfg, n, t) = (&model.config, &g5.config, g5.layers.len(), tokens.len());
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (mut x_streams, cos, sin) = init_glm5_streams(model, g5, tokens)?;
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);
    let mut captured: Vec<Option<MlpActivationTap>> = vec![None; n];
    let mut pending = Vec::new();
    let mut since_flush = 0usize;

    for (i, layer) in g5.layers.iter().enumerate().take(stop_at + 1) {
        let (attn_in, attn_post_c) = glm5_pre_sublayer(&x_streams, layer.attn_mhc.as_ref(), t, c.hidden_size)?;
        let h_in = layer.input_norm.forward(&attn_in)?;
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let feats = crate::glm5::mix::kda_features(kda, &h_in, MatmulImpl::Exact)?;
                let (gated, _, _) = crate::glm5::mix::kda_recur(kda, &feats, None, false, false)?;
                kda.o_proj.forward_with(&gated, MatmulImpl::Exact)?
            }
            Glm5Mixer::Dsa(dsa) => {
                let (q_lat, z_new, q_resid) = glm5_dsa_q_kv(dsa, g5, &h_in, t, &cos, &sin)?;
                let o_flat = glm5_dsa_o_flat(model, dsa, g5, &h_in, &q_lat, &z_new, q_resid.as_ref(), t, &mut share_cache)?;
                dsa.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?
            }
        };
        x_streams = glm5_post_sublayer(&x_streams, &attn_out, attn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        let (ffn_in, ffn_post_c) = glm5_pre_sublayer(&x_streams, layer.ffn_mhc.as_ref(), t, c.hidden_size)?;
        let hm = layer.post_attn_norm.forward(&ffn_in)?;
        let stop_here = i == stop_at;
        let (yd, tap) = crate::lora::feed_forward_probed_direct(&layer.mlp, i, &hm, tap_mask[i], stop_here, token_positions)?;
        if let Some(t_cap) = tap {
            captured[i] = Some(t_cap);
            pending.push(i);
        }
        if stop_here {
            break;
        }
        let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
        x_streams = glm5_post_sublayer(&x_streams, &yd, ffn_post_c, cfg.mhc_sinkhorn_iters, t, c.hidden_size)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() * 4);
            roots.push(&x_streams);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    push_mlp_tap_arrays(tap, &mut roots);
                }
            }
            crate::eval(&roots)?;
            pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let mut roots: Vec<&Array> = Vec::with_capacity(pending.len() * 4);
        for &idx in &pending {
            if let Some(tap) = &captured[idx] {
                push_mlp_tap_arrays(tap, &mut roots);
            }
        }
        crate::eval(&roots)?;
    }
    layers
        .iter()
        .map(|&l| captured[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped MLP layer {l}"))))
        .collect()
}
