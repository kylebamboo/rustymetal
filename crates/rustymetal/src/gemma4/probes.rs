//! Exact-tier WSP attention & MLP probes for Gemma 4 (`docs/FP_CONTRACT_WSP.md` §2–§3).

use super::{
    Gemma4Extra, finish_gemma4_moe_down, geglu, image_spans, run_gemma4_moe,
    run_gemma4_moe_pre_down,
};
use crate::llama4::scaled_tables_with_freqs;
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::steer::{
    self, AttentionOInputTap, AttentionWeightsTap, MlpActivationKind, MlpActivationTap,
    check_attn_o_probe_cap, check_attn_probe_cap, compute_key_window, exact_attention_weights,
    gather_leading_rows, push_mlp_tap_arrays,
};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};

struct Gemma4ProbeSetup {
    x: Array,
    t: usize,
    dt: Dtype,
    swa_w: u32,
    rope_swa: Option<(Array, Array)>,
    rope_glo: Option<(Array, Array)>,
    unit_v_swa: Array,
    unit_v_glo: Array,
    unit_d_f32: Array,
    inv_sqrt_d: Array,
    ple_all: Option<Array>,
}

struct DonorKvState {
    slots: Vec<Option<(Array, Array)>>,
    pending: Vec<usize>,
}

impl DonorKvState {
    fn new(cache_layers: usize) -> Self {
        Self { slots: vec![None; cache_layers], pending: Vec::new() }
    }

    fn push_pending<'a>(&'a self, roots: &mut Vec<&'a Array>) {
        for &d_idx in &self.pending {
            if let Some((dk, dv)) = &self.slots[d_idx] {
                roots.push(dk);
                roots.push(dv);
            }
        }
    }
}

fn prepare_gemma4_probe(model: &LlamaModel, g4: &Gemma4Extra, tokens: &[u32]) -> Result<Gemma4ProbeSetup> {
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n || g4.topology.kv_slot.len() != n {
        return Err(Error::Internal("Gemma 4 extra layer count mismatch".into()));
    }
    if !image_spans(model, tokens)?.is_empty() {
        return Err(Error::Unsupported(
            "attention/MLP probes are not supported on Gemma 4 inputs with image tokens".into(),
        ));
    }
    let c = &model.config;
    let t = tokens.len();
    let dev = model.device;
    let swa_w = u32::try_from(g4.config.sliding_window)
        .map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = t as u64;
    let rope_swa = if g4.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(0, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev)?)
    } else {
        None
    };
    let rope_glo = if g4.config.is_swa.iter().any(|&s| !s) {
        Some(scaled_tables_with_freqs(
            0,
            t,
            g4.config.head_dim_global,
            g4.config.rope_freq_base_global,
            &c.rope_scaling,
            g4.rope_freqs_global.as_deref(),
            end,
            dev,
        )?)
    } else {
        None
    };

    let model_toks = crate::vision::mm_splice::model_tokens(model, tokens)?;
    let emb = model.embed.forward(&model_toks, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;
    let ple_all = match &g4.ple {
        None => None,
        Some(ple) => {
            let t_all = ple.table.gather_tokens(tokens, 1, n, ple.dim, Some(ple.s_p), dt, dev)?;
            let proj = ple.model_projection.forward_with(&x, MatmulImpl::Exact)?.try_reshape(&[1, t, n, ple.dim])?;
            let proj_scaled = proj
                .try_astype(Dtype::F32)?
                .try_binary(&Array::scalar(ple.s_ctx, dev)?, BinaryOp::Mul)?
                .try_astype(dt)?;
            let ctx = ple.projection_norm.forward(&proj_scaled)?;
            Some(
                ctx.try_astype(Dtype::F32)?
                    .try_binary(&t_all.try_astype(Dtype::F32)?, BinaryOp::Add)?
                    .try_binary(&Array::scalar(ple.s_comb, dev)?, BinaryOp::Mul)?
                    .try_astype(dt)?,
            )
        }
    };
    steer::check(&model.steer, n, 1)?;

    Ok(Gemma4ProbeSetup {
        x,
        t,
        dt,
        swa_w,
        rope_swa,
        rope_glo,
        unit_v_swa: Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?,
        unit_v_glo: Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?,
        unit_d_f32: Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?,
        inv_sqrt_d: Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?,
        ple_all,
    })
}

/// Exact-tier Q, K, and optional V for layer `i` (reusing `donor` on shared-KV layers).
fn probe_layer_qkv(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    setup: &Gemma4ProbeSetup,
    x: &Array,
    i: usize,
    need_v: bool,
    donor: &mut DonorKvState,
) -> Result<(Array, Array, Option<Array>)> {
    let c = &model.config;
    let t = setup.t;
    let layer = &model.layers[i];
    let gl = &g4.layers[i];
    let mm = MatmulImpl::Exact;
    let lora_ad = model.active_adapter();
    let lora = |m: crate::lora::Module| lora_ad.get(i, m);
    use crate::lora::Module as M;
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
    };
    let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
    let h_in = layer.input_norm.forward(x)?;
    let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
    let is_swa = g4.config.is_swa[i];
    let (cos, sin) = if is_swa {
        setup.rope_swa.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
    } else {
        setup.rope_glo.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
    };
    if i >= g4.topology.cache_layers {
        let q_only = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q)])?;
        let [yq] = q_only.as_slice() else {
            return Err(Error::Internal("shared-KV q yields one output".into()));
        };
        let q = q_norm.forward(&yq.try_reshape(&[1, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?.try_rope(cos, sin, false)?;
        let donor_idx = g4.topology.kv_slot[i];
        let (k, v) = donor
            .slots
            .get(donor_idx)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Internal(format!("Gemma 4 missing donor KV slot {donor_idx} for shared layer {i}")))?;
        return Ok((q, k.clone(), Some(v.clone())));
    }
    let (yq, yk, yv) = if gl.has_v_proj {
        let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K), lora(M::V)])?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("SWA qkv yields three outputs".into()));
        };
        (yq.clone(), yk.clone(), yv.clone())
    } else {
        let qk = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K)])?;
        let [yq, yk] = qk.as_slice() else {
            return Err(Error::Internal("k_eq_v qk yields two outputs".into()));
        };
        (yq.clone(), yk.clone(), yk.clone())
    };
    let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
    let q = q_norm.forward(&yq.try_reshape(&[1, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?.try_rope(cos, sin, false)?;
    let k = k_norm.forward(&yk.try_reshape(&[1, t, hkv, hd])?)?.try_transpose(&[0, 2, 1, 3])?.try_rope(cos, sin, false)?;
    if !need_v {
        return Ok((q, k, None));
    }
    let unit_v = if is_swa { &setup.unit_v_swa } else { &setup.unit_v_glo };
    let v = yv.try_reshape(&[1, t, hkv, hd])?.try_rms_norm(unit_v, c.rms_norm_eps)?.try_transpose(&[0, 2, 1, 3])?;
    if g4.config.num_kv_shared_layers > 0 {
        donor.slots[i] = Some((k.clone(), v.clone()));
        donor.pending.push(i);
    }
    Ok((q, k, Some(v)))
}

/// Apply Stage B Per-Layer Embedding injection (when present) and optional `layer_output_scale`
/// identically to `gemma4.rs::gemma4_layer`.
fn apply_ple_and_layer_scale(
    mut z: Array,
    gl: &super::Gemma4LayerExtra,
    ple_all: Option<&Array>,
    i: usize,
    t: usize,
    dt: Dtype,
    mm: MatmulImpl,
) -> Result<Array> {
    if let Some(lple) = &gl.ple {
        let ple_all = ple_all.ok_or_else(|| Error::Internal("missing Gemma 4 Stage A PLE".into()))?;
        let ple_i = ple_all.try_slice(2, i, i + 1)?.try_reshape(&[1, t, lple.input_gate.out_features()])?;
        let gated = geglu(&lple.input_gate.forward_with(&z, mm)?, &ple_i)?;
        let proj = lple.projection.forward_with(&gated, mm)?;
        let normed = lple.post_norm.forward(&proj)?;
        z = z.try_binary(&normed, BinaryOp::Add)?;
    }
    if let Some(ls) = &gl.layer_output_scale {
        z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
    }
    Ok(z)
}

pub(crate) fn probe_attention_weights(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    layers: &[usize],
    query_positions: &[usize],
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionWeightsTap>>> {
    let n = model.layers.len();
    let c = &model.config;
    let dt_act = model.activation_dtype();
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        let win = if g4.config.is_swa[l] { g4.config.sliding_window } else { 0 };
        let (key_offset, k_end) = compute_key_window(query_positions, win);
        check_attn_probe_cap(l, c.num_heads, query_positions.len(), k_end - key_offset, dt_act)?;
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }

    let setup = prepare_gemma4_probe(model, g4, tokens)?;
    let t = tokens.len();
    let mut x = setup.x.clone();
    let mm = MatmulImpl::Exact;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<AttentionWeightsTap>> = vec![None; n];
    let mut pending: Vec<usize> = Vec::new();
    let mut donor = DonorKvState::new(g4.topology.cache_layers);
    let mut since_flush = 0usize;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let window = if g4.config.is_swa[i] { setup.swa_w } else { 0 };
        let (q, k, v_opt) = probe_layer_qkv(model, g4, &setup, &x, i, i < stop_at, &mut donor)?;
        if tap_mask[i] {
            captured[i] = Some(exact_attention_weights(&q, &k, hd, hkv, 1.0, window as usize, query_positions, i)?);
            pending.push(i);
        }
        if i == stop_at {
            break;
        }
        let v = v_opt.ok_or_else(|| Error::Internal("missing V for non-final Gemma 4 probe layer".into()))?;
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?;
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * hd])?;
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;
        let h_mlp = layer.post_attn_norm.forward(&u)?;

        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else {
            return Err(Error::Internal("gate_up yields two outputs".into()));
        };
        let act_mlp = geglu(yg, yu)?;
        let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;
        let y_ffn = match &gl.moe {
            None => gl.post_ffn_norm.forward(&yd_mlp)?,
            Some(moe) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = run_gemma4_moe(moe, &u, t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok, &setup.unit_d_f32, &setup.inv_sqrt_d, mm)?;
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
        };
        let z = apply_ple_and_layer_scale(add(&u, &y_ffn)?, gl, setup.ple_all.as_ref(), i, t, setup.dt, mm)?;
        x = steer::hook(&model.steer, i, z, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() + donor.pending.len() * 2);
            roots.push(&x);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    roots.push(&tap.weights);
                }
            }
            donor.push_pending(&mut roots);
            crate::eval(&roots)?;
            pending.clear();
            donor.pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let mut roots: Vec<&Array> = Vec::with_capacity(pending.len());
        for &idx in &pending {
            if let Some(tap) = &captured[idx] {
                roots.push(&tap.weights);
            }
        }
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(crate) fn probe_attention_o_inputs(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionOInputTap>>> {
    let n = model.layers.len();
    let c = &model.config;
    let dt_act = model.activation_dtype();
    let q_len = token_positions.map_or(tokens.len(), <[usize]>::len);
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        let hd = g4.layers[l].head_dim;
        check_attn_o_probe_cap(l, q_len, c.num_heads * hd, dt_act)?;
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }

    let setup = prepare_gemma4_probe(model, g4, tokens)?;
    let t = tokens.len();
    let mut x = setup.x.clone();
    let mm = MatmulImpl::Exact;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<AttentionOInputTap>> = vec![None; n];
    let mut pending: Vec<usize> = Vec::new();
    let mut donor = DonorKvState::new(g4.topology.cache_layers);
    let mut since_flush = 0usize;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let hd = gl.head_dim;
        let (q, k, v_opt) = probe_layer_qkv(model, g4, &setup, &x, i, true, &mut donor)?;
        let v = v_opt.ok_or_else(|| Error::Internal("missing V for Gemma 4 o_input probe".into()))?;
        let window = if g4.config.is_swa[i] { setup.swa_w } else { 0 };
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?;
        let width = c.num_heads * hd;
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, width])?;
        let o_l = lora(M::O);
        let o_in = crate::lora::scale_input(&o, o_l)?;
        if tap_mask[i] {
            let o_2d = o_in.try_reshape(&[t, width])?;
            let o_input = gather_leading_rows(&o_2d, token_positions)?;
            captured[i] = Some(AttentionOInputTap {
                layer: i,
                num_heads: c.num_heads,
                head_dim: hd,
                o_input,
            });
            pending.push(i);
        }
        if i == stop_at {
            break;
        }
        let yo = match o_l {
            Some(l) => {
                let y = a.o.forward_with(&o_in, mm)?;
                l.apply(&o_in.try_astype(Dtype::F32)?, &y)?
            }
            None => a.o.forward_with(&o_in, mm)?,
        };
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;
        let h_mlp = layer.post_attn_norm.forward(&u)?;
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else {
            return Err(Error::Internal("gate_up yields two outputs".into()));
        };
        let act_mlp = geglu(yg, yu)?;
        let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;
        let y_ffn = match &gl.moe {
            None => gl.post_ffn_norm.forward(&yd_mlp)?,
            Some(moe) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = run_gemma4_moe(moe, &u, t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok, &setup.unit_d_f32, &setup.inv_sqrt_d, mm)?;
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
        };
        let z = apply_ple_and_layer_scale(add(&u, &y_ffn)?, gl, setup.ple_all.as_ref(), i, t, setup.dt, mm)?;
        x = steer::hook(&model.steer, i, z, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() + donor.pending.len() * 2);
            roots.push(&x);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    roots.push(&tap.o_input);
                }
            }
            donor.push_pending(&mut roots);
            crate::eval(&roots)?;
            pending.clear();
            donor.pending.clear();
            since_flush = 0;
        }
    }
    if !pending.is_empty() {
        let mut roots: Vec<&Array> = Vec::with_capacity(pending.len());
        for &idx in &pending {
            if let Some(tap) = &captured[idx] {
                roots.push(&tap.o_input);
            }
        }
        crate::eval(&roots)?;
    }
    Ok(layers.iter().map(|&l| captured[l].clone()).collect())
}

pub(crate) fn probe_mlp_activations(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<MlpActivationTap>> {
    let n = model.layers.len();
    let c = &model.config;
    let mut tap_mask = vec![false; n];
    let mut stop_at = 0usize;
    for &l in layers {
        tap_mask[l] = true;
        stop_at = stop_at.max(l);
    }

    let setup = prepare_gemma4_probe(model, g4, tokens)?;
    let t = tokens.len();
    let mut x = setup.x.clone();
    let mm = MatmulImpl::Exact;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mut captured: Vec<Option<MlpActivationTap>> = vec![None; n];
    let mut pending: Vec<usize> = Vec::new();
    let mut donor = DonorKvState::new(g4.topology.cache_layers);
    let mut since_flush = 0usize;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let hd = gl.head_dim;
        let (q, k, v_opt) = probe_layer_qkv(model, g4, &setup, &x, i, true, &mut donor)?;
        let v = v_opt.ok_or_else(|| Error::Internal("missing V for Gemma 4 MLP probe".into()))?;
        let window = if g4.config.is_swa[i] { setup.swa_w } else { 0 };
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?;
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * hd])?;
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;
        let h_mlp = layer.post_attn_norm.forward(&u)?;

        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else {
            return Err(Error::Internal("gate_up yields two outputs".into()));
        };
        let s_mlp = geglu(yg, yu)?;
        let down_l = lora(M::Down);
        let act_mlp = crate::lora::scale_input(&s_mlp, down_l)?;
        let i_dense = act_mlp.shape().last().copied().unwrap_or(0);
        let act_mlp_2d = act_mlp.try_reshape(&[t, i_dense])?;

        let mut offloaded_d_exp: Option<Array> = None;
        let moe_pre = match &gl.moe {
            Some(moe) => {
                if let crate::moe::Experts::Offloaded(h) = &moe.down_exps {
                    let u2 = u.try_reshape(&[t, c.hidden_size])?;
                    let r_in = u2
                        .try_astype(Dtype::F32)?
                        .try_rms_norm(&setup.unit_d_f32, c.rms_norm_eps)?
                        .try_binary(&setup.inv_sqrt_d, BinaryOp::Mul)?
                        .try_binary(&moe.router_scale, BinaryOp::Mul)?;
                    let h2 = moe.pre_ffw_norm_2.forward(&u2)?;
                    let logits = moe.router.forward_with(&r_in, mm)?;
                    let top_k = g4.config.num_experts_per_tok;
                    let (idx, w_route) = crate::moe::route(&logits, top_k, true, u.dtype())?;
                    let h2 = h2.try_reshape(&[t, 1, c.hidden_size])?.try_broadcast_to(&[t, top_k, c.hidden_size])?;
                    let (d_out, cap_a) = crate::moe_store::dispatch_arch::run_gemma4_moe_tap(
                        h, &h2, &idx, moe.down_exps_scale.as_ref(), mm, tap_mask[i], i == stop_at,
                    )?;
                    let a_exp = cap_a.unwrap_or_else(|| d_out.clone());
                    offloaded_d_exp = Some(d_out);
                    Some((idx, w_route, a_exp))
                } else {
                    Some(run_gemma4_moe_pre_down(
                        moe,
                        &u,
                        t,
                        c.hidden_size,
                        c.rms_norm_eps,
                        g4.config.num_experts_per_tok,
                        &setup.unit_d_f32,
                        &setup.inv_sqrt_d,
                        mm,
                    )?)
                }
            }
            None => None,
        };
        if tap_mask[i] {
            let dense_t = gather_leading_rows(&act_mlp_2d, token_positions)?;
            let kind = match &moe_pre {
                None => MlpActivationKind::Dense { act: dense_t },
                Some((idx, w_route, a_exp)) => MlpActivationKind::Gemma4Parallel {
                    dense_act: dense_t,
                    idx: gather_leading_rows(idx, token_positions)?,
                    weights: gather_leading_rows(w_route, token_positions)?,
                    expert_act: gather_leading_rows(a_exp, token_positions)?,
                },
            };
            captured[i] = Some(MlpActivationTap { layer: i, kind });
            pending.push(i);
        }
        if i == stop_at {
            break;
        }

        let yd_mlp = match down_l {
            Some(l) => {
                let y = mlp.down.forward_with(&act_mlp, mm)?;
                l.apply(&act_mlp.try_astype(Dtype::F32)?, &y)?
            }
            None => mlp.down.forward_with(&act_mlp, mm)?,
        };
        let y_ffn = match (&gl.moe, moe_pre) {
            (None, _) => gl.post_ffn_norm.forward(&yd_mlp)?,
            (Some(moe), Some((idx, w_route, a_exp))) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = if let Some(d_exp) = offloaded_d_exp {
                    let combined = crate::moe::combine(&w_route, &d_exp)?;
                    moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape())?
                } else {
                    finish_gemma4_moe_down(moe, &u, &idx, &w_route, &a_exp, t, g4.config.num_experts_per_tok, mm)?
                };
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
            _ => unreachable!("moe_pre mirrors gl.moe"),
        };
        let z = apply_ple_and_layer_scale(add(&u, &y_ffn)?, gl, setup.ple_all.as_ref(), i, t, setup.dt, mm)?;
        x = steer::hook(&model.steer, i, z, 0, t)?;
        since_flush += 1;
        if since_flush >= max_layers_per_pass {
            let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() * 4 + donor.pending.len() * 2);
            roots.push(&x);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    push_mlp_tap_arrays(tap, &mut roots);
                }
            }
            donor.push_pending(&mut roots);
            crate::eval(&roots)?;
            pending.clear();
            donor.pending.clear();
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
