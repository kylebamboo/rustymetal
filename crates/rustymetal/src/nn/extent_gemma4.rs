//! Gemma 4 uncached overlay forward and YOCO boundary check for Sparse MoE Auto-Extents
//! (`approved-spec.md` §§0–2, 5; `docs/FP_CONTRACT_EXTENT.md`).

use super::extent_forward::{
    LayerImatrixTap, LayerRouteCapture, OpenLayerParams, split_router_logits_f32,
};
use super::{FeedForward, LlamaModel, Mixer};
use crate::gemma4::{Gemma4Extra, Gemma4LayerExtra, Gemma4MoeBranch, geglu};
use crate::moe::{Experts, SplitExperts, combine, route};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Compute Gemma 4 pre-router input `r_in` (`F32 [rows, D]`) using exact `F32` `sqrt` + `div`
/// (`docs/FP_CONTRACT_EXTENT.md` §5; NEVER `rsqrt`, NEVER PLE `s_ctx`, NEVER f64 fold).
pub(crate) fn gemma4_router_input_f32(
    u: &Array,
    router_scale: &Array,
    eps: f32,
) -> Result<Array> {
    let d = u.shape().last().copied().unwrap_or(0);
    let rows = u.size().checked_div(d).unwrap_or(0);
    let dev = u.device();
    let sqrt_d = reference::ops::sqrt(d as f32);
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;
    let unit_d = Array::scalar(1.0, dev)?.try_broadcast_to(&[d])?;
    u.try_reshape(&[rows, d])?
        .try_astype(Dtype::F32)?
        .try_rms_norm(&unit_d, eps)?
        .try_binary(&inv_sqrt_d, BinaryOp::Mul)?
        .try_binary(router_scale, BinaryOp::Mul)
}

/// Check Gemma 4 YOCO boundary for prefix-cached training at `l_start` (`approved-spec.md` §0, §6).
pub fn check_gemma4_yoco_boundary(
    model: &LlamaModel,
    l_start: usize,
    no_prefix_cache: bool,
) -> Result<()> {
    let Some(g4) = model.gemma4.as_deref() else {
        return Ok(());
    };
    if g4.config.num_kv_shared_layers == 0 || no_prefix_cache || l_start == 0 {
        return Ok(());
    }
    let n = model.layers.len();
    let mut min_donor = usize::MAX;
    let mut offending_consumer = None;
    for l in l_start..n {
        let donor = g4.topology.kv_slot[l];
        if donor < min_donor {
            min_donor = donor;
        }
        if donor < l_start && offending_consumer.is_none() {
            offending_consumer = Some(l);
        }
    }
    if l_start > min_donor
        && let Some(consumer) = offending_consumer
    {
        return Err(Error::Unsupported(format!(
            "extent: REFUSED: Gemma 4 YOCO boundary violation (L_start={l_start} splits donor layer {min_donor} from shared layer {consumer}); set --l-start <= {min_donor} or pass --no-prefix-cache"
        )));
    }
    Ok(())
}

/// Return the sorted unique YOCO donor slots (`< l_start`) needed by shared layers `l_start..N`.
/// Slice 2a caches `<= 2` donor `(K_d, V_d)` pairs; if a topology ever required `> 2` donors,
/// refuses via [`check_gemma4_yoco_boundary`].
pub fn gemma4_yoco_required_donors(model: &LlamaModel, l_start: usize) -> Result<Vec<usize>> {
    let Some(g4) = model.gemma4.as_deref() else {
        return Ok(Vec::new());
    };
    if g4.config.num_kv_shared_layers == 0 || l_start == 0 {
        return Ok(Vec::new());
    }
    let n = model.layers.len();
    let mut donors = Vec::new();
    for l in l_start..n {
        let donor = g4.topology.kv_slot[l];
        if donor < l_start && !donors.contains(&donor) {
            donors.push(donor);
        }
    }
    donors.sort_unstable();
    if donors.len() > 2 {
        check_gemma4_yoco_boundary(model, l_start, false)?;
    }
    Ok(donors)
}

/// Slice 2a YOCO prefix-cache gate: allows `<= 2` donor `(K_d, V_d)` pairs when prefix-cached
/// (returning those donor slot indices) and refuses `> 2` donors unless `no_prefix_cache`.
pub fn check_gemma4_yoco_prefix_cache(
    model: &LlamaModel,
    l_start: usize,
    no_prefix_cache: bool,
) -> Result<Vec<usize>> {
    if no_prefix_cache || l_start == 0 {
        return Ok(Vec::new());
    }
    gemma4_yoco_required_donors(model, l_start)
}

#[derive(Clone)]
pub(super) struct G4LocalEnv {
    pub(super) t: usize,
    pub(super) dt: Dtype,
    pub(super) swa_w: u32,
    pub(super) rope_swa: Option<(Array, Array)>,
    pub(super) rope_glo: Option<(Array, Array)>,
    pub(super) unit_v_swa: Array,
    pub(super) unit_v_glo: Array,
    pub(super) ple_all: Option<Array>,
    pub(super) ple_offset: usize,
}

type Gemma4RopeUnits = (u32, Option<(Array, Array)>, Option<(Array, Array)>, Array, Array);

fn prepare_gemma4_rope_and_units(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    t: usize,
    dt: Dtype,
) -> Result<Gemma4RopeUnits> {
    let dev = model.device;
    let swa_w = u32::try_from(g4.config.sliding_window)
        .map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let rope_swa = if g4.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(
            0, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa,
            &model.config.rope_scaling, t as u64, dev,
        )?)
    } else {
        None
    };
    let rope_glo = if g4.config.is_swa.iter().any(|&s| !s) {
        Some(crate::llama4::scaled_tables_with_freqs(
            0, t, g4.config.head_dim_global, g4.config.rope_freq_base_global,
            &model.config.rope_scaling, g4.rope_freqs_global.as_deref(), t as u64, dev,
        )?)
    } else {
        None
    };
    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    Ok((swa_w, rope_swa, rope_glo, unit_v_swa, unit_v_glo))
}

pub(super) fn prepare_gemma4_env(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
) -> Result<(Array, G4LocalEnv)> {
    let c = &model.config;
    let t = tokens.len();
    let n = model.layers.len();
    let dev = model.device;
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let dt = emb.dtype();
    let (swa_w, rope_swa, rope_glo, unit_v_swa, unit_v_glo) =
        prepare_gemma4_rope_and_units(model, g4, t, dt)?;
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;
    let ple_all = match &g4.ple {
        None => None,
        Some(ple) => {
            let t_all = ple.table.gather_tokens(tokens, 1, n, ple.dim, Some(ple.s_p), dt, dev)?;
            let proj = ple
                .model_projection
                .forward_with(&x, MatmulImpl::Exact)?
                .try_reshape(&[1, t, n, ple.dim])?;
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
    Ok((x, G4LocalEnv { t, dt, swa_w, rope_swa, rope_glo, unit_v_swa, unit_v_glo, ple_all, ple_offset: 0 }))
}

/// Build a Gemma 4 resume environment for `l_start..N`: reuses cached `ple_slice`
/// (`ple_all[:, :, l_start..N, :]`) without recomputing `embed` or `ple_table` whenever present.
pub(super) fn prepare_gemma4_env_for_resume(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    dt: Dtype,
    l_start: usize,
    ple_slice: Option<&Array>,
) -> Result<G4LocalEnv> {
    if let Some(ps) = ple_slice {
        let (swa_w, rope_swa, rope_glo, unit_v_swa, unit_v_glo) =
            prepare_gemma4_rope_and_units(model, g4, tokens.len(), dt)?;
        return Ok(G4LocalEnv {
            t: tokens.len(),
            dt,
            swa_w,
            rope_swa,
            rope_glo,
            unit_v_swa,
            unit_v_glo,
            ple_all: Some(ps.clone()),
            ple_offset: l_start,
        });
    }
    if g4.ple.is_none() {
        let (swa_w, rope_swa, rope_glo, unit_v_swa, unit_v_glo) =
            prepare_gemma4_rope_and_units(model, g4, tokens.len(), dt)?;
        return Ok(G4LocalEnv {
            t: tokens.len(),
            dt,
            swa_w,
            rope_swa,
            rope_glo,
            unit_v_swa,
            unit_v_glo,
            ple_all: None,
            ple_offset: 0,
        });
    }
    let (_, mut env) = prepare_gemma4_env(model, g4, tokens)?;
    env.dt = dt;
    Ok(env)
}

#[allow(clippy::too_many_arguments)]
fn run_gemma4_moe_with_overlay(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    layer: usize,
    open: Option<&OpenLayerParams>,
    mut captures: Option<&mut Vec<LayerRouteCapture>>,
    imatrix_taps: Option<&mut Vec<LayerImatrixTap>>,
) -> Result<Array> {
    let dt = u.dtype();
    let dev = u.device();
    let u2 = u.try_reshape(&[rows, d])?;
    let r_in = gemma4_router_input_f32(&u2, &moe.router_scale, eps)?;
    let h2 = moe.pre_ffw_norm_2.forward(&u2)?;
    let e_core = moe.router.out_features();
    let logits_f32 = split_router_logits_f32(&moe.router, &r_in, open)?;
    let (idx, w_f32) = route(&logits_f32, top_k, true, Dtype::F32)?;
    let w_route = if dt == Dtype::F32 { w_f32.clone() } else { w_f32.try_astype(dt)? };
    if let Some(ref mut caps) = captures {
        caps.push(LayerRouteCapture {
            layer,
            e_core,
            top_k,
            raw_logits_f32: logits_f32,
            idx: idx.clone(),
            weights_f32: w_f32,
        });
    }
    let hb = h2.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    let (gate_ex, up_ex, down_ex, scale_opt) = if let Some(op) = open {
        let g = Experts::Split(SplitExperts::new(moe.gate_exps.clone(), Experts::Dense { w: op.gate.clone() }, dev)?);
        let u_e = Experts::Split(SplitExperts::new(moe.up_exps.clone(), Experts::Dense { w: op.up.clone() }, dev)?);
        let dn = Experts::Split(SplitExperts::new(moe.down_exps.clone(), Experts::Dense { w: op.down.clone() }, dev)?);
        let sc = match (&moe.down_exps_scale, &op.down_exps_scale) {
            (Some(cs), Some(es)) => Some(Array::try_concatenate(&[cs, es], 0)?),
            (Some(cs), None) => Some(cs.clone()),
            _ => None,
        };
        (g, u_e, dn, sc)
    } else {
        (moe.gate_exps.clone(), moe.up_exps.clone(), moe.down_exps.clone(), moe.down_exps_scale.clone())
    };
    let g_exp = gate_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?;
    let u_exp = up_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?;
    let a_exp = geglu(&g_exp, &u_exp)?;
    if let (Some(taps), Some(op)) = (imatrix_taps, open) {
        taps.push(LayerImatrixTap {
            layer,
            e_core,
            delta_e: op.delta_e,
            idx: idx.clone(),
            h_in: hb.clone(),
            act_in: a_exp.clone(),
        });
    }
    let mut d_exp = down_ex.forward_with(&a_exp, &idx, MatmulImpl::Exact)?;
    if let Some(ref sc) = scale_opt {
        let s_e = sc
            .try_reshape(&[sc.size(), 1])?
            .try_take_rows(&idx)?
            .try_reshape(&[rows, top_k, 1])?;
        d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_e, BinaryOp::Mul)?.try_astype(dt)?;
    }
    let combined = combine(&w_route, &d_exp)?.try_reshape(u.shape())?;
    moe.post_ffw_norm_2.forward(&combined)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemma4_layer_with_overlay(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    env: &G4LocalEnv,
    x: &Array,
    i: usize,
    kv_buf: &mut [Option<(Array, Array)>],
    open: Option<&OpenLayerParams>,
    captures: Option<&mut Vec<LayerRouteCapture>>,
    imatrix_taps: Option<&mut Vec<LayerImatrixTap>>,
) -> Result<Array> {
    let c = &model.config;
    let layer = &model.layers[i];
    let gl: &Gemma4LayerExtra = &g4.layers[i];
    let (t, dt) = (env.t, env.dt);
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
    };
    let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
    let h_in = layer.input_norm.forward(x)?;
    let is_swa = g4.config.is_swa[i];
    let window = if is_swa { env.swa_w } else { 0 };
    let (cos, sin) = if is_swa {
        env.rope_swa.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE".into()))?
    } else {
        env.rope_glo.as_ref().ok_or_else(|| Error::Internal("missing global RoPE".into()))?
    };
    let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
    let is_shared = i >= g4.topology.cache_layers;
    let o = if is_shared {
        let q_only = a.qkv.forward_with(&h_in, MatmulImpl::Exact)?;
        let [yq] = q_only.as_slice() else { return Err(Error::Internal("shared-KV q yields one output".into())) };
        let q = q_norm
            .forward(&yq.try_reshape(&[1, t, c.num_heads, hd])?)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos, sin, false)?;
        let donor = g4.topology.kv_slot[i];
        let (k, v) = kv_buf.get(donor).and_then(Option::as_ref).ok_or_else(|| {
            Error::Internal(format!("Gemma 4 missing donor KV {donor} for shared layer {i}"))
        })?;
        AttnImpl::Exact.attend(&q, k, v, 1.0, AttnMask::Causal { offset: 0, window })?
    } else {
        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = a.qkv.forward_with(&h_in, MatmulImpl::Exact)?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("SWA qkv yields three outputs".into())) };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = a.qkv.forward_with(&h_in, MatmulImpl::Exact)?;
            let [yq, yk] = qk.as_slice() else { return Err(Error::Internal("k_eq_v qk yields two outputs".into())) };
            (yq.clone(), yk.clone(), yk.clone())
        };
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let unit_v = if is_swa { &env.unit_v_swa } else { &env.unit_v_glo };
        let q = q_norm.forward(&yq.try_reshape(&[1, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?.try_rope(cos, sin, false)?;
        let k = k_norm.forward(&yk.try_reshape(&[1, t, hkv, hd])?)?.try_transpose(&[0, 2, 1, 3])?.try_rope(cos, sin, false)?;
        let v = yv.try_reshape(&[1, t, hkv, hd])?.try_rms_norm(unit_v, c.rms_norm_eps)?.try_transpose(&[0, 2, 1, 3])?;
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?;
        if g4.config.num_kv_shared_layers > 0 {
            let slot = g4.topology.kv_slot[i];
            if let Some(entry) = kv_buf.get_mut(slot) {
                *entry = Some((k, v));
            }
        }
        o
    };
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * hd])?;
    let yo = a.o.forward_with(&o, MatmulImpl::Exact)?;
    let yo_norm = gl.post_attn_norm.forward(&yo)?;
    let u = x.try_binary(&yo_norm, BinaryOp::Add)?;
    let h_mlp = layer.post_attn_norm.forward(&u)?;

    let FeedForward::Dense(mlp) = &layer.mlp else {
        return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
    };
    let gu = mlp.gate_up.forward_with(&h_mlp, MatmulImpl::Exact)?;
    let [yg, yu] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
    let yd_mlp = mlp.down.forward_with(&geglu(yg, yu)?, MatmulImpl::Exact)?;

    let y_ffn = match &gl.moe {
        None => gl.post_ffn_norm.forward(&yd_mlp)?,
        Some(moe) => {
            let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
            let y2 = run_gemma4_moe_with_overlay(
                moe, &u, t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok,
                i, open, captures, imatrix_taps,
            )?;
            gl.post_ffn_norm.forward(&y1.try_binary(&y2, BinaryOp::Add)?)?
        }
    };
    let mut z = u.try_binary(&y_ffn, BinaryOp::Add)?;
    if let Some(lple) = &gl.ple {
        let ple_all = env.ple_all.as_ref().ok_or_else(|| Error::Internal("missing Gemma 4 PLE".into()))?;
        let ple_idx = i.checked_sub(env.ple_offset).ok_or_else(|| Error::Internal("Gemma 4 PLE offset > layer".into()))?;
        let ple_i = ple_all.try_slice(2, ple_idx, ple_idx + 1)?.try_reshape(&[1, t, lple.input_gate.out_features()])?;
        let gated = geglu(&lple.input_gate.forward_with(&z, MatmulImpl::Exact)?, &ple_i)?;
        let proj = lple.projection.forward_with(&gated, MatmulImpl::Exact)?;
        let normed = lple.post_norm.forward(&proj)?;
        z = z.try_binary(&normed, BinaryOp::Add)?;
    }
    if let Some(ls) = &gl.layer_output_scale {
        z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
    }
    Ok(z)
}
