//! Exact-tier WSP probes, read-only post-block residual taps, spine target resolution, covariance
//! planning, and CoW GGUF naming for `Nemotron-H` (`nemotron_h` / `nemotron_h_moe`) and `LFM2`
//! (`lfm2` / `lfm2moe`).
//!
//! Keeps 0 new module-graph edges (`nn -> {nemotron_h, steer, wsp, lora, moe}` already exist) and
//! keeps `steer`/`wsp` decoupled from `nemotron_h`/`mamba2`/`lfm2`.

use crate::moe::Experts;
use crate::nemotron_h::{NemotronHExtra, NhMixer, relu_sq};
use crate::nn::{FeedForward, Linear, LlamaModel, Projections};
use crate::steer::{
    AttentionOInputTap, AttentionWeightsTap, MlpActivationKind, MlpActivationTap,
    check_attn_o_probe_cap, check_attn_probe_cap, gather_leading_rows, push_mlp_tap_arrays,
};
use crate::wsp::ops::{ColumnTarget, PullbackKind, TargetKey};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Pinned refusal for all Nemotron-H routed `NhMixer::Moe.down` edits (even with opt-in).
pub(crate) const NH_ROUTED_EXPERT_ERR: &str =
    "wsp: routed expert down edits are not supported on Nemotron-H models";

fn nh_offloaded_expert_err(label: &str) -> Error {
    Error::Unsupported(format!(
        "wsp: exact pre-down probes are not supported for offloaded {label} experts"
    ))
}

pub(crate) fn probe_layer_count(model: &LlamaModel) -> usize {
    if let Some(nh) = &model.nemotron_h { nh.layers.len() } else { super::probes_mla::probe_layer_count(model) }
}

pub(crate) fn nh_num_layers(model: &LlamaModel) -> Option<usize> {
    model.nemotron_h.as_ref().map(|nh| nh.layers.len())
}

pub(crate) fn nh_is_lfm2(model: &LlamaModel) -> bool {
    model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some())
}

pub(crate) fn nh_is_attention_layer(model: &LlamaModel, layer: usize) -> bool {
    model.nemotron_h.as_ref().and_then(|nh| nh.layers.get(layer)).is_some_and(|b| matches!(b.mixer, NhMixer::Attention(_)))
}

pub(crate) fn nh_layer_ffn(model: &LlamaModel, layer: usize) -> Option<&FeedForward> {
    match &model.nemotron_h.as_deref()?.layers.get(layer)?.mixer {
        NhMixer::Ffn(f) => Some(f),
        _ => None,
    }
}

pub(crate) fn nh_num_experts_at_layer(model: &LlamaModel, layer: usize) -> Option<Option<usize>> {
    let nh = model.nemotron_h.as_deref()?;
    let n = if nh.config.lfm2.is_some()
        && nh.config.num_experts > 0
        && matches!(nh.layers.get(layer).map(|b| &b.mixer), Some(NhMixer::Ffn(FeedForward::Moe(_))))
    {
        Some(nh.config.num_experts)
    } else {
        None
    };
    Some(n)
}

pub(crate) fn nh_has_sigmoid_pre_input_moe(model: &LlamaModel) -> bool {
    model.nemotron_h.as_ref().is_some_and(|nh| {
        nh.layers.iter().any(|b| matches!(&b.mixer, NhMixer::Ffn(FeedForward::Moe(m)) if m.sigmoid_pre_input))
    })
}

pub(crate) fn nh_has_any_moe_layer(model: &LlamaModel) -> bool {
    model.nemotron_h.as_ref().is_some_and(|nh| {
        nh.layers.iter().any(|b| matches!(&b.mixer, NhMixer::Moe(_) | NhMixer::Ffn(FeedForward::Moe(_))))
    })
}

pub(crate) fn nh_has_any_float_moe_target(model: &LlamaModel) -> Option<bool> {
    let nh = model.nemotron_h.as_deref()?;
    if nh.config.lfm2.is_none() { return Some(false); }
    Some(nh.layers.iter().any(|b| {
        matches!(&b.mixer, NhMixer::Ffn(FeedForward::Moe(m)) if matches!(&m.down, Experts::Dense { w } if w.dtype().is_float()))
    }))
}

pub(crate) fn nh_has_any_offloaded_moe(model: &LlamaModel) -> bool {
    model.nemotron_h.as_ref().is_some_and(|nh| {
        nh.config.lfm2.is_some()
            && nh.layers.iter().any(|b| matches!(&b.mixer, NhMixer::Ffn(FeedForward::Moe(m)) if matches!(&m.down, Experts::Offloaded(_))))
    })
}

pub(crate) fn nh_has_any_float_wsp_target(model: &LlamaModel) -> Option<bool> {
    let nh = model.nemotron_h.as_deref()?;
    let is_fl = |l: &Linear| matches!(l, Linear::Dense { w, .. } if w.dtype().is_float());
    let is_fe = |e: &Experts| matches!(e, Experts::Dense { w } if w.dtype().is_float());
    Some(nh.layers.iter().any(|b| match &b.mixer {
        NhMixer::Attention(a) => is_fl(&a.o),
        NhMixer::Mamba(_) | NhMixer::Conv(_) => b.mixer.linear_out_proj().is_some_and(is_fl),
        NhMixer::Mlp { down, .. } => is_fl(down),
        NhMixer::Moe(m) => is_fl(&m.shared_down),
        NhMixer::Ffn(FeedForward::Dense(mlp)) => is_fl(&mlp.down),
        NhMixer::Ffn(FeedForward::Moe(m)) => is_fe(&m.down) || m.shared.as_ref().is_some_and(|sh| is_fl(&sh.mlp.down)),
    }))
}

pub(crate) fn nh_attn_head_geometry(model: &LlamaModel, layer: usize) -> Option<Result<(usize, usize)>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let blk = nh.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range for model with {} layers", nh.layers.len()))
        })?;
        if !matches!(blk.mixer, NhMixer::Attention(_)) {
            return Err(Error::Unsupported(format!("layer {layer} is NhMixer::{:?} (no AttnOut o_proj)", blk.mixer.kind())));
        }
        Ok((model.config.num_heads, model.config.head_dim))
    })())
}

pub(crate) fn resolve_nh_column_target(
    model: &LlamaModel,
    layer: usize,
    target: ColumnTarget,
) -> Option<Result<(&Linear, TargetKey, PullbackKind)>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let blk = nh.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range for model with {} layers", nh.layers.len()))
        })?;
        match target {
            ColumnTarget::AttnOut => match &blk.mixer {
                NhMixer::Attention(a) => Ok((&a.o, TargetKey::AttnOut(layer), PullbackKind::AttnOut)),
                other => Err(Error::Unsupported(format!("layer {layer} is NhMixer::{:?} (no AttnOut o_proj)", other.kind()))),
            },
            ColumnTarget::LinearAttnOut => match blk.mixer.linear_out_proj() {
                Some(out_proj) => Ok((out_proj, TargetKey::LinearAttnOut(layer), PullbackKind::AttnOut)),
                None => Err(Error::Unsupported(format!("layer {layer} is NhMixer::{:?} (no linear_attn.out_proj)", blk.mixer.kind()))),
            },
            ColumnTarget::DenseMlp => match &blk.mixer {
                NhMixer::Mlp { down, .. } => Ok((down, TargetKey::DenseMlp(layer), PullbackKind::DenseMlp)),
                NhMixer::Ffn(FeedForward::Dense(mlp)) => Ok((&mlp.down, TargetKey::DenseMlp(layer), PullbackKind::DenseMlp)),
                _ => Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Dense"))),
            },
            ColumnTarget::SharedExpert => match &blk.mixer {
                NhMixer::Moe(m) => Ok((&m.shared_down, TargetKey::SharedExpert(layer), PullbackKind::SharedExpert)),
                NhMixer::Ffn(FeedForward::Moe(m)) => {
                    let sh = m.shared.as_ref().ok_or_else(|| Error::InvalidArgument(format!("layer {layer} MoE has no shared_expert")))?;
                    Ok((&sh.mlp.down, TargetKey::SharedExpert(layer), PullbackKind::SharedExpert))
                }
                _ => Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe"))),
            },
        }
    })())
}

pub(crate) fn resolve_nh_expert_target(
    model: &LlamaModel,
    layer: usize,
    expert: usize,
) -> Option<Result<(&Experts, TargetKey, PullbackKind)>> {
    let nh = model.nemotron_h.as_deref()?;
    if nh.config.lfm2.is_none() {
        return Some(Err(Error::Unsupported(NH_ROUTED_EXPERT_ERR.into())));
    }
    Some((|| {
        let blk = nh.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range for model with {} layers", nh.layers.len()))
        })?;
        let NhMixer::Ffn(FeedForward::Moe(moe)) = &blk.mixer else {
            return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
        };
        if matches!(moe.down, Experts::Offloaded(_))
            || matches!(moe.gate, Experts::Offloaded(_))
            || matches!(moe.up, Experts::Offloaded(_))
        {
            return Err(nh_offloaded_expert_err(nh.config.label()));
        }
        Ok((&moe.down, TargetKey::MoeDown(layer, expert), PullbackKind::StandardMoeDown))
    })())
}

pub(crate) fn push_nh_fingerprint_arrays<'a>(model: &'a LlamaModel, arrays: &mut Vec<&'a Array>) {
    if let Some(nh) = model.nemotron_h.as_deref() {
        nh.push_wsp_fingerprint_arrays(arrays);
    }
}

pub(crate) fn collect_nh_quant_weights(
    model: &LlamaModel,
) -> (Vec<&Linear>, Vec<&Projections>, Vec<&Experts>) {
    let (mut lins, mut projs, mut exps) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(nh) = model.nemotron_h.as_deref() {
        nh.collect_quant_weights(&mut lins, &mut projs, &mut exps);
    }
    (lins, projs, exps)
}

pub(crate) fn detach_nh_mapped_float_wsp_targets_for(
    model: &mut LlamaModel,
    layers: Option<&[usize]>,
    attn: bool,
    moe: bool,
) -> Result<usize> {
    match model.nemotron_h.as_deref_mut() {
        Some(nh) => nh.detach_mapped_float_wsp_targets_for(layers, attn, moe),
        None => Ok(0),
    }
}

pub(crate) enum NhCovPlan {
    Dense { layer: usize, d_ff: usize },
    Moe { layer: usize, num_experts: usize, d_ff_exp: usize, sigmoid_pre_input: bool },
}

pub(crate) fn plan_nh_cov_layers(
    model: &LlamaModel,
    want_dense: bool,
    want_moe: bool,
    layer_list: &[usize],
    explicit: bool,
) -> Option<Result<Vec<NhCovPlan>>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let mut plans = Vec::with_capacity(layer_list.len());
        for &l in layer_list {
            let blk = &nh.layers[l];
            match &blk.mixer {
                NhMixer::Attention(_) | NhMixer::Mamba(_) | NhMixer::Conv(_) => {
                    if explicit {
                        return Err(Error::InvalidArgument(format!("wsp build-cov: layer {l} is {:?} (no MLP/MoE sublayer)", blk.mixer.kind())));
                    }
                }
                NhMixer::Moe(_) => {
                    if explicit {
                        if want_dense && !want_moe {
                            return Err(Error::InvalidArgument(format!("wsp build-cov: --target dense refused on MoE layer {l}")));
                        }
                        return Err(Error::Unsupported(NH_ROUTED_EXPERT_ERR.into()));
                    }
                }
                NhMixer::Mlp { down, .. } | NhMixer::Ffn(FeedForward::Dense(crate::nn::Mlp { down, .. })) => {
                    if want_moe && !want_dense {
                        if explicit {
                            return Err(Error::InvalidArgument(format!("wsp build-cov: --target moe refused on dense layer {l}")));
                        }
                        continue;
                    }
                    let Linear::Dense { w, .. } = down else {
                        return Err(Error::Unsupported(format!("wsp build-cov: layer {l} dense down_proj requires Linear::Dense")));
                    };
                    let &[_, d_ff] = w.shape() else { return Err(Error::Internal("expected 2-D dense weight".into())); };
                    plans.push(NhCovPlan::Dense { layer: l, d_ff });
                }
                NhMixer::Ffn(FeedForward::Moe(moe)) => {
                    if want_dense && !want_moe {
                        if explicit {
                            return Err(Error::InvalidArgument(format!("wsp build-cov: --target dense refused on MoE layer {l}")));
                        }
                        continue;
                    }
                    if matches!(moe.down, Experts::Offloaded(_)) {
                        return Err(nh_offloaded_expert_err(nh.config.label()));
                    }
                    let Experts::Dense { w } = &moe.down else {
                        return Err(Error::Unsupported(format!("wsp build-cov: layer {l} MoE down requires float Experts::Dense")));
                    };
                    let &[num_e, _, d_ff_exp] = w.shape() else { return Err(Error::Internal("expected 3-D expert weight".into())); };
                    plans.push(NhCovPlan::Moe { layer: l, num_experts: num_e, d_ff_exp, sigmoid_pre_input: moe.sigmoid_pre_input });
                }
            }
        }
        if plans.is_empty() {
            return Err(Error::InvalidArgument("wsp build-cov: no matching FFN layers in model".into()));
        }
        Ok(plans)
    })())
}

pub(crate) fn validate_nh_gguf_arch(model: &LlamaModel, arch: &str) -> Result<()> {
    let Some(nh) = model.nemotron_h.as_deref() else {
        return Ok(());
    };
    if nh.config.lfm2.is_some() {
        if !matches!(arch, "lfm2" | "lfm2moe") {
            return Err(Error::Unsupported(format!(
                "save_patched_gguf_cow: expected LFM2 general.architecture, got {arch:?}"
            )));
        }
    } else if !matches!(arch, "nemotron_h" | "nemotron_h_moe") {
        return Err(Error::Unsupported(format!(
            "save_patched_gguf_cow: expected Nemotron-H general.architecture, got {arch:?}"
        )));
    }
    Ok(())
}

pub(crate) fn resolve_nh_gguf_target(model: &LlamaModel, key: TargetKey, arch: &str) -> Option<Result<String>> {
    let nh = model.nemotron_h.as_deref()?;
    if let Err(e) = validate_nh_gguf_arch(model, arch) {
        return Some(Err(e));
    }
    let is_lfm2 = nh.config.lfm2.is_some();
    let b = if is_lfm2 { key.layer() / 2 } else { key.layer() };
    Some(match key {
        TargetKey::AttnOut(_) => Ok(format!("blk.{b}.attn_output.weight")),
        TargetKey::LinearAttnOut(_) => Ok(if is_lfm2 { format!("blk.{b}.shortconv.out_proj.weight") } else { format!("blk.{b}.ssm_out.weight") }),
        TargetKey::DenseMlp(_) => Ok(format!("blk.{b}.ffn_down.weight")),
        TargetKey::SharedExpert(_) => Ok(format!("blk.{b}.ffn_down_shexp.weight")),
        TargetKey::MoeDown(_, _) if is_lfm2 => Ok(format!("blk.{b}.ffn_down_exps.weight")),
        TargetKey::MoeDown(_, _) => Err(Error::Unsupported(NH_ROUTED_EXPERT_ERR.into())),
        _ => Err(Error::Unsupported(format!("save_patched_gguf_cow: unsupported target {key:?} on {}", nh.config.label()))),
    })
}

fn nh_probe_dtype(model: &LlamaModel, nh: &NemotronHExtra) -> Dtype {
    if nh.config.lfm2.is_some() { Dtype::F32 } else { model.activation_dtype() }
}

/// Exact T2 full-key-axis `[H, Q, T]` post-softmax attention weights for NH/LFM2 with additive
/// causal `+0/-Inf` masking over `[0, T)` (matching `reference::attention::attention_row`).
fn exact_nh_attention_weights(
    q: &Array,
    k: &Array,
    head_dim: usize,
    num_kv_heads: usize,
    scale: f32,
    query_positions: &[usize],
    layer: usize,
) -> Result<AttentionWeightsTap> {
    let (h, t, d) = (q.shape()[1], q.shape()[2], q.shape()[3]);
    let (g, dt, dev) = (h / num_kv_heads, q.dtype(), q.device());
    let (q_len, p_min, p_max) = (query_positions.len(), query_positions[0], query_positions[query_positions.len() - 1]);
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
    let q5 = q_sub.try_reshape(&[1, num_kv_heads, g, q_len, d])?;
    let k5 = k.try_reshape(&[1, num_kv_heads, 1, t, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let s = q5.try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?.try_binary(&sc, BinaryOp::Mul)?;
    let mut mask_vals = vec![f32::NEG_INFINITY; q_len * t];
    for (qi, &p) in query_positions.iter().enumerate() {
        mask_vals[qi * t..=qi * t + p].fill(0.0);
    }
    let mask_dt = Array::from_slice(&mask_vals, &[q_len, t], dev)?.try_astype(dt)?;
    let weights = s.try_binary(&mask_dt, BinaryOp::Add)?.try_softmax(-1)?.try_reshape(&[h, q_len, t])?;
    Ok(AttentionWeightsTap { layer, head_dim, num_kv_heads, key_offset: 0, weights })
}

pub(crate) fn try_probe_attention_weights(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], query_positions: &[usize], max_layers_per_pass: usize,
) -> Option<Result<Vec<Option<AttentionWeightsTap>>>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let (c, n, t) = (&model.config, nh.layers.len(), tokens.len());
        let dt_cap = nh_probe_dtype(model, nh);
        let mut tap_mask = vec![false; n];
        let mut stop_at: Option<usize> = None;
        for &l in layers {
            if matches!(nh.layers[l].mixer, NhMixer::Attention(_)) {
                check_attn_probe_cap(l, c.num_heads, query_positions.len(), t, dt_cap)?;
                tap_mask[l] = true;
                stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
            }
        }
        let Some(stop_at) = stop_at else { return Ok(vec![None; layers.len()]); };
        let (mut x, dt, rope) = nh.init_probe_stream(model, tokens)?;
        let (scale, mm) = (1.0 / (c.head_dim as f32).sqrt(), MatmulImpl::Exact);
        let (mut captured, mut pending, mut since_flush): (Vec<Option<AttentionWeightsTap>>, Vec<usize>, usize) = (vec![None; n], Vec::new(), 0);
        for (i, blk) in nh.layers.iter().enumerate().take(stop_at + 1) {
            let h = blk.norm.forward(&x)?;
            let out = match &blk.mixer {
                NhMixer::Attention(a) => {
                    let (q, k, v) = NemotronHExtra::attention_qkv_exact(c, a, &h, rope.as_ref(), mm, nh.config.label())?;
                    if tap_mask[i] {
                        captured[i] = Some(exact_nh_attention_weights(&q, &k, c.head_dim, c.num_kv_heads, scale, query_positions, i)?);
                        pending.push(i);
                    }
                    if i == stop_at { break; }
                    let o = AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window: 0 })?
                        .try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                    a.o.forward_with(&o, mm)?
                }
                other => nh.run_prefix_mixer(c, other, &h, t, rope.as_ref(), mm)?,
            };
            x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let roots: Vec<&Array> = std::iter::once(&x).chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|t| &t.weights))).collect();
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|t| &t.weights)).collect();
            crate::eval(&roots)?;
        }
        Ok(layers.iter().map(|&l| captured[l].clone()).collect())
    })())
}

pub(crate) fn try_probe_attention_o_inputs(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], token_positions: Option<&[usize]>, max_layers_per_pass: usize,
) -> Option<Result<Vec<Option<AttentionOInputTap>>>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let (c, n, t) = (&model.config, nh.layers.len(), tokens.len());
        let (q_len, dt_cap) = (token_positions.map_or(t, <[usize]>::len), nh_probe_dtype(model, nh));
        let mut tap_mask = vec![false; n];
        let mut stop_at: Option<usize> = None;
        for &l in layers {
            let width = match &nh.layers[l].mixer {
                NhMixer::Attention(_) => Some(c.num_heads * c.head_dim),
                other => other.linear_out_geometry().map(|(h, hd)| h * hd),
            };
            if let Some(w) = width {
                check_attn_o_probe_cap(l, q_len, w, dt_cap)?;
                tap_mask[l] = true;
                stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
            }
        }
        let Some(stop_at) = stop_at else { return Ok(vec![None; layers.len()]); };
        let (mut x, dt, rope) = nh.init_probe_stream(model, tokens)?;
        let (scale, mm) = (1.0 / (c.head_dim as f32).sqrt(), MatmulImpl::Exact);
        let (mut captured, mut pending, mut since_flush): (Vec<Option<AttentionOInputTap>>, Vec<usize>, usize) = (vec![None; n], Vec::new(), 0);
        for (i, blk) in nh.layers.iter().enumerate().take(stop_at + 1) {
            let h = blk.norm.forward(&x)?;
            let out = match &blk.mixer {
                NhMixer::Attention(a) if tap_mask[i] => {
                    let (q, k, v) = NemotronHExtra::attention_qkv_exact(c, a, &h, rope.as_ref(), mm, nh.config.label())?;
                    let width = c.num_heads * c.head_dim;
                    let o_flat = AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window: 0 })?
                        .try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, width])?;
                    let o_input = gather_leading_rows(&o_flat.try_reshape(&[t, width])?, token_positions)?;
                    captured[i] = Some(AttentionOInputTap { layer: i, num_heads: c.num_heads, head_dim: c.head_dim, o_input });
                    pending.push(i);
                    if i == stop_at { break; }
                    a.o.forward_with(&o_flat, mm)?
                }
                NhMixer::Mamba(_) | NhMixer::Conv(_) if tap_mask[i] => {
                    let Some((o_flat, nh_h, nh_hd)) = blk.mixer.out_input_exact(&h)? else {
                        return Err(Error::Internal("missing recurrent out_input_exact".into()));
                    };
                    let o_input = gather_leading_rows(&o_flat.try_reshape(&[t, nh_h * nh_hd])?, token_positions)?;
                    captured[i] = Some(AttentionOInputTap { layer: i, num_heads: nh_h, head_dim: nh_hd, o_input });
                    pending.push(i);
                    if i == stop_at { break; }
                    blk.mixer.linear_out_proj().ok_or_else(|| Error::Internal("missing recurrent out_proj".into()))?.forward_with(&o_flat, mm)?
                }
                other => nh.run_prefix_mixer(c, other, &h, t, rope.as_ref(), mm)?,
            };
            x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let roots: Vec<&Array> = std::iter::once(&x).chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|t| &t.o_input))).collect();
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|t| &t.o_input)).collect();
            crate::eval(&roots)?;
        }
        Ok(layers.iter().map(|&l| captured[l].clone()).collect())
    })())
}

pub(crate) fn try_probe_mlp_activations(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], token_positions: Option<&[usize]>, max_layers_per_pass: usize,
) -> Option<Result<Vec<MlpActivationTap>>> {
    let nh = model.nemotron_h.as_deref()?;
    Some((|| {
        let (c, n, t) = (&model.config, nh.layers.len(), tokens.len());
        let (mut tap_mask, mut stop_at) = (vec![false; n], 0usize);
        for &l in layers {
            match &nh.layers[l].mixer {
                NhMixer::Mlp { .. } | NhMixer::Ffn(FeedForward::Dense(_)) => {}
                NhMixer::Moe(m) if matches!(m.down, Experts::Offloaded(_)) || matches!(m.up, Experts::Offloaded(_)) => {
                    return Err(nh_offloaded_expert_err(nh.config.label()));
                }
                NhMixer::Moe(_) => {}
                NhMixer::Ffn(FeedForward::Moe(m)) if matches!(m.down, Experts::Offloaded(_)) || matches!(m.gate, Experts::Offloaded(_)) || matches!(m.up, Experts::Offloaded(_)) => {
                    return Err(nh_offloaded_expert_err(nh.config.label()));
                }
                NhMixer::Ffn(FeedForward::Moe(_)) => {}
                other => return Err(Error::InvalidArgument(format!("mlp_activations_at: layer {l} is {:?} (no MLP/MoE sublayer)", other.kind()))),
            }
            tap_mask[l] = true;
            stop_at = stop_at.max(l);
        }
        let (mut x, dt, rope) = nh.init_probe_stream(model, tokens)?;
        let mm = MatmulImpl::Exact;
        let (mut captured, mut pending, mut since_flush): (Vec<Option<MlpActivationTap>>, Vec<usize>, usize) = (vec![None; n], Vec::new(), 0);
        for (i, blk) in nh.layers.iter().enumerate().take(stop_at + 1) {
            let h = blk.norm.forward(&x)?;
            let stop_here = i == stop_at;
            let out = if tap_mask[i] {
                match &blk.mixer {
                    NhMixer::Mlp { up, down } => {
                        let act = relu_sq(&up.forward_with(&h, mm)?)?;
                        let gathered = gather_leading_rows(&act.try_reshape(&[t, up.out_features()])?, token_positions)?;
                        captured[i] = Some(MlpActivationTap { layer: i, kind: MlpActivationKind::Dense { act: gathered } });
                        pending.push(i);
                        if stop_here { break; }
                        down.forward_with(&act, mm)?
                    }
                    NhMixer::Moe(m) => {
                        let (idx, w, a, sh_act, yd) = NemotronHExtra::moe_probed_exact(m, &h, t, c.hidden_size, stop_here)?;
                        captured[i] = Some(MlpActivationTap {
                            layer: i,
                            kind: MlpActivationKind::Moe {
                                idx: gather_leading_rows(&idx, token_positions)?,
                                weights: gather_leading_rows(&w, token_positions)?,
                                expert_act: gather_leading_rows(&a, token_positions)?,
                                shared_act: Some(gather_leading_rows(&sh_act, token_positions)?),
                                shared_gate: None,
                            },
                        });
                        pending.push(i);
                        if stop_here { break; }
                        yd.ok_or_else(|| Error::Internal("missing NhMoe output".into()))?
                    }
                    NhMixer::Ffn(ffn) => {
                        let (yd, tap) = crate::lora::feed_forward_probed_direct(ffn, i, &h.try_reshape(&[t, c.hidden_size])?, true, stop_here, token_positions)?;
                        if let Some(t_cap) = tap { captured[i] = Some(t_cap); pending.push(i); }
                        if stop_here { break; }
                        yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?.try_reshape(&[1, t, c.hidden_size])?
                    }
                    _ => return Err(Error::Internal("validated FFN layer became non-FFN".into())),
                }
            } else {
                nh.run_prefix_mixer(c, &blk.mixer, &h, t, rope.as_ref(), mm)?
            };
            x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() * 4);
                roots.push(&x);
                for &idx in &pending { if let Some(tap) = &captured[idx] { push_mlp_tap_arrays(tap, &mut roots); } }
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let mut roots: Vec<&Array> = Vec::with_capacity(pending.len() * 4);
            for &idx in &pending { if let Some(tap) = &captured[idx] { push_mlp_tap_arrays(tap, &mut roots); } }
            crate::eval(&roots)?;
        }
        layers.iter().map(|&l| captured[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped MLP layer {l}")))).collect()
    })())
}

/// Read-only post-block residual tap (`hidden_states_at` / `hidden_states_at_exact`) for
/// Nemotron-H and LFM2: taps `x` immediately after block `i`'s residual `Add`, before block
/// `i + 1`'s pre-norm (including before LFM2's FFN norm) or terminal norm.
pub(crate) fn tap_nh_hidden_states(
    model: &LlamaModel, tokens: &[u32], layers: &[usize], force_exact: bool,
) -> Result<Vec<Array>> {
    let nh = model.nemotron_h.as_deref().ok_or_else(|| Error::Internal("tap_nh_hidden_states called on non-NH model".into()))?;
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(format!("LoRA adapters are not yet supported on {} models", nh.config.label())));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!("residual steering is not yet supported on {} models", nh.config.label())));
    }
    if tokens.is_empty() {
        return Err(Error::InvalidArgument(if force_exact { "hidden_states_at_exact needs at least one token" } else { "hidden_states_at needs at least one token" }.into()));
    }
    if layers.is_empty() { return Ok(vec![]); }
    let (c, n, t) = (&model.config, nh.layers.len(), tokens.len());
    let (mut mask, mut stop_at) = (vec![false; n], 0usize);
    for &l in layers {
        if l >= n { return Err(Error::InvalidArgument(format!("layer {l} out of range for model with {n} layers"))); }
        mask[l] = true;
        stop_at = stop_at.max(l);
    }
    let (mut x, dt, rope) = nh.init_probe_stream(model, tokens)?;
    let mm = MatmulImpl::Exact;
    let mut captured: Vec<Option<Array>> = vec![None; n];
    for (i, blk) in nh.layers.iter().enumerate().take(stop_at + 1) {
        let h = blk.norm.forward(&x)?;
        let out = nh.run_prefix_mixer(c, &blk.mixer, &h, t, rope.as_ref(), mm)?;
        x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
        if mask[i] { captured[i] = Some(x.try_reshape(&[t, c.hidden_size])?); }
        if t > 1 {
            let mut roots = vec![&x];
            if let Some(ref cap) = captured[i] { roots.push(cap); }
            crate::eval(&roots)?;
        }
    }
    layers.iter().map(|&l| captured[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped layer {l}")))).collect()
}
