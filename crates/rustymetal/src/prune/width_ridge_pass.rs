//! Rolling `BF16` `H_l` layer-by-layer calibration loop and in-place sequential compensation for
//! `prune width-ridge`.

use super::width_ridge::{MICROBATCH_TOKENS, WidthRidgeOptions};
use super::width_ridge_arch::{
    ActKind, deepseek2_mixer_u, embed_initial_chunk, gemma4_mixer_u_and_hmlp, generic_mixer_u,
    load_h_chunk, nemotron_non_dense_step, store_bf16_checked,
};
use super::width_ridge_inspect::CheckpointSpec;
use super::width_ridge_io::CheckpointWriter;
use super::width_ridge_solve::solve_and_prune_one_dense_layer;
use crate::gemma4::{geglu, run_gemma4_moe_mode};
use crate::gguf_write::check_interrupt;
use crate::nemotron_h::{NhMixer, relu_sq};
use crate::nn::{Attention, FeedForward, Linear, LlamaModel, Mixer, Mlp, Projections};
use crate::{Array, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

fn release_completed_standard_layer(model: &mut LlamaModel, i: usize, dev: Device) -> Result<()> {
    let dummy = Array::scalar(0.0, dev)?;
    let dummy_lin = Linear::Dense { w: dummy.clone(), bias: None };
    model.layers[i].mixer = Mixer::Attention(Attention {
        qkv: Projections::Separate(Vec::new()),
        o: dummy_lin.clone(),
        q_norm: None,
        k_norm: None,
        output_gate: false,
    });
    model.layers[i].mlp = FeedForward::Dense(Mlp {
        gate_up: Projections::Separate(Vec::new()),
        down: dummy_lin,
    });
    model.layers[i].input_norm.weight = dummy.clone();
    model.layers[i].post_attn_norm.weight = dummy;
    if let Some(g4) = model.gemma4.as_deref_mut() {
        g4.layers[i].moe = None;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_width_ridge_layers(
    model: &mut LlamaModel,
    spec: &CheckpointSpec,
    valid_ids: &[u32],
    keep_dim: usize,
    strip_rows: usize,
    opts: &WidthRidgeOptions,
    writer: &mut CheckpointWriter,
) -> Result<()> {
    if model.gemma4.as_ref().is_some_and(|g| g.config.has_ple_or_kv_sharing()) {
        return Err(Error::Unsupported(
            "width-ridge: Gemma 4 PLE / shared-KV models are not supported".into(),
        ));
    }
    if model.deepseek41.is_some() {
        return Err(Error::Unsupported("width-ridge: DeepSeek-V4.1 models are not supported".into()));
    }
    if model.nemochonk.is_some() {
        return Err(Error::Unsupported(
            "width-ridge: NemoChonk models are not supported".into(),
        ));
    }
    if model.nanbeige.is_some()
        || model.inkling2.is_some()
        || model.qwen4.is_some()
        || model.glm5.is_some()
        || model.llama4.is_some()
        || model.gpt_oss.is_some()
    {
        return Err(Error::Unsupported(
            "width-ridge: architecture does not support single-stream dense MLP width pruning"
                .into(),
        ));
    }

    let dev = model.device;
    let d_model = model.config.hidden_size;
    let n_eff = valid_ids.len();
    let act_dt = embed_initial_chunk(model, &valid_ids[..1])?.dtype();

    let mut h_bf16 = vec![0u16; n_eff * d_model];
    let mut scratch_f32 = Vec::new();
    let mut scratch_aux = Vec::new();
    let mut scratch_u16 = Vec::new();

    let mut t0 = 0usize;
    while t0 < n_eff {
        check_interrupt()?;
        let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
        let x0 = embed_initial_chunk(model, &valid_ids[t0..t1])?;
        store_bf16_checked(
            &x0,
            &mut h_bf16[t0 * d_model..t1 * d_model],
            &mut scratch_f32,
            &mut scratch_u16,
            "embedding",
            0,
            "embed_tokens.weight",
        )?;
        t0 = t1;
    }
    if opts.low_mem {
        model.lm_head = None;
    }

    // 1. Nemotron-H / LFM2 block stack.
    if model.nemotron_h.is_some() {
        let is_lfm2 = model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some());
        let nh_len = model.nemotron_h.as_ref().map_or(0, |nh| nh.layers.len());
        for nh_i in 0..nh_len {
            check_interrupt()?;
            let blk_id = if is_lfm2 { nh_i / 2 } else { nh_i };
            let is_dense = model.nemotron_h.as_ref().is_some_and(|nh| {
                matches!(
                    &nh.layers[nh_i].mixer,
                    NhMixer::Mlp { .. } | NhMixer::Ffn(FeedForward::Dense(_))
                )
            });
            if !is_dense {
                let nh = model
                    .nemotron_h
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost nh".into()))?;
                let mut t0 = 0usize;
                while t0 < n_eff {
                    check_interrupt()?;
                    let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                    let b_len = t1 - t0;
                    let x_in = load_h_chunk(
                        &h_bf16[t0 * d_model..t1 * d_model],
                        b_len,
                        d_model,
                        act_dt,
                        dev,
                    )?;
                    let x_out = nemotron_non_dense_step(model, nh, nh_i, &x_in)?;
                    store_bf16_checked(
                        &x_out,
                        &mut h_bf16[t0 * d_model..t1 * d_model],
                        &mut scratch_f32,
                        &mut scratch_u16,
                        "forward",
                        blk_id,
                        "mixer",
                    )?;
                    t0 = t1;
                }
                continue;
            }

            let file_info = spec.dense_layers.get(&blk_id).ok_or_else(|| {
                Error::Internal(format!(
                    "width-ridge: missing file spec for dense block {blk_id}"
                ))
            })?;
            let (payload, pruned_mlp, pruned_nh) = {
                let nh = model
                    .nemotron_h
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost nh".into()))?;
                let blk = &nh.layers[nh_i];
                let (act_kind, mlp_opt, ud_opt) = match &blk.mixer {
                    NhMixer::Mlp { up, down } => (ActKind::ReluSq, None, Some((up, down))),
                    NhMixer::Ffn(FeedForward::Dense(m)) => (ActKind::Swiglu, Some(m), None),
                    _ => return Err(Error::Internal("unexpected NhMixer".into())),
                };
                solve_and_prune_one_dense_layer(
                    act_kind,
                    mlp_opt,
                    ud_opt,
                    file_info,
                    blk_id,
                    d_model,
                    spec.old_d_ff,
                    keep_dim,
                    n_eff,
                    strip_rows,
                    dev,
                    opts,
                    None,
                    &mut scratch_f32,
                    &mut scratch_aux,
                    &mut scratch_u16,
                    |s0, s1| {
                        let b_len = s1 - s0;
                        let x_in = load_h_chunk(
                            &h_bf16[s0 * d_model..s1 * d_model],
                            b_len,
                            d_model,
                            act_dt,
                            dev,
                        )?;
                        blk.norm.forward(&x_in)?.try_reshape(&[b_len, d_model])
                    },
                )?
            };

            {
                let nh = model
                    .nemotron_h
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost nh".into()))?;
                let blk = &nh.layers[nh_i];
                let mut t0 = 0usize;
                while t0 < n_eff {
                    check_interrupt()?;
                    let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                    let b_len = t1 - t0;
                    let x_in = load_h_chunk(
                        &h_bf16[t0 * d_model..t1 * d_model],
                        b_len,
                        d_model,
                        act_dt,
                        dev,
                    )?;
                    let h_n = blk.norm.forward(&x_in)?.try_reshape(&[b_len, d_model])?;
                    let yd = if let Some((ref up_s, ref down_s)) = pruned_nh {
                        let z = relu_sq(&up_s.forward_with(&h_n, MatmulImpl::Exact)?)?;
                        down_s.forward_with(&z, MatmulImpl::Exact)?
                    } else if let Some(ref m_s) = pruned_mlp {
                        m_s.forward_with(&h_n, MatmulImpl::Exact)?
                    } else {
                        return Err(Error::Internal("missing pruned Nh block".into()));
                    };
                    let x_out = x_in.try_binary(
                        &yd.try_reshape(&[1, b_len, d_model])?.try_astype(act_dt)?,
                        BinaryOp::Add,
                    )?;
                    store_bf16_checked(
                        &x_out,
                        &mut h_bf16[t0 * d_model..t1 * d_model],
                        &mut scratch_f32,
                        &mut scratch_u16,
                        "pruned_forward",
                        blk_id,
                        &file_info.down_tensor_name,
                    )?;
                    t0 = t1;
                }
            }
            writer.on_layer_solved(blk_id, payload)?;
            if opts.low_mem
                && let Some(nh) = model.nemotron_h.as_deref_mut()
            {
                let dummy = Array::scalar(0.0, dev)?;
                let dummy_lin = Linear::Dense { w: dummy, bias: None };
                nh.layers[nh_i].mixer = NhMixer::Mlp { up: dummy_lin.clone(), down: dummy_lin };
            }
        }
        return Ok(());
    }

    // 2. DeepSeek2 (`model.deepseek2.is_some()`): MLA + leading dense / trailing MoE layers.
    if model.deepseek2.is_some() {
        let ds_len = model.deepseek2.as_ref().map_or(0, |ds| ds.layers.len());
        for i in 0..ds_len {
            check_interrupt()?;
            let is_dense = model
                .deepseek2
                .as_ref()
                .is_some_and(|ds| matches!(ds.layers[i].mlp, FeedForward::Dense(_)));
            if !is_dense {
                let ds = model
                    .deepseek2
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost ds".into()))?;
                let mut t0 = 0usize;
                while t0 < n_eff {
                    check_interrupt()?;
                    let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                    let b_len = t1 - t0;
                    let x_in = load_h_chunk(
                        &h_bf16[t0 * d_model..t1 * d_model],
                        b_len,
                        d_model,
                        act_dt,
                        dev,
                    )?;
                    let u = deepseek2_mixer_u(model, ds, i, &x_in)?;
                    let hn = ds.layers[i].post_attn_norm.forward(&u)?;
                    let yd = ds.layers[i].mlp.forward_with(&hn, MatmulImpl::Exact)?;
                    let x_out = u.try_binary(&yd, BinaryOp::Add)?;
                    store_bf16_checked(
                        &x_out,
                        &mut h_bf16[t0 * d_model..t1 * d_model],
                        &mut scratch_f32,
                        &mut scratch_u16,
                        "forward",
                        i,
                        "moe",
                    )?;
                    t0 = t1;
                }
                continue;
            }
            let file_info = spec.dense_layers.get(&i).ok_or_else(|| {
                Error::Internal(format!(
                    "width-ridge: missing file spec for DeepSeek2 layer {i}"
                ))
            })?;
            let (payload, pruned_mlp) = {
                let ds = model
                    .deepseek2
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost ds".into()))?;
                let FeedForward::Dense(ref mlp) = ds.layers[i].mlp else {
                    return Err(Error::Internal("expected dense DeepSeek2 layer".into()));
                };
                let (p, pm, _) = solve_and_prune_one_dense_layer(
                    ActKind::Swiglu,
                    Some(mlp),
                    None,
                    file_info,
                    i,
                    d_model,
                    spec.old_d_ff,
                    keep_dim,
                    n_eff,
                    strip_rows,
                    dev,
                    opts,
                    None,
                    &mut scratch_f32,
                    &mut scratch_aux,
                    &mut scratch_u16,
                    |s0, s1| {
                        let b_len = s1 - s0;
                        let x_in = load_h_chunk(
                            &h_bf16[s0 * d_model..s1 * d_model],
                            b_len,
                            d_model,
                            act_dt,
                            dev,
                        )?;
                        let u = deepseek2_mixer_u(model, ds, i, &x_in)?;
                        ds.layers[i].post_attn_norm.forward(&u)?.try_reshape(&[b_len, d_model])
                    },
                )?;
                (p, pm.ok_or_else(|| Error::Internal("missing pruned Mlp".into()))?)
            };
            {
                let ds = model
                    .deepseek2
                    .as_deref()
                    .ok_or_else(|| Error::Internal("lost ds".into()))?;
                let mut t0 = 0usize;
                while t0 < n_eff {
                    check_interrupt()?;
                    let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                    let b_len = t1 - t0;
                    let x_in = load_h_chunk(
                        &h_bf16[t0 * d_model..t1 * d_model],
                        b_len,
                        d_model,
                        act_dt,
                        dev,
                    )?;
                    let u = deepseek2_mixer_u(model, ds, i, &x_in)?;
                    let hn =
                        ds.layers[i].post_attn_norm.forward(&u)?.try_reshape(&[b_len, d_model])?;
                    let yd = pruned_mlp
                        .forward_with(&hn, MatmulImpl::Exact)?
                        .try_reshape(&[1, b_len, d_model])?;
                    let x_out = u.try_binary(&yd, BinaryOp::Add)?;
                    store_bf16_checked(
                        &x_out,
                        &mut h_bf16[t0 * d_model..t1 * d_model],
                        &mut scratch_f32,
                        &mut scratch_u16,
                        "pruned_forward",
                        i,
                        &file_info.down_tensor_name,
                    )?;
                    t0 = t1;
                }
            }
            writer.on_layer_solved(i, payload)?;
            if opts.low_mem
                && let Some(ds) = model.deepseek2.as_deref_mut()
            {
                let dummy = Array::scalar(0.0, dev)?;
                let dummy_lin = Linear::Dense { w: dummy, bias: None };
                ds.layers[i].mlp = FeedForward::Dense(Mlp {
                    gate_up: Projections::Separate(Vec::new()),
                    down: dummy_lin,
                });
            }
        }
        return Ok(());
    }

    // 3. Gemma 4, Muse-Glimmer, and Standard / Qwen3.5 GDN Hybrid (`model.layers`).
    let num_layers = model.layers.len();
    for i in 0..num_layers {
        check_interrupt()?;
        let is_dense = matches!(model.layers[i].mlp, FeedForward::Dense(_));
        if !is_dense {
            let mut t0 = 0usize;
            while t0 < n_eff {
                check_interrupt()?;
                let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                let b_len = t1 - t0;
                let x_in =
                    load_h_chunk(&h_bf16[t0 * d_model..t1 * d_model], b_len, d_model, act_dt, dev)?;
                let u = generic_mixer_u(model, i, &x_in)?;
                let hn = model.layers[i].post_attn_norm.forward(&u)?;
                let yd = model.layers[i].mlp.forward_with(&hn, MatmulImpl::Exact)?;
                let x_out = u.try_binary(&yd, BinaryOp::Add)?;
                store_bf16_checked(
                    &x_out,
                    &mut h_bf16[t0 * d_model..t1 * d_model],
                    &mut scratch_f32,
                    &mut scratch_u16,
                    "forward",
                    i,
                    "moe",
                )?;
                t0 = t1;
            }
            if opts.low_mem {
                release_completed_standard_layer(model, i, dev)?;
            }
            continue;
        }

        let file_info = spec.dense_layers.get(&i).ok_or_else(|| {
            Error::Internal(format!("width-ridge: missing file spec for layer {i}"))
        })?;
        let is_gemma4 = model.gemma4.is_some();
        let g4_has_parallel_moe =
            model.gemma4.as_ref().is_some_and(|g4| g4.layers[i].moe.is_some());

        let precomputed_u = act_dt == Dtype::BF16 && !g4_has_parallel_moe;
        if precomputed_u {
            let mut t0 = 0usize;
            while t0 < n_eff {
                check_interrupt()?;
                let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
                let b_len = t1 - t0;
                let x_in =
                    load_h_chunk(&h_bf16[t0 * d_model..t1 * d_model], b_len, d_model, act_dt, dev)?;
                let u = if let Some(g4) = &model.gemma4 {
                    gemma4_mixer_u_and_hmlp(model, g4, i, &x_in)?.0
                } else {
                    generic_mixer_u(model, i, &x_in)?
                };
                store_bf16_checked(
                    &u,
                    &mut h_bf16[t0 * d_model..t1 * d_model],
                    &mut scratch_f32,
                    &mut scratch_u16,
                    "mixer",
                    i,
                    "attn",
                )?;
                t0 = t1;
            }
        }

        let post_norm_gain: Option<Vec<f64>> = if let Some(g4) = &model.gemma4 {
            let gl = &g4.layers[i];
            gl.post_ffn_norm.weight.read_f32_with_scratch(&mut scratch_f32, &mut scratch_u16)?;
            let mut g: Vec<f64> = scratch_f32.iter().map(|&v| f64::from(v)).collect();
            if let Some(moe) = &gl.moe {
                moe.post_ffw_norm_1
                    .weight
                    .read_f32_with_scratch(&mut scratch_aux, &mut scratch_u16)?;
                if scratch_aux.len() != g.len() {
                    return Err(Error::Internal(format!(
                        "width-ridge: Gemma 4 post_ffw_norm_1 length {} != post_ffn_norm length {} at layer {i}",
                        scratch_aux.len(),
                        g.len()
                    )));
                }
                for (gm, &g1) in g.iter_mut().zip(scratch_aux.iter()) {
                    *gm *= f64::from(g1);
                }
            }
            Some(g)
        } else if let Some(mu) = &model.muse {
            mu.layers[i]
                .post_ffn_norm
                .weight
                .read_f32_with_scratch(&mut scratch_f32, &mut scratch_u16)?;
            Some(scratch_f32.iter().map(|&v| f64::from(v)).collect())
        } else {
            None
        };

        let act_kind = if is_gemma4 { ActKind::Geglu } else { ActKind::Swiglu };
        let (payload, pruned_mlp) = {
            let FeedForward::Dense(ref mlp) = model.layers[i].mlp else {
                return Err(Error::Internal("expected dense layer".into()));
            };
            let (p, pm, _) = solve_and_prune_one_dense_layer(
                act_kind,
                Some(mlp),
                None,
                file_info,
                i,
                d_model,
                spec.old_d_ff,
                keep_dim,
                n_eff,
                strip_rows,
                dev,
                opts,
                post_norm_gain.as_deref(),
                &mut scratch_f32,
                &mut scratch_aux,
                &mut scratch_u16,
                |s0, s1| {
                    let b_len = s1 - s0;
                    let x_cur = load_h_chunk(
                        &h_bf16[s0 * d_model..s1 * d_model],
                        b_len,
                        d_model,
                        act_dt,
                        dev,
                    )?;
                    if precomputed_u {
                        model.layers[i]
                            .post_attn_norm
                            .forward(&x_cur)?
                            .try_reshape(&[b_len, d_model])
                    } else if let Some(g4) = &model.gemma4 {
                        gemma4_mixer_u_and_hmlp(model, g4, i, &x_cur)?
                            .1
                            .try_reshape(&[b_len, d_model])
                    } else {
                        let u = generic_mixer_u(model, i, &x_cur)?;
                        model.layers[i].post_attn_norm.forward(&u)?.try_reshape(&[b_len, d_model])
                    }
                },
            )?;
            (p, pm.ok_or_else(|| Error::Internal("missing pruned Mlp".into()))?)
        };

        let mut t0 = 0usize;
        while t0 < n_eff {
            check_interrupt()?;
            let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
            let b_len = t1 - t0;
            let x_cur =
                load_h_chunk(&h_bf16[t0 * d_model..t1 * d_model], b_len, d_model, act_dt, dev)?;
            let x_out = if let Some(g4) = &model.gemma4 {
                let gl = &g4.layers[i];
                let (u, h_mlp, moe_norms) = if precomputed_u {
                    let hm = model.layers[i].post_attn_norm.forward(&x_cur)?;
                    (x_cur, hm, None)
                } else {
                    gemma4_mixer_u_and_hmlp(model, g4, i, &x_cur)?
                };
                let gu = pruned_mlp
                    .gate_up
                    .forward_with(&h_mlp.try_reshape(&[b_len, d_model])?, MatmulImpl::Exact)?;
                let act = geglu(&gu[0], &gu[1])?;
                let yd = pruned_mlp
                    .down
                    .forward_with(&act, MatmulImpl::Exact)?
                    .try_reshape(&[1, b_len, d_model])?;
                let y_ffn = match &gl.moe {
                    None => gl.post_ffn_norm.forward(&yd)?,
                    Some(moe) => {
                        let y1 = moe.post_ffw_norm_1.forward(&yd)?;
                        let sqrt_d = reference::ops::sqrt(d_model as f32);
                        let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[d_model])?;
                        let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;
                        let y2 = run_gemma4_moe_mode(
                            moe,
                            &u,
                            b_len,
                            d_model,
                            model.config.rms_norm_eps,
                            g4.config.num_experts_per_tok,
                            &unit_d_f32,
                            &inv_sqrt_d,
                            MatmulImpl::Exact,
                            moe_norms,
                            false,
                        )?
                        .try_reshape(&[1, b_len, d_model])?;
                        gl.post_ffn_norm.forward(&y1.try_binary(&y2, BinaryOp::Add)?)?
                    }
                };
                let mut z = u.try_binary(&y_ffn, BinaryOp::Add)?;
                if let Some(ls) = &gl.layer_output_scale {
                    z = z
                        .try_astype(Dtype::F32)?
                        .try_binary(ls, BinaryOp::Mul)?
                        .try_astype(act_dt)?;
                }
                z
            } else {
                let u = if precomputed_u { x_cur } else { generic_mixer_u(model, i, &x_cur)? };
                let h_mlp =
                    model.layers[i].post_attn_norm.forward(&u)?.try_reshape(&[b_len, d_model])?;
                let yd = pruned_mlp
                    .forward_with(&h_mlp, MatmulImpl::Exact)?
                    .try_reshape(&[1, b_len, d_model])?;
                if let Some(mu) = &model.muse {
                    u.try_binary(&mu.layers[i].post_ffn_norm.forward(&yd)?, BinaryOp::Add)?
                } else {
                    u.try_binary(&yd, BinaryOp::Add)?
                }
            };
            store_bf16_checked(
                &x_out,
                &mut h_bf16[t0 * d_model..t1 * d_model],
                &mut scratch_f32,
                &mut scratch_u16,
                "pruned_forward",
                i,
                &file_info.down_tensor_name,
            )?;
            t0 = t1;
        }

        writer.on_layer_solved(i, payload)?;
        if opts.low_mem {
            release_completed_standard_layer(model, i, dev)?;
        }
    }
    Ok(())
}
