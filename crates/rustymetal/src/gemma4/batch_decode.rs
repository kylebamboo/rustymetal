//! Ragged `B > 1` batched multi-token forward for Gemma 4 (`gemma4`, e.g. `gemma-4-26B-A4B-it`
//! parallel Dense + 128E MoE and `gemma-4-31B-it` dense) models (`docs/FP_CONTRACT_GEMMA4.md`).
//!
//! Batches all weight-heavy projections (`input_norm`, `a.qkv`, hoisted `q_norm`/`k_norm`/unit
//! `v_norm`, batched RoPE, `a.o`, `post_attn_norm`, dense GeGLU MLP, parallel 128E GeGLU MoE,
//! `layer_output_scale`, and `lm_head` + `final_logit_softcapping`) across `[1, M_tot, D]` so
//! every model weight is read **once** across all `B` slots, while running heterogeneous 5:1 SWA /
//! global `k_eq_v` attention (`D = 256 / 512`) independently at each slot's arbitrary context offset
//! (`0-ULP` identical to `B` independent `forward()` calls under `ExecMode::Exact`). The active LoRA
//! adapter (shared by every slot of the call) adapts `q/k/v/o` and the dense MLP as in the
//! single-slot forward.

use super::{Gemma4Extra, Gemma4LayerExtra, Gemma4MoeBranch, geglu};
use crate::kvcache::KvCache;
use crate::llama4::scaled_tables_with_freqs;
use crate::moe::fast_dispatch::route_fast;
use crate::moe::{Experts, combine};
use crate::nn::{FeedForward, LlamaModel, Mixer, RmsNorm};
use crate::{Array, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

struct Gemma4SlotSpan {
    lo: usize,
    hi: usize,
    m: usize,
}

/// Ragged `B >= 1` batched multi-token forward for Gemma 4 models. When `all_rows_per_slot` is
/// provided and `flags[s]` is `false`, slices hidden states to the last row of slot `s` before
/// `norm + lm_head`.
pub(crate) fn forward_batch_tokens_selected(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    all_rows_per_slot: Option<&[bool]>,
) -> Result<Array> {
    let b = slot_tokens.len();
    if b == 0 || b != caches.len() {
        return Err(Error::InvalidArgument(format!(
            "Gemma4 forward_batch_tokens: slot_tokens ({b}) must be non-empty and match caches ({})",
            caches.len()
        )));
    }
    if b > 1 && g4.config.has_ple_or_kv_sharing() {
        return Err(Error::Unsupported(
            "Gemma 4 PLE / KV-sharing model does not support batched decode (B > 1) in this build: use B = 1".into(),
        ));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering on Gemma 4 batched decode is not supported".into()));
    }
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n {
        return Err(Error::Internal("Gemma 4 layer metadata length mismatch".into()));
    }
    let has_swa = g4.config.is_swa.iter().any(|&s| s);
    let has_glo = g4.config.is_swa.iter().any(|&s| !s);
    let any_large_hd = g4.config.head_dim_swa > 256 || g4.config.head_dim_global > 256;
    let swa_w = u32::try_from(g4.config.sliding_window)
        .map_err(|_| Error::Unsupported("Gemma 4 sliding_window beyond u32".into()))?;

    let mut m_tot = 0usize;
    for (s, (toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
        if toks.is_empty() {
            return Err(Error::InvalidArgument(format!("Gemma4 forward_batch_tokens: slot[{s}] has 0 tokens")));
        }
        m_tot += toks.len();
        if ca.poisoned {
            return Err(Error::Unsupported(
                "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into(),
            ));
        }
        if ca.num_layers() != model.cache_layers() {
            return Err(Error::InvalidArgument(format!(
                "Gemma4 forward_batch_tokens: cache[{s}] has {} layers, model has {}",
                ca.num_layers(),
                model.cache_layers()
            )));
        }
        if (has_swa || any_large_hd) && (ca.config().window.is_some() || ca.config().quant.is_some()) {
            return Err(Error::Unsupported(
                "Gemma 4 heterogeneous SWA / D=512 attention does not support external sliding-window or quantised KV cache modes".into(),
            ));
        }
    }

    let (c, dev) = (&model.config, model.device);
    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

    let mut slots = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let (mut cos_swa_v, mut sin_swa_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let (mut cos_glo_v, mut sin_glo_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let mut cursor = 0usize;
    for (&toks, ca) in slot_tokens.iter().zip(caches.iter()) {
        let m = toks.len();
        let off = ca.len();
        let off32 = u32::try_from(off).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let _ = u32::try_from(off + m).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = (off + m) as u64;
        if has_swa {
            let (c_s, s_s) = crate::rope::scaled_tables(
                off32, m, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev,
            )?;
            cos_swa_v.push(c_s);
            sin_swa_v.push(s_s);
        }
        if has_glo {
            let (c_g, s_g) = scaled_tables_with_freqs(
                off32, m, g4.config.head_dim_global, g4.config.rope_freq_base_global,
                &c.rope_scaling, g4.rope_freqs_global.as_deref(), end, dev,
            )?;
            cos_glo_v.push(c_g);
            sin_glo_v.push(s_g);
        }
        slots.push(Gemma4SlotSpan { lo: cursor, hi: cursor + m, m });
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }
    let rope_swa_all = if has_swa {
        let cs: Vec<&Array> = cos_swa_v.iter().collect();
        let ss: Vec<&Array> = sin_swa_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };
    let rope_glo_all = if has_glo {
        let cs: Vec<&Array> = cos_glo_v.iter().collect();
        let ss: Vec<&Array> = sin_glo_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };

    // Post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2)
    if flat_tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported("Gemma 4 image tokens run in the single-sequence forward (non-causal image block)".into()));
    }
    let emb = model.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;

    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;

    let mut new_kv: Vec<crate::kvcache::NewKv> = (0..b).map(|_| Vec::with_capacity(n)).collect();
    let mut next_h: Option<Array> = None;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        use crate::lora::Module as M;
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let h_in = match next_h.take() {
            Some(h) => h,
            None => layer.input_norm.forward(&x)?,
        };

        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_batch_projections(model, i, a.qkv.forward_with(&h_in, mm)?, &h_in, &[M::Q, M::K, M::V])?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("SWA qkv yields three outputs".into()));
            };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_batch_projections(model, i, a.qkv.forward_with(&h_in, mm)?, &h_in, &[M::Q, M::K])?;
            let [yq, yk] = qk.as_slice() else {
                return Err(Error::Internal("k_eq_v qk yields two outputs".into()));
            };
            (yq.clone(), yk.clone(), yk.clone())
        };

        let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let is_swa = g4.config.is_swa[i];
        let unit_v = if is_swa { &unit_v_swa } else { &unit_v_glo };

        // Hoist Q/K/V norms and batched RoPE across all M_tot tokens once (0-ULP identical).
        let (cos_all, sin_all) = if is_swa {
            rope_swa_all.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
        } else {
            rope_glo_all.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
        };
        let q_all = q_norm
            .forward(&yq.try_reshape(&[1, m_tot, c.num_heads, hd])?)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos_all, sin_all, false)?;
        let k_all = k_norm
            .forward(&yk.try_reshape(&[1, m_tot, hkv, hd])?)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos_all, sin_all, false)?;
        let v_all = yv
            .try_reshape(&[1, m_tot, hkv, hd])?
            .try_rms_norm(unit_v, c.rms_norm_eps)?
            .try_transpose(&[0, 2, 1, 3])?;

        let window = if is_swa { swa_w } else { 0 };
        let first_store_dt = caches[0].config().store_dtype;
        let use_batched_decode = fast
            && dev == crate::Device::Gpu
            && (2..=crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH).contains(&b)
            && matches!(hd, 64 | 128 | 256 | 512)
            && caches.iter().all(|ca| {
                ca.config().window.is_none()
                    && ca.config().quant.is_none()
                    && ca.config().store_dtype == first_store_dt
            })
            && slots.iter().all(|sl| sl.m <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ);
        let o = if use_batched_decode {
            crate::alloc::clear_prefill_scratch();
            let mut ks = Vec::with_capacity(b);
            let mut vs = Vec::with_capacity(b);
            let mut meta_u32 = Vec::with_capacity(m_tot * 4);
            let mut max_vis = 0u32;
            for (s, (ca, sl)) in caches.iter().zip(&slots).enumerate() {
                let k_s = k_all.try_slice(2, sl.lo, sl.hi)?;
                let v_s = v_all.try_slice(2, sl.lo, sl.hi)?;
                let (kb, vb) = ca.append_kv_raw(i, &k_s, &v_s)?;
                let off = ca.len();
                crate::eval::fast_attn::check_t1_logical_endpoint(off as u64 + sl.m as u64)?;
                for q_i in 0..sl.m {
                    let k_end = (off + q_i + 1) as u32;
                    let k_start = if window > 0 && k_end > window { k_end - window } else { 0 };
                    max_vis = max_vis.max(k_end - k_start);
                    meta_u32.extend_from_slice(&[s as u32, ca.slot_layout(i).ring, k_start, k_end]);
                }
                new_kv[s].push(Some((crate::kvcache::KvPlane::Single(kb.clone()), crate::kvcache::KvPlane::Single(vb.clone()))));
                ks.push(kb);
                vs.push(vb);
            }
            Array::try_fast_flash_decode_batch(&q_all, &meta_u32, &ks, &vs, 1.0, max_vis)?
        } else {
            let mut slot_outs = Vec::with_capacity(b);
            for (s, (ca, sl)) in caches.iter().zip(&slots).enumerate() {
                let q_s = q_all.try_slice(2, sl.lo, sl.hi)?;
                let k_s = k_all.try_slice(2, sl.lo, sl.hi)?;
                let v_s = v_all.try_slice(2, sl.lo, sl.hi)?;
                let (o_s, kv_s) = ca.attend_window_mode(i, &q_s, &k_s, &v_s, 1.0, window, model.attn_impl, fast)?;
                new_kv[s].push(Some(kv_s));
                slot_outs.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, sl.m, c.num_heads * hd])?);
            }
            let o_refs: Vec<&Array> = slot_outs.iter().collect();
            Array::try_concatenate(&o_refs, 1)?
        };
        let yo = crate::lora::linear_adapted_batch(model, i, M::O, &a.o, &o, mm)?;
        let (u, h_mlp, moe_norms) = post_attn_norms(
            model,
            gl,
            &layer.post_attn_norm,
            &yo,
            &x,
            c.rms_norm_eps,
            g4.config.num_experts_per_tok,
            false,
        )?;

        // Batched dense GeGLU branch (Block.mlp)
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let act_mlp = if !crate::lora::has_batch_adapter(model, i, M::Gate)
            && !crate::lora::has_batch_adapter(model, i, M::Up)
            && let Some(fused) = mlp.gate_up.try_fast_gguf_act(&h_mlp, true, mm)?
        {
            fused
        } else {
            let gu = crate::lora::adapt_batch_projections(model, i, mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[M::Gate, M::Up])?;
            let [yg, yu] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            geglu(yg, yu)?
        };
        let yd_mlp = crate::lora::linear_adapted_batch(model, i, M::Down, &mlp.down, &act_mlp, mm)?;

        // Batched parallel MoE branch (reads router + expert weights once across all M_tot tokens)
        x = match &gl.moe {
            None => {
                let y_ffn = gl.post_ffn_norm.forward(&yd_mlp)?;
                let mut z = add(&u, &y_ffn)?;
                if let Some(ls) = &gl.layer_output_scale {
                    z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
                }
                z
            }
            Some(moe) => {
                let next_norm = (fast && i + 1 < n).then(|| &model.layers[i + 1].input_norm);
                let (z, h_nxt) = run_gemma4_moe_and_post_ffn_norms(
                    fast, gl, moe, &yd_mlp, &u, m_tot, c.hidden_size, c.rms_norm_eps,
                    g4.config.num_experts_per_tok, &unit_d_f32, &inv_sqrt_d, mm, moe_norms, next_norm,
                )?;
                next_h = h_nxt;
                z
            }
        };
    }

    // Compute final norm + lm_head + final_logit_softcapping BEFORE committing any cache (atomic).
    // When `all_rows_per_slot` is provided, slice to only the requested rows before `lm_head`
    // (saves ~1 GiB of unused 262k-vocab logits when piggybacking a prefill chunk!).
    let captures = caches.iter().zip(&slots).map(|(ca, sl)| {
        if ca.mtp_capture_enabled() {
            let h = x.try_slice(1, sl.lo, sl.hi)?.try_reshape(&[sl.m, c.hidden_size])?;
            Ok(Some(model.norm_hidden_for_logits(&h)?))
        } else {
            Ok(None)
        }
    }).collect::<Result<Vec<_>>>()?;
    let (head_in, logits_rows) = match all_rows_per_slot {
        Some(flags) => {
            if flags.len() != b {
                return Err(Error::InvalidArgument(format!(
                    "Gemma4 forward_batch_tokens_selected: flags len {} != b ({b})",
                    flags.len()
                )));
            }
            if flags.iter().zip(&slots).any(|(&all, sl)| !all && sl.m > 1) {
                let mut parts = Vec::with_capacity(b);
                let mut n_rows = 0usize;
                for (&all, sl) in flags.iter().zip(&slots) {
                    if all || sl.m == 1 {
                        parts.push(x.try_slice(1, sl.lo, sl.hi)?);
                        n_rows += sl.m;
                    } else {
                        parts.push(x.try_slice(1, sl.hi - 1, sl.hi)?);
                        n_rows += 1;
                    }
                }
                let refs: Vec<&Array> = parts.iter().collect();
                (Array::try_concatenate(&refs, 1)?, n_rows)
            } else {
                (x, m_tot)
            }
        }
        None => (x, m_tot),
    };
    let logits = model.logits_from_hidden(&head_in.try_reshape(&[logits_rows, c.hidden_size])?)?;
    for (((ca, kv), sl), capture) in caches.iter_mut().zip(new_kv).zip(&slots).zip(captures) {
        ca.commit(kv, vec![None; model.cache_layers()], sl.m);
        if let Some(h) = capture {
            ca.set_mtp_hidden(h);
        }
    }
    Ok(logits)
}

pub(crate) type PostAttnNorms = (Array, Array, Option<(Array, Array)>);

#[allow(clippy::too_many_arguments)]
pub(crate) fn post_attn_norms(
    model: &LlamaModel,
    gl: &Gemma4LayerExtra,
    layer_post_attn_norm: &RmsNorm,
    yo: &Array,
    x: &Array,
    rms_norm_eps: f32,
    top_k: usize,
    force_exact: bool,
) -> Result<PostAttnNorms> {
    if !force_exact && model.exec_mode == crate::ExecMode::Fast {
        if let Some(moe) = &gl.moe {
            let d = yo.shape().last().copied().unwrap_or(0);
            let rows = yo.size().checked_div(d).unwrap_or(0);
            let wt = gl.post_attn_norm.weight.dtype();
            let can_fuse = d > 0
                && d <= 4096
                && rows > 0
                && rows <= crate::array::FAST_GEMMA4_NORM_MAX_ROWS
                && top_k > 0
                && top_k <= 16
                && yo.device() == Device::Gpu
                && crate::eval::fast_norm::fast_fusion_caps().1
                && layer_post_attn_norm.eps.to_bits() == rms_norm_eps.to_bits()
                && moe.pre_ffw_norm_2.eps.to_bits() == rms_norm_eps.to_bits()
                && x.shape() == yo.shape()
                && x.dtype() == yo.dtype()
                && x.device() == yo.device()
                && [&gl.post_attn_norm.weight, &layer_post_attn_norm.weight, &moe.pre_ffw_norm_2.weight]
                    .iter()
                    .all(|w| w.shape() == [d] && w.dtype() == wt && w.device() == yo.device())
                && (wt == yo.dtype() || wt == Dtype::F32)
                && moe.router_scale.shape() == [d]
                && moe.router_scale.dtype() == Dtype::F32
                && moe.router_scale.device() == yo.device();
            if can_fuse {
                let (u, h_mlp, h2, r_in) = yo.try_fast_gemma4_post_attn_norms(
                    &gl.post_attn_norm.weight,
                    x,
                    &layer_post_attn_norm.weight,
                    &moe.pre_ffw_norm_2.weight,
                    &moe.router_scale,
                    gl.post_attn_norm.eps,
                    rms_norm_eps,
                )?;
                return Ok((u, h_mlp, Some((h2, r_in))));
            }
        } else if let Some((u, h_mlp)) = crate::nn::activations::norm_pair(model, yo, &gl.post_attn_norm, x, layer_post_attn_norm)? {
            return Ok((u, h_mlp, None));
        }
    }
    let u = x.try_binary(&gl.post_attn_norm.forward(yo)?, BinaryOp::Add)?;
    let h_mlp = layer_post_attn_norm.forward(&u)?;
    Ok((u, h_mlp, None))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn post_ffn_norms(
    fast: bool,
    gl: &Gemma4LayerExtra,
    moe: &Gemma4MoeBranch,
    yd1: &Array,
    y2: &Array,
    u: &Array,
    next_norm: Option<&RmsNorm>,
) -> Result<(Array, Option<Array>)> {
    let dt = u.dtype();
    if fast && gl.ple.is_none() {
        let d = yd1.shape().last().copied().unwrap_or(0);
        let rows = yd1.size().checked_div(d).unwrap_or(0);
        let wt = moe.post_ffw_norm_1.weight.dtype();
        let can_fuse = d > 0
            && d <= 4096
            && rows > 0
            && rows <= crate::array::FAST_GEMMA4_NORM_MAX_ROWS
            && yd1.device() == Device::Gpu
            && crate::eval::fast_norm::fast_fusion_caps().1
            && y2.shape() == yd1.shape()
            && y2.dtype() == dt
            && y2.device() == yd1.device()
            && u.shape() == yd1.shape()
            && u.dtype() == dt
            && u.device() == yd1.device()
            && moe.post_ffw_norm_1.weight.shape() == [d]
            && gl.post_ffn_norm.weight.shape() == [d]
            && gl.post_ffn_norm.weight.dtype() == wt
            && (wt == dt || wt == Dtype::F32)
            && moe.post_ffw_norm_1.weight.device() == yd1.device()
            && gl.post_ffn_norm.weight.device() == yd1.device()
            && gl.layer_output_scale.as_ref().is_none_or(|s| {
                s.size() == 1 && s.dtype() == Dtype::F32 && s.device() == yd1.device()
            });
        if can_fuse {
            let next_ok = next_norm.filter(|wn| {
                wn.weight.shape() == [d] && wn.weight.dtype() == wt && wn.weight.device() == yd1.device()
            });
            return yd1.try_fast_gemma4_post_ffn_norms(
                &moe.post_ffw_norm_1.weight,
                y2,
                &gl.post_ffn_norm.weight,
                u,
                gl.layer_output_scale.as_ref(),
                next_ok.map(|wn| &wn.weight),
                moe.post_ffw_norm_1.eps,
                gl.post_ffn_norm.eps,
                next_ok.map_or(0.0, |wn| wn.eps),
            );
        }
    }
    let y1 = moe.post_ffw_norm_1.forward(yd1)?;
    let y_ffn = gl.post_ffn_norm.forward(&y1.try_binary(y2, BinaryOp::Add)?)?;
    let mut z = u.try_binary(&y_ffn, BinaryOp::Add)?;
    if let Some(ls) = &gl.layer_output_scale {
        z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
    }
    Ok((z, None))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma4_moe_pre_down(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
) -> Result<(Array, Array, Array)> {
    run_gemma4_moe_pre_down_with(moe, u, rows, d, eps, top_k, unit_d_f32, inv_sqrt_d, mm, None, false)
}

#[allow(clippy::too_many_arguments)]
fn run_gemma4_moe_pre_down_with(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
    pre_norms: Option<(Array, Array)>,
    fast: bool,
) -> Result<(Array, Array, Array)> {
    let dt = u.dtype();
    let (h2, r_in) = match pre_norms {
        Some(pair) => pair,
        None => {
            let u2 = u.try_reshape(&[rows, d])?;
            let r_in = u2
                .try_astype(Dtype::F32)?
                .try_rms_norm(unit_d_f32, eps)?
                .try_binary(inv_sqrt_d, BinaryOp::Mul)?
                .try_binary(&moe.router_scale, BinaryOp::Mul)?;
            (moe.pre_ffw_norm_2.forward(&u2)?, r_in)
        }
    };
    let logits = moe.router.forward_with(&r_in, mm)?;
    let (idx, w_route) = route_fast(&logits, top_k, true, dt, fast)?;
    let h2 = h2.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    let a_exp = match (&moe.gate_exps, &moe.up_exps) {
        (Experts::Gguf { w: g }, Experts::Gguf { w: u }) => h2.try_gather_gguf_geglu(&idx, g, u, mm)?,
        _ => {
            let g_exp = moe.gate_exps.forward_with(&h2, &idx, mm)?;
            let u_exp = moe.up_exps.forward_with(&h2, &idx, mm)?;
            geglu(&g_exp, &u_exp)?
        }
    };
    Ok((idx, w_route, a_exp))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_gemma4_moe_down(
    moe: &Gemma4MoeBranch,
    u: &Array,
    idx: &Array,
    w_route: &Array,
    a_exp: &Array,
    rows: usize,
    top_k: usize,
    mm: MatmulImpl,
) -> Result<Array> {
    finish_gemma4_moe_down_with(moe, u, idx, w_route, a_exp, rows, top_k, mm, false)
}

#[allow(clippy::too_many_arguments)]
fn finish_gemma4_moe_down_with(
    moe: &Gemma4MoeBranch,
    u: &Array,
    idx: &Array,
    w_route: &Array,
    a_exp: &Array,
    rows: usize,
    top_k: usize,
    mm: MatmulImpl,
    fast: bool,
) -> Result<Array> {
    let d_exp = moe.down_exps.forward_with(a_exp, idx, mm)?;
    finish_gemma4_moe_down_from_dexp(moe, u, idx, w_route, d_exp, rows, top_k, fast)
}

#[allow(clippy::too_many_arguments)]
fn finish_gemma4_moe_down_from_dexp(
    moe: &Gemma4MoeBranch,
    u: &Array,
    idx: &Array,
    w_route: &Array,
    mut d_exp: Array,
    rows: usize,
    top_k: usize,
    fast: bool,
) -> Result<Array> {
    let dt = u.dtype();
    let d = d_exp.shape()[2];
    let wt = moe.post_ffw_norm_2.weight.dtype();
    if fast
        && !crate::prune::reap_collect::is_active()
        && d_exp.device() == Device::Gpu
        && crate::eval::fast_norm::fast_fusion_caps().1
        && rows <= crate::array::FAST_GEMMA4_NORM_MAX_ROWS
        && d <= 4096
        && top_k <= 16
        && moe.post_ffw_norm_2.weight.shape() == [d]
        && (wt == dt || wt == Dtype::F32)
        && moe.post_ffw_norm_2.weight.device() == d_exp.device()
        && moe.down_exps_scale.as_ref().is_none_or(|ds| {
            ds.ndim() == 1 && ds.size() > 0 && ds.dtype() == Dtype::F32 && ds.device() == d_exp.device()
        })
    {
        return d_exp
            .try_fast_moe_combine_rms_norm(
                w_route,
                idx,
                &moe.post_ffw_norm_2.weight,
                moe.down_exps_scale.as_ref(),
                moe.post_ffw_norm_2.eps,
            )?
            .try_reshape(u.shape());
    }
    let d_exp_unscaled = crate::prune::reap_collect::is_active().then(|| d_exp.clone());
    if let Some(ds) = &moe.down_exps_scale {
        let idx_flat = idx.try_reshape(&[rows * top_k])?;
        let s_exp = ds.try_reshape(&[ds.size(), 1])?.try_take_rows(&idx_flat)?.try_reshape(&[rows, top_k, 1])?;
        d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_exp, BinaryOp::Mul)?.try_astype(dt)?;
    }
    let combined = combine(w_route, &d_exp)?;
    if let Some(y_pre) = d_exp_unscaled {
        crate::prune::reap_collect::tap_direct_moe(idx, w_route, &y_pre, moe.down_exps_scale.as_ref(), &combined)?;
    }
    moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma4_moe_and_post_ffn_norms(
    fast: bool,
    gl: &Gemma4LayerExtra,
    moe: &Gemma4MoeBranch,
    yd1: &Array,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
    pre_norms: Option<(Array, Array)>,
    next_norm: Option<&RmsNorm>,
) -> Result<(Array, Option<Array>)> {
    if matches!(&moe.down_exps, Experts::Offloaded(_))
        || crate::moe::fast_perm::gemma4_perm_eligible(
            u, rows, top_k, d, &moe.gate_exps, &moe.up_exps, &moe.down_exps,
            moe.down_exps_scale.as_ref(), mm, fast,
        )
    {
        let y2 = run_gemma4_moe_mode(moe, u, rows, d, eps, top_k, unit_d_f32, inv_sqrt_d, mm, pre_norms, fast)?;
        return post_ffn_norms(fast, gl, moe, yd1, &y2, u, next_norm);
    }
    let (idx, w_route, a_exp) =
        run_gemma4_moe_pre_down_with(moe, u, rows, d, eps, top_k, unit_d_f32, inv_sqrt_d, mm, pre_norms, fast)?;
    let d_exp = moe.down_exps.forward_with(&a_exp, &idx, mm)?;
    let (dt, dev, wt) = (u.dtype(), yd1.device(), moe.post_ffw_norm_1.weight.dtype());
    let can_fuse_all = fast
        && gl.ple.is_none()
        && !crate::prune::reap_collect::is_active()
        && d > 0 && d <= 4096
        && rows > 0 && rows <= crate::array::FAST_GEMMA4_NORM_MAX_ROWS
        && top_k > 0 && top_k <= 16
        && dev == Device::Gpu
        && crate::eval::fast_norm::fast_fusion_caps().1
        && d_exp.shape() == [rows, top_k, d] && d_exp.dtype() == dt && d_exp.device() == dev
        && u.shape() == yd1.shape() && u.dtype() == dt && u.device() == dev
        && yd1.shape().last().copied() == Some(d) && yd1.size().checked_div(d) == Some(rows)
        && [&moe.post_ffw_norm_1.weight, &moe.post_ffw_norm_2.weight, &gl.post_ffn_norm.weight]
            .iter()
            .all(|w| w.shape() == [d] && w.dtype() == wt && w.device() == dev)
        && (wt == dt || wt == Dtype::F32)
        && moe.down_exps_scale.as_ref().is_none_or(|ds| {
            ds.ndim() == 1 && ds.size() > 0 && ds.dtype() == Dtype::F32 && ds.device() == dev && u32::try_from(ds.size()).is_ok()
        })
        && gl.layer_output_scale.as_ref().is_none_or(|s| s.size() == 1 && s.dtype() == Dtype::F32 && s.device() == dev)
        && u32::try_from(yd1.size()).is_ok()
        && u32::try_from(d_exp.size()).is_ok();
    if can_fuse_all {
        let next_ok = next_norm.filter(|wn| wn.weight.shape() == [d] && wn.weight.dtype() == wt && wn.weight.device() == dev);
        return yd1.try_fast_gemma4_combine_post_ffn_norms(
            &moe.post_ffw_norm_1.weight, &d_exp, &w_route, &idx, &moe.post_ffw_norm_2.weight,
            moe.down_exps_scale.as_ref(), &gl.post_ffn_norm.weight, u, gl.layer_output_scale.as_ref(),
            next_ok.map(|wn| &wn.weight), moe.post_ffw_norm_1.eps, moe.post_ffw_norm_2.eps,
            gl.post_ffn_norm.eps, next_ok.map_or(0.0, |wn| wn.eps),
        );
    }
    let y2 = finish_gemma4_moe_down_from_dexp(moe, u, &idx, &w_route, d_exp, rows, top_k, fast)?;
    post_ffn_norms(fast, gl, moe, yd1, &y2, u, next_norm)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma4_moe(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    run_gemma4_moe_mode(moe, u, rows, d, eps, top_k, unit_d_f32, inv_sqrt_d, mm, None, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma4_moe_mode(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
    pre_norms: Option<(Array, Array)>,
    fast: bool,
) -> Result<Array> {
    let route_g4 = |pn: Option<(Array, Array)>| -> Result<(Array, Array, Array)> {
        let dt = u.dtype();
        let (h2, r_in) = match pn {
            Some(pair) => pair,
            None => {
                let u2 = u.try_reshape(&[rows, d])?;
                let r_in = u2
                    .try_astype(Dtype::F32)?
                    .try_rms_norm(unit_d_f32, eps)?
                    .try_binary(inv_sqrt_d, BinaryOp::Mul)?
                    .try_binary(&moe.router_scale, BinaryOp::Mul)?;
                (moe.pre_ffw_norm_2.forward(&u2)?, r_in)
            }
        };
        let logits = moe.router.forward_with(&r_in, mm)?;
        let (idx, w_route) = route_fast(&logits, top_k, true, dt, fast)?;
        Ok((h2, idx, w_route))
    };
    if let Experts::Offloaded(h) = &moe.down_exps {
        let (h2, idx, w_route) = route_g4(pre_norms)?;
        let h2 = h2.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
        let d_exp = crate::moe_store::dispatch_arch::run_gemma4_moe(h, &h2, &idx, moe.down_exps_scale.as_ref(), mm)?;
        let combined = combine(&w_route, &d_exp)?;
        return moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape());
    }
    if crate::moe::fast_perm::gemma4_perm_eligible(
        u, rows, top_k, d, &moe.gate_exps, &moe.up_exps, &moe.down_exps,
        moe.down_exps_scale.as_ref(), mm, fast,
    ) && let (Experts::Gguf { w: g }, Experts::Gguf { w: uw }, Experts::Gguf { w: dn }) =
        (&moe.gate_exps, &moe.up_exps, &moe.down_exps)
    {
        let (h2, idx, w_route) = route_g4(pre_norms)?;
        let combined = crate::moe::fast_perm::try_fast_moe_perm_gguf_weighted(
            &h2, &idx, g, uw, dn, &w_route, moe.down_exps_scale.as_ref(), None, None, true,
        )?;
        return moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape());
    }
    let (idx, w_route, a_exp) =
        run_gemma4_moe_pre_down_with(moe, u, rows, d, eps, top_k, unit_d_f32, inv_sqrt_d, mm, pre_norms, fast)?;
    finish_gemma4_moe_down_with(moe, u, &idx, &w_route, &a_exp, rows, top_k, mm, fast)
}
