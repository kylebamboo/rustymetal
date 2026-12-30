//! Single-graph paged KV forward bridge for non-PLE, non-KV-sharing Gemma 4 (`26B-A4B`, `31B`).
//!
//! Pools ONLY global full-causal layers (`~1/6`, `D = 512`, `W = 0`, `scale = 1.0`, storing
//! distinct post-RoPE `K` and unit-norm `V` for dense `k_eq_v`) inside [`PagedKvPool`], while
//! holding 5:1 sliding-window layers (`D = 256`, `W > 0`) in per-slot bounded dense rings
//! (`PagedSeq::swa`) staged and committed atomically in [`crate::kvcache::PagedBatchWriteTx`].
//!
//! - Zero new Metal kernels: global layers use existing dense paged kernels (`KvAttentionPaged`,
//!   `FlashAttentionPaged`, `FastKvAttentionPaged`); SWA layers reuse `try_fast_flash_decode_batch`,
//!   `try_fast_flash_attention_ring`, and `KvCache`-identical bounded ring attention.
//! - Exact dense paged matches contiguous `LlamaModel::forward` / `forward_batch_tokens_selected`
//!   at `0-ULP` (`to_bits()`) on GPU and CPU (`Exact` and `Flash`).

use super::{
    Gemma4Extra, geglu, post_attn_norms, run_gemma4_moe_and_post_ffn_norms,
};
use crate::kvcache::pool::swa::{swa_append_raw, swa_attend_slot};
use crate::kvcache::{PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use crate::llama4::scaled_tables_with_freqs;
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, BinaryOp, Device, Dtype, Error, ExecMode, Result};

/// Ragged `B >= 1` paged multi-token forward for non-PLE, non-KV-sharing Gemma 4 models.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batch_tokens_paged_gemma4(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    geom: &PagedPoolGeometry,
    pool: &mut PagedKvPool,
    seqs: &mut [&mut PagedSeq],
    slot_tokens: &[&[u32]],
    all_rows_per_slot: &[bool],
) -> Result<Vec<Array>> {
    if g4.config.has_ple_or_kv_sharing() {
        return Err(Error::Unsupported(
            "--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet".into(),
        ));
    }
    let b = slot_tokens.len();
    if b == 0 || b != seqs.len() || b != all_rows_per_slot.len() {
        return Err(Error::InvalidArgument(format!(
            "forward_batch_tokens_paged: mismatched lengths ({b}, {}, {})",
            seqs.len(),
            all_rows_per_slot.len()
        )));
    }
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n {
        return Err(Error::Internal("Gemma 4 layer metadata length mismatch".into()));
    }
    let has_swa = g4.config.sliding_window > 0 && g4.config.is_swa.iter().any(|&s| s);
    let has_glo = g4.config.is_swa.iter().any(|&s| !s);
    let swa_w = u32::try_from(g4.config.sliding_window)
        .map_err(|_| Error::Unsupported("Gemma 4 sliding_window beyond u32".into()))?;

    let mut counts = Vec::with_capacity(b);
    let mut start_lens = Vec::with_capacity(b);
    let mut m_tot = 0usize;
    for (s, (&toks, seq)) in slot_tokens.iter().zip(seqs.iter()).enumerate() {
        if toks.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens_paged: slot[{s}] has 0 tokens"
            )));
        }
        counts.push(toks.len());
        start_lens.push(seq.len());
        m_tot = m_tot
            .checked_add(toks.len())
            .ok_or_else(|| Error::InvalidArgument("forward_batch_tokens_paged: token count overflow".into()))?;
    }

    let (c, dev) = (&model.config, model.device);
    let mm = model.effective_matmul();
    let fast = model.exec_mode == ExecMode::Fast;
    let store_dt = pool.dtype();
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

    let mut spans = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let (mut cos_swa_v, mut sin_swa_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let (mut cos_glo_v, mut sin_glo_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let mut cursor = 0usize;
    for (&toks, &off) in slot_tokens.iter().zip(&start_lens) {
        let m = toks.len();
        let off32 = u32::try_from(off)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let _ = u32::try_from(off + m)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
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
        spans.push((cursor, cursor + m, m));
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }
    if flat_tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported(
            "Gemma 4 image tokens run in the single-sequence forward (non-causal image block)".into(),
        ));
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

    let mut tx = pool.begin_batch_append(seqs, &counts)?;

    // Post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2).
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

    use crate::lora::Module as M;
    let mut next_h: Option<Array> = None;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let h_in = match next_h.take() {
            Some(h) => h,
            None => layer.input_norm.forward(&x)?,
        };

        // Dense `k_eq_v` keeps distinct post-RoPE `K` vs unit-norm `V` (`gemma4/batch_decode.rs:199-206`).
        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_batch_projections(
                model, i,
                a.qkv.forward_with(&h_in, mm)?,
                &h_in,
                &[M::Q, M::K, M::V],
            )?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("SWA qkv yields three outputs".into()));
            };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_batch_projections(
                model, i,
                a.qkv.forward_with(&h_in, mm)?,
                &h_in,
                &[M::Q, M::K],
            )?;
            let [yq, yk] = qk.as_slice() else {
                return Err(Error::Internal("k_eq_v qk yields two outputs".into()));
            };
            (yq.clone(), yk.clone(), yk.clone())
        };

        let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let is_swa = g4.config.is_swa[i];
        let unit_v = if is_swa { &unit_v_swa } else { &unit_v_glo };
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

        let o = if let Some(pool_layer) = geom.layer_to_pool.get(i).copied().flatten() {
            let mut owned_qkv = Vec::with_capacity(b);
            for &(lo, hi, _) in &spans {
                let q_s = q_all.try_slice(2, lo, hi)?;
                let k_s = k_all.try_slice(2, lo, hi)?;
                let v_s = v_all.try_slice(2, lo, hi)?;
                owned_qkv.push((q_s, k_s, v_s));
            }
            let slot_qkv: Vec<SlotQkv<'_>> =
                owned_qkv.iter().map(|(q, k, v)| SlotQkv { q, k, v }).collect();
            let slot_outs = tx.write_and_attend_layer(
                pool_layer, &slot_qkv, 1.0, model.attn_impl, model.exec_mode,
            )?;
            if b == 1 {
                slot_outs[0].try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, m_tot, c.num_heads * hd])?
            } else {
                let mut parts = Vec::with_capacity(b);
                for (o_s, &(_, _, m_s)) in slot_outs.iter().zip(&spans) {
                    parts.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, m_s, c.num_heads * hd])?);
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 1)?
            }
        } else if let Some(swa_idx) = geom.layer_to_swa.get(i).copied().flatten() {
            let use_batched_decode = fast
                && dev == Device::Gpu
                && (2..=crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH).contains(&b)
                && matches!(hd, 64 | 128 | 256 | 512)
                && spans.iter().all(|&(_, _, m)| m <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ);
            if use_batched_decode {
                crate::alloc::clear_prefill_scratch();
                let mut ks = Vec::with_capacity(b);
                let mut vs = Vec::with_capacity(b);
                let mut meta_u32 = Vec::with_capacity(m_tot * 4);
                let mut max_vis = 0u32;
                for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(&start_lens).enumerate() {
                    let k_s = k_all.try_slice(2, lo, hi)?;
                    let v_s = v_all.try_slice(2, lo, hi)?;
                    let (swa_slot, _) = tx
                        .swa_slot(s, swa_idx)
                        .ok_or_else(|| Error::Internal(format!("missing SWA ring slot ({s}, {swa_idx})")))?;
                    let ring = swa_slot.ring;
                    let (kb, vb) = swa_append_raw(swa_slot, off, store_dt, &k_s, &v_s)?;
                    crate::eval::fast_attn::check_t1_logical_endpoint(off as u64 + m_s as u64)?;
                    for q_i in 0..m_s {
                        let k_end = (off + q_i + 1) as u32;
                        let k_start = if swa_w > 0 && k_end > swa_w { k_end - swa_w } else { 0 };
                        max_vis = max_vis.max(k_end - k_start);
                        meta_u32.extend_from_slice(&[s as u32, ring, k_start, k_end]);
                    }
                    tx.set_swa_layer(s, swa_idx, kb.clone(), vb.clone())?;
                    ks.push(kb);
                    vs.push(vb);
                }
                Array::try_fast_flash_decode_batch(&q_all, &meta_u32, &ks, &vs, 1.0, max_vis)?
            } else {
                let mut slot_outs = Vec::with_capacity(b);
                for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(&start_lens).enumerate() {
                    let q_s = q_all.try_slice(2, lo, hi)?;
                    let k_s = k_all.try_slice(2, lo, hi)?;
                    let v_s = v_all.try_slice(2, lo, hi)?;
                    let (swa_slot, ring_end) = tx
                        .swa_slot(s, swa_idx)
                        .ok_or_else(|| Error::Internal(format!("missing SWA ring slot ({s}, {swa_idx})")))?;
                    let (kb, vb) = swa_append_raw(swa_slot, off, store_dt, &k_s, &v_s)?;
                    let o_s = swa_attend_slot(swa_slot, off, ring_end, &kb, &vb, &q_s, 1.0, model.attn_impl, fast)?;
                    tx.set_swa_layer(s, swa_idx, kb, vb)?;
                    slot_outs.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, m_s, c.num_heads * hd])?);
                }
                if b == 1 {
                    slot_outs.swap_remove(0)
                } else {
                    let refs: Vec<&Array> = slot_outs.iter().collect();
                    Array::try_concatenate(&refs, 1)?
                }
            }
        } else {
            return Err(Error::Internal(format!("Gemma 4 layer {i} missing paged pool and SWA ring mapping")));
        };

        let yo = crate::lora::linear_adapted_batch(model, i, M::O, &a.o, &o, mm)?;
        let (u, h_mlp, moe_norms) = post_attn_norms(
            model, gl, &layer.post_attn_norm, &yo, &x, c.rms_norm_eps, g4.config.num_experts_per_tok, false,
        )?;
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let act_mlp = if !crate::lora::has_batch_adapter(model, i, M::Gate)
            && !crate::lora::has_batch_adapter(model, i, M::Up)
            && let Some(fused) = mlp.gate_up.try_fast_gguf_act(&h_mlp, true, mm)?
        {
            fused
        } else {
            let gu = crate::lora::adapt_batch_projections(
                model, i,
                mlp.gate_up.forward_with(&h_mlp, mm)?,
                &h_mlp,
                &[M::Gate, M::Up],
            )?;
            let [yg, yu] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            geglu(yg, yu)?
        };
        let yd_mlp = crate::lora::linear_adapted_batch(model, i, M::Down, &mlp.down, &act_mlp, mm)?;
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

    let per_slot = crate::nn::paged_forward::slice_and_project_paged_logits(
        model, x, &spans, all_rows_per_slot, m_tot,
    )?;
    let root_refs: Vec<&Array> = per_slot.iter().collect();
    tx.commit_with_roots(&root_refs)?;
    Ok(per_slot)
}
