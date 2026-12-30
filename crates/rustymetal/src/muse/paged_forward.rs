//! Single-graph paged KV forward bridge for Muse-Glimmer (`general.architecture = "muse-glimmer"`).
//!
//! Pools global NoPE full-causal layers (`!is_swa`) inside [`PagedKvPool`] while holding 3:1
//! interleaved-RoPE sliding-window layers (`is_swa`) in per-slot bounded dense rings
//! (`PagedSeq::swa`) staged and committed atomically in [`crate::kvcache::PagedBatchWriteTx`].
//!
//! - Zero `unsafe`, zero new Metal kernels: global NoPE layers reuse existing dense paged kernels
//!   (`KvAttentionPaged`, `FlashAttentionPaged`, `FastKvAttentionPaged`); SWA layers reuse
//!   `SwaBatchState`, `swa_append_raw`, `swa_attend_slot`, and `try_fast_flash_decode_batch`.
//! - Exact dense paged matches contiguous `LlamaModel::forward` / `forward_batch_tokens_selected`
//!   at `0-ULP` (`to_bits()`) on GPU and CPU (`AttnImpl::Exact` and `AttnImpl::Flash`).

use super::{MuseExtra, norm_pair};
use crate::kvcache::pool::swa::{
    can_swa_fast_decode_batch, swa_append_raw, swa_attend_fast_decode_batch, swa_attend_slot,
};
use crate::kvcache::pool::geom::{ERR_MUSE_LLAMA4_DYNAMIC_ROPE, ERR_MUSE_NO_GLOBAL_NOPE};
use crate::kvcache::{PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use crate::linear::sigmoid_f32;
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, ExecMode, Result};

/// Ragged `B >= 1` paged multi-token forward for Muse-Glimmer models.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batch_tokens_paged_muse(
    model: &LlamaModel,
    mu: &MuseExtra,
    geom: &PagedPoolGeometry,
    pool: &mut PagedKvPool,
    seqs: &mut [&mut PagedSeq],
    slot_tokens: &[&[u32]],
    all_rows_per_slot: &[bool],
) -> Result<Vec<Array>> {
    if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
        return Err(Error::Unsupported(ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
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
    if mu.layers.len() != n || mu.config.is_swa.len() != n {
        return Err(Error::Internal("Muse-Glimmer extra layer count mismatch".into()));
    }
    if !mu.config.is_swa.iter().any(|&s| !s) {
        return Err(Error::Unsupported(ERR_MUSE_NO_GLOBAL_NOPE.into()));
    }
    let has_swa = mu.config.sliding_window > 0 && mu.config.is_swa.iter().any(|&s| s);
    let swa_w = u32::try_from(mu.config.sliding_window)
        .map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;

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
        m_tot = m_tot.checked_add(toks.len()).ok_or_else(|| {
            Error::InvalidArgument("forward_batch_tokens_paged: token count overflow".into())
        })?;
    }

    let (c, dev) = (&model.config, model.device);
    let mm = model.effective_matmul();
    let fast = model.exec_mode == ExecMode::Fast;
    let store_dt = pool.dtype();
    let scale = 1.0 / (c.head_dim as f32).sqrt();

    let mut spans = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let (mut cos_swa_v, mut sin_swa_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let mut cursor = 0usize;
    for (&toks, &off) in slot_tokens.iter().zip(&start_lens) {
        let m = toks.len();
        let off32 = u32::try_from(off)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = off
            .checked_add(m)
            .ok_or_else(|| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let _ = u32::try_from(end)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        if has_swa {
            let (c_s, s_s) = crate::rope::scaled_tables(
                off32,
                m,
                c.head_dim,
                mu.config.rope_freq_base_swa,
                &c.rope_scaling,
                end as u64,
                dev,
            )?;
            cos_swa_v.push(c_s);
            sin_swa_v.push(s_s);
        }
        spans.push((cursor, cursor + m, m));
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }
    if flat_tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported(
            "Muse-Glimmer image tokens run in the single-sequence forward".into(),
        ));
    }
    let rope_swa_all = if has_swa {
        let cs: Vec<&Array> = cos_swa_v.iter().collect();
        let ss: Vec<&Array> = sin_swa_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };

    let mut tx = pool.begin_batch_append(seqs, &counts)?;

    // Post-embedding parameterless RMSNorm (docs/FP_CONTRACT_MUSE_GLIMMER.md §2.1).
    let emb = model.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
    let dt = emb.dtype();
    let unit_emb = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[c.hidden_size])?;
    let mut x = emb.try_rms_norm(&unit_emb, c.rms_norm_eps)?;

    let lora_ad = model.active_adapter();
    use crate::lora::Module as M;
    let mut next_h: Option<Array> = None;

    for (i, (layer, ml)) in model.layers.iter().zip(&mu.layers).enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Muse-Glimmer layer has non-attention mixer".into()));
        };
        let lora = |m: M| lora_ad.get(i, m);
        let h = match next_h.take() {
            Some(h) => h,
            None => layer.input_norm.forward(&x)?,
        };

        let qkv_raw = a.qkv.forward_with(&h, mm)?;
        let (yq, yk, yv, fused_gate) = if qkv_raw.len() == 4 {
            let mut qkv = crate::lora::adapt_all(
                qkv_raw,
                &h,
                &[lora(M::Q), lora(M::K), lora(M::V), lora(M::AttnGate)],
            )?;
            let g_raw = qkv
                .pop()
                .ok_or_else(|| Error::Internal("qkv_gate yields four outputs".into()))?;
            let [yq, yk, yv]: [Array; 3] = qkv
                .try_into()
                .map_err(|_| Error::Internal("qkv_gate yields four outputs".into()))?;
            (yq, yk, yv, Some(g_raw))
        } else {
            let qkv = crate::lora::adapt_all(
                qkv_raw,
                &h,
                &[lora(M::Q), lora(M::K), lora(M::V)],
            )?;
            let [yq, yk, yv]: [Array; 3] = qkv
                .try_into()
                .map_err(|_| Error::Internal("qkv yields three outputs".into()))?;
            (yq, yk, yv, None)
        };

        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
            let y = match norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            };
            y.try_transpose(&[0, 2, 1, 3])
        };
        let mut q_all = heads(&yq, c.num_heads, &a.q_norm)?;
        let mut k_all = heads(&yk, c.num_kv_heads, &a.k_norm)?;
        let v_all = heads(&yv, c.num_kv_heads, &None)?;

        if mu.config.is_swa[i]
            && let Some((cos_all, sin_all)) = &rope_swa_all
        {
            q_all = q_all.try_rope(cos_all, sin_all, true)?;
            k_all = k_all.try_rope(cos_all, sin_all, true)?;
        }

        // Pre-o_proj sigmoid attention gate from pre-attention normed `h` (§2.2 step 5).
        let g_raw = match (fused_gate, &ml.attn_gate) {
            (Some(g), _) => Some(g),
            (None, Some(ag)) => {
                let [g] = crate::lora::adapt_all(
                    vec![ag.forward_with(&h, mm)?],
                    &h,
                    &[lora(M::AttnGate)],
                )?
                .try_into()
                .map_err(|_| Error::Internal("attn_gate yields one output".into()))?;
                Some(g)
            }
            (None, None)
                if c.layer_attn
                    .as_ref()
                    .and_then(|layout| layout.get(i))
                    .is_some_and(|l| !l.has_attn_gate) =>
            {
                None
            }
            (None, None) => return Err(Error::Internal("Muse attn_gate missing".into())),
        };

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
            let slot_outs = tx.write_and_attend_layer_exact_full_causal(
                pool_layer,
                &slot_qkv,
                scale,
                model.attn_impl,
                model.exec_mode,
            )?;
            if b == 1 {
                slot_outs[0]
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_reshape(&[1, m_tot, c.num_heads * c.head_dim])?
            } else {
                let mut parts = Vec::with_capacity(b);
                for (o_s, &(_, _, m_s)) in slot_outs.iter().zip(&spans) {
                    parts.push(
                        o_s.try_transpose(&[0, 2, 1, 3])?
                            .try_reshape(&[1, m_s, c.num_heads * c.head_dim])?,
                    );
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 1)?
            }
        } else if let Some(swa_idx) = geom.layer_to_swa.get(i).copied().flatten() {
            if can_swa_fast_decode_batch(fast, dev, b, c.head_dim, &spans) {
                swa_attend_fast_decode_batch(
                    &mut tx, swa_idx, &q_all, &k_all, &v_all, &spans, &start_lens, swa_w, store_dt, scale,
                )?
            } else {
                let mut slot_outs = Vec::with_capacity(b);
                for (s, (&(lo, hi, m_s), &off)) in spans.iter().zip(&start_lens).enumerate() {
                    let q_s = q_all.try_slice(2, lo, hi)?;
                    let k_s = k_all.try_slice(2, lo, hi)?;
                    let v_s = v_all.try_slice(2, lo, hi)?;
                    let (swa_slot, ring_end) = tx.swa_slot(s, swa_idx).ok_or_else(|| {
                        Error::Internal(format!("missing SWA ring slot ({s}, {swa_idx})"))
                    })?;
                    let (kb, vb) = swa_append_raw(swa_slot, off, store_dt, &k_s, &v_s)?;
                    let o_s = swa_attend_slot(
                        swa_slot,
                        off,
                        ring_end,
                        &kb,
                        &vb,
                        &q_s,
                        scale,
                        model.attn_impl,
                        fast,
                    )?;
                    tx.set_swa_layer(s, swa_idx, kb, vb)?;
                    slot_outs.push(
                        o_s.try_transpose(&[0, 2, 1, 3])?
                            .try_reshape(&[1, m_s, c.num_heads * c.head_dim])?,
                    );
                }
                if b == 1 {
                    slot_outs.swap_remove(0)
                } else {
                    let refs: Vec<&Array> = slot_outs.iter().collect();
                    Array::try_concatenate(&refs, 1)?
                }
            }
        } else {
            return Err(Error::Internal(format!(
                "Muse-Glimmer layer {i} missing paged pool and SWA ring mapping"
            )));
        };

        let o_gated = match g_raw {
            Some(g) => {
                let gate = sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(dt)?;
                o.try_binary(&gate, BinaryOp::Mul)?
            }
            None => o,
        };

        let yo = crate::lora::linear_adapted(&a.o, &o_gated, lora(M::O), mm)?;
        let (x1, h_ffn) = match norm_pair(model, &yo, &ml.post_attn_norm, &x, &layer.post_attn_norm)? {
            Some(p) => p,
            None => {
                let x1 = x.try_binary(&ml.post_attn_norm.forward(&yo)?, BinaryOp::Add)?;
                let h_ffn = layer.post_attn_norm.forward(&x1)?;
                (x1, h_ffn)
            }
        };
        let yf = crate::lora::feed_forward_with(model, i, layer, &h_ffn, mm)?;
        x = match (i + 1 < n)
            .then(|| norm_pair(model, &yf, &ml.post_ffn_norm, &x1, &model.layers[i + 1].input_norm))
            .transpose()?
            .flatten()
        {
            Some((x2, h_next)) => {
                next_h = Some(h_next);
                x2
            }
            None => x1.try_binary(&ml.post_ffn_norm.forward(&yf)?, BinaryOp::Add)?,
        };
    }

    let per_slot = crate::nn::paged_forward::slice_and_project_paged_logits(
        model,
        x,
        &spans,
        all_rows_per_slot,
        m_tot,
    )?;
    let root_refs: Vec<&Array> = per_slot.iter().collect();
    tx.commit_with_roots(&root_refs)?;
    Ok(per_slot)
}
