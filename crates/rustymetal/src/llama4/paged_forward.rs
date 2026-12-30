//! Single-graph paged KV forward bridge for Llama 4 (`general.architecture = "llama4"`,
//! Scout & Maverick, `docs/FP_CONTRACT_LLAMA4.md`).
//!
//! Pools ONLY full-context NoPE global layers (`N_glo = L / step`, or all layers when
//! `attn_chunk_size == 0`) inside [`PagedKvPool`], while holding disjoint chunked local iRoPE
//! layers (`attn_chunk_size > 0`) in per-slot open chunks (`PagedSeq::irope`, `<= C` rows,
//! `0 B` at `len % C == 0`) staged and committed atomically in [`crate::kvcache::PagedBatchWriteTx`].
//!
//! - Zero new Metal kernels: global NoPE layers use existing dense paged kernels (`KvAttentionPaged`,
//!   `FlashAttentionPaged` when `C == 0`, `FastKvAttentionPaged`); chunked iRoPE layers reuse
//!   `AttnImpl::Exact`, `try_fast_flash_attention`, and `try_fast_flash_decode_batch` (`ring = 0`).
//! - Exact dense paged matches contiguous `LlamaModel::forward` / `forward_batch_tokens_selected`
//!   at `0-ULP` (`to_bits()`) on GPU and CPU (`Exact`, plus `Flash` when `C == 0`).

use super::{Llama4Extra, nope_temp_scale, scaled_tables_with_freqs};
use crate::kvcache::pool::irope::{ERR_IROPE_WRONG_POOL, irope_attend_and_stage_layer};
use crate::kvcache::pool::{ERR_DYNAMIC_ROPE_MUSE_LLAMA4, ERR_LLAMA4_FLASH_IROPE};
use crate::kvcache::{PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, BinaryOp, Error, ExecMode, Result};

/// Ragged `B >= 1` paged multi-token forward for Llama 4 (`llama4`) decoder models.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batch_tokens_paged_llama4(
    model: &LlamaModel,
    l4: &Llama4Extra,
    geom: &PagedPoolGeometry,
    pool: &mut PagedKvPool,
    seqs: &mut [&mut PagedSeq],
    slot_tokens: &[&[u32]],
    all_rows_per_slot: &[bool],
) -> Result<Vec<Array>> {
    if l4.config.attn_chunk_size > 0 && model.attn_impl == AttnImpl::Flash {
        return Err(Error::Unsupported(ERR_LLAMA4_FLASH_IROPE.into()));
    }
    if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
        return Err(Error::Unsupported(ERR_DYNAMIC_ROPE_MUSE_LLAMA4.into()));
    }
    if l4.config.attn_chunk_size > 0 && !geom.has_irope() {
        return Err(Error::InvalidArgument(ERR_IROPE_WRONG_POOL.into()));
    }

    let b = slot_tokens.len();
    if b == 0 || b != seqs.len() || b != all_rows_per_slot.len() {
        return Err(Error::InvalidArgument(format!(
            "forward_batch_tokens_paged: mismatched lengths ({b}, {}, {})",
            seqs.len(),
            all_rows_per_slot.len()
        )));
    }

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
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let step = l4.config.no_rope_layer_step;
    let has_rope = (0..model.layers.len()).any(|i| step == 0 || !(i + 1).is_multiple_of(step));

    let mut spans = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let (mut cos_v, mut sin_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let mut cursor = 0usize;
    for (&toks, &off) in slot_tokens.iter().zip(&start_lens) {
        let m = toks.len();
        let off32 = u32::try_from(off)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let _ = u32::try_from(off + m)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        if has_rope {
            let (cs, sn) = scaled_tables_with_freqs(
                off32,
                m,
                c.head_dim,
                c.rope_theta,
                &c.rope_scaling,
                l4.rope_freqs.as_deref(),
                (off + m) as u64,
                dev,
            )?;
            cos_v.push(cs);
            sin_v.push(sn);
        }
        spans.push((cursor, cursor + m, m));
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }

    if flat_tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported(
            "Llama 4 image tokens run in the single-sequence forward".into(),
        ));
    }

    let rope_all = if has_rope {
        let cs: Vec<&Array> = cos_v.iter().collect();
        let ss: Vec<&Array> = sin_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };

    let mut tx = pool.begin_batch_append(seqs, &counts)?;

    let mut x = model.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
    let dt = x.dtype();
    let unit_qk = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[c.head_dim])?;

    // Per-slot activation-rounded NoPE temperature scaling: skip the multiply completely for
    // slots whose end position `off + m` is strictly below `attn_temp_floor_scale` (matching
    // `llama4.rs:282-287` even inside a mixed batch).
    let mut slot_temps: Vec<Option<Array>> = Vec::with_capacity(b);
    let floor_scale = l4.config.attn_temp_floor_scale;
    for (&(_, _, m), &off) in spans.iter().zip(&start_lens) {
        if step > 0 && floor_scale > 0 && off + m >= floor_scale {
            let vals: Vec<f32> = (0..m)
                .map(|r| nope_temp_scale(off + r, floor_scale, l4.config.attn_temp_scale))
                .collect();
            slot_temps.push(Some(Array::from_slice(&vals, &[1, 1, m, 1], dev)?.try_astype(dt)?));
        } else {
            slot_temps.push(None);
        }
    }

    let lora_ad = model.active_adapter();
    use crate::lora::Module as M;
    let chunk_sz = l4.config.attn_chunk_size;
    // Enforce the modeled 1-layer Exact global gather & short-append score lifetime by staging
    // each layer's residual output as a block root evaluated sequentially inside the transaction
    // (leaving `Fast`, `Flash`, and `m_s == 1` decode on the single-eval path).
    let stage_exact_layers = crate::kvcache::pool::llama4_uses_exact_global_gather(
        model.exec_mode,
        Some(model.attn_impl),
    ) && spans.iter().any(|&(_, _, m)| m > 1);
    let mut staged_blocks: Vec<Vec<Array>> = if stage_exact_layers {
        Vec::with_capacity(model.layers.len())
    } else {
        Vec::new()
    };

    for (i, layer) in model.layers.iter().enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Llama 4 layer has non-attention mixer".into()));
        };
        let lora = |m: M| lora_ad.get(i, m);
        let h = layer.input_norm.forward(&x)?;
        let qkv = crate::lora::adapt_all(
            a.qkv.forward_with(&h, mm)?,
            &h,
            &[lora(M::Q), lora(M::K), lora(M::V)],
        )?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("qkv yields three outputs".into()));
        };

        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
            let y = match norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            };
            y.try_transpose(&[0, 2, 1, 3])
        };
        let mut q_all = heads(yq, c.num_heads, &a.q_norm)?;
        let mut k_all = heads(yk, c.num_kv_heads, &a.k_norm)?;
        let v_all = heads(yv, c.num_kv_heads, &None)?;

        let use_rope = step == 0 || !(i + 1).is_multiple_of(step);
        if use_rope {
            let (cos_all, sin_all) = rope_all
                .as_ref()
                .ok_or_else(|| Error::Internal("missing Llama 4 RoPE tables".into()))?;
            q_all = q_all.try_rope(cos_all, sin_all, true)?;
            k_all = k_all.try_rope(cos_all, sin_all, true)?;
            if l4.config.use_qk_norm {
                q_all = q_all.try_rms_norm(&unit_qk, c.rms_norm_eps)?;
                k_all = k_all.try_rms_norm(&unit_qk, c.rms_norm_eps)?;
            }
        }

        let o = if let Some(pool_layer) = geom.layer_to_pool.get(i).copied().flatten() {
            let mut owned_qkv = Vec::with_capacity(b);
            for (s, &(lo, hi, _)) in spans.iter().enumerate() {
                let mut q_s = q_all.try_slice(2, lo, hi)?;
                if !use_rope && let Some(tp) = &slot_temps[s] {
                    q_s = q_s.try_binary(tp, BinaryOp::Mul)?;
                }
                let k_s = k_all.try_slice(2, lo, hi)?;
                let v_s = v_all.try_slice(2, lo, hi)?;
                owned_qkv.push((q_s, k_s, v_s));
            }
            let slot_qkv: Vec<SlotQkv<'_>> =
                owned_qkv.iter().map(|(q, k, v)| SlotQkv { q, k, v }).collect();
            let slot_outs = tx.write_and_attend_layer_exact_gather(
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
        } else if let Some(irope_idx) = geom.layer_to_irope.get(i).copied().flatten() {
            irope_attend_and_stage_layer(
                &mut tx, irope_idx, chunk_sz, &q_all, &k_all, &v_all,
                &spans, &start_lens, c.num_heads, c.head_dim, scale, store_dt, fast,
            )?
        } else {
            return Err(Error::Internal(format!(
                "Llama 4 layer {i} missing paged pool and iRoPE chunk mapping"
            )));
        };

        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        let x_mid = x.try_binary(&yo, BinaryOp::Add)?;
        let hm = layer.post_attn_norm.forward(&x_mid)?;
        let yd = crate::lora::feed_forward_with(model, i, layer, &hm, mm)?;
        x = x_mid.try_binary(&yd, BinaryOp::Add)?;
        if stage_exact_layers {
            staged_blocks.push(vec![x.clone()]);
        }
    }

    let per_slot = crate::nn::paged_forward::slice_and_project_paged_logits(
        model, x, &spans, all_rows_per_slot, m_tot,
    )?;
    let root_refs: Vec<&Array> = per_slot.iter().collect();
    if staged_blocks.is_empty() {
        tx.commit_with_roots(&root_refs)?;
    } else {
        tx.commit_with_block_roots(&root_refs, staged_blocks)?;
    }
    Ok(per_slot)
}
