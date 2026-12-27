//! Single-graph paged KV forward bridge for [`super::arch::ArchId::Qwen35Hybrid`].
//!
//! Compacts attention layers onto `PagedKvPool` (`0..num_attn_layers`) via [`PagedPoolGeometry`]
//! while running exact per-slot [`crate::linear::GatedDeltaNet`] recurrence (`ROADMAP.md`) and
//! staging updated [`crate::linear::LinearState`]s atomically inside [`crate::kvcache::PagedBatchWriteTx`].
//!
//! - Exact dense paged (`AttnImpl::Exact` or `AttnImpl::Flash`) matches contiguous
//!   [`LlamaModel::forward`] at `0-ULP` (`to_bits()`) on both GPU and CPU.
//! - Preserves `partial_rotary_factor` (`rotary_dim`), `output_gate`, `q_norm`/`k_norm`,
//!   `attn_temp_scale`, dense/MoE FFN, and active LoRA adapters across both GDN and Attention layers.

use super::layers::{Mixer, RmsNorm};
use super::model::LlamaModel;
use super::paged_forward::slice_and_project_paged_logits;
use crate::kvcache::pool::PagedSpillRouteLayer;
use crate::kvcache::{PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use crate::{Array, BinaryOp, Device, Error, ExecMode, Result};

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_batch_tokens_paged_qwen35(
    model: &LlamaModel,
    geom: &PagedPoolGeometry,
    pool: &mut PagedKvPool,
    seqs: &mut [&mut PagedSeq],
    slot_tokens: &[&[u32]],
    all_rows_per_slot: &[bool],
    bypass_sparse: Option<&[bool]>,
    spill_routes: Option<&[Vec<Option<PagedSpillRouteLayer>>]>,
) -> Result<Vec<Array>> {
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

    let c = &model.config;
    let dev = model.device;
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mm = model.effective_matmul();
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

    let mut rope_tables = Vec::with_capacity(b);
    let mut spans = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let mut cursor = 0usize;
    for (&toks, &off) in slot_tokens.iter().zip(&start_lens) {
        let m = toks.len();
        let off32 = u32::try_from(off)
            .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        rope_tables.push(crate::rope::scaled_tables(
            off32,
            m,
            rotary,
            c.rope_theta,
            &c.rope_scaling,
            (off + m) as u64,
            dev,
        )?);
        spans.push((cursor, cursor + m, m));
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }

    let sparse_paged = pool.has_sparse_metadata();
    let mut tx = pool.begin_batch_append(seqs, &counts)?;

    let mut x = model
        .embed
        .forward(&flat_tokens, dev)?
        .try_reshape(&[1, m_tot, c.hidden_size])?;
    let mut q_temps = Vec::with_capacity(b);
    for (&(_, _, m), &off) in spans.iter().zip(&start_lens) {
        q_temps.push(super::attn_temp_scale_array(
            c.attn_temp_scale,
            off,
            m,
            x.dtype(),
            dev,
        )?);
    }

    let fast_add_norm_ok = model.exec_mode == ExecMode::Fast
        && dev == Device::Gpu
        && m_tot <= crate::array::FAST_NORM_PAIR_MAX_ROWS
        && crate::eval::fast_norm::fast_fusion_caps().1;
    let norm_fast_ok = |x_in: &Array, norm: &RmsNorm| -> bool {
        fast_add_norm_ok
            && norm.weight.shape() == [c.hidden_size]
            && (norm.weight.dtype() == x_in.dtype() || norm.weight.dtype() == crate::Dtype::F32)
            && norm.weight.device() == dev
    };
    let fast_or_unfused = |x_in: &Array, y: &Array, norm: &RmsNorm| -> Result<(Array, Array)> {
        if norm_fast_ok(x_in, norm) && y.dtype() == x_in.dtype() {
            x_in.try_fast_add_rms_norm(y, &norm.weight, norm.eps)
        } else {
            let s = add(x_in, y)?;
            let h = norm.forward(&s)?;
            Ok((s, h))
        }
    };
    let norm_heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };

    let lora_ad = model.active_adapter();
    use crate::lora::Module as M;
    for (i, layer) in model.layers.iter().enumerate() {
        let lora = |m: M| lora_ad.get(i, m);
        let h = layer.input_norm.forward(&x)?;
        match &layer.mixer {
            Mixer::Linear(la) => {
                let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                let y = if b == 1 {
                    let prev = tx.linear_state(0, i);
                    let (y0, st) = la.forward_adapted_with(&h, prev, &ads, mm)?;
                    tx.set_linear_state(0, i, st)?;
                    y0
                } else {
                    let mut parts = Vec::with_capacity(b);
                    for (s, &(lo, hi, _)) in spans.iter().enumerate() {
                        let h_s = h.try_slice(1, lo, hi)?;
                        let prev = tx.linear_state(s, i);
                        let (y_s, st) = la.forward_adapted_with(&h_s, prev, &ads, mm)?;
                        tx.set_linear_state(s, i, st)?;
                        parts.push(y_s);
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    Array::try_concatenate(&refs, 1)?
                };
                let (x_next, hn) = fast_or_unfused(&x, &y, &layer.post_attn_norm)?;
                x = crate::lora::feed_forward_add(model, i, layer, &hn, &x_next)?;
            }
            Mixer::Attention(a) => {
                let pool_layer = geom
                    .layer_to_pool
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| Error::Internal(format!("missing pool_layer mapping for attention layer {i}")))?;
                let qkv = crate::lora::adapt_all(
                    a.qkv.forward_with(&h, mm)?,
                    &h,
                    &[lora(M::Q), lora(M::K), lora(M::V)],
                )?;
                let [yq, yk, yv] = qkv.as_slice() else {
                    return Err(Error::Internal("qkv yields three outputs".into()));
                };
                let (yq, gate) = if a.output_gate {
                    let qg = yq.try_reshape(&[1, m_tot, c.num_heads, 2 * c.head_dim])?;
                    let gate = qg
                        .try_slice(-1, c.head_dim, 2 * c.head_dim)?
                        .try_reshape(&[1, m_tot, c.num_heads * c.head_dim])?;
                    (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
                } else {
                    (yq.clone(), None)
                };
                let q_normed = norm_heads(&yq, c.num_heads, &a.q_norm)?;
                let k_normed = norm_heads(yk, c.num_kv_heads, &a.k_norm)?;
                let v_heads = yv.try_reshape(&[1, m_tot, c.num_kv_heads, c.head_dim])?;

                let mut owned_qkv = Vec::with_capacity(b);
                let mut pre_rope = Vec::new();
                for (s, &(lo, hi, _)) in spans.iter().enumerate() {
                    let (cos_s, sin_s) = &rope_tables[s];
                    let pre_q = q_normed
                        .try_slice(1, lo, hi)?
                        .try_transpose(&[0, 2, 1, 3])?;
                    let q_s = pre_q.try_rope(cos_s, sin_s, false)?;
                    let q_s = match &q_temps[s] {
                        Some(ts) => q_s.try_binary(ts, BinaryOp::Mul)?,
                        None => q_s,
                    };
                    let pre_k = k_normed
                        .try_slice(1, lo, hi)?
                        .try_transpose(&[0, 2, 1, 3])?;
                    let k_s = pre_k.try_rope(cos_s, sin_s, false)?;
                    if sparse_paged {
                        let q0 = match &q_temps[s] {
                            Some(ts) => pre_q.try_binary(ts, BinaryOp::Mul)?,
                            None => pre_q,
                        };
                        pre_rope.push((q0, pre_k));
                    }
                    let v_s = v_heads.try_slice(1, lo, hi)?.try_transpose(&[0, 2, 1, 3])?;
                    owned_qkv.push((q_s, k_s, v_s));
                }
                let slot_qkv: Vec<SlotQkv<'_>> =
                    owned_qkv.iter().map(|(q, k, v)| SlotQkv { q, k, v }).collect();
                let slot_outs = tx.write_and_attend_pre_rope(
                    pool_layer,
                    &slot_qkv,
                    sparse_paged.then_some(pre_rope.as_slice()),
                    scale,
                    model.attn_impl,
                    model.exec_mode,
                    bypass_sparse,
                    spill_routes,
                )?;

                let o = if b == 1 {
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
                };
                let o = match &gate {
                    Some(g) => o.try_binary(
                        &crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?
                            .try_astype(o.dtype())?,
                        BinaryOp::Mul,
                    )?,
                    None => o,
                };
                let (x_next, hn) = if norm_fast_ok(&x, &layer.post_attn_norm) {
                    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
                    fast_or_unfused(&x, &yo, &layer.post_attn_norm)?
                } else {
                    let s = crate::lora::linear_adapted_add(&a.o, &o, &x, lora(M::O), mm)?;
                    let hn = layer.post_attn_norm.forward(&s)?;
                    (s, hn)
                };
                x = crate::lora::feed_forward_add(model, i, layer, &hn, &x_next)?;
            }
        }
    }

    let per_slot = slice_and_project_paged_logits(model, x, &spans, all_rows_per_slot, m_tot)?;
    let root_refs: Vec<&Array> = per_slot.iter().collect();
    tx.commit_with_roots(&root_refs)?;
    Ok(per_slot)
}
