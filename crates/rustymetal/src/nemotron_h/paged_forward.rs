//! Single-graph paged KV forward bridge for LFM2 / LFM2-MoE (`ArchId::Lfm2`).
//!
//! Runs `B >= 1` ragged sequences on [`NemotronHExtra`] when `nh.config.lfm2.is_some()` (refusing
//! Mamba2 `NemotronH` stacks):
//! - Keeps the `F32` residual stream (`x.try_astype(F32)`) over `F32` / `BF16` / `F16` paged KV
//!   planes (`f32_kv{bf16,f16}` dense/flash/fast/sealed kernels).
//! - Compacts attention blocks onto `0..num_attn_layers` via [`PagedPoolGeometry`].
//! - Runs per-slot [`crate::lfm2::ShortConv`] (`NhMixer::Conv`) and stages updated
//!   [`crate::linear::LinearState`]s atomically inside [`crate::kvcache::PagedBatchWriteTx`].
//! - Matches contiguous `nemotron_h::forward_hidden` at `0-ULP` (`to_bits()`) in `Exact` dense mode
//!   on GPU and CPU (`AttnImpl::Exact` and `AttnImpl::Flash`).

use super::{NemotronHExtra, NhMixer};
use crate::kvcache::pool::PagedSpillRouteLayer;
use crate::kvcache::{PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use crate::nn::{LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Device, Dtype, Error, ExecMode, Result};

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batch_tokens_paged_lfm2(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    geom: &PagedPoolGeometry,
    pool: &mut PagedKvPool,
    seqs: &mut [&mut PagedSeq],
    slot_tokens: &[&[u32]],
    all_rows_per_slot: &[bool],
    bypass_sparse: Option<&[bool]>,
    spill_routes: Option<&[Vec<Option<PagedSpillRouteLayer>>]>,
) -> Result<Vec<Array>> {
    if nh.is_mamba_stack() {
        return Err(Error::Unsupported(
            "paged_kv: model has recurrent state; paged KV is not supported".into(),
        ));
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(format!(
            "LoRA adapters are not yet supported on {} models",
            nh.config.label()
        )));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!(
            "residual steering is not yet supported on {} models",
            nh.config.label()
        )));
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

    let c = &model.config;
    let dev = model.device;
    let mm = model.effective_matmul();
    let scale = 1.0 / (c.head_dim as f32).sqrt();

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
            c.head_dim,
            c.rope_theta,
            &crate::rope::Scaling::None,
            u64::from(off32) + m as u64,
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
        .try_reshape(&[1, m_tot, c.hidden_size])?
        .try_astype(Dtype::F32)?;
    let dt = x.dtype();
    let can_fast_add_norm = model.exec_mode == ExecMode::Fast
        && dev == Device::Gpu
        && m_tot <= crate::array::FAST_NORM_PAIR_MAX_ROWS
        && crate::eval::fast_norm::fast_fusion_caps().1;

    let norm_heads = |y: &Array, nh_count: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[1, m_tot, nh_count, c.head_dim])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };

    let mut next_h: Option<Array> = None;
    for (i, blk) in nh.layers.iter().enumerate() {
        let h = match next_h.take() {
            Some(h_pre) => h_pre,
            None => blk.norm.forward(&x)?,
        };
        let out = match &blk.mixer {
            NhMixer::Conv(m) => {
                if b == 1 {
                    let prev = tx.linear_state(0, i);
                    let (y0, st) = m.forward(&h, prev, mm)?;
                    tx.set_linear_state(0, i, st)?;
                    y0
                } else {
                    let mut parts = Vec::with_capacity(b);
                    for (s, &(lo, hi, _)) in spans.iter().enumerate() {
                        let h_s = h.try_slice(1, lo, hi)?;
                        let prev = tx.linear_state(s, i);
                        let (y_s, st) = m.forward(&h_s, prev, mm)?;
                        tx.set_linear_state(s, i, st)?;
                        parts.push(y_s);
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    Array::try_concatenate(&refs, 1)?
                }
            }
            NhMixer::Attention(a) => {
                let pool_layer = geom
                    .layer_to_pool
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| Error::Internal(format!("missing pool_layer mapping for LFM2 attention block {i}")))?;
                let qkv = a.qkv.forward_with(&h, mm)?;
                let [yq, yk, yv] = qkv.as_slice() else {
                    return Err(Error::Internal(format!("{} qkv yields three outputs", nh.config.label())));
                };
                let q_normed = norm_heads(yq, c.num_heads, &a.q_norm)?;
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
                    let pre_k = k_normed
                        .try_slice(1, lo, hi)?
                        .try_transpose(&[0, 2, 1, 3])?;
                    let k_s = pre_k.try_rope(cos_s, sin_s, false)?;
                    if sparse_paged {
                        pre_rope.push((pre_q, pre_k));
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
                a.o.forward_with(&o, mm)?
            }
            NhMixer::Ffn(f) => {
                let _reap_blk = crate::prune::reap_collect::enter_block(i / 2);
                f.forward_with(&h.try_reshape(&[m_tot, c.hidden_size])?, mm)?
                    .try_reshape(&[1, m_tot, c.hidden_size])?
            }
            NhMixer::Mamba(_) | NhMixer::Mlp { .. } | NhMixer::Moe(_) => {
                return Err(Error::Unsupported(
                    "paged_kv: model has recurrent state; paged KV is not supported".into(),
                ));
            }
        };
        if can_fast_add_norm
            && out.dtype() == dt
            && let Some(nblk) = nh.layers.get(i + 1)
            && nblk.norm.weight.shape() == [c.hidden_size]
            && (nblk.norm.weight.dtype() == dt || nblk.norm.weight.dtype() == Dtype::F32)
            && nblk.norm.weight.device() == x.device()
        {
            let (s, nh_h) = x.try_fast_add_rms_norm(&out, &nblk.norm.weight, nblk.norm.eps)?;
            x = s;
            next_h = Some(nh_h);
        } else {
            x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
        }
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
