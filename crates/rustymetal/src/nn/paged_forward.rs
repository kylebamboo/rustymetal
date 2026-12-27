//! Single-graph paged KV forward bridge (`LlamaModel::forward_batch_tokens_paged`).
//!
//! Runs `B >= 1` independent sequences (each backed by a [`PagedSeq`] in a shared
//! [`PagedKvPool`]) through one `[1, M_tot, hidden_size]` projection/MLP pass and one
//! `crate::eval` via [`PagedBatchWriteTx`]:
//! - Supports `ArchId::Standard | ArchId::MiniCpm5` with `sliding_window == None`,
//!   `layer_attn == None`, no recurrent state, no `Llama4`, no steering, no multimodal projector,
//!   with exact attention or Fast GPU attention (dense or eligible `Tq4` / `TqK8V4`).
//! - Preserves `q_norm`/`k_norm`, `output_gate`, `attn_temp_scale`, and active LoRA adapters.
//! - Dense `Exact` matches contiguous `LlamaModel::forward` / `forward_batch_tokens_selected`
//!   at `0-ULP` (`to_bits()`) on both GPU and CPU; `Tq4`/`TqK8V4` `Exact` is `0-ULP` GPU == CPU.

use super::arch::ArchId;
use super::layers::{Mixer, RmsNorm};
use super::model::LlamaModel;
use crate::kvcache::{PagedKvPool, PagedSeq, SlotQkv};
use crate::{Array, AttnImpl, BinaryOp, Error, ExecMode, Result};

impl LlamaModel {
    /// Validate that `self` and `pool` satisfy the full-causal paged forward contract.
    fn check_paged_forward_eligible(&self, pool: &PagedKvPool) -> Result<()> {
        self.check_active_adapter()?;
        if self.attn_impl == AttnImpl::Flash
            && (self.exec_mode != ExecMode::Fast || self.device != crate::Device::Gpu)
        {
            return Err(Error::Unsupported(format!(
                "paged_kv: attention impl {:?} is not supported (exact only)",
                self.attn_impl
            )));
        }
        if self.llama4.is_some() {
            return Err(Error::Unsupported(
                "--paged-kv: Llama 4 decoder is not supported in paged serve yet".into(),
            ));
        }
        if self.steer.is_some() {
            return Err(Error::Unsupported(
                "--paged-kv cannot be combined with residual steering".into(),
            ));
        }
        if self.media.is_some() {
            return Err(Error::Unsupported(
                "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)".into(),
            ));
        }
        let has_recurrent = self.qwen4.is_some()
            || self.inkling2.is_some()
            || self.glm5.is_some()
            || self.nemotron_h.is_some()
            || self.nemochonk.is_some()
            || self.deepseek41.is_some()
            || self.layers.iter().any(|l| !matches!(l.mixer, Mixer::Attention(_)));
        if has_recurrent {
            return Err(Error::Unsupported(
                "paged_kv: model has recurrent state; paged KV is not supported".into(),
            ));
        }
        let is_tq4 = pool.quant().is_some_and(|q| q.is_tq4() || q.is_sealed());
        if is_tq4 && self.config.sliding_window.is_some() {
            return Err(Error::Unsupported(crate::kvcache::tq4::ERR_SWA_WINDOW_SHIFT.into()));
        }
        let arch = self.arch_id();
        if !matches!(arch, ArchId::Standard | ArchId::MiniCpm5)
            || self.config.sliding_window.is_some()
            || self.config.layer_attn.is_some()
            || (pool.quant().is_some() && !is_tq4)
        {
            return Err(Error::Unsupported(
                "paged_kv: only full-mode non-quantised KV is supported".into(),
            ));
        }
        if pool.quant().is_some_and(|quant| quant.is_tq4()) {
            reference::tq4::check_head_dim(self.config.head_dim).map_err(Error::Unsupported)?;
        }
        if pool.device() != self.device {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens_paged: pool device {:?} != model device {:?}",
                pool.device(),
                self.device
            )));
        }
        if pool.layers() != self.layers.len()
            || pool.hkv() != self.config.num_kv_heads
            || pool.head_dim() != self.config.head_dim
        {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens_paged: pool geometry (L={}, Hkv={}, D={}) mismatches model (L={}, Hkv={}, D={})",
                pool.layers(),
                pool.hkv(),
                pool.head_dim(),
                self.layers.len(),
                self.config.num_kv_heads,
                self.config.head_dim
            )));
        }
        Ok(())
    }

    /// Advance `B = slot_tokens.len()` sequences in `pool` by ragged token spans `[m_0, ..., m_{B-1}]`
    /// (`M_tot = sum(m_s)`) in one lazy graph with zero full-pool copies.
    ///
    /// Returns one evaluated logits [`Array`] per slot: `[m_s, vocab_size]` when
    /// `all_rows_per_slot[s]` is `true`, or `[1, vocab_size]` (last row only) when `false`.
    /// On any error, `pool` and every `seq` remain rolled back to their pre-call state.
    pub fn forward_batch_tokens_paged(
        &self,
        pool: &mut PagedKvPool,
        seqs: &mut [&mut PagedSeq],
        slot_tokens: &[&[u32]],
        all_rows_per_slot: &[bool],
    ) -> Result<Vec<Array>> {
        self.forward_batch_tokens_paged_with_opts(pool, seqs, slot_tokens, all_rows_per_slot, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_batch_tokens_paged_with_opts(
        &self,
        pool: &mut PagedKvPool,
        seqs: &mut [&mut PagedSeq],
        slot_tokens: &[&[u32]],
        all_rows_per_slot: &[bool],
        bypass_sparse: Option<&[bool]>,
        spill_routes: Option<&[Vec<Option<crate::kvcache::pool::PagedSpillRouteLayer>>]>,
    ) -> Result<Vec<Array>> {
        self.check_paged_forward_eligible(pool)?;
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

        let c = &self.config;
        let dev = self.device;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mm = self.effective_matmul();
        let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

        // Precompute per-slot RoPE tables and flattened token spans before mutably borrowing `seqs`.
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

        // Shape `[1, M_tot, hidden_size]` so every linear projection and MLP shares one weight read.
        let mut x = self.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
        let mut q_temps = Vec::with_capacity(b);
        for (&(_, _, m), &off) in spans.iter().zip(&start_lens) {
            q_temps.push(super::attn_temp_scale_array(c.attn_temp_scale, off, m, x.dtype(), dev)?);
        }

        let norm_heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };

        for (i, layer) in self.layers.iter().enumerate() {
            let Mixer::Attention(a) = &layer.mixer else {
                return Err(Error::Internal("forward_batch_tokens_paged expected Attention mixer".into()));
            };
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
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
            let slot_outs =
                tx.write_and_attend_pre_rope(i, &slot_qkv, sparse_paged.then_some(pre_rope.as_slice()),
                    scale, self.attn_impl, self.exec_mode, bypass_sparse, spill_routes)?;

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
            let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
            x = add(&x, &yo)?;
            let yd = crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?;
            x = add(&x, &yd)?;
        }

        // Slice hidden rows per `all_rows_per_slot` before final norm + `lm_head`.
        let mut slot_out_rows = Vec::with_capacity(b);
        let (head_in, logits_rows) = if all_rows_per_slot.iter().zip(&spans).any(|(&all, &(_, _, m))| !all && m > 1) {
            let mut parts = Vec::with_capacity(b);
            let mut n_rows = 0usize;
            for (&all, &(lo, hi, m)) in all_rows_per_slot.iter().zip(&spans) {
                if all || m == 1 {
                    parts.push(x.try_slice(1, lo, hi)?);
                    slot_out_rows.push(m);
                    n_rows += m;
                } else {
                    parts.push(x.try_slice(1, hi - 1, hi)?);
                    slot_out_rows.push(1);
                    n_rows += 1;
                }
            }
            if parts.len() == 1 {
                (parts.swap_remove(0), n_rows)
            } else {
                let refs: Vec<&Array> = parts.iter().collect();
                (Array::try_concatenate(&refs, 1)?, n_rows)
            }
        } else {
            for &(_, _, m) in &spans {
                slot_out_rows.push(m);
            }
            (x, m_tot)
        };

        let h_flat = head_in.try_reshape(&[logits_rows, c.hidden_size])?;
        let logits = self.logits_from_hidden(&h_flat)?;
        let per_slot = if b == 1 {
            vec![logits]
        } else {
            let mut out = Vec::with_capacity(b);
            let mut row_cursor = 0usize;
            for rows in slot_out_rows {
                out.push(logits.try_slice(0, row_cursor, row_cursor + rows)?);
                row_cursor += rows;
            }
            out
        };
        let root_refs: Vec<&Array> = per_slot.iter().collect();
        tx.commit_with_roots(&root_refs)?;
        Ok(per_slot)
    }
}
