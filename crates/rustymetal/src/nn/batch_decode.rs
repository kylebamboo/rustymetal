//! Ragged `B > 1` batched single-token decode (`LlamaModel::forward_batch_decode`).
//!
//! Runs `B` independent serving slots (each with its own [`KvCache`] at its own arbitrary context
//! length `offset_s = caches[s].len()`) in one graph:
//! - Embedding, RMSNorm, QKV, O, MLP/MoE, and LM head execute as `[1, B, D]` batched matmuls,
//!   reading model weights **once** across all `B` slots (`t1_gguf_qmv_m4` for `B in 2..=4`).
//! - Per-slot RoPE and KV attention operate independently on each slot's cache at `offset_s`.
//! - Under `ExecMode::Exact`, produces **`0-ULP` bit-identical** logits to `B` independent
//!   `LlamaModel::forward(&[tok_s], caches[s], true)` calls on both GPU and CPU.
//! - The active LoRA adapter (`model.adapter` or a [`crate::lora::override_adapter`] override,
//!   shared by all `B` slots) is applied exactly as the single-slot forward applies it: its
//!   `f32` `x·Aᵀ·Bᵀ` deltas are per row, so batching the rows keeps every slot's bits.

use super::layers::{Mixer, RmsNorm};
use super::model::LlamaModel;
use crate::kvcache::KvCache;
use crate::{Array, BinaryOp, Error, Result};

impl LlamaModel {
    /// Whether `forward_batch_decode` executes a native `B > 1` batched forward (reading weights
    /// once across all slots) rather than falling back to sequential per-slot `forward()` calls.
    /// An active LoRA adapter (shared by all slots of the call) keeps the native path; residual
    /// steering does not.
    pub fn supports_batch_decode(&self) -> bool {
        matches!(
            self.arch_caps().depth.native_batch_decode,
            super::NativeBatchKind::GenericGqa | super::NativeBatchKind::Specialized
        )
    }

    /// Whether the generic batched GQA forward in [`Self::forward_batch_tokens`] computes this
    /// model's own forward: plain attention layers, no steering, and no architecture with its own
    /// forward (gpt-oss's sinks, windows and expert biases, DeepSeek2's MLA, ...). Everything
    /// else falls back to per-slot `forward()` calls.
    fn generic_gqa_batch(&self) -> bool {
        self.arch_caps().depth.native_batch_decode == super::NativeBatchKind::GenericGqa
    }

    /// Advance `B = tokens.len()` independent decode slots by 1 token each, sharing a single pass
    /// over all projection and FFN weights. Returns logits of shape `[B, vocab_size]`.
    pub fn forward_batch_decode(&self, tokens: &[u32], caches: &mut [&mut KvCache]) -> Result<Array> {
        let slices: Vec<&[u32]> = tokens.iter().map(std::slice::from_ref).collect();
        self.forward_batch_tokens(&slices, caches, false)
    }

    /// Advance `B = slot_tokens.len()` independent slots by ragged token spans `[m_0, ..., m_{B-1}]`
    /// (`M_tot = sum(m_s)`), sharing a single pass over all projection and FFN/MoE weights.
    ///
    /// When `capture_spec_steps` is true, each slot with `m_s > 1` captures intermediate recurrent /
    /// PLE prefix states so [`KvCache::truncate_speculative`] can rewind rejected draft tokens in O(1).
    /// Returns flattened logits of shape `[M_tot, vocab_size]`.
    pub fn forward_batch_tokens(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
    ) -> Result<Array> {
        self.forward_batch_tokens_inner(slot_tokens, caches, capture_spec_steps, None)
    }

    fn forward_batch_tokens_inner(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
        all_rows_per_slot: Option<&[bool]>,
    ) -> Result<Array> {
        let b = slot_tokens.len();
        if b == 0 || b != caches.len() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens: slot_tokens ({b}) must be non-empty and match caches ({})",
                caches.len()
            )));
        }
        if b == 1 {
            let last_only = all_rows_per_slot.is_some_and(|f| !f[0]);
            return if capture_spec_steps && !(caches[0].is_sealed() && last_only) {
                caches[0].forward_speculative_with_last_only(self, slot_tokens[0], last_only)
            } else {
                self.forward(slot_tokens[0], caches[0], last_only)
            };
        }
        self.check_active_adapter()?;
        let sealed = caches.iter().any(|c| c.config().quant.is_some_and(crate::kvcache::KvQuant::is_sealed));
        if let Some(q4) = &self.qwen4
            && self.steer.is_none()
            && self.attn_impl != crate::AttnImpl::Flash
        {
            return crate::qwen4::forward_batch_tokens_selected(
                self, q4, slot_tokens, caches, capture_spec_steps, all_rows_per_slot,
            );
        }
        if let Some(g4) = &self.gemma4 {
            if g4.config.has_ple_or_kv_sharing() {
                return Err(Error::Unsupported(
                    "Gemma 4 PLE / KV-sharing model does not support batched decode (B > 1) in this build: use B = 1".into(),
                ));
            }
            if !sealed && self.steer.is_none()
                && slot_tokens.iter().zip(caches.iter()).all(|(tokens, ca)| ca.ring_chunk_cap().is_none_or(|cap| tokens.len() <= cap))
            {
                return crate::gemma4::forward_batch_tokens_selected(
                    self, g4, slot_tokens, caches, all_rows_per_slot,
                );
            }
        }
        let mla_sparse = caches.iter().any(|cache| cache.config().dyadic_sparse.is_some());
        if let Some(ds) = &self.deepseek2
            && self.steer.is_none() && !mla_sparse
        {
            return crate::deepseek2::forward_batch_tokens_selected(
                self, ds, slot_tokens, caches, capture_spec_steps, all_rows_per_slot,
            );
        }
        if let Some(g5) = &self.glm5
            && self.steer.is_none() && !mla_sparse
        {
            return crate::glm5::forward_batch_tokens_selected(
                self, g5, slot_tokens, caches, capture_spec_steps, all_rows_per_slot,
            );
        }
        // Specialized architectures or steering fall back cleanly to per-slot forwards.
        if sealed || !self.generic_gqa_batch() {
            let undos: Vec<_> = caches.iter().map(|ca| ca.graph_undo()).collect();
            let mut rows = Vec::with_capacity(b);
            let mut readout_start = 0;
            for (s, &toks) in slot_tokens.iter().enumerate() {
                let last_only = all_rows_per_slot.is_some_and(|f| !f[s]);
                let readout_end = readout_start + if last_only { 1 } else { toks.len() };
                let res = (|| {
                    let _readout = crate::steer::bank::gather_readout_rows(readout_start..readout_end)?;
                    if capture_spec_steps && !(caches[s].is_sealed() && last_only) {
                        caches[s].forward_speculative_with_last_only(self, toks, last_only)
                    } else {
                        self.forward(toks, caches[s], last_only)
                    }
                })();
                readout_start = readout_end;
                match res {
                    Ok(r) => rows.push(r),
                    Err(e) => {
                        for (ca, u) in caches.iter_mut().zip(undos) {
                            ca.restore_graph_undo(u);
                        }
                        return Err(e);
                    }
                }
            }
            let refs: Vec<&Array> = rows.iter().collect();
            return match Array::try_concatenate(&refs, 0) {
                Ok(out) => Ok(out),
                Err(e) => {
                    for (ca, u) in caches.iter_mut().zip(undos) {
                        ca.restore_graph_undo(u);
                    }
                    Err(e)
                }
            };
        }

        let c = &self.config;
        let dev = self.device;
        let n_layers = self.layers.len();
        let mut m_tot = 0usize;
        for (s, (toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
            if toks.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "forward_batch_tokens: slot[{s}] has 0 tokens"
                )));
            }
            m_tot += toks.len();
            if ca.num_layers() != n_layers {
                return Err(Error::InvalidArgument(format!(
                    "forward_batch_tokens: cache[{s}] has {} layers, model has {n_layers}",
                    ca.num_layers()
                )));
            }
        }
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mm = self.effective_matmul();
        let fast = self.exec_mode == crate::ExecMode::Fast;
        let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

        // Precompute per-slot RoPE tables and flattened offsets.
        let mut rope_tables = Vec::with_capacity(b);
        let mut spans = Vec::with_capacity(b);
        let mut flat_tokens = Vec::with_capacity(m_tot);
        let mut cursor = 0usize;
        for (&toks, ca) in slot_tokens.iter().zip(caches.iter()) {
            let m = toks.len();
            let off = ca.len();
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

        // Shape `[1, M_tot, hidden_size]` so every linear projection shares one weight read.
        let mut x = self.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
        let mut q_temps = Vec::with_capacity(b);
        for (&(_, _, m), ca) in spans.iter().zip(caches.iter()) {
            q_temps.push(super::attn_temp_scale_array(c.attn_temp_scale, ca.len(), m, x.dtype(), dev)?);
        }
        let mut new_kv: Vec<crate::kvcache::NewKv> =
            (0..b).map(|_| Vec::with_capacity(n_layers)).collect();
        let new_lin: Vec<Vec<Option<crate::linear::LinearState>>> =
            (0..b).map(|_| vec![None; n_layers]).collect();

        let norm_heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };

        for (i, layer) in self.layers.iter().enumerate() {
            let Mixer::Attention(a) = &layer.mixer else {
                return Err(Error::Internal("batch_decode expected Attention mixer".into()));
            };
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, mm)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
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

            let mut slot_qkv = Vec::with_capacity(b);
            for (s, &(lo, hi, m)) in spans.iter().enumerate() {
                let (cos_s, sin_s) = &rope_tables[s];
                let q_s = q_normed
                    .try_slice(1, lo, hi)?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_rope(cos_s, sin_s, false)?;
                let q_s = match &q_temps[s] {
                    Some(ts) => q_s.try_binary(ts, BinaryOp::Mul)?,
                    None => q_s,
                };
                let k_s = k_normed
                    .try_slice(1, lo, hi)?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_rope(cos_s, sin_s, false)?;
                let v_s = v_heads.try_slice(1, lo, hi)?.try_transpose(&[0, 2, 1, 3])?;
                slot_qkv.push((q_s, k_s, v_s, m));
            }
            let (o, layer_kvs) = self.attend_batch_layer_gqa(caches, i, &slot_qkv, scale, fast, dev)?;
            for (dst, kv_s) in new_kv.iter_mut().zip(layer_kvs) {
                dst.push(Some(kv_s));
            }
            let o = match &gate {
                Some(g) => o.try_binary(
                    &crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?.try_astype(o.dtype())?,
                    BinaryOp::Mul,
                )?,
                None => o,
            };
            let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
            x = add(&x, &yo)?;
            let yd = crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?;
            x = add(&x, &yd)?;
        }

        let captures = caches.iter().zip(&spans).map(|(ca, &(lo, hi, m))| {
            if ca.mtp_capture_enabled() {
                let h = x.try_slice(1, lo, hi)?.try_reshape(&[m, c.hidden_size])?;
                Ok(Some(self.norm_hidden_for_logits(&h)?))
            } else {
                Ok(None)
            }
        }).collect::<Result<Vec<_>>>()?;
        // Build final norm + lm_head before committing caches so any error leaves caches untouched.
        let (head_in, logits_rows) = match all_rows_per_slot {
            Some(flags) if flags.iter().zip(&spans).any(|(&all, &(_, _, m))| !all && m > 1) => {
                let mut parts = Vec::with_capacity(b);
                let mut n_rows = 0usize;
                for (&all, &(lo, hi, m)) in flags.iter().zip(&spans) {
                    if all || m == 1 {
                        parts.push(x.try_slice(1, lo, hi)?);
                        n_rows += m;
                    } else {
                        parts.push(x.try_slice(1, hi - 1, hi)?);
                        n_rows += 1;
                    }
                }
                let refs: Vec<&Array> = parts.iter().collect();
                (Array::try_concatenate(&refs, 1)?, n_rows)
            }
            _ => (x, m_tot),
        };
        let h_flat = head_in.try_reshape(&[logits_rows, c.hidden_size])?;
        let logits = self.logits_from_hidden(&h_flat)?;
        for ((((ca, kv), lin), &(_, _, m)), capture) in caches.iter_mut().zip(new_kv).zip(new_lin).zip(&spans).zip(captures) {
            ca.commit(kv, lin, m);
            if let Some(h) = capture {
                ca.set_mtp_hidden(h);
            }
        }
        Ok(logits)
    }

    /// Attend one generic GQA layer across `B` decode slots upstream of KV append:
    /// - Groups eligible full-history native-`F16` shared-trunk slots (`B >= 2`, `swa_window == 0`,
    ///   `D in {64, 128, 256}`, `trunk_len >= 128`, `sum_s m_s * gqa_ratio >= 16`) by trunk
    ///   identity and dispatches `Prim::FastRadixTrunkDecodeBatch` (`use_mma = true`), appending
    ///   new tokens only into each slot's private tail.
    /// - Routes remaining unshared or non-qualifying slots through `attend_swa` (which uses
    ///   zero-copy 2-segment `T1` Split-K when a slot carries a `SharedKvTrunk`).
    #[allow(clippy::too_many_arguments)]
    fn attend_batch_layer_gqa(
        &self,
        caches: &[&mut KvCache],
        layer: usize,
        slot_qkv: &[(Array, Array, Array, usize)],
        scale: f32,
        fast: bool,
        dev: crate::Device,
    ) -> Result<(Array, Vec<crate::kvcache::KvLayer>)> {
        use crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH;
        use crate::kvcache::{KvPlane, LayerTrunkView, MIN_RADIX_TRUNK_LEN, TrunkGroupKey};
        let c = &self.config;
        let b = caches.len();
        let gqa = c.num_heads / c.num_kv_heads;
        let swa_w = self.swa_window()?;
        let can_radix_mma = fast
            && dev == crate::Device::Gpu
            && b >= 2
            && swa_w == 0
            && matches!(c.head_dim, 64 | 128 | 256)
            && matches!(slot_qkv[0].0.dtype(), crate::Dtype::F16 | crate::Dtype::F32);

        let mut slot_outs: Vec<Option<Array>> = vec![None; b];
        let mut slot_kvs: Vec<Option<crate::kvcache::KvLayer>> = vec![None; b];
        let mut whole_out: Option<Array> = None;

        if can_radix_mma {
            let mut groups: Vec<(TrunkGroupKey, LayerTrunkView, Vec<usize>)> = Vec::new();
            for (s, ca) in caches.iter().enumerate() {
                if let Some(tv) = ca.shared_trunk_for_layer(layer)
                    && tv.trunk_len >= MIN_RADIX_TRUNK_LEN
                    && ca.len() >= tv.trunk_len
                {
                    if let Some((_, _, slots)) = groups.iter_mut().find(|(k, _, _)| *k == tv.key) {
                        slots.push(s);
                    } else {
                        let key = tv.key;
                        groups.push((key, tv, vec![s]));
                    }
                }
            }

            for (_, tv, slots) in groups {
                for chunk in slots.chunks(MAX_FLASH_DECODE_BATCH) {
                    let sum_m: usize = chunk.iter().map(|&s| slot_qkv[s].3).sum();
                    if chunk.len() < 2 || sum_m.saturating_mul(gqa) < 16 {
                        continue;
                    }
                    let mut q_parts = Vec::with_capacity(chunk.len());
                    let mut tail_ks = Vec::with_capacity(chunk.len());
                    let mut tail_vs = Vec::with_capacity(chunk.len());
                    let mut meta_u32 = Vec::with_capacity(sum_m * 4);
                    let mut max_tail_vis = 0u32;
                    let trunk_u32 = u32::try_from(tv.trunk_len)
                        .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
                    for (local_s, &s) in chunk.iter().enumerate() {
                        let (q_s, k_s, v_s, m_s) = &slot_qkv[s];
                        let (tail_k, tail_v) = caches[s].append_kv_raw(layer, k_s, v_s)?;
                        slot_kvs[s] = Some((KvPlane::Single(tail_k.clone()), KvPlane::Single(tail_v.clone())));
                        q_parts.push(q_s);
                        tail_ks.push(tail_k);
                        tail_vs.push(tail_v);
                        let base_len = caches[s].len();
                        for ti in 0..*m_s {
                            let k_end = base_len + ti + 1;
                            let tail_vis = k_end.saturating_sub(tv.trunk_len);
                            max_tail_vis = max_tail_vis.max(tail_vis as u32);
                            meta_u32.push(local_s as u32);
                            meta_u32.push(0u32);
                            meta_u32.push(
                                u32::try_from(k_end)
                                    .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?,
                            );
                            meta_u32.push(trunk_u32);
                        }
                    }
                    let q_grp = Array::try_concatenate(&q_parts, 2)?;
                    let meta = Array::from_indices(&meta_u32, &[sum_m, 4], dev)?;
                    let o_grp = Array::try_fast_radix_trunk_decode_batch_owned(
                        &q_grp,
                        &meta,
                        &tv.k,
                        &tv.v,
                        &tail_ks,
                        &tail_vs,
                        scale,
                        tv.trunk_len,
                        max_tail_vis,
                        true,
                        tv.owner_id,
                    )?;
                    if chunk.len() == b && chunk.iter().enumerate().all(|(idx, &s)| idx == s) {
                        whole_out = Some(o_grp);
                    } else {
                        let mut cur = 0usize;
                        for &s in chunk {
                            let m_s = slot_qkv[s].3;
                            slot_outs[s] = Some(o_grp.try_slice(1, cur, cur + m_s)?);
                            cur += m_s;
                        }
                    }
                }
            }
        }

        if let Some(o_all) = whole_out {
            let kvs = slot_kvs
                .into_iter()
                .map(|kv| kv.ok_or_else(|| Error::Internal("missing slot KV in radix-trunk group".into())))
                .collect::<Result<Vec<_>>>()?;
            return Ok((o_all, kvs));
        }

        let mut outs = Vec::with_capacity(b);
        let mut kvs = Vec::with_capacity(b);
        for s in 0..b {
            if let (Some(o_s), Some(kv_s)) = (slot_outs[s].take(), slot_kvs[s].take()) {
                outs.push(o_s);
                kvs.push(kv_s);
            } else {
                let (q_s, k_s, v_s, m_s) = &slot_qkv[s];
                let (o_s, kv_s) = self.attend_swa(caches[s], layer, q_s, k_s, v_s, scale, fast)?;
                outs.push(
                    o_s.try_transpose(&[0, 2, 1, 3])?
                        .try_reshape(&[1, *m_s, c.num_heads * c.head_dim])?,
                );
                kvs.push(kv_s);
            }
        }
        let o_refs: Vec<&Array> = outs.iter().collect();
        Ok((Array::try_concatenate(&o_refs, 1)?, kvs))
    }

    /// Like [`Self::forward_batch_tokens`], but when `all_rows_per_slot[s]` is `false` only emits
    /// the last token's logits row for slot `s`, slicing hidden rows before final norm + `lm_head`
    /// across all architectures and `B == 1` speculative capture.
    pub fn forward_batch_tokens_selected(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
        all_rows_per_slot: &[bool],
    ) -> Result<Array> {
        let b = slot_tokens.len();
        if b == 0 || b != caches.len() || b != all_rows_per_slot.len() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens_selected: mismatched lengths ({b}, {}, {})",
                caches.len(),
                all_rows_per_slot.len()
            )));
        }
        // Every path in `forward_batch_tokens_inner` (B == 1 including `capture_spec_steps`,
        // native Qwen4/Gemma4/DeepSeek2/Glm5Next/GQA batches, and the per-slot fallback)
        // slices hidden rows before final norm + `lm_head` when `all_rows_per_slot` is `Some`.
        self.forward_batch_tokens_inner(slot_tokens, caches, capture_spec_steps, Some(all_rows_per_slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCacheConfig;
    use crate::nn::{Config, Weights};
    use crate::steer::{PositionTarget, ResidualSteer};
    use crate::Device;
    use std::collections::{HashMap, HashSet};

    fn tiny_test_model(dev: Device) -> Result<LlamaModel> {
        let (d, h, hkv, hd, f, vocab, layers) = (16usize, 2usize, 2usize, 8usize, 32usize, 96usize, 1usize);
        let cfg = format!(
            r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
        );
        let config = Config::from_json(&crate::json::parse(&cfg)?)?;
        let mut seed = 0x5052_4546_494c_4c30u64;
        let mut next = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed as f32 / u64::MAX as f32) * 2.0 - 1.0) * 0.25
        };
        let mut wts = HashMap::new();
        let mut add = |name: String, shape: &[usize], center: f32| -> Result<()> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + next()).collect();
            wts.insert(name, Array::from_slice(&v, shape, dev)?);
            Ok(())
        };
        add("model.embed_tokens.weight".into(), &[vocab, d], 0.0)?;
        for i in 0..layers {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [
                ("q_proj", h * hd, d),
                ("k_proj", hkv * hd, d),
                ("v_proj", hkv * hd, d),
                ("o_proj", d, h * hd),
            ] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 0.0)?;
            }
            add(format!("{p}.self_attn.q_norm.weight"), &[hd], 1.0)?;
            add(format!("{p}.self_attn.k_norm.weight"), &[hd], 1.0)?;
            add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.0)?;
            add(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.0)?;
            add(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.0)?;
            add(format!("{p}.input_layernorm.weight"), &[d], 1.0)?;
            add(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0)?;
        }
        add("model.norm.weight".into(), &[d], 1.0)?;
        add("lm_head.weight".into(), &[vocab, d], 0.0)?;
        LlamaModel::from_weights(config, &Weights::from_arrays(wts), dev)
    }

    #[test]
    fn subspace_off_bypass_zero_ulp_solo_and_mixed_batch() -> Result<()> {
        use crate::steer::bank::{HookPoint, override_readout_rows, test_bank};

        for device in [Device::Cpu, Device::Gpu] {
            let mut model = tiny_test_model(device)?;
            model.exec_mode = crate::ExecMode::Exact;
            let prompt = [3, 7, 13];
            let cfg = KvCacheConfig { store_dtype: Some(crate::Dtype::F32), ..Default::default() };
            let mut basis = vec![0.0; model.config.hidden_size];
            basis[0] = 1.0;
            let basis = Array::from_slice(&basis, &[model.config.hidden_size, 1], device)?;
            for point in [HookPoint::ReadoutPreNorm, HookPoint::ReadoutPostNorm] {
                let bank = test_bank(model.config.hidden_size, device, point);
                let on = bank.select(&[(1, 1.0)])?;
                let off = bank.select(&[(1, -0.0)])?;
                let mut cold = model.new_cache_with(cfg)?;
                let unbanked = model.forward(&prompt, &mut cold, true)?.to_bits()?;
                let off_solo = {
                    let _off = off.override_readout()?;
                    model.forward(&prompt, &mut model.new_cache_with(cfg)?, true)?.to_bits()?
                };
                assert_eq!(off_solo, unbanked);
                let hidden = model.hidden_states(&prompt)?.try_slice(0, 2, 3)?;
                let expected = if point == HookPoint::ReadoutPreNorm {
                    model.norm_hidden_for_logits(&crate::steer::project_out_subspace(&hidden, &basis, 1.0)?)?
                } else {
                    crate::steer::project_out_subspace(&model.norm_hidden_for_logits(&hidden)?, &basis, 1.0)?
                };
                let expected = model.head_linear().forward_with(&expected, model.effective_matmul())?.to_bits()?;
                assert_ne!(expected, unbanked);

                let mut cache0 = model.new_cache_with(cfg)?;
                let mut cache1 = model.new_cache_with(cfg)?;
                for cache in [&mut cache0, &mut cache1] {
                    let logits = model.forward(&prompt[..2], cache, true)?;
                    cache.eval_arrays(&[&logits])?;
                }
                let _batch = override_readout_rows(&[(1, off), (1, on)])?;
                let mixed = model.forward_batch_decode(&[13, 13], &mut [&mut cache0, &mut cache1])?;
                assert_eq!(mixed.try_slice(0, 0, 1)?.to_bits()?, unbanked);
                assert_eq!(mixed.try_slice(0, 1, 2)?.to_bits()?, expected);
            }
        }
        Ok(())
    }

    fn graph_has_shape(root: &Array, target: &[usize]) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![root.clone()];
        while let Some(a) = stack.pop() {
            if !seen.insert(a.ptr_id() as usize) {
                continue;
            }
            if a.shape() == target {
                return true;
            }
            if let Some((_, inputs)) = a.pending() {
                stack.extend(inputs);
            }
        }
        false
    }

    #[test]
    fn batch_decode_last_slice_skips_full_vocab_graph_and_preserves_errors() -> Result<()> {
        let vocab = 96usize;
        let model = tiny_test_model(Device::Cpu)?;

        // 1. B == 1 with capture_spec_steps = true: last_only = true must never materialize [5, vocab].
        let toks5: &[u32] = &[1, 2, 3, 4, 5];
        let mut c_sel = model.new_cache();
        let mut c_full = model.new_cache();
        let sel = model.forward_batch_tokens_selected(&[toks5], &mut [&mut c_sel], true, &[false])?;
        assert_eq!(sel.shape(), &[1, vocab]);
        assert!(
            !graph_has_shape(&sel, &[toks5.len(), vocab]),
            "B==1 capture_spec_steps=true all_rows=[false] must slice before lm_head"
        );
        let full = model.forward_batch_tokens(&[toks5], &mut [&mut c_full], true)?;
        assert!(
            graph_has_shape(&full, &[toks5.len(), vocab]),
            "control: full forward must materialize [5, vocab]"
        );
        assert_eq!(sel.to_bits()?, full.try_slice(0, 4, 5)?.to_bits()?);

        // B == 1 capture_spec_steps = true with all_rows = [true] keeps all rows untouched.
        let mut c_all = model.new_cache();
        let all = model.forward_batch_tokens_selected(&[toks5], &mut [&mut c_all], true, &[true])?;
        assert_eq!(all.shape(), &[5, vocab]);
        assert_eq!(all.to_bits()?, full.to_bits()?);

        // 2. B == 2 on !generic_gqa_batch() (steered model) across capture_spec_steps in {false, true}
        //    and all_rows in {[false, false], [true, false], [false, true], [true, true]}.
        let mut steered = tiny_test_model(Device::Cpu)?;
        let dir = Array::from_slice(&[0.25f32; 16], &[16], Device::Cpu)?;
        steered.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5)?);
        assert!(!steered.generic_gqa_batch());
        let toks3: &[u32] = &[6, 7, 8];
        for capture in [false, true] {
            let mut cf0 = steered.new_cache();
            let mut cf1 = steered.new_cache();
            let full2 = steered.forward_batch_tokens(&[toks5, toks3], &mut [&mut cf0, &mut cf1], capture)?;
            let full2_bits = full2.to_bits()?;
            let row4 = full2.try_slice(0, 4, 5)?.to_bits()?;
            let row7 = full2.try_slice(0, 7, 8)?.to_bits()?;
            let slot0_all = full2.try_slice(0, 0, 5)?.to_bits()?;
            let slot1_all = full2.try_slice(0, 5, 8)?.to_bits()?;

            // [false, false]: neither [5, vocab] nor [3, vocab] materialized.
            let mut c0 = steered.new_cache();
            let mut c1 = steered.new_cache();
            let out_ff = steered.forward_batch_tokens_selected(&[toks5, toks3], &mut [&mut c0, &mut c1], capture, &[false, false])?;
            assert_eq!(out_ff.shape(), &[2, vocab]);
            assert!(!graph_has_shape(&out_ff, &[5, vocab]));
            assert!(!graph_has_shape(&out_ff, &[3, vocab]));
            let mut want_ff = row4.clone();
            want_ff.extend_from_slice(&row7);
            assert_eq!(out_ff.to_bits()?, want_ff);

            // [true, false]: slot 0 keeps all 5 rows, slot 1 skips [3, vocab].
            let mut c0 = steered.new_cache();
            let mut c1 = steered.new_cache();
            let out_tf = steered.forward_batch_tokens_selected(&[toks5, toks3], &mut [&mut c0, &mut c1], capture, &[true, false])?;
            assert_eq!(out_tf.shape(), &[6, vocab]);
            assert!(!graph_has_shape(&out_tf, &[3, vocab]));
            let mut want_tf = slot0_all.clone();
            want_tf.extend_from_slice(&row7);
            assert_eq!(out_tf.to_bits()?, want_tf);

            // [false, true]: slot 0 skips [5, vocab], slot 1 keeps all 3 rows.
            let mut c0 = steered.new_cache();
            let mut c1 = steered.new_cache();
            let out_ft = steered.forward_batch_tokens_selected(&[toks5, toks3], &mut [&mut c0, &mut c1], capture, &[false, true])?;
            assert_eq!(out_ft.shape(), &[4, vocab]);
            assert!(!graph_has_shape(&out_ft, &[5, vocab]));
            let mut want_ft = row4.clone();
            want_ft.extend_from_slice(&slot1_all);
            assert_eq!(out_ft.to_bits()?, want_ft);

            // [true, true]: exact full output.
            let mut c0 = steered.new_cache();
            let mut c1 = steered.new_cache();
            let out_tt = steered.forward_batch_tokens_selected(&[toks5, toks3], &mut [&mut c0, &mut c1], capture, &[true, true])?;
            assert_eq!(out_tt.shape(), &[8, vocab]);
            assert_eq!(out_tt.to_bits()?, full2_bits);
        }

        // 3. Pinned verbatim error strings preserved.
        let mut c0 = model.new_cache();
        let err_len = match model.forward_batch_tokens_selected(&[toks5], &mut [&mut c0], true, &[false, true]) {
            Err(Error::InvalidArgument(msg)) => msg,
            other => return Err(Error::Internal(format!("expected InvalidArgument, got {other:?}"))),
        };
        assert_eq!(err_len, "forward_batch_tokens_selected: mismatched lengths (1, 1, 2)");

        let mut c_chunk = KvCache::for_model(&model, KvCacheConfig { prefill_chunk: Some(2), ..Default::default() })?;
        let err_chunk = match model.forward_batch_tokens_selected(&[toks5], &mut [&mut c_chunk], true, &[false]) {
            Err(Error::InvalidArgument(msg)) => msg,
            other => return Err(Error::Internal(format!("expected InvalidArgument, got {other:?}"))),
        };
        assert_eq!(err_chunk, "forward_speculative batch (5) exceeds prefill chunk (2)");

        Ok(())
    }
}
