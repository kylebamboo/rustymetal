//! Hydrated KV/MTP cache validation for `Glm5Next` / `GlmLoop` (`kpool == 1` pre-rotated keys
//! and 106-slot looped schedules).

use super::loop_core::exec_schedule;
use super::model::{Glm5Extra, Glm5Mixer};
use crate::kvcache::KvCache;
use crate::{Array, Dtype, Error, Result};

impl Glm5Extra {
    /// Whether a base-model layer produces or consumes trained DSA indices.
    pub(crate) fn has_trained_dsa_indexer(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(&l.mixer, Glm5Mixer::Dsa(d) if d.indexer.is_some() || d.share_group.is_some())
        })
    }

    /// Whether any main or MTP DSA indexer layer uses `kpool == 1` (pre-normalized, pre-rotated
    /// `idx_k` cache representation without `idx_pool`).
    pub(crate) fn has_kpool1_indexer(&self) -> bool {
        let main_k1 = self.layers.iter().any(|l| {
            matches!(&l.mixer, Glm5Mixer::Dsa(d) if d.indexer.as_ref().is_some_and(|i| i.kpool == 1))
        });
        let mtp_k1 = self.mtp.as_deref().is_some_and(|h| {
            h.blocks.iter().any(|b| b.dsa.indexer.as_ref().is_some_and(|i| i.kpool == 1))
        });
        main_k1 || mtp_k1
    }

    /// Validate a hydrated MLA latent cache array `[B >= 1, 1, cap >= len, kv_lora_rank + qk_rope_head_dim]`
    /// before indexing its dimensions, returning `Ok(Some(B))` when present or `Ok(None)` when absent.
    fn validate_hydrated_mla_store(
        &self,
        mla: Option<&Array>,
        len: usize,
        where_label: &str,
    ) -> Result<Option<usize>> {
        let Some(a) = mla else {
            return Ok(None);
        };
        let latent_dim = self.config.mla.kv_lora_rank + self.config.mla.qk_rope_head_dim;
        let &[b, heads, cap, dim] = a.shape() else {
            return Err(Error::Format(format!(
                "{where_label} has malformed MLA latent shape {:?} (expected 4-D [B, 1, cap >= {len}, {latent_dim}])",
                a.shape()
            )));
        };
        if b == 0 || heads != 1 || cap < len || dim != latent_dim {
            return Err(Error::Format(format!(
                "{where_label} has incompatible MLA latent shape {:?} (expected [B >= 1, 1, cap >= {len}, {latent_dim}])",
                a.shape()
            )));
        }
        Ok(Some(b))
    }

    /// Reject legacy/incompatible hydrated `kpool == 1` indexer caches (which populated `idx_pool`
    /// alongside raw `idx_k`, omitted `idx_k` on a populated producer, or have wrong dtype/batch/dims).
    /// Handles both unlooped (`slot == phys_layer`) and looped (`106`-slot) schedules where Pass 2
    /// slots carry only `mla_kv` and zero indexer state.
    pub(crate) fn validate_hydrated_idx_cache(&self, cache: &KvCache) -> Result<()> {
        let mut seen_groups: Vec<usize> = Vec::new();
        for step in exec_schedule(self.layers.len(), self.config.loop_cfg.as_ref()) {
            let slot = step.slot;
            let layer = &self.layers[step.phys_layer];
            if let Glm5Mixer::Dsa(d) = &layer.mixer {
                if step.is_pass2 {
                    let mla_batch = self.validate_hydrated_mla_store(
                        cache.mla_kv.get(slot).and_then(Option::as_ref),
                        cache.len(),
                        &format!("GlmLoop Pass 2 cache at slot {slot}"),
                    )?;
                    if !cache.is_empty() && mla_batch.is_none() {
                        return Err(Error::Format(format!(
                            "GlmLoop Pass 2 cache at slot {slot} is missing mla_kv for populated cache (len={})",
                            cache.len()
                        )));
                    }
                    if cache.qwen4_idx_k.get(slot).and_then(Option::as_ref).is_some()
                        || cache.qwen4_idx_pool.get(slot).and_then(Option::as_ref).is_some()
                    {
                        return Err(Error::Format(format!(
                            "GlmLoop Pass 2 cache at slot {slot} must not contain indexer keys"
                        )));
                    }
                    continue;
                }
                let is_producer = match d.share_group {
                    Some(gid) if seen_groups.contains(&gid) => false,
                    Some(gid) => {
                        if d.indexer.is_some() {
                            seen_groups.push(gid);
                        }
                        d.indexer.is_some()
                    }
                    None => d.indexer.is_some(),
                };
                if let Some(idx) = &d.indexer
                    && idx.kpool == 1
                {
                    if cache.qwen4_idx_pool.get(slot).and_then(Option::as_ref).is_some() {
                        return Err(Error::Format(format!(
                            "legacy kpool=1 indexer cache at layer {slot} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                        )));
                    }
                    let mla_batch = self.validate_hydrated_mla_store(
                        cache.mla_kv.get(slot).and_then(Option::as_ref),
                        cache.len(),
                        &format!("kpool=1 indexer cache at layer {slot}"),
                    )?;
                    let ik_opt = cache.qwen4_idx_k.get(slot).and_then(Option::as_ref);
                    if !cache.is_empty() && is_producer && mla_batch.is_some() && ik_opt.is_none() {
                        return Err(Error::Format(format!(
                            "kpool=1 indexer cache at layer {slot} is missing idx_k for populated latent cache (len={})",
                            cache.len()
                        )));
                    }
                    if let Some(ik) = ik_opt {
                        if ik.dtype() != Dtype::F32 {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {slot} has idx_k dtype {:?} (expected F32)",
                                ik.dtype()
                            )));
                        }
                        if ik.ndim() != 3 || ik.shape()[1] < cache.len() || ik.shape()[2] != idx.head_dim {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {slot} has incompatible idx_k shape {:?} for len {} and head_dim {}",
                                ik.shape(),
                                cache.len(),
                                idx.head_dim
                            )));
                        }
                        if let Some(b) = mla_batch
                            && ik.shape()[0] != b
                        {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {slot} has idx_k batch {} != latent batch {b}",
                                ik.shape()[0]
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Reject legacy/incompatible hydrated `kpool == 1` MTP indexer states.
    pub(crate) fn validate_hydrated_mtp_state(&self, st: &super::mtp::Glm5MtpState) -> Result<()> {
        let Some(head) = self.mtp.as_deref() else {
            return Ok(());
        };
        for (m, blk) in head.blocks.iter().enumerate() {
            if let Some(idx) = &blk.dsa.indexer
                && idx.kpool == 1
            {
                if st.idx_pool.get(m).and_then(Option::as_ref).is_some() {
                    return Err(Error::Format(format!(
                        "legacy kpool=1 MTP indexer cache at block {m} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                    )));
                }
                let mlen = st.meta.lens.get(m).copied().unwrap_or(0);
                let mla_batch = self.validate_hydrated_mla_store(
                    st.mla_kv.get(m).and_then(Option::as_ref),
                    mlen,
                    &format!("kpool=1 MTP indexer cache at block {m}"),
                )?;
                let ik_opt = st.idx_k.get(m).and_then(Option::as_ref);
                if mlen > 0 && mla_batch.is_some() && ik_opt.is_none() {
                    return Err(Error::Format(format!(
                        "kpool=1 MTP indexer cache at block {m} is missing idx_k for populated latent cache (len={mlen})"
                    )));
                }
                if let Some(ik) = ik_opt {
                    if ik.dtype() != Dtype::F32 {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has idx_k dtype {:?} (expected F32)",
                            ik.dtype()
                        )));
                    }
                    if ik.ndim() != 3 || ik.shape()[1] < mlen || ik.shape()[2] != idx.head_dim {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has incompatible idx_k shape {:?} for len {mlen} and head_dim {}",
                            ik.shape(),
                            idx.head_dim
                        )));
                    }
                    if let Some(b) = mla_batch
                        && ik.shape()[0] != b
                    {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has idx_k batch {} != latent batch {b}",
                            ik.shape()[0]
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::loop_core::{Glm5LoopConfig, Glm5LoopGate};
    use super::super::model::{
        Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5IdxNorm, Glm5Layer, Glm5LayerKind,
        Glm5Mixer,
    };
    use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
    use crate::kvcache::KvCacheConfig;
    use crate::nn::{Config, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm, Weights};
    use crate::rope::Scaling;
    use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};
    use crate::{Array, Device, Error, ExecMode};
    use std::collections::HashMap;

    fn tiny_loop_model(dev: Device) -> LlamaModel {
        let (vocab, d, h, d_nope, d_r, d_c, d_v, ff) = (16usize, 8, 2, 4, 4, 4, 4, 8);
        let mk_w = |rows: usize, cols: usize, val: f32| {
            Array::from_slice(&vec![val; rows * cols], &[rows, cols], dev).unwrap()
        };
        let mk_lin = |rows: usize, cols: usize, val: f32| Linear::Dense { w: mk_w(rows, cols, val), bias: None };
        let mk_norm = |len: usize| RmsNorm::new(Array::from_slice(&vec![1.0f32; len], &[len], dev).unwrap(), 1e-5);
        let mk_layer = |val: f32| Glm5Layer {
            input_norm: mk_norm(d),
            mixer: Glm5Mixer::Dsa(Box::new(Glm5DsaBlock {
                q_proj: MlaQueryProj::Direct(mk_lin(h * (d_nope + d_r), d, val)),
                kv_a: mk_lin(d_c + d_r, d, val),
                kv_a_norm: mk_norm(d_c),
                w_uk: Array::from_slice(&vec![val; h * d_nope * d_c], &[h, d_nope, d_c], dev).unwrap(),
                w_uv: Array::from_slice(&vec![val; h * d_c * d_v], &[h, d_c, d_v], dev).unwrap(),
                o_proj: mk_lin(d, h * d_v, val),
                indexer: Some(Glm5DsaIndexer {
                    q_proj: mk_lin(2 * 8, d, val),
                    k_proj: mk_lin(8, d, val),
                    k_norm: Some(Glm5IdxNorm::Layer {
                        weight: Array::from_slice(&[1.0f32; 8], &[8], dev).unwrap(),
                        bias: Array::from_slice(&[0.0f32; 8], &[8], dev).unwrap(),
                        eps: 1e-6,
                    }),
                    head_weights: mk_lin(2, d, val),
                    num_heads: 2,
                    head_dim: 8,
                    topk: 8,
                    kpool: 1,
                    always_select_tail: false,
                    q_from_q_lora: false,
                    weights_scale: reference::ops::rsqrt(2.0),
                    score_scale: reference::ops::rsqrt(8.0),
                    hadamard: true,
                    rope_dim: 4,
                    rope_traditional: true,
                    rope_at_tail: false,
                }),
                share_group: None,
            })),
            attn_mhc: None,
            post_attn_norm: mk_norm(d),
            mlp: FeedForward::Dense(Mlp {
                gate_up: Projections::new(vec![mk_lin(ff, d, val), mk_lin(ff, d, val)]).unwrap(),
                down: mk_lin(d, ff, val),
            }),
            ffn_mhc: None,
        };
        let layers = vec![mk_layer(0.05), mk_layer(0.06), mk_layer(0.07)];
        let loop_gates = vec![
            Glm5LoopGate { weight: mk_w(1, d, 0.1), bias: Array::from_slice(&[0.0f32], &[1], dev).unwrap() },
            Glm5LoopGate { weight: mk_w(1, d, -0.1), bias: Array::from_slice(&[0.0f32], &[1], dev).unwrap() },
        ];
        let g5_cfg = Glm5Config {
            mla: DeepSeek2Config {
                q_lora_rank: None,
                kv_lora_rank: d_c,
                qk_nope_head_dim: d_nope,
                qk_rope_head_dim: d_r,
                v_head_dim: d_v,
                num_heads: h,
                attn_scale: 1.0 / ((d_nope + d_r) as f32).sqrt(),
                rope_traditional: true,
                mistral4: false,
                exact_moe_down: false,
            },
            layer_types: vec![Glm5LayerKind::Dsa; 3],
            hc_mult: 1,
            mhc_sinkhorn_iters: 1,
            index_num_heads: 2,
            index_head_dim: 8,
            index_rope_dim: 4,
            index_rope_traditional: true,
            index_rope_at_tail: false,
            index_k_norm_eps: 1e-6,
            index_weights_scale: reference::ops::rsqrt(2.0),
            index_score_scale: reference::ops::rsqrt(8.0),
            index_hadamard: true,
            index_topk: 8,
            index_kpool: 1,
            index_kpool_always_select_tail: false,
            index_share_for_mtp_iteration: false,
            index_share_groups: vec![None; 3],
            kda_num_k_heads: 1,
            kda_num_v_heads: 1,
            kda_head_k_dim: 4,
            kda_head_v_dim: 4,
            kda_conv_kernel: 2,
            mla_nope: false,
            loop_cfg: Some(Glm5LoopConfig {
                loop_start: 1,
                loop_end: 2,
                loop_cycles: 2,
                loop_swa_window: 8,
                loop_gate_norm_cast_bf16: true,
            }),
        };
        let cfg = Config {
            vocab_size: vocab,
            hidden_size: d,
            num_layers: 3,
            num_heads: h,
            num_kv_heads: 1,
            head_dim: d_nope + d_r,
            intermediate_size: ff,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: Scaling::None,
            tie_word_embeddings: Some(false),
            quantization: None,
            moe: None,
            hybrid: None,
            language_model_prefix: false,
            layer_attn: None,
            attn_temp_scale: None,
            sliding_window: None,
        };
        let mut arrs = HashMap::new();
        arrs.insert("model.embed_tokens.weight".into(), mk_w(vocab, d, 0.1));
        arrs.insert("model.norm.weight".into(), Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap());
        arrs.insert("lm_head.weight".into(), mk_w(vocab, d, 0.1));
        let mut m = LlamaModel::from_weights(Config { num_layers: 0, ..cfg.clone() }, &Weights::from_arrays(arrs), dev).unwrap();
        m.config = cfg;
        m.exec_mode = ExecMode::Exact;
        m.glm5 = Some(Box::new(Glm5Extra { config: g5_cfg, layers, loop_gates, mtp: None }));
        m
    }

    #[test]
    fn glm5_loop_hydrated_pass2_missing_mla_refused_and_empty_legal() {
        let kv_cfg = KvCacheConfig::default();
        for dev in [Device::Cpu, Device::Gpu] {
            let model = tiny_loop_model(dev);
            assert_eq!(model.cache_layers(), 4);
            let fp = model_fingerprint(&model, &kv_cfg, "tiny-loop").unwrap();
            let prompt = [1u32, 2, 3, 4];

            // 1. Empty (`len == 0`) GlmLoop cache stays legal across persisted round-trip.
            let empty_cache = model.new_cache();
            let mut empty_bytes = Vec::new();
            encode_state(&mut empty_bytes, "empty", &fp, &[], &empty_cache, None).unwrap();
            let (restored_empty, _) = decode_state(empty_bytes.as_slice(), &fp, &model, kv_cfg, None).unwrap();
            assert_eq!(restored_empty.cache.len(), 0);

            // 2. Populated GlmLoop cache round-trips cleanly.
            let mut cache = model.new_cache();
            let _ = model.forward(&prompt, &mut cache, false).unwrap();
            let mut good_bytes = Vec::new();
            encode_state(&mut good_bytes, "good", &fp, &prompt, &cache, None).unwrap();
            let (restored, _) = decode_state(good_bytes.as_slice(), &fp, &model, kv_cfg, None).unwrap();
            assert_eq!(restored.cache.len(), 4);

            // 3. Malformed persisted cache: populated (`len == 4`) with Pass-2 slot 2 `mla_kv` absent
            //    MUST fail closed with `Error::Format` instead of synthesizing a zero prefix.
            let mut bad_missing_p2 = restored.cache;
            bad_missing_p2.mla_kv[2] = None;
            let mut bad_bytes = Vec::new();
            encode_state(&mut bad_bytes, "bad-p2", &fp, &prompt, &bad_missing_p2, None).unwrap();
            let err = decode_state(bad_bytes.as_slice(), &fp, &model, kv_cfg, None).err().unwrap();
            assert!(
                matches!(err, Error::Format(ref msg) if msg.contains("GlmLoop Pass 2 cache at slot 2 is missing mla_kv for populated cache (len=4)")),
                "{dev:?}: unexpected error {err:?}"
            );

            // 4. Pass-2 slot carrying stray indexer keys MUST also fail closed with `Error::Format`.
            let mut bad_idx_p2 = decode_state(good_bytes.as_slice(), &fp, &model, kv_cfg, None).unwrap().0.cache;
            bad_idx_p2.qwen4_idx_k[2] = bad_idx_p2.qwen4_idx_k[1].clone();
            let mut bad_idx_bytes = Vec::new();
            encode_state(&mut bad_idx_bytes, "bad-p2-idx", &fp, &prompt, &bad_idx_p2, None).unwrap();
            assert!(matches!(
                decode_state(bad_idx_bytes.as_slice(), &fp, &model, kv_cfg, None).err().unwrap(),
                Error::Format(_)
            ));
        }
    }
}
