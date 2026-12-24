//! Hydrated KV/MTP cache validation for `Glm5Next` / `GlmLoop` (`kpool == 1` pre-rotated keys
//! and 106-slot looped schedules).

use super::loop_core::exec_schedule;
use super::model::{Glm5Extra, Glm5Mixer};
use crate::kvcache::KvCache;
use crate::{Array, Dtype, Error, Result};

impl Glm5Extra {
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
                    let _ = self.validate_hydrated_mla_store(
                        cache.mla_kv.get(slot).and_then(Option::as_ref),
                        cache.len(),
                        &format!("GlmLoop Pass 2 cache at slot {slot}"),
                    )?;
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
