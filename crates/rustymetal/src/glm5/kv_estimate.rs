//! GLM latent, indexer and recurrent cache accounting.

use super::loop_core::exec_schedule;
use super::model::{Glm5Extra, Glm5Mixer};
use crate::alloc::bucket;
use crate::kvcache::{KvCacheConfig, KvEstimate, KvUse};
use crate::Dtype;

pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    model: &Glm5Extra,
    dt: Dtype,
    context: usize,
    reserve: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let cfg = &model.config;
    let mla_row = cfg.mla.kv_lora_rank.saturating_add(cfg.mla.qk_rope_head_dim)
        .saturating_mul(config.store_dt(dt).size());
    let mla_rows = config.rows_at(context.max(reserve));
    let mut state_bytes = 0usize;
    for step in exec_schedule(model.layers.len(), cfg.loop_cfg.as_ref()) {
        match &model.layers[step.phys_layer].mixer {
            Glm5Mixer::Kda(kda) => {
                let s = kda.hv.saturating_mul(kda.dk).saturating_mul(kda.dv).saturating_mul(4);
                let channels = kda.hk.saturating_mul(kda.dk).saturating_mul(2)
                    .saturating_add(kda.hv.saturating_mul(kda.dv));
                let conv = kda.conv_kernel.saturating_sub(1).saturating_mul(channels).saturating_mul(4);
                state_bytes = state_bytes.saturating_add(bucket(s)).saturating_add(bucket(conv));
            }
            Glm5Mixer::Dsa(dsa) => {
                est.bytes_per_token = est.bytes_per_token.saturating_add(mla_row);
                let backing = bucket(mla_rows.saturating_mul(mla_row));
                let resident = if let Some(lc) = cfg.loop_cfg.as_ref().filter(|_| step.is_pass2) {
                    bucket(context.min(lc.loop_swa_window).saturating_mul(mla_row))
                } else {
                    backing
                };
                est.bytes = est.bytes.saturating_add(resident);
                // Pass 2 attends to a window but currently appends through the flat MLA
                // allocator. Include the extra backing in peak until it has a bounded store.
                est.growth_bytes = est.growth_bytes.saturating_add(backing.saturating_sub(resident));
                if let Some(idx) = dsa.indexer.as_ref().filter(|_| !step.is_pass2) {
                    let row = idx.head_dim.saturating_mul(Dtype::F32.size());
                    let rows = if idx.kpool == 1 {
                        context.checked_next_power_of_two().unwrap_or(usize::MAX).max(64)
                    } else {
                        context
                    };
                    let pooled = if idx.kpool > 1 { context / idx.kpool } else { 0 };
                    est.bytes_per_token = est.bytes_per_token.saturating_add(row);
                    est.bytes = est.bytes.saturating_add(bucket(rows.saturating_mul(row)));
                    if pooled > 0 {
                        est.bytes = est.bytes.saturating_add(bucket(pooled.saturating_mul(row)));
                    }
                }
            }
        }
    }
    est.peak_bytes = est.bytes.saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes).saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
    let checkpoint = if usage == KvUse::MultiTurn { state_bytes } else { 0 };
    *est = est.with_linear_states(state_bytes, checkpoint, 0);
}

impl crate::nn::LlamaModel {
    pub(crate) fn adjust_glm5_kv_estimate(
        &self,
        est: &mut KvEstimate,
        dt: Dtype,
        context: usize,
        reserve: usize,
        config: &KvCacheConfig,
        usage: KvUse,
    ) {
        if let Some(glm) = &self.glm5 {
            super::adjust_kv_estimate(est, glm, dt, context, reserve, config, usage);
        }
    }
}
