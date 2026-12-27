//! GLM latent, indexer and recurrent cache accounting.

use super::loop_core::exec_schedule;
use super::model::{Glm5Extra, Glm5Mixer};
use crate::alloc::bucket;
use crate::kvcache::{KvCacheConfig, KvEstimate, KvUse, rows_before_growth};
use crate::Dtype;

// Same output lifetime bound as the standard KV growth estimate.
const EVAL_FLUSH_BYTES: usize = 2 * (256 << 20);

#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    model: &Glm5Extra,
    dt: Dtype,
    prompt: usize,
    context: usize,
    reserve: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let cfg = &model.config;
    let latent_width = cfg.mla.kv_lora_rank.saturating_add(cfg.mla.qk_rope_head_dim);
    let mla_row = latent_width.saturating_mul(config.store_dtype.unwrap_or(dt).size());
    let mla_rows = config.rows_at(context.max(reserve));
    let first = config.chunk().map_or(prompt, |c| prompt.min(c)).clamp(1, context.max(1));
    let metadata = if config.dyadic_sparse.is_some() {
        let cap = mla_rows.max(crate::mla::MLA_KV_MIN_CAP);
        crate::mla::dyadic::metadata_bytes(cap, context)
    } else {
        0
    };
    let backing = bucket(mla_rows.saturating_mul(mla_row));
    let mut mla_stores = 0usize;
    let mut pass2_staging = 0usize;
    let mut state_bytes = 0usize;
    let mut seen_groups = std::collections::HashSet::new();
    for step in exec_schedule(model.layers.len(), cfg.loop_cfg.as_ref()) {
        let Some(layer) = model.layers.get(step.phys_layer) else { continue };
        match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let s = kda.hv.saturating_mul(kda.dk).saturating_mul(kda.dv).saturating_mul(4);
                let channels = kda.hk.saturating_mul(kda.dk).saturating_mul(2)
                    .saturating_add(kda.hv.saturating_mul(kda.dv));
                let conv = kda.conv_kernel.saturating_sub(1).saturating_mul(channels).saturating_mul(4);
                state_bytes = state_bytes.saturating_add(bucket(s)).saturating_add(bucket(conv));
            }
            Glm5Mixer::Dsa(dsa) => {
                est.bytes_per_token = est.bytes_per_token.saturating_add(mla_row);
                mla_stores += 1;
                let resident = if let Some(lc) = cfg.loop_cfg.as_ref().filter(|_| step.is_pass2) {
                    let active = context.min(lc.loop_swa_window);
                    let padded = |rows: usize| bucket(rows.saturating_add(1)
                        .saturating_mul(latent_width).saturating_mul(Dtype::F32.size()));
                    pass2_staging = pass2_staging.max(padded(context).saturating_add(padded(active)));
                    bucket(active.saturating_mul(mla_row))
                } else {
                    backing
                };
                est.bytes = est.bytes.saturating_add(resident);
                if config.dyadic_sparse.is_some() && !step.is_pass2 && dsa.indexer.is_none() && dsa.share_group.is_none() {
                    est.bytes = est.bytes.saturating_add(metadata);
                    est.bytes_per_token = est.bytes_per_token.saturating_add(crate::mla::dyadic::METADATA_BYTES_PER_TOKEN);
                }
                // Pass 2 attends to a window but currently appends through the flat MLA
                // allocator. Include the extra backing in peak until it has a bounded store.
                est.growth_bytes = est.growth_bytes.saturating_add(backing.saturating_sub(resident));
                if !step.is_pass2
                    && let Some(idx) = &dsa.indexer
                    && dsa.share_group.is_none_or(|group| seen_groups.insert(group))
                {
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
    // The last growth holds the largest old stores until eval releases their inputs.
    if config.rows_at(first.max(reserve)) < mla_rows {
        let prev_rows = rows_before_growth(mla_rows);
        let alive = EVAL_FLUSH_BYTES.div_ceil(backing.max(1)).min(mla_stores);
        let old = bucket(prev_rows.saturating_mul(mla_row));
        est.growth_bytes = est.growth_bytes.saturating_add(alive.saturating_mul(old));
    }
    est.transient_bytes = est.transient_bytes.saturating_add(pass2_staging);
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
        prompt: usize,
        context: usize,
        reserve: usize,
        config: &KvCacheConfig,
        usage: KvUse,
    ) {
        if let Some(glm) = &self.glm5 {
            super::adjust_kv_estimate(est, glm, self.activation_dtype(), prompt, context, reserve, config, usage);
        }
    }
}
