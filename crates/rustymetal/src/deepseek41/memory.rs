use crate::kvcache::{KvCacheConfig, KvEstimate, KvUse};
use crate::nn::LlamaModel;

use super::DeepSeek41;

impl DeepSeek41 {
    pub(crate) fn estimate(
        &self,
        model: &LlamaModel,
        prompt: usize,
        context: usize,
        config: &KvCacheConfig,
        usage: KvUse,
    ) -> KvEstimate {
        let topo = &self.topology;
        let d = model.config.head_dim;
        let scalar = model.activation_dtype().size();
        let size = |rows: usize, width: usize| {
            if rows == 0 {
                0
            } else {
                crate::alloc::bucket(rows.saturating_mul(width).saturating_mul(scalar))
            }
        };
        let rows = topo.window.min(context);
        let mut bytes = size(rows, d).saturating_mul(topo.layers.len());
        let mut growth = 0usize;
        let mut bytes_per_token = 0usize;
        for (i, l) in topo.layers.iter().enumerate() {
            if l.ratio == 0 || l.kv != i {
                continue;
            }
            let width = d + topo.index_dim;
            let blocks = context / l.ratio;
            bytes_per_token = bytes_per_token.saturating_add(width.saturating_mul(scalar) / l.ratio);
            bytes = bytes
                .saturating_add(size(blocks, d))
                .saturating_add(size(blocks, topo.index_dim));
            if l.ratio == 2 && context != 0 {
                bytes = bytes.saturating_add(size(1, d).saturating_mul(2));
            }
            growth = growth.max(size(blocks, d).saturating_add(size(blocks, topo.index_dim)));
        }
        let checkpoint_bytes = if usage == KvUse::MultiTurn { bytes } else { 0 };
        let chunk = config.prefill_chunk.map_or(prompt, |k| k.min(prompt)).max(1);
        let raw_gather = size(topo.window.saturating_add(chunk), d);
        let width = topo.window.saturating_add(topo.index_top_k.min(context));
        let attention = size(chunk, width.saturating_mul(model.config.num_heads));
        let transient_bytes = raw_gather.saturating_add(attention.saturating_mul(4));
        let attention_scratch_bytes = crate::alloc::bucket(
            topo.index_heads
                .saturating_mul(context)
                .saturating_mul(size_of::<f32>()),
        );
        let peak_bytes = bytes
            .saturating_add(growth)
            .saturating_add(checkpoint_bytes)
            .saturating_add(transient_bytes)
            .saturating_add(attention_scratch_bytes);
        KvEstimate {
            bytes_per_token,
            rows,
            bytes,
            growth_bytes: growth,
            checkpoint_bytes,
            transient_bytes,
            attention_scratch_bytes,
            peak_bytes,
        }
    }
}
