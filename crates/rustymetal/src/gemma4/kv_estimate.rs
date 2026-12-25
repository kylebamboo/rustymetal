//! KV cache estimates for Gemma 4's sliding-window and global donor layers.

use super::Gemma4Extra;
use crate::kvcache::{KvCacheConfig, KvDims, KvEstimate, KvUse};
use crate::nn::Config;
use crate::{AttnImpl, Device, Dtype};

/// Adjust [`KvEstimate`] for Gemma 4's heterogeneous SWA (`head_dim_swa`, `H_kv_swa`) and global
/// (`head_dim_global`, `H_kv_global`) KV cache layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    g4: &Gemma4Extra,
    c: &Config,
    dt: Dtype,
    device: Device,
    attn: AttnImpl,
    prompt: usize,
    context: usize,
    reserve: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let mut n_swa = 0usize;
    let mut hkv_swa = 0usize;
    let mut n_glo = 0usize;
    let mut hkv_glo = 0usize;
    for (i, &swa) in g4.config.is_swa[..g4.topology.cache_layers].iter().enumerate() {
        if swa {
            n_swa += 1;
            hkv_swa = g4.config.num_kv_heads_per_layer[i];
        } else {
            n_glo += 1;
            hkv_glo = g4.config.num_kv_heads_per_layer[i];
        }
    }
    let swa_dims = KvDims {
        layers: n_swa,
        heads: c.num_heads,
        kv_heads: hkv_swa.max(1),
        head_dim: g4.config.head_dim_swa,
        dt,
        device,
        attn,
    };
    let e_swa = KvEstimate::for_swa_ring(&swa_dims, prompt, context, reserve, config, usage, g4.config.sliding_window);
    let swa_scratch = if device == Device::Gpu && g4.config.sliding_window > 0 && config.window.is_none() && config.quant.is_none() {
        let align_pad = if attn == AttnImpl::Flash { 127 } else { 255 };
        let ring = crate::kvcache::swa_ring_rows(g4.config.sliding_window, config.prefill_chunk);
        let ring_chunk = ring.saturating_sub(g4.config.sliding_window).saturating_add(1);
        let call_max = config.chunk().unwrap_or(ring_chunk).min(ring_chunk).max(1);
        let swa_ctx = context.min(g4.config.sliding_window.saturating_add(align_pad).saturating_add(call_max));
        let swa_usage = if prompt > swa_ctx { KvUse::MultiTurn } else { usage };
        crate::kvcache::estimate(&swa_dims, prompt.min(swa_ctx), swa_ctx, config, swa_usage).attention_scratch_bytes
    } else {
        e_swa.attention_scratch_bytes
    };
    let e_glo = crate::kvcache::estimate_reserved(
        &KvDims {
            layers: n_glo,
            heads: c.num_heads,
            kv_heads: hkv_glo.max(1),
            head_dim: g4.config.head_dim_global,
            dt,
            device,
            attn,
        },
        prompt,
        context,
        reserve,
        config,
        usage,
    );
    est.rows = if n_glo > 0 { e_glo.rows } else { e_swa.rows };
    est.bytes_per_token = (if n_swa > 0 { e_swa.bytes_per_token } else { 0 }) + (if n_glo > 0 { e_glo.bytes_per_token } else { 0 });
    est.bytes = (if n_swa > 0 { e_swa.bytes } else { 0 }) + (if n_glo > 0 { e_glo.bytes } else { 0 });
    est.growth_bytes = (if n_swa > 0 { e_swa.growth_bytes } else { 0 }) + (if n_glo > 0 { e_glo.growth_bytes } else { 0 });
    est.checkpoint_bytes = (if n_swa > 0 { e_swa.checkpoint_bytes } else { 0 }) + (if n_glo > 0 { e_glo.checkpoint_bytes } else { 0 });
    est.transient_bytes = (if n_swa > 0 { e_swa.transient_bytes } else { 0 }).max(if n_glo > 0 { e_glo.transient_bytes } else { 0 });
    est.attention_scratch_bytes = (if n_swa > 0 { swa_scratch } else { 0 })
        .max(if n_glo > 0 { e_glo.attention_scratch_bytes } else { 0 });
    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
}
