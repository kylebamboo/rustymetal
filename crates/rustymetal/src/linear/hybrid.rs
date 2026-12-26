//! Glue between the hybrid decoder and the rest of the engine: KV estimates that include
//! linear states, chunked/atomic forward calls, and the activation dtype.

use crate::array::Array;
use crate::kvcache::{KvCacheConfig, KvDims, KvEstimate, KvUse};
use crate::nn::Linear;
use crate::{Device, Dtype, Result};
use kernels::metal::PAGE_SIZE;

// Same output lifetime bound as the standard KV growth estimate.
const EVAL_FLUSH_BYTES: usize = 2 * (256 << 20);

impl crate::kvcache::KvEstimate {
    /// Adds the linear-attention layers' recurrent states: `bytes` stored (constant in the
    /// context), `checkpoint` (the pre-call states a chunked call holds for its rollback) and
    /// `transient` (one multi-token call's state buffers), each to its field and to the peak.
    pub fn with_linear_states(mut self, bytes: usize, checkpoint: usize, transient: usize) -> crate::kvcache::KvEstimate {
        self.bytes = self.bytes.saturating_add(bytes);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(checkpoint);
        self.transient_bytes = self.transient_bytes.saturating_add(transient);
        self.peak_bytes = self.peak_bytes.saturating_add(bytes).saturating_add(checkpoint).saturating_add(transient);
        self
    }

    /// Per-layer SWA backing has the normal cache growth schedule, capped at the ring size.
    pub(crate) fn for_swa_ring(
        dims: &KvDims,
        prompt: usize,
        context: usize,
        reserve: usize,
        cfg: &KvCacheConfig,
        usage: KvUse,
        window: usize,
    ) -> Self {
        let dense = KvCacheConfig { quant: cfg.quant.filter(|q| !q.is_sealed()), ..*cfg };
        let cfg = &dense;
        let estimate = crate::kvcache::estimate_reserved;
        if window == 0 || cfg.window.is_some() || cfg.quant.is_some() || dims.layers == 0 {
            return estimate(dims, prompt, context, reserve, cfg, usage);
        }
        let ring = crate::kvcache::swa_ring_rows(window, cfg.prefill_chunk);
        let mut est = estimate(dims, prompt.min(ring), context.min(ring), reserve.min(ring), cfg, usage);
        if est.rows > ring {
            let store = |rows: usize| dims.kv_heads.saturating_mul(rows)
                .saturating_mul(cfg.row_bytes(dims.head_dim, dims.dt));
            let planes = dims.layers.saturating_mul(2);
            if est.growth_bytes > 0 {
                let alive = |rows| EVAL_FLUSH_BYTES.div_ceil(store(rows).max(1)).min(planes);
                let old_plane = est.growth_bytes / alive(est.rows);
                est.growth_bytes = old_plane.saturating_mul(alive(ring));
            }
            est.bytes = crate::alloc::bucket(store(ring)).saturating_mul(planes);
            est.rows = ring;
        }
        if usage == KvUse::MultiTurn
            && let Some(chunk) = cfg.chunk()
            && let Some(last_start) = context.checked_sub(chunk.saturating_add(1))
            && last_start >= prompt.max(1)
        {
            let rollback = match dims.device {
                Device::Cpu => est.bytes,
                Device::Gpu => {
                    // A chunked call starting nearest to the first wrap saves the most rows
                    // from its checkpoint. Copies can straddle one extra chunk.
                    let start = ring.clamp(prompt.max(1), last_start);
                    let saved = start.min(ring).min(context.saturating_sub(start.max(ring)));
                    let buffers = if saved == 0 { 0 } else {
                        dims.layers.saturating_mul(saved.div_ceil(chunk.max(1)) + 1)
                    };
                    est.bytes_per_token.saturating_mul(saved)
                        .saturating_add(buffers.saturating_mul(PAGE_SIZE))
                }
            };
            est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(rollback);
        }
        est.peak_bytes = est.bytes.saturating_add(est.growth_bytes)
            .saturating_add(est.checkpoint_bytes).saturating_add(est.transient_bytes)
            .saturating_add(est.attention_scratch_bytes);
        est
    }

    fn with_swa_ring(mut self, swa: Self) -> Self {
        self.bytes_per_token = self.bytes_per_token.saturating_add(swa.bytes_per_token);
        self.rows = self.rows.max(swa.rows);
        self.bytes = self.bytes.saturating_add(swa.bytes);
        self.growth_bytes = self.growth_bytes.saturating_add(swa.growth_bytes);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(swa.checkpoint_bytes);
        self.transient_bytes = self.transient_bytes.max(swa.transient_bytes);
        self.attention_scratch_bytes = self.attention_scratch_bytes.max(swa.attention_scratch_bytes);
        self.peak_bytes = self.bytes.saturating_add(self.growth_bytes)
            .saturating_add(self.checkpoint_bytes).saturating_add(self.transient_bytes)
            .saturating_add(self.attention_scratch_bytes);
        self
    }
}


/// How `LlamaModel::forward_in` runs: as a call of its own, or as one chunk of a chunked call,
/// which holds the call's checkpoint (the chunk is not atomic by itself) and passes the call's
/// end as dynamic NTK RoPE's L.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Own,
    Chunk { rope_end: u64 },
}

impl Call {
    /// Dynamic NTK's L for `hidden` (`None`: offset + T).
    pub(crate) fn rope_len(self) -> Option<u64> {
        match self {
            Call::Own => None,
            Call::Chunk { rope_end } => Some(rope_end),
        }
    }
}

/// A hybrid's multi-token call of `t` tokens that runs as one chunk at the top level
/// (`atomic = Some(t)`) builds and evaluates its logits with the new linear states inside
/// `forward`, so it is atomic: a one-chunk checkpoint, rolled back on any error. Otherwise `run`
/// just builds the lazy logits (decode steps; a chunked call's chunks, under its checkpoint).
pub(crate) fn atomic_call(cache: &mut crate::kvcache::KvCache, atomic: Option<usize>, run: impl FnOnce(&mut crate::kvcache::KvCache) -> Result<Array>) -> Result<Array> {
    let Some(t) = atomic else { return run(cache) };
    let ck = cache.checkpoint_chunk_with(t, true)?;
    let out = run(cache).and_then(|y| eval_with_states(&y, cache).map(|()| y));
    if out.is_err() {
        cache.rollback(ck);
    }
    out
}

/// Evaluate `y` with every array `cache` holds (a multi-token call's new linear states are not
/// inputs of its logits; left pending they would pin each layer's conv input and `[S | y]`).
pub(crate) fn eval_with_states(y: &Array, cache: &crate::kvcache::KvCache) -> Result<()> {
    let mut roots = cache.arrays();
    if let Some(ref hc) = cache.qwen4_last_res_hc {
        roots.push(hc);
    }
    roots.push(y);
    crate::eval(&roots)
}

/// `LlamaModel::kv_estimate`: KV rows for the full-attention layers only (activations in the
/// embedding's dtype), plus the linear layers' states ([`state_estimate`]).
pub(crate) fn kv_estimate(m: &crate::nn::LlamaModel, prompt: usize, context: usize, reserve: usize, config: &crate::kvcache::KvCacheConfig, usage: crate::kvcache::KvUse) -> crate::kvcache::KvEstimate {
    if let Some(ds) = &m.deepseek41 {
        return ds.estimate(m, prompt, context, config, usage);
    }
    // Qwen4's QSA indexer and MTP stores size themselves from the context, not from the hint
    let reserve = if m.arch_caps().kv.honors_kv_reserve { reserve } else { 0 };
    let c = &m.config;
    let layers = match (&m.inkling2, &m.nemotron_h, &m.nemochonk) {
        _ if m.nanbeige.is_some() => m.cache_layers(),
        (Some(ink), _, _) => ink.config.cache_slots(),
        (_, Some(nh), _) => nh.config.kinds.iter().filter(|&&k| k == crate::nemotron_h::NhKind::Attention).count(),
        (_, _, Some(nc)) => nc.config.attention_block_count(),
        _ => m.layers.iter().filter(|l| l.attn().is_some()).count(),
    };
    let dt = m.activation_dtype();
    let dims = crate::kvcache::KvDims { layers, heads: c.num_heads, kv_heads: c.num_kv_heads, head_dim: c.head_dim, dt, device: m.device, attn: m.attn_impl };
    let swa = if let Some(mu) = &m.muse {
        let count = mu.config.is_swa.iter().zip(&m.layers)
            .filter(|(swa, layer)| **swa && layer.attn().is_some()).count();
        Some((count, mu.config.sliding_window))
    } else {
        m.inkling2.as_ref().map(|ink| {
            let count = (0..layers).filter(|&slot| ink.config.slot_is_swa(slot)).count();
            (count, ink.config.sliding_window)
        })
    };
    let mut est = if let Some((count, window)) = swa.filter(|&(count, window)| count > 0 && window > 0) {
        let ring = KvEstimate::for_swa_ring(&KvDims { layers: count, ..dims }, prompt, context, reserve, config, usage, window);
        if count == layers {
            ring
        } else {
            crate::kvcache::estimate_reserved(&KvDims { layers: layers - count, ..dims }, prompt, context, reserve, config, usage)
                .with_swa_ring(ring)
        }
    } else {
        crate::kvcache::estimate_reserved(&dims, prompt, context, reserve, config, usage)
    };
    if let Some(q4) = &m.qwen4 {
        crate::qwen4::adjust_kv_estimate(&mut est, q4, c, dt, prompt, context, config, usage);
    }
    if let Some(ink) = &m.inkling2 {
        if usage == KvUse::MultiTurn
            && m.device == Device::Gpu
            && config.window.is_none()
            && config.quant.is_none()
            && let Some((swa_layers, window)) = swa
            && swa_layers > 0
            && window > 0
        {
            let ring = crate::kvcache::swa_ring_rows(window, config.prefill_chunk);
            let ring_cap = ring.saturating_sub(window).saturating_add(1);
            let effective_forward_chunk = config.chunk().map_or(ring_cap, |ch| ch.min(ring_cap));
            let n = ring
                .min(effective_forward_chunk)
                .min(context.saturating_sub(prompt.max(ring)));
            if n > 0 {
                let per_layer = 2usize
                    .saturating_mul(c.num_kv_heads)
                    .saturating_mul(c.head_dim)
                    .saturating_mul(config.store_dt(dt).size())
                    .saturating_mul(n);
                let one_chunk = swa_layers.saturating_mul(crate::alloc::bucket(per_layer));
                if one_chunk > est.checkpoint_bytes {
                    let extra = one_chunk - est.checkpoint_bytes;
                    est.checkpoint_bytes = one_chunk;
                    est.peak_bytes = est.peak_bytes.saturating_add(extra);
                }
            }
        }
        crate::inkling2::adjust_kv_estimate(&mut est, ink, c, dt, m.device, prompt, context, config, usage);
    }
    if let Some(g4) = &m.gemma4 {
        crate::gemma4::adjust_kv_estimate(&mut est, g4, c, dt, m.device, m.attn_impl, prompt, context, reserve, config, usage);
    }
    if let Some(ds) = &m.deepseek2 {
        crate::deepseek2::adjust_kv_estimate(&mut est, ds, dt, context, config);
    }
    m.adjust_glm5_kv_estimate(&mut est, prompt, context, reserve, config, usage);
    if let Some(nc) = &m.nemochonk {
        crate::nemochonk::adjust_kv_estimate(&mut est, nc, c, dt, prompt, context, config, usage);
    }
    if let Some(l4) = &m.llama4
        && l4.config.attn_chunk_size > 0
        && context > l4.config.attn_chunk_size
        && config.store_dt(dt) != dt
    {
        let span = l4.config.attn_chunk_size;
        let widen = 2usize.saturating_mul(crate::alloc::bucket(c.num_kv_heads.saturating_mul(span).saturating_mul(c.head_dim).saturating_mul(dt.size())));
        est.transient_bytes = est.transient_bytes.saturating_add(widen);
        est.peak_bytes = est.peak_bytes.saturating_add(widen);
    }
    let Some((b, ck, tr)) = super::state_estimate(m, dt, prompt, context, config, usage).or_else(|| crate::nemotron_h::state_estimate(m, prompt, context, config, usage)) else { return est };
    // a later unchunked multi-token call is atomic on a hybrid too: on the CPU stream in window
    // mode its checkpoint holds the whole KV stores (at most what they store), not only a
    // chunked call's
    if usage == crate::kvcache::KvUse::MultiTurn && config.window.is_some() && m.device == crate::Device::Cpu {
        let extra = est.bytes.saturating_sub(est.checkpoint_bytes);
        est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(extra);
        est.peak_bytes = est.peak_bytes.saturating_add(extra);
    }
    est.with_linear_states(b, ck, tr)
}

/// The activation dtype of a model whose embedding is `l` (the weights' dtype; f32 for GGUF).
pub(crate) fn activation_dtype(l: &Linear) -> Dtype {
    match l {
        Linear::Dense { w, .. } => w.dtype(),
        Linear::Quantized { scales, .. } => scales.dtype(),
        Linear::Gguf { .. } => Dtype::F32,
    }
}
