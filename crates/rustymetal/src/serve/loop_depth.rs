//! Request-local Nanbeige depth for contiguous serving.

use super::engine::SharedScheduler;
use crate::json::Json;
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

impl SharedScheduler {
    pub(super) fn set_nanbeige_depth(&self, depth: Option<usize>) {
        if let Some(depth) = depth {
            let _ = self.nanbeige_depth.set(depth);
        }
    }
}

pub(super) fn parse(
    root: &Json, sched: &SharedScheduler,
) -> std::result::Result<Option<usize>, (u16, &'static str, String)> {
    let Some(value) = root.get("loop_depth").filter(|v| !v.is_null()) else { return Ok(None) };
    let invalid = |message| (400, "invalid_request_error", message);
    let max = sched.nanbeige_depth.get().copied()
        .ok_or_else(|| invalid("loop_depth requires a Nanbeige model".into()))?;
    if sched.paged_kv() || sched.persist().context_shift {
        return Err(invalid("loop_depth requires contiguous KV without context shifting".into()));
    }
    let depth = value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|&n| (1..=max).contains(&n))
        .ok_or_else(|| invalid(format!("loop_depth must be an integer in 1..={max}")))?;
    Ok(Some(depth))
}

pub(super) fn parse_ollama(
    root: &Json, sched: &SharedScheduler,
) -> std::result::Result<Option<usize>, (u16, String)> {
    parse(root, sched).map_err(|(code, _, msg)| (code, msg))
}

pub(super) fn usage_field(depth: Option<usize>, sched: &SharedScheduler) -> String {
    depth.or(sched.nanbeige_depth.get().copied()).map_or_else(String::new, |depth| {
        format!(",\"effective_loop_depth\":{depth}")
    })
}

pub(super) fn new_cache(model: &LlamaModel, cfg: KvCacheConfig, depth: usize) -> Result<KvCache> {
    let schedule = model.nanbeige_schedule(depth)?;
    if cfg.quant.is_some() || cfg.window.is_some() || cfg.dyadic_sparse.is_some() {
        return Err(Error::Unsupported("loop_depth requires unquantized, full contiguous KV".into()));
    }
    let mut cache = KvCache::new(schedule.logical_layers(), cfg);
    cache.allow_shared_trunk = false;
    Ok(cache)
}

pub(super) fn forward(model: &LlamaModel, cache: &mut KvCache, tokens: &[u32], depth: Option<usize>) -> Result<Array> {
    if let Some(depth) = depth {
        model.forward_nanbeige_request(tokens, cache, true, model.nanbeige_schedule(depth)?)
    } else {
        model.forward(tokens, cache, true)
    }
}
