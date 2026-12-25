use crate::gguf::HeaderArch;
use crate::json::Json;
use crate::{Error, Result};

/// KV storage modes available to the tuner for a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvQuantCap {
    #[default]
    None,
    Q8Only,
    LegacyTq4,
    SealedTq4 {
        supports_spec_verify: bool,
    },
}

impl KvQuantCap {
    pub const fn supports_tq4(self) -> bool {
        matches!(self, Self::LegacyTq4 | Self::SealedTq4 { .. })
    }
}

/// Header-derived counterpart of the architecture overrides in `KvCache::for_model`.
/// The two conditional architecture checks mirror `LlamaModel::arch_caps`.
pub(super) fn model_kv_quant_cap(
    arch: HeaderArch,
    caps: &ArchTuneCaps,
    uniform_swa: bool,
    llama4_chunked: bool,
    global_head_dim: usize,
) -> KvQuantCap {
    let head_dim = caps.max_head_dim;
    if arch == HeaderArch::QWEN4 || uniform_swa || (arch == HeaderArch::LLAMA4 && llama4_chunked) {
        KvQuantCap::None
    } else if arch.supports_sealed_kv() && caps.global_layer_count > 0 && reference::tq4::check_head_dim(global_head_dim).is_ok() {
        KvQuantCap::SealedTq4 { supports_spec_verify: true }
    } else if !arch.supports_kv_window_and_quant() || (arch == HeaderArch::MUSE && caps.swa_layer_count > 0) {
        KvQuantCap::None
    } else if reference::tq4::check_head_dim(head_dim).is_ok() {
        KvQuantCap::LegacyTq4
    } else if head_dim > 0 && reference::kvcache::Quant::Q8.check(head_dim).is_ok() {
        KvQuantCap::Q8Only
    } else {
        KvQuantCap::None
    }
}

/// Tune-relevant topology and capabilities derived solely from checkpoint headers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArchTuneCaps {
    pub min_kv_heads: usize,
    pub max_head_dim: usize,
    pub swa_window: Option<usize>,
    pub global_layer_count: usize,
    pub swa_layer_count: usize,
    pub swa_storage_is_ring: bool,
    pub kv_quant_cap: KvQuantCap,
    pub supports_batched_decode: bool,
    pub default_mtp_k: usize,
    pub pre_attn_moe: bool,
    pub is_gguf: bool,
    pub is_moe: bool,
    pub topology_key: String,
    pub full_attention_interval: Option<usize>,
    pub index_kpool: Option<usize>,
    pub index_topk: Option<usize>,
    pub hc_mult: Option<usize>,
}

impl ArchTuneCaps {
    pub(super) fn for_arch(arch: HeaderArch, is_gguf: bool) -> Self {
        Self {
            is_gguf,
            supports_batched_decode: arch.supports_batched_decode(),
            swa_storage_is_ring: matches!(arch, HeaderArch::GEMMA4 | HeaderArch::MUSE | HeaderArch::INKLING2),
            pre_attn_moe: arch == HeaderArch::NEMO_CHONK,
            ..Self::default()
        }
    }
}

pub(super) fn is_glm_loop(arch: &str) -> bool {
    matches!(arch, "glm_loop" | "glm_loop_text")
}

pub(super) fn glm5_kda_layer(kind: &str) -> Result<bool> {
    match kind {
        "linear_attention" | "kda" => Ok(true),
        "indexed_attention" | "dsa" | "full_attention" | "deepseek_sparse_attention" => Ok(false),
        other => Err(Error::Format(format!("unknown glm5 layer_type {other:?}"))),
    }
}

pub(super) fn layer_visits(i: usize, range: Option<(usize, usize)>, cycles: usize) -> usize {
    match range {
        Some((start, end)) if i < start || i >= end => 1,
        _ => cycles,
    }
}

pub(super) fn default_glm5_kda_layers(
    layers: usize, interval: usize, range: Option<(usize, usize)>, cycles: usize,
) -> usize {
    let kda = |start, end| (end - start) - (end / interval - start / interval);
    let (start, end) = range.unwrap_or((0, layers));
    kda(0, layers) + kda(start, end) * (cycles - 1)
}

pub(super) fn kda_snapshot_bytes(hk: u64, hv: u64, dk: u64, dv: u64, kernel: u64) -> u64 {
    let state = hv.saturating_mul(dk).saturating_mul(dv);
    let channels = hk.saturating_mul(dk).saturating_mul(2).saturating_add(hv.saturating_mul(dv));
    state.saturating_add(kernel.saturating_sub(1).saturating_mul(channels)).saturating_mul(4)
}

/// Match the flat KV and MLA allocator growth schedule for a populated cache.
pub(super) fn kv_backing_rows(ctx: usize) -> usize {
    match ctx {
        0 => 0,
        1..=4096 => ctx.next_power_of_two().max(256),
        _ => ctx.div_ceil(4096).saturating_mul(4096),
    }
}

/// Header-side geometry for the runtime SWA ring, including append and rollback slack.
pub(super) fn swa_ring_rows(window: usize, prefill_chunk: usize) -> usize {
    window.saturating_add(prefill_chunk.max(1024)).saturating_add(63) & !63
}

pub(super) fn observed_swa_period(pattern: impl Iterator<Item = bool>) -> Option<usize> {
    let mut period = None;
    let mut run = 0;
    for is_swa in pattern {
        if is_swa {
            run += 1;
        } else if period.is_some_and(|p| p != run + 1) {
            return Some(0);
        } else {
            period = Some(run + 1);
            run = 0;
        }
    }
    period.or_else(|| (run > 0).then_some(0))
}

/// Count SWA visits in a periodic schedule without walking an untrusted layer count.
pub(super) fn periodic_swa_layers(layers: usize, period: usize, range: Option<(usize, usize)>, cycles: usize) -> usize {
    let prefix = |n: usize| n - n.checked_div(period).unwrap_or(0);
    let (start, end) = range.unwrap_or((0, layers));
    prefix(layers) + (prefix(end) - prefix(start)) * (cycles - 1)
}

pub(super) fn hf_swa_geometry(
    text: &Json, arch: HeaderArch, layers: usize, range: Option<(usize, usize)>, cycles: usize,
) -> (usize, Option<usize>) {
    let visits = |i| layer_visits(i, range, cycles);
    if arch == HeaderArch::INKLING2 && let Some(ids) = text.get("local_layer_ids").and_then(Json::as_array) {
        let local: std::collections::BTreeSet<_> = ids.iter().filter_map(Json::as_u64)
            .filter_map(|id| usize::try_from(id).ok()).filter(|&id| id < layers).collect();
        return (local.into_iter().map(visits).sum(), None);
    }
    if let Some(pattern) = text.get("sliding_window_pattern").and_then(Json::as_array) {
        let is_swa = |v: &Json| v.as_bool().unwrap_or(false);
        let period = observed_swa_period(pattern.iter().take(layers).map(is_swa));
        let count = pattern.iter().take(layers).enumerate().filter(|&(_, v)| is_swa(v))
            .map(|(i, _)| visits(i)).sum();
        return (count, period);
    }
    if let Some(types) = text.get("layer_types").and_then(Json::as_array) {
        let is_swa = |v: &Json| v.as_str() == Some("sliding_attention");
        let period = observed_swa_period(types.iter().take(layers).map(is_swa));
        let count = types.iter().take(layers).enumerate().filter(|&(_, v)| is_swa(v))
            .map(|(i, _)| visits(i)).sum();
        return (count, period);
    }
    let raw = text.get("sliding_window_pattern").and_then(Json::as_u64)
        .unwrap_or(if arch == HeaderArch::MUSE { 4 } else { 1 }) as usize;
    let period = if arch == HeaderArch::MUSE { raw.max(1) } else { raw };
    (periodic_swa_layers(layers, period, range, cycles), Some(period))
}
