//! Preflight RAM, Metal arena, Stream #4 resident training, and macOS `RLIMIT_NOFILE`
//! accounting for `1..=100` mounted extents (`approved-spec.md` §4, §6, §8.1).

use super::{Facts, Need, Report, assess_with_host_only};
use crate::{Error, Result};
use std::collections::BTreeSet;

/// Fixed FD safety headroom reserved for runtime sockets, stdio, and Metal compiler caches.
pub const NOFILE_HEADROOM_FDS: u64 = 64;
/// Chunked LM-head loss rows (`LOSS_CHUNK_ROWS = 128`).
pub const EXTENT_LOSS_CHUNK_ROWS: u64 = 128;

/// File descriptor accounting for Core shards + mounted extents + staging handles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtentFdAccounting {
    pub core_fds: u64,
    pub mounted_extent_fds: u64,
    pub staging_fds: u64,
}

impl ExtentFdAccounting {
    pub const fn total_needed(self) -> u64 {
        self.core_fds
            .saturating_add(self.mounted_extent_fds)
            .saturating_add(self.staging_fds)
            .saturating_add(NOFILE_HEADROOM_FDS)
    }
}

/// Check `core_fds + mounted + staging_fds + 64 <= soft_nofile`:
/// - `> 100%` (`need > soft`): fail closed with pinned `preflight: REFUSED:` string.
/// - `> 80%` (`need * 10 > soft * 8`): return `Ok(Some(pinned warning))`.
/// - `<= 80%` or limit unavailable: return `Ok(None)`.
pub fn check_nofile_budget(
    accounting: ExtentFdAccounting,
    soft_limit_override: Option<u64>,
) -> Result<Option<String>> {
    let Some(soft) = soft_limit_override
        .or_else(|| kernels::metal::sys::nofile_limit().map(|(s, _)| s))
        .filter(|&s| s > 0)
    else {
        return Ok(None);
    };
    let need = accounting.total_needed();
    if need > soft {
        let target = need.next_power_of_two().max(1024);
        return Err(Error::Unsupported(format!(
            "preflight: REFUSED: mounted extents require {need} file descriptors (soft RLIMIT_NOFILE={soft}); raise with 'ulimit -n {target}' or compact extents"
        )));
    }
    if u128::from(need) * 10 > u128::from(soft) * 8 {
        return Ok(Some(format!(
            "preflight: WARNING: mounted extents use {need}/{soft} file descriptors (>80% of RLIMIT_NOFILE); continuing"
        )));
    }
    Ok(None)
}

/// Wired Metal router + sidecar bytes across layers:
/// `sum_l 4 * (E_core + sum_ΔE) * (hidden_size + has_scale + has_bias)`.
pub fn router_wired_bytes(
    layers: &[(usize, usize, usize, bool, bool)],
    max_buffer_length: Option<u64>,
) -> Result<u64> {
    let mut total = 0u64;
    for &(e_core, sum_de, hidden, has_scale, has_bias) in layers {
        let e_tot = (e_core as u64).saturating_add(sum_de as u64);
        let cols = (hidden as u64)
            .saturating_add(u64::from(has_scale))
            .saturating_add(u64::from(has_bias));
        let layer_bytes = 4u64.saturating_mul(e_tot).saturating_mul(cols);
        if let Some(cap) = max_buffer_length
            && cap > 0
            && layer_bytes > cap
        {
            return Err(Error::Unsupported(format!(
                "preflight: REFUSED: extent router buffer {layer_bytes} B exceeds Metal maxBufferLength {cap} B"
            )));
        }
        total = total.saturating_add(layer_bytes);
    }
    Ok(total)
}

/// Inputs for estimating wired Metal + host-only memory when mounting `1..=100` extents.
#[derive(Clone, Debug, Default)]
pub struct ExtentMemoryInputs {
    pub base_weight_bytes: u64,
    pub router_bytes: u64,
    pub resident_extent_weight_bytes: u64,
    /// Distinct new `ComponentPoolKey`s introduced by heterogeneous extents (`0` for `--quant auto`).
    pub new_component_pools: usize,
    pub extra_pool_slot_bytes: u64,
    pub host_only_bytes: u64,
    pub pool_bytes: u64,
}

/// Count distinct new pool keys introduced by heterogeneous extents (`0` for `--quant auto`).
pub fn extra_component_pool_count<K: Ord>(
    core_keys: &BTreeSet<K>,
    extent_keys: &BTreeSet<K>,
) -> usize {
    extent_keys.difference(core_keys).count()
}

/// Estimate [`Need`] for an inference mount (`1..=100` extents) and assess against host limits.
pub fn estimate_extent_mount_need(inputs: &ExtentMemoryInputs, facts: &Facts) -> Report {
    let new_pools = inputs.new_component_pools as u64;
    let arena_overhead = new_pools.saturating_mul(inputs.extra_pool_slot_bytes.saturating_add(16 * 1024));
    let need = Need {
        base_weight_bytes: inputs
            .base_weight_bytes
            .saturating_add(inputs.router_bytes)
            .saturating_add(inputs.resident_extent_weight_bytes)
            .saturating_add(arena_overhead),
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: inputs.pool_bytes,
    };
    assess_with_host_only(&need, inputs.host_only_bytes, facts)
}

/// Inputs for Stream #4 resident training preflight (`approved-spec.md` §4 & §8.1).
#[derive(Clone, Debug, Default)]
pub struct ExtentTrainingInputs {
    pub base_weight_bytes: u64,
    pub router_bytes: u64,
    /// Number of trainable BF16 expert elements (`22 B/elem`: 2B BF16 + 12B F32 master/AdamW + 8B grad/accum).
    pub n_bf16_params: u64,
    /// Number of trainable F32 router/scale/bias elements (`20 B/elem`: 4B F32 + 8B AdamW m/v + 8B grad/accum).
    pub n_f32_params: u64,
    /// Activation + `0..L_start` prefix cache bytes.
    pub activation_and_prefix_bytes: u64,
    /// Vocabulary size for chunked LM-head logits (`LOSS_CHUNK_ROWS * vocab * 20`).
    pub vocab_size: u64,
    pub pool_bytes: u64,
    pub host_only_bytes: u64,
}

/// Stream #4 resident training state bytes: strictly **`22 * N_bf16 + 20 * N_f32`** (`approved-spec.md` §8.1).
pub const fn stream4_resident_bytes(n_bf16_params: u64, n_f32_params: u64) -> u64 {
    22u64
        .saturating_mul(n_bf16_params)
        .saturating_add(20u64.saturating_mul(n_f32_params))
}

/// Estimate [`Need`] for Slice 1 extent training (Stream #4 100% resident in unified RAM).
pub fn estimate_extent_training_need(inputs: &ExtentTrainingInputs, facts: &Facts) -> Report {
    let chunked_logits = EXTENT_LOSS_CHUNK_ROWS
        .saturating_mul(inputs.vocab_size)
        .saturating_mul(20);
    let need = Need {
        base_weight_bytes: inputs.base_weight_bytes.saturating_add(inputs.router_bytes),
        trainable_state_bytes: stream4_resident_bytes(inputs.n_bf16_params, inputs.n_f32_params),
        activation_bytes: inputs
            .activation_and_prefix_bytes
            .saturating_add(chunked_logits),
        pool_bytes: inputs.pool_bytes,
    };
    assess_with_host_only(&need, inputs.host_only_bytes, facts)
}
