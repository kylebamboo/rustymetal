//! Speculative cross-layer MoE router lookahead schedule resolver and configuration
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7).

#![deny(unsafe_code)]

pub use super::lookahead_meter::{
    AccuracyRegime, DEFAULT_RECOVERY_PROBE_INTERVAL, StepAccuracyTracker, TransitionAccuracyMeter,
};
pub use super::lookahead_router::{
    LookaheadRouterWeights, LookaheadRoutingActivation, RouterWeightSource,
    fold_gemma4_router_scale,
};
pub use super::lookahead_staging::{
    DEFAULT_STAGING_POOL_BYTES, LookaheadStagingPool, MAX_STAGING_POOL_BYTES,
    MIN_STAGING_POOL_BYTES, StagedComponentBytes, StagedExpertPlanes,
};

use std::collections::{BTreeMap, BTreeSet};

/// Default maximum logical hop distance ahead of the current layer (`S = 1..4` decode).
pub const DEFAULT_MAX_HOP_DISTANCE: usize = 2;
/// Default baseline speculative candidate depth in the `Sustain` regime (`4..=9 / 16` hits).
pub const DEFAULT_BASE_PREFETCH_K: usize = 2;
/// Default boosted speculative candidate depth in the `Boost` regime (`>= 10 / 16` hits).
pub const DEFAULT_BOOST_PREFETCH_K: usize = 4;

/// One logical execution step in a decoder forward pass (unrolling looped MoEs like `inkling2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookaheadScheduleStep {
    pub logical_step_idx: usize,
    pub phys_layer: u16,
    pub is_moe: bool,
}

/// Resolved next offloaded MoE target within `max_hop_distance` logical steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookaheadTarget {
    pub target_logical_step: usize,
    pub target_phys_layer: u16,
    pub hop_distance: usize,
}

/// Build the flat logical execution schedule for a decoder with `num_phys_layers` physical blocks,
/// optional `inkling2`-style loop `(core_start, core_end, num_passes)`, and MoE layer set.
pub fn build_logical_schedule(
    num_phys_layers: usize,
    moe_layers: &BTreeSet<u16>,
    loop_cfg: Option<(usize, usize, usize)>,
) -> Vec<LookaheadScheduleStep> {
    let mut out = Vec::new();
    let mut push_phys = |ip: usize| {
        if let Ok(phys) = u16::try_from(ip) {
            out.push(LookaheadScheduleStep {
                logical_step_idx: out.len(),
                phys_layer: phys,
                is_moe: moe_layers.contains(&phys),
            });
        }
    };
    match loop_cfg {
        Some((cs, ce, passes)) if cs < ce && ce <= num_phys_layers && passes > 1 => {
            for ip in 0..cs { push_phys(ip); }
            for _ in 0..passes {
                for ip in cs..ce { push_phys(ip); }
            }
            for ip in ce..num_phys_layers { push_phys(ip); }
        }
        _ => {
            for ip in 0..num_phys_layers { push_phys(ip); }
        }
    }
    out
}

/// Walk `schedule` forward from `current_logical_step` up to `max_hop_distance` steps to find the
/// next offloaded MoE layer, skipping non-MoE blocks and pinned `resident_layers`.
pub fn resolve_lookahead_target(
    schedule: &[LookaheadScheduleStep],
    current_logical_step: usize,
    resident_layers: &BTreeSet<u16>,
    max_hop_distance: usize,
) -> Option<LookaheadTarget> {
    if schedule.is_empty() || max_hop_distance == 0 {
        return None;
    }
    let pos = if schedule.get(current_logical_step).is_some_and(|s| s.logical_step_idx == current_logical_step) {
        current_logical_step
    } else {
        schedule.iter().position(|s| s.logical_step_idx == current_logical_step)?
    };
    let limit = max_hop_distance.min(schedule.len().saturating_sub(1 + pos));
    for hop in 1..=limit {
        let step = schedule[pos + hop];
        if step.is_moe && !resident_layers.contains(&step.phys_layer) {
            return Some(LookaheadTarget {
                target_logical_step: step.logical_step_idx,
                target_phys_layer: step.phys_layer,
                hop_distance: hop,
            });
        }
    }
    None
}

/// Runtime telemetry counters for speculative lookahead (`RX_STATS=1` & tests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookaheadStats {
    pub predictions_dispatched: u64,
    pub staged_hits: u64,
    pub staged_misses: u64,
    pub cold_misses_hidden: u64,
    pub false_positives_abandoned: u64,
    pub worker_panicked: bool,
}

/// Configuration for attaching speculative cross-layer lookahead to [`super::MoeOffloadStore`].
#[derive(Clone)]
pub struct LookaheadConfig {
    pub schedule: Vec<LookaheadScheduleStep>,
    pub routers: BTreeMap<u16, LookaheadRouterWeights>,
    pub staging_budget_bytes: usize,
    pub max_hop_distance: usize,
    pub base_prefetch_k: usize,
    pub boost_prefetch_k: usize,
    pub probe_interval: u32,
}

impl LookaheadConfig {
    pub fn new(schedule: Vec<LookaheadScheduleStep>, routers: BTreeMap<u16, LookaheadRouterWeights>) -> Self {
        Self {
            schedule,
            routers,
            staging_budget_bytes: DEFAULT_STAGING_POOL_BYTES,
            max_hop_distance: DEFAULT_MAX_HOP_DISTANCE,
            base_prefetch_k: DEFAULT_BASE_PREFETCH_K,
            boost_prefetch_k: DEFAULT_BOOST_PREFETCH_K,
            probe_interval: DEFAULT_RECOVERY_PROBE_INTERVAL,
        }
    }
}
