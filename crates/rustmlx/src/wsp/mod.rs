//! Weight-space patching (WSP) loop detection, contrastive rollout mining, and T0 acceptance
//! guards.
//!
//! Pure-Rust CPU primitives with zero external dependencies and deterministic T0 host `f64`
//! arithmetic (`reference::rope::{exp_f64, ln_f64}`, `reference::ops::sqrt_f64`; zero platform
//! libm).

pub mod guards;
pub mod loop_detect;
pub mod miner;

pub use guards::{
    DEFAULT_MAX_KL, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE,
    DEFAULT_MAX_ROUTER_D_JS_NATS, DEFAULT_MAX_ROUTER_TV, DEFAULT_MIN_ROUTER_JACCARD,
    GuardConfig, GuardForwardCost, GuardReport, KlGuardReport, LoopRateGuardReport, NllDriftStats,
    PplGuardReport, RouterDriftConfig, RouterDriftStats, base_nll_drift_from_slices_t0,
    base_nll_drift_t0, check_kl_guard_t0, check_loop_rate_guard, check_ppl_guard_t0,
    evaluate_guards, kl_divergence_logits_t0, moe_router_drift_t0, ppl_chunk_forward_count,
    ppl_from_mean_nll_t0,
};
pub use loop_detect::{LoopConfig, LoopReport, detect_loop};
pub use miner::{
    ContrastiveSpans, MineConfig, Rollout, RolloutQueries, TokenSpan, mine_contrastive_spans,
    span_text, span_tokens,
};
