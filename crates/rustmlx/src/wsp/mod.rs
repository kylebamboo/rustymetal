//! Weight-space patching (WSP): loop detection, contrastive rollout mining, T0 acceptance guards,
//! T0 `f64` differential localization, surgical `EditOp` rounding, and lifetime-free transactional
//! [`WeightEditSession`].
//!
//! All T0 host `f64` primitives use plain IEEE-754 `+ - * /` and owned
//! `reference::ops::sqrt_f64` / `reference::rope::{exp_f64, ln_f64}` (zero platform libm, zero FMA).

pub mod guards;
pub mod locate;
pub mod loop_detect;
pub mod miner;
pub mod mutate;
pub mod ops;
pub mod report;
pub mod session;

pub use guards::{
    DEFAULT_MAX_KL, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE,
    DEFAULT_MAX_ROUTER_D_JS_NATS, DEFAULT_MAX_ROUTER_TV, DEFAULT_MIN_ROUTER_JACCARD,
    GuardConfig, GuardForwardCost, GuardReport, KlGuardReport, LoopRateGuardReport, NllDriftStats,
    PplGuardReport, RouterDriftConfig, RouterDriftStats, base_nll_drift_from_slices_t0,
    base_nll_drift_t0, check_kl_guard_t0, check_loop_rate_guard, check_ppl_guard_t0,
    evaluate_guards, kl_divergence_logits_t0, moe_router_drift_t0, ppl_chunk_forward_count,
    ppl_from_mean_nll_t0,
};
pub use locate::{
    ColumnScore, HeadScore, locate_attention_heads, locate_columns_differential_t0,
    locate_down_proj_columns, locate_expert_columns_differential_t0, locate_moe_expert_columns,
    unconditional_moe_mean_act_t0,
};
pub use loop_detect::{LoopConfig, LoopReport, detect_loop};
pub use miner::{
    ContrastiveSpans, MineConfig, Rollout, RolloutQueries, TokenSpan, mine_contrastive_spans,
    span_text, span_tokens,
};
pub use mutate::check_wsp_supported;
pub use ops::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, dot_f64, norm_f64, normalize_f64,
};
pub use session::{AppliedEdit, DEFAULT_COLLINEARITY_FLOOR, TensorTarget, WeightEditSession};
