//! Cohort-based GS-CISPO for resident plain LoRA adapters.

mod advantage;
mod checkpoint;
mod config;
mod data;
mod objective;
mod protocol;
pub mod prime;
mod reward;
mod rollout;
mod trainer;

pub use checkpoint::{LoadedRlCheckpoint, peek_rl_checkpoint};
#[doc(hidden)]
pub use objective::test_support;

pub use config::{RlConfig, RlLossKind};
pub use data::{RlPrompt, parse_rl_prompts, rl_dataset_sha256, rl_model_and_tokenizer_sha256};
pub use protocol::{
    FinishReason, MAX_REWARD_REQ_BYTES, MAX_REWARD_RESP_BYTES, RewardRequest, RewardResponse,
    RewardResult, Rollout, TokenSpan,
};

pub use reward::{
    DEFAULT_REWARD_TIMEOUT_MS, JsonlDaemonRewardProvider, RewardCommand, RewardProvider,
    validate_reward_timeout_ms,
};
pub(crate) use rollout::plain_adapter;
pub use rollout::{RolloutObserver, RolloutObservers, rollout_schedule};
pub use trainer::{RlStepStats, RlTrainer};

use crate::Error;

fn invalid(suffix: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("rl-train: {suffix}"))
}

fn invalid_payload() -> Error {
    invalid("invalid GS-CISPO reward payload")
}

fn nonfinite() -> Error {
    invalid("non-finite GS-CISPO objective")
}

fn finite(value: f32) -> crate::Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(nonfinite())
    }
}

fn canonical_zero(value: f32) -> f32 {
    if reference::fp::flush(value) == 0.0 {
        0.0
    } else {
        value
    }
}
