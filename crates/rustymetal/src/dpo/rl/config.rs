use super::invalid;
use super::protocol::{MAX_REWARD_COMPONENT_KEY_BYTES, MAX_REWARD_COMPONENTS};
use crate::Result;
use crate::lora::checkpoint::RolloutSchedule;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RlLossKind {
    #[default]
    GsCispo,
}

/// Effective objective and rollout settings. Weights are iterated in UTF-8 key order.
#[derive(Clone, Debug, PartialEq)]
pub struct RlConfig {
    pub kind: RlLossKind,
    pub gspo_eps_low: f32,
    pub gspo_eps_high: f32,
    pub beta_kl: f32,
    pub group_size: u32,
    pub updates_per_cohort: u32,
    pub max_group_attempts: u32,
    pub rollout_max_tokens: u32,
    pub rollout_temp: f32,
    pub schedule: RolloutSchedule,
    pub fast_schedule_id: Option<String>,
    pub stop_ids: Vec<u32>,
    pub rollout_seed: u64,
    pub overlong_buffer: u32,
    pub overlong_penalty: f32,
    pub component_weights: BTreeMap<String, f32>,
}

impl Default for RlConfig {
    fn default() -> Self {
        Self {
            kind: RlLossKind::GsCispo,
            gspo_eps_low: 0.005,
            gspo_eps_high: 0.01,
            beta_kl: 0.0,
            group_size: 4,
            updates_per_cohort: 2,
            max_group_attempts: 4,
            rollout_max_tokens: 32,
            rollout_temp: 1.0,
            schedule: RolloutSchedule::Exact,
            fast_schedule_id: None,
            stop_ids: Vec::new(),
            rollout_seed: 0,
            overlong_buffer: 0,
            overlong_penalty: 1.0,
            component_weights: BTreeMap::new(),
        }
    }
}

impl RlConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0..1.0).contains(&self.gspo_eps_low) {
            return Err(invalid("--gspo-eps-low must be finite in [0, 1)"));
        }
        for (flag, value) in [
            ("--gspo-eps-high", self.gspo_eps_high),
            ("--kl-coef", self.beta_kl),
            ("--overlong-penalty", self.overlong_penalty),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid(format_args!("{flag} must be finite and >= 0")));
            }
        }
        for (flag, min, value) in [
            ("--group-size", 2, self.group_size),
            ("--updates-per-cohort", 1, self.updates_per_cohort),
            ("--max-group-attempts", 1, self.max_group_attempts),
            ("--rollout-max-tokens", 1, self.rollout_max_tokens),
        ] {
            if value < min {
                return Err(invalid(format_args!(
                    "{flag} must be an integer in {min}..=4294967295"
                )));
            }
        }
        if u64::from(self.group_size) * u64::from(self.rollout_max_tokens) >= 1 << 24 {
            return Err(invalid(
                "--group-size times --rollout-max-tokens must be below 16777216",
            ));
        }
        if !self.rollout_temp.is_normal() || self.rollout_temp < 0.0 {
            return Err(invalid(
                "--rollout-temp must be a positive normal finite F32",
            ));
        }
        if self.overlong_buffer > self.rollout_max_tokens {
            return Err(invalid(
                "--overlong-buffer must be in 0..=--rollout-max-tokens",
            ));
        }
        validate_weights(&self.component_weights)?;
        if (self.schedule == RolloutSchedule::Fast)
            != self
                .fast_schedule_id
                .as_ref()
                .is_some_and(|id| !id.is_empty())
            || (self.schedule == RolloutSchedule::Exact && self.fast_schedule_id.is_some())
            || self.stop_ids.windows(2).any(|ids| ids[0] >= ids[1])
        {
            return Err(invalid("unsupported GS-CISPO training configuration"));
        }
        Ok(())
    }
}

pub(super) fn validate_weights(weights: &BTreeMap<String, f32>) -> Result<()> {
    if weights.is_empty() {
        return Ok(());
    }
    if weights.len() > MAX_REWARD_COMPONENTS
        || weights.iter().any(|(key, &value)| {
            key.is_empty()
                || key.len() > MAX_REWARD_COMPONENT_KEY_BYTES
                || key.chars().any(|c| c.is_control() || c == '=')
                || !value.is_finite()
                || value < 0.0
        })
        || !weights
            .values()
            .any(|&value| super::canonical_zero(value) > 0.0)
    {
        return Err(invalid(
            "invalid --component-weight: expected unique KEY=WEIGHT entries, with at least one positive finite weight",
        ));
    }
    Ok(())
}
