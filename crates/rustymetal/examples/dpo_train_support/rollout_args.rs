//! Syntax and saved settings for the VfDPO-only CLI flags.

use super::objective_args::cli_error;
use rustymetal::dpo::{PreferenceLossKind, RolloutSchedule, VfdpoRolloutSpec};
use rustymetal::lora::checkpoint::ERR_PREFERENCE_OBJECTIVE_MISMATCH;
use rustymetal::{Error, Result};

#[derive(Default)]
pub(in super::super) struct RolloutArgs {
    alpha: Option<u32>,
    per_step: Option<u32>,
    max_tokens: Option<u32>,
    temp: Option<u32>,
    exact: bool,
    after_exact: bool,
    model_after_exact: bool,
    seed: Option<u64>,
}

pub(in super::super) const UNSUPPORTED: &str = "unsupported vfDPO rollout configuration";
pub(in super::super) const STEPS: &str = "--loss vfdpo requires --steps in 1..=4294967295";

pub(super) fn mismatch() -> Error {
    Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into())
}

pub(in super::super) fn decimal(value: &str) -> Option<u64> {
    (value.bytes().all(|b| b.is_ascii_digit()))
        .then(|| value.parse().ok())
        .flatten()
}

impl RolloutArgs {
    pub(in super::super) fn parse(&mut self, flag: &str, raw: &str) -> Result<()> {
        let bits = |flush| {
            let v = raw.parse::<f32>().ok()?;
            let v = if flush { reference::fp::flush(v) } else { v };
            (v.is_normal() && v > 0.0).then_some(v.to_bits())
        };
        match flag {
            "--vfdpo-alpha" => self.alpha = Some(bits(true).ok_or_else(|| cli_error(
                "--vfdpo-alpha must be finite and > 0 after F32 conversion and denormal flushing",
            ))?),
            "--rollouts-per-step" => self.per_step = Some(decimal(raw).filter(|n| (1..=2).contains(n))
                .ok_or_else(|| cli_error("--rollouts-per-step must be 1 or 2"))? as u32),
            "--rollout-max-tokens" => self.max_tokens = Some(decimal(raw).and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0).ok_or_else(|| cli_error("--rollout-max-tokens must be an integer in 1..=4294967295"))?),
            "--rollout-temp" => self.temp = Some(bits(false)
                .ok_or_else(|| cli_error("--rollout-temp must be a positive normal finite F32"))?),
            "--rollout-seed" => self.seed = Some(decimal(raw)
                .ok_or_else(|| cli_error("--rollout-seed must be an unsigned 64-bit integer"))?),
            _ => return Err(Error::Internal("unhandled rollout option".into())),
        }
        Ok(())
    }

    pub(in super::super) fn exact(&mut self, inline: Option<&str>) -> Result<()> {
        if inline.is_some() {
            return Err(cli_error("--exact-rollouts does not take a value"));
        }
        self.exact = true;
        self.after_exact = true;
        Ok(())
    }

    pub(in super::super) fn next_argument(&mut self) -> bool {
        std::mem::take(&mut self.after_exact)
    }

    pub(in super::super) fn try_model_arg(
        &mut self,
        model: &mut Option<String>,
        value: &str,
        follows_exact: bool,
    ) -> Result<bool> {
        if model.is_none() {
            *model = Some(value.to_owned());
            self.model_after_exact = follows_exact;
            return Ok(true);
        }
        if follows_exact || self.model_after_exact {
            return Err(cli_error("--exact-rollouts does not take a value"));
        }
        Ok(false)
    }

    pub(in super::super) fn resolve(
        self,
        kind: PreferenceLossKind,
        saved: Option<&VfdpoRolloutSpec>,
        cpu: bool,
    ) -> Result<Option<VfdpoRolloutSpec>> {
        if kind != PreferenceLossKind::Vfdpo {
            for (flag, set) in [
                ("--vfdpo-alpha", self.alpha.is_some()),
                ("--rollouts-per-step", self.per_step.is_some()),
                ("--rollout-max-tokens", self.max_tokens.is_some()),
                ("--rollout-temp", self.temp.is_some()),
                ("--exact-rollouts", self.exact),
                ("--rollout-seed", self.seed.is_some()),
            ] {
                if set {
                    return Err(cli_error(format!("{flag} requires --loss vfdpo")));
                }
            }
            return Ok(None);
        }

        let schedule = if cpu || self.exact {
            RolloutSchedule::Exact
        } else {
            saved.map_or(RolloutSchedule::Fast, |s| s.schedule)
        };
        if let Some(saved) = saved {
            if self.alpha.is_some_and(|v| v != saved.alpha_bits)
                || self.per_step.is_some_and(|v| v != saved.per_step)
                || self.max_tokens.is_some_and(|v| v != saved.max_tokens)
                || self.temp.is_some_and(|v| v != saved.temp_bits)
                || self.seed.is_some_and(|v| v != saved.seed)
                || schedule != saved.schedule
            {
                return Err(mismatch());
            }
            return Ok(Some(saved.clone()));
        }

        Ok(Some(VfdpoRolloutSpec {
            alpha_bits: self.alpha.unwrap_or(0.04_f32.to_bits()),
            per_step: self.per_step.unwrap_or(1),
            max_tokens: self.max_tokens.unwrap_or(32),
            temp_bits: self.temp.unwrap_or(1.0_f32.to_bits()),
            schedule,
            stop_ids: Vec::new(),
            seed: self.seed.unwrap_or(0),
            fast_schedule_id: None,
        }))
    }
}

/// Preview the saved objective for mode-specific flag parsing. The deferred resume
/// checks report errors after the plan, adapter-source and telemetry checks.
pub(in super::super) fn selects_vfdpo(
    kind: Option<PreferenceLossKind>,
    resume: Option<&std::path::Path>,
) -> bool {
    use rustymetal::lora::checkpoint::PreferenceObjective;
    use rustymetal::lora::train_probe::TrainPlanCliConfig;

    match kind {
        Some(kind) => kind == PreferenceLossKind::Vfdpo,
        None => resume.is_some_and(|dir| {
            TrainPlanCliConfig::peek_resume_state("dpo-train", dir, true)
                .is_ok_and(|state| matches!(state.preference_objective, Some(PreferenceObjective::Vfdpo { .. })))
        }),
    }
}
