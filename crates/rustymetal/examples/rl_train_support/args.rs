use super::{
    error,
    prime::{PRM_ADAPTER, PRM_BETA},
};
use rustymetal::dpo::rl::{
    DEFAULT_REWARD_TIMEOUT_MS, RewardCommand, RlConfig, prime::PrimeError,
    validate_reward_timeout_ms,
};
use rustymetal::lora::LoraConfig;
use rustymetal::lora::checkpoint::{
    ERR_RL_COHORT, ERR_RL_OBJECTIVE_MISMATCH, PeriodicCheckpointConfig, TrainerState,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) struct Args {
    model: Option<String>,
    values: BTreeMap<String, Vec<String>>,
}

impl Args {
    pub(super) fn parse(raw: Vec<String>) -> Result<Self> {
        let mut args = Self {
            model: None,
            values: BTreeMap::new(),
        };
        let mut raw = raw.into_iter().peekable();
        while let Some(arg) = raw.next() {
            let (flag, inline) = arg
                .split_once('=')
                .map_or((arg.as_str(), None), |(key, value)| (key, Some(value)));
            if flag == "--cispo-eps-high" {
                return Err(error("--cispo-eps-high is not valid with --loss gs-cispo"));
            }
            let Some(takes_value) = takes_value(flag) else {
                if flag.starts_with('-') {
                    return Err(error(format_args!("unknown flag {flag}")));
                }
                if args.model.replace(arg).is_some() {
                    return Err(error("expected one model path"));
                }
                continue;
            };
            let flag = if flag == "-h" { "--help" } else { flag };
            let values = args.values.entry(flag.to_owned()).or_default();
            if !values.is_empty() && !matches!(flag, "--reward-arg" | "--component-weight") {
                return Err(error(format_args!("{flag} may be specified only once")));
            }
            let value = if takes_value {
                match inline {
                    Some(value) => value.to_owned(),
                    None if flag == PRM_ADAPTER
                        && raw.peek().is_some_and(|item| item.starts_with('-')) =>
                    {
                        return Err(missing(flag));
                    }
                    None if flag == "--reward-arg"
                        || raw.peek().is_some_and(|item| !is_switch(item)) =>
                    {
                        raw.next().ok_or_else(|| missing(flag))?
                    }
                    None => return Err(missing(flag)),
                }
            } else {
                if inline.is_some() {
                    return Err(error(format_args!("{flag} does not take a value")));
                }
                String::new()
            };
            match flag {
                PRM_ADAPTER if value.is_empty() => {
                    return Err(PrimeError::AdapterDirectory.into());
                }
                PRM_BETA => {
                    super::prime::parse_beta(&value)?;
                }
                _ => {}
            }
            if value.is_empty() && matches!(flag, "--out" | "--yield-on-file") {
                return Err(error(format_args!("{flag} requires a nonempty path")));
            }
            values.push(value);
        }
        Ok(args)
    }

    pub(super) fn flag(&self, flag: &str) -> bool {
        self.values.contains_key(flag)
    }

    pub(super) fn value(&self, flag: &str) -> Option<&str> {
        self.values
            .get(flag)
            .and_then(|values| values.first())
            .map(String::as_str)
    }

    pub(super) fn path(&self, flag: &str) -> Option<&Path> {
        self.value(flag).map(Path::new)
    }

    pub(super) fn require_path(&self, flag: &str) -> Result<&Path> {
        self.path(flag)
            .filter(|path| !path.as_os_str().is_empty())
            .ok_or_else(|| error(format_args!("{flag} is required")))
    }

    pub(super) fn model(&self) -> Result<&Path> {
        self.model
            .as_deref()
            .filter(|name| !name.is_empty())
            .map(Path::new)
            .ok_or_else(|| error("MODEL is required"))
    }

    pub(super) fn u32(&self, flag: &str, min: u32) -> Result<Option<u32>> {
        self.value(flag)
            .map(|value| {
                value
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n >= min)
                    .ok_or_else(|| {
                        error(format_args!(
                            "{flag} must be an integer in {min}..=4294967295"
                        ))
                    })
            })
            .transpose()
    }

    pub(super) fn u64(&self, flag: &str) -> Result<Option<u64>> {
        self.value(flag)
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| error(format_args!("{flag} must be an unsigned 64-bit integer")))
            })
            .transpose()
    }

    pub(super) fn float(&self, flag: &str) -> Result<Option<f32>> {
        self.value(flag)
            .map(|value| nonnegative(flag, value))
            .transpose()
    }

    pub(super) fn reward(&self) -> Result<(RewardCommand, u64)> {
        let Some(command) = self.value("--reward-cmd") else {
            for flag in ["--reward-arg", "--reward-timeout-ms"] {
                if self.flag(flag) {
                    return Err(error(format_args!("{flag} requires --reward-cmd")));
                }
            }
            return Err(error("--reward-cmd is required"));
        };
        let timeout = self
            .value("--reward-timeout-ms")
            .map(|value| validate_reward_timeout_ms(value.parse().unwrap_or(0)))
            .transpose()?
            .unwrap_or(DEFAULT_REWARD_TIMEOUT_MS);
        let argv = RewardCommand::parse(
            command,
            self.values.get("--reward-arg").cloned().unwrap_or_default(),
        )?;
        Ok((argv, timeout))
    }

    pub(super) fn objective(&self, saved: Option<&RlConfig>) -> Result<RlConfig> {
        let mut c = saved.cloned().unwrap_or_default();
        if let Some(value) = self.value("--loss")
            && value != "gs-cispo"
        {
            return Err(error(format_args!(
                "unknown --loss {value:?} (expected gs-cispo)"
            )));
        }
        if let Some(value) = self.value("--gspo-eps-low") {
            let value = value
                .parse::<f32>()
                .ok()
                .filter(|n| (0.0..1.0).contains(n))
                .ok_or_else(|| error("--gspo-eps-low must be finite in [0, 1)"))?;
            c.gspo_eps_low = normalize_zero(value);
        }
        c.gspo_eps_high = self.float("--gspo-eps-high")?.unwrap_or(c.gspo_eps_high);
        c.beta_kl = self.float("--kl-coef")?.unwrap_or(c.beta_kl);
        c.group_size = self.u32("--group-size", 2)?.unwrap_or(c.group_size);
        c.updates_per_cohort = self
            .u32("--updates-per-cohort", 1)?
            .unwrap_or(c.updates_per_cohort);
        c.max_group_attempts = self
            .u32("--max-group-attempts", 1)?
            .unwrap_or(c.max_group_attempts);
        c.rollout_max_tokens = self
            .u32("--rollout-max-tokens", 1)?
            .unwrap_or(c.rollout_max_tokens);
        if let Some(value) = self.value("--rollout-temp") {
            c.rollout_temp = value
                .parse::<f32>()
                .ok()
                .filter(|n| n.is_normal() && *n > 0.0)
                .ok_or_else(|| error("--rollout-temp must be a positive normal finite F32"))?;
        }
        c.rollout_seed = self.u64("--rollout-seed")?.unwrap_or(c.rollout_seed);
        if let Some(value) = self.value("--overlong-buffer") {
            c.overlong_buffer = value
                .parse()
                .map_err(|_| error("--overlong-buffer must be in 0..=--rollout-max-tokens"))?;
        }
        if let Some(penalty) = self.float("--overlong-penalty")? {
            if c.overlong_buffer == 0 {
                return Err(error("--overlong-penalty requires --overlong-buffer > 0"));
            }
            c.overlong_penalty = penalty;
        }
        if self.flag("--exact-rollouts") {
            (c.schedule, c.fast_schedule_id) = (rustymetal::dpo::RolloutSchedule::Exact, None);
        }
        if let Some(weights) = self.values.get("--component-weight") {
            c.component_weights.clear();
            let bad = || {
                error(
                    "invalid --component-weight: expected unique KEY=WEIGHT entries, with at least one positive finite weight",
                )
            };
            for weight in weights {
                let (key, value) = weight.split_once('=').ok_or_else(bad)?;
                let value = nonnegative("--component-weight", value).map_err(|_| bad())?;
                if c.component_weights.insert(key.to_owned(), value).is_some() {
                    return Err(bad());
                }
            }
        }
        c.validate()?;
        Ok(c)
    }

    pub(super) fn check_anchor(&self, config: &RlConfig) -> Result<()> {
        let anchored = self.flag("--init-adapter") && config.beta_kl > 0.0;
        if anchored && !self.flag("--allow-base-ref") {
            return Err(error(
                "--init-adapter with --kl-coef > 0 requires --allow-base-ref",
            ));
        }
        if !anchored && self.flag("--allow-base-ref") {
            return Err(error(
                "--allow-base-ref requires --init-adapter and --kl-coef > 0",
            ));
        }
        Ok(())
    }

    pub(super) fn periodic(&self) -> Result<PeriodicCheckpointConfig> {
        let periodic = PeriodicCheckpointConfig {
            save_every: self.u32("--save-every", 1)?.map(u64::from),
            keep_last_checkpoints: self.u32("--keep-last-checkpoints", 1)?.map(|n| n as usize),
        };
        periodic.validate_cli()?;
        Ok(periodic)
    }

    pub(super) fn schedule(
        &self,
        state: Option<&TrainerState>,
        u: u32,
        periodic: PeriodicCheckpointConfig,
    ) -> Result<(LrSchedule, Option<usize>, f32)> {
        let saved = state.map(|s| s.lr_schedule.to_schedule()).transpose()?;
        let lr = self
            .float("--lr")?
            .unwrap_or_else(|| saved.map_or(5e-5, |s| s.max_lr));
        let explicit_min_lr = self.float("--min-lr")?;
        let min_lr = explicit_min_lr.unwrap_or_else(|| saved.map_or(0.0, |s| s.min_lr));
        let schedule = self
            .value("--lr-schedule")
            .map(str::parse::<LrScheduleKind>)
            .transpose()?
            .unwrap_or_else(|| saved.map_or(LrScheduleKind::Constant, |s| s.kind));
        if schedule == LrScheduleKind::Constant && explicit_min_lr.is_some_and(|lr| lr > 0.0) {
            return Err(error(
                "nonzero --min-lr requires --lr-schedule linear or cosine",
            ));
        }
        let warmup = self
            .u32("--warmup-steps", 0)?
            .map_or_else(|| saved.map_or(0, |s| s.warmup_steps), |n| n as usize);
        let steps = self
            .u32("--steps", 1)?
            .map_or_else(|| saved.map_or(60, |s| s.total_steps), |n| n as usize);
        let cap = self.u32("--max-steps-this-run", 1)?;
        if !steps.is_multiple_of(u as usize)
            || cap.is_some_and(|n| !n.is_multiple_of(u))
            || periodic
                .save_every
                .is_some_and(|n| !n.is_multiple_of(u64::from(u)))
        {
            return Err(error(ERR_RL_COHORT));
        }
        if warmup > steps {
            return Err(error("--warmup-steps must be <= --steps"));
        }
        let schedule = LrSchedule::new(schedule, lr, min_lr, warmup, steps)?;
        let saved_ratio = state
            .and_then(|s| s.adamw.as_ref())
            .map_or(1.0, |o| f32::from_bits(o.loraplus_lr_ratio_bits));
        let ratio = self.float("--loraplus-lr-ratio")?.unwrap_or(saved_ratio);
        if !ratio.is_normal() || ratio <= 0.0 {
            return Err(error("--loraplus-lr-ratio must be a positive normal F32"));
        }
        if saved.is_some_and(|s| s != schedule)
            || (state.is_some() && saved_ratio.to_bits() != ratio.to_bits())
        {
            return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
        }
        Ok((schedule, cap.map(|n| n as usize), ratio))
    }

    pub(super) fn lora(&self) -> Result<LoraConfig> {
        let c = LoraConfig::default();
        let r = self.u32("--rank", 1)?.map_or(c.r, |n| n as usize);
        let alpha = self.float("--alpha")?.unwrap_or(c.alpha as f32);
        if alpha <= 0.0 {
            return Err(error("--alpha must be finite and > 0"));
        }
        LoraConfig::scale(r, f64::from(alpha), self.flag("--rslora"))?;
        let target_modules = self
            .value("--targets")
            .map(LoraConfig::parse_targets)
            .transpose()?
            .unwrap_or(c.target_modules);
        Ok(LoraConfig {
            r,
            alpha: f64::from(alpha),
            target_modules,
            seed: self.u64("--seed")?.unwrap_or(0),
            use_rslora: self.flag("--rslora"),
            base_model_name_or_path: self.model.clone(),
            ..c
        })
    }

    pub(super) fn check_adapter_flags(&self) -> Result<()> {
        if self.flag("--resume") && self.flag("--init-adapter") {
            return Err(error("--resume and --init-adapter are mutually exclusive"));
        }
        for anchor in ["--resume", "--init-adapter"] {
            if self.flag(anchor) {
                for flag in [
                    "--rank",
                    "--alpha",
                    "--targets",
                    "--layers",
                    "--seed",
                    "--rslora",
                ] {
                    if self.flag(flag) {
                        return Err(error(format_args!(
                            "{flag} cannot be combined with {anchor}"
                        )));
                    }
                }
                self.require_path(anchor)?;
            }
        }
        Ok(())
    }
}

fn is_switch(item: &str) -> bool {
    let flag = item.split_once('=').map_or(item, |(key, _)| key);
    takes_value(flag).is_some() || flag == "--cispo-eps-high"
}

fn takes_value(flag: &str) -> Option<bool> {
    match flag {
        "--loss"
        | "--gspo-eps-low"
        | "--gspo-eps-high"
        | "--kl-coef"
        | "--group-size"
        | "--updates-per-cohort"
        | "--max-group-attempts"
        | "--rollout-max-tokens"
        | "--rollout-temp"
        | "--rollout-seed"
        | "--overlong-buffer"
        | "--overlong-penalty"
        | "--component-weight"
        | PRM_ADAPTER
        | PRM_BETA
        | "--reward-cmd"
        | "--reward-arg"
        | "--reward-timeout-ms"
        | "--data"
        | "--out"
        | "--resume"
        | "--init-adapter"
        | "--steps"
        | "--save-every"
        | "--max-steps-this-run"
        | "--keep-last-checkpoints"
        | "--yield-on-file"
        | "--min-hold-secs"
        | "--telemetry-jsonl"
        | "--lr"
        | "--lr-schedule"
        | "--warmup-steps"
        | "--min-lr"
        | "--loraplus-lr-ratio"
        | "--rank"
        | "--alpha"
        | "--seed"
        | "--targets"
        | "--layers" => Some(true),
        "--allow-base-ref"
        | "--exact-rollouts"
        | "--save-trainer-state"
        | "--preflight-only"
        | "--skip-preflight"
        | "--cpu"
        | "--raw"
        | "--rslora"
        | "--help"
        | "-h" => Some(false),
        _ => None,
    }
}

fn missing(flag: &str) -> Error {
    if flag == PRM_ADAPTER {
        return PrimeError::AdapterDirectory.into();
    }
    if flag == PRM_BETA {
        return PrimeError::InvalidBeta.into();
    }
    if flag == "--telemetry-jsonl" {
        return error("--telemetry-jsonl requires a nonempty path");
    }
    error(format_args!("{flag} requires a value"))
}

fn nonnegative(flag: &str, value: &str) -> Result<f32> {
    value
        .parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map(normalize_zero)
        .ok_or_else(|| error(format_args!("{flag} must be finite and >= 0")))
}

fn normalize_zero(value: f32) -> f32 {
    if value == 0.0 || value.is_subnormal() {
        0.0
    } else {
        value
    }
}
