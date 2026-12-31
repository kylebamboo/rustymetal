//! Strict optional GS-CISPO record and its v1 identity contribution.

mod prime;
pub use prime::PrmIdentity;

use super::{RolloutSchedule, TrainerState};
use crate::dpo::rl::{RlConfig, RlLossKind};
use crate::json::Json;
use crate::sha256::Sha256;
use crate::{Error, Result};

pub const ERR_RL_OBJECTIVE_MISMATCH: &str = "RL objective does not match the saved training state";
pub const ERR_RL_COHORT: &str = "GS-CISPO requires whole rollout-cohort checkpoints";
pub(super) const RL_OBJECTIVE: &str = "rl_objective";

/// Canonical replay settings and the digest of the literal reward argv.
#[derive(Clone, Debug, PartialEq)]
pub struct RlObjective {
    config: RlConfig,
    argv_sha256: String,
    prm: Option<PrmIdentity>,
}

// Construction permits only finite canonical floats, so equality is reflexive and bit-exact.
impl Eq for RlObjective {}

impl RlObjective {
    pub fn new(config: RlConfig, argv_sha256: String) -> Result<Self> {
        let record = Self {
            config,
            argv_sha256,
            prm: None,
        };
        record.validate()?;
        Ok(record)
    }

    pub fn config(&self) -> &RlConfig {
        &self.config
    }

    pub fn argv_sha256(&self) -> &str {
        &self.argv_sha256
    }

    pub fn prm(&self) -> Option<&PrmIdentity> {
        self.prm.as_ref()
    }

    pub fn with_prm(mut self, prm: Option<PrmIdentity>) -> Self {
        self.prm = prm;
        self
    }

    fn validate(&self) -> Result<()> {
        self.config.validate()?;
        let bits = self.float_params();
        if bits
            .into_iter()
            .chain(self.config.component_weights.values().copied())
            .any(|value| value == 0.0 && value.to_bits() != 0 || value.is_subnormal())
            || self.argv_sha256.len() != 64
            || !self
                .argv_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn float_params(&self) -> [f32; 4] {
        let c = &self.config;
        [
            c.gspo_eps_low,
            c.gspo_eps_high,
            c.beta_kl,
            c.overlong_penalty,
        ]
    }

    fn reward_mode(&self) -> &'static str {
        if self.config.component_weights.is_empty() {
            "scalar"
        } else {
            "components"
        }
    }

    pub(super) fn to_json(&self) -> Json {
        let c = &self.config;
        let s = |value: &str| Json::String(value.into());
        let u = |value: u32| Json::from_u64(u64::from(value));
        let f = |value: f32| u(value.to_bits());
        let fields = [
            ("kind", s("gs-cispo")),
            ("gspo_eps_low_bits", f(c.gspo_eps_low)),
            ("gspo_eps_high_bits", f(c.gspo_eps_high)),
            ("beta_kl_bits", f(c.beta_kl)),
            ("group_size", u(c.group_size)),
            ("updates_per_cohort", u(c.updates_per_cohort)),
            ("max_group_attempts", u(c.max_group_attempts)),
            ("rollout_max_tokens", u(c.rollout_max_tokens)),
            ("rollout_temp_bits", f(c.rollout_temp)),
            ("schedule", s(c.schedule.as_str())),
            (
                "stop_ids",
                Json::Array(c.stop_ids.iter().map(|&id| u(id)).collect()),
            ),
            ("rng_version", u(1)),
            ("rollout_seed", Json::from_u64(c.rollout_seed)),
            ("overlong_buffer", u(c.overlong_buffer)),
            ("overlong_penalty_bits", f(c.overlong_penalty)),
            ("reward_mode", s(self.reward_mode())),
            (
                "component_weights",
                Json::Object(
                    c.component_weights
                        .iter()
                        .map(|(key, &weight)| (key.clone(), f(weight)))
                        .collect(),
                ),
            ),
            ("reward_argv_sha256", s(&self.argv_sha256)),
        ];
        let mut fields: Vec<_> = fields
            .into_iter()
            .map(|(key, value)| (key.into(), value))
            .collect();
        if let Some(id) = &c.fast_schedule_id {
            fields.push(("fast_schedule_id".into(), s(id)));
        }
        if let Some(prm) = &self.prm {
            fields.push((prime::PRM_KEY.into(), prm.to_json()));
        }
        Json::Object(fields)
    }

    pub(super) fn from_json(value: &Json) -> Result<Self> {
        let object = value.as_object().ok_or_else(invalid)?;
        let as_u32 = |value: &Json| {
            value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(invalid)
        };
        let field = |key| value.get(key).ok_or_else(invalid);
        let s = |key| field(key)?.as_str().ok_or_else(invalid);
        let u = |key| as_u32(field(key)?);
        let f = |key| Ok::<_, Error>(f32::from_bits(u(key)?));
        if s("kind")? != "gs-cispo" || u("rng_version")? != 1 {
            return Err(invalid());
        }
        let schedule = [RolloutSchedule::Exact, RolloutSchedule::Fast]
            .into_iter()
            .find(|schedule| {
                value.get("schedule").and_then(Json::as_str) == Some(schedule.as_str())
            })
            .ok_or_else(invalid)?;
        let fast_schedule_id = if schedule == RolloutSchedule::Fast {
            Some(s("fast_schedule_id")?.to_owned())
        } else {
            None
        };
        let weights = field("component_weights")?
            .as_object()
            .ok_or_else(invalid)?;
        if weights.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(invalid());
        }
        let config = RlConfig {
            kind: RlLossKind::GsCispo,
            gspo_eps_low: f("gspo_eps_low_bits")?,
            gspo_eps_high: f("gspo_eps_high_bits")?,
            beta_kl: f("beta_kl_bits")?,
            group_size: u("group_size")?,
            updates_per_cohort: u("updates_per_cohort")?,
            max_group_attempts: u("max_group_attempts")?,
            rollout_max_tokens: u("rollout_max_tokens")?,
            rollout_temp: f("rollout_temp_bits")?,
            schedule,
            fast_schedule_id,
            stop_ids: field("stop_ids")?
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .map(as_u32)
                .collect::<Result<_>>()?,
            rollout_seed: field("rollout_seed")?.as_u64().ok_or_else(invalid)?,
            overlong_buffer: u("overlong_buffer")?,
            overlong_penalty: f("overlong_penalty_bits")?,
            component_weights: weights
                .iter()
                .map(|(key, weight)| Ok((key.clone(), f32::from_bits(as_u32(weight)?))))
                .collect::<Result<_>>()?,
        };
        let record = Self::new(config, s("reward_argv_sha256")?.into()).map_err(|_| invalid())?;
        let prm = value.get(prime::PRM_KEY).map(PrmIdentity::from_json).transpose()?;
        if object.len() != 18 + usize::from(schedule == RolloutSchedule::Fast) + usize::from(prm.is_some())
            || s("reward_mode")? != record.reward_mode()
        {
            return Err(invalid());
        }
        Ok(record.with_prm(prm))
    }

    pub(super) fn bind(&self, h: &mut Sha256) {
        let c = &self.config;
        h.update_len_prefixed(RL_OBJECTIVE.as_bytes());
        h.update_len_prefixed(b"gs-cispo");
        for value in [c.gspo_eps_low, c.gspo_eps_high, c.beta_kl] {
            h.update_u32_le(value.to_bits());
        }
        for value in [
            c.group_size,
            c.updates_per_cohort,
            c.max_group_attempts,
            c.rollout_max_tokens,
            c.rollout_temp.to_bits(),
        ] {
            h.update_u32_le(value);
        }
        h.update_len_prefixed(c.schedule.as_str().as_bytes());
        h.update_len_prefixed(c.fast_schedule_id.as_deref().unwrap_or("").as_bytes());
        h.update_u64_le(c.stop_ids.len() as u64);
        for &id in &c.stop_ids {
            h.update_u32_le(id);
        }
        h.update_u32_le(1);
        h.update_u64_le(c.rollout_seed);
        h.update_u32_le(c.overlong_buffer);
        h.update_u32_le(c.overlong_penalty.to_bits());
        h.update_len_prefixed(self.reward_mode().as_bytes());
        h.update_u64_le(c.component_weights.len() as u64);
        for (key, &weight) in &c.component_weights {
            h.update_len_prefixed(key.as_bytes());
            h.update_u32_le(weight.to_bits());
        }
        h.update_len_prefixed(self.argv_sha256.as_bytes());
        if let Some(prm) = &self.prm {
            prm.bind(h);
        }
    }

    pub(crate) fn check_cursor(&self, steps: u32, total: usize, cursor: usize) -> Result<()> {
        let u = self.config.updates_per_cohort;
        let cohorts = (steps / u) as usize;
        let maximum = cohorts.checked_mul(self.config.max_group_attempts as usize);
        if !steps.is_multiple_of(u)
            || !total.is_multiple_of(u as usize)
            || u32::try_from(total).is_err()
            || cursor < cohorts
            || maximum.is_none_or(|max| cursor > max)
        {
            return Err(Error::InvalidArgument(format!("rl-train: {ERR_RL_COHORT}")));
        }
        Ok(())
    }
}

pub(super) fn check_state(state: &TrainerState) -> Result<()> {
    let Some(record) = &state.rl_objective else {
        return Ok(());
    };
    if state.preference_objective.is_some()
        || state.ema.is_some()
        || state.nb_lora.is_some()
        || state.peft_type != "LORA"
        || state.peft_experts
        || state.riemannion.is_some()
        || state.adamw.is_none()
        || state.batch != 1
        || state.accum != 1
        || state.train_plan.is_some()
        || state.completed_steps != state.dropout_step
        || state.epoch != state.next_example_idx / state.dataset_len
    {
        return Err(invalid());
    }
    record.check_cursor(
        state.completed_steps,
        state.lr_schedule.total_steps,
        state.next_example_idx,
    )
}

fn invalid() -> Error {
    Error::Format("trainer_state.json: invalid rl_objective".into())
}

#[test]
fn rl_objective_codec_binds_each_field() -> Result<()> {
    let record = RlObjective::new(RlConfig::default(), "a".repeat(64))?;
    let value = record.to_json();
    let mut expected = Sha256::new();
    record.bind(&mut expected);
    let expected = expected.finalize_hex();
    assert_eq!(RlObjective::from_json(&value)?, record);
    let fields = value.as_object().ok_or_else(invalid)?;
    for (i, (key, value)) in fields.iter().enumerate() {
        let mut missing = fields.to_vec();
        missing.remove(i);
        assert!(
            RlObjective::from_json(&Json::Object(missing)).is_err(),
            "{key}"
        );
        let mut mixed = fields.to_vec();
        mixed[i].1 = Json::Null;
        assert!(
            RlObjective::from_json(&Json::Object(mixed)).is_err(),
            "{key}"
        );
        let mut altered = fields.to_vec();
        altered[i].1 = match value {
            Json::Number(number) => Json::from_u64(number.as_u64().ok_or_else(invalid)? ^ 1),
            Json::String(_) if key == "reward_argv_sha256" => Json::String("b".repeat(64)),
            Json::String(_) => Json::String("unknown".into()),
            Json::Array(_) => Json::Array(vec![Json::from_u64(1)]),
            Json::Object(_) => Json::Object(vec![("x".into(), Json::from_u64(1))]),
            _ => return Err(invalid()),
        };
        if let Ok(valid) = RlObjective::from_json(&Json::Object(altered)) {
            let mut hash = Sha256::new();
            valid.bind(&mut hash);
            assert_ne!(hash.finalize_hex(), expected, "{key}");
        }
    }
    Ok(())
}
