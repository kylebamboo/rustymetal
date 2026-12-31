use super::{ERR_PREFERENCE_OBJECTIVE_MISMATCH, exact_keys, invalid};
use super::super::fs::{MAX_JSON_BYTES, ensure_safe_existing_dir, read_capped_regular_file};
use crate::json::{self, Json};
use crate::lora::{CONFIG_FILE, LoraConfig, Targets};
use std::path::Path;
use crate::sha256::Sha256;
use crate::{Device, Error, Result, T1Thresholds, active_t1_thresholds};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RolloutSchedule {
    Exact,
    Fast,
}

impl RolloutSchedule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact-cacheless-prefix-v1",
            Self::Fast => "fast-native-kv-v1",
        }
    }
}

/// Canonical online VfDPO parameters shared by a live trainer and its saved manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VfdpoRolloutSpec {
    pub alpha_bits: u32,
    pub per_step: u32,
    pub max_tokens: u32,
    pub temp_bits: u32,
    pub schedule: RolloutSchedule,
    pub stop_ids: Vec<u32>,
    pub seed: u64,
    pub fast_schedule_id: Option<String>,
}

const RNG_VERSION: u32 = 1;
const FAST_ID: &str = "fast_schedule_id";
const KEYS: &[&str] = &[
    "alpha_bits",
    "beta_bits",
    "kind",
    "label_smoothing_bits",
    "max_tokens",
    "per_step",
    "ref",
    "rng_version",
    "schedule",
    "seed",
    "stop_ids",
    "temp_bits",
];

impl VfdpoRolloutSpec {
    pub fn alpha(&self) -> f32 {
        f32::from_bits(self.alpha_bits)
    }

    pub fn temperature(&self) -> f32 {
        f32::from_bits(self.temp_bits)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        for (valid, diagnostic) in [
            (
                self.alpha().is_normal() && self.alpha() > 0.0,
                "--vfdpo-alpha must be finite and > 0 after F32 conversion and denormal flushing",
            ),
            (
                (1..=2).contains(&self.per_step),
                "--rollouts-per-step must be 1 or 2",
            ),
            (
                self.max_tokens > 0,
                "--rollout-max-tokens must be an integer in 1..=4294967295",
            ),
            (
                self.temperature().is_normal() && self.temperature() > 0.0,
                "--rollout-temp must be a positive normal finite F32",
            ),
        ] {
            if !valid {
                return Err(Error::InvalidArgument(format!("dpo-train: {diagnostic}")));
            }
        }
        let schedule_valid = match self.schedule {
            RolloutSchedule::Exact => self.fast_schedule_id.is_none(),
            RolloutSchedule::Fast => self
                .fast_schedule_id
                .as_ref()
                .is_some_and(|s| !s.is_empty()),
        };
        if !schedule_valid || !self.stop_ids.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(invalid());
        }
        Ok(())
    }

    /// Return the current macOS GPU build, hardware and threshold identity for a Fast rollout.
    pub fn current_fast_schedule_id(device: Device) -> Option<String> {
        live_fast_schedule(device).map(|(id, _)| id)
    }

    pub(crate) fn checked_fast_thresholds(&self, device: Device) -> Result<Option<T1Thresholds>> {
        if self.schedule == RolloutSchedule::Exact {
            return Ok(None);
        }
        live_fast_schedule(device)
            .filter(|(id, _)| self.fast_schedule_id.as_ref() == Some(id))
            .map(|(_, thresholds)| Some(thresholds))
            .ok_or_else(|| Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()))
    }

    pub(super) fn from_json(value: &Json, bits: impl Fn(&str) -> Result<u32>) -> Result<Self> {
        let schedule = [RolloutSchedule::Exact, RolloutSchedule::Fast]
            .into_iter()
            .find(|s| value.get("schedule").and_then(Json::as_str) == Some(s.as_str()))
            .ok_or_else(invalid)?;
        let mut keys = KEYS.to_vec();
        let fast_schedule_id = if schedule == RolloutSchedule::Fast {
            keys.push(FAST_ID);
            Some(
                value
                    .get(FAST_ID)
                    .and_then(Json::as_str)
                    .ok_or_else(invalid)?
                    .into(),
            )
        } else {
            None
        };
        if !exact_keys(value, &keys) || bits("rng_version")? != RNG_VERSION {
            return Err(invalid());
        }
        let stop_ids = value
            .get("stop_ids")
            .and_then(Json::as_array)
            .ok_or_else(invalid)?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(invalid)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            alpha_bits: bits("alpha_bits")?,
            per_step: bits("per_step")?,
            max_tokens: bits("max_tokens")?,
            temp_bits: bits("temp_bits")?,
            schedule,
            stop_ids,
            seed: value
                .get("seed")
                .and_then(Json::as_u64)
                .ok_or_else(invalid)?,
            fast_schedule_id,
        })
    }

    pub(super) fn add_json_fields(&self, fields: &mut Vec<(String, Json)>) {
        fields.extend([
            (
                "alpha_bits".into(),
                Json::from_u64(u64::from(self.alpha_bits)),
            ),
            (
                "max_tokens".into(),
                Json::from_u64(u64::from(self.max_tokens)),
            ),
            ("per_step".into(), Json::from_u64(u64::from(self.per_step))),
            ("rng_version".into(), Json::from_u64(u64::from(RNG_VERSION))),
            (
                "schedule".into(),
                Json::String(self.schedule.as_str().into()),
            ),
            ("seed".into(), Json::from_u64(self.seed)),
            (
                "stop_ids".into(),
                Json::Array(
                    self.stop_ids
                        .iter()
                        .map(|&id| Json::from_u64(u64::from(id)))
                        .collect(),
                ),
            ),
            (
                "temp_bits".into(),
                Json::from_u64(u64::from(self.temp_bits)),
            ),
        ]);
        if let Some(id) = &self.fast_schedule_id {
            fields.push((FAST_ID.into(), Json::String(id.clone())));
        }
    }

    pub(super) fn bind(&self, hash: &mut Sha256) {
        for value in [
            self.alpha_bits,
            self.per_step,
            self.max_tokens,
            self.temp_bits,
        ] {
            hash.update_u32_le(value);
        }
        hash.update_len_prefixed(self.schedule.as_str().as_bytes());
        hash.update_u64_le(self.stop_ids.len() as u64);
        for &id in &self.stop_ids {
            hash.update_u32_le(id);
        }
        hash.update_u32_le(RNG_VERSION);
        hash.update_u64_le(self.seed);
        if let Some(id) = &self.fast_schedule_id {
            hash.update_len_prefixed(id.as_bytes());
        }
    }
}

fn live_fast_schedule(device: Device) -> Option<(String, T1Thresholds)> {
    if !cfg!(target_os = "macos") || device != Device::Gpu {
        return None;
    }
    let facts = crate::preflight::probe_gpu_identity_facts();
    if matches!(facts.gpu.as_str(), "" | "unavailable") {
        return None;
    }
    let identity = crate::preflight::autotune::CheckpointProfileIdentity::current(&facts);
    let thresholds = active_t1_thresholds();
    let id = format!(
        "metal|{}|{}|{:016x}|Fast/Flash/Fast/native-default/no-m5-tensor-v1",
        identity.gpu_device_signature, identity.rustymetal_git_sha, thresholds.pack()
    );
    Some((id, thresholds))
}

/// Inspect PEFT configuration before mapping a VfDPO base or adapter.
pub fn check_vfdpo_adapter_config(dir: &Path) -> Result<()> {
    read_vfdpo_adapter_config(dir).map(|_| ())
}

/// Inspect the plain PEFT configuration without loading its factors.
pub fn read_vfdpo_adapter_config(dir: &Path) -> Result<LoraConfig> {
    ensure_safe_existing_dir(dir)?;
    let bytes = read_capped_regular_file(&dir.join(CONFIG_FILE), MAX_JSON_BYTES)?;
    let config = json::parse_bytes(&bytes)?;
    let unsupported = super::unsupported_rollout;
    let lora = LoraConfig::from_json(&config).map_err(|_| unsupported())?;
    if lora.use_dora || lora.dora_skip_normed || !lora.modules_to_save.is_empty()
        || lora.routed_experts.is_some()
        || matches!(&lora.target_modules, Targets::Modules(targets) if targets.iter().any(|t| t.to_ascii_lowercase().contains("expert")))
    {
        return Err(unsupported());
    }
    Ok(lora)
}
