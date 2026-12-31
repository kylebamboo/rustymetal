//! Consumed-only `train_plan` schema inside `trainer_state.json` v1 and `checkpoint_id` binding
//! (`docs/FP_CONTRACT_LORA_RESUME.md` §1).

use crate::json::Json;
use crate::nn::{LlamaModel, TrainingCheckpointSchedule};
use crate::sha256::Sha256;
use crate::{Error, Result};

/// Exact CLI refusal suffix when `--checkpoint-layers` is passed on a legacy `--resume` checkpoint
/// whose `trainer_state.json` omits `train_plan`.
pub const ERR_RESUME_NEEDS_SAVED_PLAN: &str =
    "--checkpoint-layers requires a saved training plan on --resume";

/// Exact CLI refusal suffix when `--sac` is passed on a legacy `--resume` checkpoint
/// whose `trainer_state.json` omits `train_plan`.
pub const ERR_RESUME_SAC_NEEDS_SAVED_PLAN: &str =
    "--sac requires a saved SAC training plan on --resume";

/// Exact CLI refusal suffix when explicit CLI training settings conflict with `trainer_state.json`'s
/// saved `train_plan` / `batch` / `accum`.
pub const ERR_RESUME_PLAN_MISMATCH: &str =
    "CLI training settings do not match the saved training plan";

/// Consumed-only checkpointing schedule persisted under `trainer_state.json["train_plan"]`.
/// `batch` and `accum` remain top-level only (never duplicated inside `train_plan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SavedTrainPlan {
    Interval { checkpoint_every: usize },
    Mask { ckpt_mask: Vec<bool> },
    Sac,
}

impl SavedTrainPlan {
    pub fn from_schedule(schedule: TrainingCheckpointSchedule) -> Self {
        match schedule {
            TrainingCheckpointSchedule::Interval(checkpoint_every) => Self::Interval { checkpoint_every },
            TrainingCheckpointSchedule::Mask(ckpt_mask) => Self::Mask { ckpt_mask },
            TrainingCheckpointSchedule::Sac => Self::Sac,
        }
    }

    pub fn to_schedule(&self) -> TrainingCheckpointSchedule {
        match self {
            Self::Interval { checkpoint_every } => TrainingCheckpointSchedule::Interval(*checkpoint_every),
            Self::Mask { ckpt_mask } => TrainingCheckpointSchedule::Mask(ckpt_mask.clone()),
            Self::Sac => TrainingCheckpointSchedule::Sac,
        }
    }

    pub fn is_active(&self) -> bool {
        match self {
            Self::Interval { checkpoint_every } => *checkpoint_every > 0,
            Self::Mask { ckpt_mask } => ckpt_mask.iter().any(|&b| b),
            Self::Sac => true,
        }
    }

    pub fn mask_selected_count(&self) -> Option<usize> {
        match self {
            Self::Interval { .. } | Self::Sac => None,
            Self::Mask { ckpt_mask } => Some(ckpt_mask.iter().filter(|&&b| b).count()),
        }
    }

    pub fn checkpoint_every(&self) -> usize {
        match self {
            Self::Interval { checkpoint_every } => *checkpoint_every,
            Self::Mask { .. } | Self::Sac => 0,
        }
    }

    pub fn ckpt_mask(&self) -> Option<&[bool]> {
        match self {
            Self::Interval { .. } | Self::Sac => None,
            Self::Mask { ckpt_mask } => Some(ckpt_mask.as_slice()),
        }
    }

    /// Serialize with exact sorted keys `["checkpoint_every", "ckpt_mask", "ckpt_mode"]`.
    pub fn to_json_value(&self) -> Json {
        match self {
            Self::Interval { checkpoint_every } => Json::Object(vec![
                ("checkpoint_every".into(), Json::from_u64(*checkpoint_every as u64)),
                ("ckpt_mask".into(), Json::Null),
                ("ckpt_mode".into(), Json::String("interval".into())),
            ]),
            Self::Mask { ckpt_mask } => Json::Object(vec![
                ("checkpoint_every".into(), Json::Null),
                (
                    "ckpt_mask".into(),
                    Json::Array(ckpt_mask.iter().map(|&b| Json::Bool(b)).collect()),
                ),
                ("ckpt_mode".into(), Json::String("mask".into())),
            ]),
            Self::Sac => Json::Object(vec![
                ("checkpoint_every".into(), Json::Null),
                ("ckpt_mask".into(), Json::Null),
                ("ckpt_mode".into(), Json::String("sac".into())),
            ]),
        }
    }

    /// Strict RFC 8259 deserialization rejecting extra, missing, or type-mismatched fields.
    pub fn from_json(val: &Json) -> Result<Self> {
        const PLAN_KEYS: &[&str] = &["checkpoint_every", "ckpt_mask", "ckpt_mode"];
        let obj = val.as_object().ok_or_else(|| {
            Error::Format("trainer_state.json: field 'train_plan' must be a JSON object".into())
        })?;
        for (k, _) in obj {
            if !PLAN_KEYS.contains(&k.as_str()) {
                return Err(Error::Format(format!(
                    "trainer_state.json: unknown field 'train_plan.{k}'"
                )));
            }
        }
        for &req in PLAN_KEYS {
            if val.get(req).is_none() {
                return Err(Error::Format(format!(
                    "trainer_state.json: missing field 'train_plan.{req}'"
                )));
            }
        }
        let mode = val
            .get("ckpt_mode")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format("trainer_state.json: field 'train_plan.ckpt_mode' must be a string".into()))?;
        let ck_every = val.get("checkpoint_every").ok_or_else(|| {
            Error::Format("trainer_state.json: missing field 'train_plan.checkpoint_every'".into())
        })?;
        let ck_mask = val.get("ckpt_mask").ok_or_else(|| {
            Error::Format("trainer_state.json: missing field 'train_plan.ckpt_mask'".into())
        })?;
        match mode {
            "interval" => {
                if !ck_mask.is_null() {
                    return Err(Error::Format(
                        "trainer_state.json: train_plan.ckpt_mask must be null when ckpt_mode is \"interval\"".into(),
                    ));
                }
                let raw = ck_every.as_u64().ok_or_else(|| {
                    Error::Format(
                        "trainer_state.json: train_plan.checkpoint_every must be a non-negative integer when ckpt_mode is \"interval\"".into(),
                    )
                })?;
                let n = usize::try_from(raw).map_err(|_| {
                    Error::Format("trainer_state.json: train_plan.checkpoint_every overflows usize".into())
                })?;
                Ok(Self::Interval { checkpoint_every: n })
            }
            "mask" => {
                if !ck_every.is_null() {
                    return Err(Error::Format(
                        "trainer_state.json: train_plan.checkpoint_every must be null when ckpt_mode is \"mask\"".into(),
                    ));
                }
                let arr = ck_mask.as_array().ok_or_else(|| {
                    Error::Format(
                        "trainer_state.json: train_plan.ckpt_mask must be a non-empty boolean array when ckpt_mode is \"mask\"".into(),
                    )
                })?;
                if arr.is_empty() {
                    return Err(Error::Format(
                        "trainer_state.json: train_plan.ckpt_mask must not be empty".into(),
                    ));
                }
                let mut mask = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let b = item.as_bool().ok_or_else(|| {
                        Error::Format(format!(
                            "trainer_state.json: train_plan.ckpt_mask[{idx}] must be a boolean"
                        ))
                    })?;
                    mask.push(b);
                }
                Ok(Self::Mask { ckpt_mask: mask })
            }
            "sac" => {
                if !ck_every.is_null() {
                    return Err(Error::Format(
                        "trainer_state.json: train_plan.checkpoint_every must be null when ckpt_mode is \"sac\"".into(),
                    ));
                }
                if !ck_mask.is_null() {
                    return Err(Error::Format(
                        "trainer_state.json: train_plan.ckpt_mask must be null when ckpt_mode is \"sac\"".into(),
                    ));
                }
                Ok(Self::Sac)
            }
            other => Err(Error::Format(format!(
                "trainer_state.json: invalid train_plan.ckpt_mode {other:?} (expected \"interval\", \"mask\", or \"sac\")"
            ))),
        }
    }

    /// Append canonical `train_plan` bytes into `checkpoint_id` (`0` bytes when `None`).
    pub(super) fn update_checkpoint_id(plan: Option<&Self>, h: &mut Sha256) {
        let Some(plan) = plan else {
            return;
        };
        h.update_len_prefixed(b"train_plan");
        match plan {
            Self::Interval { checkpoint_every } => {
                h.update(&[0u8]);
                h.update_u64_le(*checkpoint_every as u64);
            }
            Self::Mask { ckpt_mask } => {
                h.update(&[1u8]);
                h.update_u64_le(ckpt_mask.len() as u64);
                for &b in ckpt_mask {
                    h.update(&[u8::from(b)]);
                }
            }
            Self::Sac => {
                h.update(&[2u8]);
            }
        }
    }

    /// Verify that `self` matches `model.(checkpoint_every, checkpoint_mask, sac_enabled)` and
    /// `L == num_layers` before touching `--out` during checkpoint save.
    pub fn validate_matches_model(&self, model: &LlamaModel) -> Result<()> {
        model.validate_checkpoint_schedule()?;
        let live = Self::from_schedule(model.training_checkpoint_schedule());
        if *self != live {
            return Err(Error::InvalidArgument(format!(
                "lora checkpoint: meta.train_plan ({self:?}) does not match live model schedule ({live:?})"
            )));
        }
        match self {
            Self::Interval { .. } => {}
            Self::Mask { ckpt_mask } => {
                if ckpt_mask.is_empty()
                    || ckpt_mask.len() != model.config.num_layers
                    || ckpt_mask.len() != model.layers.len()
                {
                    return Err(Error::InvalidArgument(format!(
                        "lora checkpoint: train_plan ckpt_mask length {} does not match model layer count {}",
                        ckpt_mask.len(),
                        model.config.num_layers
                    )));
                }
                model.check_selective_checkpoint_supported(None)?;
            }
            Self::Sac => {
                model.check_sac_supported(None)?;
            }
        }
        Ok(())
    }

    /// Install a pre-validated `SavedTrainPlan` into `model` infallibly.
    pub(super) fn install_validated_into(&self, model: &mut LlamaModel) {
        match self {
            Self::Interval { checkpoint_every } => {
                model.checkpoint_every = *checkpoint_every;
                model.checkpoint_mask = None;
                model.sac_enabled = false;
            }
            Self::Mask { ckpt_mask } => {
                model.checkpoint_every = 0;
                model.checkpoint_mask = Some(ckpt_mask.clone());
                model.sac_enabled = false;
            }
            Self::Sac => {
                model.checkpoint_every = 0;
                model.checkpoint_mask = None;
                model.sac_enabled = true;
            }
        }
    }
}
