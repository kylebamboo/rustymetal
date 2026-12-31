use super::{TrainerState, identity::compute_checkpoint_id, short16};
use crate::json::Json;
use crate::optim::{
    OptimizerKind, RIEMANNION_BETA, RIEMANNION_MATH_VERSION, RIEMANNION_NS_STEPS, RiemannionConfig,
};
use crate::sha256::Sha256;
use crate::{Error, Result};

const BETA_BITS: &str = "beta_bits";
const GRAD_CLIP_BITS: &str = "grad_clip_bits";
const LR_MULTS_BITS: &str = "lr_mults_bits";
const MATH_VERSION: &str = "math_version";
const NS_STEPS: &str = "ns_steps";
const WD_MULTS_BITS: &str = "wd_mults_bits";
const WEIGHT_DECAY_BITS: &str = "weight_decay_bits";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RiemannionState {
    pub math_version: usize,
    pub beta_bits: u32,
    pub weight_decay_bits: u32,
    pub ns_steps: usize,
    pub grad_clip_bits: Option<u32>,
    pub lr_mults_bits: Vec<u32>,
    pub wd_mults_bits: Vec<u32>,
}

pub(super) fn parse_bits_vec(val: &Json, key: &str, block: &str) -> Result<Vec<u32>> {
    let arr = val.get(key).and_then(Json::as_array).ok_or_else(|| {
        Error::Format(format!(
            "trainer_state.json: field '{block}.{key}' must be an array"
        ))
    })?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    Error::Format(format!(
                        "trainer_state.json: field '{block}.{key}' entries must be u32"
                    ))
                })
        })
        .collect()
}

fn bits_json(x: u32) -> Json {
    Json::from_u64(u64::from(x))
}

impl RiemannionState {
    pub(super) fn config(&self) -> RiemannionConfig {
        RiemannionConfig {
            weight_decay: f32::from_bits(self.weight_decay_bits),
            grad_clip: self.grad_clip_bits.map(f32::from_bits),
        }
    }

    pub(super) fn to_json(&self) -> Json {
        Json::Object(vec![
            (BETA_BITS.into(), bits_json(self.beta_bits)),
            (
                GRAD_CLIP_BITS.into(),
                self.grad_clip_bits.map_or(Json::Null, bits_json),
            ),
            (
                LR_MULTS_BITS.into(),
                Json::Array(self.lr_mults_bits.iter().copied().map(bits_json).collect()),
            ),
            (
                MATH_VERSION.into(),
                Json::from_u64(self.math_version as u64),
            ),
            (NS_STEPS.into(), Json::from_u64(self.ns_steps as u64)),
            (
                WD_MULTS_BITS.into(),
                Json::Array(self.wd_mults_bits.iter().copied().map(bits_json).collect()),
            ),
            (WEIGHT_DECAY_BITS.into(), bits_json(self.weight_decay_bits)),
        ])
    }

    pub(super) fn from_json(j: &Json) -> Result<Self> {
        const KEYS: &[&str] = &[
            BETA_BITS,
            GRAD_CLIP_BITS,
            LR_MULTS_BITS,
            MATH_VERSION,
            NS_STEPS,
            WD_MULTS_BITS,
            WEIGHT_DECAY_BITS,
        ];
        let object = j.as_object().ok_or_else(|| {
            Error::Format("trainer_state.json: riemannion must be an object".into())
        })?;
        for (key, _) in object {
            if !KEYS.contains(&key.as_str()) {
                return Err(Error::Format(format!(
                    "trainer_state.json: unknown field 'riemannion.{key}'"
                )));
            }
        }
        let req = |key| {
            j.get(key).ok_or_else(|| {
                Error::Format(format!(
                    "trainer_state.json: missing field 'riemannion.{key}'"
                ))
            })
        };
        let bits = |key| {
            req(key)?
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| {
                    Error::Format(format!(
                        "trainer_state.json: field 'riemannion.{key}' must be a u32"
                    ))
                })
        };
        let beta_bits = bits(BETA_BITS)?;
        if beta_bits != RIEMANNION_BETA.to_bits()
            || req(MATH_VERSION)?.as_u64() != Some(RIEMANNION_MATH_VERSION as u64)
            || req(NS_STEPS)?.as_u64() != Some(RIEMANNION_NS_STEPS as u64)
        {
            return Err(Error::Format(
                "trainer_state.json: unsupported riemannion math_version, beta_bits, or ns_steps"
                    .into(),
            ));
        }
        let s = Self {
            beta_bits,
            math_version: RIEMANNION_MATH_VERSION,
            ns_steps: RIEMANNION_NS_STEPS,
            weight_decay_bits: bits(WEIGHT_DECAY_BITS)?,
            grad_clip_bits: if req(GRAD_CLIP_BITS)?.is_null() {
                None
            } else {
                Some(bits(GRAD_CLIP_BITS)?)
            },
            lr_mults_bits: parse_bits_vec(j, LR_MULTS_BITS, "riemannion")?,
            wd_mults_bits: parse_bits_vec(j, WD_MULTS_BITS, "riemannion")?,
        };
        s.config().validate(0.0).map_err(|e| {
            Error::Format(format!(
                "trainer_state.json: invalid riemannion config: {e}"
            ))
        })?;
        if s.lr_mults_bits
            .iter()
            .chain(&s.wd_mults_bits)
            .any(|&b| b != 1.0f32.to_bits())
        {
            return Err(Error::Format(
                "trainer_state.json: riemannion multipliers must equal 1".into(),
            ));
        }
        Ok(s)
    }

    pub(super) fn bind(&self, h: &mut Sha256) {
        h.update_len_prefixed(b"optimizer_kind");
        h.update_len_prefixed(OptimizerKind::Riemannion.as_str().as_bytes());
        h.update_u64_le(self.math_version as u64);
        h.update_u32_le(self.beta_bits);
        h.update_u32_le(self.weight_decay_bits);
        h.update_u64_le(self.ns_steps as u64);
        h.update(&[u8::from(self.grad_clip_bits.is_some())]);
        if let Some(clip) = self.grad_clip_bits {
            h.update_u32_le(clip);
        }
        for mults in [&self.lr_mults_bits, &self.wd_mults_bits] {
            h.update_u64_le(mults.len() as u64);
            for &b in mults {
                h.update_u32_le(b);
            }
        }
    }
}

impl TrainerState {
    pub(super) fn payload_kind(&self) -> OptimizerKind {
        if self.riemannion.is_some() {
            OptimizerKind::Riemannion
        } else {
            OptimizerKind::AdamW
        }
    }

    pub(super) fn verify_optimizer_tag(&self, check_binding: bool) -> Result<()> {
        let payload_kind = self.payload_kind().as_str();
        if self.optimizer_kind == payload_kind {
            return Ok(());
        }
        if check_binding && let Some(message) = self.optimizer_tag_binding_error() {
            return Err(Error::Format(message));
        }
        Err(Error::Format(format!(
            "trainer_state.json: optimizer_kind {} does not match present optimizer block {payload_kind}",
            self.optimizer_kind
        )))
    }

    fn optimizer_tag_binding_error(&self) -> Option<String> {
        (self.optimizer_kind != self.payload_kind().as_str()
            && self.checkpoint_id == compute_checkpoint_id(self))
        .then(|| {
            format!(
                "trainer_state.json: checkpoint_id mismatch ({} != <declared optimizer_kind {}>)",
                short16(&self.checkpoint_id),
                self.optimizer_kind,
            )
        })
    }

    fn id_binding_error(&self) -> Option<String> {
        let expected = compute_checkpoint_id(self);
        (expected != self.checkpoint_id).then(|| {
            format!(
                "trainer_state.json: checkpoint_id mismatch ({} != {})",
                short16(&self.checkpoint_id),
                short16(&expected),
            )
        })
    }

    pub(super) fn validate_id(&self) -> Result<()> {
        self.id_binding_error()
            .map_or(Ok(()), |message| Err(Error::Format(message)))
    }
}

/// Binding-aware CLI peek preserving the existing EMA diagnostic for a corrupt EMA manifest.
pub(crate) fn peek_trainer_state_for_cli(
    cmd: &str,
    dir: &std::path::Path,
    allow_completed: bool,
    metadata_only: bool,
) -> Result<TrainerState> {
    use super::fs::{check_required_files, ensure_safe_existing_dir};
    use super::{ema_schema::is_ema_schema_error, read_trainer_state_unbound};
    use crate::lora::{EMA_STATE_FILE, err_resume_invalid_ema};
    ensure_safe_existing_dir(dir)?;
    let invalid_ema = || Error::InvalidArgument(format!("{cmd}: {}", err_resume_invalid_ema(dir)));
    let (state, _) = read_trainer_state_unbound(dir, allow_completed).map_err(|e| {
        if is_ema_schema_error(&e) {
            invalid_ema()
        } else {
            e
        }
    })?;
    let invalid_binding = |message| Error::InvalidArgument(format!("{cmd}: {message}"));
    if state.optimizer_kind != state.payload_kind().as_str() {
        if let Some(message) = state.optimizer_tag_binding_error() {
            return Err(invalid_binding(message));
        }
        state.verify_optimizer_tag(false)?;
    }
    if let Some(message) = state.id_binding_error() {
        if state.ema.is_none() && dir.join(EMA_STATE_FILE).symlink_metadata().is_ok() {
            return Err(invalid_ema());
        }
        return Err(invalid_binding(message));
    }
    if !metadata_only {
        check_required_files(dir)?;
    }
    Ok(state)
}
