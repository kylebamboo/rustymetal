//! Optional v1 manifest record for Exact preference training.

mod rollout;
pub use rollout::{RolloutSchedule, VfdpoRolloutSpec, check_vfdpo_adapter_config, read_vfdpo_adapter_config};

use crate::json::Json;
use crate::sha256::Sha256;
use crate::{Error, Result};

const KIND: &str = "kind";
const BETA_BITS: &str = "beta_bits";
const GAMMA_BITS: &str = "gamma_bits";
const LABEL_SMOOTHING_BITS: &str = "label_smoothing_bits";
const CDPO: &str = "cdpo";
const VFDPO: &str = "vfdpo";
const REFERENCE: &str = "ref";
const INIT_ADAPTER_SHA256: &str = "init_adapter_sha256";
const WEIGHTS_SHA256: &str = "weights_sha256";
pub(crate) const APO_DOWN: &str = "apo-down";
pub(crate) const TOKEN_WEIGHTED: &str = "token-weighted";
pub(super) const PREFERENCE_OBJECTIVE: &str = "preference_objective";

pub const ERR_PREFERENCE_OBJECTIVE_MISMATCH: &str =
    "dpo-train: preference objective does not match the saved training state";
pub const ERR_LORA_PREFERENCE_RESUME: &str =
    "lora-train: --resume does not support checkpoints with a preference_objective";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreferenceReferenceKind {
    BaseLive,
    BaseCache,
    InitCache,
}

impl PreferenceReferenceKind {
    pub(crate) fn uses_cache(self) -> bool {
        self != Self::BaseLive
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BaseLive => "base-live",
            Self::BaseCache => "base-cache",
            Self::InitCache => "init-cache",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreferenceObjective {
    ApoDown {
        beta_bits: u32,
        reference: PreferenceReferenceKind,
        init_adapter_sha256: String,
    },
    Cdpo {
        beta_bits: u32,
        label_smoothing_bits: u32,
        reference: PreferenceReferenceKind,
        init_adapter_sha256: String,
    },
    Vfdpo {
        beta_bits: u32,
        label_smoothing_bits: u32,
        init_adapter_sha256: String,
        rollout: VfdpoRolloutSpec,
    },
    TokenWeighted {
        beta_bits: u32,
        gamma_bits: u32,
        weights_sha256: String,
    },
}

fn invalid() -> Error {
    Error::Format("trainer_state.json: invalid preference_objective".into())
}

pub(super) fn is_schema_error(err: &Error) -> bool {
    matches!(err, Error::Format(message) if message == "trainer_state.json: invalid preference_objective")
}

fn exact_keys(value: &Json, keys: &[&str]) -> bool {
    value.as_object().is_some_and(|entries| {
        entries.len() == keys.len()
            && keys
                .iter()
                .all(|key| entries.iter().filter(|(k, _)| k == key).count() == 1)
    })
}

fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl PreferenceObjective {
    pub fn reference_kind(&self) -> Option<PreferenceReferenceKind> {
        match self {
            Self::ApoDown { reference, .. } | Self::Cdpo { reference, .. } => Some(*reference),
            Self::Vfdpo { .. } => Some(PreferenceReferenceKind::BaseCache),
            Self::TokenWeighted { .. } => None,
        }
    }

    pub fn beta_bits(&self) -> u32 {
        match *self {
            Self::ApoDown { beta_bits, .. } | Self::TokenWeighted { beta_bits, .. }
            | Self::Cdpo { beta_bits, .. } | Self::Vfdpo { beta_bits, .. } => beta_bits,
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        let beta = f32::from_bits(self.beta_bits());
        let valid = beta.is_normal()
            && beta > 0.0
            && match self {
                Self::ApoDown {
                    reference,
                    init_adapter_sha256,
                    ..
                } => valid_reference(*reference, init_adapter_sha256),
                Self::Cdpo { label_smoothing_bits, reference, init_adapter_sha256, .. } =>
                    valid_smoothing(*label_smoothing_bits) && valid_reference(*reference, init_adapter_sha256),
                Self::Vfdpo { label_smoothing_bits, init_adapter_sha256, rollout, .. } =>
                    valid_smoothing(*label_smoothing_bits)
                        && valid_reference(PreferenceReferenceKind::BaseCache, init_adapter_sha256)
                        && rollout.validate().is_ok(),
                Self::TokenWeighted {
                    gamma_bits,
                    weights_sha256,
                    ..
                } => {
                    let gamma = f32::from_bits(*gamma_bits);
                    (*gamma_bits == 0 || (gamma.is_normal() && gamma > 0.0))
                        && is_digest(weights_sha256)
                }
            };
        if valid { Ok(()) } else { Err(invalid()) }
    }

    pub(super) fn from_json(value: &Json) -> Result<Self> {
        let string = |key| value.get(key).and_then(Json::as_str).ok_or_else(invalid);
        let bits = |key: &str| {
            value
                .get(key)
                .and_then(Json::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(invalid)
        };
        let beta_bits = bits(BETA_BITS)?;
        let parsed = match string(KIND)? {
            APO_DOWN if exact_keys(value, &[KIND, BETA_BITS, REFERENCE]) => {
                let (reference, init_adapter_sha256) = parse_reference(value)?;
                Self::ApoDown { beta_bits, reference, init_adapter_sha256 }
            }
            CDPO if exact_keys(value, &[KIND, BETA_BITS, LABEL_SMOOTHING_BITS, REFERENCE]) => {
                let (reference, init_adapter_sha256) = parse_reference(value)?;
                Self::Cdpo { beta_bits, label_smoothing_bits: bits(LABEL_SMOOTHING_BITS)?, reference, init_adapter_sha256 }
            }
            VFDPO => {
                let (reference, init_adapter_sha256) = parse_reference(value)?;
                if reference == PreferenceReferenceKind::InitCache {
                    return Err(Error::Format("trainer_state.json: VfDPO requires a detached base reference".into()));
                }
                if reference != PreferenceReferenceKind::BaseCache {
                    return Err(invalid());
                }
                Self::Vfdpo {
                    beta_bits, label_smoothing_bits: bits(LABEL_SMOOTHING_BITS)?,
                    init_adapter_sha256, rollout: VfdpoRolloutSpec::from_json(value, bits)?,
                }
            }
            TOKEN_WEIGHTED if exact_keys(value, &[KIND, BETA_BITS, GAMMA_BITS, WEIGHTS_SHA256]) => {
                Self::TokenWeighted {
                    beta_bits,
                    gamma_bits: bits(GAMMA_BITS)?,
                    weights_sha256: string(WEIGHTS_SHA256)?.to_string(),
                }
            }
            _ => return Err(invalid()),
        };
        parsed.validate()?;
        Ok(parsed)
    }

    pub(super) fn to_json(&self) -> Json {
        let mut fields = vec![(
            BETA_BITS.into(),
            Json::from_u64(u64::from(self.beta_bits())),
        )];
        match self {
            Self::ApoDown {
                reference,
                init_adapter_sha256,
                ..
            } => {
                fields.push((KIND.into(), Json::String(APO_DOWN.into())));
                fields.push(reference_json(*reference, init_adapter_sha256));
            }
            Self::Cdpo { label_smoothing_bits, reference, init_adapter_sha256, .. } => {
                add_smoothed_fields(&mut fields, CDPO, *label_smoothing_bits, *reference, init_adapter_sha256);
            }
            Self::Vfdpo { label_smoothing_bits, init_adapter_sha256, rollout, .. } => {
                add_smoothed_fields(&mut fields, VFDPO, *label_smoothing_bits, PreferenceReferenceKind::BaseCache, init_adapter_sha256);
                rollout.add_json_fields(&mut fields);
                fields.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            }
            Self::TokenWeighted {
                gamma_bits,
                weights_sha256,
                ..
            } => {
                fields.push((GAMMA_BITS.into(), Json::from_u64(u64::from(*gamma_bits))));
                fields.push((KIND.into(), Json::String(TOKEN_WEIGHTED.into())));
                fields.push((WEIGHTS_SHA256.into(), Json::String(weights_sha256.clone())));
            }
        }
        Json::Object(fields)
    }

    /// Append the preference extension, with zero bytes when it is absent.
    pub(super) fn update_checkpoint_id(objective: Option<&Self>, hash: &mut Sha256) {
        if let Some(objective) = objective {
            objective.bind(hash);
        }
    }

    pub(super) fn bind(&self, h: &mut Sha256) {
        h.update_len_prefixed(PREFERENCE_OBJECTIVE.as_bytes());
        match self {
            Self::ApoDown {
                beta_bits,
                reference,
                init_adapter_sha256,
            } => {
                h.update_len_prefixed(APO_DOWN.as_bytes());
                h.update_u32_le(*beta_bits);
                h.update_len_prefixed(reference.as_str().as_bytes());
                h.update_len_prefixed(init_adapter_sha256.as_bytes());
            }
            Self::Cdpo { beta_bits, label_smoothing_bits, reference, init_adapter_sha256 } => {
                bind_smoothed(h, 2, *beta_bits, *label_smoothing_bits, *reference, init_adapter_sha256);
            }
            Self::Vfdpo { beta_bits, label_smoothing_bits, init_adapter_sha256, rollout } => {
                bind_smoothed(h, 3, *beta_bits, *label_smoothing_bits, PreferenceReferenceKind::BaseCache, init_adapter_sha256);
                rollout.bind(h);
            }
            Self::TokenWeighted {
                beta_bits,
                gamma_bits,
                weights_sha256,
            } => {
                h.update_len_prefixed(TOKEN_WEIGHTED.as_bytes());
                h.update_u32_le(*beta_bits);
                h.update_u32_le(*gamma_bits);
                h.update_len_prefixed(weights_sha256.as_bytes());
            }
        }
    }
}

fn valid_reference(kind: PreferenceReferenceKind, digest: &str) -> bool {
    match kind {
        PreferenceReferenceKind::BaseLive => digest == "none",
        PreferenceReferenceKind::BaseCache => digest == "none" || is_digest(digest),
        PreferenceReferenceKind::InitCache => is_digest(digest),
    }
}

fn valid_smoothing(bits: u32) -> bool {
    let value = f32::from_bits(bits);
    bits == 0 || (value.is_normal() && value > 0.0 && value < 0.5)
}

fn parse_reference(value: &Json) -> Result<(PreferenceReferenceKind, String)> {
    let reference = value.get(REFERENCE).filter(|r| exact_keys(r, &[KIND, INIT_ADAPTER_SHA256]))
        .ok_or_else(invalid)?;
    let spelling = reference.get(KIND).and_then(Json::as_str).ok_or_else(invalid)?;
    let kind = [PreferenceReferenceKind::BaseLive, PreferenceReferenceKind::BaseCache, PreferenceReferenceKind::InitCache]
        .into_iter().find(|r| r.as_str() == spelling).ok_or_else(invalid)?;
    let digest = reference.get(INIT_ADAPTER_SHA256).and_then(Json::as_str).ok_or_else(invalid)?;
    Ok((kind, digest.to_owned()))
}

fn reference_json(kind: PreferenceReferenceKind, digest: &str) -> (String, Json) {
    (REFERENCE.into(), Json::Object(vec![
        (INIT_ADAPTER_SHA256.into(), Json::String(digest.into())),
        (KIND.into(), Json::String(kind.as_str().into())),
    ]))
}

fn add_smoothed_fields(
    fields: &mut Vec<(String, Json)>,
    kind: &str,
    smoothing: u32,
    reference: PreferenceReferenceKind,
    digest: &str,
) {
    fields.extend([
        (KIND.into(), Json::String(kind.into())),
        (LABEL_SMOOTHING_BITS.into(), Json::from_u64(u64::from(smoothing))),
        reference_json(reference, digest),
    ]);
}

fn bind_smoothed(
    hash: &mut Sha256, tag: u8, beta: u32, smoothing: u32,
    reference: PreferenceReferenceKind, digest: &str,
) {
    hash.update(&[tag]);
    hash.update_u32_le(beta);
    hash.update_u32_le(smoothing);
    hash.update_len_prefixed(reference.as_str().as_bytes());
    hash.update_len_prefixed(digest.as_bytes());
}

pub(super) fn unsupported_rollout() -> Error {
    Error::InvalidArgument("dpo-train: unsupported vfDPO rollout configuration".into())
}

pub(super) fn check_vfdpo_steps(steps: usize) -> Result<()> {
    if steps == 0 || u32::try_from(steps).is_err() {
        return Err(Error::InvalidArgument("dpo-train: --loss vfdpo requires --steps in 1..=4294967295".into()));
    }
    Ok(())
}
