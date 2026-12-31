//! Optional v1 PRIME identity nested under the RL objective.

use super::{Json, Result, Sha256, invalid};

pub(super) const PRM_KEY: &str = "prm";
const SCORE_CONTRACT_KEY: &str = "score_contract";
const BETA_BITS_KEY: &str = "beta_bits";
const ADAPTER_CONFIG_KEY: &str = "adapter_config_sha256";
const ADAPTER_MODEL_KEY: &str = "adapter_model_sha256";
const SCORE_CONTRACT: &str = "prime-token-v1";

/// Content identity of the frozen PRIME adapter and the exact reward scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrmIdentity {
    config_sha256: String,
    model_sha256: String,
    beta_bits: u32,
}

impl PrmIdentity {
    pub(crate) fn new(config_sha256: String, model_sha256: String, beta: f32) -> Result<Self> {
        let digest = |value: &str| {
            value.len() == 64
                && value
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        };
        if !digest(&config_sha256) || !digest(&model_sha256) || !beta.is_normal() || beta <= 0.0 {
            return Err(invalid());
        }
        Ok(Self {
            config_sha256,
            model_sha256,
            beta_bits: beta.to_bits(),
        })
    }

    pub fn beta(&self) -> f32 {
        f32::from_bits(self.beta_bits)
    }

    pub(super) fn from_json(value: &Json) -> Result<Self> {
        let fields = value.as_object().ok_or_else(invalid)?;
        let string = |key| value.get(key).and_then(Json::as_str).ok_or_else(invalid);
        if fields.len() != 4 || string(SCORE_CONTRACT_KEY)? != SCORE_CONTRACT {
            return Err(invalid());
        }
        let beta_bits = value
            .get(BETA_BITS_KEY)
            .and_then(Json::as_u64)
            .and_then(|bits| u32::try_from(bits).ok())
            .ok_or_else(invalid)?;
        Self::new(
            string(ADAPTER_CONFIG_KEY)?.into(),
            string(ADAPTER_MODEL_KEY)?.into(),
            f32::from_bits(beta_bits),
        )
    }

    pub(super) fn to_json(&self) -> Json {
        Json::Object(vec![
            (
                ADAPTER_CONFIG_KEY.into(),
                Json::String(self.config_sha256.clone()),
            ),
            (
                ADAPTER_MODEL_KEY.into(),
                Json::String(self.model_sha256.clone()),
            ),
            (
                BETA_BITS_KEY.into(),
                Json::from_u64(u64::from(self.beta_bits)),
            ),
            (
                SCORE_CONTRACT_KEY.into(),
                Json::String(SCORE_CONTRACT.into()),
            ),
        ])
    }

    pub(super) fn bind(&self, hash: &mut Sha256) {
        hash.update_len_prefixed(PRM_KEY.as_bytes());
        hash.update_len_prefixed(self.config_sha256.as_bytes());
        hash.update_len_prefixed(self.model_sha256.as_bytes());
        hash.update_u32_le(self.beta_bits);
        hash.update_len_prefixed(SCORE_CONTRACT.as_bytes());
    }
}

#[test]
fn nested_prm_identity_is_strict_and_bound() -> Result<()> {
    let mut expected = Sha256::new();
    let record = PrmIdentity::new("a".repeat(64), "b".repeat(64), 0.1)?;
    record.bind(&mut expected);
    let expected = expected.finalize_hex();
    let object = record.to_json();
    assert_eq!(PrmIdentity::from_json(&object)?, record);
    let fields = object.as_object().ok_or_else(invalid)?;
    for (index, (key, _)) in fields.iter().enumerate() {
        let mut missing = fields.to_vec();
        missing.remove(index);
        assert!(
            PrmIdentity::from_json(&Json::Object(missing)).is_err(),
            "{key}"
        );
        let mut altered = fields.to_vec();
        altered[index].1 = match key.as_str() {
            SCORE_CONTRACT_KEY => Json::String("prime-token-v2".into()),
            BETA_BITS_KEY => Json::from_u64(u64::from(0.2f32.to_bits())),
            _ => Json::String("c".repeat(64)),
        };
        if key == SCORE_CONTRACT_KEY {
            assert!(PrmIdentity::from_json(&Json::Object(altered)).is_err());
        } else {
            let mut hash = Sha256::new();
            PrmIdentity::from_json(&Json::Object(altered))?.bind(&mut hash);
            assert_ne!(hash.finalize_hex(), expected, "{key}");
        }
    }
    assert!(PrmIdentity::from_json(&Json::Null).is_err());
    Ok(())
}
