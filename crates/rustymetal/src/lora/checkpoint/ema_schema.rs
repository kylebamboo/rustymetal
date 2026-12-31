//! Strict `trainer_state.json` v1 optional `"ema"` schema and non-circular `checkpoint_id`
//! binding (`docs/FP_CONTRACT_LORA_RESUME.md` §2.3–2.4).

use super::schema::{TrainerState, compute_checkpoint_id};
use crate::json::Json;
use crate::lora::{expected_ema_updates, is_valid_ema_decay};
use crate::sha256::Sha256;
use crate::{Error, Result};

/// `__metadata__.format` string for `ema_state.safetensors`.
pub const EMA_STATE_FORMAT: &str = "rustymetal.lora-ema";
/// `__metadata__.version` string for `ema_state.safetensors`.
pub const EMA_STATE_VERSION: &str = "1";
/// Domain separation tag for the non-circular `ema_payload_sha256` framing.
pub const EMA_PAYLOAD_DOMAIN: &[u8] = b"rustymetal.lora-ema-payload.v1";

/// Centralized `ema_state.safetensors` `__metadata__` keys shared by producer and validator.
pub(super) const EMA_META_KEY_FORMAT: &str = "format";
pub(super) const EMA_META_KEY_VERSION: &str = "version";
pub(super) const EMA_META_KEY_CHECKPOINT_ID: &str = "checkpoint_id";
pub(super) const EMA_META_KEY_COMPLETED_STEPS: &str = "completed_steps";
pub(super) const EMA_META_KEY_UPDATES: &str = "ema_updates";
pub(super) const EMA_META_KEY_PARAM_COUNT: &str = "param_count";
pub(super) const EMA_META_KEYS: [&str; 6] = [
    EMA_META_KEY_FORMAT,
    EMA_META_KEY_VERSION,
    EMA_META_KEY_CHECKPOINT_ID,
    EMA_META_KEY_COMPLETED_STEPS,
    EMA_META_KEY_UPDATES,
    EMA_META_KEY_PARAM_COUNT,
];

/// Serialized representation of `trainer_state.json["ema"]` (exact 4 sorted keys).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmaCheckpointState {
    pub decay_bits: u32,
    pub ema_payload_sha256: String,
    pub start_step: u64,
    pub updates: u64,
}

impl EmaCheckpointState {
    /// Serialize with exact sorted keys `["decay_bits", "ema_payload_sha256", "start_step", "updates"]`.
    pub fn to_json_value(&self) -> Json {
        Json::Object(vec![
            ("decay_bits".into(), Json::from_u64(u64::from(self.decay_bits))),
            ("ema_payload_sha256".into(), Json::String(self.ema_payload_sha256.clone())),
            ("start_step".into(), Json::from_u64(self.start_step)),
            ("updates".into(), Json::from_u64(self.updates)),
        ])
    }

    /// Strict RFC 8259 deserialization rejecting extra, missing, wrong-type, invalid-decay,
    /// invalid-digest, out-of-range `start_step`, or inconsistent `updates` fields.
    pub fn from_json(val: &Json, completed_steps: u32, total_steps: usize) -> Result<Self> {
        const EMA_KEYS: &[&str] = &["decay_bits", "ema_payload_sha256", "start_step", "updates"];
        let obj = val
            .as_object()
            .ok_or_else(|| Error::Format("trainer_state.json: ema must be a JSON object".into()))?;
        for (k, _) in obj {
            if !EMA_KEYS.contains(&k.as_str()) {
                return Err(Error::Format(format!("trainer_state.json: unknown field 'ema.{k}'")));
            }
        }
        for &req in EMA_KEYS {
            if val.get(req).is_none() {
                return Err(Error::Format(format!("trainer_state.json: missing field 'ema.{req}'")));
            }
        }
        let decay_raw = val
            .get("decay_bits")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("trainer_state.json: ema.decay_bits must be a non-negative integer".into()))?;
        let decay_bits = u32::try_from(decay_raw)
            .map_err(|_| Error::Format("trainer_state.json: ema.decay_bits overflows u32".into()))?;
        if !is_valid_ema_decay(f32::from_bits(decay_bits)) {
            return Err(Error::Format(format!(
                "trainer_state.json: ema.decay_bits (0x{decay_bits:08x}) is not a valid finite normal f32 in (0, 1)"
            )));
        }
        let ema_payload_sha256 = val
            .get("ema_payload_sha256")
            .and_then(Json::as_str)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
            .ok_or_else(|| {
                Error::Format(
                    "trainer_state.json: ema.ema_payload_sha256 must be 64 lowercase hex characters".into(),
                )
            })?
            .to_string();
        let start_step = val
            .get("start_step")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("trainer_state.json: ema.start_step must be a non-negative integer".into()))?;
        if start_step == 0 || start_step > total_steps as u64 {
            return Err(Error::Format(format!(
                "trainer_state.json: ema.start_step ({start_step}) out of range 1..={total_steps}"
            )));
        }
        let updates = val
            .get("updates")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("trainer_state.json: ema.updates must be a non-negative integer".into()))?;
        let expected = expected_ema_updates(u64::from(completed_steps), start_step).ok_or_else(|| {
            Error::Format("trainer_state.json: ema.updates overflows u64".into())
        })?;
        if updates != expected {
            return Err(Error::Format(format!(
                "trainer_state.json: ema.updates ({updates}) != expected {expected} for completed_steps={completed_steps}, start_step={start_step}"
            )));
        }
        Ok(Self {
            decay_bits,
            ema_payload_sha256,
            start_step,
            updates,
        })
    }

    /// Append canonical EMA binding bytes into `checkpoint_id` (`0` bytes when `None`).
    pub(super) fn update_checkpoint_id(ema: Option<&Self>, h: &mut Sha256) {
        let Some(ema) = ema else {
            return;
        };
        h.update_len_prefixed(b"ema");
        h.update_u32_le(ema.decay_bits);
        h.update_u64_le(ema.start_step);
        h.update_u64_le(ema.updates);
        h.update_len_prefixed(ema.ema_payload_sha256.as_bytes());
    }
}

/// Centralized deterministic `checkpoint_id` computation over an assembled [`TrainerState`],
/// shared by save, pre-mapping peek, and full checkpoint load.
pub(crate) fn compute_checkpoint_id_for_state(state: &TrainerState) -> String {
    compute_checkpoint_id(
        &state.adapter_model_sha256,
        &state.adapter_config_sha256,
        &state.base_model_sha256,
        &state.tokenizer_sha256,
        &state.model_arch_fingerprint,
        &state.peft_type,
        state.peft_experts,
        state.seed,
        state.dropout_bits,
        state.completed_steps,
        state.dropout_step,
        state.next_example_idx,
        state.dataset_len,
        &state.dataset_sha256,
        state.uses_external_data,
        state.raw_mode,
        state.no_append_eos,
        state.batch,
        state.accum,
        &state.lr_schedule,
        &state.adamw,
        &state.params,
        state.wsp_patch_digest.as_deref(),
        state.train_plan.as_ref(),
        state.ema.as_ref(),
    )
}

/// True iff `err` originated from malformed `"ema"` schema fields inside `trainer_state.json`.
pub(crate) fn is_ema_schema_error(err: &Error) -> bool {
    matches!(err, Error::Format(msg) if msg.contains("trainer_state.json: ema") || msg.contains("'ema."))
}
