//! Serialization and validation helpers for `session.json` v1 extensions (`committed_keys` and
//! `ple_identity`) and `edits.json` v3 `AddLowRank` / `AddExpertLowRank` / `DampPleRows` ops.

use super::low_rank::{
    MAX_COMMITTED_KEYS_PER_TARGET, decode_f64_hex_array, encode_f64_hex_array, ple_identity_of_model,
};
use super::ops::{TargetKey, norm_f64, resolve_target_slice};
use crate::json::Json;
use crate::nn::LlamaModel;
use crate::ple_store::PleIdentity;
use crate::{Error, Result};
use std::collections::BTreeMap;

pub(crate) fn parse_target_key_fields(
    layer: usize,
    target_kind: &str,
    expert: Option<usize>,
    label: &str,
) -> Result<TargetKey> {
    match target_kind {
        "attn_out" => {
            if expert.is_some() {
                return Err(Error::Format(format!("{label}: attn_out must have null expert")));
            }
            Ok(TargetKey::AttnOut(layer))
        }
        "linear_attn_out" => {
            if expert.is_some() {
                return Err(Error::Format(format!("{label}: linear_attn_out must have null expert")));
            }
            Ok(TargetKey::LinearAttnOut(layer))
        }
        "dense_mlp" => {
            if expert.is_some() {
                return Err(Error::Format(format!("{label}: dense_mlp must have null expert")));
            }
            Ok(TargetKey::DenseMlp(layer))
        }
        "shared_expert" => {
            if expert.is_some() {
                return Err(Error::Format(format!("{label}: shared_expert must have null expert")));
            }
            Ok(TargetKey::SharedExpert(layer))
        }
        "moe_down" => {
            let e = expert.ok_or_else(|| {
                Error::Format(format!("{label}: moe_down requires integer expert"))
            })?;
            Ok(TargetKey::MoeDown(layer, e))
        }
        "moe_down_parallel" => {
            let e = expert.ok_or_else(|| {
                Error::Format(format!("{label}: moe_down_parallel requires integer expert"))
            })?;
            Ok(TargetKey::Gemma4MoeDown(layer, e))
        }
        other => Err(Error::Format(format!("{label}: unknown target_kind {other:?}"))),
    }
}

pub(crate) fn parse_committed_keys_json(
    ck: &Json,
    num_layers: usize,
) -> Result<BTreeMap<TargetKey, Vec<Vec<f64>>>> {
    let ck_arr = ck
        .as_array()
        .ok_or_else(|| Error::Format("session.json: committed_keys must be an array".into()))?;
    let mut out: BTreeMap<TargetKey, Vec<Vec<f64>>> = BTreeMap::new();
    for (idx, item) in ck_arr.iter().enumerate() {
        let lbl = format!("session.json committed_keys[{idx}]");
        if item.as_object().is_none() {
            return Err(Error::Format(format!("{lbl}: entry must be an object")));
        }
        let layer = item
            .get("layer")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::Format(format!("{lbl}: missing integer layer")))?;
        if layer >= num_layers {
            return Err(Error::Format(format!("{lbl}: layer {layer} out of range")));
        }
        let tk = item
            .get("target_kind")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format(format!("{lbl}: missing string target_kind")))?;
        let expert = match item.get("expert") {
            None | Some(Json::Null) => None,
            Some(ev) => {
                let e = ev
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| Error::Format(format!("{lbl}: expert must be an integer or null")))?;
                Some(e)
            }
        };
        let key = parse_target_key_fields(layer, tk, expert, &lbl)?;
        if out.contains_key(&key) {
            return Err(Error::Format(format!("{lbl}: duplicate entry for {key:?}")));
        }
        let keys_arr = item
            .get("keys_f64_bits_hex")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Format(format!("{lbl}: keys_f64_bits_hex must be an array")))?;
        if keys_arr.len() > MAX_COMMITTED_KEYS_PER_TARGET {
            return Err(Error::Format(format!(
                "{lbl}: {} keys exceeds maximum {MAX_COMMITTED_KEYS_PER_TARGET}",
                keys_arr.len()
            )));
        }
        let mut vecs = Vec::with_capacity(keys_arr.len());
        let mut expected_dim: Option<usize> = None;
        for kv in keys_arr {
            let elems = kv
                .as_array()
                .ok_or_else(|| Error::Format(format!("{lbl}: key vector must be an array")))?;
            if elems.is_empty() {
                return Err(Error::Format(format!("{lbl}: key vector must be non-empty")));
            }
            if let Some(dim) = expected_dim
                && elems.len() != dim
            {
                return Err(Error::Format(format!(
                    "{lbl}: inconsistent key vector length {} != {dim}",
                    elems.len()
                )));
            }
            expected_dim = Some(elems.len());
            let v = decode_f64_hex_array(elems, &lbl)?;
            let n = norm_f64(&v);
            if !n.is_finite() || n <= 0.0 {
                return Err(Error::Format(format!("{lbl}: key vector must have finite norm > 0")));
            }
            vecs.push(v);
        }
        if !vecs.is_empty() {
            out.insert(key, vecs);
        }
    }
    Ok(out)
}

pub(crate) fn serialize_committed_keys_json(
    map: &BTreeMap<TargetKey, Vec<Vec<f64>>>,
) -> Result<Json> {
    let mut items = Vec::new();
    for (&key, vecs) in map {
        if vecs.is_empty() {
            continue;
        }
        if vecs.len() > MAX_COMMITTED_KEYS_PER_TARGET {
            return Err(Error::InvalidArgument(format!(
                "session.json: committed_keys for {key:?} has {} vectors, exceeding maximum {MAX_COMMITTED_KEYS_PER_TARGET}",
                vecs.len()
            )));
        }
        let expert_json = key.expert().map_or(Json::Null, |e| Json::from_u64(e as u64));
        let keys_json = Json::Array(vecs.iter().map(|v| encode_f64_hex_array(v)).collect());
        items.push(Json::Object(vec![
            ("layer".into(), Json::from_u64(key.layer() as u64)),
            ("target_kind".into(), Json::String(key.kind_name().into())),
            ("expert".into(), expert_json),
            ("keys_f64_bits_hex".into(), keys_json),
        ]));
    }
    Ok(Json::Array(items))
}

pub(crate) fn validate_committed_keys_against_model(
    model: &LlamaModel,
    keys: &BTreeMap<TargetKey, Vec<Vec<f64>>>,
) -> Result<()> {
    for (&key, vecs) in keys {
        let (_, _, _, in_f) = resolve_target_slice(model, key).map_err(|_| {
            Error::Format(format!("session.json: committed_keys target {key:?} not found in model"))
        })?;
        for v in vecs {
            if v.len() != in_f {
                return Err(Error::Format(format!(
                    "session.json: committed_keys vector len {} != target in_features {in_f} for {key:?}",
                    v.len()
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn check_ple_identity_match(
    model: &LlamaModel,
    expected: Option<&PleIdentity>,
) -> Result<()> {
    let Some(exp) = expected else {
        return Ok(());
    };
    let Some(loaded) = ple_identity_of_model(model) else {
        return Err(Error::InvalidArgument(format!(
            "WSP PLE shard identity mismatch (expected {}, got none)",
            exp.shard_header_sha256
        )));
    };
    if &loaded != exp {
        return Err(Error::InvalidArgument(format!(
            "WSP PLE shard identity mismatch (expected {}, got {})",
            exp.shard_header_sha256, loaded.shard_header_sha256
        )));
    }
    Ok(())
}

impl super::WeightEditSession {
    /// Replay only routed-expert and PLE damping operations, validating before detachment.
    pub fn load_routed_experts_only_state(model: &mut LlamaModel, path: impl AsRef<std::path::Path>) -> Result<Self> {
        let parsed = super::state::ParsedSessionState::from_file(path.as_ref())?;
        super::state::load_session_state_with_policy(model, parsed, true, true)
    }
}
