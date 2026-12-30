//! JSON value readers shared by `--models-config` parsing.

use super::parse_byte_size;
use crate::json::Json;
use crate::{Error, Result};

pub(super) fn parse_wsp_scale_json(v: &Json, flag: &str) -> Result<f64> {
    if let Some(f) = v.as_f64() {
        if f.is_finite() {
            return Ok(f);
        }
        return Err(Error::InvalidArgument(format!("serve: --{flag} must be finite, got \"{f}\"")));
    }
    if let Some(s) = v.as_str() {
        return crate::wsp::parse_wsp_scale_f64(flag, s);
    }
    Err(Error::InvalidArgument(format!(
        "serve: --{flag} must be finite, got \"{}\"",
        v.to_json()
    )))
}

pub(super) fn opt_str(obj: &Json, key: &str) -> Result<Option<String>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a string"))),
    }
}

pub(super) fn opt_bool(obj: &Json, key: &str) -> Result<Option<bool>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a boolean"))),
    }
}

pub(super) fn opt_f32(obj: &Json, key: &str) -> Result<Option<f32>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(|f| Some(f as f32))
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a number"))),
    }
}

pub(super) fn opt_usize(obj: &Json, key: &str) -> Result<Option<usize>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a non-negative integer"))),
    }
}

pub(super) fn opt_u64(obj: &Json, key: &str) -> Result<Option<u64>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a non-negative integer"))),
    }
}

pub(super) fn parse_bytes_json(v: &Json, key: &str) -> Result<u64> {
    if let Some(u) = v.as_u64() {
        return Ok(u);
    }
    if let Some(s) = v.as_str() {
        return parse_byte_size(s)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\": invalid byte size {s:?}")));
    }
    Err(Error::InvalidArgument(format!("\"{key}\" must be a byte count or string like \"48G\"")))
}

/// Explicit fields are kept separate from the effective guard so that later overrides can
/// satisfy dependencies or clear inherited modifiers before validation.
#[derive(Clone, Copy, Default)]
pub(super) struct LoopGuardFields {
    enabled: Option<bool>,
    ratio: Option<f64>,
    elasticity: Option<bool>,
    default_effort: Option<Option<crate::serve::loop_guard::EffortLevel>>,
}

impl LoopGuardFields {
    pub(super) fn read(
        enabled: Option<&Json>, ratio: Option<&Json>, elasticity: Option<&Json>, default: Option<&Json>,
    ) -> std::result::Result<Self, String> {
        use crate::serve::loop_guard::{EffortLevel, LoopGuardConfig, argument_message};
        let read_bool = |key, value: Option<&Json>| {
            value.map(|v| v.as_bool().ok_or_else(|| format!("{key:?} must be a boolean"))).transpose()
        };
        let enabled = read_bool("loop_guard", enabled)?;
        let elasticity = read_bool("effort_elasticity", elasticity)?;
        let ratio = ratio.map(|v| {
            let number = v.as_number().ok_or_else(|| "\"loop_guard_close_ratio\" must be a number".to_string())?;
            let close_ratio = number.as_f64().unwrap_or(f64::INFINITY);
            LoopGuardConfig { close_ratio, ..Default::default() }.validate().map_err(argument_message)?;
            Ok::<_, String>(close_ratio)
        }).transpose()?;
        let default_effort = default.map(|v| {
            if v.is_null() { return Ok(None); }
            let text = v.as_str().ok_or_else(|| "\"effort_default\" must be a string or null".to_string())?;
            EffortLevel::parse(text).map(Some).map_err(|err| format!("--effort-default: {}", argument_message(err)))
        }).transpose()?;
        Ok(Self { enabled, ratio, elasticity, default_effort })
    }

    pub(super) fn resolve(
        self, defaults: Self, embeddings: bool, own_embeddings: bool, scope: &str,
    ) -> Result<Option<crate::serve::loop_guard::LoopGuardConfig>> {
        use crate::serve::loop_guard::{DEFAULT_CLOSE_RATIO, EMBEDDINGS_REFUSAL, LoopGuardConfig};

        let enabled = self.enabled.or(defaults.enabled).unwrap_or(false);
        let inherit_modifiers = self.enabled != Some(false);
        let ratio = self.ratio.or(defaults.ratio.filter(|_| inherit_modifiers));
        let elasticity = self.elasticity.or(defaults.elasticity.filter(|_| inherit_modifiers)).unwrap_or(false);
        let effort = self.default_effort.or(defaults.default_effort
            .filter(|_| inherit_modifiers && self.elasticity != Some(false))).flatten();
        let error = |own: bool, message: &str| {
            let site = if own { scope } else { "defaults" };
            Error::InvalidArgument(format!("{site}: {message}"))
        };
        if !enabled && ratio.is_some() {
            return Err(error(self.ratio.is_some() || self.enabled.is_some(),
                "\"loop_guard_close_ratio\" requires \"loop_guard\""));
        }
        if !enabled && elasticity {
            return Err(error(self.elasticity.is_some() || self.enabled.is_some(),
                "\"effort_elasticity\" requires \"loop_guard\""));
        }
        if !elasticity && effort.is_some() {
            return Err(error(self.default_effort.is_some() || self.elasticity.is_some(),
                "\"effort_default\" requires \"effort_elasticity\""));
        }
        if enabled && embeddings {
            return Err(error(self.enabled.is_some() || own_embeddings, EMBEDDINGS_REFUSAL));
        }
        Ok(enabled.then_some(LoopGuardConfig {
            close_ratio: ratio.unwrap_or(DEFAULT_CLOSE_RATIO),
            effort_elasticity: elasticity,
            default_effort: effort,
            ..Default::default()
        }))
    }
}

pub(super) fn parse_model_mem_budget(value: &crate::json::Json) -> crate::Result<u64> {
    use crate::Error;
    let invalid = || Error::InvalidArgument("mem_budget must be a byte size >= 1M (e.g. 512M, 48G)".into());
    if let Some(s) = value.as_str() {
        return crate::offload::cli::parse_mem_budget_mib(s).map_err(|_| invalid());
    }
    value.as_u64().filter(|&n| n >= 1 << 20).map(|n| n >> 20).ok_or_else(invalid)
}

pub(super) fn parse_lora_specs(arr: &[crate::json::Json]) -> crate::Result<Vec<super::LoraSpec>> {
    use super::LoraSpec;
    let mut specs = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(path) = item.as_str() {
            specs.push(LoraSpec { path: path.to_owned(), scale: 1.0 });
        } else if let Some(path) = opt_str(item, "path")? {
            let scale = item.get("scale").and_then(crate::json::Json::as_f64).map_or(1.0, |f| f as f32);
            specs.push(LoraSpec { path, scale });
        }
    }
    Ok(specs)
}

/// Refuse a probability threshold when bundled speculation is explicitly disabled.
#[doc(hidden)]
pub fn validate_mtp_p_min(depth: Option<usize>, threshold_set: bool) -> std::result::Result<(), &'static str> {
    if depth == Some(0) && threshold_set {
        return Err("--mtp-p-min requires --mtp K > 0");
    }
    Ok(())
}
