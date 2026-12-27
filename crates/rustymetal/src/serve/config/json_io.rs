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
