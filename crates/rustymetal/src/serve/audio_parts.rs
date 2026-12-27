//! Shared audio request fields and generation admission checks.

#![forbid(unsafe_code)]

use super::embed_parse::HttpErr;
use crate::audio::{MAX_AUDIO_CLIPS_PER_REQUEST, audio_bytes_from_data_uri, audio_bytes_from_input_audio};
use crate::json::Json;
use crate::{Error, Result};

pub(super) const COUNT_ERROR: &str = "audio input is not supported on token-count endpoints";

pub(super) fn is_audio_part(part: &Json) -> bool {
    matches!(part.get("type").and_then(Json::as_str), Some("input_audio" | "audio_url"))
}

pub(super) fn content_parts(item: &Json) -> &[Json] {
    item.get("content").and_then(Json::as_array).unwrap_or(&[])
}

pub(super) fn contains_audio(parts: &[Json]) -> bool {
    parts.iter().any(is_audio_part)
}

pub(super) fn count_parts<'a>(parts: impl Iterator<Item = &'a Json>) -> usize {
    parts.filter(|p| is_audio_part(p)).count()
}

pub(super) fn check_generation(count: usize, has_projector: bool) -> std::result::Result<(), HttpErr> {
    let error = if count == 0 {
        return Ok(());
    } else if !has_projector {
        Error::Unsupported(crate::vision::media::NO_AUDIO_PROJECTOR.into())
    } else if count > MAX_AUDIO_CLIPS_PER_REQUEST {
        Error::InvalidArgument(format!(
            "{} audio clips in one request (at most {MAX_AUDIO_CLIPS_PER_REQUEST})",
            MAX_AUDIO_CLIPS_PER_REQUEST + 1
        ))
    } else {
        return Ok(());
    };
    Err((400, "invalid_request_error", error.to_string()))
}

pub(super) fn input_audio(part: &Json) -> Result<Vec<u8>> {
    let (data, format) = input_audio_fields(part.get("input_audio").unwrap_or(part))
        .map_err(|e| Error::InvalidArgument(e.into()))?;
    audio_bytes_from_input_audio(data, format)
}

pub(super) fn input_audio_fields(value: &Json) -> std::result::Result<(&str, &str), &'static str> {
    if value.as_object().is_none() {
        return Err("input_audio must be an object {\"data\": \"<base64>\", \"format\": \"wav\"}");
    }
    let data = value.get("data").and_then(Json::as_str).ok_or("input_audio requires string \"data\"")?;
    let format = value.get("format").and_then(Json::as_str).ok_or("input_audio requires string \"format\"")?;
    Ok((data, format))
}

pub(super) fn audio_url_field(part: &Json) -> Option<&str> {
    part.get("audio_url")
        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Json::as_str)))
        .or_else(|| part.get("url").and_then(Json::as_str))
}

pub(super) fn audio_url(part: &Json) -> Result<Vec<u8>> {
    let url = audio_url_field(part).ok_or_else(|| {
        Error::InvalidArgument("audio_url part requires \"audio_url\" string or {\"url\": ...}".into())
    })?;
    audio_bytes_from_data_uri(url)
}
