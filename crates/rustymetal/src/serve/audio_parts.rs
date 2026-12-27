//! Shared audio request fields and generation admission checks.

#![forbid(unsafe_code)]

pub(super) use super::embed_parse::HttpErr;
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

pub(super) fn check_generation(count: usize, has_projector: bool) -> std::result::Result<(), HttpErr> {
    let error = if count == 0 {
        return Ok(());
    } else if !has_projector {
        Error::Unsupported(crate::vision::media::NO_AUDIO_PROJECTOR.into())
    } else if count > MAX_AUDIO_CLIPS_PER_REQUEST {
        Error::InvalidArgument(format!(
            "{} audio clips in one request (at most {MAX_AUDIO_CLIPS_PER_REQUEST})",
            count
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

pub(super) const SPILL_ERROR: &str = "audio input cannot be combined with kv_spill_escalate_exact";

pub(super) fn invalid(message: impl Into<String>) -> HttpErr {
    (400, "invalid_request_error", message.into())
}

pub(super) fn spill_requested(root: &Json) -> std::result::Result<bool, HttpErr> {
    match root.get("kv_spill_escalate_exact") {
        None | Some(Json::Null) => Ok(false),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => Err(invalid("\"kv_spill_escalate_exact\" must be a boolean")),
    }
}

pub(super) struct WavPayload<'a> {
    base64: &'a str,
    pub(super) len: usize,
}

impl<'a> WavPayload<'a> {
    pub(super) fn plan(part: &'a Json) -> std::result::Result<Self, HttpErr> {
        use crate::audio::wav::{audio_base64_len, audio_data_uri_payload, input_audio_payload};
        let base64 = if part.get("type").and_then(Json::as_str) == Some("input_audio") {
            let (data, format) = input_audio_fields(part.get("input_audio").unwrap_or(part))
                .map_err(|e| invalid(Error::InvalidArgument(e.into()).to_string()))?;
            input_audio_payload(data, format)
        } else {
            let url = audio_url_field(part).ok_or_else(|| invalid(
                "invalid argument: audio_url part requires \"audio_url\" string or {\"url\": ...}",
            ))?;
            audio_data_uri_payload(url)
        }.map_err(|e| invalid(e.to_string()))?;
        let len = audio_base64_len(base64).map_err(|e| invalid(e.to_string()))?;
        Ok(Self { base64, len })
    }

    pub(super) fn decode(&self) -> std::result::Result<Vec<u8>, HttpErr> {
        #[cfg(test)]
        WAV_DECODED.with(|stats| {
            let (calls, bytes) = stats.get();
            stats.set((calls + 1, bytes + self.len));
        });
        crate::audio::wav::decode_audio_base64(self.base64, self.len).map_err(|e| invalid(e.to_string()))
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static WAV_DECODED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

pub(super) const MAX_COMBINED_WAV: usize = 24 * 1024 * 1024;
const MAX_ACTIVE_WAV: usize = 64 * 1024 * 1024;
static ACTIVE_WAV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn combined_wav_size(
    sizes: impl IntoIterator<Item = usize>,
) -> std::result::Result<usize, HttpErr> {
    let size = sizes.into_iter().try_fold(0_usize, usize::checked_add);
    size.filter(|&size| size <= MAX_COMBINED_WAV)
        .ok_or_else(|| invalid("audio: combined decoded WAV size exceeds 25165824 bytes"))
}

/// Held by the front end until its decoded inputs and any pinned history have been dropped.
pub(super) struct ActiveWav {
    bytes: usize,
    counter: &'static std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
thread_local! {
    static TEST_WAV_BUDGET: std::cell::Cell<Option<&'static std::sync::atomic::AtomicUsize>> =
        const { std::cell::Cell::new(None) };
}

fn active_counter() -> &'static std::sync::atomic::AtomicUsize {
    #[cfg(test)]
    if let Some(account) = TEST_WAV_BUDGET.with(std::cell::Cell::get) {
        return account;
    }
    &ACTIVE_WAV
}

impl ActiveWav {
    #[cfg(test)]
    pub(super) fn bytes() -> usize {
        active_counter().load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn use_test_counter(counter: &'static std::sync::atomic::AtomicUsize) {
        TEST_WAV_BUDGET.with(|budget| budget.set(Some(counter)));
    }

    pub(super) fn acquire(bytes: usize) -> std::result::Result<Self, HttpErr> {
        use std::sync::atomic::Ordering::Relaxed;
        let counter = active_counter();
        let mut used = counter.load(Relaxed);
        loop {
            let next = used.checked_add(bytes).filter(|&next| next <= MAX_ACTIVE_WAV)
                .ok_or_else(|| (429, "rate_limit_error", "server audio preparation budget is full".into()))?;
            match counter.compare_exchange_weak(used, next, Relaxed, Relaxed) {
                Ok(_) => return Ok(Self { bytes, counter }),
                Err(current) => used = current,
            }
        }
    }
}

impl Drop for ActiveWav {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}
