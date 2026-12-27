//! Zero-crate safe WAV decoder and audio URI/input parser (16 kHz mono/stereo, PCM16 / IEEE F32).
//!
//! All header and size bounds are validated before allocating any PCM buffer (`plan_wav` allocates
//! `0` bytes on the heap):
//! - `<= 16 MiB` (`16_777_216` bytes) raw WAV size
//! - `<= 64` RIFF chunks with checked offsets and even RIFF padding
//! - format tag `0x0001` (PCM 16-bit) or `0x0003` (IEEE float 32-bit)
//! - `1..=2` channels (stereo averaged to mono in exact T0 `f64` -> `f32` RNE)
//! - exact `16_000` Hz sample rate (resampling is not supported)
//! - `1..=480_000` samples (`<= 30 s` at `16_000` Hz), rejecting non-finite IEEE F32 samples

use crate::{Error, Result};
use std::ops::Range;

/// Maximum raw WAV input size (`16 MiB`).
pub const MAX_WAV_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of RIFF chunks scanned per WAV file.
pub const MAX_WAV_CHUNKS: usize = 64;
/// Required audio sample rate in Hz (`16_000` Hz, no resampling).
pub const SAMPLE_RATE: u32 = reference::audio::SAMPLE_RATE;
/// Maximum mono sample count (`30 s` at `16_000` Hz).
pub const MAX_SAMPLES: usize = reference::audio::MAX_SAMPLES;
/// Maximum audio clips per HTTP request or CLI invocation.
pub const MAX_AUDIO_CLIPS_PER_REQUEST: usize = 4;
/// Maximum output audio tokens per clip (`<= 30 s`).
pub const MAX_AUDIO_TOKENS_PER_CLIP: usize = 1500;

/// Supported WAV sample encoding tags.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WavFormat {
    /// Format tag `0x0001`: signed 16-bit little-endian linear PCM.
    Pcm16,
    /// Format tag `0x0003`: IEEE-754 32-bit little-endian float PCM.
    IeeeF32,
}

/// Header-only validated WAV layout (zero heap allocation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavPlan {
    pub format: WavFormat,
    pub channels: u16,
    pub sample_rate: u32,
    pub n_samples: usize,
    pub mel_frames: usize,
    pub data_range: Range<usize>,
}

/// Number of `qwen2.5o` output audio tokens for `n_samples` mono 16 kHz samples and `stack_factor`
/// (`2` = `AvgPool1d(k=2, s=2)`, `1` = no pooling).
pub fn audio_tokens_for_samples(n_samples: usize, stack_factor: usize) -> Result<usize> {
    if n_samples == 0 {
        return Err(Error::Format("wav: 0 samples".into()));
    }
    if n_samples > MAX_SAMPLES {
        return Err(Error::InvalidArgument(format!(
            "audio: {n_samples} samples exceeds the limit ({MAX_SAMPLES} samples, 30 s at {SAMPLE_RATE} Hz)"
        )));
    }
    let mel_frames = (n_samples / reference::audio::HOP_LENGTH).max(1);
    audio_tokens_for_mel_frames(mel_frames, stack_factor)
}

/// Number of `qwen2.5o` output audio tokens for `mel_frames` log-mel frames and `stack_factor`.
pub fn audio_tokens_for_mel_frames(mel_frames: usize, stack_factor: usize) -> Result<usize> {
    if mel_frames == 0 {
        return Err(Error::InvalidArgument(
            "audio conv1d: expected non-empty input, kernel_size=3, stride in {1, 2}, got T=0, k=3, stride=1".into(),
        ));
    }
    // Conv1 (k=3, s=1, p=1) preserves length; Conv2 (k=3, s=2, p=1) produces ceil(T / 2).
    let t_conv2 = mel_frames.div_ceil(2);
    let n_tokens = match stack_factor {
        1 => t_conv2,
        2 => {
            if t_conv2 < 2 {
                return Err(Error::InvalidArgument(format!(
                    "audio avg_pool1d: input length {t_conv2} < 2"
                )));
            }
            t_conv2 / 2
        }
        other => {
            return Err(Error::Format(format!(
                "mmproj: unsupported clip.audio.stack_factor {other} (expected 1 or 2)"
            )));
        }
    };
    if n_tokens == 0 || n_tokens > MAX_AUDIO_TOKENS_PER_CLIP {
        return Err(Error::InvalidArgument(format!(
            "audio clip produces {n_tokens} tokens (at most {MAX_AUDIO_TOKENS_PER_CLIP})"
        )));
    }
    Ok(n_tokens)
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    let s = bytes.get(off..end).ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    let s = bytes.get(off..end).ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

struct FmtInfo {
    format: WavFormat,
    channels: u16,
    sample_rate: u32,
    block_align: usize,
}

fn parse_fmt_chunk(chunk: &[u8]) -> Result<FmtInfo> {
    if chunk.len() < 16 {
        return Err(Error::Format("wav: truncated chunk".into()));
    }
    let tag = read_u16_le(chunk, 0)?;
    let channels = read_u16_le(chunk, 2)?;
    let sample_rate = read_u32_le(chunk, 4)?;
    let block_align = read_u16_le(chunk, 12)?;
    let bits_per_sample = read_u16_le(chunk, 14)?;

    let format = match tag {
        0x0001 => {
            if bits_per_sample != 16 {
                return Err(Error::Format(format!(
                    "wav: unsupported format tag 0x{tag:04x} (supported: PCM 16-bit, IEEE float 32-bit)"
                )));
            }
            WavFormat::Pcm16
        }
        0x0003 => {
            if bits_per_sample != 32 {
                return Err(Error::Format(format!(
                    "wav: unsupported format tag 0x{tag:04x} (supported: PCM 16-bit, IEEE float 32-bit)"
                )));
            }
            WavFormat::IeeeF32
        }
        other => {
            return Err(Error::Format(format!(
                "wav: unsupported format tag 0x{other:04x} (supported: PCM 16-bit, IEEE float 32-bit)"
            )));
        }
    };
    if channels == 0 || channels > 2 {
        return Err(Error::Format(format!("wav: unsupported channel count {channels}")));
    }
    if sample_rate != SAMPLE_RATE {
        return Err(Error::InvalidArgument(format!(
            "audio: sample rate {sample_rate} Hz is not {SAMPLE_RATE} Hz (resampling is not supported)"
        )));
    }
    let bytes_per_sample = usize::from(bits_per_sample / 8);
    let expected_align = usize::from(channels) * bytes_per_sample;
    if usize::from(block_align) != expected_align {
        return Err(Error::Format("wav: misaligned data chunk".into()));
    }
    Ok(FmtInfo { format, channels, sample_rate, block_align: expected_align })
}

/// Validate WAV container headers and return sample/frame bounds without allocating a PCM buffer.
pub fn plan_wav(bytes: &[u8]) -> Result<WavPlan> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err(Error::InvalidArgument(format!(
            "audio: input size {} bytes exceeds limit ({MAX_WAV_BYTES} bytes)",
            bytes.len()
        )));
    }
    if bytes.len() < 12 {
        return Err(Error::Format("wav: truncated chunk".into()));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::Format("wav: missing RIFF/WAVE header".into()));
    }
    let riff_size = read_u32_le(bytes, 4)? as usize;
    if riff_size < 4 {
        return Err(Error::Format("wav: truncated chunk".into()));
    }
    let riff_end = 8usize
        .checked_add(riff_size)
        .ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    if riff_end > bytes.len() {
        return Err(Error::Format("wav: truncated chunk".into()));
    }

    let mut pos = 12usize;
    let mut chunks = 0usize;
    let mut fmt: Option<FmtInfo> = None;
    let mut data_range: Option<Range<usize>> = None;

    while pos < riff_end {
        chunks += 1;
        if chunks > MAX_WAV_CHUNKS {
            return Err(Error::Format("wav: chunk count exceeds 64".into()));
        }
        let header_end = pos
            .checked_add(8)
            .ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
        if header_end > riff_end {
            return Err(Error::Format("wav: truncated chunk".into()));
        }
        let id = &bytes[pos..pos + 4];
        let size = read_u32_le(bytes, pos + 4)? as usize;
        let data_start = header_end;
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
        if data_end > riff_end {
            return Err(Error::Format("wav: truncated chunk".into()));
        }
        match id {
            b"fmt " => {
                if fmt.is_some() {
                    return Err(Error::Format("wav: duplicate fmt chunk".into()));
                }
                fmt = Some(parse_fmt_chunk(&bytes[data_start..data_end])?);
            }
            b"data" => {
                if data_range.is_some() {
                    return Err(Error::Format("wav: duplicate data chunk".into()));
                }
                data_range = Some(data_start..data_end);
            }
            _ => {}
        }
        let pad = size & 1;
        pos = data_end
            .checked_add(pad)
            .ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
        if pos > riff_end {
            return Err(Error::Format("wav: truncated chunk".into()));
        }
    }

    let fmt = fmt.ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    let range = data_range.ok_or_else(|| Error::Format("wav: truncated chunk".into()))?;
    let data_len = range.len();
    if !data_len.is_multiple_of(fmt.block_align) {
        return Err(Error::Format("wav: misaligned data chunk".into()));
    }
    let n_samples = data_len / fmt.block_align;
    if n_samples == 0 {
        return Err(Error::Format("wav: 0 samples".into()));
    }
    if n_samples > MAX_SAMPLES {
        return Err(Error::InvalidArgument(format!(
            "audio: {n_samples} samples exceeds the limit ({MAX_SAMPLES} samples, 30 s at {SAMPLE_RATE} Hz)"
        )));
    }
    let mel_frames = (n_samples / reference::audio::HOP_LENGTH).max(1);
    Ok(WavPlan {
        format: fmt.format,
        channels: fmt.channels,
        sample_rate: fmt.sample_rate,
        n_samples,
        mel_frames,
        data_range: range,
    })
}

/// Decode a validated 16 kHz mono/stereo PCM16 or IEEE F32 WAV file into mono `f32` samples.
///
/// Stereo channels are averaged to mono via exact T0 `f64` `(l + r) * 0.5` with single RNE store
/// and subnormal flush (`reference::fp::flush`).
pub fn decode_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    #[cfg(test)]
    PCM_DECODE_CALLS.with(|calls| calls.set(calls.get() + 1));
    let plan = plan_wav(bytes)?;
    let data = &bytes[plan.data_range];
    let mut pcm = Vec::with_capacity(plan.n_samples);
    match (plan.format, plan.channels) {
        (WavFormat::Pcm16, 1) => {
            for c in data.as_chunks::<2>().0 {
                let s = i16::from_le_bytes(*c);
                pcm.push(reference::audio::pcm16_to_f32(s));
            }
        }
        (WavFormat::Pcm16, 2) => {
            for c in data.as_chunks::<4>().0 {
                let l = reference::audio::pcm16_to_f32(i16::from_le_bytes([c[0], c[1]]));
                let r = reference::audio::pcm16_to_f32(i16::from_le_bytes([c[2], c[3]]));
                let avg = ((f64::from(l) + f64::from(r)) * 0.5) as f32;
                pcm.push(reference::fp::flush(avg));
            }
        }
        (WavFormat::IeeeF32, 1) => {
            for (i, c) in data.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "audio: non-finite PCM sample at index {i}"
                    )));
                }
                pcm.push(v);
            }
        }
        (WavFormat::IeeeF32, 2) => {
            for (i, c) in data.as_chunks::<8>().0.iter().enumerate() {
                let l = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !l.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "audio: non-finite PCM sample at index {}",
                        i * 2
                    )));
                }
                let r = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                if !r.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "audio: non-finite PCM sample at index {}",
                        i * 2 + 1
                    )));
                }
                let avg = ((f64::from(l) + f64::from(r)) * 0.5) as f32;
                pcm.push(reference::fp::flush(avg));
            }
        }
        (_, ch) => {
            return Err(Error::Format(format!("wav: unsupported channel count {ch}")));
        }
    }
    Ok(pcm)
}

#[cfg(test)]
thread_local! {
    pub(crate) static PCM_DECODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn decode_bounded_audio_base64(b64: &str) -> Result<Vec<u8>> {
    decode_audio_base64(b64, audio_base64_len(b64)?)
}

pub(crate) fn audio_base64_len(b64: &str) -> Result<usize> {
    let invalid = |e| Error::InvalidArgument(format!("Invalid base64 value: {e}"));
    let len = crate::tokenizer::base64_decoded_len(b64).map_err(invalid)?;
    if len == 0 {
        return Err(Error::InvalidArgument("Invalid base64 value".into()));
    }
    if len > MAX_WAV_BYTES {
        return Err(Error::InvalidArgument(format!(
            "audio: input size {len} bytes exceeds limit ({MAX_WAV_BYTES} bytes)"
        )));
    }
    Ok(len)
}

pub(crate) fn decode_audio_base64(b64: &str, len: usize) -> Result<Vec<u8>> {
    crate::tokenizer::decode_base64_with_capacity(b64, len)
        .map_err(|e| Error::InvalidArgument(format!("Invalid base64 value: {e}")))
}

fn reject_audio_url_scheme(input: &str) -> Result<()> {
    let starts_with = |scheme: &str| {
        input.as_bytes().get(..scheme.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(scheme.as_bytes()))
    };
    if starts_with("http://") || starts_with("https://") {
        return Err(Error::Unsupported(
            "remote audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)".into(),
        ));
    }
    if starts_with("file://") {
        return Err(Error::Unsupported(
            "file:// audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)".into(),
        ));
    }
    Ok(())
}

/// Decode a `data:audio/wav;base64,...` URI for `/v1/embeddings`, refusing `http(s)://`,
/// `file://`, and non-`data:` strings fail-closed.
pub fn audio_bytes_from_data_uri(url: &str) -> Result<Vec<u8>> {
    decode_bounded_audio_base64(audio_data_uri_payload(url)?)
}

pub(crate) fn audio_data_uri_payload(url: &str) -> Result<&str> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument("audio_url without a url".into()));
    }
    reject_audio_url_scheme(trimmed)?;
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Err(Error::InvalidArgument(
            "audio input must be a data:audio/wav;base64,... URI".into(),
        ));
    };
    let (head, data) = rest
        .split_once(',')
        .ok_or_else(|| Error::InvalidArgument("Invalid uri-encoded base64 value".into()))?;
    let mime = head.split(';').next().unwrap_or("");
    if !["audio/wav", "audio/x-wav", "audio/wave"].iter().any(|m| mime.eq_ignore_ascii_case(m)) {
        return Err(Error::InvalidArgument(format!(
            "unsupported audio URI format: data:{head} (expected data:audio/wav;base64,...)"
        )));
    }
    if !head.as_bytes().last_chunk::<6>().is_some_and(|suffix| suffix.eq_ignore_ascii_case(b"base64")) {
        return Err(Error::InvalidArgument("uri must be base64 encoded".into()));
    }
    Ok(data)
}

/// Decode an OpenAI `input_audio` payload `{"data": "<base64>", "format": "wav"}`.
pub fn audio_bytes_from_input_audio(data_b64: &str, format: &str) -> Result<Vec<u8>> {
    decode_bounded_audio_base64(input_audio_payload(data_b64, format)?)
}

pub(crate) fn input_audio_payload<'a>(data_b64: &'a str, format: &str) -> Result<&'a str> {
    if !format.eq_ignore_ascii_case("wav") {
        return Err(Error::Unsupported(format!(
            "unsupported input_audio format {format:?} (supported: \"wav\")"
        )));
    }
    let trimmed = data_b64.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument("input_audio \"data\" must not be empty".into()));
    }
    if trimmed.starts_with("data:") {
        return audio_data_uri_payload(trimmed);
    }
    reject_audio_url_scheme(trimmed)?;
    Ok(trimmed)
}

/// Encode mono 16 kHz PCM16 WAV bytes (used by deterministic synthetic benchmarks and tests).
pub fn encode_pcm16_wav_16k(pcm: &[f32]) -> Vec<u8> {
    let data_bytes = pcm.len() * 2;
    let riff_size = 36u32.saturating_add(data_bytes as u32);
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block_align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for &s in pcm {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal::test_alloc::{TestAllocator, requested_bytes};

    #[global_allocator]
    static ALLOCATOR: TestAllocator = TestAllocator;

    #[test]
    fn bounded_base64_reserves_the_validated_decoded_length() {
        let mut b64 = "A".repeat(MAX_WAV_BYTES / 3 * 4);
        b64.push_str("A \nA=="); // one byte beyond the complete groups
        let (decoded, requested) = requested_bytes(|| decode_bounded_audio_base64(&b64));
        let decoded = decoded.unwrap();
        assert_eq!(decoded.len(), MAX_WAV_BYTES);
        assert_eq!(decoded.capacity(), MAX_WAV_BYTES);
        assert_eq!(requested, MAX_WAV_BYTES, "the observer must see the decode buffer");
        assert_eq!(decode_bounded_audio_base64("Y = Q\t=\r\n").unwrap(), b"a");
        assert_eq!(decode_bounded_audio_base64("Y").unwrap_err().to_string(), "invalid argument: Invalid base64 value");
    }

    #[test]
    fn audio_preflight_rejections_only_allocate_small_diagnostics() {
        let over_cap = "A".repeat(MAX_WAV_BYTES / 3 * 4 + 3); // decodes to MAX_WAV_BYTES + 1
        let size = "invalid argument: audio: input size 16777217 bytes exceeds limit (16777216 bytes)";
        let bad_format = r#"unsupported: unsupported input_audio format "mp3" (supported: "wav")"#;
        let remote = "unsupported: remote audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)";
        let file = "unsupported: file:// audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)";
        let bad_mime = "invalid argument: unsupported audio URI format: data:audio/mp3;base64 (expected data:audio/wav;base64,...)";

        let assert_small = |(result, bytes): (Result<Vec<u8>>, usize), expected: &str| {
            assert_eq!(result.unwrap_err().to_string(), expected);
            // Count all requested bytes, including freed temporaries. The allowance is only
            // for the diagnostic. Both a lowercase copy and a decode reservation would be MiB.
            assert!(bytes <= 1024, "{expected}: {bytes} allocation bytes");
        };
        assert_small(requested_bytes(|| audio_bytes_from_input_audio(&over_cap, "wav")), size);
        assert_small(requested_bytes(|| audio_bytes_from_input_audio(&over_cap, "mp3")), bad_format);
        for (prefix, expected) in [
            ("data:audio/WAV;BASE64,", size),
            ("HTTPS://example.invalid/", remote),
            ("FILE:///tmp/", file),
            ("data:audio/mp3;base64,", bad_mime),
        ] {
            let input = format!("{prefix}{over_cap}");
            assert_small(requested_bytes(|| audio_bytes_from_data_uri(&input)), expected);
            assert_small(requested_bytes(|| audio_bytes_from_input_audio(&input, "wav")), expected);
        }
    }
}
