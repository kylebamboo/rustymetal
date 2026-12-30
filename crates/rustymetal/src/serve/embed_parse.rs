//! Shared multimodal `/v1/embeddings` request parsing, `data:` URI validation, pre-decode
//! token-budget verification, and `encoding_format` parsing for causal ([`super::embed`]) and
//! bidirectional encoder ([`super::encoder`]) servers.

use super::audio_parts;
use super::embed::EmbedEncodingFormat;
use super::engine::{AudioFront, VisionFront};
use super::media::{MAX_IMAGES_PER_REQUEST, MAX_VIDEO_FRAMES, VIDEO_SLOT_ERROR, image_bytes_from_url, is_encoded_video_reference};
use crate::audio::{MAX_AUDIO_CLIPS_PER_REQUEST, audio_bytes_from_data_uri, audio_bytes_from_input_audio};
use crate::embed::{MediaSpan, concat_frame_embeds, expand_media_placeholders};
use crate::image::{self, Format};
use crate::json::Json;
use crate::mmproj::Modality;
use crate::tokenizer::{Tokenizer, base64_decoded_len, decode_base64_with_capacity};
use crate::video::{
    ENCODED_SIZE_ERROR, EncodedVideo, MAX_ENCODED, MAX_TOTAL_PIXELS, PNG_SIGNATURE, UNSUPPORTED_FORMAT_ERROR,
    is_animated_gif, is_animated_png, lease::VideoPrepLease,
};
use crate::vision::media::{MediaStore, NO_AUDIO_PROJECTOR as MEDIA_NO_AUDIO, NO_PROJECTOR, PendingAudio, PendingImage};
use crate::{Array, Error, Result};

/// HTTP error tuple `(status, error_type, message)` and audio refusal string.
pub type HttpErr = (u16, &'static str, String);
pub const NO_AUDIO_PROJECTOR: &str = MEDIA_NO_AUDIO;

/// One prepared vision/video or audio span inside an embedding request item.
pub struct PendingMediaSpan {
    pub modality: Modality,
    pub start: usize,
    pub end: usize,
    pub frames: Vec<PendingImage>,
    pub audio: Option<PendingAudio>,
    // Drop after the prepared frames and audio.
    _video_lease: Option<VideoPrepLease>,
}

/// One parsed embedding request item ready to execute on the model owner thread.
pub struct ParsedEmbedInput {
    pub tokens: Vec<u32>,
    pub spans: Vec<PendingMediaSpan>,
}

impl ParsedEmbedInput {
    pub fn text_only(tokens: Vec<u32>) -> Self { Self { tokens, spans: Vec::new() } }
}

fn bad(m: impl Into<String>) -> HttpErr { (400, "invalid_request_error", m.into()) }
fn media_error(err: Error) -> HttpErr {
    match err {
        Error::InvalidArgument(m) | Error::Format(m) | Error::Unsupported(m)
            if m == VIDEO_SLOT_ERROR || m.starts_with("video: ") => bad(m),
        err => bad(err.to_string()),
    }
}

fn ctx_err(len: usize, limit: usize) -> HttpErr {
    (400, "context_length_exceeded", format!("multimodal sequence length {len} exceeds max_position_embeddings {limit}"))
}

/// Parse `"encoding_format"` consistently across causal and bidirectional `/v1/embeddings`.
pub fn parse_encoding_format(root: &Json) -> std::result::Result<EmbedEncodingFormat, HttpErr> {
    match root.get("encoding_format").filter(|v| !v.is_null()) {
        None => Ok(EmbedEncodingFormat::Float),
        Some(v) => match v.as_str() {
            Some("float") => Ok(EmbedEncodingFormat::Float),
            Some("base64") => Ok(EmbedEncodingFormat::Base64),
            Some(other) => Err(bad(format!("unsupported \"encoding_format\" {other:?} (expected \"float\" or \"base64\")"))),
            None => Err(bad("\"encoding_format\" must be a string")),
        },
    }
}

/// Decode a `data:image/...;base64,...` URI for `/v1/embeddings`, refusing `http(s)://`,
/// `file://`, and non-`data:` strings fail-closed.
pub fn image_bytes_from_data_uri(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    if trimmed.is_empty() { return Err(Error::InvalidArgument("image_url without a url".into())); }
    let starts_with = |prefix: &str| trimmed.get(..prefix.len()).is_some_and(|s| s.eq_ignore_ascii_case(prefix));
    if starts_with("http://") || starts_with("https://") {
        return Err(Error::Unsupported("remote image URLs are not supported: send the image as a data: URI (data:image/png;base64,...)".into()));
    }
    if starts_with("file://") {
        return Err(Error::Unsupported("file:// image URLs are not supported: send the image as a data: URI".into()));
    }
    if !trimmed.starts_with("data:") {
        let message = if is_encoded_video_reference(trimmed) {
            VIDEO_SLOT_ERROR
        } else {
            "image input must be a data:image/...;base64,... URI"
        };
        return Err(Error::InvalidArgument(message.into()));
    }
    image_bytes_from_url(trimmed)
}

#[derive(Clone, Copy)]
enum EncodedKind { Avi, Gif, Apng }

enum VideoFrame<'a> {
    Image(Vec<u8>),
    Encoded { base64: &'a str, kind: EncodedKind },
}
enum RawPart<'a> { Text(String), Image(Vec<u8>), Video(Vec<VideoFrame<'a>>), Audio(Vec<u8>) }
enum MediaBlob<'a> { Image(Vec<u8>), Video(Vec<VideoFrame<'a>>), Audio(Vec<u8>) }

fn extract_url_field(v: &Json) -> Option<&str> {
    match v { Json::String(s) => Some(s.as_str()), Json::Object(_) => v.get("url").and_then(Json::as_str), _ => None }
}

fn parse_input_audio_value(v: &Json) -> std::result::Result<Vec<u8>, HttpErr> {
    let (data, format) = audio_parts::input_audio_fields(v).map_err(bad)?;
    audio_bytes_from_input_audio(data, format).map_err(|e| bad(e.to_string()))
}

// The borrowed probe follows the shared base64 decoder's digit and padding rules.
fn probe_base64(input: &str) -> impl Iterator<Item = u8> + '_ {
    let mut digits = input.bytes()
        .filter(|b| !matches!(b, b'=' | b'\n' | b'\r' | b' ' | b'\t'))
        .map_while(|b| Some(match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }));
    let (mut pending, mut bits) = (0u32, 0);
    std::iter::from_fn(move || {
        while bits < 8 {
            pending = (pending << 6) | u32::from(digits.next()?);
            bits += 6;
        }
        bits -= 8;
        Some((pending >> bits) as u8)
    })
}

fn parse_video_frames_array(arr: &[Json]) -> std::result::Result<Vec<VideoFrame<'_>>, HttpErr> {
    if arr.is_empty() { return Err(bad("video input must contain at least 1 frame")); }
    if arr.len() > MAX_VIDEO_FRAMES {
        return Err(bad(format!("video input has {} frames (at most {MAX_VIDEO_FRAMES})", arr.len())));
    }
    arr.iter().enumerate().map(|(i, item)| {
        let url = extract_url_field(item)
            .ok_or_else(|| bad(format!("video_frames[{i}] must be a data: URI string or {{\"url\": ...}} object")))?;
        let url = url.trim();
        if let Some((head, base64)) = url.split_once(',') {
            let avi = head.eq_ignore_ascii_case("data:video/x-msvideo;base64");
            let image = head.get(..11).is_some_and(|p| p.eq_ignore_ascii_case("data:image/"));
            let apng = head.eq_ignore_ascii_case("data:image/apng;base64");
            let kind = if (avi || image) && is_animated_gif(probe_base64(base64)) {
                if !head.eq_ignore_ascii_case("data:image/gif;base64") {
                    return Err(bad("video: animated GIF must use data:image/gif;base64,... URI"));
                }
                Some(EncodedKind::Gif)
            } else if avi {
                Some(EncodedKind::Avi)
            } else if apng {
                Some(EncodedKind::Apng)
            } else if head.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("data:"))
                && is_animated_png(probe_base64(base64))
            {
                if !head.eq_ignore_ascii_case("data:image/png;base64") {
                    return Err(bad("video: animated PNG must use data:image/png;base64,... or data:image/apng;base64,... URI"));
                }
                Some(EncodedKind::Apng)
            } else {
                None
            };
            if let Some(kind) = kind {
                if !avi && arr.len() != 1 {
                    return Err(bad("video: encoded video must be the only entry in its video_frames part"));
                }
                return Ok(VideoFrame::Encoded { base64, kind });
            }
        }
        if is_encoded_video_reference(url) {
            return Err(bad(UNSUPPORTED_FORMAT_ERROR));
        }
        image_bytes_from_data_uri(url).map(VideoFrame::Image).map_err(media_error)
    }).collect()
}

fn is_typed_part(v: &Json) -> bool {
    v.as_object().is_some() && v.get("type").and_then(Json::as_str).is_some()
}

fn parse_typed_part<'a>(part: &'a Json, out: &mut Vec<RawPart<'a>>) -> std::result::Result<(), HttpErr> {
    match part.get("type").and_then(Json::as_str).unwrap_or("") {
        ty @ ("text" | "input_text") => {
            let s = part.get("text").and_then(Json::as_str).ok_or_else(|| bad(format!("part type {ty:?} requires string \"text\"")))?;
            out.push(RawPart::Text(s.to_string()));
        }
        "image_url" => {
            let url = part.get("image_url").and_then(extract_url_field)
                .ok_or_else(|| bad("image_url part requires \"image_url\" string or {\"url\": ...}"))?;
            out.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(media_error)?));
        }
        "input_image" => {
            let url = part.get("image_url").and_then(extract_url_field)
                .or_else(|| part.get("input_image").and_then(extract_url_field))
                .or_else(|| part.get("url").and_then(Json::as_str))
                .ok_or_else(|| bad("input_image part requires \"image_url\" or \"input_image\" data: URI"))?;
            out.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(media_error)?));
        }
        "video_frames" => {
            let arr = part.get("video_frames").or_else(|| part.get("frames")).and_then(Json::as_array)
                .ok_or_else(|| bad("video_frames part requires array \"video_frames\""))?;
            out.push(RawPart::Video(parse_video_frames_array(arr)?));
        }
        "input_audio" => {
            let val = part.get("input_audio").unwrap_or(part);
            out.push(RawPart::Audio(parse_input_audio_value(val)?));
        }
        "audio_url" => {
            let url = audio_parts::audio_url_field(part)
                .ok_or_else(|| bad("audio_url part requires \"audio_url\" string or {\"url\": ...}"))?;
            out.push(RawPart::Audio(audio_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))?));
        }
        "input_video" | "video_url" => return Err(bad(VIDEO_SLOT_ERROR)),
        other => return Err(bad(format!("unsupported embedding input part type {other:?}"))),
    }
    Ok(())
}

fn parse_typed_parts(items: &[Json]) -> std::result::Result<Vec<RawPart<'_>>, HttpErr> {
    let mut parts = Vec::with_capacity(items.len());
    for p in items { parse_typed_part(p, &mut parts)?; }
    Ok(parts)
}

fn parse_object_parts(obj: &Json) -> std::result::Result<Vec<RawPart<'_>>, HttpErr> {
    if obj.get("type").and_then(Json::as_str).is_some() { return parse_typed_parts(std::slice::from_ref(obj)); }
    if ["input_video", "video_url"].iter().any(|key| obj.get(key).is_some_and(|v| !v.is_null())) {
        return Err(bad(VIDEO_SLOT_ERROR));
    }
    if let Some(content) = obj.get("content") {
        if let Some(arr) = content.as_array() {
            if arr.is_empty() { return Err(bad("\"content\" array must not be empty")); }
            return parse_typed_parts(arr);
        }
        return content.as_str().map(|s| vec![RawPart::Text(s.to_string())])
            .ok_or_else(|| bad("\"content\" must be a string or array of typed parts"));
    }
    let mut parts = Vec::new();
    if let Some(t) = obj.get("text").filter(|v| !v.is_null()) {
        parts.push(RawPart::Text(t.as_str().ok_or_else(|| bad("\"text\" must be a string"))?.to_string()));
    }
    for key in ["image_url", "input_image"] {
        if let Some(v) = obj.get(key).filter(|v| !v.is_null()) {
            let url = extract_url_field(v).ok_or_else(|| bad(format!("\"{key}\" must be a data: URI string or {{\"url\": ...}}")))?;
            parts.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(media_error)?));
        }
    }
    if let Some(v) = obj.get("video_frames").filter(|v| !v.is_null()) {
        let arr = v.as_array().ok_or_else(|| bad("\"video_frames\" must be an array"))?;
        parts.push(RawPart::Video(parse_video_frames_array(arr)?));
    }
    if let Some(v) = obj.get("input_audio").filter(|v| !v.is_null()) {
        parts.push(RawPart::Audio(parse_input_audio_value(v)?));
    }
    if let Some(v) = obj.get("audio_url").filter(|v| !v.is_null()) {
        let url = extract_url_field(v).ok_or_else(|| bad("\"audio_url\" must be a data: URI string or {\"url\": ...}"))?;
        parts.push(RawPart::Audio(audio_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))?));
    }
    if parts.is_empty() {
        return Err(bad("embedding input object must contain \"text\", \"image_url\", \"input_image\", \"video_frames\", \"input_audio\", \"audio_url\", or \"content\""));
    }
    Ok(parts)
}

fn parse_token_array(arr: &[Json], vocab: usize) -> std::result::Result<Vec<u32>, String> {
    if arr.is_empty() { return Err("token array input must not be empty".into()); }
    arr.iter().enumerate().map(|(i, item)| {
        let u = item.as_u64().ok_or_else(|| format!("token array element [{i}] must be a non-negative integer"))?;
        let id = u32::try_from(u).map_err(|_| format!("token ID {u} overflows u32"))?;
        if (id as usize) >= vocab { return Err(format!("token ID {id} out of vocabulary range 0..{vocab}")); }
        Ok(id)
    }).collect()
}

enum RawItem<'a> { Text(String), Ids(Vec<u32>), Parts(Vec<RawPart<'a>>) }
enum PlannedItem<'a> {
    TextOnly(Vec<u32>),
    Media {
        tokens: Vec<u32>,
        span_bounds: Vec<(Modality, usize, usize)>,
        media_blobs: Vec<MediaBlob<'a>>,
        contains_encoded: bool,
    },
}

fn missing_video_plan() -> HttpErr { (500, "server_error", "missing planned video clip".into()) }

fn plan_parts_item<'a>(
    parts: Vec<RawPart<'a>>, tok: &Tokenizer, max_seq: usize, add_special: bool,
    vision: Option<&VisionFront>, audio: Option<&AudioFront>, clip: Option<&EncodedVideo<'_>>,
) -> std::result::Result<PlannedItem<'a>, HttpErr> {
    if parts.iter().all(|p| matches!(p, RawPart::Text(_))) {
        let text: String = parts.into_iter().filter_map(|p| match p { RawPart::Text(s) => Some(s), _ => None }).collect();
        let ids = tok.encode(&text, add_special).map_err(|e| bad(e.to_string()))?;
        if ids.is_empty() { return Err(bad("embedding \"input\" string encoded to 0 tokens")); }
        return if ids.len() > max_seq { Err(ctx_err(ids.len(), max_seq)) } else { Ok(PlannedItem::TextOnly(ids)) };
    }
    let has_vis = parts.iter().any(|p| matches!(p, RawPart::Image(_) | RawPart::Video(_)));
    let has_aud = parts.iter().any(|p| matches!(p, RawPart::Audio(_)));
    if has_vis && vision.is_none() { return Err(bad(NO_PROJECTOR)); }
    if has_aud && audio.is_none() { return Err(bad(NO_AUDIO_PROJECTOR)); }
    let (mut prompt, mut media_blobs, mut planned) = (String::new(), Vec::new(), Vec::new());
    let mut contains_encoded = false;
    for p in parts {
        match p {
            RawPart::Text(s) => prompt.push_str(&s),
            RawPart::Image(b) => {
                let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
                let n = vis.store.plan(&b).map_err(|e| bad(e.to_string()))?;
                prompt.push_str(&vis.marker);
                media_blobs.push(MediaBlob::Image(b));
                planned.push((Modality::Vision, n));
            }
            RawPart::Video(frames) => {
                let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
                let mut span_toks = 0usize;
                for file in &frames {
                    let n = match file {
                        VideoFrame::Image(bytes) => vis.store.plan_frames(bytes, MAX_VIDEO_FRAMES)
                            .map_err(|e| bad(e.to_string()))?.1,
                        VideoFrame::Encoded { .. } => {
                            contains_encoded = true;
                            vis.store.plan_encoded_video(clip.ok_or_else(missing_video_plan)?, 0).map_err(media_error)?
                        }
                    };
                    span_toks = span_toks.checked_add(n).ok_or_else(|| bad("multimodal token count overflow"))?;
                }
                prompt.push_str(&vis.marker);
                media_blobs.push(MediaBlob::Video(frames));
                planned.push((Modality::Vision, span_toks));
            }
            RawPart::Audio(b) => {
                let aud = audio.ok_or_else(|| bad(NO_AUDIO_PROJECTOR))?;
                let n = aud.store.plan_audio(&b).map_err(|e| bad(e.to_string()))?;
                prompt.push_str(&aud.marker);
                media_blobs.push(MediaBlob::Audio(b));
                planned.push((Modality::Audio, n));
            }
        }
    }
    let raw_tokens = tok.encode(&prompt, add_special).map_err(|e| bad(e.to_string()))?;
    let vis_m = vision.map(|v| v.store.marker_ids());
    let aud_m = audio.and_then(|a| a.store.audio_marker_ids());
    let (tokens, span_bounds) = expand_media_placeholders(&raw_tokens, vis_m, aud_m, &planned, max_seq)
        .map_err(|e| { let m = e.to_string(); if m.contains("exceeds max_position_embeddings") { (400, "context_length_exceeded", m) } else { bad(m) } })?;
    Ok(PlannedItem::Media { tokens, span_bounds, media_blobs, contains_encoded })
}

/// Parse OpenAI / Jina multimodal `"input"` (vision-only front compatibility wrapper).
pub fn parse_embed_inputs(
    val: Option<&Json>, tok: &Tokenizer, max_seq: usize, add_special: bool, vision: Option<&VisionFront>,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr> {
    parse_embed_inputs_media_with_check(val, tok, max_seq, add_special, vision, None, |_| Ok(()))
}

/// Like [`parse_embed_inputs`], invoking `check_lens` strictly between Phase 2 (`plan`) and Phase 3 (`prepare`).
pub fn parse_embed_inputs_with_check<F>(
    val: Option<&Json>, tok: &Tokenizer, max_seq: usize, add_special: bool, vision: Option<&VisionFront>, check_lens: F,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr>
where
    F: FnOnce(&[usize]) -> std::result::Result<(), HttpErr>,
{
    parse_embed_inputs_media_with_check(val, tok, max_seq, add_special, vision, None, check_lens)
}

/// Causal-only pre-decode admission guards applied strictly before media header plan / decode.
pub(super) struct CausalEmbedGuards<'a> {
    pub max_seq: usize,
    pub host_refusal: Option<&'a str>,
    pub missing_model_max_pos: bool,
}

/// Parse multimodal `/v1/embeddings` `"input"` supporting text, images, video frames, and WAV audio,
/// checking request-wide media caps, header-only token budgets, and `check_lens` BEFORE decoding.
pub fn parse_embed_inputs_media_with_check<F>(
    val: Option<&Json>, tok: &Tokenizer, max_seq: usize, add_special: bool,
    vision: Option<&VisionFront>, audio: Option<&AudioFront>, check_lens: F,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr>
where
    F: FnOnce(&[usize]) -> std::result::Result<(), HttpErr>,
{
    let guards = CausalEmbedGuards { max_seq, host_refusal: None, missing_model_max_pos: false };
    parse_embed_inputs_media_inner(val, tok, guards, add_special, vision, audio, check_lens)
}

pub(super) fn parse_embed_inputs_causal(
    val: Option<&Json>, tok: &Tokenizer, guards: CausalEmbedGuards<'_>, add_special: bool,
    vision: Option<&VisionFront>, audio: Option<&AudioFront>,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr> {
    parse_embed_inputs_media_inner(val, tok, guards, add_special, vision, audio, |_| Ok(()))
}

fn parse_embed_inputs_media_inner<F>(
    val: Option<&Json>, tok: &Tokenizer, guards: CausalEmbedGuards<'_>, add_special: bool,
    vision: Option<&VisionFront>, audio: Option<&AudioFront>, check_lens: F,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr>
where
    F: FnOnce(&[usize]) -> std::result::Result<(), HttpErr>,
{
    let Some(v) = val.filter(|x| !x.is_null()) else { return Err(bad("missing \"input\" field")); };
    let vocab = tok.vocab_size().max(1);
    let raw_items: Vec<RawItem<'_>> = match v {
        Json::String(s) => vec![RawItem::Text(s.clone())],
        Json::Object(_) => vec![RawItem::Parts(parse_object_parts(v)?)],
        Json::Array(items) if items.is_empty() => return Err(bad("\"input\" array must not be empty")),
        Json::Array(items) if items.first().is_some_and(|x| x.as_u64().is_some()) => {
            vec![RawItem::Ids(parse_token_array(items, vocab).map_err(bad)?)]
        }
        Json::Array(items) if items.iter().all(is_typed_part) => vec![RawItem::Parts(parse_typed_parts(items)?)],
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                match item {
                    Json::String(s) => out.push(RawItem::Text(s.clone())),
                    Json::Object(_) => out.push(RawItem::Parts(parse_object_parts(item)?)),
                    Json::Array(sub) if sub.is_empty() => return Err(bad(format!("input[{idx}] array must not be empty"))),
                    Json::Array(sub) if sub.iter().all(is_typed_part) => out.push(RawItem::Parts(parse_typed_parts(sub)?)),
                    Json::Array(sub) => out.push(RawItem::Ids(parse_token_array(sub, vocab).map_err(|e| bad(format!("input[{idx}]: {e}")))?)),
                    _ => return Err(bad(format!("input[{idx}] must be a string, token ID array, or multimodal object"))),
                }
            }
            out
        }
        _ => return Err(bad("\"input\" must be a string, multimodal object, array of items, or array of token IDs")),
    };
    let (mut standalone_images, mut total_video_frames, mut total_audio) = (0usize, 0usize, 0usize);
    let mut encoded_payload = None;
    for it in &raw_items {
        if let RawItem::Parts(ps) = it {
            for p in ps {
                match p {
                    RawPart::Image(_) => standalone_images = standalone_images.saturating_add(1),
                    RawPart::Video(fs) => {
                        total_video_frames = total_video_frames.saturating_add(fs.len());
                        for f in fs {
                            if let VideoFrame::Encoded { base64, kind } = *f
                                && encoded_payload.replace((base64, kind)).is_some()
                            {
                                return Err(bad("at most one encoded video clip is supported per request"));
                            }
                        }
                    }
                    RawPart::Audio(_) => total_audio = total_audio.saturating_add(1),
                    RawPart::Text(_) => {}
                }
            }
        }
    }
    if standalone_images > MAX_IMAGES_PER_REQUEST {
        return Err(bad(format!("{standalone_images} images in one request (at most {MAX_IMAGES_PER_REQUEST})")));
    }
    // Reject an oversized list before inspecting any media headers.
    check_frame_budget(standalone_images, total_video_frames)?;
    if total_audio > MAX_AUDIO_CLIPS_PER_REQUEST {
        return Err(bad(format!("{total_audio} audio clips in one request (at most {MAX_AUDIO_CLIPS_PER_REQUEST})")));
    }
    if standalone_images > 0 || total_video_frames > 0 || total_audio > 0 {
        if let Some(msg) = guards.host_refusal {
            return Err(bad(msg));
        }
        if guards.missing_model_max_pos {
            return Err(bad("multimodal causal embedding requires positive max_position_embeddings metadata"));
        }
    }
    if total_video_frames > 0 {
        vision.filter(|vis| vis.store.config().is_some()).ok_or_else(|| bad(NO_PROJECTOR))?;
    }
    let mut lease = None;
    let encoded = if let Some((base64, kind)) = encoded_payload {
        let len = base64_decoded_len(base64).map_err(|e| bad(format!("Invalid base64 value: {e}")))?;
        if len > MAX_ENCODED {
            return Err(bad(ENCODED_SIZE_ERROR));
        }
        lease = Some(VideoPrepLease::acquire()
            .ok_or_else(|| (429, "rate_limit_error", "server video preparation budget is full".into()))?);
        let bytes = decode_base64_with_capacity(base64, len).map_err(|e| bad(format!("Invalid base64 value: {e}")))?;
        let png = bytes.starts_with(PNG_SIGNATURE);
        let gif = matches!(bytes.get(..6), Some(b"GIF87a" | b"GIF89a"));
        match kind {
            EncodedKind::Avi if png || gif => return Err(bad(UNSUPPORTED_FORMAT_ERROR)),
            EncodedKind::Apng if !png => return Err(bad(UNSUPPORTED_FORMAT_ERROR)),
            _ => {}
        }
        Some(bytes)
    } else {
        None
    };
    let clip = encoded.as_ref().map(EncodedVideo::parse_buffer).transpose().map_err(media_error)?;
    if total_video_frames > 0 {
        check_expanded_visual_budget(&raw_items, standalone_images, total_video_frames, clip.as_ref())?;
    }
    let max_seq = guards.max_seq;
    let mut planned = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        match item {
            RawItem::Text(s) => {
                let ids = tok.encode(&s, add_special).map_err(|e| bad(e.to_string()))?;
                if ids.is_empty() { return Err(bad("embedding \"input\" string encoded to 0 tokens")); }
                if ids.len() > max_seq { return Err(ctx_err(ids.len(), max_seq)); }
                planned.push(PlannedItem::TextOnly(ids));
            }
            RawItem::Ids(ids) => {
                if ids.len() > max_seq { return Err(ctx_err(ids.len(), max_seq)); }
                planned.push(PlannedItem::TextOnly(ids));
            }
            RawItem::Parts(parts) => planned.push(plan_parts_item(parts, tok, max_seq, add_special, vision, audio, clip.as_ref())?),
        }
    }
    let lens: Vec<usize> = planned.iter().map(|it| match it {
        PlannedItem::TextOnly(t) | PlannedItem::Media { tokens: t, .. } => t.len(),
    }).collect();
    check_lens(&lens)?;

    // Complete the encoded clip before preparing any other part. Its visitor reserves handles only
    // after every frame succeeds, so late corrupt entropy cannot publish handles for any part.
    let mut prepared_clip = if let Some(clip) = &clip {
        let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
        let prompt_len = planned.iter().find_map(|item| match item {
            PlannedItem::Media { tokens, contains_encoded: true, .. } => Some(tokens.len()),
            _ => None,
        }).ok_or_else(missing_video_plan)?;
        Some(vis.store.prepare_encoded_video(clip, prompt_len).map_err(media_error)?)
    } else {
        None
    };
    drop(encoded);

    let mut out = Vec::with_capacity(planned.len());
    for item in planned {
        match item {
            PlannedItem::TextOnly(tokens) => out.push(ParsedEmbedInput::text_only(tokens)),
            PlannedItem::Media { tokens, span_bounds, media_blobs, .. } => {
                let mut spans = Vec::with_capacity(media_blobs.len());
                for (blob, (modality, start, end)) in media_blobs.into_iter().zip(span_bounds) {
                    match blob {
                        MediaBlob::Image(bytes) => {
                            let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
                            let (frame, _) = vis.store.prepare(&bytes).map_err(|e| bad(e.to_string()))?;
                            spans.push(PendingMediaSpan { modality, start, end, frames: vec![frame], audio: None, _video_lease: None });
                        }
                        MediaBlob::Video(files) => {
                            let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
                            let mut video_lease = None;
                            let mut frames = Vec::new();
                            for file in files {
                                match file {
                                    VideoFrame::Image(bytes) => {
                                        let prepared = vis.store.prepare_frames(&bytes, MAX_VIDEO_FRAMES).map_err(|e| bad(e.to_string()))?;
                                        frames.extend(prepared.into_iter().map(|(frame, _)| frame));
                                    }
                                    VideoFrame::Encoded { .. } => {
                                        let clip_frames = prepared_clip.take().ok_or_else(missing_video_plan)?;
                                        if frames.is_empty() {
                                            frames = clip_frames;
                                        } else {
                                            frames.extend(clip_frames);
                                        }
                                        video_lease = lease.take();
                                    }
                                }
                            }
                            spans.push(PendingMediaSpan { modality, start, end, frames, audio: None, _video_lease: video_lease });
                        }
                        MediaBlob::Audio(ab) => {
                            let aud = audio.ok_or_else(|| bad(NO_AUDIO_PROJECTOR))?;
                            let (p, _) = aud.store.prepare_audio(&ab).map_err(|e| bad(e.to_string()))?;
                            spans.push(PendingMediaSpan { modality, start, end, frames: Vec::new(), audio: Some(p), _video_lease: None });
                        }
                    }
                }
                out.push(ParsedEmbedInput { tokens, spans });
            }
        }
    }
    Ok(out)
}

fn check_frame_budget(images: usize, video_frames: usize) -> std::result::Result<(), HttpErr> {
    if video_frames > MAX_VIDEO_FRAMES {
        return Err(bad(format!("video input has {video_frames} frames (at most {MAX_VIDEO_FRAMES})")));
    }
    let total = images + video_frames;
    if total > MAX_VIDEO_FRAMES {
        return Err(bad(format!("{total} media frames in one request (at most {MAX_VIDEO_FRAMES})")));
    }
    Ok(())
}

fn check_expanded_visual_budget(
    items: &[RawItem<'_>], images: usize, mut frames: usize, clip: Option<&EncodedVideo<'_>>,
) -> std::result::Result<(), HttpErr> {
    let mut pixels = 0usize;
    if let Some(clip) = clip {
        let (w, h) = clip.dimensions();
        pixels = w as usize * h as usize * clip.frame_count();
        frames += clip.frame_count() - 1;
        if images + frames > MAX_VIDEO_FRAMES {
            return Err(bad("video: frame count exceeds 32"));
        }
    }
    for item in items {
        let RawItem::Parts(parts) = item else { continue };
        for part in parts {
            match part {
                RawPart::Image(bytes) if clip.is_some() => {
                    let (w, h) = image::dimensions(bytes).map_err(|e| bad(e.to_string()))?;
                    pixels = pixels.saturating_add(w.saturating_mul(h));
                }
                RawPart::Video(files) => {
                    for file in files {
                        let VideoFrame::Image(bytes) = file else { continue };
                        if clip.is_some() || image::detect(bytes) == Format::WebP {
                            let info = image::info(bytes).map_err(|e| bad(e.to_string()))?;
                            frames = frames.saturating_add(info.frame_count - 1);
                            pixels = pixels.saturating_add(
                                info.width.saturating_mul(info.height).saturating_mul(info.frame_count),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if clip.is_some() {
        if images.saturating_add(frames) > MAX_VIDEO_FRAMES {
            return Err(bad("video: frame count exceeds 32"));
        }
        if pixels > MAX_TOTAL_PIXELS {
            return Err(bad("video: total pixels exceed 8388608"));
        }
    }
    check_frame_budget(images, frames)
}

/// One materialized vision/video/audio span tuple `(modality, start, end, embeds)`.
pub type MaterializedSpan = (Modality, usize, usize, Array);

/// Ensure all prepared vision/audio spans are encoded on the model thread and return one
/// `[span_tokens, hidden_size]` `Array` per span.
pub fn materialize_span_arrays(store: &MediaStore, spans: &mut [PendingMediaSpan]) -> Result<Vec<MaterializedSpan>> {
    let mut out = Vec::with_capacity(spans.len());
    for sp in spans {
        if let Some(aud) = sp.audio.as_mut() {
            store.ensure_audio(aud)?;
            let e = aud.entry.as_ref().ok_or_else(|| Error::Internal("prepared audio missing MediaEntry after ensure".into()))?;
            out.push((sp.modality, sp.start, sp.end, e.embeds.clone()));
            continue;
        }
        for frame in &mut sp.frames {
            store.ensure(frame)?;
        }
        let mut refs = Vec::with_capacity(sp.frames.len());
        for frame in &sp.frames {
            let e = frame.entry.as_ref().ok_or_else(|| Error::Internal("prepared image missing MediaEntry after ensure".into()))?;
            refs.push(&e.embeds);
        }
        out.push((sp.modality, sp.start, sp.end, concat_frame_embeds(&refs)?));
    }
    Ok(out)
}

/// Borrow materialized span tuples as [`MediaSpan`] slices for `embed_inputs_embeds`.
pub fn as_media_spans(materialized: &[MaterializedSpan]) -> Vec<MediaSpan<'_>> {
    materialized
        .iter()
        .map(|(modality, start, end, embeds)| MediaSpan { modality: *modality, start: *start, end: *end, embeds })
        .collect()
}
