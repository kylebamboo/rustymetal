//! Shared multimodal `/v1/embeddings` request parsing, `data:` URI validation, pre-decode
//! token-budget verification, and `encoding_format` parsing for causal ([`super::embed`]) and
//! bidirectional encoder ([`super::encoder`]) servers.

use super::embed::EmbedEncodingFormat;
use super::engine::VisionFront;
use super::media::{MAX_IMAGES_PER_REQUEST, MAX_VIDEO_FRAMES, image_bytes_from_url};
use crate::embed::{MediaSpan, concat_frame_embeds, expand_vision_placeholders};
use crate::json::Json;
use crate::mmproj::Modality;
use crate::tokenizer::Tokenizer;
use crate::vision::media::{MediaStore, NO_PROJECTOR, PendingImage};
use crate::{Array, Error, Result};

/// HTTP error tuple `(status, error_type, message)` and audio refusal string.
pub type HttpErr = (u16, &'static str, String);
pub const NO_AUDIO_PROJECTOR: &str =
    "audio input is not supported - hint: if this is unexpected, you may need to provide an audio --mmproj";

/// One prepared vision/video span inside an embedding request item.
pub struct PendingMediaSpan {
    pub modality: Modality,
    pub start: usize,
    pub end: usize,
    pub frames: Vec<PendingImage>,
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
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("http://") || low.starts_with("https://") {
        return Err(Error::Unsupported("remote image URLs are not supported: send the image as a data: URI (data:image/png;base64,...)".into()));
    }
    if low.starts_with("file://") {
        return Err(Error::Unsupported("file:// image URLs are not supported: send the image as a data: URI".into()));
    }
    if !trimmed.starts_with("data:") {
        return Err(Error::InvalidArgument("image input must be a data:image/...;base64,... URI".into()));
    }
    image_bytes_from_url(trimmed)
}

enum RawPart { Text(String), Image(Vec<u8>), Video(Vec<Vec<u8>>) }

fn extract_url_field(v: &Json) -> Option<&str> {
    match v { Json::String(s) => Some(s.as_str()), Json::Object(_) => v.get("url").and_then(Json::as_str), _ => None }
}

fn parse_video_frames_array(arr: &[Json]) -> std::result::Result<Vec<Vec<u8>>, HttpErr> {
    if arr.is_empty() { return Err(bad("video input must contain at least 1 frame")); }
    if arr.len() > MAX_VIDEO_FRAMES {
        return Err(bad(format!("video input has {} frames (at most {MAX_VIDEO_FRAMES})", arr.len())));
    }
    arr.iter().enumerate().map(|(i, item)| {
        let url = extract_url_field(item)
            .ok_or_else(|| bad(format!("video_frames[{i}] must be a data: URI string or {{\"url\": ...}} object")))?;
        image_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))
    }).collect()
}

fn is_typed_part(v: &Json) -> bool {
    v.as_object().is_some() && v.get("type").and_then(Json::as_str).is_some()
}

fn parse_typed_part(part: &Json, out: &mut Vec<RawPart>) -> std::result::Result<(), HttpErr> {
    match part.get("type").and_then(Json::as_str).unwrap_or("") {
        ty @ ("text" | "input_text") => {
            let s = part.get("text").and_then(Json::as_str).ok_or_else(|| bad(format!("part type {ty:?} requires string \"text\"")))?;
            out.push(RawPart::Text(s.to_string()));
        }
        "image_url" => {
            let url = part.get("image_url").and_then(extract_url_field)
                .ok_or_else(|| bad("image_url part requires \"image_url\" string or {\"url\": ...}"))?;
            out.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))?));
        }
        "input_image" => {
            let url = part.get("image_url").and_then(extract_url_field)
                .or_else(|| part.get("input_image").and_then(extract_url_field))
                .or_else(|| part.get("url").and_then(Json::as_str))
                .ok_or_else(|| bad("input_image part requires \"image_url\" or \"input_image\" data: URI"))?;
            out.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))?));
        }
        "video_frames" => {
            let arr = part.get("video_frames").or_else(|| part.get("frames")).and_then(Json::as_array)
                .ok_or_else(|| bad("video_frames part requires array \"video_frames\""))?;
            out.push(RawPart::Video(parse_video_frames_array(arr)?));
        }
        "input_audio" | "audio_url" => return Err(bad(NO_AUDIO_PROJECTOR)),
        other => return Err(bad(format!("unsupported embedding input part type {other:?}"))),
    }
    Ok(())
}

fn parse_typed_parts(items: &[Json]) -> std::result::Result<Vec<RawPart>, HttpErr> {
    let mut parts = Vec::with_capacity(items.len());
    for p in items { parse_typed_part(p, &mut parts)?; }
    Ok(parts)
}

fn parse_object_parts(obj: &Json) -> std::result::Result<Vec<RawPart>, HttpErr> {
    if obj.get("type").and_then(Json::as_str).is_some() { return parse_typed_parts(std::slice::from_ref(obj)); }
    if obj.get("input_audio").is_some() || obj.get("audio_url").is_some() { return Err(bad(NO_AUDIO_PROJECTOR)); }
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
            parts.push(RawPart::Image(image_bytes_from_data_uri(url).map_err(|e| bad(e.to_string()))?));
        }
    }
    if let Some(v) = obj.get("video_frames").filter(|v| !v.is_null()) {
        let arr = v.as_array().ok_or_else(|| bad("\"video_frames\" must be an array"))?;
        parts.push(RawPart::Video(parse_video_frames_array(arr)?));
    }
    if parts.is_empty() {
        return Err(bad("embedding input object must contain \"text\", \"image_url\", \"input_image\", \"video_frames\", or \"content\""));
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

enum RawItem { Text(String), Ids(Vec<u32>), Parts(Vec<RawPart>) }

enum PlannedItem {
    TextOnly(Vec<u32>),
    Media { tokens: Vec<u32>, span_bounds: Vec<(usize, usize)>, media_blobs: Vec<Vec<Vec<u8>>> },
}

fn plan_parts_item(
    parts: Vec<RawPart>, tok: &Tokenizer, max_seq: usize, add_special: bool, vision: Option<&VisionFront>,
) -> std::result::Result<PlannedItem, HttpErr> {
    if parts.iter().all(|p| matches!(p, RawPart::Text(_))) {
        let text: String = parts.into_iter().filter_map(|p| match p { RawPart::Text(s) => Some(s), _ => None }).collect();
        let ids = tok.encode(&text, add_special).map_err(|e| bad(e.to_string()))?;
        if ids.is_empty() { return Err(bad("embedding \"input\" string encoded to 0 tokens")); }
        return if ids.len() > max_seq { Err(ctx_err(ids.len(), max_seq)) } else { Ok(PlannedItem::TextOnly(ids)) };
    }
    let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
    let mut prompt = String::new();
    let mut media_blobs: Vec<Vec<Vec<u8>>> = Vec::new();
    for p in parts {
        match p {
            RawPart::Text(s) => prompt.push_str(&s),
            RawPart::Image(b) => { prompt.push_str(&vis.marker); media_blobs.push(vec![b]); }
            RawPart::Video(frames) => { prompt.push_str(&vis.marker); media_blobs.push(frames); }
        }
    }
    let mut planned = Vec::with_capacity(media_blobs.len());
    for frames in &media_blobs {
        let mut span_toks = 0usize;
        for f in frames {
            let n = vis.store.plan(f).map_err(|e| bad(e.to_string()))?;
            span_toks = span_toks.checked_add(n).ok_or_else(|| bad("multimodal token count overflow"))?;
        }
        planned.push(span_toks);
    }
    let raw_tokens = tok.encode(&prompt, add_special).map_err(|e| bad(e.to_string()))?;
    let (tokens, span_bounds) = expand_vision_placeholders(&raw_tokens, vis.store.marker_ids(), &planned, max_seq)
        .map_err(|e| { let m = e.to_string(); if m.contains("exceeds max_position_embeddings") { (400, "context_length_exceeded", m) } else { bad(m) } })?;
    Ok(PlannedItem::Media { tokens, span_bounds, media_blobs })
}

/// Parse OpenAI / Jina multimodal `"input"` into prepared embedding items, checking image/frame
/// caps and `MediaStore::plan` token budgets against `max_seq` (`min(max_pos, ctx_size)`) before
/// decoding any pixels.
pub fn parse_embed_inputs(
    val: Option<&Json>, tok: &Tokenizer, max_seq: usize, add_special: bool, vision: Option<&VisionFront>,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr> {
    parse_embed_inputs_with_check(val, tok, max_seq, add_special, vision, |_| Ok(()))
}

/// Like [`parse_embed_inputs`], invoking `check_lens` on the planned post-expansion token lengths
/// strictly between Phase 2 (`MediaStore::plan`) and Phase 3 (`MediaStore::prepare` pixel decode).
pub fn parse_embed_inputs_with_check<F>(
    val: Option<&Json>, tok: &Tokenizer, max_seq: usize, add_special: bool, vision: Option<&VisionFront>, check_lens: F,
) -> std::result::Result<Vec<ParsedEmbedInput>, HttpErr>
where
    F: FnOnce(&[usize]) -> std::result::Result<(), HttpErr>,
{
    let Some(v) = val.filter(|x| !x.is_null()) else { return Err(bad("missing \"input\" field")); };
    let vocab = tok.vocab_size().max(1);
    let raw_items: Vec<RawItem> = match v {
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
    let (mut standalone_images, mut total_video_frames) = (0usize, 0usize);
    for it in &raw_items {
        if let RawItem::Parts(ps) = it {
            for p in ps {
                match p {
                    RawPart::Image(_) => standalone_images = standalone_images.saturating_add(1),
                    RawPart::Video(fs) => total_video_frames = total_video_frames.saturating_add(fs.len()),
                    RawPart::Text(_) => {}
                }
            }
        }
    }
    if standalone_images > MAX_IMAGES_PER_REQUEST {
        return Err(bad(format!("{standalone_images} images in one request (at most {MAX_IMAGES_PER_REQUEST})")));
    }
    if total_video_frames > MAX_VIDEO_FRAMES {
        return Err(bad(format!("video input has {total_video_frames} frames (at most {MAX_VIDEO_FRAMES})")));
    }
    let total_media = standalone_images.saturating_add(total_video_frames);
    if total_media > MAX_VIDEO_FRAMES {
        return Err(bad(format!("{total_media} media frames in one request (at most {MAX_VIDEO_FRAMES})")));
    }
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
            RawItem::Parts(parts) => planned.push(plan_parts_item(parts, tok, max_seq, add_special, vision)?),
        }
    }
    let lens: Vec<usize> = planned.iter().map(|it| match it {
        PlannedItem::TextOnly(t) | PlannedItem::Media { tokens: t, .. } => t.len(),
    }).collect();
    check_lens(&lens)?;
    let mut out = Vec::with_capacity(planned.len());
    for item in planned {
        match item {
            PlannedItem::TextOnly(tokens) => out.push(ParsedEmbedInput::text_only(tokens)),
            PlannedItem::Media { tokens, span_bounds, media_blobs } => {
                let vis = vision.ok_or_else(|| bad(NO_PROJECTOR))?;
                let mut spans = Vec::with_capacity(media_blobs.len());
                for (frames_bytes, (start, end)) in media_blobs.into_iter().zip(span_bounds) {
                    let prepared = frames_bytes.iter().map(|fb| vis.store.prepare(fb).map(|(p, _)| p).map_err(|e| bad(e.to_string())))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    spans.push(PendingMediaSpan { modality: Modality::Vision, start, end, frames: prepared });
                }
                out.push(ParsedEmbedInput { tokens, spans });
            }
        }
    }
    Ok(out)
}

/// One materialized vision/video span tuple `(modality, start, end, embeds)`.
pub type MaterializedSpan = (Modality, usize, usize, Array);

/// Ensure all prepared frames in `spans` are encoded on the model thread and return one
/// `[span_tokens, hidden_size]` `Array` per span (bit-identical per frame to single-image encode).
pub fn materialize_span_arrays(store: &MediaStore, spans: &mut [PendingMediaSpan]) -> Result<Vec<MaterializedSpan>> {
    let mut out = Vec::with_capacity(spans.len());
    for sp in spans {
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
