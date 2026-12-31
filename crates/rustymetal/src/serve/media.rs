//! Image input for chat requests (docs/VISION.md §5.1): image references to file bytes, and the
//! expansion of each rendered image placeholder token into the image's media token ids.

mod residency;
pub(super) mod tags;

pub use residency::{configure_vision, configure_vision_with_headroom};
pub(super) use residency::{vision_error_type, vision_props, vision_snapshot, vision_worker_error};

use super::wire::{MESSAGES_ALIAS, MESSAGES_V1};
use crate::json::Json;
use crate::vision::media::{MediaStore, NO_AUDIO_PROJECTOR, NO_PROJECTOR, PendingAudio, PendingImage};
use crate::{Error, Result};

pub(super) const VIDEO_SLOT_ERROR: &str = "encoded video input is supported only in video_frames on embedding endpoints";
fn video_media_type(value: &str) -> bool {
    value.get(..6).is_some_and(|s| s.eq_ignore_ascii_case("video/"))
        || (value.get(..10).is_some_and(|s| s.eq_ignore_ascii_case("image/apng"))
            && matches!(value.as_bytes().get(10), None | Some(b';' | b',')))
}

// RIFF's four arbitrary size bytes are between the "RIFF" and "AVI "/"AVIX" signatures.
// Inspect only their first 16 significant base64 digits, without decoding or copying the URI.
fn avi_base64_magic(b64: &str) -> bool {
    let mut prefix = b64.bytes().filter(|b| !matches!(b, b'=' | b'\n' | b'\r' | b' ' | b'\t'));
    if !prefix.by_ref().take(5).eq(b"UklGR".iter().copied())
        || !matches!(prefix.next(), Some(b'g'..=b'v'))
    {
        return false;
    }
    let valid_size_digits = prefix.by_ref().take(4)
        .filter(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/')).count();
    // 'A' shares its high bits with the last size byte and has low bits 'B'.
    // The final four digits encode either "VI " or "VIX".
    valid_size_digits == 4
        && prefix.next().is_some_and(|b| b"BFJNRVZdhlptx159".contains(&b))
        && prefix.next() == Some(b'B')
        && prefix.next() == Some(b'V')
        && prefix.next() == Some(b'k')
        && matches!((prefix.next(), prefix.next()), (Some(b'k'), Some(b'g')) | (Some(b'l'), Some(b'Y')))
}

pub(super) fn is_encoded_video_reference(url: &str) -> bool {
    let url = url.trim();
    if url.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("data:")) {
        let value = &url[5..];
        return video_media_type(value)
            || value.split_once(',').is_some_and(|(_, payload)| avi_base64_magic(payload));
    }
    avi_base64_magic(url)
}

/// Look for video only in structured media fields in a non-video API request.
pub(super) fn has_encoded_video(root: &Json) -> bool {
    has_video_in_parts(root)
        || (root.get("type").and_then(Json::as_str) != Some("tool_use")
            && root.get("input").is_some_and(has_video_in_parts))
}

fn has_video_in_parts(root: &Json) -> bool {
    let is_video = |v: &Json| v.as_str().or_else(|| v.get("url").and_then(Json::as_str))
        .is_some_and(is_encoded_video_reference);
    match root {
        Json::Array(items) => items.iter().any(has_video_in_parts),
        Json::Object(_) => {
            let kind = root.get("type").and_then(Json::as_str);
            if matches!(kind, Some("video_frames" | "input_video" | "video_url"))
                || ["video_frames", "input_video", "video_url"].iter()
                    .any(|key| root.get(key).is_some_and(|v| !v.is_null()))
                || ["image_url", "input_image"].iter().any(|key| root.get(key).is_some_and(is_video))
                || root.get("images").and_then(Json::as_array).is_some_and(|v| v.iter().any(is_video))
            {
                return true;
            }
            if kind == Some("input_image") && root.get("url").is_some_and(is_video) {
                return true;
            }
            if kind == Some("image") && root.get("source").is_some_and(|source| {
                source.get("media_type").and_then(Json::as_str).is_some_and(video_media_type)
                    || ["data", "url"].iter().any(|key| source.get(key).is_some_and(is_video))
            }) {
                return true;
            }
            ["messages", "content"].iter().any(|key| root.get(key).is_some_and(has_video_in_parts))
                || (kind == Some("function_call_output")
                    && root.get("output").and_then(Json::as_array)
                        .is_some_and(|parts| parts.iter().any(has_video_in_parts)))
        }
        _ => false,
    }
}

/// Keep existing malformed-JSON handling and write video refusals in the endpoint's format.
pub(super) fn refuse_video_outside_embeddings(stream: &mut std::net::TcpStream, req: &super::http::HttpRequest) -> bool {
    let path = req.path.as_str();
    if req.method != "POST" || !matches!(path,
        "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions" | "/completion"
        | "/v1/responses" | "/responses" | "/v1/responses/input_tokens" | "/responses/input_tokens"
        | MESSAGES_V1 | MESSAGES_ALIAS | "/v1/messages/count_tokens" | "/messages/count_tokens"
        | "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings" | "/v1/rerank" | "/rerank"
    ) || !super::parse_json_body(req).is_ok_and(|root| has_encoded_video(&root)) {
        return false;
    }
    match path {
        MESSAGES_V1 | MESSAGES_ALIAS | "/v1/messages/count_tokens" | "/messages/count_tokens" => {
            super::anthropic::write_anthropic_error(stream, 400, "invalid_request_error", VIDEO_SLOT_ERROR);
        }
        "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings" => {
            super::ollama::write_ollama_error(stream, 400, VIDEO_SLOT_ERROR);
        }
        _ => {
            let _ = super::http::write_error(stream, 400, "invalid_request_error", VIDEO_SLOT_ERROR);
        }
    }
    true
}

/// The bytes of an image reference: a `data:image/...;base64,` URI or bare base64. Remote
/// (`http(s)://`) and `file://` URLs are refused (the server does not fetch).
pub fn image_bytes_from_url(url: &str) -> Result<Vec<u8>> {
    let url = url.trim();
    if url.is_empty() {
        return Err(Error::InvalidArgument("image_url without a url".into()));
    }
    if is_encoded_video_reference(url) {
        return Err(Error::InvalidArgument(VIDEO_SLOT_ERROR.into()));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(Error::Unsupported("remote image URLs are not supported: send the image as a data: URI (data:image/png;base64,...)".into()));
    }
    if url.starts_with("file://") {
        return Err(Error::Unsupported("file:// image URLs are not supported: send the image as a data: URI".into()));
    }
    let b64 = if let Some(rest) = url.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or_else(|| Error::InvalidArgument("Invalid uri-encoded base64 value".into()))?;
        if !head.starts_with("image/") {
            return Err(Error::InvalidArgument(format!("Invalid uri format: data:{head}")));
        }
        if !head.ends_with("base64") {
            return Err(Error::InvalidArgument("uri must be base64 encoded".into()));
        }
        data
    } else {
        url
    };
    let bytes = crate::tokenizer::decode_base64(b64).map_err(|e| Error::InvalidArgument(format!("Invalid base64 value: {e}")))?;
    if bytes.is_empty() {
        return Err(Error::InvalidArgument("Invalid base64 value".into()));
    }
    Ok(bytes)
}

/// The images of one request and their media token ids, prepared on the request thread.
pub struct PreparedImages {
    pub images: Vec<PendingImage>,
    pub ids: Vec<Vec<u32>>,
}

/// The audio clips of one request and their `AUDIO_BIT` media token ids, prepared on the request thread.
pub struct PreparedAudio {
    pub audio: Vec<PendingAudio>,
    pub ids: Vec<Vec<u32>>,
}

/// Most images one request may carry.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Most video frames one video input may carry (`video_frames` / `--video-frames`).
pub const MAX_VIDEO_FRAMES: usize = 32;

/// Prepare a request's images: at most [`MAX_IMAGES_PER_REQUEST`], their tokens (read from the
/// headers, before any pixel is decoded) at most `max_tokens` together; each image is decoded and
/// resized one at a time and only its projector-size copy is kept.
pub fn prepare(store: &MediaStore, files: &[Vec<u8>], max_tokens: usize) -> Result<PreparedImages> {
    if files.len() > MAX_IMAGES_PER_REQUEST {
        return Err(Error::InvalidArgument(format!("{} images in one request (at most {MAX_IMAGES_PER_REQUEST})", files.len())));
    }
    let mut total = 0usize;
    for f in files {
        total += store.plan(f)?;
        if total > max_tokens {
            return Err(Error::InvalidArgument(format!("the request's images need more than {max_tokens} tokens (the context size)")));
        }
    }
    let mut images = Vec::with_capacity(files.len());
    let mut ids = Vec::with_capacity(files.len());
    for f in files {
        let (p, t) = store.prepare(f)?;
        images.push(p);
        ids.push(t);
    }
    Ok(PreparedImages { images, ids })
}

/// Prepare a request's audio clips: at most `MAX_AUDIO_CLIPS_PER_REQUEST`, their tokens (read from
/// WAV headers, before any PCM is decoded) at most `max_tokens` together; each clip is decoded one
/// at a time.
pub fn prepare_audio(store: &MediaStore, files: &[Vec<u8>], max_tokens: usize) -> Result<PreparedAudio> {
    if files.len() > crate::audio::MAX_AUDIO_CLIPS_PER_REQUEST {
        return Err(Error::InvalidArgument(format!(
            "{} audio clips in one request (at most {})",
            files.len(),
            crate::audio::MAX_AUDIO_CLIPS_PER_REQUEST
        )));
    }
    let mut total = 0usize;
    for f in files {
        total += store.plan_audio(f.as_ref())?;
        if total > max_tokens {
            return Err(Error::InvalidArgument(format!(
                "the request's audio clips need more than {max_tokens} tokens (the context size)"
            )));
        }
    }
    let mut audio = Vec::with_capacity(files.len());
    let mut ids = Vec::with_capacity(files.len());
    for f in files {
        let (p, t) = store.prepare_audio(f.as_ref())?;
        audio.push(p);
        ids.push(t);
    }
    Ok(PreparedAudio { audio, ids })
}

/// Replace the `i`-th occurrence of `pad` in `tokens` by `ids[i]`, moving every prefix boundary
/// in `marks` past the rows it covered. The number of `pad` tokens must equal `ids.len()`.
pub fn splice_kind(
    tokens: &mut Vec<u32>,
    pad: u32,
    ids: &[Vec<u32>],
    marks: &mut [&mut usize],
    kind_singular: &str,
    kind_plural: &str,
) -> Result<()> {
    let at: Vec<usize> = tokens.iter().enumerate().filter(|&(_, &t)| t == pad).map(|(i, _)| i).collect();
    if at.len() != ids.len() {
        return Err(Error::InvalidArgument(format!(
            "the prompt holds {} {kind_singular} placeholder tokens for {} {kind_plural} (is the placeholder text in the message?)",
            at.len(),
            ids.len()
        )));
    }
    let extra: usize = ids.iter().map(|v| v.len().saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(tokens.len() + extra);
    let mut prev = 0;
    for (&i, item) in at.iter().zip(ids) {
        out.extend_from_slice(&tokens[prev..i]);
        out.extend_from_slice(item);
        prev = i + 1;
    }
    out.extend_from_slice(&tokens[prev..]);
    for m in marks.iter_mut() {
        let before: usize = at.iter().zip(ids).filter(|&(&i, _)| i < **m).map(|(_, v)| v.len().saturating_sub(1)).sum();
        **m += before;
    }
    *tokens = out;
    Ok(())
}

/// Replace the `i`-th occurrence of `pad` in `tokens` by `ids[i]`, moving every prefix boundary
/// in `marks` past the rows it covered. The number of `pad` tokens must equal the image count.
pub fn splice(tokens: &mut Vec<u32>, pad: u32, ids: &[Vec<u32>], marks: &mut [&mut usize]) -> Result<()> {
    splice_kind(tokens, pad, ids, marks, "image", "images")
}

/// Turn the image placeholders of an encoded chat prompt into the images' media token ids
/// (moving the reusable prefix boundaries) and return the images to encode at admission.
pub(crate) fn apply_images(sched: &super::engine::SharedScheduler, files: &[Vec<u8>], enc: &mut super::chat::EncodedChat) -> Result<Vec<PendingImage>> {
    let Some(v) = sched.vision().filter(|_| !files.is_empty()) else { return Ok(Vec::new()) };
    let p = prepare(&v.store, files, sched.ctx_size)?;
    let mut sys = enc.system_prefix_len;
    let mut cc = enc.cache_control_prefix_len.unwrap_or(0);
    splice(&mut enc.tokens, v.pad_id, &p.ids, &mut [&mut sys, &mut cc])?;
    enc.system_prefix_len = sys;
    enc.cache_control_prefix_len = enc.cache_control_prefix_len.map(|_| cc);
    Ok(p.images)
}

/// Pending images and audio clips produced by [`apply_media`].
pub(crate) type AppliedMedia = (Vec<PendingImage>, Vec<PendingAudio>);

/// Verify placeholder counts and header-only token budgets strictly before pixel/PCM decode,
/// decode & hash images and audio clips, and splice both modalities into `enc`.
pub(crate) fn apply_media(
    sched: &super::engine::SharedScheduler,
    imgs: &[Vec<u8>],
    auds: &[impl AsRef<[u8]>],
    enc: &mut super::chat::EncodedChat,
) -> std::result::Result<AppliedMedia, super::embed_parse::HttpErr> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    if imgs.is_empty() && auds.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let vis = if !imgs.is_empty() {
        let v = sched.vision().ok_or_else(|| bad(NO_PROJECTOR.into()))?;
        if imgs.len() > MAX_IMAGES_PER_REQUEST {
            return Err(bad(format!("{} images in one request (at most {MAX_IMAGES_PER_REQUEST})", imgs.len())));
        }
        Some(v)
    } else {
        None
    };
    let aud = if !auds.is_empty() {
        let a = sched.audio().ok_or_else(|| bad(NO_AUDIO_PROJECTOR.into()))?;
        if auds.len() > crate::audio::MAX_AUDIO_CLIPS_PER_REQUEST {
            return Err(bad(format!(
                "{} audio clips in one request (at most {})",
                auds.len(),
                crate::audio::MAX_AUDIO_CLIPS_PER_REQUEST
            )));
        }
        Some(a)
    } else {
        None
    };
    // Strictly before pixel/PCM decode: verify placeholder counts match clip counts.
    if let Some(v) = vis {
        let got = enc.tokens.iter().filter(|&&t| t == v.pad_id).count();
        if got != imgs.len() {
            return Err(bad(format!(
                "the prompt holds {got} image placeholder tokens for {} images (is the placeholder text in the message?)",
                imgs.len()
            )));
        }
    }
    if let Some(a) = aud {
        let got = enc.tokens.iter().filter(|&&t| t == a.pad_id).count();
        if got != auds.len() {
            return Err(bad(format!(
                "the prompt holds {got} audio placeholder tokens for {} audio clips (is the placeholder text in the message?)",
                auds.len()
            )));
        }
    }
    // Header-only planning (0 pixel/PCM allocation) + per-modality and combined ctx_size checks.
    let mut planned_img = 0usize;
    if let Some(v) = vis {
        for f in imgs {
            let n = v.store.plan(f).map_err(|e| bad(e.to_string()))?;
            planned_img = planned_img.saturating_add(n);
            if planned_img > sched.ctx_size {
                return Err(bad(format!(
                    "the request's images need more than {} tokens (the context size)",
                    sched.ctx_size
                )));
            }
        }
    }
    let mut planned_aud = 0usize;
    if let Some(a) = aud {
        for f in auds {
            let n = a.store.plan_audio(f.as_ref()).map_err(|e| bad(e.to_string()))?;
            planned_aud = planned_aud.saturating_add(n);
            if planned_aud > sched.ctx_size {
                return Err(bad(format!(
                    "the request's audio clips need more than {} tokens (the context size)",
                    sched.ctx_size
                )));
            }
        }
    }
    let base_no_pads = enc.tokens.len().saturating_sub(imgs.len()).saturating_sub(auds.len());
    let expanded = base_no_pads.saturating_add(planned_img).saturating_add(planned_aud);
    if expanded >= sched.ctx_size {
        let kind = if !imgs.is_empty() { "images" } else { "audio" };
        return Err((
            400,
            "context_length_exceeded",
            format!("prompt with {kind} ({expanded} tokens) exceeds server ctx_size ({})", sched.ctx_size),
        ));
    }
    // Decode + hash + reserve handles, then splice both modalities while shifting prefix marks.
    let mut images = Vec::with_capacity(imgs.len());
    let mut img_ids = Vec::with_capacity(imgs.len());
    if let Some(v) = vis {
        for f in imgs {
            let (p, t) = v.store.prepare(f).map_err(|e| bad(e.to_string()))?;
            images.push(p);
            img_ids.push(t);
        }
    }
    let mut audio = Vec::with_capacity(auds.len());
    let mut aud_ids = Vec::with_capacity(auds.len());
    if let Some(a) = aud {
        for f in auds {
            let (p, t) = a.store.prepare_audio(f.as_ref()).map_err(|e| bad(e.to_string()))?;
            audio.push(p);
            aud_ids.push(t);
        }
    }
    let mut sys = enc.system_prefix_len;
    let mut cc = enc.cache_control_prefix_len.unwrap_or(0);
    if let Some(v) = vis {
        splice_kind(&mut enc.tokens, v.pad_id, &img_ids, &mut [&mut sys, &mut cc], "image", "images")
            .map_err(|e| bad(e.to_string()))?;
    }
    if let Some(a) = aud {
        splice_kind(&mut enc.tokens, a.pad_id, &aud_ids, &mut [&mut sys, &mut cc], "audio", "audio clips")
            .map_err(|e| bad(e.to_string()))?;
    }
    enc.system_prefix_len = sys;
    enc.cache_control_prefix_len = enc.cache_control_prefix_len.map(|_| cc);
    Ok((images, audio))
}

/// `root` with every message that carries images rewritten to one text content in which each
/// image is `marker`, flattened as the reference flattens it (text parts joined by `\n` except
/// next to an image): OpenAI `image_url` / `input_image` parts, Anthropic `image` blocks, Ollama
/// `images` (before the message text). The chat template then renders the marker as text.
pub fn flatten_media(root: &Json, marker: &str) -> Json {
    flatten_media_with_audio(root, Some(marker), None)
}

/// [`flatten_media`], rewriting image parts to `img_marker` and/or audio parts (`input_audio`,
/// `audio_url`) to `aud_marker`.
pub fn flatten_media_with_audio(root: &Json, img_marker: Option<&str>, aud_marker: Option<&str>) -> Json {
    flatten_media_inner(root, img_marker, aud_marker, false, None)
}

/// Keep Anthropic block cache metadata across flattening for Jinja rendering.
#[cfg(test)]
pub(super) fn flatten_media_anthropic_audio(root: &Json, img_marker: Option<&str>, aud_marker: &str) -> Json {
    flatten_media_inner(root, img_marker, Some(aud_marker), true, None)
}

pub(super) fn flatten_tagged_media(
    root: &Json, img: Option<&str>, aud: &str, anthropic: bool, tags: &tags::MediaTags<'_>,
) -> Json {
    flatten_media_inner(root, img, Some(aud), anthropic, Some(tags))
}

fn flatten_media_inner(
    root: &Json, img_marker: Option<&str>, aud_marker: Option<&str>, preserve_cache: bool,
    tags: Option<&tags::MediaTags<'_>>,
) -> Json {
    let Json::Object(fields) = root else { return root.clone() };
    let msgs = |v: &Json| -> Json {
        let Json::Array(items) = v else { return v.clone() };
        Json::Array(items.iter().map(|m| flatten_message(m, img_marker, aud_marker, preserve_cache, tags)).collect())
    };
    Json::Object(fields.iter().map(|(k, v)| (k.clone(), if k == "messages" { msgs(v) } else { v.clone() })).collect())
}

fn ptype(p: &Json) -> &str {
    p.get("type").and_then(Json::as_str).unwrap_or("")
}

fn is_image_part(p: &Json) -> bool {
    matches!(ptype(p), "image_url" | "input_image" | "image")
}

fn is_audio_part(p: &Json) -> bool {
    matches!(ptype(p), "input_audio" | "audio_url")
}

fn is_text_part(p: &Json) -> bool {
    matches!(ptype(p), "text" | "input_text" | "output_text")
}

fn has_media(parts: &[Json], img_marker: Option<&str>, aud_marker: Option<&str>) -> bool {
    parts.iter().any(|p| {
        (img_marker.is_some() && is_image_part(p))
            || (aud_marker.is_some() && is_audio_part(p))
            || (ptype(p) == "tool_result"
                && p.get("content").and_then(Json::as_array).is_some_and(|s| has_media(s, img_marker, aud_marker)))
    })
}

fn text_block(t: String) -> Json {
    Json::Object(vec![("type".into(), Json::String("text".into())), ("text".into(), Json::String(t))])
}

/// Each run of text / image / audio parts becomes one text part (media as markers, texts joined by
/// `\n` except next to media); other blocks (tool use / results, thinking) stay in place, a
/// `tool_result`'s own media becoming marker text inside it.
fn flatten_parts(
    parts: &[Json], img_marker: Option<&str>, aud_marker: Option<&str>, preserve_cache: bool,
    tags: Option<&tags::MediaTags<'_>>,
) -> Vec<Json> {
    let mut out = Vec::new();
    let mut group: Option<(String, bool)> = None;
    let mut cache = None;
    let flush = |group: &mut Option<(String, bool)>, cache: &mut Option<(usize, &Json)>, out: &mut Vec<Json>| {
        if let Some((mut text, _)) = group.take() {
            if let Some((at, cc)) = cache.take() {
                let suffix = text.split_off(at);
                out.push(Json::Object(vec![
                    ("type".into(), Json::String("text".into())),
                    ("text".into(), Json::String(text)),
                    ("cache_control".into(), cc.clone()),
                ]));
                if !suffix.is_empty() {
                    out.push(text_block(suffix));
                }
            } else {
                out.push(text_block(text));
            }
        }
    };
    let rendered_tool_order = tags.is_some() && preserve_cache;
    let direct_media = parts.iter().any(|p| {
        (img_marker.is_some() && is_image_part(p)) || (aud_marker.is_some() && is_audio_part(p))
    });
    let is_result = |p: &Json| rendered_tool_order && ptype(p) == "tool_result";
    for p in parts.iter().filter(|p| is_result(p)).chain(parts.iter().filter(|p| !is_result(p))) {
        let is_img = img_marker.is_some() && is_image_part(p);
        let is_aud = aud_marker.is_some() && is_audio_part(p);
        let implicit_text = preserve_cache && p.get("type").and_then(Json::as_str).is_none();
        if is_img || is_aud || is_text_part(p) || implicit_text {
            let (t, last_media) = group.get_or_insert((String::new(), false));
            if let Some(m) = img_marker.filter(|_| is_img).or(aud_marker.filter(|_| is_aud)) {
                t.push_str(&tags.and_then(|tags| tags.marker(p)).unwrap_or_else(|| m.to_string()));
                *last_media = true;
            } else {
                if (!rendered_tool_order || direct_media) && !*last_media && !t.is_empty() {
                    t.push('\n');
                }
                t.push_str(p.get("text").and_then(Json::as_str).unwrap_or(""));
                *last_media = false;
            }
            if preserve_cache && let Some(cc) = p.get("cache_control").filter(|v| !v.is_null()) {
                cache = Some((t.len(), cc));
            }
            continue;
        }
        flush(&mut group, &mut cache, &mut out);
        match (ptype(p), p) {
            ("tool_result", Json::Object(f))
                if p.get("content").and_then(Json::as_array).is_some_and(|s| has_media(s, img_marker, aud_marker)) =>
            {
                let sub = p.get("content").and_then(Json::as_array).unwrap_or(&[]);
                let sub: Vec<Json> = sub
                    .iter()
                    .map(|q| {
                        let marker = img_marker.filter(|_| is_image_part(q))
                            .or(aud_marker.filter(|_| is_audio_part(q)));
                        let Some(marker) = marker else { return q.clone() };
                        let mut block = text_block(tags.and_then(|tags| tags.marker(q)).unwrap_or_else(|| marker.to_string()));
                        if preserve_cache
                            && let Some(cc) = q.get("cache_control").filter(|cc| !cc.is_null())
                            && let Json::Object(fields) = &mut block
                        {
                            fields.push(("cache_control".into(), cc.clone()));
                        }
                        block
                    })
                    .collect();
                out.push(Json::Object(
                    f.iter()
                        .map(|(k, v)| (k.clone(), if k == "content" { Json::Array(sub.clone()) } else { v.clone() }))
                        .collect(),
                ));
            }
            _ => out.push(p.clone()),
        }
    }
    flush(&mut group, &mut cache, &mut out);
    out
}

fn flatten_message(
    m: &Json, img_marker: Option<&str>, aud_marker: Option<&str>, preserve_cache: bool,
    tags: Option<&tags::MediaTags<'_>>,
) -> Json {
    let Json::Object(fields) = m else { return m.clone() };
    let n_images = if img_marker.is_some() { m.get("images").and_then(Json::as_array).map_or(0, |a| a.len()) } else { 0 };
    let prefix = img_marker.map_or(String::new(), |im| im.repeat(n_images));
    let content = match m.get("content") {
        Some(Json::Array(parts)) if has_media(parts, img_marker, aud_marker) => {
            let flat = flatten_parts(parts, img_marker, aud_marker, preserve_cache, tags);
            match flat.as_slice() {
                [only] if ptype(only) == "text" && only.get("cache_control").is_none() => Json::String(prefix + only.get("text").and_then(Json::as_str).unwrap_or("")),
                _ if n_images == 0 => Json::Array(flat),
                _ => Json::Array([vec![text_block(prefix)], flat].concat()),
            }
        }
        Some(Json::String(t)) if n_images > 0 => Json::String(prefix + t),
        None | Some(Json::Null) if n_images > 0 => Json::String(prefix),
        _ => return m.clone(),
    };
    Json::Object(
        fields
            .iter()
            .filter(|(k, _)| k != "images")
            .map(|(k, v)| (k.clone(), if k == "content" { content.clone() } else { v.clone() }))
            .chain(if m.get("content").is_none() { Some(("content".to_string(), content.clone())) } else { None })
            .collect(),
    )
}

/// Give request threads image and/or audio input when `model` has multimodal projector(s) (`--mmproj`).
pub(crate) fn attach_front(sched: &super::engine::SharedScheduler, model: &crate::nn::LlamaModel, tok: &crate::tokenizer::Tokenizer) -> Result<()> {
    let Some(store) = &model.media else { return Ok(()) };
    if let Some(cfg) = store.config() {
        let (_, pad, _) = cfg.kind.marker_parts();
        let pad_id = tok.token_to_id(pad).ok_or_else(|| Error::Format(format!("the tokenizer has no {pad} token")))?;
        sched.set_vision(super::engine::VisionFront { store: store.clone(), marker: cfg.kind.prompt_marker(), pad_id });
    }
    if let (Some(marker), Some((_, pad_id, _))) = (store.audio_prompt_marker(), store.audio_marker_ids()) {
        sched.set_audio(super::engine::AudioFront { store: store.clone(), marker: marker.to_string(), pad_id });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{image_bytes_from_url, splice};
    use crate::json::parse;
    use crate::serve::chat::{parse_messages, parse_messages_media, MediaParts};

    #[test]
    fn data_uris_and_bare_base64_decode_remote_urls_are_refused() {
        assert_eq!(image_bytes_from_url("data:image/png;base64,aGk=").ok(), Some(b"hi".to_vec()));
        assert_eq!(image_bytes_from_url("aGk=").ok(), Some(b"hi".to_vec()));
        for (u, want) in [
            ("https://example.com/a.png", "remote image URLs"),
            ("file:///tmp/a.png", "file://"),
            ("data:text/plain;base64,aGk=", "Invalid uri format"),
            ("data:image/png,hi", "base64"),
            ("data:image/png;base64", "Invalid uri-encoded"),
            ("", "without a url"),
            ("%%%", "Invalid base64"),
        ] {
            let e = image_bytes_from_url(u).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(e.contains(want), "{u}: {e}");
        }
    }

    #[test]
    fn image_parts_become_markers_joined_as_the_reference_does() {
        let body = r#"{"messages":[{"role":"user","content":[
            {"type":"text","text":"first"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,aGk="}},
            {"type":"text","text":"after image"},
            {"type":"text","text":"next"}]}]}"#;
        let root = parse(body).unwrap_or(crate::json::Json::Null);
        let mut m = MediaParts { marker: "<IMG>".into(), files: Vec::new() };
        let msgs = parse_messages_media(&root, Some(&mut m)).unwrap_or_default();
        assert_eq!(msgs[0].content, "first<IMG>after image\nnext");
        assert_eq!(m.files, vec![b"hi".to_vec()]);
        // without a projector: the reference's error
        let e = parse_messages(&root).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("image input is not supported"), "{e}");
    }

    #[test]
    fn flatten_media_rewrites_openai_anthropic_and_ollama_messages() {
        let root = parse(
            r#"{"model":"m","messages":[
            {"role":"system","content":"sys"},
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"b"},{"type":"text","text":"c"}]},
            {"role":"user","content":[{"type":"image","source":{"type":"base64","data":"x"}},{"type":"text","text":"q"}]},
            {"role":"user","content":"hello","images":["x","y"]},
            {"role":"user","content":[{"type":"text","text":"only text"}]}]}"#,
        )
        .unwrap_or(crate::json::Json::Null);
        let out = super::flatten_media(&root, "<M>");
        let msgs = out.get("messages").and_then(crate::json::Json::as_array).map(<[_]>::to_vec).unwrap_or_default();
        let content = |i: usize| msgs[i].get("content").and_then(crate::json::Json::as_str).map(str::to_string);
        assert_eq!(content(0).as_deref(), Some("sys"));
        assert_eq!(content(1).as_deref(), Some("a<M>b\nc"));
        assert_eq!(content(2).as_deref(), Some("<M>q"));
        assert_eq!(content(3).as_deref(), Some("<M><M>hello"));
        assert!(msgs[3].get("images").is_none());
        assert_eq!(content(4), None, "text-only arrays are left to the template");
        assert_eq!(out.get("model").and_then(crate::json::Json::as_str), Some("m"));
    }

    /// Images next to tool calls / results and in assistant `output_text` messages keep their
    /// markers, and the other blocks stay (the template would otherwise drop the image).
    #[test]
    fn flatten_keeps_tool_blocks_and_images_inside_tool_results() {
        let root = parse(
            r#"{"messages":[
            {"role":"assistant","content":[{"type":"output_text","text":"seen"},{"type":"image_url","image_url":{"url":"x"}}]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"shot:"},{"type":"image","source":{"type":"base64","data":"x"}}]},
                {"type":"text","text":"and"},{"type":"image","source":{"type":"base64","data":"x"}},
                {"type":"tool_use","id":"t2","name":"f","input":{}}]}]}"#,
        )
        .unwrap_or(crate::json::Json::Null);
        let out = super::flatten_media(&root, "<M>").to_json();
        assert!(out.contains(r#""content":"seen<M>""#), "{out}");
        assert!(out.contains(r#"{"type":"text","text":"shot:"},{"type":"text","text":"<M>"}"#), "{out}");
        assert!(out.contains(r#"{"type":"text","text":"and<M>"}"#), "{out}");
        assert!(out.contains(r#""type":"tool_use""#) && out.contains(r#""tool_use_id":"t1""#), "{out}");
        assert_eq!(out.matches("<M>").count(), 3);
    }

    #[test]
    fn splice_expands_placeholders_and_moves_boundaries() {
        let mut t = vec![1, 9, 2, 3, 9, 4];
        let (mut a, mut b, mut c) = (2usize, 5usize, 0usize);
        splice(&mut t, 9, &[vec![100, 101, 102], vec![200, 201]], &mut [&mut a, &mut b, &mut c]).unwrap_or(());
        assert_eq!(t, vec![1, 100, 101, 102, 2, 3, 200, 201, 4]);
        assert_eq!((a, b, c), (4, 8, 0));
        let mut u = vec![9, 9];
        assert!(splice(&mut u, 9, &[vec![1]], &mut []).is_err(), "placeholder count must match");
    }
}
