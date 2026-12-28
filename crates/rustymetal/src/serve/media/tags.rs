//! Bind the renderer's media markers to the order used by media admission.

use super::super::{audio_parts, chat::ChatMessage, responses};
use crate::json::Json;
use crate::tokenizer::jinja::Value;
use crate::{Error, Result};

pub(in crate::serve) fn message_leaves(
    message: &Json,
    anthropic: bool,
) -> impl Iterator<Item = &Json> {
    let blocks = audio_parts::content_parts(message);
    blocks
        .iter()
        .filter(move |p| anthropic && super::ptype(p) == "tool_result")
        .flat_map(audio_parts::content_parts)
        .chain(blocks)
}

fn is_image(part: &Json, anthropic: bool) -> bool {
    if anthropic {
        super::ptype(part) == "image"
    } else {
        matches!(super::ptype(part), "image_url" | "input_image")
    }
}

pub(in crate::serve) fn image_count<'a>(
    leaves: impl Iterator<Item = &'a Json>,
    anthropic: bool,
) -> usize {
    leaves.filter(|p| is_image(p, anthropic))
        .take(super::MAX_IMAGES_PER_REQUEST + 1)
        .count()
}

pub(in crate::serve) fn check_image_count(count: usize) -> std::result::Result<(), audio_parts::HttpErr> {
    use super::MAX_IMAGES_PER_REQUEST;
    if count > MAX_IMAGES_PER_REQUEST {
        return Err(audio_parts::invalid(format!(
            "invalid argument: more than {MAX_IMAGES_PER_REQUEST} images in one request"
        )));
    }
    Ok(())
}

/// Each tag is request-local and appended to the exact marker it identifies.
pub(in crate::serve) struct MediaTags<'a> {
    prefix: Option<String>,
    parts: Vec<(&'a Json, &'a str, String)>,
}

impl<'a> MediaTags<'a> {
    pub(in crate::serve) fn new(
        root: &'a Json,
        anthropic: bool,
        image: Option<&'a str>,
        audio: &'a str,
        jinja: bool,
    ) -> std::result::Result<Self, audio_parts::HttpErr> {
        let leaves = || {
            root.get("messages")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .flat_map(|m| message_leaves(m, anthropic))
        };
        if image.is_some() {
            check_image_count(image_count(leaves(), anthropic))?;
        }
        let prefix = jinja
            .then(|| responses::store::response_id().map(|id| format!("[[rmx-media-{id}-")))
            .transpose()?;
        let parts = leaves()
            .filter_map(|part| {
                if audio_parts::is_audio_part(part) {
                    Some((part, audio))
                } else if is_image(part, anthropic) {
                    image.map(|m| (part, m))
                } else {
                    None
                }
            })
            .enumerate()
            .map(|(i, (part, marker))| {
                let suffix = prefix
                    .as_ref()
                    .map_or_else(String::new, |p| format!("{p}{i}]]"));
                (part, marker, suffix)
            })
            .collect();
        Ok(Self { prefix, parts })
    }

    pub(in crate::serve) fn marker(&self, part: &Json) -> Option<String> {
        self.parts
            .iter()
            .find(|(p, _, _)| std::ptr::eq(*p, part))
            .map(|(_, marker, suffix)| format!("{marker}{suffix}"))
    }

    fn validate(&self, rendered: &str) -> Result<()> {
        let Some(prefix) = &self.prefix else {
            return Ok(());
        };
        let mut actual = rendered.match_indices(prefix);
        for (_, marker, suffix) in &self.parts {
            let Some((at, _)) = actual.next() else {
                return Err(order_error());
            };
            if !rendered[at..].starts_with(suffix) || !rendered[..at].ends_with(marker) {
                return Err(order_error());
            }
        }
        if actual.next().is_some() {
            return Err(order_error());
        }
        Ok(())
    }

    pub(in crate::serve) fn check_render(&self, clean: &str, tagged: Result<String>) -> Result<()> {
        if self.prefix.is_none() {
            return Ok(());
        }
        let tagged = tagged.map_err(|_| order_error())?;
        self.validate(&tagged)?;
        if self.strip(&tagged) != clean {
            return Err(order_error());
        }
        Ok(())
    }

    pub(in crate::serve) fn needs_render_check(&self) -> bool {
        self.prefix.is_some()
    }

    // Strip before template normalization, which may move content to another field.
    pub(in crate::serve) fn strip_values(&self, messages: &mut [Value]) -> usize {
        fn strip(tags: &MediaTags<'_>, value: &mut Value, prefix: &str) -> bool {
            match value {
                Value::Str(s) if s.contains(prefix) => {
                    *s = tags.strip(s);
                    true
                }
                Value::List(items) => items.iter_mut().fold(false, |found, v| strip(tags, v, prefix) | found),
                Value::Map(fields) => fields.iter_mut().fold(false, |found, (_, v)| strip(tags, v, prefix) | found),
                _ => false,
            }
        }
        let Some(prefix) = &self.prefix else { return messages.len() };
        let mut cutoff = messages.len();
        for (i, msg) in messages.iter_mut().enumerate() {
            if strip(self, msg, prefix) {
                cutoff = cutoff.min(i);
            }
        }
        cutoff
    }

    pub(in crate::serve) fn first_media(&self, messages: &[ChatMessage]) -> usize {
        messages.iter().position(|m| {
            if let Some(prefix) = &self.prefix {
                m.content.contains(prefix)
            } else {
                self.parts.iter().any(|(_, marker, _)| m.content.contains(marker))
            }
        }).unwrap_or(messages.len())
    }

    fn strip(&self, text: &str) -> String {
        let mut out = text.to_owned();
        if self.prefix.is_some() {
            for (_, _, suffix) in &self.parts {
                out = out.replace(suffix, "");
            }
        }
        out
    }

    pub(in crate::serve) fn strip_messages(&self, messages: &[ChatMessage]) -> Vec<ChatMessage> {
        messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                content: self.strip(&m.content),
                reasoning: m.reasoning.clone(),
                cache_prefix_bytes: m
                    .cache_prefix_bytes
                    .map(|n| self.strip(&m.content[..n]).len()),
            })
            .collect()
    }
}

const ORDER_ERROR: &str = "audio placeholders do not match rendered clip order";

pub(in crate::serve) fn render_error(error: Error) -> audio_parts::HttpErr {
    match error {
        Error::InvalidArgument(m) if m == ORDER_ERROR => audio_parts::invalid(m),
        e => audio_parts::invalid(e.to_string()),
    }
}

fn order_error() -> Error {
    Error::InvalidArgument(ORDER_ERROR.into())
}
