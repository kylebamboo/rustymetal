//! Bind the renderer's media markers to the order used by media admission.

use super::super::{audio_parts, chat::ChatMessage, responses};
use crate::json::Json;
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
        let prefix = jinja
            .then(|| responses::store::response_id().map(|id| format!("[[rmx-media-{id}-")))
            .transpose()?;
        let parts = root
            .get("messages")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .flat_map(|m| message_leaves(m, anthropic))
            .filter_map(|part| {
                if audio_parts::is_audio_part(part) {
                    Some((part, audio))
                } else if if anthropic {
                    super::ptype(part) == "image"
                } else {
                    matches!(super::ptype(part), "image_url" | "input_image")
                } {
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

    pub(in crate::serve) fn validate(&self, rendered: &str) -> Result<()> {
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

    pub(in crate::serve) fn strip(&self, text: &str) -> String {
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
