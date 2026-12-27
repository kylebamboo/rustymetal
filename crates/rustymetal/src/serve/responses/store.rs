//! Model-local Responses history. Entries own transcript data and never retain device KV arrays.

use super::super::{chat, engine::SharedScheduler, tools};
use super::{HttpErr, bad, jstr, obj};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::io::Read;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// A response ID is a capability on servers shared by multiple clients.
pub(super) fn response_id() -> Result<String, HttpErr> {
    let mut bytes = [0; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|_| {
            (
                500,
                "server_error",
                "could not generate a response ID".into(),
            )
        })?;
    Ok(format!("resp_{:032x}", u128::from_be_bytes(bytes)))
}

const MAX_ENTRIES: usize = 256;
const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(in crate::serve) struct ResponseStore {
    inner: Mutex<State>,
}

#[derive(Default)]
struct State {
    entries: VecDeque<(String, Arc<ResponseEntry>, usize)>,
    bytes: usize,
}

pub(in crate::serve) enum WeakKvAnchor {
    Radix(Weak<()>),
    Turn(Weak<crate::kvcache::rewind::TurnCheckpoint>),
}

impl WeakKvAnchor {
    fn is_live(&self) -> bool {
        match self {
            Self::Radix(handle) => handle.strong_count() != 0,
            Self::Turn(handle) => handle.strong_count() != 0,
        }
    }
}

pub(in crate::serve) struct PendingAnchor {
    pub(in crate::serve) token_len: usize,
    pub(in crate::serve) handle: OnceLock<WeakKvAnchor>,
}

pub(super) struct TokenHistory {
    pub(super) anchor: Arc<PendingAnchor>,
    tokens: Vec<u32>,
    system_prefix_len: usize,
    settings: Json,
    lora: super::super::lora_set::AdapterSetKey,
}

pub(super) struct ResponseEntry {
    canonical_items_transcript: Vec<Json>,
    output_start: usize,
    token_history: Option<TokenHistory>,
    /// Exact lossless `Vec<u32>` turn token transcript retained independently of live KV anchors
    /// for opt-in turn-boundary `escalated_exact` `O(L)` recall.
    exact_transcript_tokens: Option<Vec<u32>>,
}

impl ResponseStore {
    fn get(&self, id: &str) -> Option<Arc<ResponseEntry>> {
        let mut state = self.inner.lock().ok()?;
        let index = state.entries.iter().position(|(key, _, _)| key == id)?;
        let entry = state.entries.remove(index)?;
        let items = Arc::clone(&entry.1);
        state.entries.push_front(entry);
        Some(items)
    }

    /// Retrieve the exact lossless `Vec<u32>` turn transcript for turn-boundary `escalated_exact` recall.
    pub(crate) fn exact_recall_tokens(&self, id: &str) -> Option<Vec<u32>> {
        self.get(id)?.exact_transcript_tokens.clone()
    }

    pub(super) fn insert_with_tokens(
        &self,
        id: String,
        mut items: Vec<Json>,
        output: Vec<Json>,
        token_history: Option<TokenHistory>,
        exact_transcript_tokens: Option<Vec<u32>>,
    ) {
        let output_start = items.len();
        items.extend(output);
        let token_history = token_history.filter(|history| history.anchor.handle.get().is_some());
        let token_bytes = token_history.as_ref().map_or(0, |history| {
            size_of_val(history.tokens.as_slice()) + history.settings.to_json().len()
        });
        let exact_bytes = exact_transcript_tokens
            .as_ref()
            .map_or(0, |toks| size_of_val(toks.as_slice()));
        let bytes = token_bytes
            + exact_bytes
            + id.len()
            + items
                .iter()
                .map(|item| item.to_json().len() + size_of::<Json>())
                .sum::<usize>();
        if bytes > MAX_BYTES {
            return;
        }
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        while state.entries.len() >= MAX_ENTRIES || state.bytes + bytes > MAX_BYTES {
            let Some((_, _, evicted_bytes)) = state.entries.pop_back() else {
                break;
            };
            state.bytes -= evicted_bytes;
        }
        state.bytes += bytes;
        state.entries.push_front((
            id,
            Arc::new(ResponseEntry {
                canonical_items_transcript: items,
                output_start,
                token_history,
                exact_transcript_tokens,
            }),
            bytes,
        ));
    }
}

pub(super) fn resolve(root: &Json, store: &ResponseStore) -> Result<Resolved, HttpErr> {
    let Json::Object(entries) = root else {
        return Err(bad("request body must be a JSON object"));
    };
    let id = match root.get("previous_response_id") {
        None | Some(Json::Null) => None,
        Some(Json::String(id)) if !id.is_empty() => Some(id.as_str()),
        _ => return Err(bad("\"previous_response_id\" must be a non-empty string")),
    };
    let previous = id
        .map(|id| {
            store.get(id).ok_or_else(|| {
                (
                    404,
                    "invalid_request_error",
                    format!("\"previous_response_id\" {id:?} was not found"),
                )
            })
        })
        .transpose()?;
    let mut items = previous
        .as_ref()
        .map_or_else(Vec::new, |entry| entry.canonical_items_transcript.clone());
    match root.get("input") {
        Some(Json::String(s)) => items.push(obj(vec![
            ("type", jstr("message")),
            ("role", jstr("user")),
            ("content", jstr(s)),
        ])),
        Some(Json::Array(new)) if !new.is_empty() => items.extend_from_slice(new),
        // Keep input validation independent from the presence of a valid parent.
        _ => {
            return Ok(Resolved {
                root: root.clone(),
                items: Vec::new(),
                previous: None,
            });
        }
    }
    let linked = obj(entries
        .iter()
        .filter(|(k, _)| k != "input")
        .map(|(k, v)| (k.as_str(), v.clone()))
        .chain(std::iter::once(("input", Json::Array(items.clone()))))
        .collect());
    Ok(Resolved {
        root: linked,
        items,
        previous,
    })
}

pub(super) struct Resolved {
    pub(super) root: Json,
    pub(super) items: Vec<Json>,
    pub(super) previous: Option<Arc<ResponseEntry>>,
}

/// ChatML's built-in encoder emits each message independently. Custom templates and policies
/// that can rewrite historical reasoning must go through the full transcript renderer.
fn appendable(
    sched: &SharedScheduler,
    tok: &Tokenizer,
    root: &Json,
    family: tools::ToolFamily,
) -> bool {
    !sched.chat_render.has_active_jinja()
        && !sched.is_qwen4
        && sched.vision().is_none()
        && sched.chat_render.reasoning_policy
            == chat::render::reasoning_cache::ReasoningCachePolicy::Off
        && tok.token_to_id("<|im_start|>").is_some()
        && chat::harmony_protocol(tok).is_none()
        && family != tools::ToolFamily::Kimi
        && root.get("instructions").is_none_or(Json::is_null)
}

fn settings(root: &Json) -> Json {
    obj(["tools", "tool_choice"]
        .into_iter()
        .filter_map(|key| root.get(key).map(|v| (key, v.clone())))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn token_history(
    sched: &SharedScheduler,
    tok: &Tokenizer,
    root: &Json,
    family: tools::ToolFamily,
    enc: &chat::EncodedChat,
    disable_think: bool,
    lora: &super::super::lora_set::AdapterSetKey,
) -> Option<TokenHistory> {
    if !appendable(sched, tok, root, family) || enc.cache_control_prefix_len.is_some() {
        return None;
    }
    let header = chat::encode_chat_messages(tok, &[], false, disable_think).ok()?;
    let tokens = enc.tokens.strip_suffix(header.tokens.as_slice())?;
    if tokens.is_empty() {
        return None;
    }
    Some(TokenHistory {
        anchor: Arc::new(PendingAnchor {
            token_len: tokens.len(),
            handle: OnceLock::new(),
        }),
        tokens: tokens.to_vec(),
        system_prefix_len: enc.system_prefix_len,
        settings: settings(root),
        lora: lora.clone(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_delta(
    input: &Resolved,
    sched: &SharedScheduler,
    tok: &Tokenizer,
    chat_root: &Json,
    family: tools::ToolFamily,
    disable_think: bool,
    lora: &super::super::lora_set::AdapterSetKey,
) -> Option<chat::EncodedChat> {
    let prior = input.previous.as_ref()?;
    let history = prior.token_history.as_ref()?;
    if !history.anchor.handle.get()?.is_live()
        || &history.lora != lora
        || !appendable(sched, tok, &input.root, family)
        || history.settings != settings(&input.root)
    {
        return None;
    }
    let last_input = prior
        .canonical_items_transcript
        .get(prior.output_start.checked_sub(1)?)?;
    if last_input.get("role").and_then(Json::as_str) != Some("user")
        && last_input.get("type").and_then(Json::as_str) != Some("function_call_output")
    {
        return None;
    }
    // An unmatched reasoning item can be attached by translation to a later assistant message.
    let dangling_reasoning = prior.canonical_items_transcript[..prior.output_start]
        .iter()
        .rev()
        .find_map(|item| {
            match (
                item.get("type").and_then(Json::as_str),
                item.get("role").and_then(Json::as_str),
            ) {
                (Some("reasoning"), _) => Some(true),
                (Some("function_call"), _) | (_, Some("assistant")) => Some(false),
                _ => None,
            }
        })
        .unwrap_or(false);
    if dangling_reasoning {
        return None;
    }
    let delta = input.items.get(prior.canonical_items_transcript.len()..)?;
    let output = &prior.canonical_items_transcript[prior.output_start..];
    for item in delta {
        match item.get("type").and_then(Json::as_str).unwrap_or("message") {
            "message" if item.get("role").and_then(Json::as_str) == Some("user") => {}
            "function_call_output"
                if item
                    .get("call_id")
                    .and_then(Json::as_str)
                    .is_some_and(|id| {
                        output.iter().any(|call| {
                            call.get("type").and_then(Json::as_str) == Some("function_call")
                                && call.get("call_id").and_then(Json::as_str) == Some(id)
                        })
                    }) => {}
            _ => return None,
        }
    }
    let suffix = obj(vec![(
        "input",
        Json::Array(input.items[prior.output_start..].to_vec()),
    )]);
    let messages = Json::Array(super::translate_input(&suffix).ok()?);
    let raw = chat::parse_messages_media(&obj(vec![("messages", messages.clone())]), None).ok()?;
    let messages = tools::apply_tools_to_messages(
        &raw,
        Some(&messages),
        &[],
        &tools::ToolChoice::None,
        family,
    );
    let mut enc = chat::encode_chat_messages(tok, &messages, false, disable_think).ok()?;
    if enc.cache_control_prefix_len.is_some() {
        return None;
    }
    let mut tokens = history.tokens.clone();
    tokens.append(&mut enc.tokens);
    enc.tokens = tokens;
    enc.system_prefix_len = history.system_prefix_len;
    enc.history_calls = chat::history_call_count(chat_root);
    Some(enc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_branches_share_an_immutable_transcript() -> crate::Result<()> {
        let store = ResponseStore::default();
        let start = crate::json::parse(r#"{"input":"hi"}"#)?;
        let items = resolve(&start, &store)
            .map_err(|e| crate::Error::InvalidArgument(e.2))?
            .items;
        store.insert_with_tokens(
            "resp_parent".into(),
            items,
            vec![crate::json::parse(
                r#"{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"}"#,
            )?],
            None,
            Some(vec![1, 2, 3]),
        );
        assert_eq!(store.exact_recall_tokens("resp_parent"), Some(vec![1, 2, 3]));
        let tags = ["alpha", "beta"];
        std::thread::scope(|scope| {
            for tag in tags {
                let store = &store;
                scope.spawn(move || {
                    let child = crate::json::parse(&format!(r#"{{"previous_response_id":"resp_parent","input":[{{"type":"function_call_output","call_id":"call_1","output":"{tag}"}}]}}"#)).unwrap();
                    let items = resolve(&child, store).unwrap().items;
                    assert_eq!(items.len(), 3);
                    assert_eq!(items[2].get("output").and_then(Json::as_str), Some(tag));
                });
            }
        });
        assert_eq!(
            store
                .get("resp_parent")
                .map(|entry| entry.canonical_items_transcript.len()),
            Some(2)
        );
        Ok(())
    }
}
