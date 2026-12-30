//! Model-local Responses history. Entries own transcript data and never retain device KV arrays.

use super::super::{chat, engine::SharedScheduler, tools};
use super::audio_history::{AudioHistory, HISTORY_LIMIT, cloned_items_bytes, history_charge, history_too_large};
use super::{HttpErr, bad, jstr, obj};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use crate::serve::radix::PrefixNamespace;
use std::io::Read;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// A response ID is a capability on servers shared by multiple clients.
pub(in crate::serve) fn response_id() -> Result<String, HttpErr> {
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
const MAX_BYTES: usize = HISTORY_LIMIT;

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
    handle: OnceLock<(PrefixNamespace, WeakKvAnchor)>,
}

impl PendingAnchor {
    pub(in crate::serve) fn publish(&self, ns: &PrefixNamespace, handle: WeakKvAnchor) {
        let _ = self.handle.set((ns.clone(), handle));
    }
}

pub(super) struct TokenHistory {
    pub(super) anchor: Arc<PendingAnchor>,
    tokens: Vec<u32>,
    system_prefix_len: usize,
    settings: Json,
    ns: PrefixNamespace,
}

impl TokenHistory {
    fn has_live_prefix_in(&self, ns: &PrefixNamespace) -> bool {
        &self.ns == ns
            && self.anchor.handle.get().is_some_and(|(key, anchor)| key == ns && anchor.is_live())
    }
}

pub(super) struct ResponseEntry {
    pub(super) canonical_items_transcript: Vec<Json>,
    pub(super) audio: AudioHistory,
    pub(super) cloned_items_bytes: Option<usize>,
    output_start: usize,
    token_history: Option<TokenHistory>,
    /// Exact lossless `Vec<u32>` turn token transcript retained independently of live KV anchors
    /// for opt-in turn-boundary `escalated_exact` `O(L)` recall.
    exact_transcript_tokens: Option<Vec<u32>>,
}

impl ResponseStore {
    #[cfg(test)]
    pub(super) fn usage(&self) -> (usize, usize) {
        self.inner.lock().map_or((0, 0), |state| (state.entries.len(), state.bytes))
    }

    fn get(&self, id: &str) -> Option<Arc<ResponseEntry>> {
        self.snapshot(Some(id), |_| Ok(())).ok()?.0
    }

    /// Inspect the parent under the LRU lock before cloning its owner or promoting it.
    pub(super) fn snapshot<T>(
        &self,
        id: Option<&str>,
        admit: impl FnOnce(Option<&ResponseEntry>) -> Result<T, HttpErr>,
    ) -> Result<(Option<Arc<ResponseEntry>>, T), HttpErr> {
        let Some(id) = id else { return Ok((None, admit(None)?)) };
        let missing = || (404, "invalid_request_error", format!("\"previous_response_id\" {id:?} was not found"));
        let mut state = self.inner.lock().map_err(|_| missing())?;
        let index = state.entries.iter().position(|(key, _, _)| key == id).ok_or_else(missing)?;
        let admitted = admit(Some(&state.entries[index].1))?;
        let entry = state.entries.remove(index).ok_or_else(missing)?;
        let parent = Arc::clone(&entry.1);
        state.entries.push_front(entry);
        Ok((Some(parent), admitted))
    }

    /// Retrieve the exact lossless `Vec<u32>` turn transcript for turn-boundary `escalated_exact` recall.
    pub(crate) fn exact_recall_tokens(&self, id: &str) -> Option<Vec<u32>> {
        self.get(id)?.exact_transcript_tokens.clone()
    }

    pub(super) fn insert_with_tokens(
        &self,
        id: String,
        items: Vec<Json>,
        output: Vec<Json>,
        token_history: Option<TokenHistory>,
        exact_transcript_tokens: Option<Vec<u32>>,
    ) {
        let output_start = items.len();
        let mut items = items;
        items.extend(output);
        let token_history = token_history.filter(|history| history.anchor.handle.get().is_some());
        let token_bytes = token_history.as_ref().map_or(0, |history| {
            size_of_val(history.tokens.as_slice()) + history.settings.to_json().len()
        });
        let exact_bytes = exact_transcript_tokens.as_ref().map_or(0, |toks| size_of_val(toks.as_slice()));
        let bytes = token_bytes + exact_bytes + id.len()
            + items.iter().map(|item| item.to_json().len() + size_of::<Json>()).sum::<usize>();
        if bytes <= MAX_BYTES {
            let _ = self.insert(id, ResponseEntry {
                cloned_items_bytes: cloned_items_bytes(&items),
                canonical_items_transcript: items, output_start, audio: AudioHistory::default(),
                token_history, exact_transcript_tokens,
            }, bytes);
        }
    }

    pub(super) fn insert_audio(
        &self,
        id: String,
        items: Vec<Json>,
        output: Vec<Json>,
        audio: AudioHistory,
    ) -> Result<(), HttpErr> {
        let output_start = items.len();
        let mut items = items;
        items.reserve_exact(output.len());
        items.extend(output);
        let bytes = history_charge(&items, &audio, id.capacity()).ok_or_else(history_too_large)?;
        self.insert(id, ResponseEntry {
            cloned_items_bytes: cloned_items_bytes(&items),
                canonical_items_transcript: items, output_start, audio,
            token_history: None, exact_transcript_tokens: None,
        }, bytes)
    }

    fn insert(&self, id: String, entry: ResponseEntry, bytes: usize) -> Result<(), HttpErr> {
        let entry = Arc::new(entry);
        let mut evicted = Vec::new();
        let mut state = self.inner.lock().map_err(|_| (500, "server_error", "response history is unavailable".into()))?;
        while state.entries.len() >= MAX_ENTRIES || state.bytes > MAX_BYTES - bytes {
            let Some(old) = state.entries.pop_back() else { break };
            state.bytes -= old.2;
            evicted.push(old);
        }
        state.bytes += bytes;
        state.entries.push_front((id, entry, bytes));
        drop(state);
        drop(evicted);
        Ok(())
    }
}

pub(super) fn previous_id(root: &Json) -> Result<Option<&str>, HttpErr> {
    match root.get("previous_response_id") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(id)) if !id.is_empty() => Ok(Some(id.as_str())),
        _ => Err(bad("\"previous_response_id\" must be a non-empty string")),
    }
}

#[cfg(test)]
pub(super) fn resolve(root: &Json, store: &ResponseStore) -> Result<Resolved, HttpErr> {
    let (previous, ()) = store.snapshot(previous_id(root)?, |_| Ok(()))?;
    resolve_snapshot(root, previous, None)
}

pub(super) fn resolve_snapshot(
    root: &Json,
    previous: Option<Arc<ResponseEntry>>,
    sanitized: Option<Vec<Json>>,
) -> Result<Resolved, HttpErr> {
    let Json::Object(entries) = root else {
        return Err(bad("request body must be a JSON object"));
    };
    let raw = root.get("input");
    let prior = previous.as_ref().map_or(&[][..], |entry| entry.canonical_items_transcript.as_slice());
    let new_len = sanitized.as_ref().map_or_else(|| raw.and_then(Json::as_array).map_or(1, <[Json]>::len), Vec::len);
    let mut items = Vec::with_capacity(prior.len() + new_len);
    items.extend_from_slice(prior);
    match (sanitized, raw) {
        (Some(new), _) if !new.is_empty() => items.extend(new),
        (None, Some(Json::String(s))) => items.push(obj(vec![
            ("type", jstr("message")),
            ("role", jstr("user")),
            ("content", jstr(s)),
        ])),
        (None, Some(Json::Array(new))) if !new.is_empty() => items.extend_from_slice(new),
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
        ns: PrefixNamespace::static_model(lora.clone()),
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
    let ns = PrefixNamespace::static_model(lora.clone());
    if *lora != lora.clone().with_loop_depth(None)
        || !history.has_live_prefix_in(&ns)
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
    fn response_history_rejects_namespace_mismatch_even_with_live_anchor() {
        let live = Arc::new(());
        let base = PrefixNamespace::default();
        let modified = PrefixNamespace::new(0, Default::default(), [1; 32], false);
        let history = |requested: &PrefixNamespace, published: &PrefixNamespace| {
            let anchor = Arc::new(PendingAnchor { token_len: 1, handle: OnceLock::new() });
            anchor.publish(published, WeakKvAnchor::Radix(Arc::downgrade(&live)));
            TokenHistory { anchor, tokens: vec![1], system_prefix_len: 0, settings: Json::Null, ns: requested.clone() }
        };
        assert!(history(&base, &base).has_live_prefix_in(&base));
        assert!(!history(&base, &modified).has_live_prefix_in(&base));
        assert!(!history(&modified, &modified).has_live_prefix_in(&base));
        assert!(history(&modified, &modified).has_live_prefix_in(&modified));
    }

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
